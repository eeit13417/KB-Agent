"""Tests for a failed tool not being called again, and failed routing answered by RAG.

Spec: docs/specs/agent-tool-failure.md (AC-1 to AC-16). Written from the spec alone.

The fake model client follows docs/specs/agent-loop.md: scripted chat-completions responses
built with SimpleNamespace, returned in order, recording the keyword arguments of every call;
a scripted entry that is an exception instance is raised. The test tools are `echo` and
`fail`, each recording every call of its handler.
"""

import copy
import dataclasses
import json
from types import SimpleNamespace

import pydantic
import pytest

from app.agent import federal_register
from app.agent.federal_register import FederalRegisterArgs
from app.agent.loop import STOPPED_ANSWER, UNAVAILABLE_MESSAGE, Limits, Provider, run_agent
from app.agent.router import ROUTER_LIMITS, answer_tool, route_message
from app.agent.tools import (
    AgentContext,
    Tool,
    ToolBadResponse,
    ToolPermissionDenied,
    ToolTimeout,
)
from eval.run_agent_eval import unreachable_federal_register

CONTEXT = AgentContext(user_id=7, last_user_message="question")
CONNECT_ERROR = "The request to the Federal Register failed (ConnectError)."
UNAVAILABLE = {"error": "unavailable", "message": UNAVAILABLE_MESSAGE}


# --- Fake model client --------------------------------------------------------


def tool_call(name, arguments, call_id="call_1"):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def response(content=None, tool_calls=None, prompt_tokens=10, completion_tokens=5):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def calls(*tool_calls):
    return response(content="", tool_calls=list(tool_calls))


class FakeClient:
    def __init__(self, script, repeat_last=False):
        self.script = list(script)
        self.repeat_last = repeat_last
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self.script:
            raise AssertionError("the fake model client ran out of scripted responses")
        if self.repeat_last and len(self.script) == 1:
            entry = self.script[0]
        else:
            entry = self.script.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        return entry


def provider(client, model="fake-model"):
    # Small prices so the cost limit is never the reason a test stops.
    return Provider(client=client, model=model, input_per_million=0.15, output_per_million=0.60)


# --- Test tools -----------------------------------------------------------------


class TextArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)


def echo_tool():
    recorded = []

    def handler(args, context):
        recorded.append(args)
        return "echo: " + args.text

    return Tool(name="echo", description="Echo the text.", args_model=TextArgs, handler=handler), recorded


def fail_tool(exc):
    recorded = []

    def handler(args, context):
        recorded.append(args)
        raise exc

    return Tool(name="fail", description="Always fails.", args_model=TextArgs, handler=handler), recorded


def failing_search():
    """The Federal Register search, with a handler that fails as on a connection error."""
    recorded = []

    def handler(args, context):
        recorded.append(args)
        raise ToolBadResponse(CONNECT_ERROR)

    return dataclasses.replace(federal_register.TOOL, handler=handler), recorded


class TicketArgs(pydantic.BaseModel):
    category: str
    summary: str


def stub_ticket_tool():
    recorded = []

    def handler(args, context):
        recorded.append(args)
        return "Ticket #7 created (wages)."

    return (
        Tool(name="create_ticket", description="Create a support ticket.", args_model=TicketArgs,
             handler=handler),
        recorded,
    )


# --- Helpers --------------------------------------------------------------------


SYSTEM = [{"role": "system", "content": "Test."}, {"role": "user", "content": "Hi."}]


def run(script, tools, limits=Limits(), repeat_last=False):
    client = FakeClient(script, repeat_last=repeat_last)
    result = run_agent(list(SYSTEM), tools, [provider(client)], CONTEXT, limits)
    return result, client


def tool_steps(result):
    return [s for s in result.steps if s.kind == "tool"]


def tool_message(client, call_id):
    """The tool message for call_id, as the model saw it on a later call."""
    for kwargs in reversed(client.calls):
        for message in kwargs["messages"]:
            if message.get("role") == "tool" and message.get("tool_call_id") == call_id:
                return message
    raise AssertionError(f"no tool message for {call_id} was sent to the model")


# --- AC-1 -----------------------------------------------------------------------


def test_ac1_unavailable_message_text():
    """AC-1: UNAVAILABLE_MESSAGE equals the documented text."""
    assert UNAVAILABLE_MESSAGE == (
        "This tool failed earlier in this request and is not called again. Use another tool, or reply."
    )


# --- AC-2 -----------------------------------------------------------------------


def test_ac2_refused_after_it_failed():
    """AC-2: a second call to a tool that failed is refused without running its handler."""
    fail, recorded = fail_tool(ToolBadResponse("down"))
    script = [
        calls(tool_call("fail", {"text": "a"}, "c1")),
        calls(tool_call("fail", {"text": "a"}, "c2")),
        response(content="Done."),
    ]
    result, client = run(script, [fail])

    assert len(recorded) == 1
    assert json.loads(tool_message(client, "c2")["content"]) == UNAVAILABLE
    steps = tool_steps(result)
    assert [s.outcome for s in steps] == ["bad_response", "unavailable"]
    assert steps[1].arguments == {"text": "a"}
    assert result.stop_reason == "answer"
    assert result.answer == "Done."


# --- AC-3 -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "outcome"),
    [
        (ToolTimeout("slow"), "timeout"),
        (ToolBadResponse("down"), "bad_response"),
        (ToolPermissionDenied("no"), "permission_denied"),
        (ValueError("secret detail"), "error"),
    ],
    ids=["timeout", "bad_response", "permission_denied", "error"],
)
def test_ac3_every_kind_of_failure(exc, outcome):
    """AC-3: every kind of handler failure makes the next call to that tool unavailable."""
    fail, recorded = fail_tool(exc)
    script = [
        calls(tool_call("fail", {"text": "a"}, "c1")),
        calls(tool_call("fail", {"text": "a"}, "c2")),
        response(content="Done."),
    ]
    result, client = run(script, [fail])

    steps = tool_steps(result)
    assert [s.outcome for s in steps] == [outcome, "unavailable"]
    assert len(recorded) == 1
    assert json.loads(tool_message(client, "c2")["content"]) == UNAVAILABLE
    assert result.stop_reason == "answer"


# --- AC-4 -----------------------------------------------------------------------


def test_ac4_other_arguments_same_tool_refused():
    """AC-4: a second call to the failed tool with different arguments is refused too."""
    fail, recorded = fail_tool(ToolBadResponse("down"))
    script = [
        calls(tool_call("fail", {"text": "first"}, "c1")),
        calls(tool_call("fail", {"text": "second"}, "c2")),
        response(content="Done."),
    ]
    result, client = run(script, [fail])

    assert len(recorded) == 1
    steps = tool_steps(result)
    assert [s.outcome for s in steps] == ["bad_response", "unavailable"]
    assert steps[1].arguments == {"text": "second"}
    assert json.loads(tool_message(client, "c2")["content"]) == UNAVAILABLE


# --- AC-5 -----------------------------------------------------------------------


def test_ac5_other_tools_still_run():
    """AC-5: after `fail` failed, `echo` still runs its handler (outcome ok), while `fail` stays refused."""
    fail, fail_calls = fail_tool(ToolBadResponse("down"))
    echo, echo_calls = echo_tool()
    script = [
        calls(tool_call("fail", {"text": "a"}, "c1")),
        calls(tool_call("echo", {"text": "hi"}, "c2"), tool_call("fail", {"text": "a"}, "c3")),
        response(content="Done."),
    ]
    result, client = run(script, [fail, echo])

    assert [a.text for a in echo_calls] == ["hi"]
    assert tool_message(client, "c2")["content"] == "echo: hi"
    assert [(s.name, s.outcome) for s in tool_steps(result)] == [
        ("fail", "bad_response"),
        ("echo", "ok"),
        ("fail", "unavailable"),
    ]
    assert len(fail_calls) == 1


# --- AC-6 -----------------------------------------------------------------------


def test_ac6_rejected_call_does_not_count_echo():
    """AC-6: `echo` with invalid arguments, then a valid `echo`: the handler runs."""
    echo, recorded = echo_tool()
    script = [
        calls(tool_call("echo", {"text": ""}, "c1")),
        calls(tool_call("echo", {"text": "hi"}, "c2")),
        response(content="Done."),
    ]
    result, _ = run(script, [echo])

    assert [s.outcome for s in tool_steps(result)] == ["invalid_arguments", "ok"]
    assert [a.text for a in recorded] == ["hi"]


def test_ac6_rejected_call_does_not_count_but_a_failure_does():
    """AC-6: a call to `fail` rejected for its arguments does not make it fail; its handler
    then runs on a valid call, and only after that failure is the tool refused."""
    fail, recorded = fail_tool(ToolBadResponse("down"))
    script = [
        calls(tool_call("fail", {"text": ""}, "c1")),
        calls(tool_call("fail", {"text": "a"}, "c2")),
        calls(tool_call("fail", {"text": "a"}, "c3")),
        response(content="Done."),
    ]
    # max_invalid_calls=2 leaves room for the two rejected calls of this script.
    result, _ = run(script, [fail])

    assert [s.outcome for s in tool_steps(result)] == [
        "invalid_arguments",
        "bad_response",
        "unavailable",
    ]
    assert len(recorded) == 1
    assert result.stop_reason == "answer"


# --- AC-7 -----------------------------------------------------------------------


def test_ac7_success_does_not_count():
    """AC-7: two calls to `echo` in two turns: both handlers run, both steps ok."""
    echo, recorded = echo_tool()
    script = [
        calls(tool_call("echo", {"text": "one"}, "c1")),
        calls(tool_call("echo", {"text": "two"}, "c2")),
        response(content="Done."),
    ]
    result, _ = run(script, [echo])

    assert [a.text for a in recorded] == ["one", "two"]
    assert [s.outcome for s in tool_steps(result)] == ["ok", "ok"]
    assert result.stop_reason == "answer"


# --- AC-8 -----------------------------------------------------------------------


def test_ac8_same_turn():
    """AC-8: one turn calling `fail` twice: the first runs and fails, the second is refused."""
    fail, recorded = fail_tool(ToolBadResponse("down"))
    script = [
        calls(tool_call("fail", {"text": "a"}, "c1"), tool_call("fail", {"text": "a"}, "c2")),
        response(content="Done."),
    ]
    result, client = run(script, [fail])

    assert len(recorded) == 1
    assert [s.outcome for s in tool_steps(result)] == ["bad_response", "unavailable"]
    assert json.loads(tool_message(client, "c2")["content"]) == UNAVAILABLE
    assert result.stop_reason == "answer"


# --- AC-9 -----------------------------------------------------------------------


def test_ac9_refused_calls_count_as_rejected():
    """AC-9: with max_invalid_calls=2, three refused calls after the failure stop the loop
    with invalid_calls; the handler was called once."""
    fail, recorded = fail_tool(ToolBadResponse("down"))
    limits = Limits(max_steps=5, max_cost_usd=0.01, timeout_s=30.0, max_invalid_calls=2)
    script = [calls(tool_call("fail", {"text": "a"}, "c1"))]
    result, client = run(script, [fail], limits=limits, repeat_last=True)

    assert result.stop_reason == "invalid_calls"
    assert result.answer == STOPPED_ANSWER
    assert len(recorded) == 1
    assert [s.outcome for s in tool_steps(result)] == [
        "bad_response",
        "unavailable",
        "unavailable",
        "unavailable",
    ]
    assert len(client.calls) == 4


# --- AC-10 ----------------------------------------------------------------------


def test_ac10_per_request():
    """AC-10: two run_agent calls with the same tool objects: the handler is called in both
    requests; the refusal of the first request does not carry into the second."""
    fail, recorded = fail_tool(ToolBadResponse("down"))

    first, _ = run(
        [
            calls(tool_call("fail", {"text": "a"}, "c1")),
            calls(tool_call("fail", {"text": "a"}, "c2")),
            response(content="Done."),
        ],
        [fail],
    )
    assert [s.outcome for s in tool_steps(first)] == ["bad_response", "unavailable"]
    assert len(recorded) == 1

    second, _ = run(
        [calls(tool_call("fail", {"text": "a"}, "c1")), response(content="Done.")],
        [fail],
    )
    assert [s.outcome for s in tool_steps(second)] == ["bad_response"]
    assert len(recorded) == 2


# --- AC-11 ----------------------------------------------------------------------


def test_ac11_measured_failure_routes_to_rag():
    """AC-11: a model that always calls the failing search, with ROUTER_LIMITS: route rag,
    outcomes bad_response, unavailable, unavailable, one handler call, stop max_steps."""
    search, recorded = failing_search()
    client = FakeClient(
        [calls(tool_call("search_federal_register", {"term": "tip pooling"}, "s1"))],
        repeat_last=True,
    )
    route = route_message(
        "Are there any new Department of Labor rules about tip pooling?",
        [answer_tool(), search],
        [provider(client)],
        CONTEXT,
        ROUTER_LIMITS,
    )

    assert route.kind == "rag"
    assert route.answer == ""
    assert [s.outcome for s in tool_steps(route.result)] == [
        "bad_response",
        "unavailable",
        "unavailable",
    ]
    assert len(recorded) == 1
    assert route.result.stop_reason == "max_steps"


# --- AC-12 ----------------------------------------------------------------------


def test_ac12_invalid_calls_before_success_routes_to_rag():
    """AC-12: a model that always calls an unknown tool stops with invalid_calls and routes to RAG."""
    client = FakeClient([calls(tool_call("nope", {}, "n1"))], repeat_last=True)
    limits = Limits(max_steps=5, max_cost_usd=0.01, timeout_s=20.0, max_invalid_calls=2)
    route = route_message("Hello", [answer_tool()], [provider(client)], CONTEXT, limits)

    assert route.result.stop_reason == "invalid_calls"
    assert route.kind == "rag"
    assert route.answer == ""


# --- AC-13 to AC-15: unchanged routing --------------------------------------------


def test_ac13_failed_search_then_answer_tool():
    """AC-13: the failing search, then answer_regulation_question: route rag, stop terminal_tool."""
    search, _ = failing_search()
    client = FakeClient(
        [
            calls(tool_call("search_federal_register", {"term": "tip pooling"}, "s1")),
            calls(tool_call("answer_regulation_question", {"question": "Tip pooling rules?"}, "a1")),
        ]
    )
    route = route_message("Tip pooling rules?", [answer_tool(), search], [provider(client)], CONTEXT)

    assert route.kind == "rag"
    assert route.answer == ""
    assert route.result.stop_reason == "terminal_tool"


def test_ac14_success_then_limit_routes_to_agent():
    """AC-14: create_ticket returning ok on every turn until max_steps: route agent, STOPPED_ANSWER."""
    ticket, recorded = stub_ticket_tool()
    client = FakeClient(
        [calls(tool_call("create_ticket", {"category": "wages", "summary": "Unpaid."}, "t1"))],
        repeat_last=True,
    )
    route = route_message("File a complaint.", [answer_tool(), ticket], [provider(client)], CONTEXT)

    assert route.result.stop_reason == "max_steps"
    assert route.kind == "agent"
    assert route.answer == STOPPED_ANSWER
    assert recorded


def test_ac15_failed_tool_then_reply_routes_to_agent():
    """AC-15: the failing search, then a model reply: route agent, with that reply."""
    search, _ = failing_search()
    reply = "The Federal Register is not responding right now."
    client = FakeClient(
        [
            calls(tool_call("search_federal_register", {"term": "tip pooling"}, "s1")),
            response(content=reply),
        ]
    )
    route = route_message("New tip rules?", [answer_tool(), search], [provider(client)], CONTEXT)

    assert route.kind == "agent"
    assert route.answer == reply


# --- AC-16 ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        FederalRegisterArgs(term="tip pooling"),
        FederalRegisterArgs(term="overtime", document_type="rule"),
        FederalRegisterArgs(term="heat", document_type="proposed_rule"),
    ],
    ids=["any", "rule", "proposed_rule"],
)
def test_ac16_unreachable_federal_register(args):
    """AC-16: unreachable_federal_register raises ToolBadResponse with the exact message."""
    with pytest.raises(ToolBadResponse) as info:
        unreachable_federal_register(args, CONTEXT)
    assert type(info.value) is ToolBadResponse
    assert str(info.value) == CONNECT_ERROR
