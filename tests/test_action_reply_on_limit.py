"""Tests for an action's result being the reply when the loop stops on a limit (round r22b).

Spec: docs/specs/agent-tool-failure-2.md (AC-1 to AC-10). Written from the spec alone.

The fake model client follows docs/specs/agent-loop.md: scripted chat-completions responses
built with SimpleNamespace, returned in order, recording the keyword arguments of every call;
a scripted entry that is an exception instance is raised. The test tools are those the spec
names: `act` (side_effects), `look` (replaces_answer, reads_external), `plain` (no flags) and
`stop` (terminal).
"""

import copy
import dataclasses
import json
from types import SimpleNamespace

import pydantic
import pytest

from app.agent import federal_register
from app.agent.loop import STOPPED_ANSWER, Limits, Provider, run_agent
from app.agent.router import ROUTER_LIMITS, answer_tool, route_message
from app.agent.tools import AgentContext, Tool, ToolBadResponse

CONTEXT = AgentContext(user_id=7, last_user_message="question")
CONNECT_ERROR = "The request to the Federal Register failed (ConnectError)."
HANDOFF_TEXT = "Handoff #12 created. A person from the support team will reply by email."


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


def provider(client, model="fake-model", input_per_million=0.15, output_per_million=0.60):
    # Small prices by default, so the cost limit is never the reason a test stops.
    return Provider(
        client=client,
        model=model,
        input_per_million=input_per_million,
        output_per_million=output_per_million,
    )


# --- Test tools -----------------------------------------------------------------


class ActArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)
    fail: bool = False


class NoArgs(pydantic.BaseModel):
    pass


def _act(args, context):
    if args.fail:
        raise ToolBadResponse("the action failed")
    return args.text


ACT = Tool(
    name="act",
    description="Do something with an effect.",
    args_model=ActArgs,
    handler=_act,
    side_effects=True,
)
LOOK = Tool(
    name="look",
    description="Look something up.",
    args_model=NoArgs,
    handler=lambda args, context: "looked",
    replaces_answer=True,
    reads_external=True,
)
PLAIN = Tool(
    name="plain",
    description="A tool without flags.",
    args_model=NoArgs,
    handler=lambda args, context: "plain result",
)
STOP = Tool(
    name="stop",
    description="End the request.",
    args_model=NoArgs,
    handler=lambda args, context: "stopped here",
    terminal=True,
)
TOOLS = [ACT, LOOK, PLAIN, STOP]


def act(text, call_id, fail=False):
    arguments = {"text": text, "fail": True} if fail else {"text": text}
    return calls(tool_call("act", arguments, call_id))


def plain(call_id):
    return calls(tool_call("plain", {}, call_id))


def look(call_id):
    return calls(tool_call("look", {}, call_id))


# --- Helpers --------------------------------------------------------------------


SYSTEM = [{"role": "system", "content": "Test."}, {"role": "user", "content": "Hi."}]


def run(script, limits=Limits(), providers=None, clock=None, repeat_last=False):
    client = FakeClient(script, repeat_last=repeat_last)
    kwargs = {}
    if clock is not None:
        kwargs["clock"] = clock(client)
    result = run_agent(
        list(SYSTEM),
        TOOLS,
        providers(client) if providers else [provider(client)],
        CONTEXT,
        limits,
        **kwargs,
    )
    return result, client


def tool_steps(result):
    return [s for s in result.steps if s.kind == "tool"]


def model_steps(result):
    return [s for s in result.steps if s.kind == "model"]


def limits(max_steps=3, max_cost_usd=0.01, timeout_s=30.0, max_invalid_calls=2):
    return Limits(
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        timeout_s=timeout_s,
        max_invalid_calls=max_invalid_calls,
    )


# --- AC-1 -----------------------------------------------------------------------


def test_ac1_action_then_max_steps():
    """AC-1: `act` returns "acted first", then `plain` until max_steps (3): answer
    "acted first", stop reason max_steps, three model calls."""
    result, client = run([act("acted first", "a1"), plain("p1"), plain("p2")], limits(max_steps=3))

    assert [(s.name, s.outcome) for s in tool_steps(result)] == [
        ("act", "ok"),
        ("plain", "ok"),
        ("plain", "ok"),
    ]
    assert result.stop_reason == "max_steps"
    assert len(client.calls) == 3
    assert len(model_steps(result)) == 3
    assert result.answer == "acted first"


# --- AC-2 -----------------------------------------------------------------------


def test_ac2_latest_action_counts():
    """AC-2: `act` returns "acted first", then "acted second", then `plain` until max_steps (3):
    answer "acted second"."""
    result, _ = run(
        [act("acted first", "a1"), act("acted second", "a2"), plain("p1")], limits(max_steps=3)
    )

    assert [(s.name, s.outcome) for s in tool_steps(result)] == [
        ("act", "ok"),
        ("act", "ok"),
        ("plain", "ok"),
    ]
    assert result.stop_reason == "max_steps"
    assert result.answer == "acted second"


# --- AC-3 -----------------------------------------------------------------------


def _timeout_case():
    # The clock reads 0 until the first model call has been made, then 100: past the
    # deadline (timeout_s=10) at the check before the second model call.
    def clock(client):
        return lambda: 0.0 if not client.calls else 100.0

    return {
        "script": [act("acted first", "a1"), plain("p1")],
        "limits": limits(max_steps=5, timeout_s=10.0),
        "clock": clock,
        "model_calls": 1,
    }


def _max_cost_case():
    # Prices of 1,000,000 per million tokens and usage 10 + 5 tokens: the first call costs 15,
    # more than max_cost_usd=1, so the loop stops before the second model call.
    def providers(client):
        return [provider(client, input_per_million=1_000_000, output_per_million=1_000_000)]

    return {
        "script": [act("acted first", "a1"), plain("p1")],
        "limits": limits(max_steps=5, max_cost_usd=1.0),
        "providers": providers,
        "model_calls": 1,
    }


def _provider_error_case():
    # One provider: the second call raises, so every provider fails on that call.
    return {
        "script": [act("acted first", "a1"), RuntimeError("down")],
        "limits": limits(max_steps=5),
        "model_calls": 2,
    }


def _invalid_calls_case():
    # max_invalid_calls=2: the third call to an unknown tool stops the loop. max_steps=6 leaves
    # room for the four model calls, so the stop is invalid_calls, not max_steps.
    return {
        "script": [
            act("acted first", "a1"),
            calls(tool_call("nope", {}, "n1")),
            calls(tool_call("nope", {}, "n2")),
            calls(tool_call("nope", {}, "n3")),
        ],
        "limits": limits(max_steps=6, max_invalid_calls=2),
        "model_calls": 4,
    }


@pytest.mark.parametrize(
    ("stop_reason", "case"),
    [
        ("timeout", _timeout_case),
        ("max_cost", _max_cost_case),
        ("provider_error", _provider_error_case),
        ("invalid_calls", _invalid_calls_case),
    ],
    ids=["timeout", "max_cost", "provider_error", "invalid_calls"],
)
def test_ac3_every_limit(stop_reason, case):
    """AC-3: after `act` returns "acted first", a stop on each limit (timeout, max_cost,
    provider_error, invalid_calls) gives answer "acted first" and that stop reason."""
    c = case()
    result, client = run(
        c["script"], c["limits"], providers=c.get("providers"), clock=c.get("clock")
    )

    assert tool_steps(result)[0].name == "act"
    assert tool_steps(result)[0].outcome == "ok"
    assert result.stop_reason == stop_reason
    assert len(client.calls) == c["model_calls"]
    assert result.answer == "acted first"


# --- AC-4 -----------------------------------------------------------------------


def test_ac4_failed_action_keeps_nothing():
    """AC-4: `act` raises ToolBadResponse, then `plain` until max_steps (3): answer STOPPED_ANSWER."""
    result, _ = run(
        [act("acted first", "a1", fail=True), plain("p1"), plain("p2")], limits(max_steps=3)
    )

    assert [(s.name, s.outcome) for s in tool_steps(result)] == [
        ("act", "bad_response"),
        ("plain", "ok"),
        ("plain", "ok"),
    ]
    assert result.stop_reason == "max_steps"
    assert result.answer == STOPPED_ANSWER


# --- AC-5 -----------------------------------------------------------------------


def test_ac5_failure_after_action_does_not_clear_it():
    """AC-5: `act` returns "acted first", then `act` raises ToolBadResponse (bad_response),
    then `plain` until max_steps (4): answer "acted first"."""
    result, _ = run(
        [
            act("acted first", "a1"),
            act("acted second", "a2", fail=True),
            plain("p1"),
            plain("p2"),
        ],
        limits(max_steps=4),
    )

    assert [(s.name, s.outcome) for s in tool_steps(result)] == [
        ("act", "ok"),
        ("act", "bad_response"),
        ("plain", "ok"),
        ("plain", "ok"),
    ]
    assert result.stop_reason == "max_steps"
    assert result.answer == "acted first"


# --- AC-6 -----------------------------------------------------------------------


def test_ac6_search_wins_over_action():
    """AC-6: `act` returns "acted first", then `look`, then `plain` until max_steps (3):
    answer "looked"."""
    result, _ = run([act("acted first", "a1"), look("l1"), plain("p1")], limits(max_steps=3))

    assert [(s.name, s.outcome) for s in tool_steps(result)] == [
        ("act", "ok"),
        ("look", "ok"),
        ("plain", "ok"),
    ]
    assert result.stop_reason == "max_steps"
    assert result.answer == "looked"


# --- AC-7 to AC-9: unchanged ------------------------------------------------------


def test_ac7_model_reply_after_action_unchanged():
    """AC-7: `act` returns "acted first", then the model replies "Your ticket is #7.": answer
    "Your ticket is #7.", stop reason answer."""
    result, _ = run(
        [act("acted first", "a1"), response(content="Your ticket is #7.")], limits(max_steps=3)
    )

    assert result.stop_reason == "answer"
    assert result.answer == "Your ticket is #7."


def test_ac8_tool_without_side_effects_unchanged():
    """AC-8: `plain` until max_steps (3): answer STOPPED_ANSWER."""
    result, _ = run([plain("p1"), plain("p2"), plain("p3")], limits(max_steps=3))

    assert [s.outcome for s in tool_steps(result)] == ["ok", "ok", "ok"]
    assert result.stop_reason == "max_steps"
    assert result.answer == STOPPED_ANSWER


def test_ac9_terminal_tool_unchanged():
    """AC-9: `act` returns "acted first", then `stop`: answer "stopped here", stop reason
    terminal_tool."""
    result, _ = run(
        [act("acted first", "a1"), calls(tool_call("stop", {}, "s1"))], limits(max_steps=3)
    )

    assert result.stop_reason == "terminal_tool"
    assert result.answer == "stopped here"


# --- AC-10 ----------------------------------------------------------------------


class HandoffArgs(pydantic.BaseModel):
    reason: str = pydantic.Field(min_length=1)


def failing_search():
    """The Federal Register search, with a handler that fails as on a connection error."""
    recorded = []

    def handler(args, context):
        recorded.append(args)
        raise ToolBadResponse(CONNECT_ERROR)

    return dataclasses.replace(federal_register.TOOL, handler=handler), recorded


def stub_handoff_tool():
    recorded = []

    def handler(args, context):
        recorded.append(args)
        return HANDOFF_TEXT

    tool = Tool(
        name="handoff_to_human",
        description="Hand the conversation off to a person.",
        args_model=HandoffArgs,
        handler=handler,
        side_effects=True,
    )
    return tool, recorded


def test_ac10_measured_case_through_route_message():
    """AC-10: search fails, search refused, handoff_to_human succeeds on the router's last
    model call: outcomes bad_response, unavailable, ok; stop max_steps; route agent; answer the
    hand-off's text."""
    search, search_calls = failing_search()
    handoff, handoff_calls = stub_handoff_tool()
    term = {"term": "apprenticeship"}
    client = FakeClient(
        [
            calls(tool_call("search_federal_register", term, "s1")),
            calls(tool_call("search_federal_register", term, "s2")),
            calls(tool_call("handoff_to_human", {"reason": "Federal Register unavailable"}, "h1")),
        ]
    )
    route = route_message(
        "I'd like to see the most recent DOL rulemaking on apprenticeships",
        [answer_tool(), search, handoff],
        [provider(client)],
        CONTEXT,
        ROUTER_LIMITS,
    )

    assert [(s.name, s.outcome) for s in tool_steps(route.result)] == [
        ("search_federal_register", "bad_response"),
        ("search_federal_register", "unavailable"),
        ("handoff_to_human", "ok"),
    ]
    assert len(search_calls) == 1
    assert len(handoff_calls) == 1
    assert route.result.stop_reason == "max_steps"
    assert route.kind == "agent"
    assert route.answer == HANDOFF_TEXT
