"""Tests for the hand-written agent loop and the tool framework.

Spec: docs/specs/agent-loop.md, AC-1 to AC-13. Written from the spec alone.
"""

import copy
import json
from types import SimpleNamespace

import pydantic
import pytest
from pydantic import Field

from app.agent.loop import STOPPED_ANSWER, Limits, Provider, run_agent
from app.agent.tools import (
    AgentContext,
    Tool,
    ToolBadResponse,
    ToolPermissionDenied,
    ToolTimeout,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeClient:
    """A chat-completions client that returns scripted responses in order.

    A scripted entry that is an exception instance is raised. The keyword arguments of every
    `create` call are recorded (deep-copied, so later changes to the conversation do not
    rewrite history).
    """

    def __init__(self, script, on_create=None):
        self.script = list(script)
        self.calls = []
        self.on_create = on_create
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if self.on_create is not None:
            self.on_create()
        if not self.script:
            raise AssertionError("FakeClient: no scripted response left")
        entry = self.script.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        return entry


def tool_call(call_id, name, arguments):
    """A tool call; `arguments` is a dict (serialised to JSON) or a raw string."""
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def response(content=None, tool_calls=None, usage=(10, 5)):
    usage_ns = (
        None
        if usage is None
        else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
    )
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage_ns)


def provider(client, model="model-a", input_price=0.0, output_price=0.0):
    return Provider(
        client=client,
        model=model,
        input_per_million=input_price,
        output_per_million=output_price,
    )


def fixed_clock():
    return 0.0


# ---------------------------------------------------------------------------
# Test tools
# ---------------------------------------------------------------------------


class EchoArgs(pydantic.BaseModel):
    text: str = Field(min_length=1)


class AnswerArgs(pydantic.BaseModel):
    question: str


class FailArgs(pydantic.BaseModel):
    pass


ECHO = Tool(
    name="echo",
    description="Echo the text back.",
    args_model=EchoArgs,
    handler=lambda args, context: "echo: " + args.text,
)

ANSWER = Tool(
    name="answer",
    description="Answer the question; ends the run.",
    args_model=AnswerArgs,
    handler=lambda args, context: "ANSWER: " + args.question,
    terminal=True,
)


def make_fail_tool(exc):
    def handler(args, context):
        raise exc

    return Tool(name="fail", description="Always fails.", args_model=FailArgs, handler=handler)


MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Please help."},
]


def run(script_or_providers, tools=(ECHO, ANSWER), limits=Limits(), clock=fixed_clock):
    """Run the agent with one fake client (given a script) or a list of providers."""
    if script_or_providers and isinstance(script_or_providers[0], Provider):
        providers = list(script_or_providers)
    else:
        providers = [provider(FakeClient(script_or_providers))]
    result = run_agent(
        messages=copy.deepcopy(MESSAGES),
        tools=list(tools),
        providers=providers,
        context=AgentContext(),
        limits=limits,
        clock=clock,
    )
    return result, providers


def tool_messages(kwargs):
    return [m for m in kwargs["messages"] if m.get("role") == "tool"]


def outcomes(result):
    return [(s.kind, s.outcome) for s in result.steps]


# ---------------------------------------------------------------------------
# AC-1
# ---------------------------------------------------------------------------


def test_plain_reply_is_the_answer():
    """AC-1: no tool calls -> stripped content, stop reason `answer`, one model step ok."""
    client = FakeClient([response(content="  Hello.  ")])
    tools = [ECHO, ANSWER]
    messages = copy.deepcopy(MESSAGES)

    result = run_agent(
        messages=messages,
        tools=tools,
        providers=[provider(client, model="model-a")],
        context=AgentContext(),
        clock=fixed_clock,
    )

    assert result.answer == "Hello."
    assert result.stop_reason == "answer"
    assert len(result.steps) == 1
    step = result.steps[0]
    assert (step.kind, step.name, step.outcome) == ("model", "model-a", "ok")

    assert len(client.calls) == 1
    kwargs = client.calls[0]
    assert kwargs["model"] == "model-a"
    assert kwargs["messages"] == MESSAGES
    assert kwargs["tools"] == [t.schema() for t in tools]
    assert kwargs["tool_choice"] == "auto"
    assert kwargs["temperature"] == 0


def test_empty_tool_calls_list_counts_as_no_tool_calls():
    """AC-1: an empty `tool_calls` list is treated like `None` (final answer)."""
    result, _ = run([response(content="Hi there.", tool_calls=[])])

    assert result.answer == "Hi there."
    assert result.stop_reason == "answer"


# ---------------------------------------------------------------------------
# AC-2
# ---------------------------------------------------------------------------


def test_tool_call_then_final_reply():
    """AC-2: echo is called, its result is fed back, then the final reply is the answer."""
    client = FakeClient(
        [
            response(content=None, tool_calls=[tool_call("call_1", "echo", '{"text": "hi"}')]),
            response(content="Done."),
        ]
    )
    result, _ = run([provider(client)])

    assert len(client.calls) == 2
    second = client.calls[1]["messages"]
    assert second[: len(MESSAGES)] == MESSAGES
    assert second[-2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "echo", "arguments": '{"text": "hi"}'},
            }
        ],
    }
    assert second[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "echo: hi"}

    assert result.answer == "Done."
    assert result.stop_reason == "answer"
    assert outcomes(result) == [("model", "ok"), ("tool", "ok"), ("model", "ok")]
    tool_step = result.steps[1]
    assert tool_step.name == "echo"
    assert tool_step.arguments == {"text": "hi"}


# ---------------------------------------------------------------------------
# AC-3
# ---------------------------------------------------------------------------


def test_terminal_tool_stops_the_loop():
    """AC-3: the terminal `answer` tool ends the run; a second call that turn is not handled."""
    echo_calls = []

    def echo_handler(args, context):
        echo_calls.append(args.text)
        return "echo: " + args.text

    spy_echo = Tool(name="echo", description="Echo.", args_model=EchoArgs, handler=echo_handler)
    client = FakeClient(
        [
            response(
                tool_calls=[
                    tool_call("call_1", "answer", {"question": "What is FMLA?"}),
                    tool_call("call_2", "echo", {"text": "should not run"}),
                ]
            ),
            response(content="never reached"),
        ]
    )
    result, _ = run([provider(client)], tools=[spy_echo, ANSWER])

    assert len(client.calls) == 1
    assert result.stop_reason == "terminal_tool"
    assert result.answer == "ANSWER: What is FMLA?"
    assert echo_calls == []
    assert outcomes(result) == [("model", "ok"), ("tool", "ok")]
    assert result.steps[1].name == "answer"


# ---------------------------------------------------------------------------
# AC-4
# ---------------------------------------------------------------------------


def test_bad_json_arguments_are_reported_and_corrected():
    """AC-4: arguments that are not JSON give `invalid_arguments`; a corrected call succeeds."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "echo", "{not json")]),
            response(tool_calls=[tool_call("call_2", "echo", {"text": "fixed"})]),
            response(content="Done."),
        ]
    )
    result, _ = run([provider(client)])

    assert len(client.calls) == 3
    first_tool_msg = tool_messages(client.calls[1])[-1]
    assert first_tool_msg["tool_call_id"] == "call_1"
    assert json.loads(first_tool_msg["content"])["error"] == "invalid_arguments"

    second_tool_msg = tool_messages(client.calls[2])[-1]
    assert second_tool_msg == {"role": "tool", "tool_call_id": "call_2", "content": "echo: fixed"}

    tool_steps = [s for s in result.steps if s.kind == "tool"]
    assert tool_steps[0].outcome == "invalid_arguments"
    assert tool_steps[0].arguments is None
    assert tool_steps[1].outcome == "ok"
    assert result.stop_reason == "answer"
    assert result.answer == "Done."


def test_failed_validation_names_the_field_and_is_corrected():
    """AC-4: `echo {"text": ""}` fails validation; the message names `text`; a fix succeeds."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "echo", {"text": ""})]),
            response(tool_calls=[tool_call("call_2", "echo", {"text": "ok"})]),
            response(content="Done."),
        ]
    )
    result, _ = run([provider(client)])

    assert len(client.calls) == 3
    tool_msg = tool_messages(client.calls[1])[-1]
    assert tool_msg["tool_call_id"] == "call_1"
    body = json.loads(tool_msg["content"])
    assert body["error"] == "invalid_arguments"
    assert "text" in body["message"]

    tool_steps = [s for s in result.steps if s.kind == "tool"]
    assert tool_steps[0].outcome == "invalid_arguments"
    assert tool_steps[1].outcome == "ok"
    assert tool_messages(client.calls[2])[-1]["content"] == "echo: ok"
    assert result.stop_reason == "answer"


# ---------------------------------------------------------------------------
# AC-5
# ---------------------------------------------------------------------------


def test_unknown_tool_is_reported_and_loop_continues():
    """AC-5: a call to `nope` gives the unknown_tool error and the loop goes on."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "nope", {})]),
            response(content="Done."),
        ]
    )
    result, _ = run([provider(client)])

    assert len(client.calls) == 2
    tool_msg = tool_messages(client.calls[1])[-1]
    assert tool_msg["tool_call_id"] == "call_1"
    assert json.loads(tool_msg["content"]) == {
        "error": "unknown_tool",
        "message": "No tool named nope.",
    }
    tool_step = [s for s in result.steps if s.kind == "tool"][0]
    assert tool_step.name == "nope"
    assert tool_step.outcome == "unknown_tool"
    assert result.stop_reason == "answer"
    assert result.answer == "Done."


# ---------------------------------------------------------------------------
# AC-6
# ---------------------------------------------------------------------------


def test_three_rejected_calls_over_several_turns_stop_the_loop():
    """AC-6: with max_invalid_calls=2, a third rejected call (across turns) stops the loop."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("c1", "nope", {})]),
            response(tool_calls=[tool_call("c2", "echo", "{not json")]),
            response(tool_calls=[tool_call("c3", "echo", {"text": ""})]),
            response(content="never reached"),
        ]
    )
    result, _ = run([provider(client)], limits=Limits(max_invalid_calls=2))

    assert result.stop_reason == "invalid_calls"
    assert result.answer == STOPPED_ANSWER
    assert len(client.calls) == 3


def test_three_rejected_calls_in_one_turn_stop_before_the_rest():
    """AC-6: the third rejected call stops the loop; remaining calls of the turn are skipped."""
    echo_calls = []

    def echo_handler(args, context):
        echo_calls.append(args.text)
        return "echo: " + args.text

    spy_echo = Tool(name="echo", description="Echo.", args_model=EchoArgs, handler=echo_handler)
    client = FakeClient(
        [
            response(
                tool_calls=[
                    tool_call("c1", "nope", {}),
                    tool_call("c2", "nope", {}),
                    tool_call("c3", "nope", {}),
                    tool_call("c4", "echo", {"text": "skipped"}),
                ]
            ),
            response(content="never reached"),
        ]
    )
    result, _ = run([provider(client)], tools=[spy_echo], limits=Limits(max_invalid_calls=2))

    assert result.stop_reason == "invalid_calls"
    assert result.answer == STOPPED_ANSWER
    assert len(client.calls) == 1
    assert echo_calls == []
    assert [s.outcome for s in result.steps if s.kind == "tool"] == ["unknown_tool"] * 3


def test_two_rejected_calls_then_final_reply_is_an_answer():
    """AC-6: two rejected calls are tolerated; a final reply ends with `answer`."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("c1", "nope", {})]),
            response(tool_calls=[tool_call("c2", "echo", "{not json")]),
            response(content="Final."),
        ]
    )
    result, _ = run([provider(client)], limits=Limits(max_invalid_calls=2))

    assert result.stop_reason == "answer"
    assert result.answer == "Final."
    assert len(client.calls) == 3


# ---------------------------------------------------------------------------
# AC-7
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (ToolTimeout("slow"), "timeout"),
        (ToolBadResponse("slow"), "bad_response"),
        (ToolPermissionDenied("slow"), "permission_denied"),
    ],
)
def test_tool_error_is_reported_with_its_kind(exc, kind):
    """AC-7: a ToolError gives {"error": kind, "message": str(exc)}; the loop continues."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "fail", {})]),
            response(content="Recovered."),
        ]
    )
    result, _ = run([provider(client)], tools=[make_fail_tool(exc)])

    assert len(client.calls) == 2
    tool_msg = tool_messages(client.calls[1])[-1]
    assert tool_msg["tool_call_id"] == "call_1"
    assert json.loads(tool_msg["content"]) == {"error": kind, "message": "slow"}
    tool_step = [s for s in result.steps if s.kind == "tool"][0]
    assert tool_step.outcome == kind
    assert result.stop_reason == "answer"
    assert result.answer == "Recovered."


def test_other_exception_is_hidden_from_the_model():
    """AC-7: ValueError gives a generic error, outcome `error`, detail `ValueError`, no leak."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "fail", {})]),
            response(content="Recovered."),
        ]
    )
    result, _ = run([provider(client)], tools=[make_fail_tool(ValueError("secret detail"))])

    assert len(client.calls) == 2
    tool_msg = tool_messages(client.calls[1])[-1]
    assert json.loads(tool_msg["content"]) == {"error": "error", "message": "The tool failed."}
    tool_step = [s for s in result.steps if s.kind == "tool"][0]
    assert tool_step.outcome == "error"
    assert tool_step.detail == "ValueError"
    for call in client.calls:
        assert "secret detail" not in json.dumps(call["messages"], default=str)
    assert result.stop_reason == "answer"


# ---------------------------------------------------------------------------
# AC-8
# ---------------------------------------------------------------------------


def test_max_steps_stops_after_that_many_model_calls():
    """AC-8: max_steps=2 with a model that always calls echo -> exactly 2 model calls."""
    script = [
        response(tool_calls=[tool_call(f"call_{i}", "echo", {"text": "again"})]) for i in range(5)
    ]
    client = FakeClient(script)
    result, _ = run([provider(client)], limits=Limits(max_steps=2))

    assert len(client.calls) == 2
    assert result.stop_reason == "max_steps"
    assert result.answer == STOPPED_ANSWER
    assert len([s for s in result.steps if s.kind == "model"]) == 2


# ---------------------------------------------------------------------------
# AC-9
# ---------------------------------------------------------------------------


def test_max_cost_stops_once_cost_reaches_the_limit():
    """AC-9: each call costs 15; with max_cost_usd=20 the loop makes 2 calls, cost 30."""
    script = [
        response(tool_calls=[tool_call(f"call_{i}", "echo", {"text": "again"})], usage=(10, 5))
        for i in range(5)
    ]
    client = FakeClient(script)
    expensive = provider(client, input_price=1_000_000, output_price=1_000_000)
    result, _ = run([expensive], limits=Limits(max_cost_usd=20, max_steps=5))

    assert len(client.calls) == 2
    assert result.stop_reason == "max_cost"
    assert result.answer == STOPPED_ANSWER
    assert result.cost_usd == pytest.approx(30)


def test_response_without_usage_adds_no_cost():
    """AC-9: a response with usage=None adds no cost."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "echo", {"text": "x"})], usage=None),
            response(content="Done.", usage=None),
        ]
    )
    expensive = provider(client, input_price=1_000_000, output_price=1_000_000)
    result, _ = run([expensive])

    assert result.stop_reason == "answer"
    assert result.cost_usd == 0


# ---------------------------------------------------------------------------
# AC-10
# ---------------------------------------------------------------------------


def test_timeout_stops_before_a_model_call_past_the_deadline():
    """AC-10: clock reads 0, 4, 8, 12 at successive checks; no model call at or after 12.

    The fake time only advances when the model is called (by 4 each time), so the clock
    returns the same value however many times it is read between model calls (start time,
    tool-step durations, the limit check). The limit checks therefore see 0, 4, 8, 12.
    """
    now = {"t": 0.0}
    times_at_calls = []

    def advance():
        times_at_calls.append(now["t"])
        now["t"] += 4.0

    script = [
        response(tool_calls=[tool_call(f"call_{i}", "echo", {"text": "again"})]) for i in range(6)
    ]
    client = FakeClient(script, on_create=advance)
    result, _ = run(
        [provider(client)],
        limits=Limits(timeout_s=10, max_steps=10),
        clock=lambda: now["t"],
    )

    assert result.stop_reason == "timeout"
    assert result.answer == STOPPED_ANSWER
    assert times_at_calls == [0.0, 4.0, 8.0]
    assert all(t < 10 for t in times_at_calls)
    assert len(client.calls) == 3


# ---------------------------------------------------------------------------
# AC-11
# ---------------------------------------------------------------------------


def test_falls_back_to_the_second_provider():
    """AC-11: first provider raises RuntimeError, second answers "Hi."."""
    first = FakeClient([RuntimeError("down")])
    second = FakeClient([response(content="Hi.")])
    result, _ = run([provider(first, model="model-a"), provider(second, model="model-b")])

    assert result.answer == "Hi."
    assert result.stop_reason == "answer"
    assert len(result.steps) == 2
    s0, s1 = result.steps
    assert (s0.kind, s0.name, s0.outcome, s0.detail) == (
        "model",
        "model-a",
        "provider_error",
        "RuntimeError",
    )
    assert (s1.kind, s1.name, s1.outcome) == ("model", "model-b", "ok")
    assert first.calls[0]["model"] == "model-a"
    assert second.calls[0]["model"] == "model-b"


def test_next_turn_starts_again_from_the_first_provider():
    """AC-11: failover is per call; the next turn tries the first provider again."""
    first = FakeClient([RuntimeError("down"), response(content="Back.")])
    second = FakeClient([response(tool_calls=[tool_call("call_1", "echo", {"text": "x"})])])
    result, _ = run([provider(first, model="model-a"), provider(second, model="model-b")])

    assert len(first.calls) == 2
    assert len(second.calls) == 1
    assert result.answer == "Back."
    assert result.stop_reason == "answer"
    assert [(s.kind, s.name, s.outcome) for s in result.steps] == [
        ("model", "model-a", "provider_error"),
        ("model", "model-b", "ok"),
        ("tool", "echo", "ok"),
        ("model", "model-a", "ok"),
    ]


def test_every_provider_failing_stops_with_provider_error():
    """AC-11: when every provider fails, the stop reason is `provider_error`."""
    first = FakeClient([RuntimeError("down")])
    second = FakeClient([ConnectionError("also down")])
    result, _ = run([provider(first, model="model-a"), provider(second, model="model-b")])

    assert result.stop_reason == "provider_error"
    assert result.answer == STOPPED_ANSWER
    assert [(s.name, s.outcome, s.detail) for s in result.steps] == [
        ("model-a", "provider_error", "RuntimeError"),
        ("model-b", "provider_error", "ConnectionError"),
    ]


# ---------------------------------------------------------------------------
# AC-12
# ---------------------------------------------------------------------------


def test_inputs_are_not_modified_and_steps_are_in_order():
    """AC-12: `messages` and its dicts are unchanged; steps are in the order they happened."""
    messages = copy.deepcopy(MESSAGES)
    dicts_before = list(messages)
    snapshot = copy.deepcopy(messages)
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "echo", {"text": "a"})]),
            response(
                tool_calls=[
                    tool_call("call_2", "nope", {}),
                    tool_call("call_3", "echo", {"text": "b"}),
                ]
            ),
            response(content="Done."),
        ]
    )

    result = run_agent(
        messages=messages,
        tools=[ECHO, ANSWER],
        providers=[provider(client)],
        context=AgentContext(),
        clock=fixed_clock,
    )

    assert messages == snapshot
    assert len(messages) == len(dicts_before)
    for original, now in zip(dicts_before, messages, strict=True):
        assert original is now
    assert [(s.kind, s.name, s.outcome) for s in result.steps] == [
        ("model", "model-a", "ok"),
        ("tool", "echo", "ok"),
        ("model", "model-a", "ok"),
        ("tool", "nope", "unknown_tool"),
        ("tool", "echo", "ok"),
        ("model", "model-a", "ok"),
    ]


# ---------------------------------------------------------------------------
# AC-13
# ---------------------------------------------------------------------------


def test_tool_schema_matches_the_documented_shape():
    """AC-13: Tool.schema() for echo is the documented function-tool dict."""
    assert ECHO.schema() == {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo the text back.",
            "parameters": EchoArgs.model_json_schema(),
        },
    }
