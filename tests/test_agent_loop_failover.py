"""AC-20 of docs/specs/agent-loop.md (amendment 1): failover attempts do not count as steps.

Added in review, before the green commit, in a new file so the red-commit tests stay untouched.
"""

import json
from types import SimpleNamespace

import pydantic

from app.agent.loop import Limits, Provider, run_agent
from app.agent.tools import AgentContext, Tool

MESSAGES = [{"role": "user", "content": "Hello"}]


class FakeClient:
    """Returns or raises scripted entries in order; counts create calls."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        entry = self.script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        return entry


def reply(content=None, tool_calls=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def echo_call(call_id):
    function = SimpleNamespace(name="echo", arguments=json.dumps({"text": "again"}))
    return SimpleNamespace(id=call_id, type="function", function=function)


class EchoArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)


ECHO = Tool(
    name="echo",
    description="Echo the text.",
    args_model=EchoArgs,
    handler=lambda args, context: "echo: " + args.text,
)


def providers(first, second):
    return [Provider(first, "model-a", 0.0, 0.0), Provider(second, "model-b", 0.0, 0.0)]


def test_failover_within_one_step_still_answers():
    """AC-20: max_steps=1, the first provider fails, the second answers in the same turn."""
    first = FakeClient([RuntimeError("down")])
    second = FakeClient([reply(content="Hi.")])
    result = run_agent(MESSAGES, [ECHO], providers(first, second), AgentContext(), Limits(max_steps=1))
    assert result.stop_reason == "answer"
    assert result.answer == "Hi."
    assert first.calls + second.calls == 2


def test_max_steps_counts_turns_not_provider_attempts():
    """AC-20: max_steps=2 with a first provider that always fails: two turns, four attempts."""
    first = FakeClient([RuntimeError("down"), RuntimeError("down"), RuntimeError("down")])
    second = FakeClient(
        [reply(tool_calls=[echo_call("call_1")]), reply(tool_calls=[echo_call("call_2")]), reply(content="never")]
    )
    result = run_agent(MESSAGES, [ECHO], providers(first, second), AgentContext(), Limits(max_steps=2))
    assert result.stop_reason == "max_steps"
    assert first.calls == 2
    assert second.calls == 2
