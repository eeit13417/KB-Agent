"""Tests for the LangGraph agent engine.

Spec: docs/specs/langgraph-engine.md

The parity tests (AC-1 to AC-17) run one scenario on each engine, with fresh, identically
scripted fake clients and fake clocks, and require an equal AgentResult and an equal list of
recorded `chat.completions.create` keyword arguments.
"""

import collections
import copy
import dataclasses
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pydantic
import pytest

import app.agent
import app.agent.graph as graph
import app.agent.loop as loop
from app.agent.loop import STOPPED_ANSWER, AgentResult, Limits, Provider
from app.agent.tools import AgentContext, Tool, ToolError

REPO_ROOT = Path(__file__).resolve().parents[1]

# The reference engine, kept before any test replaces the module attribute (AC-19).
LOOP_RUN_AGENT = loop.run_agent


# --- helpers -----------------------------------------------------------------------------


def set_setting(monkeypatch, name: str, value) -> None:
    """Set a settings field for one test; fail without printing settings if it does not exist."""
    from app.config import settings

    if name not in type(settings).model_fields:
        pytest.fail(f"Settings has no field {name!r}")
    monkeypatch.setattr(settings, name, value)


def usage(prompt: int = 100, completion: int = 10, cached: int | None = None):
    details = SimpleNamespace(cached_tokens=cached) if cached is not None else None
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=details
    )


def tool_call(call_id: str, name: str, arguments, extra_content=None):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )
    if extra_content is not None:
        call.extra_content = extra_content
    return call


def response(content=None, calls=(), prompt=100, completion=10, cached=None):
    message = SimpleNamespace(
        role="assistant", content=content, tool_calls=list(calls) if calls else None
    )
    finish = "tool_calls" if calls else "stop"
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=message, finish_reason=finish)],
        usage=usage(prompt, completion, cached),
    )


def text(content: str = "The answer.", **kwargs):
    return response(content=content, **kwargs)


def calls(*tool_calls, **kwargs):
    return response(content=None, calls=tool_calls, **kwargs)


class FakeClient:
    """A scripted client: each create() returns, or raises, the next scripted item.

    When the script runs out, `repeat` (a function of the call number) gives the item.
    Every call's keyword arguments are deep-copied into the shared `record`.
    """

    def __init__(self, name: str, script, record: list, repeat=None):
        self.name = name
        self.script = list(script)
        self.record = record
        self.repeat = repeat
        self.count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.record.append((self.name, copy.deepcopy(kwargs)))
        self.count += 1
        if self.script:
            item = self.script.pop(0)
        elif self.repeat is not None:
            item = self.repeat(self.count)
        else:
            raise AssertionError(f"fake client {self.name} has no scripted response left")
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClock:
    """Moves forward by a fixed amount each time it is read."""

    def __init__(self, tick: float = 0.25):
        self.t = 0.0
        self.tick = tick

    def __call__(self) -> float:
        self.t += self.tick
        return self.t


class QueryArgs(pydantic.BaseModel):
    query: str


class StrictArgs(pydantic.BaseModel):
    count: int


@dataclass
class Scenario:
    messages: list[dict]
    tools: list[Tool]
    providers: list[Provider]
    limits: Limits
    clock: FakeClock
    record: list
    runs: collections.Counter = field(default_factory=collections.Counter)
    context: AgentContext = field(default_factory=lambda: AgentContext(user_id=7, last_user_message="hi"))


class Builder:
    """Builds a fresh scenario: tools whose handlers count their runs, and scripted providers."""

    def __init__(self):
        self.record: list = []
        self.runs: collections.Counter = collections.Counter()

    def tool(self, name: str, result="tool result", raises=None, args_model=QueryArgs, **flags) -> Tool:
        runs = self.runs

        def handler(args, context):
            runs[name] += 1
            if raises is not None:
                raise raises
            return result

        return Tool(
            name=name,
            description=f"The {name} tool.",
            args_model=args_model,
            handler=handler,
            **flags,
        )

    def provider(self, script, name="model-a", repeat=None, **kwargs) -> Provider:
        client = FakeClient(name, script, self.record, repeat=repeat)
        prices = {"input_per_million": 1.0, "output_per_million": 2.0}
        prices.update(kwargs)
        return Provider(client=client, model=name, **prices)

    def scenario(self, tools, providers, limits=Limits(), tick=0.25, messages=None) -> Scenario:
        if messages is None:
            messages = [
                {"role": "system", "content": "You are a support agent."},
                {"role": "user", "content": "hi"},
            ]
        return Scenario(
            messages=messages,
            tools=tools,
            providers=providers,
            limits=limits,
            clock=FakeClock(tick),
            record=self.record,
            runs=self.runs,
        )


@dataclass
class Run:
    result: AgentResult
    calls: list  # [(client name, kwargs)]
    runs: collections.Counter


def run_engine(engine, make) -> Run:
    sc = make()
    result = engine(sc.messages, sc.tools, sc.providers, sc.context, sc.limits, sc.clock)
    return Run(result=result, calls=list(sc.record), runs=sc.runs)


def run_both(make) -> Run:
    """Run the scenario on the loop engine, then on the graph engine; require them the same.

    Returns the graph engine's run.
    """
    expected = run_engine(LOOP_RUN_AGENT, make)
    actual = run_engine(graph.run_agent, make)
    assert isinstance(actual.result, AgentResult)
    assert actual.result == expected.result
    assert actual.calls == expected.calls
    assert actual.runs == expected.runs
    return actual


def kwargs_of(run: Run) -> list[dict]:
    return [kwargs for _, kwargs in run.calls]


def model_steps(result: AgentResult):
    return [s for s in result.steps if s.kind == "model"]


def tool_steps(result: AgentResult):
    return [s for s in result.steps if s.kind == "tool"]


@pytest.fixture
def no_retry_wait(monkeypatch):
    """Retries happen, but never sleep."""
    set_setting(monkeypatch, "llm_max_retries", 2)
    set_setting(monkeypatch, "llm_retry_base_s", 0.0)
    set_setting(monkeypatch, "llm_retry_max_s", 0.0)


def connection_error() -> Exception:
    return openai.APIConnectionError(request=httpx.Request("POST", "http://fake.invalid/v1"))


# --- scenarios ---------------------------------------------------------------------------


def answer_only():
    b = Builder()
    return b.scenario([b.tool("lookup")], [b.provider([text("Hello there.")])])


def one_tool_then_answer():
    b = Builder()
    return b.scenario(
        [b.tool("lookup", result="found it")],
        [b.provider([calls(tool_call("c1", "lookup", {"query": "wage"})), text("Done.")])],
    )


# --- AC-1 to AC-17: parity ---------------------------------------------------------------


def test_ac1_answer_without_tool_call():
    """AC-1: no tool call; the model answers in text."""
    run = run_both(answer_only)
    assert run.result.stop_reason == "answer"
    assert run.result.answer == "Hello there."
    assert len(run.calls) == 1


def test_ac2_one_ok_tool_then_answer():
    """AC-2: one ok tool call, then a text answer; the second call holds both messages."""
    run = run_both(one_tool_then_answer)
    assert run.result.stop_reason == "answer"
    assert run.result.answer == "Done."
    assert len(run.calls) == 2
    second = kwargs_of(run)[1]["messages"]
    assistant = [m for m in second if m.get("role") == "assistant" and m.get("tool_calls")]
    tool_messages = [m for m in second if m.get("role") == "tool"]
    assert len(assistant) == 1
    assert len(tool_messages) == 1
    assert tool_messages[0].get("tool_call_id") == "c1"
    assert "found it" in str(tool_messages[0].get("content"))


def test_ac3_terminal_tool():
    """AC-3: a terminal tool ends the run with its result as the answer."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("finish", result="Ticket T-1 created.", terminal=True)],
            [b.provider([calls(tool_call("c1", "finish", {"query": "x"}))])],
        )

    run = run_both(make)
    assert run.result.stop_reason == "terminal_tool"
    assert run.result.answer == "Ticket T-1 created."
    assert len(run.calls) == 1


def test_ac4_second_call_after_terminal_never_runs():
    """AC-4: two tool calls in one response, the first terminal: the second never runs."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("finish", result="ended", terminal=True), b.tool("other")],
            [
                b.provider(
                    [
                        calls(
                            tool_call("c1", "finish", {"query": "x"}),
                            tool_call("c2", "other", {"query": "y"}),
                        )
                    ]
                )
            ],
        )

    run = run_both(make)
    assert run.result.stop_reason == "terminal_tool"
    assert run.result.answer == "ended"
    assert run.runs["finish"] == 1
    assert run.runs["other"] == 0


def test_ac5_replaces_answer_tool():
    """AC-5: a replaces_answer tool's ok result becomes the answer over the model's text."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("search", result="Rule 2026-01: overtime.", replaces_answer=True)],
            [
                b.provider(
                    [calls(tool_call("c1", "search", {"query": "overtime"})), text("Model text.")]
                )
            ],
        )

    run = run_both(make)
    assert run.result.answer == "Rule 2026-01: overtime."


def test_ac6_side_effects_result_on_max_steps():
    """AC-6: a side_effects tool returns ok, then tools until max_steps: its result is the answer."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("act", result="Ticket T-9 created.", side_effects=True), b.tool("lookup")],
            [
                b.provider(
                    [calls(tool_call("c1", "act", {"query": "file"}))],
                    repeat=lambda n: calls(tool_call(f"c{n}", "lookup", {"query": "more"})),
                )
            ],
            limits=Limits(max_steps=3, max_cost_usd=1.0, timeout_s=1e6),
        )

    run = run_both(make)
    assert run.result.stop_reason == "max_steps"
    assert run.result.answer == "Ticket T-9 created."
    assert len(run.calls) == 3


def test_ac7_side_effects_refused_after_reads_external():
    """AC-7: after a reads_external tool returns ok, a side_effects tool is refused as not_allowed."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("fetch", result="external text", reads_external=True), b.tool("act", side_effects=True)],
            [
                b.provider(
                    [
                        calls(tool_call("c1", "fetch", {"query": "news"})),
                        calls(tool_call("c2", "act", {"query": "do it"})),
                        text("Finished."),
                    ]
                )
            ],
        )

    run = run_both(make)
    assert run.runs["fetch"] == 1
    assert run.runs["act"] == 0
    assert [s.outcome for s in tool_steps(run.result) if s.name == "act"] == ["not_allowed"]


def test_ac8_failed_tool_unavailable_afterwards():
    """AC-8: a tool raises ToolError; called again with other arguments, it is refused as unavailable."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("flaky", raises=ToolError("service down"))],
            [
                b.provider(
                    [
                        calls(tool_call("c1", "flaky", {"query": "a"})),
                        calls(tool_call("c2", "flaky", {"query": "b"})),
                        text("Sorry."),
                    ]
                )
            ],
        )

    run = run_both(make)
    assert run.runs["flaky"] == 1
    outcomes = [s.outcome for s in tool_steps(run.result)]
    assert len(outcomes) == 2
    assert outcomes[1] == "unavailable"


def test_ac9_unexpected_exception_is_error():
    """AC-9: an unexpected exception gives outcome "error" with its class name in detail."""

    class WeirdFailure(Exception):
        pass

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("broken", raises=WeirdFailure("boom"))],
            [b.provider([calls(tool_call("c1", "broken", {"query": "a"})), text("Sorry.")])],
        )

    run = run_both(make)
    steps = tool_steps(run.result)
    assert len(steps) == 1
    assert steps[0].outcome == "error"
    assert "WeirdFailure" in steps[0].detail


def test_ac10_invalid_calls_stop_the_run():
    """AC-10: unknown tool, non-JSON arguments, arguments failing the model: the third stops the run."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("strict", args_model=StrictArgs)],
            [
                b.provider(
                    [
                        calls(tool_call("c1", "no_such_tool", {"query": "a"})),
                        calls(tool_call("c2", "strict", "{not json")),
                        calls(tool_call("c3", "strict", {"count": "many"})),
                        text("never reached"),
                    ]
                )
            ],
            limits=Limits(max_steps=5, max_cost_usd=1.0, timeout_s=1e6, max_invalid_calls=2),
        )

    run = run_both(make)
    assert run.result.stop_reason == "invalid_calls"
    assert run.runs["strict"] == 0
    assert len(run.calls) == 3


def test_ac11_failover_to_second_provider():
    """AC-11: the first provider raises a non-retried error, the second answers."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [
                b.provider([], name="model-a", repeat=lambda n: RuntimeError("down")),
                b.provider([text("From B.")], name="model-b"),
            ],
        )

    run = run_both(make)
    steps = model_steps(run.result)
    assert [s.outcome for s in steps] == ["provider_error", "ok"]
    assert "RuntimeError" in steps[0].detail
    assert run.result.stop_reason == "answer"
    assert run.result.answer == "From B."


def test_ac11_both_providers_fail():
    """AC-11: both providers fail: stop_reason "provider_error"."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [
                b.provider([], name="model-a", repeat=lambda n: RuntimeError("down")),
                b.provider([], name="model-b", repeat=lambda n: ValueError("also down")),
            ],
        )

    run = run_both(make)
    assert run.result.stop_reason == "provider_error"


def test_ac12_retry_counted_on_step(no_retry_wait):
    """AC-12: a retried error, then an answer: retries is 1 on the model step."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [b.provider([connection_error(), text("After retry.")])],
        )

    run = run_both(make)
    steps = model_steps(run.result)
    assert len(steps) == 1
    assert steps[0].outcome == "ok"
    assert steps[0].retries == 1
    assert run.result.answer == "After retry."
    assert len(run.calls) == 2


def _always_tool(n):
    return calls(tool_call(f"c{n}", "lookup", {"query": f"q{n}"}))


def test_ac13_timeout():
    """AC-13: stops on timeout with STOPPED_ANSWER when nothing was kept."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [b.provider([], repeat=_always_tool)],
            limits=Limits(max_steps=50, max_cost_usd=1.0, timeout_s=5.0),
            tick=1.0,
        )

    run = run_both(make)
    assert run.result.stop_reason == "timeout"
    assert run.result.answer == STOPPED_ANSWER


def test_ac13_max_cost():
    """AC-13: stops on max_cost with STOPPED_ANSWER when nothing was kept."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [b.provider([], repeat=lambda n: calls(tool_call(f"c{n}", "lookup", {"query": "q"}), prompt=1000))],
            limits=Limits(max_steps=50, max_cost_usd=0.0025, timeout_s=1e6),
        )

    run = run_both(make)
    assert run.result.stop_reason == "max_cost"
    assert run.result.answer == STOPPED_ANSWER
    assert run.result.cost_usd >= 0.0025


def test_ac13_max_steps():
    """AC-13: stops on max_steps with STOPPED_ANSWER when nothing was kept."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [b.provider([], repeat=_always_tool)],
            limits=Limits(max_steps=2, max_cost_usd=1.0, timeout_s=1e6),
        )

    run = run_both(make)
    assert run.result.stop_reason == "max_steps"
    assert run.result.answer == STOPPED_ANSWER
    assert len(run.calls) == 2


def test_ac14_reasoning_effort_sent_on_every_call():
    """AC-14: a provider with reasoning_effort="none" sends it on every call."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [
                b.provider(
                    [calls(tool_call("c1", "lookup", {"query": "a"})), text("ok")],
                    reasoning_effort="none",
                )
            ],
        )

    run = run_both(make)
    assert len(run.calls) == 2
    assert all(kwargs.get("reasoning_effort") == "none" for kwargs in kwargs_of(run))


def test_ac14_reasoning_effort_none_never_sent():
    """AC-14: a provider with reasoning_effort None never sends the key."""
    run = run_both(one_tool_then_answer)
    assert len(run.calls) == 2
    assert all("reasoning_effort" not in kwargs for kwargs in kwargs_of(run))


def test_ac15_extra_content_sent_back_unchanged():
    """AC-15: a tool call's extra_content is sent back with it unchanged."""
    extra = {"google": {"thought_signature": "c2lnbmF0dXJl"}}

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [
                b.provider(
                    [calls(tool_call("c1", "lookup", {"query": "a"}, extra_content=extra)), text("ok")]
                )
            ],
        )

    run = run_both(make)
    second = kwargs_of(run)[1]["messages"]
    sent = [
        tc
        for m in second
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    ]
    assert len(sent) == 1
    assert sent[0]["extra_content"] == extra


def test_ac16_cached_tokens_priced_and_recorded():
    """AC-16: cached prompt tokens use the cached price, and the step records cached_tokens."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [
                b.provider(
                    [text("ok", prompt=1000, completion=100, cached=800)],
                    cached_input_per_million=0.1,
                )
            ],
        )

    run = run_both(make)
    steps = model_steps(run.result)
    assert steps[0].cached_tokens == 800
    full_price = (1000 * 1.0 + 100 * 2.0) / 1e6
    assert run.result.cost_usd < full_price


@pytest.mark.parametrize("max_steps", [20, 50])
def test_ac17_many_steps_without_recursion_error(max_steps):
    """AC-17: with max_steps=20 (and up to 50) and an ok tool every time, exactly that many model calls."""

    def make():
        b = Builder()
        return b.scenario(
            [b.tool("lookup")],
            [b.provider([], repeat=_always_tool)],
            limits=Limits(max_steps=max_steps, max_cost_usd=100.0, timeout_s=1e9),
        )

    run = run_both(make)
    assert run.result.stop_reason == "max_steps"
    assert len(run.calls) == max_steps
    assert run.runs["lookup"] == max_steps


# --- AC-18 to AC-20: the graph engine alone ----------------------------------------------


def test_ac18_callers_messages_unchanged():
    """AC-18: the caller's messages list is unchanged after graph.run_agent returns."""
    sc = one_tool_then_answer()
    original = sc.messages
    snapshot = copy.deepcopy(original)
    ids = [id(m) for m in original]
    graph.run_agent(original, sc.tools, sc.providers, sc.context, sc.limits, sc.clock)
    assert original == snapshot
    assert [id(m) for m in original] == ids


def test_ac19_graph_never_calls_loop_run_agent(monkeypatch):
    """AC-19: with loop.run_agent replaced by a function that raises, AC-1 and AC-2 still hold."""
    expected_1 = run_engine(LOOP_RUN_AGENT, answer_only)
    expected_2 = run_engine(LOOP_RUN_AGENT, one_tool_then_answer)

    def forbidden(*args, **kwargs):
        raise AssertionError("graph.run_agent called loop.run_agent")

    monkeypatch.setattr(loop, "run_agent", forbidden)

    actual_1 = run_engine(graph.run_agent, answer_only)
    actual_2 = run_engine(graph.run_agent, one_tool_then_answer)
    assert actual_1.result == expected_1.result
    assert actual_1.calls == expected_1.calls
    assert actual_1.result.stop_reason == "answer"
    assert actual_2.result == expected_2.result
    assert actual_2.calls == expected_2.calls
    assert actual_2.result.stop_reason == "answer"


def test_ac20_graph_has_model_and_tools_nodes():
    """AC-20: build_graph(...).get_graph().nodes includes "model" and "tools"."""
    sc = one_tool_then_answer()
    compiled = graph.build_graph(sc.tools, sc.providers, sc.context, sc.limits, sc.clock)
    nodes = compiled.get_graph().nodes
    assert "model" in nodes
    assert "tools" in nodes


# --- AC-21 to AC-25: settings and choosing the engine ------------------------------------


def test_ac21_agent_engine_defaults_to_loop(monkeypatch):
    """AC-21: Settings().agent_engine is "loop" with no environment variable."""
    from app.config import Settings

    monkeypatch.delenv("AGENT_ENGINE", raising=False)
    assert Settings(_env_file=None).agent_engine == "loop"


def test_ac21_agent_engine_rejects_other_values(monkeypatch):
    """AC-21: Settings(agent_engine="other") raises a pydantic ValidationError."""
    from app.config import Settings

    monkeypatch.delenv("AGENT_ENGINE", raising=False)
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None, agent_engine="other")


def test_ac22_agent_runner_follows_setting_at_each_call(monkeypatch):
    """AC-22: agent_runner() is loop.run_agent for "loop", graph.run_agent for "langgraph", read each call."""
    from app.agent.router import agent_runner

    set_setting(monkeypatch, "agent_engine", "loop")
    assert agent_runner() is loop.run_agent
    set_setting(monkeypatch, "agent_engine", "langgraph")
    assert agent_runner() is graph.run_agent
    set_setting(monkeypatch, "agent_engine", "loop")
    assert agent_runner() is loop.run_agent


def _routing_scenarios():
    from app.agent.router import ANSWER_TOOL, RAG_MARKER, answer_tool  # noqa: F401

    def build(kind: str):
        b = Builder()
        ticket = b.tool(
            "create_ticket", result="Ticket T-42 created.", terminal=True, side_effects=True
        )
        tools = [answer_tool(), ticket]
        if kind == "question":
            providers = [
                b.provider(
                    [calls(tool_call("r1", ANSWER_TOOL, {"question": "What is the minimum wage?"}))]
                )
            ]
        elif kind == "ticket":
            providers = [
                b.provider([calls(tool_call("r1", "create_ticket", {"query": "unpaid overtime"}))])
            ]
        else:
            providers = [b.provider([], repeat=lambda n: RuntimeError("down"))]
        return b, tools, providers

    return build


def _comparable(route):
    """A Route without step times: route_message uses the real clock, so seconds differ."""
    steps = [dataclasses.replace(s, seconds=0.0) for s in route.result.steps]
    return (
        route.kind,
        route.answer,
        route.result.answer,
        route.result.stop_reason,
        steps,
        route.result.cost_usd,
    )


@pytest.mark.parametrize(
    "kind, expected_route",
    [("question", "rag"), ("ticket", "agent"), ("provider_error", "rag")],
)
def test_ac23_route_message_same_on_both_engines(monkeypatch, kind, expected_route):
    """AC-23: route_message gives the same Route with "langgraph" as with "loop"."""
    from app.agent.router import route_message

    build = _routing_scenarios()
    limits = Limits(max_steps=3, max_cost_usd=0.01, timeout_s=1e6, max_invalid_calls=2)
    context = AgentContext(user_id=1, last_user_message="msg")
    query = {
        "question": "What is the federal minimum wage?",
        "ticket": "Please file a complaint about my unpaid overtime.",
        "provider_error": "What is the federal minimum wage?",
    }[kind]

    set_setting(monkeypatch, "agent_engine", "loop")
    b_loop, tools, providers = build(kind)
    loop_route = route_message(query, tools, providers, context, limits)

    graph_calls = []
    original_graph_run = graph.run_agent

    def spy(*args, **kwargs):
        graph_calls.append(1)
        return original_graph_run(*args, **kwargs)

    monkeypatch.setattr(graph, "run_agent", spy)
    set_setting(monkeypatch, "agent_engine", "langgraph")
    b_graph, tools, providers = build(kind)
    graph_route = route_message(query, tools, providers, context, limits)

    assert graph_calls, "route_message did not run the graph engine with agent_engine=langgraph"
    assert loop_route.kind == expected_route
    assert _comparable(graph_route) == _comparable(loop_route)
    assert b_graph.record == b_loop.record
    if kind == "ticket":
        assert graph_route.answer == "Ticket T-42 created."


def test_ac24_router_import_leaves_langgraph_out():
    """AC-24: in a fresh process, importing app.agent.router does not import langgraph."""
    code = (
        "import sys\n"
        "import app.agent.router\n"
        "loaded = [m for m in sys.modules if m == 'langgraph' or m.startswith('langgraph.')]\n"
        "print('LOADED:' + ','.join(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [l for l in proc.stdout.splitlines() if l.startswith("LOADED:")][-1]
    assert line == "LOADED:"


def test_ac25_missing_langgraph_raises_runtime_error(monkeypatch):
    """AC-25: with the graph engine's import failing, agent_runner() raises RuntimeError naming the fix."""
    from app.agent.router import agent_runner

    set_setting(monkeypatch, "agent_engine", "langgraph")
    monkeypatch.setitem(sys.modules, "app.agent.graph", None)  # import now raises ImportError
    monkeypatch.delattr(app.agent, "graph", raising=False)
    with pytest.raises(RuntimeError) as info:
        agent_runner()
    assert not isinstance(info.value, NotImplementedError)
    message = str(info.value)
    assert "langgraph" in message
    assert "uv sync" in message


# --- AC-26 to AC-28: evaluation ----------------------------------------------------------


@pytest.fixture
def eval_cache(monkeypatch, tmp_path):
    import eval.run_eval as run_eval

    monkeypatch.setattr(run_eval, "CACHE", tmp_path)
    monkeypatch.setattr(run_eval, "PAUSE", 0)
    before = collections.Counter(run_eval.NEW_CALLS)
    run_eval.NEW_CALLS.clear()
    yield run_eval
    run_eval.NEW_CALLS.clear()
    run_eval.NEW_CALLS.update(before)


def test_ac26_cache_miss_counts_one_new_call(eval_cache):
    """AC-26: cached_call on a key with no cache entry adds 1 to NEW_CALLS[kind]."""
    run_eval = eval_cache
    made = []

    def call():
        made.append(1)
        return {"answer": "fresh"}

    result = run_eval.cached_call("route", {"q": "miss"}, call)
    assert result == {"answer": "fresh"}
    assert made == [1]
    assert run_eval.NEW_CALLS["route"] == 1
    assert sum(run_eval.NEW_CALLS.values()) == 1

    # The same key again is a hit now: still 1.
    again = run_eval.cached_call("route", {"q": "miss"}, call)
    assert again == {"answer": "fresh"}
    assert made == [1]
    assert run_eval.NEW_CALLS["route"] == 1


def test_ac26_cache_hit_adds_nothing(eval_cache):
    """AC-26: cached_call on a key that has an entry adds nothing to NEW_CALLS."""
    run_eval = eval_cache
    payload = {"q": "hit"}
    path = run_eval.CACHE / "answer" / f"{run_eval.cache_key(payload)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"answer": "cached"}), encoding="utf-8")

    def call():
        raise AssertionError("a cache hit must not call")

    assert run_eval.cached_call("answer", payload, call) == {"answer": "cached"}
    assert sum(run_eval.NEW_CALLS.values()) == 0


def test_ac27_engine_flag():
    """AC-27: --engine accepts langgraph, defaults to loop, and rejects other values."""
    from eval.run_agent_eval import parse_args

    assert parse_args(["--label", "t"]).engine == "loop"
    assert parse_args(["--label", "t", "--engine", "langgraph"]).engine == "langgraph"
    assert parse_args(["--label", "t", "--engine", "loop"]).engine == "loop"
    with pytest.raises(SystemExit):
        parse_args(["--label", "t", "--engine", "other"])


def test_ac28_bench_returns_positive_times():
    """AC-28: bench returns n positive floats for each engine and scenario."""
    from eval.bench_engines import bench

    for run, scenario in ((loop.run_agent, "answer"), (graph.run_agent, "tool")):
        times = bench(run, scenario, 3)
        assert isinstance(times, list)
        assert len(times) == 3
        assert all(isinstance(t, float) and t > 0 for t in times)


def test_ac28_bench_rejects_unknown_scenario():
    """AC-28: bench(..., "other", 1) raises ValueError."""
    from eval.bench_engines import bench

    with pytest.raises(ValueError):
        bench(loop.run_agent, "other", 1)
