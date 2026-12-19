"""Tests for recording and pricing prompt-cached tokens (docs/specs/prompt-caching.md, AC-1 to AC-16).

Written by the test-writer agent from the spec alone. Every model is faked: no network,
no database. The harness patterns (fake stream clients, /chat through TestClient with the
trace captured, eval's CACHE in a temp directory) are copied from tests/test_gemini_fallback.py.
"""

import copy
import json
import pathlib
from types import SimpleNamespace

import pydantic
import pytest
from fastapi.testclient import TestClient
from groq.types import CompletionUsage as GroqUsage
from openai.types.chat import ChatCompletion

import app.agent.router as router
import app.api.routes_chat as routes_chat
import app.rag.generator as generator
import eval.run_agent_eval as run_agent_eval
import eval.run_eval as run_eval
from app.agent.loop import AgentResult, Limits, Provider, Step, run_agent
from app.agent.router import RAG_MARKER, Route
from app.agent.tools import AgentContext, Tool
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.llm import cached_prompt_tokens
from app.main import app
from app.rag.generator import AnswerStats, build_messages, stream_answer
from app.rag.retriever import RetrievedChunk
from app.trace import cost_usd
from eval.metrics import query_cost

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "prompt-caching" / "groq_usage.json"
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.5-flash-lite"
_MISSING = object()


def load_usage(name: str) -> GroqUsage:
    """A usage object exactly as the groq SDK builds it from the probe's response."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return GroqUsage.model_validate(data[name])


@pytest.fixture
def prices(monkeypatch):
    """Pin every price and model name, so a developer's .env cannot change the expectations."""
    monkeypatch.setattr(settings, "groq_model", GROQ_MODEL)
    monkeypatch.setattr(settings, "gemini_model", GEMINI_MODEL)
    monkeypatch.setattr(settings, "input_per_million", 0.15)
    monkeypatch.setattr(settings, "output_per_million", 0.60)
    monkeypatch.setattr(settings, "cached_input_per_million", 0.075)
    monkeypatch.setattr(settings, "gemini_input_per_million", 0.30)
    monkeypatch.setattr(settings, "gemini_output_per_million", 2.50)


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        title="29 CFR Part 778",
        chapter="Subpart B",
        article_no="§ 778.107",
        content="Overtime is paid at one and one-half times the regular rate.",
        source_url="https://www.ecfr.gov/current/title-29/part-778",
        distance=0.2,
        status="current",
    )


# ---------------------------------------------------------------- AC-1: reading the usage


@pytest.mark.parametrize(
    "usage, expected",
    [
        (SimpleNamespace(prompt_tokens=3000, prompt_tokens_details=SimpleNamespace(cached_tokens=512)), 512),
        (SimpleNamespace(prompt_tokens=3000, prompt_tokens_details=None), 0),
        (SimpleNamespace(prompt_tokens=3000), 0),
        (None, 0),
    ],
    ids=["cached-512", "details-none", "no-details-attribute", "usage-none"],
)
def test_ac1_cached_prompt_tokens_simple_namespace(usage, expected):
    """AC-1: 512 when reported; 0 for details None, no details attribute, and usage None."""
    assert cached_prompt_tokens(usage) == expected


@pytest.mark.parametrize(
    "details",
    [SimpleNamespace(cached_tokens=None), SimpleNamespace()],
    ids=["cached-tokens-none", "cached-tokens-missing"],
)
def test_ac1_cached_tokens_none_or_missing_is_zero(details):
    """AC-1 (contract): cached_tokens None or missing gives 0, without raising."""
    assert cached_prompt_tokens(SimpleNamespace(prompt_tokens=10, prompt_tokens_details=details)) == 0


def test_ac1_real_groq_usage_from_fixture():
    """AC-1: on the groq SDK's own usage objects from the probe: 2304 cached, and 0 when
    prompt_tokens_details is null."""
    assert cached_prompt_tokens(load_usage("cached")) == 2304
    assert cached_prompt_tokens(load_usage("not_cached")) == 0


# ---------------------------------------------------------------- AC-2 to AC-4: cost_usd


def test_ac2_groq_cost_discounts_cached_tokens(prices):
    """AC-2: 2,362 prompt, 2,304 cached, 20 completion on Groq: uncached at 0.15, cached at
    0.075, completion at 0.60."""
    expected = 58 * 0.15 / 1e6 + 2304 * 0.075 / 1e6 + 20 * 0.60 / 1e6
    assert cost_usd(2362, 20, model=GROQ_MODEL, cached_tokens=2304) == pytest.approx(expected, rel=1e-9)


def test_ac2_groq_cost_from_fixture_usage(prices):
    """AC-2: end to end on the probe's usage: read the cached tokens, then price them."""
    usage = load_usage("cached")
    cost = cost_usd(
        usage.prompt_tokens, usage.completion_tokens, model=GROQ_MODEL,
        cached_tokens=cached_prompt_tokens(usage),
    )
    assert cost == pytest.approx(58 * 0.15 / 1e6 + 2304 * 0.075 / 1e6 + 20 * 0.60 / 1e6, rel=1e-9)


def test_ac2_cached_more_than_prompt_is_capped(prices):
    """AC-2 (contract): cached_tokens greater than prompt_tokens is treated as prompt_tokens."""
    assert cost_usd(100, 0, model=GROQ_MODEL, cached_tokens=200) == pytest.approx(100 * 0.075 / 1e6, rel=1e-9)


def test_ac3_gemini_ignores_cached_tokens(prices):
    """AC-3: the same tokens on settings.gemini_model are all priced at 0.30 / 2.50.
    (Regression: Gemini pricing is unchanged by this spec, so this may pass on the stub.)"""
    expected = 2362 * 0.30 / 1e6 + 20 * 2.50 / 1e6
    assert cost_usd(2362, 20, model=GEMINI_MODEL, cached_tokens=2304) == pytest.approx(expected, rel=1e-9)


def test_ac3_gemini_cost_from_fixture_usage(prices):
    """AC-3: end to end on the probe's usage read through cached_prompt_tokens, priced on Gemini:
    no discount."""
    usage = load_usage("cached")
    cost = cost_usd(
        usage.prompt_tokens, usage.completion_tokens, model=GEMINI_MODEL,
        cached_tokens=cached_prompt_tokens(usage),
    )
    assert cost == pytest.approx(2362 * 0.30 / 1e6 + 20 * 2.50 / 1e6, rel=1e-9)


@pytest.mark.parametrize("model", [None, GROQ_MODEL, GEMINI_MODEL])
@pytest.mark.parametrize("cached", [None, 0])
def test_ac4_none_or_zero_cached_equals_old_result(prices, model, cached):
    """AC-4: cached_tokens None or 0 gives the result without the argument.
    (Regression: passes on the stub.)"""
    assert cost_usd(2362, 20, model=model, cached_tokens=cached) == pytest.approx(
        cost_usd(2362, 20, model=model), rel=1e-12
    )
    assert cost_usd(None, 20, model=model, cached_tokens=cached) is None
    assert cost_usd(2362, None, model=model, cached_tokens=cached) is None


# ---------------------------------------------------------------- AC-5, AC-6: stream_answer


def stream_chunk(text, usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=usage)


class StreamClient:
    """Fake streaming client. `script` items are chunks or exceptions raised mid-stream;
    `fail_at_once` makes create() itself raise."""

    def __init__(self, script=(), fail_at_once=None):
        self.script = list(script)
        self.fail_at_once = fail_at_once
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *args, **kwargs):
        self.calls.append(kwargs)
        if self.fail_at_once is not None:
            raise self.fail_at_once
        return self._stream()

    def _stream(self):
        for item in self.script:
            if isinstance(item, BaseException):
                raise item
            yield item


class GroqDown(Exception):
    pass


@pytest.fixture
def answer_env(monkeypatch, prices):
    monkeypatch.setattr(settings, "llm_provider", "groq")

    def install(groq_client, gemini=None):
        monkeypatch.setattr(generator, "get_client", lambda *a, **k: groq_client)
        monkeypatch.setattr(generator, "gemini_client", lambda: gemini, raising=False)

    return install


def groq_usage(prompt_tokens, completion_tokens, details):
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        queue_time=0.01,
        prompt_tokens_details=details,
    )


def run_stream(stats):
    return list(stream_answer("What is overtime?", [make_chunk()], stats=stats))


def test_ac5_groq_stream_reports_512_cached(answer_env):
    """AC-5: the last chunk's usage reports 3,000 prompt tokens with 512 cached: stats.cached_tokens == 512."""
    usage = groq_usage(3000, 50, SimpleNamespace(cached_tokens=512))
    answer_env(StreamClient([stream_chunk("A"), stream_chunk("B"), stream_chunk(None, usage)]))
    stats = AnswerStats()
    assert run_stream(stats) == ["A", "B"]
    assert stats.prompt_tokens == 3000
    assert stats.cached_tokens == 512


def test_ac5_details_none_is_zero_and_no_usage_stays_none(answer_env):
    """AC-5: usage with prompt_tokens_details None gives 0; a stream without usage leaves None."""
    usage = groq_usage(3000, 50, None)
    answer_env(StreamClient([stream_chunk("A"), stream_chunk(None, usage)]))
    stats = AnswerStats()
    run_stream(stats)
    assert stats.cached_tokens == 0

    answer_env(StreamClient([stream_chunk("A"), stream_chunk("B")]))
    stats = AnswerStats()
    run_stream(stats)
    assert stats.prompt_tokens is None
    assert stats.cached_tokens is None


@pytest.mark.parametrize("name, expected", [("cached", 2304), ("not_cached", 0)])
def test_ac5_stream_with_fixture_usage(answer_env, name, expected):
    """AC-5: end to end with the groq SDK's usage objects from the probe on the last chunk."""
    usage = load_usage(name)
    answer_env(StreamClient([stream_chunk("A"), stream_chunk(None, usage)]))
    stats = AnswerStats()
    assert run_stream(stats) == ["A"]
    assert stats.prompt_tokens == 2362
    assert stats.cached_tokens == expected


def test_ac6_gemini_fallback_takes_gemini_value(answer_env):
    """AC-6: Groq reports 512 cached then raises before any text; Gemini answers with usage
    without prompt_tokens_details: stats.cached_tokens == 0 and stats.model is Gemini's."""
    groq_partial = groq_usage(3000, 0, SimpleNamespace(cached_tokens=512))
    groq = StreamClient([stream_chunk("", groq_partial), GroqDown("connection reset")])
    gemini = StreamClient([
        stream_chunk("C"),
        stream_chunk("D", SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)),
    ])
    answer_env(groq, gemini)
    stats = AnswerStats()
    try:
        tokens = run_stream(stats)
    except GroqDown as error:
        pytest.fail(f"no fallback to Gemini: {error!r}")
    assert tokens == ["C", "D"]
    assert stats.model == settings.gemini_model
    assert stats.cached_tokens == 0


def test_ac6_gemini_fails_at_once_path(answer_env):
    """AC-6: Groq fails when the stream is created; Gemini's usage without details gives 0."""
    groq = StreamClient(fail_at_once=GroqDown("rate limited"))
    gemini = StreamClient([
        stream_chunk("C", SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)),
    ])
    answer_env(groq, gemini)
    stats = AnswerStats()
    run_stream(stats)
    assert stats.model == settings.gemini_model
    assert stats.cached_tokens == 0


# ---------------------------------------------------------------- AC-7 to AC-9: the agent loop

MESSAGES = [{"role": "user", "content": "Hello"}]


class LoopClient:
    """Returns or raises scripted entries in order."""

    def __init__(self, script):
        self.script = list(script)
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        entry = self.script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        return entry


class AlwaysFails:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        raise RuntimeError("provider down")


def loop_reply(content=None, tool_calls=None, usage=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def loop_usage(prompt, completion, cached):
    details = None if cached is None else SimpleNamespace(cached_tokens=cached)
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
        prompt_tokens_details=details,
    )


class EchoArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)


ECHO = Tool(
    name="echo",
    description="Echo the text.",
    args_model=EchoArgs,
    handler=lambda args, context: "echo: " + args.text,
)


def echo_call(call_id):
    function = SimpleNamespace(name="echo", arguments=json.dumps({"text": "again"}))
    return SimpleNamespace(id=call_id, type="function", function=function)


def test_ac7_loop_prices_cached_tokens_and_records_them():
    """AC-7: provider 0.15 / 0.60 / cached 0.075, 1,000 prompt (512 cached) and 100 completion:
    cost 488 x 0.15 + 512 x 0.075 + 100 x 0.60 per million, model step cached_tokens 512."""
    client = LoopClient([loop_reply(content="Done.", usage=loop_usage(1000, 100, 512))])
    provider = Provider(client, "groq-model", 0.15, 0.60, cached_input_per_million=0.075)
    result = run_agent(MESSAGES, [ECHO], [provider], AgentContext(), Limits(max_steps=5))
    assert result.stop_reason == "answer"
    assert result.cost_usd == pytest.approx(488 * 0.15 / 1e6 + 512 * 0.075 / 1e6 + 100 * 0.60 / 1e6, rel=1e-9)
    model_steps = [s for s in result.steps if s.kind == "model"]
    assert len(model_steps) == 1
    assert model_steps[0].outcome == "ok"
    assert model_steps[0].cached_tokens == 512


def test_ac7_discounted_cost_is_checked_against_max_cost():
    """AC-7 (contract): the discounted cost is what is checked against max_cost_usd. A turn
    priced 1,000,000 x 1.0 in full but with all of it cached at 0 costs 0 and does not stop the loop."""
    client = LoopClient([
        loop_reply(tool_calls=[echo_call("call_1")], usage=loop_usage(1_000_000, 0, 1_000_000)),
        loop_reply(content="Done.", usage=loop_usage(1_000_000, 0, 1_000_000)),
    ])
    provider = Provider(client, "groq-model", 1.0, 0.0, cached_input_per_million=0.0)
    result = run_agent(MESSAGES, [ECHO], [provider], AgentContext(), Limits(max_steps=5, max_cost_usd=0.5))
    assert result.stop_reason == "answer"
    assert result.cost_usd == pytest.approx(0.0, abs=1e-12)


def test_ac7_cached_price_none_means_full_price_but_step_still_records():
    """AC-7 (contract): with cached_input_per_million None, cached tokens are priced at
    input_per_million; the ok model step still records its 512 cached tokens."""
    client = LoopClient([loop_reply(content="Done.", usage=loop_usage(1000, 100, 512))])
    provider = Provider(client, "groq-model", 0.15, 0.60, cached_input_per_million=None)
    result = run_agent(MESSAGES, [ECHO], [provider], AgentContext(), Limits(max_steps=5))
    assert result.cost_usd == pytest.approx(1000 * 0.15 / 1e6 + 100 * 0.60 / 1e6, rel=1e-9)
    assert result.steps[0].cached_tokens == 512


def test_ac7_no_usage_costs_zero_and_step_has_zero():
    """AC-7 (contract): an ok model step whose response has no usage has cached_tokens 0 and costs 0."""
    client = LoopClient([loop_reply(content="Done.", usage=None)])
    provider = Provider(client, "groq-model", 0.15, 0.60, cached_input_per_million=0.075)
    result = run_agent(MESSAGES, [ECHO], [provider], AgentContext(), Limits(max_steps=5))
    assert result.cost_usd == pytest.approx(0.0, abs=1e-12)
    assert result.steps[0].outcome == "ok"
    assert result.steps[0].cached_tokens == 0


def test_ac8_four_positional_provider_prices_all_input_at_full():
    """AC-8: a provider built with four positional arguments prices all 1,000 input tokens at 0.15.
    (Regression: passes on the stub.)"""
    client = LoopClient([loop_reply(content="Done.", usage=loop_usage(1000, 100, 512))])
    provider = Provider(client, "groq-model", 0.15, 0.60)
    result = run_agent(MESSAGES, [ECHO], [provider], AgentContext(), Limits(max_steps=5))
    assert result.cost_usd == pytest.approx(1000 * 0.15 / 1e6 + 100 * 0.60 / 1e6, rel=1e-9)


def test_ac9_failover_step_values():
    """AC-9: the first provider raises, the second returns usage with 0 cached: provider_error
    steps have None, ok steps 0, tool steps None."""
    second = LoopClient([
        loop_reply(tool_calls=[echo_call("call_1")], usage=loop_usage(1000, 100, 0)),
        loop_reply(content="Done.", usage=loop_usage(1000, 100, 0)),
    ])
    providers = [
        Provider(AlwaysFails(), "groq-model", 0.15, 0.60, cached_input_per_million=0.075),
        Provider(second, "gemini-model", 0.30, 2.50),
    ]
    result = run_agent(MESSAGES, [ECHO], providers, AgentContext(), Limits(max_steps=5))
    assert result.stop_reason == "answer"
    errors = [s for s in result.steps if s.kind == "model" and s.outcome == "provider_error"]
    oks = [s for s in result.steps if s.kind == "model" and s.outcome == "ok"]
    tools = [s for s in result.steps if s.kind == "tool"]
    assert len(errors) == 2 and len(oks) == 2 and len(tools) == 1
    assert [s.cached_tokens for s in oks] == [0, 0]
    assert all(s.cached_tokens is None for s in errors)
    assert all(s.cached_tokens is None for s in tools)


# ---------------------------------------------------------------- AC-10: default_providers


def test_ac10_default_providers_cached_prices(monkeypatch, prices):
    """AC-10: Groq's provider has settings.cached_input_per_million; Gemini's has None."""
    monkeypatch.setattr(settings, "cached_input_per_million", 0.0421)
    groq_client, gemini = object(), object()
    monkeypatch.setattr(router, "get_client", lambda *a, **k: groq_client)
    monkeypatch.setattr(router, "gemini_client", lambda: None)
    providers = router.default_providers()
    assert len(providers) == 1
    assert providers[0].cached_input_per_million == pytest.approx(0.0421)

    monkeypatch.setattr(router, "gemini_client", lambda: gemini)
    providers = router.default_providers()
    assert len(providers) == 2
    assert providers[0].model == settings.groq_model
    assert providers[0].cached_input_per_million == pytest.approx(0.0421)
    assert providers[1].client is gemini
    assert providers[1].cached_input_per_million is None


# ---------------------------------------------------------------- AC-11, AC-12: /chat and the trace

QUESTION = "What is the overtime salary threshold?"
TOKENS = ["The threshold ", "is $684 ", "per week."]
ROUTING_COST = 0.002
USER_ID = 7
CHAT_CHUNKS = [
    RetrievedChunk(
        title="29 CFR Part 541",
        chapter="Subpart G",
        article_no="§ 541.600",
        content="An employee must be compensated on a salary basis...",
        source_url="https://www.ecfr.gov/current/title-29/part-541",
        distance=0.21,
        status="current",
    ),
]
RAG_STEPS = [
    Step(kind="model", name="groq-model", outcome="provider_error", seconds=0.1, detail="RuntimeError"),
    Step(kind="model", name="gemini-model", outcome="ok", seconds=0.25, cached_tokens=512),
    Step(kind="tool", name="answer_regulation_question", outcome="ok", seconds=0.0,
         arguments={"question": QUESTION}),
]
RAG_ROUTE = Route("rag", "", AgentResult(RAG_MARKER, "terminal_tool", RAG_STEPS, ROUTING_COST))

AGENT_STEPS = [
    Step(kind="model", name="groq-model", outcome="ok", seconds=0.2, cached_tokens=512),
    Step(kind="tool", name="create_ticket", outcome="ok", seconds=0.05, arguments={"summary": "x"}),
    Step(kind="model", name="groq-model", outcome="ok", seconds=0.2, cached_tokens=0),
]
AGENT_ROUTE = Route("agent", "Your ticket is filed.", AgentResult("Your ticket is filed.", "answer", AGENT_STEPS, 0.003))


def cached_stream_answer(question, chunks, stats=None):
    if stats is not None:
        stats.prompt_tokens = 3000
        stats.completion_tokens = 100
        stats.queue_seconds = 0.01
        stats.model = settings.groq_model
        stats.cached_tokens = 512
    yield from TOKENS


@pytest.fixture
def chat_env(monkeypatch, prices):
    traces = []
    settle_calls = []

    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")

    monkeypatch.setattr(routes_chat, "search", lambda *a, **k: list(CHAT_CHUNKS))
    monkeypatch.setattr(routes_chat, "stream_answer", cached_stream_answer)
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "standalone_question", lambda question, previous: question)
    monkeypatch.setattr(routes_chat, "settle", lambda record_id, cost_usd: settle_calls.append(cost_usd))
    monkeypatch.setattr(routes_chat, "route_message", lambda *a, **k: RAG_ROUTE)
    monkeypatch.setattr(routes_chat, "build_tools", lambda session_factory: [])
    monkeypatch.setattr(routes_chat, "default_providers", lambda: [])

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=USER_ID, email="owner@example.com")
    yield SimpleNamespace(traces=traces, settle_calls=settle_calls, monkeypatch=monkeypatch)
    app.dependency_overrides.clear()


def _trace_value(trace, name):
    return trace[name] if isinstance(trace, dict) else getattr(trace, name)


def test_ac11_rag_trace_records_cached_tokens_and_discounted_cost(chat_env):
    """AC-11: the RAG answer reports 512 cached: trace cached_tokens 512, cost_usd discounted
    (answer alone), settle gets that plus routing, model steps carry cached_tokens, tool steps not."""
    response = TestClient(app).post("/api/chat", json={"question": QUESTION})
    assert response.status_code == 200
    assert len(chat_env.traces) == 1
    trace = chat_env.traces[0]
    answer_cost = 2488 * 0.15 / 1e6 + 512 * 0.075 / 1e6 + 100 * 0.60 / 1e6

    assert _trace_value(trace, "cached_tokens") == 512
    assert _trace_value(trace, "cost_usd") == pytest.approx(answer_cost, rel=1e-9)
    assert len(chat_env.settle_calls) == 1
    assert chat_env.settle_calls[0] == pytest.approx(answer_cost + ROUTING_COST, rel=1e-9)

    steps = _trace_value(trace, "agent_steps")
    model_steps = [s for s in steps if s["kind"] == "model"]
    tool_steps = [s for s in steps if s["kind"] == "tool"]
    assert len(model_steps) == 2 and len(tool_steps) == 1
    assert all("cached_tokens" in s for s in model_steps)
    assert [s["cached_tokens"] for s in model_steps] == [None, 512]
    assert all("cached_tokens" not in s for s in tool_steps)


def test_ac11_trace_cost_equals_cost_usd_with_cached(chat_env):
    """AC-11: the trace's cost_usd equals cost_usd(prompt, completion, model, cached_tokens=512)."""
    TestClient(app).post("/api/chat", json={"question": QUESTION})
    trace = chat_env.traces[0]
    expected = cost_usd(3000, 100, settings.groq_model, cached_tokens=512)
    assert expected == pytest.approx(2488 * 0.15 / 1e6 + 512 * 0.075 / 1e6 + 100 * 0.60 / 1e6, rel=1e-9)
    assert _trace_value(trace, "cost_usd") == pytest.approx(expected, rel=1e-9)


def test_ac12_agent_trace(chat_env):
    """AC-12: on the agent path the trace's cached_tokens is None and each model step in
    agent_steps has its own cached_tokens; tool steps have none."""
    chat_env.monkeypatch.setattr(routes_chat, "route_message", lambda *a, **k: AGENT_ROUTE)
    response = TestClient(app).post("/api/chat", json={"question": "Please file a complaint for me."})
    assert response.status_code == 200
    assert len(chat_env.traces) == 1
    trace = chat_env.traces[0]
    steps = _trace_value(trace, "agent_steps")
    model_steps = [s for s in steps if s["kind"] == "model"]
    tool_steps = [s for s in steps if s["kind"] == "tool"]
    assert [s.get("cached_tokens", _MISSING) for s in model_steps] == [512, 0]
    assert all("cached_tokens" not in s for s in tool_steps)
    assert _trace_value(trace, "cached_tokens") is None


# ---------------------------------------------------------------- AC-13, AC-14: evaluation caches


def completion(content="fake answer", cached=None, tool_calls=None):
    """A real openai ChatCompletion, with Groq's usage shape."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040}
    usage["prompt_tokens_details"] = None if cached is None else {"cached_tokens": cached}
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ChatCompletion.model_validate({
        "id": "resp-1",
        "object": "chat.completion",
        "created": 0,
        "model": GROQ_MODEL,
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": usage,
    })


class EvalClient:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class RaisingClient:
    """A client that must not be called."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        raise AssertionError("this client must not be called")


@pytest.fixture
def eval_env(tmp_path, monkeypatch, prices):
    """CACHE in a temp dir, no sleeping, the Groq client a fake that must not be called."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(run_eval, "CACHE", cache)
    monkeypatch.setattr(run_eval, "PAUSE", 0)
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: RaisingClient())
    monkeypatch.setattr(run_eval, "gemini_client", lambda: RaisingClient(), raising=False)
    return SimpleNamespace(cache=cache, monkeypatch=monkeypatch)


def _cache_files(cache, kind):
    return sorted((cache / kind).glob("*.json"))


def test_ac13_old_answer_entry_gives_none(eval_env):
    """AC-13: an answers entry cached before this spec (no "cached_tokens") is served with
    cached_tokens None and the same text, tokens and seconds; the cache key is unchanged."""
    question, chunks = "What is overtime?", [make_chunk()]
    payload = {"model": settings.groq_model, "messages": build_messages(question, chunks), "temperature": 0.2}
    old = {"text": "Old answer.", "prompt_tokens": 1234, "completion_tokens": 56, "seconds": 1.5}
    path = eval_env.cache / "answers" / f"{run_eval.cache_key(payload, 1)}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(old), encoding="utf-8")

    result = run_eval.answer(question, chunks, run=1)
    assert result["text"] == "Old answer."
    assert result["prompt_tokens"] == 1234
    assert result["completion_tokens"] == 56
    assert result["seconds"] == pytest.approx(1.5)
    assert "cached_tokens" in result
    assert result["cached_tokens"] is None


def test_ac13_fresh_answer_stores_cached_tokens(eval_env):
    """AC-13: a fresh call reporting 512 cached: the new entry stores 512 and the result has 512."""
    client = EvalClient(completion("Fresh answer.", cached=512))
    eval_env.monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: client)
    result = run_eval.answer("What is overtime?", [make_chunk()], run=4)
    assert len(client.calls) == 1
    files = _cache_files(eval_env.cache, "answers")
    assert len(files) == 1
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert entry.get("cached_tokens", _MISSING) == 512
    assert result.get("cached_tokens", _MISSING) == 512
    assert result["text"] == "Fresh answer."


def test_ac13_fresh_answer_without_details_stores_zero(eval_env):
    """AC-13 (contract): a fresh call with prompt_tokens_details null stores 0, read by cached_prompt_tokens."""
    client = EvalClient(completion("Fresh answer.", cached=None))
    eval_env.monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: client)
    result = run_eval.answer("What is overtime?", [make_chunk()], run=4)
    entry = json.loads(_cache_files(eval_env.cache, "answers")[0].read_text(encoding="utf-8"))
    assert entry.get("cached_tokens", _MISSING) == 0
    assert result.get("cached_tokens", _MISSING) == 0


def test_ac13_no_chunks_shortcut_has_zero(eval_env):
    """AC-13 (contract): the no-chunks short cut returns cached_tokens 0."""
    result = run_eval.answer("What is overtime?", [], run=1)
    assert result.get("cached_tokens", _MISSING) == 0


ROUTING_REQUEST = {
    "model": GROQ_MODEL,
    "messages": [{"role": "user", "content": "Please echo hi."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo the text.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    }],
}


def _route_call(routing):
    return routing.chat.completions.create(**copy.deepcopy(ROUTING_REQUEST))


def test_ac14_fresh_routing_stores_and_replays_cached_tokens(eval_env):
    """AC-14: a fresh routing call reporting 512: the entry stores 512 and the replay has
    usage.prompt_tokens_details.cached_tokens == 512."""
    fake = EvalClient(completion("Hello.", cached=512))
    first = _route_call(run_eval.CachedRouting(get_client=lambda: fake))
    assert len(fake.calls) == 1
    files = _cache_files(eval_env.cache, "route")
    assert len(files) == 1
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert entry.get("cached_tokens", _MISSING) == 512
    assert cached_prompt_tokens(first.usage) == 512

    untouched = RaisingClient()
    replayed = _route_call(run_eval.CachedRouting(get_client=lambda: untouched))
    assert untouched.calls == 0
    details = getattr(replayed.usage, "prompt_tokens_details", _MISSING)
    assert details is not _MISSING and details is not None
    assert details.cached_tokens == 512
    assert replayed.usage.prompt_tokens == 1000


def test_ac14_old_routing_entry_replays_details_none(eval_env):
    """AC-14: a routing entry cached before this spec (no "cached_tokens") replays with
    usage.prompt_tokens_details None; the cache key is unchanged."""
    fake = EvalClient(completion("Hello.", cached=512))
    _route_call(run_eval.CachedRouting(get_client=lambda: fake))
    files = _cache_files(eval_env.cache, "route")
    assert len(files) == 1
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    entry.pop("cached_tokens", None)
    files[0].write_text(json.dumps(entry), encoding="utf-8")

    untouched = RaisingClient()
    replayed = _route_call(run_eval.CachedRouting(get_client=lambda: untouched))
    assert untouched.calls == 0
    assert getattr(replayed.usage, "prompt_tokens_details", _MISSING) is None
    assert cached_prompt_tokens(replayed.usage) == 0


# ---------------------------------------------------------------- AC-15: --first-run


@pytest.mark.parametrize("runner", [run_eval, run_agent_eval], ids=["run_eval", "run_agent_eval"])
def test_ac15_parse_first_run(runner):
    """AC-15: --first-run 4 parses to 4, the default is 1, and 0 is rejected.
    (Parse-only: passes on the stub, which already has the option.)"""
    assert runner.parse_args(["--label", "x", "--first-run", "4", "--runs", "3"]).first_run == 4
    assert runner.parse_args(["--label", "x"]).first_run == 1
    with pytest.raises(SystemExit):
        runner.parse_args(["--label", "x", "--first-run", "0"])


class RecordingRouting:
    """Stands in for CachedRouting: records the run it is set to on each model call, and always
    chooses the answer tool."""

    def __init__(self):
        self.run = 1
        self.runs_seen: list[int] = []
        self.chat = SimpleNamespace(completions=self)
        self.reset()

    def reset(self):
        self.seconds = 0.0
        self.stop = None

    def create(self, **kwargs):
        self.runs_seen.append(self.run)
        function = SimpleNamespace(name="answer_regulation_question", arguments=json.dumps({"question": "q"}))
        call = SimpleNamespace(id="call_1", type="function", function=function)
        message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


ROUTING_MESSAGES = [{
    "id": "m01", "category": "question", "message": "What is the minimum wage?",
    "expected": "answer_regulation_question", "also_acceptable": "",
}]


def test_ac15_run_routing_numbers_runs_from_first_run():
    """AC-15: run_routing(messages, 2, routing, providers, first_run=4): rows' run values are 4
    and 5, and routing.run took 4 and 5."""
    routing = RecordingRouting()
    providers = [Provider(routing, "groq-model", 0.15, 0.60)]
    rows = run_agent_eval.run_routing(ROUTING_MESSAGES, 2, routing, providers, first_run=4)
    assert [r["run"] for r in rows] == [4, 5]
    assert routing.runs_seen == [4, 5]


def test_ac15_run_tools_numbers_runs_from_first_run():
    """AC-15 (contract): run_tools(..., first_run=4) numbers its runs 4 and 5 as well."""
    routing = RecordingRouting()
    providers = [Provider(routing, "groq-model", 0.15, 0.60)]
    rows = run_agent_eval.run_tools(ROUTING_MESSAGES, 2, routing, providers, first_run=4)
    assert [r["run"] for r in rows] == [4, 5]
    assert routing.runs_seen == [4, 5]


# ---------------------------------------------------------------- AC-16: query_cost


def test_ac16_defaults_unchanged():
    """AC-16: query_cost(1000, 100, 0.15, 0.60) is unchanged, and cached tokens with no cached
    price are priced in full. (Regression: passes on the stub.)"""
    assert query_cost(1000, 100, 0.15, 0.60) == pytest.approx(1000 * 0.15 / 1e6 + 100 * 0.60 / 1e6, rel=1e-12)
    assert query_cost(1000, 100, 0.15, 0.60, cached_tokens=512) == pytest.approx(
        1000 * 0.15 / 1e6 + 100 * 0.60 / 1e6, rel=1e-12
    )


def test_ac16_cached_formula_matches_loop():
    """AC-16: cached_tokens=512, cached_input_per_million=0.075 applies the AC-7 formula."""
    assert query_cost(1000, 100, 0.15, 0.60, cached_tokens=512, cached_input_per_million=0.075) == pytest.approx(
        488 * 0.15 / 1e6 + 512 * 0.075 / 1e6 + 100 * 0.60 / 1e6, rel=1e-9
    )
