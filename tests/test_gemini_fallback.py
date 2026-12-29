"""Tests for Gemini as a second provider (docs/specs/gemini-fallback.md, AC-1 to AC-15).

Written by the test-writer agent from the spec alone. Every model is faked: no network.
The harness patterns are copied from tests/test_stream_stats.py,
tests/test_agent_loop_failover.py, tests/test_agent_chat_route.py and
tests/test_eval_repeats_runner.py.
"""

import copy
import dataclasses
import json
from types import SimpleNamespace

import httpx
import openai
import pydantic
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

import app.agent.router as router
import app.api.routes_chat as routes_chat
import app.llm as llm
import app.rag.generator as generator
import eval.run_eval as run_eval
from app.agent.loop import AgentResult, Limits, Provider, Step, run_agent
from app.agent.router import RAG_MARKER, Route
from app.agent.tools import AgentContext, Tool
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.llm import GEMINI_BASE_URL, gemini_client
from app.main import app
from app.rag.generator import AnswerStats, stream_answer
from app.rag.retriever import RetrievedChunk
from app.trace import cost_usd

GEMINI_MODEL = "gemini-3.5-flash-lite"
SIGNATURE = {"google": {"thought_signature": "sig"}}


# ---------------------------------------------------------------- shared helpers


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


def _clear_gemini_cache():
    clear = getattr(llm.gemini_client, "cache_clear", None)
    if clear is not None:
        clear()


@pytest.fixture
def fresh_gemini_client():
    _clear_gemini_cache()
    yield
    _clear_gemini_cache()


def _set_groq_key(monkeypatch):
    # default_providers() builds the Groq client; give it a dummy key so no .env is needed.
    if hasattr(settings, "groq_api_key"):
        monkeypatch.setattr(settings, "groq_api_key", "test-groq-key")


def _fields(obj) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


# ---------------------------------------------------------------- AC-1, AC-2


def test_no_key_no_client_and_one_provider(monkeypatch, fresh_gemini_client):
    """AC-1: with an empty gemini_api_key, gemini_client() is None and default_providers()
    holds only the Groq provider."""
    monkeypatch.setattr(settings, "gemini_api_key", "")
    _set_groq_key(monkeypatch)
    assert gemini_client() is None
    providers = router.default_providers()
    assert len(providers) == 1
    assert providers[0].model == settings.groq_model


def test_key_set_gives_cached_openai_client_and_two_providers(monkeypatch, fresh_gemini_client):
    """AC-2: with a key, gemini_client() is one openai.OpenAI on GEMINI_BASE_URL and
    default_providers() is [groq, gemini] with the Gemini model and prices 0.30 / 2.50."""
    monkeypatch.setattr(settings, "gemini_api_key", "test-gemini-key")
    _set_groq_key(monkeypatch)
    client = gemini_client()
    assert isinstance(client, openai.OpenAI)
    assert str(client.base_url) == GEMINI_BASE_URL
    assert client.api_key == "test-gemini-key"
    assert gemini_client() is client

    providers = router.default_providers()
    assert len(providers) == 2
    assert providers[0].model == settings.groq_model
    gemini = _fields(providers[1])
    # Derived from gemini_client() with our retry options (docs/specs/llm-retry.md, amendment 1).
    assert gemini["client"].api_key == client.api_key
    assert str(gemini["client"].base_url) == GEMINI_BASE_URL
    assert gemini["client"].max_retries == 0
    assert gemini["client"].timeout == settings.llm_timeout_s
    assert gemini["model"] == settings.gemini_model
    assert gemini["input_per_million"] == pytest.approx(0.30)
    assert gemini["output_per_million"] == pytest.approx(2.50)


# ---------------------------------------------------------------- agent loop (AC-3 to AC-5)

MESSAGES = [{"role": "user", "content": "Hello"}]


class LoopClient:
    """Returns or raises scripted entries in order; records a copy of each call's messages."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs.get("messages")))
        entry = self.script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        return entry


class AlwaysFails:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        raise RuntimeError("groq down")


def loop_reply(content=None, tool_calls=None, usage=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


_MISSING = object()


def echo_call(call_id, extra_content=_MISSING):
    function = SimpleNamespace(name="echo", arguments=json.dumps({"text": "again"}))
    call = SimpleNamespace(id=call_id, type="function", function=function)
    if extra_content is not _MISSING:
        call.extra_content = extra_content
    return call


class EchoArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)


ECHO = Tool(
    name="echo",
    description="Echo the text.",
    args_model=EchoArgs,
    handler=lambda args, context: "echo: " + args.text,
)


def _tool_call_dicts(messages):
    calls = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant" and message.get("tool_calls"):
            calls.extend(message["tool_calls"])
    return calls


def test_thought_signature_sent_back():
    """AC-3: a tool call's extra_content is sent back, unchanged, on the next turn."""
    client = LoopClient([
        loop_reply(tool_calls=[echo_call("call_1", copy.deepcopy(SIGNATURE))]),
        loop_reply(content="Done."),
    ])
    result = run_agent(
        MESSAGES, [ECHO], [Provider(client, GEMINI_MODEL, 0.0, 0.0)], AgentContext(), Limits(max_steps=5)
    )
    assert result.answer == "Done."
    assert len(client.calls) == 2
    sent = _tool_call_dicts(client.calls[1])
    assert len(sent) == 1
    assert sent[0]["extra_content"] == SIGNATURE


@pytest.mark.parametrize("extra", [_MISSING, None], ids=["no-attribute", "attribute-none"])
def test_groq_tool_call_dict_unchanged(extra):
    """AC-4: without extra_content, or with it None, the tool call dict has no extra_content key."""
    client = LoopClient([
        loop_reply(tool_calls=[echo_call("call_1", extra)]),
        loop_reply(content="Done."),
    ])
    result = run_agent(
        MESSAGES, [ECHO], [Provider(client, "groq-model", 0.0, 0.0)], AgentContext(), Limits(max_steps=5)
    )
    assert result.answer == "Done."
    sent = _tool_call_dicts(client.calls[1])
    assert len(sent) == 1
    assert "extra_content" not in sent[0]


def test_failover_to_gemini_on_every_turn():
    """AC-5: [failing, gemini_fake]: the reply comes from the second provider, the steps show
    provider_error then ok on each turn, and the cost is the second provider's."""
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
    first = AlwaysFails()
    second = LoopClient([
        loop_reply(tool_calls=[echo_call("call_1", copy.deepcopy(SIGNATURE))], usage=usage),
        loop_reply(content="Gemini answer.", usage=usage),
    ])
    providers = [Provider(first, "groq-model", 10.0, 10.0), Provider(second, GEMINI_MODEL, 0.30, 2.50)]
    result = run_agent(MESSAGES, [ECHO], providers, AgentContext(), Limits(max_steps=5))

    assert result.stop_reason == "answer"
    assert result.answer == "Gemini answer."
    model_outcomes = [s.outcome for s in result.steps if s.kind == "model"]
    assert model_outcomes == ["provider_error", "ok", "provider_error", "ok"]
    per_turn = 1000 * 0.30 / 1e6 + 100 * 2.50 / 1e6
    assert result.cost_usd == pytest.approx(2 * per_turn)
    # The second turn reached Gemini with the thought signature.
    assert _tool_call_dicts(second.calls[1])[0]["extra_content"] == SIGNATURE


# ---------------------------------------------------------------- the answer (AC-6 to AC-10)


class GroqDown(Exception):
    pass


class GeminiDown(Exception):
    pass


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


@pytest.fixture
def answer_env(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "groq")

    def install(groq_client, gemini):
        monkeypatch.setattr(generator, "get_client", lambda *a, **k: groq_client)
        monkeypatch.setattr(generator, "gemini_client", lambda: gemini, raising=False)

    return install


def _gemini_answers():
    return StreamClient([
        stream_chunk("C"),
        stream_chunk("D", SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)),
    ])


def _assert_gemini_answered(tokens, stats, groq, gemini):
    assert tokens == ["C", "D"]
    assert stats.model == settings.gemini_model
    assert stats.prompt_tokens == 100
    assert stats.completion_tokens == 20
    assert stats.queue_seconds is None
    assert len(gemini.calls) == 1
    call = gemini.calls[0]
    assert call["model"] == settings.gemini_model
    assert call["messages"] == groq.calls[0]["messages"]
    assert call["stream"] is True
    assert call["temperature"] == pytest.approx(0.2)
    assert call["stream_options"] == {"include_usage": True}


def _collect(stats):
    try:
        return list(stream_answer("What is overtime?", [make_chunk()], stats=stats))
    except GroqDown as error:
        pytest.fail(f"no fallback to Gemini: the Groq error was raised ({error!r})")


def test_groq_answers_and_gemini_is_not_called(answer_env):
    """AC-6: Groq's stream gives text: it is yielded, Gemini is not called, stats.model is Groq's."""
    groq = StreamClient([stream_chunk("A"), stream_chunk("B")])
    gemini = _gemini_answers()
    answer_env(groq, gemini)
    stats = AnswerStats()
    assert list(stream_answer("What is overtime?", [make_chunk()], stats=stats)) == ["A", "B"]
    assert gemini.calls == []
    assert stats.model == settings.groq_model


def test_groq_fails_at_once_gemini_answers(answer_env):
    """AC-7: creating Groq's stream raises: Gemini answers with the same messages and its usage."""
    groq = StreamClient(fail_at_once=GroqDown("rate limited"))
    gemini = _gemini_answers()
    answer_env(groq, gemini)
    stats = AnswerStats()
    tokens = _collect(stats)
    _assert_gemini_answered(tokens, stats, groq, gemini)


def test_groq_fails_before_text_gemini_answers(answer_env):
    """AC-8: Groq's stream yields an empty piece, then raises: Gemini answers, as in AC-7."""
    groq = StreamClient([stream_chunk(""), GroqDown("connection reset")])
    gemini = _gemini_answers()
    answer_env(groq, gemini)
    stats = AnswerStats()
    tokens = _collect(stats)
    _assert_gemini_answered(tokens, stats, groq, gemini)


def test_groq_fails_after_text_raises_without_fallback(answer_env):
    """AC-9: Groq yields "A" then raises: "A" is yielded, then that error; Gemini is not called."""
    error = GroqDown("dropped mid-answer")
    groq = StreamClient([stream_chunk("A"), error])
    gemini = _gemini_answers()
    answer_env(groq, gemini)
    stream = stream_answer("What is overtime?", [make_chunk()], stats=AnswerStats())
    assert next(stream) == "A"
    with pytest.raises(GroqDown) as raised:
        next(stream)
    assert raised.value is error
    assert gemini.calls == []


def test_no_gemini_client_raises_groq_error(answer_env):
    """AC-10: without a Gemini client, Groq failing at once raises its error."""
    error = GroqDown("revoked key")
    answer_env(StreamClient(fail_at_once=error), None)
    with pytest.raises(GroqDown) as raised:
        list(stream_answer("What is overtime?", [make_chunk()], stats=AnswerStats()))
    assert raised.value is error


def test_both_fail_raises_groq_error(answer_env):
    """AC-10: Groq and Gemini both fail at once: Gemini was tried, and the Groq error is raised."""
    error = GroqDown("revoked key")
    gemini = StreamClient(fail_at_once=GeminiDown("503 overloaded"))
    answer_env(StreamClient(fail_at_once=error), gemini)
    with pytest.raises(GroqDown) as raised:
        list(stream_answer("What is overtime?", [make_chunk()], stats=AnswerStats()))
    assert raised.value is error
    assert len(gemini.calls) == 1


# ---------------------------------------------------------------- /chat and the trace (AC-11, AC-12)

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
    Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
    Step(kind="tool", name="answer_regulation_question", outcome="ok", seconds=0.0,
         arguments={"question": QUESTION}),
]
RAG_ROUTE = Route("rag", "", AgentResult(RAG_MARKER, "terminal_tool", RAG_STEPS, ROUTING_COST))


def gemini_stream_answer(question, chunks, stats=None):
    if stats is not None:
        stats.prompt_tokens = 1_000_000
        stats.completion_tokens = 1_000_000
        stats.queue_seconds = None
        stats.model = settings.gemini_model
    yield from TOKENS


@pytest.fixture
def chat_env(monkeypatch):
    traces = []
    settle_calls = []

    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(settings, "input_per_million", 0.15)
    monkeypatch.setattr(settings, "output_per_million", 0.60)

    monkeypatch.setattr(routes_chat, "search", lambda *a, **k: list(CHAT_CHUNKS))
    monkeypatch.setattr(routes_chat, "stream_answer", gemini_stream_answer)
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
    yield SimpleNamespace(traces=traces, settle_calls=settle_calls)
    app.dependency_overrides.clear()


def _trace_value(trace, name):
    return trace[name] if isinstance(trace, dict) else getattr(trace, name)


def test_chat_trace_uses_gemini_model_and_prices(chat_env):
    """AC-11: a Gemini answer gives a trace with the Gemini model and cost 2.80, and settle
    receives 2.80 plus the routing cost."""
    response = TestClient(app).post("/api/chat", json={"question": QUESTION})
    assert response.status_code == 200
    assert len(chat_env.traces) == 1
    trace = chat_env.traces[0]
    assert _trace_value(trace, "model") == settings.gemini_model
    assert _trace_value(trace, "cost_usd") == pytest.approx(2.80)
    assert len(chat_env.settle_calls) == 1
    assert chat_env.settle_calls[0] == pytest.approx(2.80 + ROUTING_COST)


def test_cost_usd_prices_by_model(monkeypatch):
    """AC-12: no model or the Groq model uses the Groq prices (0.75); the Gemini model gives 2.80."""
    monkeypatch.setattr(settings, "input_per_million", 0.15)
    monkeypatch.setattr(settings, "output_per_million", 0.60)
    assert cost_usd(1_000_000, 1_000_000) == pytest.approx(0.75)
    assert cost_usd(1_000_000, 1_000_000, model=settings.groq_model) == pytest.approx(0.75)
    assert cost_usd(1_000_000, 1_000_000, model=settings.gemini_model) == pytest.approx(2.80)


# ---------------------------------------------------------------- evaluation (AC-13 to AC-15)


def _response(content: str):
    """A stand-in for a chat completion response (copied from test_eval_repeats_runner.py)."""
    message = SimpleNamespace(content=content, role="assistant")
    choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    resp = SimpleNamespace(choices=[choice], usage=usage, model="fake-model")
    resp.model_dump = lambda *a, **k: {
        "choices": [{"message": {"content": content, "role": "assistant"},
                     "finish_reason": "stop", "index": 0}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "model": "fake-model",
    }
    return resp


class EvalClient:
    def __init__(self, content="fake answer"):
        self.calls: list[dict] = []
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _response(self.content)


class RaisingClient:
    """A client that must not be called."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        raise AssertionError("this client must not be called")


@pytest.fixture
def eval_env(tmp_path, monkeypatch):
    """CACHE in a temp dir, sleep recorded, both clients replaced by fakes."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(run_eval, "CACHE", cache)
    monkeypatch.setattr(run_eval, "PAUSE", 0)
    sleeps: list[float] = []
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: sleeps.append(s))
    groq = EvalClient("groq answer")
    gemini = EvalClient("gemini answer")
    monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: groq)
    monkeypatch.setattr(run_eval, "gemini_client", lambda: gemini, raising=False)
    return SimpleNamespace(cache=cache, sleeps=sleeps, groq=groq, gemini=gemini, monkeypatch=monkeypatch)


def test_answer_with_gemini_has_its_own_cache(eval_env):
    """AC-13: answer(provider="gemini") calls the Gemini client with the Gemini model, a second
    call is cached, and answer() without provider calls Groq with a different cache entry."""
    question = "What is overtime?"
    chunks = [make_chunk()]

    run_eval.answer(question, chunks, provider="gemini")
    assert len(eval_env.gemini.calls) == 1
    assert eval_env.gemini.calls[0]["model"] == settings.gemini_model
    assert eval_env.groq.calls == []

    run_eval.answer(question, chunks, provider="gemini")
    assert len(eval_env.gemini.calls) == 1

    run_eval.answer(question, chunks)
    assert len(eval_env.groq.calls) == 1
    assert eval_env.groq.calls[0]["model"] != settings.gemini_model
    assert len(eval_env.gemini.calls) == 1


class DictResponse(dict):
    """A result usable both as a dict and as a response with model_dump()."""

    def model_dump(self, *args, **kwargs):
        return dict(self)


def _request():
    return httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")


def _scripted_call(script):
    calls = []

    def call():
        calls.append(1)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    return call, calls


def test_cached_call_openai_daily_rate_limit_stops(eval_env):
    """AC-14: an openai.RateLimitError mentioning PerDay raises StopRun without retrying."""
    error = openai.RateLimitError(
        "Quota exceeded for metric GenerateRequestsPerDay",
        response=httpx.Response(429, request=_request()),
        body=None,
    )
    call, calls = _scripted_call([error, DictResponse(ok=True)])
    with pytest.raises(run_eval.StopRun):
        run_eval.cached_call("answer", {"test": "daily-limit"}, call)
    assert len(calls) == 1


def test_cached_call_openai_server_error_is_retried(eval_env):
    """AC-14: an openai.InternalServerError (503) is retried, and the retry succeeds."""
    error = openai.InternalServerError(
        "The model is overloaded", response=httpx.Response(503, request=_request()), body=None
    )
    call, calls = _scripted_call([error, DictResponse(ok=True)])
    run_eval.cached_call("answer", {"test": "overloaded"}, call)
    assert len(calls) == 2


def test_cached_call_out_of_credits_stops(eval_env):
    """AC-14: an openai.APIStatusError with status 402 raises StopRun without retrying."""
    error = openai.APIStatusError(
        "Your prepaid credits are used up", response=httpx.Response(402, request=_request()), body=None
    )
    call, calls = _scripted_call([error, DictResponse(ok=True)])
    with pytest.raises(run_eval.StopRun):
        run_eval.cached_call("answer", {"test": "credits"}, call)
    assert len(calls) == 1


def _tool_call_completion(extra_content):
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "echo", "arguments": '{"text": "hi"}'}}
    if extra_content is not None:
        tool_call["extra_content"] = extra_content
    return ChatCompletion.model_validate({
        "id": "resp-1",
        "object": "chat.completion",
        "created": 0,
        "model": GEMINI_MODEL,
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


class RoutingClient:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


ROUTING_REQUEST = {
    "model": GEMINI_MODEL,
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


def _route(routing):
    response = routing.chat.completions.create(**copy.deepcopy(ROUTING_REQUEST))
    return response.choices[0].message.tool_calls[0]


def _strip_extra_content(value):
    if isinstance(value, dict):
        return {k: _strip_extra_content(v) for k, v in value.items() if k != "extra_content"}
    if isinstance(value, list):
        return [_strip_extra_content(v) for v in value]
    return value


def _rewrite_cache_without_extra_content(cache) -> int:
    """Remove every extra_content key from the JSON cache files; returns the files changed."""
    changed = 0
    for path in cache.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if "extra_content" not in text:
            continue
        try:
            path.write_text(json.dumps(_strip_extra_content(json.loads(text))), encoding="utf-8")
        except json.JSONDecodeError:
            lines = [json.dumps(_strip_extra_content(json.loads(line))) for line in text.splitlines() if line.strip()]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        changed += 1
    return changed


def test_cached_routing_uses_given_client_and_replays_extra_content(eval_env):
    """AC-15: CachedRouting(get_client=fake) calls fake()'s client; extra_content is cached
    and replayed as the attribute."""
    eval_env.monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: RaisingClient())
    fake = RoutingClient(_tool_call_completion(SIGNATURE))

    first = _route(run_eval.CachedRouting(get_client=lambda: fake))
    assert len(fake.calls) == 1
    assert first.extra_content == SIGNATURE

    untouched = RaisingClient()
    replayed = _route(run_eval.CachedRouting(get_client=lambda: untouched))
    assert untouched.calls == 0
    assert replayed.extra_content == SIGNATURE


def test_cached_routing_old_entry_replays_extra_content_none(eval_env):
    """AC-15: a tool call without extra_content replays with extra_content None, and so does an
    entry cached before this change (no extra_content key)."""
    eval_env.monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: RaisingClient())
    fake = RoutingClient(_tool_call_completion(SIGNATURE))
    _route(run_eval.CachedRouting(get_client=lambda: fake))
    assert len(fake.calls) == 1

    assert _rewrite_cache_without_extra_content(eval_env.cache) >= 1
    untouched = RaisingClient()
    replayed = _route(run_eval.CachedRouting(get_client=lambda: untouched))
    assert untouched.calls == 0
    assert replayed.extra_content is None


def test_cached_routing_tool_call_without_extra_content_replays_none(eval_env):
    """AC-15: a tool call that had no extra_content is cached as null and replays as None."""
    eval_env.monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: RaisingClient())
    fake = RoutingClient(_tool_call_completion(None))
    _route(run_eval.CachedRouting(get_client=lambda: fake))
    untouched = RaisingClient()
    replayed = _route(run_eval.CachedRouting(get_client=lambda: untouched))
    assert untouched.calls == 0
    assert replayed.extra_content is None
