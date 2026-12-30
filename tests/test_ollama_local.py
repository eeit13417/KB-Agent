"""Tests for local mode with Ollama (docs/specs/ollama-local.md, AC-1 to AC-25).

Written by the test-writer agent from the spec. Every model is faked: no network, no Ollama
server, no real key, and the evaluation cache is redirected to a temporary directory.

Settings values are always copied to local variables before an assert, so a failing assert
never shows the settings object itself.
"""

import dataclasses
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pydantic
import pytest
from fastapi.testclient import TestClient

import app.agent.router as router
import app.api.routes_chat as routes_chat
import app.llm as llm
import app.rag.condense as condense
import app.rag.generator as generator
import app.rag.hyde as hyde
import eval.run_agent_eval as run_agent_eval
import eval.run_eval as run_eval
from app.agent.loop import AgentResult, Limits, Provider, run_agent
from app.agent.router import ANSWER_TOOL, RAG_MARKER, ROUTER_LIMITS
from app.agent.tools import AgentContext, Tool
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.llm import local_mode, ollama_client
from app.main import app
from app.rag.condense import rewrite_question
from app.rag.generator import NO_ANSWER, AnswerStats, build_messages, stream_answer
from app.rag.hyde import hypothetical_passage
from app.rag.retriever import RetrievedChunk
from app.trace import cost_usd

REPO = Path(__file__).resolve().parents[1]
LOCAL_TIMEOUT = 77.0  # a distinctive ollama_timeout_s, unlike any llm_timeout_s

# Every module that may hold `ollama_client` by name; patched together so a fake is used
# however the implementation reaches it.
OLLAMA_MODULES = (llm, router, generator, condense, hyde, routes_chat)


# ---------------------------------------------------------------- shared helpers


def set_setting(monkeypatch, name, value):
    """monkeypatch.setattr on settings, only for a field that exists (a missing field would
    make pydantic print the whole settings object)."""
    if name not in type(settings).model_fields:
        pytest.fail(f"settings has no field {name}", pytrace=False)
    monkeypatch.setattr(settings, name, value)


def setting(name):
    """A settings value, read into a plain variable so asserts never show `settings`."""
    if name not in type(settings).model_fields:
        pytest.fail(f"settings has no field {name}", pytrace=False)
    return getattr(settings, name)


def local(monkeypatch):
    """Local mode with no Groq key."""
    set_setting(monkeypatch, "llm_provider", "ollama")
    set_setting(monkeypatch, "groq_api_key", "")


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


class Forbidden:
    """Stands in for a client factory that must not be called (get_client, gemini_client)."""

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError(f"{self.name}() must not be called")


def _timeout_value(timeout):
    if isinstance(timeout, httpx.Timeout):
        values = {timeout.connect, timeout.read, timeout.write, timeout.pool}
        return values.pop() if len(values) == 1 else timeout
    return timeout


class OptionsRecorder:
    """Records with_options() arguments and returns itself, so the fake keeps working."""

    def __init__(self):
        self.options: list[dict] = []

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self


def stream_chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=None)


def usage_chunk(prompt_tokens, completion_tokens):
    """The final chunk of a stream with include_usage: no choices, the usage only."""
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[], usage=usage)


class StreamClient(OptionsRecorder):
    """A fake streaming client. `script` items are chunks or exceptions raised mid-stream;
    `fail_at_once` makes create() itself raise."""

    def __init__(self, script=(), fail_at_once=None):
        super().__init__()
        self.script = list(script)
        self.fail_at_once = fail_at_once
        self.calls: list[dict] = []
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


class ReplyClient(OptionsRecorder):
    """A fake non-streaming client that replies with fixed text."""

    def __init__(self, content="  A rewritten text.  "):
        super().__init__()
        self.content = content
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(role="assistant", content=self.content, tool_calls=None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class Factory:
    """A client factory returning one fake; counts its calls."""

    def __init__(self, client):
        self.client = client
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.client


def patch_ollama(monkeypatch, client) -> Factory:
    factory = Factory(client)
    for module in OLLAMA_MODULES:
        monkeypatch.setattr(module, "ollama_client", factory, raising=False)
    return factory


def forbid_groq_and_gemini(monkeypatch):
    get_client = Forbidden("get_client")
    for module in (generator, router, condense, hyde):
        monkeypatch.setattr(module, "get_client", get_client, raising=False)
    return get_client


# ---------------------------------------------------------------- AC-1, AC-2: settings and model file

SETTINGS_TABLE = [
    ("llm_provider", str, "groq"),
    ("ollama_base_url", str, "http://localhost:11434/v1"),
    ("ollama_model", str, "kb-qwen3"),
    ("ollama_timeout_s", float, 120.0),
    ("ollama_router_thinking", bool, True),
]


@pytest.mark.parametrize(("name", "kind", "default"), SETTINGS_TABLE, ids=[row[0] for row in SETTINGS_TABLE])
def test_settings_fields_and_defaults(name, kind, default):
    """AC-1: the five settings fields exist with the types and defaults in the table."""
    fields = type(settings).model_fields
    assert name in fields, f"settings has no field {name}"
    field = fields[name]
    actual_default = field.default
    actual_type = field.annotation
    assert actual_type is kind
    assert actual_default == default


def test_modelfile_lines():
    """AC-2: ollama/Modelfile has FROM qwen3:8b and PARAMETER num_ctx 8192, and no
    PARAMETER temperature line."""
    path = REPO / "ollama" / "Modelfile"
    assert path.is_file(), "ollama/Modelfile does not exist"
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [tokens for tokens in lines if tokens]
    assert any(tokens[0].upper() == "FROM" and tokens[1:] == ["qwen3:8b"] for tokens in lines)
    assert any(
        tokens[0].upper() == "PARAMETER" and tokens[1:] == ["num_ctx", "8192"] for tokens in lines
    )
    assert not any(
        tokens[0].upper() == "PARAMETER" and len(tokens) > 1 and tokens[1].lower() == "temperature"
        for tokens in lines
    )


# ---------------------------------------------------------------- AC-3, AC-4: clients


def test_ollama_client_is_one_openai_on_the_base_url():
    """AC-3: ollama_client() is an openai.OpenAI on settings.ollama_base_url (trailing slash
    aside), with the placeholder key, and the same object on two calls."""
    base_url = setting("ollama_base_url")
    client = ollama_client()
    assert isinstance(client, openai.OpenAI)
    assert str(client.base_url).rstrip("/") == base_url.rstrip("/")
    assert client.api_key == "ollama"
    assert ollama_client() is client


def test_local_mode(monkeypatch):
    """AC-4: local_mode() is True with llm_provider "ollama" and False with "groq"."""
    set_setting(monkeypatch, "llm_provider", "ollama")
    assert local_mode() is True
    set_setting(monkeypatch, "llm_provider", "groq")
    assert local_mode() is False


# ---------------------------------------------------------------- AC-5 to AC-9: answers

QUESTION = "What is overtime?"


def _answer_client():
    return StreamClient([stream_chunk("Over"), stream_chunk("time."), usage_chunk(3500, 120)])


def test_local_answer_streams_from_ollama(monkeypatch):
    """AC-5: in local mode the answer streams from the Ollama client with the contract's
    arguments, and stats come from the stream's usage."""
    local(monkeypatch)
    forbid_groq_and_gemini(monkeypatch)
    client = _answer_client()
    patch_ollama(monkeypatch, client)
    model = setting("ollama_model")
    chunks = [make_chunk()]
    expected_messages = build_messages(QUESTION, chunks)

    stats = AnswerStats()
    tokens = list(stream_answer(QUESTION, chunks, stats=stats))

    assert tokens == ["Over", "time."]
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == model
    assert call["stream"] is True
    assert call["temperature"] == pytest.approx(0.2)
    assert call["reasoning_effort"] == "none"
    assert call["stream_options"] == {"include_usage": True}
    assert call["messages"] == expected_messages
    assert stats.prompt_tokens == 3500
    assert stats.completion_tokens == 120
    assert stats.cached_tokens == 0
    assert stats.queue_seconds is None
    assert stats.model == model


def test_local_answer_needs_no_groq_key(monkeypatch):
    """AC-6: in local mode with groq_api_key "", stream_answer works and never calls get_client."""
    local(monkeypatch)
    get_client = Forbidden("get_client")
    monkeypatch.setattr(generator, "get_client", get_client)
    patch_ollama(monkeypatch, _answer_client())

    tokens = list(stream_answer(QUESTION, [make_chunk()], stats=AnswerStats()))

    assert tokens == ["Over", "time."]
    assert get_client.calls == 0


class OllamaDown(Exception):
    pass


@pytest.mark.parametrize("where", ["at-create", "in-stream"])
def test_local_answer_error_is_raised_without_gemini(monkeypatch, where):
    """AC-7: in local mode, an Ollama error before any text is raised as it is, even with a
    Gemini key set, and no Gemini client is used."""
    local(monkeypatch)
    set_setting(monkeypatch, "gemini_api_key", "dummy-key")
    monkeypatch.setattr(generator, "get_client", Forbidden("get_client"))
    gemini = StreamClient([stream_chunk("Gemini text.")])
    gemini_factory = Factory(gemini)
    monkeypatch.setattr(generator, "gemini_client", gemini_factory)
    monkeypatch.setattr(llm, "gemini_client", gemini_factory)
    error = OllamaDown("model not found")
    if where == "at-create":
        client = StreamClient(fail_at_once=error)
    else:
        client = StreamClient([stream_chunk(""), error])
    patch_ollama(monkeypatch, client)

    with pytest.raises(OllamaDown) as raised:
        list(stream_answer(QUESTION, [make_chunk()], stats=AnswerStats()))
    assert raised.value is error
    assert gemini.calls == []


def test_local_answer_no_chunks_no_call(monkeypatch):
    """AC-8: in local mode, no chunks yields NO_ANSWER with no client call."""
    local(monkeypatch)
    forbid_groq_and_gemini(monkeypatch)
    client = _answer_client()
    factory = patch_ollama(monkeypatch, client)

    assert list(stream_answer(QUESTION, [], stats=AnswerStats())) == [NO_ANSWER]
    assert client.calls == []
    assert factory.calls == 0


def test_unknown_provider_still_raises(monkeypatch):
    """AC-9: llm_provider "openai" still raises ValueError."""
    set_setting(monkeypatch, "llm_provider", "openai")
    with pytest.raises(ValueError):
        list(stream_answer(QUESTION, [make_chunk()], stats=AnswerStats()))


# ---------------------------------------------------------------- AC-10 to AC-14: routing


def _fields(obj) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


@pytest.fixture
def local_router(monkeypatch):
    """Local mode, no Groq key, a Gemini key set, and Groq's get_client forbidden."""
    local(monkeypatch)
    set_setting(monkeypatch, "gemini_api_key", "dummy-key")
    get_client = Forbidden("get_client")
    monkeypatch.setattr(router, "get_client", get_client)
    monkeypatch.setattr(router, "gemini_client", lambda: ReplyClient("gemini"))
    return get_client


def test_local_default_providers_one_ollama_provider(local_router):
    """AC-10: in local mode default_providers() is one provider with the Ollama model, prices
    0.0, no cached price and reasoning_effort None, even with a Gemini key and no Groq key."""
    model = setting("ollama_model")
    providers = router.default_providers()
    assert len(providers) == 1
    provider = _fields(providers[0])
    assert provider["model"] == model
    assert provider["input_per_million"] == 0.0
    assert provider["output_per_million"] == 0.0
    assert provider["cached_input_per_million"] is None
    assert provider["reasoning_effort"] is None
    assert local_router.calls == 0


def test_local_default_providers_without_thinking(monkeypatch, local_router):
    """AC-10: with ollama_router_thinking False, the provider's reasoning_effort is "none"."""
    set_setting(monkeypatch, "ollama_router_thinking", False)
    providers = router.default_providers()
    assert len(providers) == 1
    assert providers[0].reasoning_effort == "none"
    assert local_router.calls == 0


@pytest.mark.parametrize("gemini_key", [True, False], ids=["gemini-key", "no-gemini-key"])
def test_groq_default_providers_unchanged(monkeypatch, gemini_key):
    """AC-11: in Groq mode default_providers() is Groq first, Gemini second with a key, and
    every provider's reasoning_effort is None."""
    set_setting(monkeypatch, "llm_provider", "groq")
    set_setting(monkeypatch, "groq_api_key", "dummy-key")
    set_setting(monkeypatch, "gemini_api_key", "dummy-key" if gemini_key else "")
    monkeypatch.setattr(router, "get_client", lambda *a, **k: ReplyClient("groq"))
    monkeypatch.setattr(router, "gemini_client", lambda: ReplyClient("gemini") if gemini_key else None)
    groq_model = setting("groq_model")
    gemini_model = setting("gemini_model")

    providers = router.default_providers()

    models = [p.model for p in providers]
    assert models == ([groq_model, gemini_model] if gemini_key else [groq_model])
    assert [p.reasoning_effort for p in providers] == [None] * len(providers)


class EchoArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)


ECHO = Tool(
    name="echo",
    description="Echo the text.",
    args_model=EchoArgs,
    handler=lambda args, context: "echo: " + args.text,
)


class LoopClient:
    """Replies with one echo tool call, then with text; records every call's arguments."""

    def __init__(self):
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            function = SimpleNamespace(name="echo", arguments=json.dumps({"text": "hi"}))
            call = SimpleNamespace(id="call_1", type="function", function=function)
            message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
        else:
            message = SimpleNamespace(role="assistant", content="Done.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def test_run_agent_sends_reasoning_effort():
    """AC-12: a provider with reasoning_effort "none" sends it on every model call."""
    client = LoopClient()
    provider = Provider(client, "local-model", 0.0, 0.0, reasoning_effort="none")
    result = run_agent([{"role": "user", "content": "Hello"}], [ECHO], [provider], AgentContext(), Limits(max_steps=5))
    assert result.answer == "Done."
    assert len(client.calls) == 2
    assert [call.get("reasoning_effort", "<absent>") for call in client.calls] == ["none", "none"]


def test_run_agent_without_reasoning_effort_leaves_it_out():
    """AC-12: with reasoning_effort None, the create call has no reasoning_effort argument."""
    client = LoopClient()
    provider = Provider(client, "groq-model", 0.0, 0.0)
    result = run_agent([{"role": "user", "content": "Hello"}], [ECHO], [provider], AgentContext(), Limits(max_steps=5))
    assert result.answer == "Done."
    assert len(client.calls) == 2
    assert all("reasoning_effort" not in call for call in client.calls)


def test_router_limits(monkeypatch):
    """AC-13: router_limits() is ROUTER_LIMITS in Groq mode; in local mode the same limits
    with timeout_s = settings.ollama_timeout_s."""
    set_setting(monkeypatch, "ollama_timeout_s", LOCAL_TIMEOUT)
    set_setting(monkeypatch, "llm_provider", "groq")
    assert router.router_limits() == ROUTER_LIMITS
    set_setting(monkeypatch, "llm_provider", "ollama")
    assert router.router_limits() == dataclasses.replace(ROUTER_LIMITS, timeout_s=LOCAL_TIMEOUT)


def test_route_message_reads_router_limits_at_call_time(monkeypatch):
    """AC-14: route_message without limits uses router_limits() as it is at call time:
    llm_provider changed after import gives the local timeout."""
    set_setting(monkeypatch, "ollama_timeout_s", LOCAL_TIMEOUT)
    seen: list[Limits] = []

    def fake_run_agent(messages, tools, providers, context, limits=Limits(), *args, **kwargs):
        seen.append(limits)
        return AgentResult(RAG_MARKER, "terminal_tool", [], 0.0)

    monkeypatch.setattr(router, "run_agent", fake_run_agent)

    set_setting(monkeypatch, "llm_provider", "groq")
    router.route_message("What is overtime?", [], [], AgentContext())
    set_setting(monkeypatch, "llm_provider", "ollama")
    router.route_message("What is overtime?", [], [], AgentContext())

    assert len(seen) == 2
    assert seen[0] == ROUTER_LIMITS
    assert seen[1] == dataclasses.replace(ROUTER_LIMITS, timeout_s=LOCAL_TIMEOUT)


# ---------------------------------------------------------------- AC-15: timeouts and retries


def _distinct_llm_timeout(monkeypatch) -> float:
    """Make llm_timeout_s differ from ollama_timeout_s, so the test tells them apart."""
    ollama_timeout = setting("ollama_timeout_s")
    set_setting(monkeypatch, "llm_timeout_s", float(ollama_timeout) + 13.0)
    return float(ollama_timeout)


def test_local_answer_client_options(monkeypatch):
    """AC-15: the client the local answer uses has max_retries=0 and
    timeout=settings.ollama_timeout_s, whether set on ollama_client() itself or through
    with_options."""
    local(monkeypatch)
    expected_timeout = _distinct_llm_timeout(monkeypatch)
    real = ollama_client()  # constructing an OpenAI client makes no request
    effective = {"max_retries": real.max_retries, "timeout": _timeout_value(real.timeout)}

    forbid_groq_and_gemini(monkeypatch)
    client = _answer_client()
    patch_ollama(monkeypatch, client)
    list(stream_answer(QUESTION, [make_chunk()], stats=AnswerStats()))
    assert len(client.calls) == 1
    for options in client.options:
        for key in ("max_retries", "timeout"):
            if key in options:
                effective[key] = _timeout_value(options[key]) if key == "timeout" else options[key]

    assert effective == {"max_retries": 0, "timeout": expected_timeout}


def test_local_routing_client_options(local_router, monkeypatch):
    """AC-15: the client in default_providers() in local mode has max_retries=0 and
    timeout=settings.ollama_timeout_s (checked on the real OpenAI object)."""
    expected_timeout = _distinct_llm_timeout(monkeypatch)
    providers = router.default_providers()
    assert len(providers) == 1
    client = providers[0].client
    assert isinstance(client, openai.OpenAI)
    assert client.max_retries == 0
    assert _timeout_value(client.timeout) == expected_timeout


# ---------------------------------------------------------------- AC-16 to AC-18: rewrite and passage

PREVIOUS = ["Can my employer keep my tips?"]
FOLLOW_UP = "What about managers?"


def test_local_rewrite_uses_ollama(monkeypatch):
    """AC-16: in local mode rewrite_question calls the patched condense.ollama_client with the
    Ollama model, temperature 0, reasoning_effort "none" and the Groq-mode prompt; get_client
    is not called."""
    set_setting(monkeypatch, "llm_provider", "groq")
    groq = ReplyClient()
    monkeypatch.setattr(condense, "get_client", lambda *a, **k: groq)
    rewrite_question(FOLLOW_UP, PREVIOUS)
    assert len(groq.calls) == 1
    groq_call = groq.calls[0]

    local(monkeypatch)
    get_client = Forbidden("get_client")
    monkeypatch.setattr(condense, "get_client", get_client)
    client = ReplyClient("  Can managers keep tips?  ")
    monkeypatch.setattr(condense, "ollama_client", Factory(client))
    model = setting("ollama_model")

    result = rewrite_question(FOLLOW_UP, PREVIOUS)

    assert result == "Can managers keep tips?"
    assert get_client.calls == 0
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == model
    assert call["temperature"] == 0
    assert call["reasoning_effort"] == "none"
    assert call["messages"] == groq_call["messages"]
    assert call.get("max_completion_tokens") == groq_call.get("max_completion_tokens")


def test_local_passage_uses_ollama(monkeypatch):
    """AC-17: in local mode hypothetical_passage calls the patched hyde.ollama_client with the
    Ollama model, temperature 0, reasoning_effort "none" and the Groq-mode prompt; get_client
    is not called."""
    set_setting(monkeypatch, "llm_provider", "groq")
    groq = ReplyClient()
    monkeypatch.setattr(hyde, "get_client", lambda *a, **k: groq)
    hypothetical_passage(QUESTION)
    assert len(groq.calls) == 1
    groq_call = groq.calls[0]

    local(monkeypatch)
    get_client = Forbidden("get_client")
    monkeypatch.setattr(hyde, "get_client", get_client)
    client = ReplyClient("  Overtime is paid at one and one-half times.  ")
    monkeypatch.setattr(hyde, "ollama_client", Factory(client))
    model = setting("ollama_model")

    result = hypothetical_passage(QUESTION)

    assert result == "Overtime is paid at one and one-half times."
    assert get_client.calls == 0
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == model
    assert call["temperature"] == 0
    assert call["reasoning_effort"] == "none"
    assert call["messages"] == groq_call["messages"]
    assert call.get("max_completion_tokens") == groq_call.get("max_completion_tokens")


def test_groq_rewrite_and_passage_unchanged(monkeypatch):
    """AC-18: in Groq mode rewrite_question and hypothetical_passage still call get_client()
    with their configured models, and not ollama_client."""
    set_setting(monkeypatch, "llm_provider", "groq")
    for module in (condense, hyde):
        monkeypatch.setattr(module, "ollama_client", Forbidden("ollama_client"))
    rewrite_client = ReplyClient()
    passage_client = ReplyClient()
    monkeypatch.setattr(condense, "get_client", lambda *a, **k: rewrite_client)
    monkeypatch.setattr(hyde, "get_client", lambda *a, **k: passage_client)
    rewrite_model = setting("rewrite_model")
    hyde_model = setting("hyde_model")

    rewrite_question(FOLLOW_UP, PREVIOUS)
    hypothetical_passage(QUESTION)

    assert [c["model"] for c in rewrite_client.calls] == [rewrite_model]
    assert [c["model"] for c in passage_client.calls] == [hyde_model]


# ---------------------------------------------------------------- AC-19: cost


def test_cost_of_local_model_is_zero(monkeypatch):
    """AC-19: the Ollama model costs 0.0, None tokens give None, and the Groq and Gemini prices
    are unchanged."""
    set_setting(monkeypatch, "input_per_million", 0.15)
    set_setting(monkeypatch, "output_per_million", 0.60)
    set_setting(monkeypatch, "gemini_input_per_million", 0.30)
    set_setting(monkeypatch, "gemini_output_per_million", 2.50)
    ollama_model = setting("ollama_model")
    groq_model = setting("groq_model")
    gemini_model = setting("gemini_model")

    assert cost_usd(3500, 120, model=ollama_model) == 0.0
    assert cost_usd(None, 120, model=ollama_model) is None
    assert cost_usd(1_000_000, 1_000_000) == pytest.approx(0.75)
    assert cost_usd(1_000_000, 1_000_000, model=groq_model) == pytest.approx(0.75)
    assert cost_usd(1_000_000, 1_000_000, model=gemini_model) == pytest.approx(2.80)


# ---------------------------------------------------------------- AC-20: the /chat endpoint

CHAT_QUESTION = "Can my employer keep my tips?"
CHAT_TOKENS = ["No, an employer ", "may not keep ", "employees' tips."]


class LocalFake(OptionsRecorder):
    """One fake Ollama client for routing (non-streaming: chooses the answer tool) and the
    answer (streaming)."""

    def __init__(self):
        super().__init__()
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter([stream_chunk(t) for t in CHAT_TOKENS] + [usage_chunk(3500, 120)])
        function = SimpleNamespace(name=ANSWER_TOOL, arguments=json.dumps({"question": CHAT_QUESTION}))
        call = SimpleNamespace(id="call_1", type="function", function=function)
        message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
        usage = SimpleNamespace(prompt_tokens=400, completion_tokens=20, total_tokens=420)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _sse_text(body: str) -> str:
    parts = []
    for line in body.splitlines():
        if line.startswith("data: "):
            event = json.loads(line[len("data: "):])
            if event.get("type") == "token":
                parts.append(event["text"])
    return "".join(parts)


@pytest.fixture
def local_chat(monkeypatch):
    local(monkeypatch)
    # An unreachable address: a client built around the fakes could never reach a real server.
    set_setting(monkeypatch, "ollama_base_url", "http://127.0.0.1:9/v1")
    set_setting(monkeypatch, "gemini_api_key", "")
    set_setting(monkeypatch, "trace_questions", False)
    set_setting(monkeypatch, "trace_file", "")
    forbid_groq_and_gemini(monkeypatch)
    fake = LocalFake()
    patch_ollama(monkeypatch, fake)
    traces = []
    # The real routing, undoing tests/conftest.py's shortcuts for this test.
    monkeypatch.setattr(routes_chat, "route_message", router.route_message)
    monkeypatch.setattr(routes_chat, "default_providers", router.default_providers)
    monkeypatch.setattr(routes_chat, "build_tools", router.build_tools)
    monkeypatch.setattr(routes_chat, "search", lambda *a, **k: [make_chunk()])
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=7, email="owner@example.com")
    yield SimpleNamespace(fake=fake, traces=traces)
    app.dependency_overrides.clear()


def _trace_value(trace, name):
    return trace[name] if isinstance(trace, dict) else getattr(trace, name)


def test_chat_in_local_mode(local_chat):
    """AC-20: in local mode with no Groq key and fake Ollama clients, POST /chat answers 200
    with the streamed text, and the trace has the Ollama model and cost 0.0."""
    model = setting("ollama_model")
    response = TestClient(app).post("/api/chat", json={"question": CHAT_QUESTION})

    assert response.status_code == 200
    assert _sse_text(response.text) == "".join(CHAT_TOKENS)
    routing_calls = [c for c in local_chat.fake.calls if not c.get("stream")]
    answer_calls = [c for c in local_chat.fake.calls if c.get("stream")]
    assert len(routing_calls) >= 1
    assert all(c["model"] == model for c in routing_calls)
    assert len(answer_calls) == 1
    assert len(local_chat.traces) == 1
    trace = local_chat.traces[0]
    assert _trace_value(trace, "model") == model
    assert _trace_value(trace, "cost_usd") == 0.0


# ---------------------------------------------------------------- AC-21 to AC-25: evaluation


def _key(payload: dict) -> str:
    """The cache key of run 1 as it was before this spec: sha256 of the sorted JSON, 24 hex."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def _response(content: str):
    message = SimpleNamespace(content=content, role="assistant", tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return SimpleNamespace(choices=[choice], usage=usage, model="fake-model")


class EvalClient(OptionsRecorder):
    def __init__(self, content="fake answer"):
        super().__init__()
        self.calls: list[dict] = []
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _response(self.content)


@pytest.fixture
def eval_env(tmp_path, monkeypatch):
    """The evaluation cache in a temp dir, no pauses, Groq and Ollama clients faked."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(run_eval, "CACHE", cache)
    monkeypatch.setattr(run_eval, "PAUSE", 0)
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    groq = EvalClient("groq answer")
    ollama = EvalClient("ollama answer")
    monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: groq)
    monkeypatch.setattr(run_eval, "gemini_client", Forbidden("gemini_client"), raising=False)
    factory = Factory(ollama)
    monkeypatch.setattr(run_eval, "ollama_client", factory, raising=False)
    monkeypatch.setattr(llm, "ollama_client", factory)
    return SimpleNamespace(cache=cache, groq=groq, ollama=ollama)


def test_run_eval_accepts_ollama():
    """AC-21: run_eval.parse_args accepts --provider ollama; answer_model("ollama") is the
    Ollama model and answer_prices("ollama") is (0.0, 0.0)."""
    try:
        args = run_eval.parse_args(["--label", "x", "--provider", "ollama"])
    except SystemExit:
        pytest.fail("run_eval.parse_args rejected --provider ollama", pytrace=False)
    assert args.provider == "ollama"
    model = setting("ollama_model")
    assert run_eval.answer_model("ollama") == model
    assert tuple(run_eval.answer_prices("ollama")) == (0.0, 0.0)


def test_run_eval_answer_with_ollama(eval_env):
    """AC-22: answer(provider="ollama") sends the contract's payload to the fake ollama_client
    and caches it under a key different from the Groq answer's."""
    chunks = [make_chunk()]
    model = setting("ollama_model")
    messages = build_messages(QUESTION, chunks)
    payload = {"model": model, "messages": messages, "temperature": 0.2, "reasoning_effort": "none"}

    result = run_eval.answer(QUESTION, chunks, provider="ollama")

    assert result["text"] == "ollama answer"
    assert eval_env.ollama.calls == [payload]
    assert eval_env.groq.calls == []
    answers = eval_env.cache / "answers"
    assert (answers / f"{_key(payload)}.json").is_file()

    run_eval.answer(QUESTION, chunks, provider="ollama")  # served from the cache
    assert len(eval_env.ollama.calls) == 1

    run_eval.answer(QUESTION, chunks)
    assert len(eval_env.groq.calls) == 1
    assert len(list(answers.glob("*.json"))) == 2


ROUTING_REQUEST = {
    "model": "routing-model",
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


def test_cached_routing_key_unchanged_without_reasoning_effort(eval_env):
    """AC-23: a routing call without reasoning_effort is cached under the key used before this
    spec (model, messages and tools)."""
    fake = EvalClient("routed")
    routing = run_eval.CachedRouting(get_client=lambda: fake)
    routing.chat.completions.create(**json.loads(json.dumps(ROUTING_REQUEST)))
    assert len(fake.calls) == 1
    files = sorted(p.name for p in (eval_env.cache / "route").glob("*.json"))
    assert files == [f"{_key(ROUTING_REQUEST)}.json"]


def test_cached_routing_key_differs_by_reasoning_effort(eval_env):
    """AC-23: calls that differ only in reasoning_effort ("none" against absent) are cached
    apart."""
    fake = EvalClient("routed")
    routing = run_eval.CachedRouting(get_client=lambda: fake)
    routing.chat.completions.create(**json.loads(json.dumps(ROUTING_REQUEST)))
    routing.chat.completions.create(**json.loads(json.dumps(ROUTING_REQUEST)), reasoning_effort="none")
    assert len(fake.calls) == 2
    assert fake.calls[1].get("reasoning_effort") == "none"
    assert len(list((eval_env.cache / "route").glob("*.json"))) == 2

    routing.chat.completions.create(**json.loads(json.dumps(ROUTING_REQUEST)), reasoning_effort="none")
    assert len(fake.calls) == 2  # the "none" entry is served from the cache


def test_cached_rewrites_uses_given_client(eval_env):
    """AC-24: CachedRewrites(get_client=f) calls f() for real calls."""
    fake = EvalClient("rewritten")
    calls = []

    def factory():
        calls.append(1)
        return fake

    try:
        rewrites = run_eval.CachedRewrites(get_client=factory)
    except TypeError:
        pytest.fail("CachedRewrites takes no get_client argument", pytrace=False)
    response = rewrites.chat.completions.create(
        model="rewrite-model", messages=[{"role": "user", "content": "Rewrite this."}], temperature=0
    )
    assert response.choices[0].message.content == "rewritten"
    assert len(calls) >= 1
    assert len(fake.calls) == 1
    assert eval_env.groq.calls == []


def test_cached_rewrites_defaults_to_groq():
    """AC-24: without the argument, CachedRewrites uses Groq's get_client (the same default as
    CachedRouting)."""
    parameters = inspect.signature(run_eval.CachedRewrites).parameters
    assert "get_client" in parameters, "CachedRewrites takes no get_client argument"
    assert parameters["get_client"].default is generator.get_client


def test_run_agent_eval_accepts_ollama():
    """AC-25: run_agent_eval.parse_args accepts --provider ollama."""
    try:
        args = run_agent_eval.parse_args(["--label", "x", "--provider", "ollama"])
    except SystemExit:
        pytest.fail("run_agent_eval.parse_args rejected --provider ollama", pytrace=False)
    assert args.provider == "ollama"
