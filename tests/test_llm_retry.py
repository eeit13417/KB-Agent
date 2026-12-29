"""Tests for retries with exponential backoff (docs/specs/llm-retry.md, AC-1 to AC-28).

Written by the test-writer agent from the spec alone. Every model is faked: no network and
no real sleeping. Setup mechanics (fake streaming clients, fake providers, the /api/chat
harness) are copied from tests/test_gemini_fallback.py, tests/test_agent_loop_failover.py
and tests/test_agent_chat_route.py.

Call sites use `call_with_retry`'s default `sleep`, which is bound when the function is
defined, so patching `time.sleep` alone may not stop a real wait. The call-site tests
therefore also set `llm_retry_base_s` to 0, which makes every computed wait 0 seconds; none
of those criteria checks the length of a wait.
"""

import dataclasses
import time
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx
import openai
import pydantic
import pytest
from fastapi.testclient import TestClient

import app.agent.router as router
import app.api.routes_chat as routes_chat
import app.rag.generator as generator
from app.agent.loop import AgentResult, Limits, Provider, Step, run_agent
from app.agent.router import RAG_MARKER, Route
from app.agent.tools import AgentContext, Tool
from app.api.deps import get_current_user, get_db
from app.config import Settings, settings
from app.main import app
from app.rag.generator import AnswerStats, stream_answer
from app.rag.retriever import RetrievedChunk
from app.retry import call_with_retry, client_options, is_retryable, retry_delay
from app.trace import ChatTrace

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- shared helpers


@pytest.fixture(autouse=True)
def default_retry_settings(monkeypatch):
    """The spec's defaults: 2 retries, base 0.5, cap 2.0, timeout 20."""
    monkeypatch.setattr(settings, "llm_max_retries", 2)
    monkeypatch.setattr(settings, "llm_retry_base_s", 0.5)
    monkeypatch.setattr(settings, "llm_retry_max_s", 2.0)
    monkeypatch.setattr(settings, "llm_timeout_s", 20.0)


@pytest.fixture
def no_real_wait(monkeypatch):
    """For call-site tests: no real sleeping, whatever sleep the call site uses."""
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(settings, "llm_retry_base_s", 0.0)
    return sleeps


def _request(url="https://api.groq.com/openai/v1/chat/completions"):
    return httpx.Request("POST", url)


def _response(status, headers=None):
    return httpx.Response(status, request=_request(), headers=headers or {})


def groq_status(status, headers=None, cls=None):
    cls = cls or groq.APIStatusError
    return cls(f"status {status}", response=_response(status, headers), body=None)


def openai_status(status, headers=None, cls=None):
    cls = cls or openai.APIStatusError
    return cls(f"status {status}", response=_response(status, headers), body=None)


class Recorder:
    """A fake sleep or on_retry that records its calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args[0] if args else None)


def scripted(*items):
    """A call() that raises or returns the items in order; counts its calls."""
    script = list(items)
    state = SimpleNamespace(calls=0)

    def call():
        state.calls += 1
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    return call, state


def always_raises(make_error):
    errors = []

    def call():
        error = make_error()
        errors.append(error)
        raise error

    return call, errors


# ---------------------------------------------------------------- is_retryable (AC-1 to AC-3)


@pytest.mark.parametrize(
    "make_error",
    [
        lambda: groq.APIConnectionError(request=_request()),
        lambda: groq.APITimeoutError(request=_request()),
        lambda: openai.APIConnectionError(request=_request()),
        lambda: openai.APITimeoutError(request=_request()),
    ],
    ids=["groq-connection", "groq-timeout", "openai-connection", "openai-timeout"],
)
def test_connection_and_timeout_errors_are_retryable(make_error):
    """AC-1: connection errors and timeouts from both SDKs are retryable."""
    assert is_retryable(make_error()) is True


_GROQ_SUBCLASS = {
    400: groq.BadRequestError,
    401: groq.AuthenticationError,
    403: groq.PermissionDeniedError,
    404: groq.NotFoundError,
    409: groq.ConflictError,
    422: groq.UnprocessableEntityError,
    429: groq.RateLimitError,
    500: groq.InternalServerError,
    502: groq.InternalServerError,
    503: groq.InternalServerError,
    504: groq.InternalServerError,
}
_OPENAI_SUBCLASS = {
    400: openai.BadRequestError,
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    404: openai.NotFoundError,
    409: openai.ConflictError,
    422: openai.UnprocessableEntityError,
    429: openai.RateLimitError,
    500: openai.InternalServerError,
    502: openai.InternalServerError,
    503: openai.InternalServerError,
    504: openai.InternalServerError,
}
RETRYABLE_STATUSES = [408, 409, 429, 500, 502, 503, 504]
FINAL_STATUSES = [400, 401, 403, 404, 422]


def _status_errors(status):
    errors = [groq_status(status), openai_status(status)]
    if status in _GROQ_SUBCLASS:
        errors.append(groq_status(status, cls=_GROQ_SUBCLASS[status]))
    if status in _OPENAI_SUBCLASS:
        errors.append(openai_status(status, cls=_OPENAI_SUBCLASS[status]))
    return errors


@pytest.mark.parametrize("status", RETRYABLE_STATUSES)
def test_retryable_statuses(status):
    """AC-2: APIStatusError (and subclasses) from both SDKs with 408, 409, 429 or 5xx is retryable."""
    for error in _status_errors(status):
        assert is_retryable(error) is True, (type(error), status)


@pytest.mark.parametrize("status", FINAL_STATUSES)
def test_final_statuses(status):
    """AC-2: APIStatusError (and subclasses) from both SDKs with 400, 401, 403, 404 or 422 is not retryable."""
    for error in _status_errors(status):
        assert is_retryable(error) is False, (type(error), status)


@pytest.mark.parametrize("error", [ValueError("x"), RuntimeError("x"), KeyError("x")], ids=repr)
def test_other_exceptions_are_not_retryable(error):
    """AC-3: exceptions not from the SDKs are not retryable."""
    assert is_retryable(error) is False


# ---------------------------------------------------------------- retry_delay (AC-4 to AC-8)


def test_delay_doubles_and_is_capped():
    """AC-4: retry_after None, rand 0.0: retries 1-4 give 0.5, 1.0, 2.0, 2.0."""
    assert [retry_delay(n, None, 0.0) for n in (1, 2, 3, 4)] == pytest.approx([0.5, 1.0, 2.0, 2.0])


def test_jitter_shortens_by_at_most_a_quarter():
    """AC-5: rand 0.999999 gives a first wait between 0.375 and 0.376."""
    delay = retry_delay(1, None, 0.999999)
    assert 0.375 <= delay <= 0.376


@pytest.mark.parametrize("rand", [0.0, 0.5, 0.999999])
def test_retry_after_within_cap_is_honoured(rand):
    """AC-6: retry_after 1.5 gives 1.5 and 2.0 gives 2.0, whatever rand is."""
    assert retry_delay(1, 1.5, rand) == pytest.approx(1.5)
    assert retry_delay(2, 2.0, rand) == pytest.approx(2.0)


@pytest.mark.parametrize("retry_after", [2.5, 60])
def test_retry_after_above_cap_stops(retry_after):
    """AC-6: retry_after 2.5 or 60 gives None."""
    assert retry_delay(1, retry_after, 0.0) is None


def test_zero_retry_after_is_ignored():
    """AC-7: retry_after 0 with rand 0.0 gives 0.5 for retry 1."""
    assert retry_delay(1, 0, 0.0) == pytest.approx(0.5)


def test_delay_follows_settings(monkeypatch):
    """AC-8: base 1.0 and cap 8.0 give 1, 2, 4, 8 for retries 1-4."""
    monkeypatch.setattr(settings, "llm_retry_base_s", 1.0)
    monkeypatch.setattr(settings, "llm_retry_max_s", 8.0)
    assert [retry_delay(n, None, 0.0) for n in (1, 2, 3, 4)] == pytest.approx([1.0, 2.0, 4.0, 8.0])


# ---------------------------------------------------------------- call_with_retry (AC-9 to AC-16)


def test_success_at_once():
    """AC-9: a call that succeeds at once returns its result, without sleep or on_retry."""
    sleep, on_retry = Recorder(), Recorder()
    call, state = scripted("ok")
    assert call_with_retry(call, on_retry=on_retry, sleep=sleep, rand=lambda: 0.0) == "ok"
    assert state.calls == 1
    assert sleep.calls == []
    assert on_retry.calls == []


def test_two_503_then_success():
    """AC-10: 503, 503, "ok": returns "ok" after 3 calls, sleeps 0.5 then 1.0, on_retry twice."""
    sleep, on_retry = Recorder(), Recorder()
    call, state = scripted(groq_status(503), groq_status(503), "ok")
    assert call_with_retry(call, on_retry=on_retry, sleep=sleep, rand=lambda: 0.0) == "ok"
    assert state.calls == 3
    assert sleep.calls == pytest.approx([0.5, 1.0])
    assert len(on_retry.calls) == 2


def test_always_503_raises_last_error():
    """AC-11: always 503: 3 calls, the third exception is raised as the same object, 2 sleeps."""
    sleep = Recorder()
    call, errors = always_raises(lambda: groq_status(503, cls=groq.InternalServerError))
    with pytest.raises(groq.APIStatusError) as raised:
        call_with_retry(call, sleep=sleep, rand=lambda: 0.0)
    assert len(errors) == 3
    assert raised.value is errors[2]
    assert len(sleep.calls) == 2


@pytest.mark.parametrize(
    "make_error",
    [lambda: groq_status(400, cls=groq.BadRequestError), lambda: ValueError("bad")],
    ids=["groq-400", "ValueError"],
)
def test_non_retryable_raised_at_once(make_error):
    """AC-12: a Groq 400 or a ValueError: one call, that exception raised, no sleep."""
    sleep, on_retry = Recorder(), Recorder()
    error = make_error()
    call, state = scripted(error, "never")
    with pytest.raises(type(error)) as raised:
        call_with_retry(call, on_retry=on_retry, sleep=sleep, rand=lambda: 0.0)
    assert raised.value is error
    assert state.calls == 1
    assert sleep.calls == []
    assert on_retry.calls == []


def test_short_retry_after_is_waited():
    """AC-13: a 429 with retry-after 1, then success: sleep is called with 1.0."""
    sleep = Recorder()
    error = groq_status(429, headers={"retry-after": "1"}, cls=groq.RateLimitError)
    call, state = scripted(error, "ok")
    assert call_with_retry(call, sleep=sleep, rand=lambda: 0.0) == "ok"
    assert state.calls == 2
    assert sleep.calls == pytest.approx([1.0])


def test_long_retry_after_gives_up_at_once():
    """AC-13: a 429 with retry-after 30 is raised after one call, with no sleep."""
    sleep = Recorder()
    error = groq_status(429, headers={"retry-after": "30"}, cls=groq.RateLimitError)
    call, state = scripted(error, "never")
    with pytest.raises(groq.RateLimitError) as raised:
        call_with_retry(call, sleep=sleep, rand=lambda: 0.0)
    assert raised.value is error
    assert state.calls == 1
    assert sleep.calls == []


def test_unparseable_retry_after_is_ignored():
    """AC-14: retry-after "soon" is ignored, and the wait is 0.5."""
    sleep = Recorder()
    error = groq_status(429, headers={"retry-after": "soon"}, cls=groq.RateLimitError)
    call, state = scripted(error, "ok")
    assert call_with_retry(call, sleep=sleep, rand=lambda: 0.0) == "ok"
    assert state.calls == 2
    assert sleep.calls == pytest.approx([0.5])


def test_zero_retries_turns_retrying_off(monkeypatch):
    """AC-15: llm_max_retries=0: a 503 is raised after one call."""
    monkeypatch.setattr(settings, "llm_max_retries", 0)
    sleep = Recorder()
    call, errors = always_raises(lambda: groq_status(503))
    with pytest.raises(groq.APIStatusError) as raised:
        call_with_retry(call, sleep=sleep, rand=lambda: 0.0)
    assert len(errors) == 1
    assert raised.value is errors[0]
    assert sleep.calls == []


def test_one_retry_makes_two_calls(monkeypatch):
    """AC-15: llm_max_retries=1: the call is made twice."""
    monkeypatch.setattr(settings, "llm_max_retries", 1)
    sleep = Recorder()
    call, errors = always_raises(lambda: groq_status(503))
    with pytest.raises(groq.APIStatusError) as raised:
        call_with_retry(call, sleep=sleep, rand=lambda: 0.0)
    assert len(errors) == 2
    assert raised.value is errors[1]
    assert len(sleep.calls) == 1


def test_openai_timeout_then_success():
    """AC-16: an openai.APITimeoutError then success returns the result after 2 calls."""
    sleep = Recorder()
    call, state = scripted(openai.APITimeoutError(request=_request()), "done")
    assert call_with_retry(call, sleep=sleep, rand=lambda: 0.0) == "done"
    assert state.calls == 2


# ---------------------------------------------------------------- client_options (AC-17)


def test_client_options(monkeypatch):
    """AC-17: {"max_retries": 0, "timeout": 20.0}, the timeout following llm_timeout_s."""
    assert client_options() == {"max_retries": 0, "timeout": 20.0}
    monkeypatch.setattr(settings, "llm_timeout_s", 7.5)
    assert client_options() == {"max_retries": 0, "timeout": 7.5}


# ---------------------------------------------------------------- the answer (AC-18 to AC-21)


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


def stream_chunk(text, usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=usage)


class StreamClient:
    """Fake streaming client.

    `creates` is a list, one entry per create() call: an exception raised by create() itself,
    or a list of chunks (exceptions among them are raised mid-stream). The last entry is
    reused when the list runs out. `with_options` records its keyword arguments and returns
    this client.
    """

    def __init__(self, creates):
        self.creates = list(creates)
        self.calls = []
        self.options = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def _create(self, *args, **kwargs):
        self.calls.append(kwargs)
        entry = self.creates[min(len(self.calls), len(self.creates)) - 1]
        if isinstance(entry, BaseException):
            raise entry
        return self._stream(entry)

    @staticmethod
    def _stream(items):
        for item in items:
            if isinstance(item, BaseException):
                raise item
            yield item


@pytest.fixture
def answer_env(monkeypatch, no_real_wait):
    monkeypatch.setattr(settings, "llm_provider", "groq")

    def install(groq_client, gemini):
        monkeypatch.setattr(generator, "get_client", lambda *a, **k: groq_client)
        monkeypatch.setattr(generator, "gemini_client", lambda: gemini, raising=False)

    return install


def _answer(stats):
    return "".join(stream_answer("What is overtime?", [make_chunk()], stats=stats))


def test_groq_503_once_then_answers(answer_env):
    """AC-18: Groq's stream creation raises a 503 once, then yields "Hello": the answer is
    Groq's, stats.retries == 1, and with_options got max_retries=0 and timeout=20.0."""
    groq_client = StreamClient([groq_status(503), [stream_chunk("Hello")]])
    gemini = StreamClient([[stream_chunk("Gemini")]])
    answer_env(groq_client, gemini)
    stats = AnswerStats()
    assert _answer(stats) == "Hello"
    assert stats.model == settings.groq_model
    assert stats.retries == 1
    assert len(groq_client.calls) == 2
    assert gemini.calls == []
    assert {"max_retries": 0, "timeout": 20.0} in groq_client.options


def test_groq_503_three_times_gemini_answers(answer_env):
    """AC-19: Groq raises a 503 three times; Gemini answers "Hi" at once: stats.model is
    Gemini's and stats.retries == 2."""
    groq_client = StreamClient([groq_status(503)])
    gemini = StreamClient([[stream_chunk("Hi")]])
    answer_env(groq_client, gemini)
    stats = AnswerStats()
    assert _answer(stats) == "Hi"
    assert stats.model == settings.gemini_model
    assert stats.retries == 2
    assert len(groq_client.calls) == 3
    assert len(gemini.calls) == 1
    assert {"max_retries": 0, "timeout": 20.0} in gemini.options


def test_groq_401_not_retried_gemini_answers(answer_env):
    """AC-20: Groq raises a 401: no retry, Gemini answers at once, stats.retries == 0."""
    groq_client = StreamClient([groq_status(401, cls=groq.AuthenticationError)])
    gemini = StreamClient([[stream_chunk("Hi")]])
    answer_env(groq_client, gemini)
    stats = AnswerStats()
    assert _answer(stats) == "Hi"
    assert stats.model == settings.gemini_model
    assert stats.retries == 0
    assert len(groq_client.calls) == 1
    assert len(gemini.calls) == 1
    assert {"max_retries": 0, "timeout": 20.0} in groq_client.options


def test_error_mid_stream_is_raised(answer_env):
    """AC-21: Groq yields "Hel" then raises a 503: the error is raised, the stream is not
    created again, and Gemini is not called."""
    error = groq_status(503)
    groq_client = StreamClient([[stream_chunk("Hel"), error]])
    gemini = StreamClient([[stream_chunk("Hi")]])
    answer_env(groq_client, gemini)
    stream = stream_answer("What is overtime?", [make_chunk()], stats=AnswerStats())
    assert next(stream) == "Hel"
    with pytest.raises(groq.APIStatusError) as raised:
        next(stream)
    assert raised.value is error
    assert len(groq_client.calls) == 1
    assert gemini.calls == []
    assert {"max_retries": 0, "timeout": 20.0} in groq_client.options


# ---------------------------------------------------------------- routing (AC-22 to AC-25)

MESSAGES = [{"role": "user", "content": "Hello"}]


class LoopClient:
    """Returns or raises scripted entries in order; the last entry is reused; counts calls."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        entry = self.script[min(self.calls, len(self.script)) - 1]
        if isinstance(entry, BaseException):
            raise entry
        return entry


def reply(content=None, tool_calls=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


class EchoArgs(pydantic.BaseModel):
    text: str = pydantic.Field(min_length=1)


ECHO = Tool(
    name="echo",
    description="Echo the text.",
    args_model=EchoArgs,
    handler=lambda args, context: "echo: " + args.text,
)


def two_providers(first, second):
    return [Provider(first, "model-a", 0.0, 0.0), Provider(second, "model-b", 0.0, 0.0)]


def model_steps(result):
    return [s for s in result.steps if s.kind == "model"]


def test_routing_retries_then_answers(no_real_wait):
    """AC-22: the first provider raises a 503 twice, then answers: one ok model step with
    retries == 2; the second provider is not called."""
    first = LoopClient([groq_status(503), groq_status(503), reply(content="Hi.")])
    second = LoopClient([reply(content="never")])
    result = run_agent(MESSAGES, [ECHO], two_providers(first, second), AgentContext(), Limits(max_steps=5))
    assert result.answer == "Hi."
    steps = model_steps(result)
    assert len(steps) == 1
    assert steps[0].outcome == "ok"
    assert steps[0].retries == 2
    assert first.calls == 3
    assert second.calls == 0


def test_routing_fails_over_after_retries(no_real_wait):
    """AC-23: the first provider always raises a 503, the second answers: steps are
    (model-a, provider_error, 2) and (model-b, ok, 0); failover spends no step."""
    first = LoopClient([groq_status(503)])
    second = LoopClient([reply(content="Hi.")])
    result = run_agent(MESSAGES, [ECHO], two_providers(first, second), AgentContext(), Limits(max_steps=1))
    assert result.stop_reason == "answer"
    assert result.answer == "Hi."
    steps = model_steps(result)
    assert [(s.name, s.outcome, s.retries) for s in steps] == [
        ("model-a", "provider_error", 2),
        ("model-b", "ok", 0),
    ]
    assert first.calls == 3
    assert second.calls == 1


def test_routing_value_error_not_retried(no_real_wait):
    """AC-24: the first provider raises ValueError: called once, its step has retries == 0,
    and the second provider answers."""
    first = LoopClient([ValueError("bad")])
    second = LoopClient([reply(content="Hi.")])
    result = run_agent(MESSAGES, [ECHO], two_providers(first, second), AgentContext(), Limits(max_steps=5))
    assert result.answer == "Hi."
    assert first.calls == 1
    steps = model_steps(result)
    assert [(s.name, s.outcome, s.retries) for s in steps] == [
        ("model-a", "provider_error", 0),
        ("model-b", "ok", 0),
    ]


class OptionsClient:
    """A fake SDK client whose with_options records its arguments and returns a new client."""

    def __init__(self, label):
        self.label = label
        self.options = []
        self.derived = []

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        derived = SimpleNamespace(label=self.label + "-with-options", chat=None)
        self.derived.append(derived)
        return derived


def test_default_providers_use_client_options(monkeypatch):
    """AC-25: default_providers() builds each provider's client with max_retries=0 and
    timeout=settings.llm_timeout_s."""
    monkeypatch.setattr(settings, "llm_timeout_s", 12.5)
    monkeypatch.setattr(settings, "groq_api_key", "test-groq-key")
    monkeypatch.setattr(settings, "gemini_api_key", "test-gemini-key")
    groq_fake = OptionsClient("groq")
    gemini_fake = OptionsClient("gemini")
    monkeypatch.setattr(router, "get_client", lambda *a, **k: groq_fake)
    monkeypatch.setattr(router, "gemini_client", lambda *a, **k: gemini_fake)

    providers = router.default_providers()

    assert len(providers) == 2
    expected = {"max_retries": 0, "timeout": 12.5}
    assert groq_fake.options == [expected]
    assert gemini_fake.options == [expected]
    assert providers[0].client is groq_fake.derived[0]
    assert providers[1].client is gemini_fake.derived[0]


# ---------------------------------------------------------------- trace (AC-26, AC-27)


def test_chat_trace_field():
    """AC-26: ChatTrace has llm_retries, default 0, right after phones_removed."""
    fields = dataclasses.fields(ChatTrace)
    names = [f.name for f in fields]
    assert "llm_retries" in names
    assert names.index("llm_retries") == names.index("phones_removed") + 1
    assert fields[names.index("llm_retries")].default == 0


QUESTION = "What is the overtime salary threshold?"
TOKENS = ["The threshold ", "is $684 ", "per week."]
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
RAG_ROUTE = Route(
    "rag",
    "",
    AgentResult(
        RAG_MARKER,
        "terminal_tool",
        [
            Step(kind="model", name="fake-model", outcome="ok", seconds=0.25, retries=1),
            Step(kind="tool", name="answer_regulation_question", outcome="ok", seconds=0.0,
                 arguments={"question": QUESTION}),
        ],
        0.002,
    ),
)
AGENT_ROUTE = Route(
    "agent",
    "Your ticket is #7.",
    AgentResult(
        "Your ticket is #7.",
        "answer",
        [
            Step(kind="model", name="fake-model", outcome="ok", seconds=0.25, retries=1),
            Step(kind="tool", name="create_ticket", outcome="ok", seconds=0.05,
                 arguments={"category": "wages", "summary": "Unpaid overtime."}),
            Step(kind="model", name="fake-model", outcome="ok", seconds=0.3, retries=0),
        ],
        0.002,
    ),
)


def answer_with_two_retries(question, chunks, stats=None):
    if stats is not None:
        stats.prompt_tokens = 1800
        stats.completion_tokens = 40
        stats.queue_seconds = 0.25
        stats.model = settings.groq_model
        stats.retries = 2
    yield from TOKENS


@pytest.fixture
def chat_env(monkeypatch):
    traces = []
    state = SimpleNamespace(route=RAG_ROUTE)

    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(routes_chat, "search", lambda *a, **k: list(CHAT_CHUNKS))
    monkeypatch.setattr(routes_chat, "stream_answer", answer_with_two_retries)
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "standalone_question", lambda question, previous: question)
    monkeypatch.setattr(routes_chat, "route_message", lambda *a, **k: state.route)
    monkeypatch.setattr(routes_chat, "build_tools", lambda session_factory: [])
    monkeypatch.setattr(routes_chat, "default_providers", lambda: [])

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=USER_ID, email="owner@example.com")
    yield SimpleNamespace(traces=traces, state=state)
    app.dependency_overrides.clear()


def _trace_value(trace, name):
    return trace[name] if isinstance(trace, dict) else getattr(trace, name)


def _post():
    response = TestClient(app).post("/api/chat", json={"question": QUESTION})
    assert response.status_code == 200
    return response


def test_rag_route_trace_sums_routing_and_answer_retries(chat_env):
    """AC-27: RAG route, routing step retries=1 and stats.retries == 2: llm_retries == 3, and
    the agent_steps entries have no retries key."""
    _post()
    assert len(chat_env.traces) == 1
    trace = chat_env.traces[0]
    assert _trace_value(trace, "llm_retries") == 3
    for entry in _trace_value(trace, "agent_steps") or []:
        assert "retries" not in entry


def test_agent_route_trace_counts_routing_retries(chat_env):
    """AC-27: agent route, steps with retries 1 and 0: llm_retries == 1, and the agent_steps
    entries have no retries key."""
    chat_env.state.route = AGENT_ROUTE
    _post()
    assert len(chat_env.traces) == 1
    trace = chat_env.traces[0]
    assert _trace_value(trace, "llm_retries") == 1
    steps = _trace_value(trace, "agent_steps")
    assert steps
    for entry in steps:
        assert "retries" not in entry


# ---------------------------------------------------------------- settings (AC-28)


def test_settings_defaults_and_env_example():
    """AC-28: declared defaults 2, 0.5, 2.0, 20.0, and the four lines in .env.example."""
    fields = Settings.model_fields
    assert fields["llm_max_retries"].default == 2
    assert fields["llm_retry_base_s"].default == 0.5
    assert fields["llm_retry_max_s"].default == 2.0
    assert fields["llm_timeout_s"].default == 20.0

    lines = {line.strip() for line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()}
    for expected in ("LLM_MAX_RETRIES=2", "LLM_RETRY_BASE_S=0.5", "LLM_RETRY_MAX_S=2.0", "LLM_TIMEOUT_S=20"):
        assert expected in lines
