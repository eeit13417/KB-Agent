"""Tests for /api/chat error events and pinned API input checks (docs/specs/chat-errors.md)."""

import json
import logging
from types import SimpleNamespace

import groq
import httpx
import pytest
from fastapi.testclient import TestClient

import app.api.routes_chat as routes_chat
from app.api.deps import get_current_user, get_db
from app.api.routes_chat import BUSY_MESSAGE, ERROR_MESSAGE, user_error_message
from app.config import settings
from app.main import app
from app.rag.retriever import RetrievedChunk

QUESTION = "What is the minimum wage?"

CHUNKS = [
    RetrievedChunk(
        title="29 CFR Part 531",
        chapter="Subpart A",
        article_no="§ 531.1",
        content="The minimum wage is...",
        source_url="https://www.ecfr.gov/current/title-29/part-531",
        distance=0.2,
        status="current",
    ),
]


def rate_limit_error() -> groq.RateLimitError:
    return groq.RateLimitError(
        "limit",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com")),
        body=None,
    )


def make_stream(tokens, error=None):
    def fake_stream_answer(question, chunks, stats=None):
        for token in tokens:
            yield token
        if error is not None:
            raise error

    return fake_stream_answer


def parse_events(response):
    """Split the SSE body into "data: {...}" blocks and decode each one."""
    events = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        data_lines = [line[len("data: "):] for line in block.split("\n") if line.startswith("data: ")]
        assert data_lines, f"SSE block without data line: {block!r}"
        events.append(json.loads("\n".join(data_lines)))
    return events


class ExplodingSession:
    """A fake database session: any use of it fails the test."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(f"database session used: {name}")


@pytest.fixture
def chat_env(monkeypatch):
    traces = []
    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(routes_chat, "search", lambda *args, **kwargs: list(CHUNKS))
    monkeypatch.setattr(routes_chat, "stream_answer", make_stream(["Hello ", "world."]))
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=7, email="owner@example.com")
    yield SimpleNamespace(traces=traces, monkeypatch=monkeypatch)
    app.dependency_overrides.clear()


@pytest.fixture
def clear_overrides():
    yield
    app.dependency_overrides.clear()


def post_chat(question=QUESTION, headers=None):
    client = TestClient(app)
    return client.post("/api/chat", json={"question": question}, headers=headers or {})


# --- user_error_message ---------------------------------------------------


def test_rate_limit_error_gives_busy_message():
    """AC-1: groq.RateLimitError -> BUSY_MESSAGE, without the exception's text."""
    result = user_error_message(rate_limit_error())
    assert result == BUSY_MESSAGE
    assert "limit" not in result


@pytest.mark.parametrize("exc", [RuntimeError("boom"), ValueError("x")])
def test_other_errors_give_error_message(exc):
    """AC-1: RuntimeError("boom") and ValueError("x") -> ERROR_MESSAGE, without the exception's text."""
    result = user_error_message(exc)
    assert result == ERROR_MESSAGE
    assert "boom" not in result
    assert "limit" not in result


def test_message_constants():
    """AC-2: BUSY_MESSAGE and ERROR_MESSAGE equal the contract texts."""
    assert BUSY_MESSAGE == "The assistant is busy right now. Please try again in a few minutes."
    assert ERROR_MESSAGE == "Something went wrong while answering. Please try again."


# --- /api/chat errors ------------------------------------------------------


def test_error_after_token_sends_error_event(chat_env):
    """AC-3: token then RuntimeError -> 200, events citations, token, error(ERROR_MESSAGE), no done."""
    chat_env.monkeypatch.setattr(
        routes_chat, "stream_answer", make_stream(["Partial "], error=RuntimeError("boom"))
    )
    response = post_chat()
    assert response.status_code == 200
    events = parse_events(response)
    assert [e["type"] for e in events] == ["citations", "token", "error"]
    assert events[1]["text"] == "Partial "
    assert events[2] == {"type": "error", "message": ERROR_MESSAGE}


def test_rate_limit_before_token_sends_busy_event(chat_env):
    """AC-4: RateLimitError before any token -> events citations, error(BUSY_MESSAGE)."""
    chat_env.monkeypatch.setattr(routes_chat, "stream_answer", make_stream([], error=rate_limit_error()))
    response = post_chat()
    assert response.status_code == 200
    events = parse_events(response)
    assert [e["type"] for e in events] == ["citations", "error"]
    assert events[1] == {"type": "error", "message": BUSY_MESSAGE}


def test_runtime_error_writes_one_trace(chat_env):
    """AC-5: RuntimeError case -> exactly one trace with error "RuntimeError: boom"."""
    chat_env.monkeypatch.setattr(
        routes_chat, "stream_answer", make_stream(["Partial "], error=RuntimeError("boom"))
    )
    post_chat()
    assert len(chat_env.traces) == 1
    assert chat_env.traces[0].error == "RuntimeError: boom"


def test_rate_limit_error_writes_one_trace(chat_env):
    """AC-5: RateLimitError case -> exactly one trace with error starting "RateLimitError: "."""
    chat_env.monkeypatch.setattr(routes_chat, "stream_answer", make_stream([], error=rate_limit_error()))
    post_chat()
    assert len(chat_env.traces) == 1
    assert chat_env.traces[0].error.startswith("RateLimitError: ")


@pytest.mark.parametrize(
    ("tokens", "make_error", "error_type"),
    [
        (["Partial "], lambda: RuntimeError("boom"), RuntimeError),
        ([], rate_limit_error, groq.RateLimitError),
    ],
    ids=["runtime-error", "rate-limit-error"],
)
def test_stream_error_is_logged(chat_env, caplog, tokens, make_error, error_type):
    """AC-6: the exception is logged at ERROR by app.api.routes_chat, with exc_info."""
    caplog.set_level(logging.ERROR, logger="app.api.routes_chat")
    chat_env.monkeypatch.setattr(routes_chat, "stream_answer", make_stream(tokens, error=make_error()))
    post_chat()
    records = [
        r for r in caplog.records
        if r.name == "app.api.routes_chat" and r.levelno == logging.ERROR
    ]
    assert len(records) >= 1
    record = records[0]
    assert record.exc_info is not None
    assert isinstance(record.exc_info[1], error_type)


def test_normal_stream_ends_with_done(chat_env):
    """AC-7: a normal stream ends with done and has no error event."""
    response = post_chat()
    assert response.status_code == 200
    events = parse_events(response)
    types = [e["type"] for e in events]
    assert types == ["citations", "token", "token", "done"]
    assert "error" not in types


# --- pinned existing behavior ---------------------------------------------


def test_chat_without_token_returns_401(clear_overrides):
    """AC-8: POST /api/chat without Authorization -> 401 (only get_db overridden)."""

    def fake_db():
        yield ExplodingSession()

    app.dependency_overrides[get_db] = fake_db
    client = TestClient(app)
    response = client.post("/api/chat", json={"question": QUESTION})
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("question", "status"),
    [("", 422), ("a" * 501, 422), ("a" * 500, 200)],
    ids=["empty", "501-chars", "500-chars"],
)
def test_question_length_limits(chat_env, question, status):
    """AC-9: question "" -> 422, 501 chars -> 422, 500 chars -> 200."""
    response = post_chat(question)
    assert response.status_code == status


@pytest.mark.parametrize(
    "payload",
    [
        {"email": "user@example.com", "password": "a" * 7},
        {"email": "user@example.com", "password": "a" * 73},
        {"email": "not-an-email", "password": "a" * 12},
    ],
    ids=["password-7", "password-73", "bad-email"],
)
def test_register_validation_returns_422(clear_overrides, payload):
    """AC-10: register rejects short/long passwords and invalid email with 422, without using the session."""

    def fake_db():
        yield ExplodingSession()

    app.dependency_overrides[get_db] = fake_db
    client = TestClient(app)
    response = client.post("/api/auth/register", json=payload)
    assert response.status_code == 422
