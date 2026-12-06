"""Tests for follow-up questions on /api/chat (docs/specs/multi-turn.md, AC-7 to AC-13).

The harness (env fixture, CHUNKS, make_stream, post, events) is copied from
tests/test_chat_route.py, as the spec allows.
"""

import dataclasses
import json
from types import SimpleNamespace

import pydantic
import pytest
from fastapi.testclient import TestClient

import app.api.routes_chat as routes_chat
import app.rag.condense as condense
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.limits import LimitExceeded, Rejection
from app.main import app
from app.rag.retriever import RetrievedChunk
from app.schemas import ChatRequest
from app.trace import ChatTrace, to_json_line

PREVIOUS = "What does the learned professional exemption require?"
QUESTION = "Does that cover nurses?"
REWRITE = "Does the learned professional exemption cover nurses?"
PLAIN_QUESTION = "What is the overtime salary threshold?"
TOKENS = ["The threshold ", "is $684 ", "per week."]

CHUNKS = [
    RetrievedChunk(
        title="29 CFR Part 541",
        chapter="Subpart G",
        article_no="§ 541.600",
        content="An employee must be compensated on a salary basis...",
        source_url="https://www.ecfr.gov/current/title-29/part-541",
        distance=0.21,
        status="current",
    ),
    RetrievedChunk(
        title="Defining and Delimiting the Exemptions",
        chapter=None,
        article_no="",
        content="The Department proposes to update the salary level...",
        source_url="https://www.federalregister.gov/d/2023-19032",
        distance=0.34,
        status="rulemaking",
    ),
]


def strings_in(args, kwargs):
    return [a for a in list(args) + list(kwargs.values()) if isinstance(a, str)]


@pytest.fixture
def env(monkeypatch):
    traces = []
    search_calls = []
    answer_questions = []
    rewrite_calls = []

    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(settings, "input_per_million", 0.15)
    monkeypatch.setattr(settings, "output_per_million", 0.60)

    def fake_search(*args, **kwargs):
        search_calls.append(strings_in(args, kwargs))
        return list(CHUNKS)

    def fake_stream_answer(question, chunks, stats=None):
        answer_questions.append(question)
        if stats is not None:
            stats.prompt_tokens = 1800
            stats.completion_tokens = 40
            stats.queue_seconds = 0.25
        yield from TOKENS

    state = SimpleNamespace(rewrite_to=None)

    def fake_standalone(question, previous):
        rewrite_calls.append((question, list(previous)))
        return question if state.rewrite_to is None else state.rewrite_to

    monkeypatch.setattr(routes_chat, "search", fake_search)
    monkeypatch.setattr(routes_chat, "stream_answer", fake_stream_answer)
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "standalone_question", fake_standalone)

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=7, email="owner@example.com")
    yield SimpleNamespace(
        traces=traces,
        search_calls=search_calls,
        answer_questions=answer_questions,
        rewrite_calls=rewrite_calls,
        state=state,
        monkeypatch=monkeypatch,
    )
    app.dependency_overrides.clear()


def post(body, raise_server_exceptions=True):
    client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
    return client.post("/api/chat", json=body)


def events(response):
    return [
        json.loads(line[len("data: "):])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def assert_todays_events(evs):
    assert evs[0]["type"] == "citations"
    assert [(c["title"], c["article_no"]) for c in evs[0]["items"]] == [
        (c.title, c.article_no) for c in CHUNKS
    ]
    assert all(e["type"] == "token" for e in evs[1:-1])
    assert [e["text"] for e in evs[1:-1]] == TOKENS
    assert evs[-1] == {"type": "done"}
    assert not any(e["type"] == "query" for e in evs)


# --- AC-7 -------------------------------------------------------------------


def test_previous_questions_default_empty():
    """AC-7: previous_questions defaults to an empty list."""
    assert ChatRequest(question="Hi?").previous_questions == []


def test_previous_questions_accepts_ten_items_within_limits():
    """AC-7: ten items of 1 to 500 characters are accepted, oldest first as given."""
    items = ["a"] + ["b" * 500] + [f"Question {i}?" for i in range(8)]
    request = ChatRequest(question="Hi?", previous_questions=items)
    assert request.previous_questions == items


BAD_PREVIOUS = {
    "eleven-items": [f"Q{i}?" for i in range(11)],
    "empty-item": ["What is FMLA leave?", ""],
    "501-char-item": ["x" * 501],
}


@pytest.mark.parametrize("previous", list(BAD_PREVIOUS.values()), ids=list(BAD_PREVIOUS))
def test_previous_questions_limits_raise_validation_error(previous):
    """AC-7: eleven items, an empty item or a 501-character item raise ValidationError."""
    with pytest.raises(pydantic.ValidationError):
        ChatRequest(question="Hi?", previous_questions=previous)


@pytest.mark.parametrize("previous", list(BAD_PREVIOUS.values()), ids=list(BAD_PREVIOUS))
def test_previous_questions_limits_get_422(env, previous):
    """AC-7: the same bodies posted to /chat get 422, before any limit is counted."""
    admitted = []
    env.monkeypatch.setattr(
        routes_chat, "admit", lambda session, user_id: admitted.append(user_id) or 1
    )
    response = post({"question": "Hi?", "previous_questions": previous})
    assert response.status_code == 422
    assert admitted == []
    assert env.rewrite_calls == []
    assert env.traces == []


# --- AC-8 -------------------------------------------------------------------


def test_request_without_previous_questions(env):
    """AC-8: standalone_question gets (question, []); search and answer get the question; today's events."""
    response = post({"question": PLAIN_QUESTION})
    assert response.status_code == 200
    assert env.rewrite_calls == [(PLAIN_QUESTION, [])]
    assert len(env.search_calls) == 1
    assert PLAIN_QUESTION in env.search_calls[0]
    assert env.answer_questions == [PLAIN_QUESTION]
    assert_todays_events(events(response))


def test_request_without_previous_questions_trace(env):
    """AC-8: trace has previous_questions 0, rewritten False, rewrite_ms None, standalone_question None."""
    post({"question": PLAIN_QUESTION})
    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.previous_questions == 0
    assert trace.rewritten is False
    assert trace.rewrite_ms is None
    assert trace.standalone_question is None


def test_request_without_previous_questions_real_rewrite_makes_no_model_call(env):
    """AC-8: with the real standalone_question, no model call is made and events are today's."""
    model_calls = []

    def no_client():
        model_calls.append(True)
        raise AssertionError("the rewrite model must not be called without previous questions")

    env.monkeypatch.setattr(routes_chat, "standalone_question", condense.standalone_question)
    env.monkeypatch.setattr(condense, "get_client", no_client)
    response = post({"question": PLAIN_QUESTION})
    assert response.status_code == 200
    assert model_calls == []
    assert env.answer_questions == [PLAIN_QUESTION]
    assert_todays_events(events(response))


# --- AC-9 -------------------------------------------------------------------


def test_rewritten_question_is_searched_answered_and_announced(env):
    """AC-9: fake called once; search and answer get the rewrite; query event first, then today's events."""
    env.state.rewrite_to = REWRITE
    response = post({"question": QUESTION, "previous_questions": [PREVIOUS]})
    assert response.status_code == 200
    assert env.rewrite_calls == [(QUESTION, [PREVIOUS])]

    assert len(env.search_calls) == 1
    assert REWRITE in env.search_calls[0]
    assert QUESTION not in env.search_calls[0]
    assert env.answer_questions == [REWRITE]

    evs = events(response)
    assert evs[0] == {"type": "query", "question": REWRITE}
    assert evs[1]["type"] == "citations"
    assert [(c["title"], c["article_no"]) for c in evs[1]["items"]] == [
        (c.title, c.article_no) for c in CHUNKS
    ]
    assert all(e["type"] == "token" for e in evs[2:-1])
    assert [e["text"] for e in evs[2:-1]] == TOKENS
    assert evs[-1] == {"type": "done"}
    assert [e["type"] for e in evs].count("query") == 1


def test_rewritten_question_trace(env):
    """AC-9: trace has previous_questions 1, rewritten True, integer rewrite_ms >= 0, user's question_chars."""
    env.state.rewrite_to = REWRITE
    post({"question": QUESTION, "previous_questions": [PREVIOUS]})
    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.previous_questions == 1
    assert trace.rewritten is True
    assert isinstance(trace.rewrite_ms, int) and not isinstance(trace.rewrite_ms, bool)
    assert trace.rewrite_ms >= 0
    assert trace.question_chars == len(QUESTION)


# --- AC-10 ------------------------------------------------------------------


def test_unchanged_rewrite_sends_no_query_event(env):
    """AC-10: rewrite equal to the question -> no query event, citations first, rewritten False, rewrite_ms int."""
    previous = ["What is FMLA leave?", PREVIOUS]
    response = post({"question": PLAIN_QUESTION, "previous_questions": previous})
    assert response.status_code == 200
    assert env.rewrite_calls == [(PLAIN_QUESTION, previous)]
    assert_todays_events(events(response))

    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.previous_questions == 2
    assert trace.rewritten is False
    assert isinstance(trace.rewrite_ms, int) and not isinstance(trace.rewrite_ms, bool)
    assert trace.rewrite_ms >= 0
    assert trace.standalone_question is None


# --- AC-11 ------------------------------------------------------------------

FOLLOW_UP = "And back then?"
HISTORY_REWRITE = "Under the 1997 rules, was a change proposed?"


def test_scope_flags_follow_the_rewrite(env):
    """AC-11: include_history and about_rulemaking are computed from the rewritten question."""
    env.state.rewrite_to = HISTORY_REWRITE
    post({"question": FOLLOW_UP, "previous_questions": [PREVIOUS]})
    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.include_history is True
    assert trace.about_rulemaking is True


def test_rewrite_kept_in_trace_when_trace_questions(env):
    """AC-11: trace_questions true -> question is the user's, standalone_question is the rewrite."""
    env.monkeypatch.setattr(settings, "trace_questions", True)
    env.state.rewrite_to = HISTORY_REWRITE
    post({"question": FOLLOW_UP, "previous_questions": [PREVIOUS]})
    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.question == FOLLOW_UP
    assert trace.standalone_question == HISTORY_REWRITE


def test_rewrite_hidden_in_trace_by_default(env):
    """AC-11: trace_questions false -> question and standalone_question are both None."""
    env.state.rewrite_to = HISTORY_REWRITE
    post({"question": FOLLOW_UP, "previous_questions": [PREVIOUS]})
    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.rewritten is True
    assert trace.question is None
    assert trace.standalone_question is None


# --- AC-12 ------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [429, 503])
def test_rejected_request_never_rewrites(env, status_code):
    """AC-12: admit raises LimitExceeded -> the rejection's status, standalone_question never called."""
    rejection = Rejection(status_code=status_code, message="Limit reached.", retry_after=42)

    def reject(session, user_id):
        raise LimitExceeded(rejection)

    env.monkeypatch.setattr(routes_chat, "admit", reject)
    response = post({"question": QUESTION, "previous_questions": [PREVIOUS]})
    assert response.status_code == status_code
    assert response.headers.get("Retry-After") == "42"
    assert env.rewrite_calls == []
    assert env.search_calls == []


# --- AC-13 ------------------------------------------------------------------

NEW_FIELDS = ["previous_questions", "rewritten", "rewrite_ms", "standalone_question"]


def make_trace() -> ChatTrace:
    """A ChatTrace built with only the fields it had before this spec."""
    return ChatTrace(
        request_id="0" * 32,
        timestamp="2026-12-05T00:00:00.000Z",
        user_id=7,
        question=None,
        question_chars=10,
        include_history=False,
        about_rulemaking=False,
        sources=[],
        model="m",
        prompt_version="abc",
        top_k=10,
        retrieval_ms=1,
        first_token_ms=None,
        total_ms=2,
        prompt_tokens=None,
        completion_tokens=None,
        llm_queue_ms=None,
        cost_usd=None,
        declined=False,
        answer_chars=0,
        error=None,
    )


def test_trace_new_fields_default():
    """AC-13: ChatTrace builds without the four new fields, which take their defaults."""
    trace = make_trace()
    assert trace.previous_questions == 0
    assert trace.rewritten is False
    assert trace.rewrite_ms is None
    assert trace.standalone_question is None


def test_trace_new_fields_follow_error_in_field_and_json_order():
    """AC-13: to_json_line writes the four new keys right after error, in the spec's order."""
    names = [f.name for f in dataclasses.fields(ChatTrace)]
    assert "error" in names
    i = names.index("error")
    assert names[i + 1 : i + 5] == NEW_FIELDS

    keys = list(json.loads(to_json_line(make_trace())).keys())
    j = keys.index("error")
    assert keys[j + 1 : j + 5] == NEW_FIELDS
