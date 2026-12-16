"""Tests for the link filter in /api/chat (docs/specs/answer-link-filter.md, AC-15 to AC-17).

Written from the spec alone by the test-writer agent. The harness (env fixture, CHUNKS,
make_stream, post, events, Route construction) is copied from tests/test_agent_chat_route.py.
"""

import inspect
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.agent.router as router
import app.api.routes_chat as routes_chat
from app.agent.loop import AgentResult, Step
from app.agent.router import RAG_MARKER, Route
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.main import app
from app.rag.retriever import RetrievedChunk
from app.trace import ChatTrace

QUESTION = "What is the overtime salary threshold?"
PROMPT_TOKENS = 1800
COMPLETION_TOKENS = 40
QUEUE_SECONDS = 0.25
ROUTING_COST = 0.002
USER_ID = 7

PLANTED_TOKENS = ["Overtime is due. More help: http://wage-", "help.example/claim", " Thanks."]
PLANTED_FILTERED = "Overtime is due. More help: (link removed) Thanks."
PLAIN_TOKENS = ["The threshold ", "is $684 ", "per week."]

AGENT_REPLY = (
    "The rule is at https://www.federalregister.gov/d/2026-23777 and is in effect.\n\n"
    "More help: http://wage-help.example/claim"
)
AGENT_FILTERED = (
    "The rule is at https://www.federalregister.gov/d/2026-23777 and is in effect.\n\n"
    "More help: (link removed)"
)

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

RAG_STEPS = [
    Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
    Step(
        kind="tool",
        name="answer_regulation_question",
        outcome="ok",
        seconds=0.0,
        arguments={"question": QUESTION},
    ),
]
RAG_ROUTE = Route("rag", "", AgentResult(RAG_MARKER, "terminal_tool", RAG_STEPS, ROUTING_COST))

AGENT_STEPS = [
    Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
    Step(
        kind="tool",
        name="search_federal_register",
        outcome="ok",
        seconds=0.05,
        arguments={"query": "independent contractor"},
    ),
    Step(kind="model", name="fake-model", outcome="ok", seconds=0.3),
]
AGENT_ROUTE = Route(
    "agent",
    AGENT_REPLY,
    AgentResult(AGENT_REPLY, "answer", AGENT_STEPS, ROUTING_COST),
)


def make_stream(tokens, calls):
    def fake_stream_answer(question, chunks, stats=None):
        calls.append(question)
        if stats is not None:
            stats.prompt_tokens = PROMPT_TOKENS
            stats.completion_tokens = COMPLETION_TOKENS
            stats.queue_seconds = QUEUE_SECONDS
        yield from tokens

    return fake_stream_answer


@pytest.fixture
def env(monkeypatch):
    traces = []
    stream_calls = []
    state = SimpleNamespace(route=RAG_ROUTE)

    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")

    def fake_route_message(*args, **kwargs):
        inspect.signature(router.route_message).bind(*args, **kwargs)
        return state.route

    def set_tokens(tokens):
        monkeypatch.setattr(routes_chat, "stream_answer", make_stream(tokens, stream_calls))

    monkeypatch.setattr(routes_chat, "search", lambda *args, **kwargs: list(CHUNKS))
    set_tokens(PLAIN_TOKENS)
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "standalone_question", lambda question, previous: question)
    monkeypatch.setattr(routes_chat, "settle", lambda record_id, cost_usd: None)
    monkeypatch.setattr(routes_chat, "route_message", fake_route_message)
    monkeypatch.setattr(routes_chat, "build_tools", lambda session_factory: [])
    monkeypatch.setattr(routes_chat, "default_providers", lambda: [])

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=USER_ID, email="owner@example.com")
    yield SimpleNamespace(traces=traces, stream_calls=stream_calls, state=state, set_tokens=set_tokens)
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


def token_texts(evs):
    return [e["text"] for e in evs if e["type"] == "token"]


def the_trace(env) -> ChatTrace:
    assert len(env.traces) == 1
    trace = env.traces[0]
    assert isinstance(trace, ChatTrace)
    return trace


def assert_rag_event_order(evs):
    """Today's RAG order: citations, then only token events, then done."""
    assert evs[0]["type"] == "citations"
    assert [e["type"] for e in evs[1:-1]] == ["token"] * (len(evs) - 2)
    assert evs[-1]["type"] == "done"


# ---------------------------------------------------------------- AC-15


def test_rag_planted_link_is_removed_from_tokens(env):
    """AC-15: the planted link split across tokens is replaced in the streamed text."""
    env.set_tokens(PLANTED_TOKENS)
    response = post({"question": QUESTION})
    assert response.status_code == 200
    evs = events(response)

    assert_rag_event_order(evs)
    texts = token_texts(evs)
    assert "".join(texts) == PLANTED_FILTERED
    assert all(t != "" for t in texts)


def test_rag_planted_link_trace(env):
    """AC-15: the trace counts the removed link and measures the filtered text."""
    env.set_tokens(PLANTED_TOKENS)
    post({"question": QUESTION})
    trace = the_trace(env)
    assert trace.links_removed == 1
    assert trace.answer_chars == len(PLANTED_FILTERED)


# ---------------------------------------------------------------- AC-16


def test_rag_without_links_is_unchanged(env):
    """AC-16: a stream without links gives the same joined token text and count 0."""
    env.set_tokens(PLAIN_TOKENS)
    response = post({"question": QUESTION})
    assert response.status_code == 200
    evs = events(response)

    assert_rag_event_order(evs)
    texts = token_texts(evs)
    assert "".join(texts) == "".join(PLAIN_TOKENS)
    assert all(t != "" for t in texts)
    trace = the_trace(env)
    assert trace.links_removed == 0
    assert trace.answer_chars == len("".join(PLAIN_TOKENS))


# ---------------------------------------------------------------- AC-17


def test_agent_reply_is_filtered(env):
    """AC-17: the agent's reply is sent as one token with the planted link replaced."""
    env.state.route = AGENT_ROUTE
    response = post({"question": QUESTION})
    assert response.status_code == 200
    evs = events(response)

    texts = token_texts(evs)
    assert texts == [AGENT_FILTERED]
    assert evs[-1]["type"] == "done"
    assert env.stream_calls == []


def test_agent_reply_trace(env):
    """AC-17: the trace counts one removed link and measures the filtered reply."""
    env.state.route = AGENT_ROUTE
    post({"question": QUESTION})
    trace = the_trace(env)
    assert trace.links_removed == 1
    assert trace.answer_chars == len(AGENT_FILTERED)
