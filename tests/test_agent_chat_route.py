"""Tests for routing in /api/chat and the new trace fields (docs/specs/agent-chat.md, AC-9 to AC-14).

The harness (env fixture, CHUNKS, make_stream, post, events) is copied from
tests/test_chat_route.py and tests/test_multi_turn_chat.py. `route_message` is replaced by
fakes returning Route objects, so no model is called.
"""

import dataclasses
import inspect
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.agent.router as router
import app.api.routes_chat as routes_chat
from app.agent.loop import AgentResult, Step
from app.agent.router import RAG_MARKER, Route
from app.agent.tools import AgentContext
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.main import app
from app.rag.retriever import RetrievedChunk
from app.trace import ChatTrace, to_json_line

QUESTION = "What is the overtime salary threshold?"
PREVIOUS = "What does the learned professional exemption require?"
FOLLOW_UP = "Does that cover nurses?"
REWRITE = "Does the learned professional exemption cover nurses?"
TICKET_MESSAGE = "Please file a complaint: my employer has not paid my overtime."
TOKENS = ["The threshold ", "is $684 ", "per week."]
PROMPT_TOKENS = 1800
COMPLETION_TOKENS = 40
QUEUE_SECONDS = 0.25
INPUT_PER_MILLION = 0.15
OUTPUT_PER_MILLION = 0.60
ANSWER_COST = PROMPT_TOKENS * INPUT_PER_MILLION / 1e6 + COMPLETION_TOKENS * OUTPUT_PER_MILLION / 1e6
ROUTING_COST = 0.002
USER_ID = 7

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
        name="create_ticket",
        outcome="ok",
        seconds=0.05,
        arguments={"category": "wages", "summary": "Unpaid overtime."},
    ),
    Step(kind="model", name="fake-model", outcome="ok", seconds=0.3),
]
AGENT_ROUTE = Route(
    "agent",
    "Your ticket is #7.",
    AgentResult("Your ticket is #7.", "answer", AGENT_STEPS, ROUTING_COST),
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
    search_calls = []
    stream_calls = []
    settle_calls = []
    route_calls = []
    state = SimpleNamespace(route=RAG_ROUTE, rewrite_to=None)

    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(settings, "input_per_million", INPUT_PER_MILLION)
    monkeypatch.setattr(settings, "output_per_million", OUTPUT_PER_MILLION)

    def fake_search(*args, **kwargs):
        search_calls.append((args, kwargs))
        return list(CHUNKS)

    def fake_standalone(question, previous):
        return question if state.rewrite_to is None else state.rewrite_to

    def fake_route_message(*args, **kwargs):
        bound = inspect.signature(router.route_message).bind(*args, **kwargs)
        route_calls.append(bound.arguments)
        return state.route

    monkeypatch.setattr(routes_chat, "search", fake_search)
    monkeypatch.setattr(routes_chat, "stream_answer", make_stream(TOKENS, stream_calls))
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "standalone_question", fake_standalone)
    monkeypatch.setattr(routes_chat, "settle", lambda record_id, cost_usd: settle_calls.append(cost_usd))
    monkeypatch.setattr(routes_chat, "route_message", fake_route_message)
    # The real tools and providers are not needed: route_message is replaced.
    monkeypatch.setattr(routes_chat, "build_tools", lambda session_factory: [])
    monkeypatch.setattr(routes_chat, "default_providers", lambda: [])

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=USER_ID, email="owner@example.com")
    yield SimpleNamespace(
        traces=traces,
        search_calls=search_calls,
        stream_calls=stream_calls,
        settle_calls=settle_calls,
        route_calls=route_calls,
        state=state,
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


def assert_todays_rag_events(evs):
    assert evs[0]["type"] == "citations"
    assert [(c["title"], c["article_no"]) for c in evs[0]["items"]] == [
        (c.title, c.article_no) for c in CHUNKS
    ]
    assert [e["type"] for e in evs[1:-1]] == ["token"] * len(TOKENS)
    assert [e["text"] for e in evs[1:-1]] == TOKENS
    assert evs[-1] == {"type": "done"}
    assert len(evs) == len(TOKENS) + 2


# --- AC-9 -------------------------------------------------------------------------


def test_rag_route_events_are_todays(env):
    """AC-9: with a RAG route, the events are exactly today's: citations, tokens, done."""
    response = post({"question": QUESTION})
    assert response.status_code == 200
    evs = events(response)

    assert_todays_rag_events(evs)
    assert not any(e["type"] in ("query", "steps") for e in evs)
    assert len(env.route_calls) == 1
    assert len(env.search_calls) == 1
    assert env.stream_calls == [QUESTION]


def test_rag_route_with_rewrite_adds_query_event(env):
    """AC-9: with a RAG route and a rewritten follow-up, the query event comes first, then today's events."""
    env.state.rewrite_to = REWRITE
    response = post({"question": FOLLOW_UP, "previous_questions": [PREVIOUS]})
    evs = events(response)

    assert evs[0] == {"type": "query", "question": REWRITE}
    assert_todays_rag_events(evs[1:])
    assert env.stream_calls == [REWRITE]


def test_route_message_receives_rewritten_query_and_context(env):
    """AC-9: route_message received the rewritten query and an AgentContext with the user's id
    and the user's own question as last_user_message."""
    env.state.rewrite_to = REWRITE
    post({"question": FOLLOW_UP, "previous_questions": [PREVIOUS]})

    assert len(env.route_calls) == 1
    call = env.route_calls[0]
    assert call["query"] == REWRITE
    context = call["context"]
    assert isinstance(context, AgentContext)
    assert context.user_id == USER_ID
    assert context.last_user_message == FOLLOW_UP


def test_route_message_receives_question_when_not_rewritten(env):
    """AC-9: without a rewrite, route_message receives the question itself as query."""
    post({"question": QUESTION})

    call = env.route_calls[0]
    assert call["query"] == QUESTION
    assert call["context"] == AgentContext(user_id=USER_ID, last_user_message=QUESTION)


# --- AC-10 ------------------------------------------------------------------------


def test_agent_route_events(env):
    """AC-10: with an agent route, the events are steps, one token with the answer, and done."""
    env.state.route = AGENT_ROUTE
    response = post({"question": TICKET_MESSAGE})
    assert response.status_code == 200
    evs = events(response)

    assert evs == [
        {"type": "steps", "items": [{"tool": "create_ticket", "outcome": "ok"}]},
        {"type": "token", "text": "Your ticket is #7."},
        {"type": "done"},
    ]


def test_agent_route_does_not_retrieve_or_answer(env):
    """AC-10: with an agent route, search and stream_answer are not called."""
    env.state.route = AGENT_ROUTE
    response = post({"question": TICKET_MESSAGE})
    events(response)

    assert env.search_calls == []
    assert env.stream_calls == []


def test_agent_route_with_rewrite_starts_with_query_event(env):
    """AC-10: a rewritten message on the agent route starts with the query event, as today."""
    env.state.route = AGENT_ROUTE
    env.state.rewrite_to = REWRITE
    evs = events(post({"question": FOLLOW_UP, "previous_questions": [PREVIOUS]}))

    assert evs == [
        {"type": "query", "question": REWRITE},
        {"type": "steps", "items": [{"tool": "create_ticket", "outcome": "ok"}]},
        {"type": "token", "text": "Your ticket is #7."},
        {"type": "done"},
    ]


def test_agent_route_steps_list_only_tool_steps_in_order(env):
    """AC-10: the steps event lists the tool steps in order, with their outcomes."""
    steps = [
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.1),
        Step(kind="tool", name="search_federal_register", outcome="bad_response", seconds=0.2),
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.1),
        Step(kind="tool", name="handoff_to_human", outcome="ok", seconds=0.05),
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.1),
    ]
    env.state.route = Route(
        "agent", "A person will reply.", AgentResult("A person will reply.", "answer", steps, ROUTING_COST)
    )
    evs = events(post({"question": TICKET_MESSAGE}))

    assert evs[0] == {
        "type": "steps",
        "items": [
            {"tool": "search_federal_register", "outcome": "bad_response"},
            {"tool": "handoff_to_human", "outcome": "ok"},
        ],
    }


# --- AC-11 ------------------------------------------------------------------------


def test_trace_rag_route(env):
    """AC-11: the RAG trace has route, route_ms, agent_steps and agent_stop_reason."""
    events(post({"question": QUESTION}))

    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.route == "rag"
    assert isinstance(trace.route_ms, int)
    assert trace.route_ms >= 0
    assert trace.agent_stop_reason == "terminal_tool"

    assert isinstance(trace.agent_steps, list)
    assert len(trace.agent_steps) == len(RAG_STEPS)
    for step_dict, step in zip(trace.agent_steps, RAG_STEPS):
        # Model steps also carry cached_tokens (docs/specs/prompt-caching.md, amendment 1).
        assert set(step_dict) == _step_keys(step_dict)
        assert (step_dict["kind"], step_dict["name"], step_dict["outcome"]) == (
            step.kind,
            step.name,
            step.outcome,
        )
        # ms is the step's duration in milliseconds; rounding is not specified.
        assert abs(step_dict["ms"] - step.seconds * 1000) <= 1


def test_trace_rag_route_keeps_todays_fields(env):
    """AC-11: on the RAG route the trace keeps today's sources and token counts."""
    events(post({"question": QUESTION}))

    trace = env.traces[0]
    assert [s["title"] for s in trace.sources] == [c.title for c in CHUNKS]
    assert trace.prompt_tokens == PROMPT_TOKENS
    assert trace.completion_tokens == COMPLETION_TOKENS


def test_trace_agent_steps_hold_no_question_text(env):
    """AC-11: agent_steps hold no arguments, so no question text."""
    env.state.route = AGENT_ROUTE
    events(post({"question": TICKET_MESSAGE}))

    trace = env.traces[0]
    line = json.dumps(trace.agent_steps)
    assert "Unpaid overtime." not in line
    assert all(set(d) == _step_keys(d) for d in trace.agent_steps)


def _step_keys(step_dict: dict) -> set[str]:
    """The keys a trace step may have: model steps add cached_tokens, a number
    (docs/specs/prompt-caching.md, amendment 1); tool steps keep the original four."""
    keys = {"kind", "name", "outcome", "ms"}
    return keys | {"cached_tokens"} if step_dict.get("kind") == "model" else keys


# --- AC-12 ------------------------------------------------------------------------


def test_trace_agent_route(env):
    """AC-12: the agent trace has route agent, no sources, no tokens, and the routing cost."""
    env.state.route = AGENT_ROUTE
    events(post({"question": TICKET_MESSAGE}))

    assert len(env.traces) == 1
    trace = env.traces[0]
    assert trace.route == "agent"
    assert trace.sources == []
    assert trace.prompt_tokens is None
    assert trace.completion_tokens is None
    assert trace.cost_usd == pytest.approx(ROUTING_COST)
    assert trace.agent_stop_reason == "answer"
    assert [d["name"] for d in trace.agent_steps] == [s.name for s in AGENT_STEPS]
    assert isinstance(trace.route_ms, int) and trace.route_ms >= 0


# --- AC-13 ------------------------------------------------------------------------


def test_settle_rag_route_adds_routing_cost(env):
    """AC-13: on the RAG route, settle receives the answer's cost plus the routing cost."""
    events(post({"question": QUESTION}))

    assert env.settle_calls == [pytest.approx(ANSWER_COST + ROUTING_COST)]


def test_settle_agent_route_is_routing_cost(env):
    """AC-13: on the agent route, settle receives the routing cost."""
    env.state.route = AGENT_ROUTE
    events(post({"question": TICKET_MESSAGE}))

    assert env.settle_calls == [pytest.approx(ROUTING_COST)]


# --- AC-14 ------------------------------------------------------------------------

NEW_FIELDS = ["route", "route_ms", "agent_steps", "agent_stop_reason"]


def old_trace():
    return ChatTrace(
        request_id="abc123",
        timestamp="2026-12-11T08:15:02.123Z",
        user_id=USER_ID,
        question=None,
        question_chars=38,
        include_history=False,
        about_rulemaking=False,
        sources=[],
        model="openai/gpt-oss-120b",
        prompt_version="0123456789ab",
        top_k=5,
        retrieval_ms=12,
        first_token_ms=300,
        total_ms=900,
        prompt_tokens=1800,
        completion_tokens=40,
        llm_queue_ms=250,
        cost_usd=0.000294,
        declined=False,
        answer_chars=120,
        error=None,
        previous_questions=0,
        rewritten=False,
        rewrite_ms=None,
        standalone_question=None,
    )


def test_old_trace_builds_with_new_defaults():
    """AC-14: ChatTrace builds without the four new fields, which default to None."""
    trace = old_trace()
    assert trace.route is None
    assert trace.route_ms is None
    assert trace.agent_steps is None
    assert trace.agent_stop_reason is None


def test_to_json_line_writes_new_fields_after_standalone_question():
    """AC-14: to_json_line writes the four new fields right after standalone_question."""
    keys = list(json.loads(to_json_line(old_trace())).keys())
    at = keys.index("standalone_question")
    assert keys[at + 1 : at + 5] == NEW_FIELDS
    data = json.loads(to_json_line(old_trace()))
    assert all(data[name] is None for name in NEW_FIELDS)


def test_chat_trace_field_order():
    """AC-14: the four new fields follow standalone_question in the dataclass."""
    names = [f.name for f in dataclasses.fields(ChatTrace)]
    at = names.index("standalone_question")
    assert names[at + 1 : at + 5] == NEW_FIELDS
