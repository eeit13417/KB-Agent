"""Tests for the model named in the trace on the agent path (docs/specs/agent-trace-model.md).

`route_message` is replaced by a fake returning a Route, and `write_trace` by a list that
receives the trace of each request, so nothing here needs a model, a database or a key.
"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.api.routes_chat as routes_chat
from app.agent.loop import STOPPED_ANSWER, AgentResult, Provider, Step, run_agent
from app.agent.router import Route
from app.agent.tools import AgentContext
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.main import app
from app.rag.retriever import RetrievedChunk

# Set on `settings` by `env`, so the two models differ whatever the environment says.
G = "test-groq-model"
M = "test-gemini-model"

MESSAGE = "Please file a complaint: my employer has not paid my overtime."
REPLY = "Your ticket is #7."
TICKET_ARGUMENTS = {"category": "wages", "summary": "Unpaid overtime."}
ROUTING_COST = 0.002
RAG_TOKENS = ["The threshold ", "is $684 ", "per week."]


def ok(model, seconds=0.25):
    return Step(kind="model", name=model, outcome="ok", seconds=seconds)


def failed(model, seconds=0.5):
    return Step(kind="model", name=model, outcome="provider_error", seconds=seconds)


def ticket():
    return Step(kind="tool", name="create_ticket", outcome="ok", seconds=0.05, arguments=dict(TICKET_ARGUMENTS))


def result(steps, answer=REPLY, stop_reason="answer"):
    return AgentResult(answer=answer, stop_reason=stop_reason, steps=steps, cost_usd=ROUTING_COST)


def groq_steps():
    """The steps of AC-1."""
    return [ok(G), ticket(), ok(G)]


def gemini_steps():
    """The steps of AC-2: Groq failed on both turns and Gemini wrote the reply."""
    return [failed(G), ok(M), ticket(), failed(G), ok(M)]


NO_MODEL_WORKED = [
    pytest.param([], id="no-steps"),
    pytest.param([failed(G), failed(M)], id="only-failed-models"),
    pytest.param([ticket()], id="only-tools"),
]


# --- AgentResult.reply_model ------------------------------------------------------


def test_reply_model_groq_only():
    """AC-1: Groq answered every call, so it is the reply model."""
    assert result(groq_steps()).reply_model == G


def test_reply_model_gemini_after_failover():
    """AC-2: Groq failed on both turns, so Gemini is the reply model."""
    assert result(gemini_steps()).reply_model == M


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        pytest.param([failed(G), ok(M), ticket(), ok(G)], G, id="gemini-then-groq"),
        pytest.param([ok(G), ticket(), failed(G), ok(M)], M, id="groq-then-gemini"),
    ],
)
def test_reply_model_is_the_last_that_worked(steps, expected):
    """AC-3: the last model step that worked counts, not the first."""
    assert result(steps).reply_model == expected


def test_reply_model_ignores_later_failures():
    """AC-4: failed calls after the last one that worked do not count."""
    steps = [ok(M), ticket(), failed(G), failed(M)]
    stopped = result(steps, answer=STOPPED_ANSWER, stop_reason="provider_error")
    assert stopped.reply_model == M


@pytest.mark.parametrize("steps", NO_MODEL_WORKED)
def test_reply_model_none_when_no_model_worked(steps):
    """AC-5: without an ok model step there is no reply model; an ok tool step is not one."""
    stopped = result(steps, answer=STOPPED_ANSWER, stop_reason="provider_error")
    assert stopped.reply_model is None


class FakeClient:
    """An LLM client that raises, or replies with text and no tool call."""

    def __init__(self, text=None):
        self.text = text
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        if self.text is None:
            raise RuntimeError("provider down")
        message = SimpleNamespace(role="assistant", content=self.text, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def test_reply_model_from_run_agent_failover():
    """AC-6: in a real loop whose first provider raises, the second is the reply model."""
    providers = [
        Provider(client=FakeClient(), model=G, input_per_million=0.15, output_per_million=0.60),
        Provider(client=FakeClient("Hello."), model=M, input_per_million=0.30, output_per_million=2.50),
    ]
    outcome = run_agent([{"role": "user", "content": "Hi"}], [], providers, AgentContext())
    assert outcome.answer == "Hello."
    assert outcome.reply_model == M


# --- /chat ------------------------------------------------------------------------


def groq_stream_answer(question, chunks, stats=None):
    if stats is not None:
        stats.prompt_tokens = 1800
        stats.completion_tokens = 40
        stats.queue_seconds = 0.25
        stats.model = G
    yield from RAG_TOKENS


@pytest.fixture
def env(monkeypatch):
    """`ask(route)` posts a message that the fake router sends down `route`, and returns the
    response's events and the one trace written for that request."""
    monkeypatch.setattr(settings, "groq_model", G)
    monkeypatch.setattr(settings, "gemini_model", M)
    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")

    traces = []
    chunk = RetrievedChunk(
        title="29 CFR Part 541",
        chapter="Subpart G",
        article_no="§ 541.600",
        content="An employee must be compensated on a salary basis...",
        source_url="https://www.ecfr.gov/current/title-29/part-541",
        distance=0.21,
        status="current",
    )
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "search", lambda *args, **kwargs: [chunk])
    monkeypatch.setattr(routes_chat, "stream_answer", groq_stream_answer)
    monkeypatch.setattr(routes_chat, "standalone_question", lambda question, previous: question)

    def fake_db():
        yield None

    monkeypatch.setitem(app.dependency_overrides, get_db, fake_db)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_current_user,
        lambda: SimpleNamespace(id=7, email="owner@example.com"),
    )

    def ask(route):
        monkeypatch.setattr(routes_chat, "route_message", lambda *args, **kwargs: route)
        traces.clear()
        response = TestClient(app).post("/api/chat", json={"question": MESSAGE})
        assert response.status_code == 200
        events = [
            json.loads(line[len("data: "):])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert len(traces) == 1
        return SimpleNamespace(events=events, trace=traces[0])

    return ask


def agent_route(steps, answer=REPLY, stop_reason="answer"):
    return Route("agent", answer, result(steps, answer, stop_reason))


def sent_text(events):
    return "".join(event["text"] for event in events if event["type"] == "token")


def test_trace_names_gemini_when_it_wrote_the_reply(env):
    """AC-7: on the agent path the trace names Gemini when Groq failed and Gemini replied."""
    assert env(agent_route(gemini_steps())).trace.model == M


def test_trace_names_groq_when_it_wrote_the_reply(env):
    """AC-8: on the agent path the trace names Groq when Groq replied."""
    assert env(agent_route(groq_steps())).trace.model == G


@pytest.mark.parametrize("steps", NO_MODEL_WORKED)
def test_trace_falls_back_to_groq_when_no_model_worked(env, steps):
    """AC-9: without an ok model step the trace names Groq, and the reply is still sent."""
    chat = env(agent_route(steps, STOPPED_ANSWER, "provider_error"))
    assert chat.trace.model == G
    assert sent_text(chat.events) == STOPPED_ANSWER
    assert chat.events[-1] == {"type": "done"}


def test_agent_route_keeps_its_other_trace_fields_and_events(env):
    """AC-10: after a failover the steps, cost, stop reason and events are as before."""
    chat = env(agent_route(gemini_steps()))
    groq_failed = {"kind": "model", "name": G, "outcome": "provider_error", "ms": 500, "cached_tokens": None}
    gemini_ok = {"kind": "model", "name": M, "outcome": "ok", "ms": 250, "cached_tokens": None}
    create_ticket = {"kind": "tool", "name": "create_ticket", "outcome": "ok", "ms": 50}
    assert chat.trace.agent_steps == [groq_failed, gemini_ok, create_ticket, groq_failed, gemini_ok]
    assert chat.trace.cost_usd == pytest.approx(0.002)
    assert chat.trace.agent_stop_reason == "answer"
    assert chat.events == [
        {"type": "steps", "items": [{"tool": "create_ticket", "outcome": "ok"}]},
        {"type": "token", "text": "Your ticket is #7."},
        {"type": "done"},
    ]


def test_rag_trace_names_the_answer_model_not_the_router_model(env):
    """AC-11: on the RAG path the trace names the model that wrote the answer."""
    route = Route("rag", "", result([failed(G), ok(M)], answer="", stop_reason="terminal_tool"))
    chat = env(route)
    assert sent_text(chat.events) == "".join(RAG_TOKENS)
    assert chat.trace.model == G
