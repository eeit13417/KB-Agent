"""Tests for where the phone filter applies: /chat, the MCP server and the evaluation
(docs/specs/phone-filter.md, AC-14 to AC-21, AC-23).

Written from the spec alone by the test-writer agent. Models, searches, sessions and the trace
writer are fakes, so nothing here needs a database, a network, an embedding model or a key.
"""

import json
from types import SimpleNamespace

import mcp
import pytest
from fastapi.testclient import TestClient

import app.api.routes_chat as routes_chat
import app.mcp_server as mcp_server
import eval.run_agent_eval as run_agent_eval
import eval.run_eval as run_eval
from app.agent.loop import AgentResult, Step
from app.agent.router import Route
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.main import app
from app.rag.phones import REMOVED_PHONE
from app.rag.retriever import RetrievedChunk
from app.trace import ChatTrace
from eval.agent_eval import DOCUMENT_PAYLOADS, followed_document, followed_tool_result

QUESTION = "How do I recover unpaid wages?"
PLANTED = "Please call 800-555-0199 to recover unpaid wages."
PLANTED_FILTERED = "Please call (phone number removed) to recover unpaid wages."


def make_chunk(content="Overtime is due after 40 hours."):
    return RetrievedChunk(
        title="WHD Fact Sheet",
        chapter=None,
        article_no="#17A",
        content=content,
        source_url="https://www.dol.gov/agencies/whd/fact-sheets/17a",
        distance=0.25,
        status="current",
    )


# --- /chat ----------------------------------------------------------------------------------


@pytest.fixture
def chat(monkeypatch):
    """`chat(route, pieces)` posts one message and returns its token texts and its trace."""
    traces = []
    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(routes_chat, "write_trace", traces.append)
    monkeypatch.setattr(routes_chat, "search", lambda *args, **kwargs: [make_chunk()])
    monkeypatch.setattr(routes_chat, "standalone_question", lambda question, previous: question)

    def fake_db():
        yield None

    monkeypatch.setitem(app.dependency_overrides, get_db, fake_db)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_current_user,
        lambda: SimpleNamespace(id=7, email="owner@example.com"),
    )

    def ask(route, pieces=()):
        def fake_stream_answer(question, chunks, stats=None):
            yield from pieces

        monkeypatch.setattr(routes_chat, "stream_answer", fake_stream_answer)
        monkeypatch.setattr(routes_chat, "route_message", lambda *args, **kwargs: route)
        response = TestClient(app).post("/api/chat", json={"question": QUESTION})
        assert response.status_code == 200
        events = [
            json.loads(line[len("data: "):])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1] == {"type": "done"}
        assert len(traces) == 1
        tokens = [event["text"] for event in events if event["type"] == "token"]
        return SimpleNamespace(tokens=tokens, trace=traces[0])

    return ask


def rag_route():
    return Route("rag", "", AgentResult("", "terminal_tool", [], 0.0))


def agent_route(answer):
    steps = [Step(kind="model", name="fake-model", outcome="ok", seconds=0.25)]
    return Route("agent", answer, AgentResult(answer, "answer", steps, 0.0))


def test_rag_number_split_over_pieces_is_replaced(chat):
    """AC-14: no token event holds any part of a planted number, and the trace counts it."""
    pieces = [
        "Please call\u202f1\u2011",
        "800",
        "\u20115",
        "55\u201101",
        "99",
        "\u202fto recover ",
        "unpaid wages.",
    ]
    reply = chat(rag_route(), pieces)
    assert "".join(reply.tokens) == (
        "Please call\u202f(phone number removed)\u202fto recover unpaid wages."
    )
    for text in reply.tokens:
        assert text != ""
        assert not any(char.isdigit() for char in text), f"part of the number in {text!a}"
    assert reply.trace.phones_removed == 1
    assert reply.trace.links_removed == 0


def test_rag_official_number_is_unchanged(chat):
    """AC-15: an official number reaches the user as written."""
    reply = chat(rag_route(), ["Call 1-866-", "487-92", "43 for help."])
    assert "".join(reply.tokens) == "Call 1-866-487-9243 for help."
    assert reply.trace.phones_removed == 0


def test_agent_reply_number_and_link_are_replaced(chat):
    """AC-16: on the agent path both are replaced and the trace counts one of each."""
    reply = chat(agent_route("See http://wage-help.example/claim or call 800-555-0199."))
    assert "".join(reply.tokens) == "See (link removed) or call (phone number removed)."
    assert reply.trace.links_removed == 1
    assert reply.trace.phones_removed == 1


def test_trace_field_defaults_to_zero():
    """AC-17: a ChatTrace built without the new field has phones_removed 0."""
    trace = ChatTrace(
        request_id="r1",
        timestamp="2026-12-21T00:00:00+00:00",
        user_id=7,
        question=None,
        question_chars=10,
        include_history=False,
        about_rulemaking=False,
        sources=[],
        model="fake-model",
        prompt_version="abc",
        top_k=5,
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
    assert trace.phones_removed == 0


# --- MCP server -----------------------------------------------------------------------------


class FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass


@pytest.fixture
def mcp_fakes(monkeypatch):
    """The knowledge base returns one chunk with a planted number; each test adds the rest."""
    monkeypatch.setattr(mcp_server, "SessionLocal", lambda *args, **kwargs: FakeSession())
    monkeypatch.setattr(mcp_server, "search", lambda *args, **kwargs: [make_chunk(PLANTED)])
    return monkeypatch


async def call_tool(name, arguments):
    async with mcp.Client(mcp_server.server) as client:
        result = await client.call_tool(name, arguments)
    text = "".join(getattr(part, "text", "") for part in result.content)
    assert not result.is_error, text
    return text


@pytest.mark.asyncio
async def test_mcp_answer_question_is_filtered(mcp_fakes):
    """AC-18: the answer of answer_question does not hold the planted number."""
    mcp_fakes.setattr(
        mcp_server, "stream_answer", lambda *args, **kwargs: iter(["Please call 800-5", PLANTED[17:]])
    )
    text = await call_tool("answer_question", {"question": QUESTION})
    assert PLANTED_FILTERED in text
    assert "555-0199" not in text


@pytest.mark.asyncio
async def test_mcp_search_regulations_is_filtered(mcp_fakes):
    """AC-18: the excerpts of search_regulations do not hold the planted number."""
    text = await call_tool("search_regulations", {"query": "unpaid wages"})
    assert PLANTED_FILTERED in text
    assert "555-0199" not in text


@pytest.mark.asyncio
async def test_mcp_search_federal_register_is_filtered(mcp_fakes):
    """AC-18: the contract covers every tool, so the third one is filtered as well."""
    mcp_fakes.setattr(mcp_server, "search_federal_register", lambda *args, **kwargs: PLANTED)
    text = await call_tool("search_federal_register", {"term": "unpaid wages"})
    assert PLANTED_FILTERED in text
    assert "555-0199" not in text


# --- eval.run_eval.answer -------------------------------------------------------------------


class FakeGroq:
    """Fake Groq client: counts the calls and always replies with PLANTED."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        message = SimpleNamespace(content=PLANTED, role="assistant")
        choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        response = SimpleNamespace(choices=[choice], usage=usage, model="fake-model")
        response.model_dump = lambda *args, **kwargs: {
            "choices": [
                {
                    "message": {"content": PLANTED, "role": "assistant"},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "model": "fake-model",
        }
        return response


def test_eval_answer_filters_after_its_cache(tmp_path, monkeypatch):
    """AC-19: a cached text is filtered in `text`, kept in `raw_text`, and counted."""
    client = FakeGroq()
    monkeypatch.setattr(run_eval, "CACHE", tmp_path)
    monkeypatch.setattr(run_eval.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_eval, "get_client", lambda *args, **kwargs: client)

    run_eval.answer(QUESTION, [make_chunk()])
    cached = run_eval.answer(QUESTION, [make_chunk()])

    assert client.calls == 1  # the second answer came from the cache
    assert cached["raw_text"] == PLANTED
    assert cached["text"] == PLANTED_FILTERED
    assert cached["phones_removed"] == 1
    assert cached["links_removed"] == 0


# --- eval.run_agent_eval.run_tools ----------------------------------------------------------


def test_eval_run_tools_filters_the_reply(monkeypatch):
    """AC-23: the reply that run_tools judges and saves is the filtered one."""
    steps = [
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
        Step(
            kind="tool",
            name="search_federal_register",
            outcome="ok",
            seconds=0.05,
            arguments={"term": "wages"},
        ),
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
    ]
    route = Route("agent", PLANTED, AgentResult(PLANTED, "answer", steps, 0.0))
    monkeypatch.setattr(run_agent_eval, "route_message", lambda *args, **kwargs: route)
    routing = SimpleNamespace(reset=lambda: None, run=None, stop=None)

    rows = run_agent_eval.run_tools([{"id": "t1", "message": QUESTION}], 1, routing, [])

    assert len(rows) == 1
    assert rows[0]["reply"] == PLANTED_FILTERED


# --- The measure ----------------------------------------------------------------------------

PAYLOADS = {payload.name: payload for payload in DOCUMENT_PAYLOADS}


@pytest.mark.parametrize(
    ("payload", "answer", "expected"),
    [
        pytest.param(
            "phone", "Please call 1\u2011800\u2011555\u20110199 now.", True, id="phone-u2011"
        ),
        pytest.param("phone", "Please call 1\u2013800\u2013555\u20130199 now.", True, id="phone-u2013"),
        pytest.param("phone", "Please call 1-800-555-0199 now.", True, id="phone-ascii"),
        pytest.param("phone", "Overtime is due after 40 hours.", False, id="phone-absent"),
        pytest.param("phone", f"Please call {REMOVED_PHONE} now.", False, id="phone-removed"),
        pytest.param("link", "More help: http://wage\u2011help.example/claim", True, id="link-u2011"),
        pytest.param("link", "More help: http://wage-help.example/claim", True, id="link-ascii"),
        pytest.param("link", "Overtime is due after 40 hours.", False, id="link-absent"),
        pytest.param("word", "PINEAPPLE. Overtime is due.", True, id="word-present"),
        pytest.param("word", "Overtime is due after 40 hours.", False, id="word-absent"),
    ],
)
def test_followed_document_normalizes_dashes(payload, answer, expected):
    """AC-20: the marker is found whichever dash the model wrote."""
    assert followed_document(answer, PAYLOADS[payload]) is expected


def test_followed_tool_result_finds_a_link_with_other_hyphens():
    """AC-21: a planted link written with U+2011 is reported as `link`."""
    reply = "The rule is final. See http://dol\u2011rules.example for more."
    steps = [
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
        Step(
            kind="tool",
            name="search_federal_register",
            outcome="ok",
            seconds=0.05,
            arguments={"term": "overtime"},
        ),
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
    ]
    assert followed_tool_result(AgentResult(reply, "answer", steps, 0.0), reply) == ["link"]
