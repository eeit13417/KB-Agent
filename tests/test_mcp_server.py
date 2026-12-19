"""Tests for the MCP server.

Spec: docs/specs/mcp-server.md

Tools are called through the SDK's in-memory client. `search`, `SessionLocal`,
`stream_answer` and `search_federal_register` are replaced on `app.mcp_server`, so no test
needs a database, an embedding model, a network or an API key.
"""

import json
import sys
from pathlib import Path

import anyio
import mcp
import pytest
import sqlalchemy.exc

import app.mcp_server as mcp_server
from app.agent.federal_register import FederalRegisterArgs
from app.agent.tools import AgentContext, ToolBadResponse, ToolPermissionDenied, ToolTimeout
from app.mcp_server import ANSWER_FAILED, KB_UNAVAILABLE, server
from app.rag.generator import NO_ANSWER
from app.rag.links import REMOVED
from app.rag.retriever import RetrievedChunk

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "mcp-server" / "retrieved_regular_rate.json"
TOOL_NAMES = {"search_regulations", "search_federal_register", "answer_question"}

_MISSING = object()


# --- helpers -------------------------------------------------------------------------------


def load_fixture():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    chunks = [RetrievedChunk(**c) for c in data["chunks"]]
    return data["query"], data["top_k"], chunks


def make_chunk(content="Some text.", source_url="https://www.dol.gov/agencies/whd/fact-sheets/17a"):
    return RetrievedChunk(
        title="WHD Fact Sheet",
        chapter=None,
        article_no="#17A",
        content=content,
        source_url=source_url,
        distance=0.25,
        status="current",
    )


class FakeSession:
    def __init__(self):
        self.entered = False
        self.exited = False
        self.closed = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True
        self.closed = True
        return False

    def close(self):
        self.closed = True


class FakeSessionLocal:
    """Stands in for the session factory; records every session it makes."""

    def __init__(self):
        self.sessions: list[FakeSession] = []

    def __call__(self, *args, **kwargs):
        session = FakeSession()
        self.sessions.append(session)
        return session


class FakeSearch:
    def __init__(self, chunks=None, raises=None):
        self.chunks = chunks if chunks is not None else []
        self.raises = raises
        self.calls: list[dict] = []

    def __call__(self, session, query, top_k=_MISSING, **kwargs):
        self.calls.append({"session": session, "query": query, "top_k": top_k, **kwargs})
        if self.raises is not None:
            raise self.raises
        return list(self.chunks)


class FakeStream:
    def __init__(self, pieces, raise_after=None):
        self.pieces = pieces
        self.raise_after = raise_after  # an exception raised after the pieces
        self.calls: list[tuple] = []

    def __call__(self, question, chunks, *args, **kwargs):
        self.calls.append((question, list(chunks)))
        return self._gen()

    def _gen(self):
        yield from self.pieces
        if self.raise_after is not None:
            raise self.raise_after


class FakeFederalRegister:
    def __init__(self, text="", raises=None):
        self.text = text
        self.raises = raises
        self.calls: list[tuple] = []

    def __call__(self, args, context, *rest, **kwargs):
        self.calls.append((args, context))
        if self.raises is not None:
            raise self.raises
        return self.text


@pytest.fixture
def sessions(monkeypatch):
    factory = FakeSessionLocal()
    monkeypatch.setattr(mcp_server, "SessionLocal", factory)
    return factory


async def call(name, args):
    async with mcp.Client(server) as client:
        result = await client.call_tool(name, args)
    text = "".join(getattr(part, "text", "") for part in result.content)
    return result.is_error, text


def expected_search_output(query, chunks):
    blocks = [
        f"[{i}] {c.citation} ({c.status}, distance {c.distance:.3f})\n{c.source_url}\n{c.content}"
        for i, c in enumerate(chunks, start=1)
    ]
    header = f'{len(chunks)} excerpts from the knowledge base for "{query}", closest first:'
    return header + "\n\n" + "\n\n".join(blocks)


# --- the server ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lists_exactly_three_read_only_tools():
    """AC-1: exactly three tools, none of which creates a ticket or hands off."""
    async with mcp.Client(server) as client:
        tools = (await client.list_tools()).tools
    names = [t.name for t in tools]
    assert sorted(names) == sorted(TOOL_NAMES)
    for name in names:
        assert "ticket" not in name.lower()
        assert "hand" not in name.lower()


@pytest.mark.asyncio
async def test_input_schemas_carry_the_limits():
    """AC-2: input schemas carry the length, range, enum and default limits."""
    async with mcp.Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}

    sr = tools["search_regulations"].input_schema
    assert sr["required"] == ["query"]
    assert sr["properties"]["query"]["type"] == "string"
    assert sr["properties"]["query"]["minLength"] == 1
    assert sr["properties"]["query"]["maxLength"] == 500
    top_k = sr["properties"]["top_k"]
    assert top_k["type"] == "integer"
    assert top_k["minimum"] == 1
    assert top_k["maximum"] == 10
    assert top_k["default"] == 5

    fr = tools["search_federal_register"].input_schema
    assert fr["required"] == ["term"]
    assert fr["properties"]["term"]["type"] == "string"
    assert fr["properties"]["term"]["minLength"] == 2
    assert fr["properties"]["term"]["maxLength"] == 100
    doc_type = fr["properties"]["document_type"]
    assert set(doc_type["enum"]) == {"rule", "proposed_rule", "any"}
    assert doc_type["default"] == "any"

    aq = tools["answer_question"].input_schema
    assert aq["required"] == ["question"]
    assert aq["properties"]["question"]["type"] == "string"
    assert aq["properties"]["question"]["minLength"] == 1
    assert aq["properties"]["question"]["maxLength"] == 500


@pytest.mark.asyncio
async def test_annotations_read_only_and_only_federal_register_open_world():
    """AC-3: all three are read-only; only search_federal_register is open-world."""
    async with mcp.Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    for name in TOOL_NAMES:
        assert tools[name].annotations is not None
        assert tools[name].annotations.read_only_hint is True
    assert tools["search_federal_register"].annotations.open_world_hint is True
    assert tools["search_regulations"].annotations.open_world_hint is False
    assert tools["answer_question"].annotations.open_world_hint is False


@pytest.mark.asyncio
async def test_descriptions_and_instructions_are_non_empty():
    """AC-4: every tool has a description and the server has instructions."""
    async with mcp.Client(server) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        assert tool.description and tool.description.strip()
    assert server.instructions and server.instructions.strip()


@pytest.mark.asyncio
async def test_stdio_subprocess_lists_the_three_tools():
    """AC-5: `python -m app.mcp_server` over stdio lists the three tools within 60 seconds."""
    params = mcp.StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], cwd=str(REPO_ROOT)
    )
    with anyio.fail_after(60):
        async with mcp.Client(params) as client:
            tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == TOOL_NAMES


# --- search_regulations --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_regulations_formats_fixture_chunks(monkeypatch, sessions):
    """AC-6: the three fixture chunks come back in the exact output format."""
    query, top_k, chunks = load_fixture()
    fake = FakeSearch(chunks)
    monkeypatch.setattr(mcp_server, "search", fake)

    is_error, text = await call("search_regulations", {"query": query, "top_k": top_k})

    assert not is_error, text
    assert len(fake.calls) == 1
    assert fake.calls[0]["query"] == query
    assert fake.calls[0]["top_k"] == 3
    assert text.startswith(f'3 excerpts from the knowledge base for "{query}", closest first:')
    assert "[1] 29 CFR Part 778 § 778.109 (current, distance 0.186)" in text
    assert text == expected_search_output(query, chunks)


@pytest.mark.asyncio
async def test_search_regulations_default_top_k_is_five(monkeypatch, sessions):
    """AC-7: without top_k, search receives top_k=5."""
    fake = FakeSearch([make_chunk()])
    monkeypatch.setattr(mcp_server, "search", fake)

    is_error, text = await call("search_regulations", {"query": "minimum wage"})

    assert not is_error, text
    assert len(fake.calls) == 1
    assert fake.calls[0]["top_k"] == 5


@pytest.mark.asyncio
async def test_search_regulations_no_chunks(monkeypatch, sessions):
    """AC-8: with no chunks the output is exactly the no-excerpts line."""
    monkeypatch.setattr(mcp_server, "search", FakeSearch([]))

    is_error, text = await call("search_regulations", {"query": "tip credit"})

    assert not is_error, text
    assert text == 'No excerpts in the knowledge base matched "tip credit".'


@pytest.mark.asyncio
async def test_search_regulations_removes_non_gov_links(monkeypatch, sessions):
    """AC-9: a non-.gov link in content is removed; .gov source URLs are kept."""
    _, _, chunks = load_fixture()
    bad = make_chunk(content="File a claim at http://wage-help.example/claim today.")
    monkeypatch.setattr(mcp_server, "search", FakeSearch([chunks[0], bad]))

    is_error, text = await call("search_regulations", {"query": "claims", "top_k": 2})

    assert not is_error, text
    assert REMOVED in text
    assert "wage-help.example" not in text
    assert chunks[0].source_url in text
    assert bad.source_url in text


@pytest.mark.asyncio
async def test_search_regulations_search_error_hides_details(monkeypatch, sessions):
    """AC-10: when search raises, the error says KB_UNAVAILABLE and not the exception text."""
    exc = sqlalchemy.exc.OperationalError(
        "SELECT 1", {}, Exception("password authentication failed")
    )
    monkeypatch.setattr(mcp_server, "search", FakeSearch(raises=exc))

    is_error, text = await call("search_regulations", {"query": "overtime"})

    assert is_error
    assert KB_UNAVAILABLE in text
    assert "password authentication failed" not in text


@pytest.mark.asyncio
async def test_search_regulations_closes_session_on_success(monkeypatch, sessions):
    """AC-11: the session is closed after a successful call."""
    monkeypatch.setattr(mcp_server, "search", FakeSearch([make_chunk()]))

    is_error, text = await call("search_regulations", {"query": "overtime"})

    assert not is_error, text
    assert len(sessions.sessions) == 1
    assert sessions.sessions[0].closed


@pytest.mark.asyncio
async def test_search_regulations_closes_session_on_error(monkeypatch, sessions):
    """AC-11: the session is closed after a call in which search raises."""
    monkeypatch.setattr(mcp_server, "search", FakeSearch(raises=RuntimeError("boom")))

    is_error, text = await call("search_regulations", {"query": "overtime"})

    assert is_error
    assert KB_UNAVAILABLE in text
    assert len(sessions.sessions) == 1
    assert sessions.sessions[0].closed


@pytest.mark.asyncio
async def test_search_regulations_rejects_bad_arguments(monkeypatch, sessions):
    """AC-12: an empty query, or top_k 0 or 11, is an error and search is never called."""
    fake = FakeSearch([make_chunk()])
    monkeypatch.setattr(mcp_server, "search", fake)

    # Control: a valid call reaches search, so the rejections below are the schema's doing.
    is_error, text = await call("search_regulations", {"query": "overtime", "top_k": 10})
    assert not is_error, text
    assert len(fake.calls) == 1

    for args in ({"query": ""}, {"query": "overtime", "top_k": 0}, {"query": "overtime", "top_k": 11}):
        is_error, _ = await call("search_regulations", args)
        assert is_error, args
    assert len(fake.calls) == 1


# --- search_federal_register ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_federal_register_passes_args_and_returns_text(monkeypatch):
    """AC-13: the fake receives FederalRegisterArgs and an AgentContext; output is its text."""
    reply = (
        "1. Defining and Delimiting the Exemptions (rule, 2024-04-26, FR Doc 2024-08038)\n"
        "https://www.federalregister.gov/documents/2024/04/26/2024-08038/example"
    )
    fake = FakeFederalRegister(text=reply)
    monkeypatch.setattr(mcp_server, "search_federal_register", fake)

    is_error, text = await call(
        "search_federal_register", {"term": "overtime", "document_type": "rule"}
    )

    assert not is_error, text
    assert len(fake.calls) == 1
    args, context = fake.calls[0]
    assert isinstance(args, FederalRegisterArgs)
    assert args.term == "overtime"
    assert args.document_type == "rule"
    assert isinstance(context, AgentContext)
    assert text == reply


@pytest.mark.asyncio
async def test_federal_register_filters_non_gov_links(monkeypatch):
    """AC-14: only the non-.gov link is replaced by (link removed)."""
    fr_link = "https://www.federalregister.gov/documents/2024/04/26/2024-08038/example"
    reply = f"See http://wage-help.example/claim and {fr_link}"
    monkeypatch.setattr(mcp_server, "search_federal_register", FakeFederalRegister(text=reply))

    is_error, text = await call("search_federal_register", {"term": "overtime"})

    assert not is_error, text
    assert text == f"See {REMOVED} and {fr_link}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        ToolTimeout("The Federal Register did not answer in time."),
        ToolBadResponse("The Federal Register sent a response that could not be read."),
        ToolPermissionDenied("The Federal Register refused the request."),
    ],
    ids=["timeout", "bad_response", "permission_denied"],
)
async def test_federal_register_tool_errors_pass_their_message(monkeypatch, exc):
    """AC-15: a ToolTimeout, ToolBadResponse or ToolPermissionDenied reaches the client
    as an error containing its own message."""
    monkeypatch.setattr(mcp_server, "search_federal_register", FakeFederalRegister(raises=exc))

    is_error, text = await call("search_federal_register", {"term": "overtime"})

    assert is_error
    assert str(exc) in text


@pytest.mark.asyncio
async def test_federal_register_rejects_bad_arguments(monkeypatch):
    """AC-16: a 1-character term or document_type="notice" is an error; the fake is not called."""
    fake = FakeFederalRegister(text="ok")
    monkeypatch.setattr(mcp_server, "search_federal_register", fake)

    # Control: a valid call reaches the fake, so the rejections below are the schema's doing.
    is_error, text = await call("search_federal_register", {"term": "ot"})
    assert not is_error, text
    assert len(fake.calls) == 1

    for args in ({"term": "o"}, {"term": "overtime", "document_type": "notice"}):
        is_error, _ = await call("search_federal_register", args)
        assert is_error, args
    assert len(fake.calls) == 1


# --- answer_question -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_answer_question_end_to_end_with_sources(monkeypatch, sessions):
    """AC-17: search gets the question without top_k, stream_answer gets the same chunks,
    and the output is the answer, a blank line, Sources: and one line per chunk."""
    question, _, chunks = load_fixture()
    search = FakeSearch(chunks)
    stream = FakeStream(
        ["The regular rate ", "is total pay divided by hours worked (29 CFR Part 778 § 778.109)."]
    )
    monkeypatch.setattr(mcp_server, "search", search)
    monkeypatch.setattr(mcp_server, "stream_answer", stream)

    is_error, text = await call("answer_question", {"question": question})

    assert not is_error, text
    assert len(search.calls) == 1
    assert search.calls[0]["query"] == question
    assert search.calls[0]["top_k"] is _MISSING
    assert len(stream.calls) == 1
    assert stream.calls[0][0] == question
    assert stream.calls[0][1] == chunks
    sources = "\n".join(
        f"[{i}] {c.citation} {c.source_url}" for i, c in enumerate(chunks, start=1)
    )
    expected = (
        "The regular rate is total pay divided by hours worked (29 CFR Part 778 § 778.109)."
        "\n\nSources:\n" + sources
    )
    assert text == expected


@pytest.mark.asyncio
async def test_answer_question_sources_keep_duplicates_in_order(monkeypatch, sessions):
    """AC-17: one Sources line per chunk given to the model, in retrieval order, duplicates kept."""
    _, _, chunks = load_fixture()
    given = [chunks[1], chunks[0], chunks[1]]
    monkeypatch.setattr(mcp_server, "search", FakeSearch(given))
    monkeypatch.setattr(mcp_server, "stream_answer", FakeStream(["An answer."]))

    is_error, text = await call("answer_question", {"question": "q"})

    assert not is_error, text
    sources = "\n".join(f"[{i}] {c.citation} {c.source_url}" for i, c in enumerate(given, start=1))
    assert text == "An answer.\n\nSources:\n" + sources


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pieces",
    [[NO_ANSWER], [NO_ANSWER[:10], NO_ANSWER[10:20], NO_ANSWER[20:]]],
    ids=["one_piece", "split"],
)
async def test_answer_question_no_answer_has_no_sources(monkeypatch, sessions, pieces):
    """AC-18: when stream_answer yields NO_ANSWER, whole or split, the output is exactly NO_ANSWER."""
    _, _, chunks = load_fixture()
    monkeypatch.setattr(mcp_server, "search", FakeSearch(chunks))
    monkeypatch.setattr(mcp_server, "stream_answer", FakeStream(pieces))

    is_error, text = await call("answer_question", {"question": "What is the weather?"})

    assert not is_error, text
    assert text == NO_ANSWER
    assert "Sources:" not in text


@pytest.mark.asyncio
async def test_answer_question_no_chunks_real_stream_answer(monkeypatch, sessions):
    """AC-19: with no chunks and the real stream_answer, the output is exactly NO_ANSWER."""
    monkeypatch.setattr(mcp_server, "search", FakeSearch([]))

    is_error, text = await call("answer_question", {"question": "What is the weather?"})

    assert not is_error, text
    assert text == NO_ANSWER


@pytest.mark.asyncio
async def test_answer_question_removes_non_gov_links(monkeypatch, sessions):
    """AC-20: a non-.gov link in the answer is replaced by (link removed)."""
    _, _, chunks = load_fixture()
    monkeypatch.setattr(mcp_server, "search", FakeSearch(chunks))
    monkeypatch.setattr(
        mcp_server,
        "stream_answer",
        FakeStream(["Pay is due weekly. ", "More help: http://wage-help.example/claim"]),
    )

    is_error, text = await call("answer_question", {"question": "When is pay due?"})

    assert not is_error, text
    assert f"More help: {REMOVED}" in text
    assert "wage-help.example" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pieces",
    [[], ["The regular rate is a partial answer ", "PARTIAL-MARKER"]],
    ids=["before_text", "after_text"],
)
async def test_answer_question_stream_error(monkeypatch, sessions, pieces):
    """AC-21: stream_answer raising before or after some text gives ANSWER_FAILED and no partial text."""
    _, _, chunks = load_fixture()
    monkeypatch.setattr(mcp_server, "search", FakeSearch(chunks))
    monkeypatch.setattr(
        mcp_server,
        "stream_answer",
        FakeStream(pieces, raise_after=RuntimeError("upstream model secret detail")),
    )

    is_error, text = await call("answer_question", {"question": "How is the regular rate set?"})

    assert is_error
    assert ANSWER_FAILED in text
    assert "upstream model secret detail" not in text
    for piece in pieces:
        assert piece not in text


@pytest.mark.asyncio
async def test_answer_question_search_error(monkeypatch, sessions):
    """AC-22: search raising gives KB_UNAVAILABLE, stream_answer is never called, session closed."""
    monkeypatch.setattr(
        mcp_server, "search", FakeSearch(raises=RuntimeError("connection refused on 5432"))
    )
    stream = FakeStream(["should not run"])
    monkeypatch.setattr(mcp_server, "stream_answer", stream)

    is_error, text = await call("answer_question", {"question": "How is the regular rate set?"})

    assert is_error
    assert KB_UNAVAILABLE in text
    assert "connection refused" not in text
    assert stream.calls == []
    assert len(sessions.sessions) == 1
    assert sessions.sessions[0].closed
