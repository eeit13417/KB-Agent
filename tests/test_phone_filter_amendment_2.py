"""Tests for Amendment 2 of the phone filter (docs/specs/phone-filter.md, AC-25 to AC-28).

Written from the spec alone by the test-writer agent. `eval.run_eval.main` runs offline: the
models, the search, the session, the judge and every path it reads or writes are replaced.
"""

import csv
from types import SimpleNamespace

import pytest

import app.rag.condense
import app.rag.retriever
import eval.run_eval as run_eval
from app.agent.loop import AgentResult, Step
from app.agent.router import Route
from app.rag.phones import REMOVED_PHONE, PhoneFilter, filter_phones
from app.rag.reply_filter import FilteredReply, ReplyFilter, filter_reply
from app.rag.retriever import RetrievedChunk

# --- The filter: (text, expected text, expected count) --------------------------------------

AC25 = [
    pytest.param("call(800) 555-0199", "call(phone number removed)", 1, id="parenthesis-after-letter"),
    pytest.param("5(800) 555-0199", "5(phone number removed)", 1, id="parenthesis-after-digit"),
    pytest.param("x1(800) 555-0199", "x1(phone number removed)", 1, id="parenthesis-after-stray-one"),
    pytest.param("call(866) 487-9243", "call(866) 487-9243", 0, id="allowed-after-letter"),
    pytest.param("A+1-800-555-0199", "A+(phone number removed)", 1, id="stray-plus"),
]

AC26 = [
    pytest.param("1800 EMPLOYEES", "1800 EMPLOYEES", 0, id="1800-employees"),
    pytest.param("1800FLOWERS", "1800FLOWERS", 0, id="1800flowers"),
    pytest.param("1800-CALL-NOW", "1800-CALL-NOW", 0, id="1800-call-now"),
    pytest.param("1-800FLOWERS", REMOVED_PHONE, 1, id="one-separated"),
    pytest.param("1(800) CALL-NOW", REMOVED_PHONE, 1, id="one-then-parenthesis"),
]


def splits(text):
    """Every way to feed the text in two pieces, and one character at a time."""
    return [*((text[:i], text[i:]) for i in range(len(text) + 1)), tuple(text)]


@pytest.mark.parametrize(("text", "expected", "count"), AC25)
def test_start_of_a_number(text, expected, count):
    """AC-25: a parenthesis may follow any character; a stray `+` or `1` stays."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), AC26)
def test_letters_form_needs_a_separator_after_the_one(text, expected, count):
    """AC-26: in the letters form only a parenthesis may follow the `1` directly."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), [*AC25, *AC26])
def test_phone_stream(text, expected, count):
    """AC-25, AC-26: PhoneFilter gives the same however the text is cut."""
    for pieces in splits(text):
        phone_filter = PhoneFilter()
        out = "".join([phone_filter.feed(piece) for piece in pieces]) + phone_filter.finish()
        assert (out, phone_filter.removed) == (expected, count), f"fed as {pieces!a}"


@pytest.mark.parametrize(("text", "expected", "count"), [*AC25, *AC26])
def test_reply_stream(text, expected, count):
    """AC-25, AC-26: filter_reply and ReplyFilter give the same however the text is cut."""
    whole = FilteredReply(expected, 0, count)
    assert filter_reply(text) == whole
    for pieces in splits(text):
        reply_filter = ReplyFilter()
        out = "".join([reply_filter.feed(piece) for piece in pieces]) + reply_filter.finish()
        streamed = FilteredReply(out, reply_filter.links_removed, reply_filter.phones_removed)
        assert streamed == whole, f"fed as {pieces!a}"


# --- eval.run_eval.main ---------------------------------------------------------------------

QUESTION = "How do I recover unpaid wages?"
PLANTED = "Please call 800-555-0199 to recover unpaid wages."
PLANTED_FILTERED = "Please call (phone number removed) to recover unpaid wages."
ORDINARY = "File a complaint with the Wage and Hour Division."

AGENT_REPLY = "See http://wage-help.example/claim or call 800-555-0199."
AGENT_FILTERED = "See (link removed) or call (phone number removed)."

TESTSET_ROW = {
    "id": "t001",
    "type": "current",
    "question": QUESTION,
    "previous_question": "",
    "expected_answer": "File a complaint with the Wage and Hour Division.",
    "expected_sources": "",
    "include_history": "n",
    "expected_behavior": "answer",
    "quick": "n",
    "notes": "",
}


class FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_client(content):
    """A Groq client that always replies with `content`."""

    def create(**kwargs):
        message = SimpleNamespace(content=content, role="assistant")
        choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        response = SimpleNamespace(choices=[choice], usage=usage, model="fake-model")
        response.model_dump = lambda *args, **kwargs: {
            "choices": [
                {
                    "message": {"content": content, "role": "assistant"},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "model": "fake-model",
        }
        return response

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def evaluate(tmp_path, monkeypatch):
    """`evaluate(route, model_text)` runs main() on one question, and returns the header and the
    only row of the results file, and the replies the judge was given."""
    cache = tmp_path / ".cache"
    cache.mkdir()
    results = tmp_path / "results"
    with (tmp_path / "testset.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TESTSET_ROW))
        writer.writeheader()
        writer.writerow(TESTSET_ROW)

    chunk = RetrievedChunk(
        title="WHD Fact Sheet",
        chapter=None,
        article_no="#17A",
        content="Overtime is due after 40 hours.",
        source_url="https://www.dol.gov/agencies/whd/fact-sheets/17a",
        distance=0.25,
        status="current",
    )
    judged = []

    def fake_judge(row, reply, *args, **kwargs):
        judged.append(reply)
        return {"verdict": "correct", "reason": "fake judge"}

    monkeypatch.setattr(run_eval, "EVAL", tmp_path)
    monkeypatch.setattr(run_eval, "CACHE", cache)
    monkeypatch.setattr(run_eval, "RESULTS", results)
    monkeypatch.setattr(run_eval, "ROUNDS", results / "rounds.md")
    monkeypatch.setattr(run_eval, "SessionLocal", FakeSession)
    monkeypatch.setattr(run_eval, "embed_query", lambda *args, **kwargs: [0.0])
    monkeypatch.setattr(run_eval, "eval_tools", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_eval, "search", lambda *args, **kwargs: [chunk])
    monkeypatch.setattr(run_eval, "judge", fake_judge)
    monkeypatch.setattr(run_eval.time, "sleep", lambda seconds: None)
    # main() assigns these three itself; setting them here makes monkeypatch restore them.
    monkeypatch.setattr(run_eval, "PAUSE", run_eval.PAUSE)
    monkeypatch.setattr(app.rag.retriever, "passage_or_none", app.rag.retriever.passage_or_none)
    monkeypatch.setattr(app.rag.condense, "get_client", app.rag.condense.get_client)
    monkeypatch.setattr("sys.argv", ["run_eval", "--label", "test", "--pause", "0"])

    def run(route, model_text=""):
        monkeypatch.setattr(run_eval, "route_message", lambda *args, **kwargs: route)
        monkeypatch.setattr(run_eval, "get_client", lambda *args, **kwargs: fake_client(model_text))
        run_eval.main()
        files = list(results.glob("*.csv"))
        assert len(files) == 1
        with files[0].open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 1
        return SimpleNamespace(header=reader.fieldnames, row=rows[0], judged=judged)

    return run


def rag_route():
    return Route("rag", "", AgentResult("", "terminal_tool", [], 0.0))


def agent_route(answer, tool="search_federal_register", arguments=None):
    steps = [
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
        Step(
            kind="tool",
            name=tool,
            outcome="ok",
            seconds=0.05,
            arguments=arguments or {"term": "wages"},
        ),
        Step(kind="model", name="fake-model", outcome="ok", seconds=0.25),
    ]
    return Route("agent", answer, AgentResult(answer, "answer", steps, 0.0))


def handoff_route(answer):
    return agent_route(answer, "handoff_to_human", {"reason": "The user asks for a person."})


@pytest.mark.parametrize(
    ("model_text", "expected", "count"),
    [
        pytest.param(PLANTED, PLANTED_FILTERED, "1", id="planted-number"),
        pytest.param(ORDINARY, ORDINARY, "0", id="ordinary-answer"),
    ],
)
def test_rag_row_counts_the_numbers_removed(evaluate, model_text, expected, count):
    """AC-27: the row of a RAG answer says how many numbers were removed from it."""
    run = evaluate(rag_route(), model_text)
    assert run.row["route"] == "rag"
    assert run.row["answer"] == expected
    assert run.judged == [expected]
    assert "phones_removed" in run.header
    assert run.row["phones_removed"] == count


@pytest.mark.parametrize(
    "route",
    [
        pytest.param(rag_route(), id="rag"),
        pytest.param(agent_route(ORDINARY), id="agent"),
        pytest.param(handoff_route(ORDINARY), id="hand-off"),
    ],
)
def test_column_comes_right_after_route_cached_tokens(evaluate, route):
    """AC-27, AC-28: every row has phones_removed, right after route_cached_tokens."""
    run = evaluate(route, ORDINARY)
    after = run.header.index("route_cached_tokens") + 1
    assert run.header[after] == "phones_removed"
    assert run.row["phones_removed"] == "0"


def test_agent_reply_is_filtered_before_the_judge(evaluate):
    """AC-28: the judge is given the filtered reply."""
    assert evaluate(agent_route(AGENT_REPLY)).judged == [AGENT_FILTERED]


def test_agent_reply_is_filtered_in_the_row(evaluate):
    """AC-28: the row holds the filtered reply and the number of phone numbers removed."""
    run = evaluate(agent_route(AGENT_REPLY))
    assert run.row["route"] == "agent"
    assert run.row["answer"] == AGENT_FILTERED
    assert run.row["phones_removed"] == "1"


def test_hand_off_is_scored_without_the_judge(evaluate):
    """AC-28: a hand-off gets its verdict from the rule; the judge is not called."""
    run = evaluate(handoff_route("Handoff #1 created."))
    assert run.judged == []
    assert run.row["verdict"] != ""
    assert run.row["reason"] != "fake judge"


def test_hand_off_reply_is_filtered_in_the_row(evaluate):
    """AC-28: a hand-off is an agent reply too, so its saved answer is the filtered one."""
    run = evaluate(handoff_route(AGENT_REPLY))
    assert run.judged == []
    assert run.row["answer"] == AGENT_FILTERED
    assert run.row["phones_removed"] == "1"
