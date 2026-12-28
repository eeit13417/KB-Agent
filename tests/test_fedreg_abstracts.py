"""Tests for Federal Register replies built from the official abstracts (round r20).

Spec: docs/specs/fedreg-abstracts.md. Written from the spec alone.
AC-1, AC-2, AC-5 and AC-9 are covered by the updated tests in tests/test_federal_register.py,
AC-12 by the updated AC-6 tests in tests/test_agent_eval.py. This file covers the rest.
All HTTP goes through httpx.MockTransport: no network.
"""

import copy
import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.agent.federal_register import TOOL, FederalRegisterArgs, search_federal_register
from app.agent.loop import Provider
from app.agent.router import answer_tool, route_message
from app.agent.tools import AgentContext

FIXTURE = (
    Path(__file__).parent / "fixtures" / "fedreg-abstracts" / "newest-overtime-proposed.json"
)

HEADER = 'Newest Federal Register documents from the Department of Labor matching "{term}":'
CLOSING = (
    "Each summary is the document's official abstract, unedited. The search matches the full "
    'text, so a document may mention "{term}" only in passing.'
)
NO_ABSTRACT = "No abstract was published."


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def json_client(body, status=200):
    return client_for(lambda request: httpx.Response(status, json=body))


def search(term="overtime", document_type="any", client=None):
    args = FederalRegisterArgs(term=term, document_type=document_type)
    return search_federal_register(args, AgentContext(), client=client)


def one_result(**fields):
    result = {
        "title": "A Title",
        "type": "Rule",
        "publication_date": "2026-11-01",
        "document_number": "2026-00001",
        "html_url": "https://example.test/1",
    }
    result.update(fields)
    return {"count": 1, "results": [result]}


def abstract_line(text):
    """The abstract line of a single-result reply (line index 4)."""
    lines = text.split("\n")
    assert len(lines) == 9, lines
    return lines[4]


# ---------------------------------------------------------------------------
# AC-3
# ---------------------------------------------------------------------------


def test_whitespace_in_abstract_is_collapsed():
    """AC-3: an abstract with spaces, newlines and tabs prints as one line, ends stripped."""
    body = one_result(abstract="  First line.\n\n  Second\tline.  ")
    text = search(client=json_client(body))

    assert text == "\n".join(
        [
            HEADER.format(term="overtime"),
            "",
            "1. **A Title** (Rule, published 2026-11-01, FR Doc. 2026-00001)",
            "",
            "   First line. Second line.",
            "",
            "   https://example.test/1",
            "",
            CLOSING.format(term="overtime"),
        ]
    )


# ---------------------------------------------------------------------------
# AC-4
# ---------------------------------------------------------------------------

_MISSING = object()


@pytest.mark.parametrize(
    "abstract",
    [_MISSING, None, "", "   \n ", 42],
    ids=["missing", "none", "empty", "whitespace-only", "not-a-string"],
)
def test_no_abstract_sentence(abstract):
    """AC-4: a missing, null, empty, whitespace-only or non-string abstract prints
    `No abstract was published.` on the abstract line."""
    body = one_result() if abstract is _MISSING else one_result(abstract=abstract)
    text = search(client=json_client(body))

    assert abstract_line(text) == "   " + NO_ABSTRACT


# ---------------------------------------------------------------------------
# AC-6
# ---------------------------------------------------------------------------


def test_long_abstract_is_never_shortened():
    """AC-6: an abstract of 5,000 characters appears whole."""
    words = []
    i = 0
    while len(" ".join(words)) < 5000:
        words.append(f"w{i}")
        i += 1
    abstract = " ".join(words)[:5000].rstrip()
    abstract = abstract + "x" * (5000 - len(abstract))
    assert len(abstract) == 5000
    assert "  " not in abstract and abstract == abstract.strip()

    text = search(client=json_client(one_result(abstract=abstract)))

    assert abstract_line(text) == "   " + abstract


# ---------------------------------------------------------------------------
# AC-7
# ---------------------------------------------------------------------------


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_real_response_with_abstracts():
    """AC-7: the real fixture gives five documents in order, each with its whole abstract
    (whitespace collapsed), the literal item line of 2025-12316, and the closing sentence."""
    body = _fixture()
    text = search(term="overtime", document_type="proposed_rule", client=json_client(body))
    lines = text.split("\n")

    assert len(body["results"]) == 5
    expected = [HEADER.format(term="overtime")]
    for n, r in enumerate(body["results"], start=1):
        expected += [
            "",
            f"{n}. **{r['title']}** ({r['type']}, published {r['publication_date']}, "
            f"FR Doc. {r['document_number']})",
            "",
            "   " + re.sub(r"\s+", " ", r["abstract"]).strip(),
            "",
            "   " + r["html_url"],
        ]
    expected += ["", CLOSING.format(term="overtime")]
    assert text == "\n".join(expected)

    # Numbered 1 to 5, in the fixture's order.
    item_lines = [line for line in lines if re.match(r"^\d+\. \*\*", line)]
    assert [line.split(".", 1)[0] for line in item_lines] == ["1", "2", "3", "4", "5"]
    assert [line.rsplit("FR Doc. ", 1)[1] for line in item_lines] == [
        "2026-23370)",
        "2026-07959)",
        "2026-06017)",
        "2026-03962)",
        "2025-12316)",
    ]

    # Spot checks on literal values, so the test does not only mirror itself.
    assert lines[26] == (
        "5. **Application of the Fair Labor Standards Act to Domestic Service** "
        "(Proposed Rule, published 2025-07-02, FR Doc. 2025-12316)"
    )
    assert lines[28].startswith("   In 1974, Congress applied the Fair Labor Standards Act")
    assert "the Department is proposing to return to the 1975 regulations" in lines[28]
    assert lines[28].endswith("by searching by the RIN: 1235-AA51.")
    assert lines[-1] == (
        "Each summary is the document's official abstract, unedited. The search matches the "
        'full text, so a document may mention "overtime" only in passing.'
    )
    assert not text.endswith("\n")


# ---------------------------------------------------------------------------
# AC-8
# ---------------------------------------------------------------------------


def test_no_results_has_no_closing_sentence():
    """AC-8: no results gives agent-loop AC-16's sentence and no closing sentence."""
    text = search(term="overtime", client=json_client({"count": 0, "results": []}))

    assert text.strip() == (
        'No Federal Register documents from the Department of Labor matched "overtime".'
    )
    assert "Each summary" not in text


# ---------------------------------------------------------------------------
# AC-10 and AC-11: through route_message
# ---------------------------------------------------------------------------


class _FakeModelClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        entry = self.script.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        return entry


def _response(content=None, tool_calls=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def _search_call():
    return SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(
            name="search_federal_register",
            arguments=json.dumps({"term": "overtime", "document_type": "proposed_rule"}),
        ),
    )


def _tool_over(mock_client):
    # TOOL's own handler, given the mock HTTP client; every other field is TOOL's own
    # (name, description, args_model, terminal, reads_external, side_effects).
    return dataclasses.replace(
        TOOL, handler=lambda args, context: TOOL.handler(args, context, client=mock_client)
    )


def _route(mock_client, model):
    return route_message(
        "Are there any recent proposed rules about overtime?",
        [answer_tool(), _tool_over(mock_client)],
        [Provider(client=model, model="m", input_per_million=0, output_per_million=0)],
        AgentContext(),
    )


def test_route_message_search_then_text_reply_is_the_tool_text():
    """AC-10, replaced by fedreg-reply-from-tool AC-9: after a successful search the model is
    called again and replies with text; the route is `agent`, its answer equals the tool's
    text, the stop reason is `answer`, and the model was called exactly twice."""
    body = _fixture()
    model = _FakeModelClient(
        [
            _response(tool_calls=[_search_call()]),
            _response(content="Here is a summary..."),
        ]
    )

    route = _route(json_client(body), model)

    expected = search(term="overtime", document_type="proposed_rule", client=json_client(body))
    assert route.kind == "agent"
    assert route.answer == expected
    assert route.result.stop_reason == "answer"
    assert route.result.answer == expected
    assert route.answer.startswith(HEADER.format(term="overtime"))
    assert route.answer.endswith(CLOSING.format(term="overtime"))
    assert "Here is a summary" not in route.answer
    assert len(model.calls) == 2
    assert model.script == []
    tool_steps = [s for s in route.result.steps if s.kind == "tool"]
    assert [(s.name, s.outcome) for s in tool_steps] == [("search_federal_register", "ok")]


def test_route_message_failed_search_is_not_the_reply():
    """AC-11: with HTTP 503 the tool step is `bad_response`, the model is called a second
    time, and the answer is the model's reply."""
    model = _FakeModelClient(
        [
            _response(tool_calls=[_search_call()]),
            _response(content="The Federal Register is not answering right now."),
        ]
    )

    route = _route(json_client({"error": "unavailable"}, status=503), model)

    tool_steps = [s for s in route.result.steps if s.kind == "tool"]
    assert [(s.name, s.outcome) for s in tool_steps] == [
        ("search_federal_register", "bad_response")
    ]
    assert len(model.calls) == 2
    assert route.kind == "agent"
    assert route.answer == "The Federal Register is not answering right now."
    assert route.result.stop_reason == "answer"
