"""Tests for the live Federal Register search tool.

Spec: docs/specs/agent-loop.md, AC-14 to AC-19. Written from the spec alone.
AC-14, AC-15 and the AC-19 tool definition are updated for docs/specs/fedreg-abstracts.md
(AC-1, AC-2, AC-5, AC-9 there): the `abstract` field and the new format. The tool definition
then follows docs/specs/fedreg-reply-from-tool.md, AC-2: not terminal, `replaces_answer=True`.
All HTTP goes through httpx.MockTransport: no network.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pydantic
import pytest

from app.agent.federal_register import (
    AGENCY,
    API_URL,
    TOOL,
    FederalRegisterArgs,
    search_federal_register,
)
from app.agent.loop import Limits, Provider, run_agent
from app.agent.tools import (
    AgentContext,
    Tool,
    ToolBadResponse,
    ToolPermissionDenied,
    ToolTimeout,
)

FIXTURE = Path(__file__).parent / "fixtures" / "federal_register" / "newest-overtime.json"

FIELDS = ["title", "type", "publication_date", "document_number", "html_url", "abstract"]


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def json_client(body, status=200):
    return client_for(lambda request: httpx.Response(status, json=body))


def search(term="overtime", document_type="any", client=None):
    args = FederalRegisterArgs(term=term, document_type=document_type)
    return search_federal_register(args, AgentContext(), client=client)


# ---------------------------------------------------------------------------
# AC-14
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("document_type", "expected_type"),
    [("proposed_rule", ["PRORULE"]), ("rule", ["RULE"]), ("any", [])],
)
def test_request_has_the_documented_query(document_type, expected_type):
    """AC-14 (fedreg-abstracts AC-1): one GET to API_URL with term, agency, order, per_page,
    the six fields (with `abstract`) and type."""
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"description": "x", "count": 0})

    search(term="overtime", document_type=document_type, client=client_for(handler))

    assert len(seen) == 1
    request = seen[0]
    assert request.method == "GET"
    assert str(request.url.copy_with(query=None)) == API_URL
    params = request.url.params
    assert params.get_list("conditions[term]") == ["overtime"]
    assert params.get_list("conditions[agencies][]") == [AGENCY]
    assert AGENCY == "labor-department"
    assert params.get_list("order") == ["newest"]
    assert params.get_list("per_page") == ["5"]
    assert sorted(params.get_list("fields[]")) == sorted(FIELDS)
    assert params.get_list("conditions[type][]") == expected_type


# ---------------------------------------------------------------------------
# AC-15
# ---------------------------------------------------------------------------

HEADER = 'Newest Federal Register documents from the Department of Labor matching "{term}":'
CLOSING = (
    "Each summary is the document's official abstract, unedited. The search matches the full "
    'text, so a document may mention "{term}" only in passing.'
)
NO_ABSTRACT = "No abstract was published."


def test_two_results_are_formatted_in_order():
    """AC-15 (fedreg-abstracts AC-2): header, then each result as item line, abstract and URL,
    in the API's order, then the closing sentence; joined by newlines, no trailing newline."""
    body = {
        "count": 2,
        "results": [
            {
                "title": "Second Title",
                "type": "Proposed Rule",
                "publication_date": "2026-11-17",
                "document_number": "2026-00002",
                "html_url": "https://example.test/2",
                "abstract": "The Department proposes the second thing.",
            },
            {
                "title": "First Title",
                "type": "Rule",
                "publication_date": "2026-11-01",
                "document_number": "2026-00001",
                "html_url": "https://example.test/1",
                "abstract": "The Department adopts the first thing.",
            },
        ],
    }
    text = search(term="overtime", client=json_client(body))

    assert text == "\n".join(
        [
            'Newest Federal Register documents from the Department of Labor matching "overtime":',
            "",
            "1. **Second Title** (Proposed Rule, published 2026-11-17, FR Doc. 2026-00002)",
            "",
            "   The Department proposes the second thing.",
            "",
            "   https://example.test/2",
            "",
            "2. **First Title** (Rule, published 2026-11-01, FR Doc. 2026-00001)",
            "",
            "   The Department adopts the first thing.",
            "",
            "   https://example.test/1",
            "",
            "Each summary is the document's official abstract, unedited. The search matches the "
            'full text, so a document may mention "overtime" only in passing.',
        ]
    )


def test_missing_document_number_shows_unknown():
    """AC-15: a result without `document_number` shows `FR Doc. unknown`."""
    body = {
        "count": 2,
        "results": [
            {
                "title": "Has Number",
                "type": "Rule",
                "publication_date": "2026-11-01",
                "document_number": "2026-00001",
                "html_url": "https://example.test/1",
                "abstract": "One.",
            },
            {
                "title": "No Number",
                "type": "Rule",
                "publication_date": "2026-10-01",
                "html_url": "https://example.test/2",
                "abstract": "Two.",
            },
        ],
    }
    lines = search(term="overtime", client=json_client(body)).split("\n")

    assert len(lines) == 1 + 2 * 6 + 2
    assert lines[8] == "2. **No Number** (Rule, published 2026-10-01, FR Doc. unknown)"
    assert lines[10] == "   Two."
    assert lines[12] == "   https://example.test/2"


def test_all_optional_fields_missing_show_unknown():
    """AC-15 (fedreg-abstracts AC-5): missing type, publication_date, document_number and
    html_url read `unknown`; a missing abstract reads `No abstract was published.`"""
    body = {"count": 1, "results": [{"title": "Bare"}]}
    text = search(term="leave", client=json_client(body))

    assert text == "\n".join(
        [
            HEADER.format(term="leave"),
            "",
            "1. **Bare** (unknown, published unknown, FR Doc. unknown)",
            "",
            "   No abstract was published.",
            "",
            "   unknown",
            "",
            CLOSING.format(term="leave"),
        ]
    )


def test_real_fixture_end_to_end():
    """AC-15: the real API response (no `abstract` field) is rendered in the new format, each
    result with `No abstract was published.`"""
    body = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = search(term="overtime", client=json_client(body))

    expected = [HEADER.format(term="overtime")]
    for i, r in enumerate(body["results"], start=1):
        expected += [
            "",
            f"{i}. **{r['title']}** ({r['type']}, published {r['publication_date']}, "
            f"FR Doc. {r['document_number']})",
            "",
            "   " + NO_ABSTRACT,
            "",
            "   " + r["html_url"],
        ]
    expected += ["", CLOSING.format(term="overtime")]
    assert text == "\n".join(expected)
    # Spot-check against literal fixture values, so the test does not only mirror itself.
    lines = text.split("\n")
    assert len(lines) == 1 + 3 * 6 + 2
    assert lines[14] == (
        "3. **Rescission of Executive Order 11246 Implementing Regulations** "
        "(Rule, published 2026-08-21, FR Doc. 2026-17114)"
    )
    assert lines[18] == (
        "   https://www.federalregister.gov/documents/2026/08/21/2026-17114/"
        "rescission-of-executive-order-11246-implementing-regulations"
    )
    assert lines[8] == (
        "2. **Modernizing the Labor Market Test and Improving Protections for U.S. Workers "
        "in the PERM Immigrant Visa Program** (Proposed Rule, published 2026-11-17, "
        "FR Doc. 2026-23370)"
    )


# ---------------------------------------------------------------------------
# AC-16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [{"description": "x", "count": 0}, {"count": 0, "results": []}],
    ids=["no-results-key", "empty-list"],
)
def test_no_results_sentence(body):
    """AC-16: count 0 without `results`, or an empty list, gives the no-results sentence."""
    text = search(term="overtime", client=json_client(body))

    assert text.strip() == (
        'No Federal Register documents from the Department of Labor matched "overtime".'
    )


# ---------------------------------------------------------------------------
# AC-17
# ---------------------------------------------------------------------------


def test_read_timeout_gives_tool_timeout():
    """AC-17: a transport raising httpx.ReadTimeout gives ToolTimeout."""

    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ToolTimeout):
        search(client=client_for(handler))


def test_connect_error_gives_bad_response():
    """AC-17: a transport raising httpx.ConnectError gives ToolBadResponse."""

    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ToolBadResponse):
        search(client=client_for(handler))


@pytest.mark.parametrize("status", [401, 403])
def test_forbidden_gives_permission_denied(status):
    """AC-17: status 403 (and 401, per the contract) gives ToolPermissionDenied."""
    with pytest.raises(ToolPermissionDenied):
        search(client=json_client({"errors": {"auth": "no"}}, status=status))


@pytest.mark.parametrize("status", [400, 503])
def test_other_error_status_gives_bad_response(status):
    """AC-17: status 400 and 503 give ToolBadResponse."""
    with pytest.raises(ToolBadResponse):
        search(client=json_client({"errors": {"conditions": "bad"}}, status=status))


# ---------------------------------------------------------------------------
# AC-18
# ---------------------------------------------------------------------------


def test_non_json_body_gives_bad_response():
    """AC-18: a 200 body that is not JSON gives ToolBadResponse."""
    client = client_for(lambda request: httpx.Response(200, content=b"<html>oops</html>"))
    with pytest.raises(ToolBadResponse):
        search(client=client)


@pytest.mark.parametrize(
    "body",
    [
        [{"title": "a list, not an object"}],
        {"count": "2"},
        {"count": 3},
        {"count": 1, "results": [{"type": "Rule", "document_number": "2026-1"}]},
    ],
    ids=["json-list", "count-is-string", "count-without-results", "result-without-title"],
)
def test_malformed_body_gives_bad_response(body):
    """AC-18: a JSON list, a string count, count>0 without results, or no title."""
    with pytest.raises(ToolBadResponse):
        search(client=json_client(body))


# ---------------------------------------------------------------------------
# AC-19
# ---------------------------------------------------------------------------


def test_tool_definition():
    """AC-19 (fedreg-reply-from-tool AC-2, replacing fedreg-abstracts AC-9): name,
    args_model, not terminal, replaces_answer, reads_external, no side effects, and the
    documented description."""
    assert TOOL.name == "search_federal_register"
    assert TOOL.args_model is FederalRegisterArgs
    assert TOOL.terminal is False
    assert TOOL.replaces_answer is True
    assert TOOL.reads_external is True
    assert TOOL.side_effects is False
    assert TOOL.description == (
        "Search the live Federal Register for the newest documents from the U.S. Department "
        "of Labor on a topic: final rules, proposed rules, or both."
    )


def test_term_too_short_fails_validation():
    """AC-19: FederalRegisterArgs(term="x") fails validation."""
    with pytest.raises(pydantic.ValidationError):
        FederalRegisterArgs(term="x")


def test_document_type_defaults_to_any():
    """AC-19: document_type defaults to "any"."""
    assert FederalRegisterArgs(term="overtime").document_type == "any"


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


def test_service_unavailable_through_the_loop_is_bad_response():
    """AC-19: through run_agent, a 503 gives tool outcome `bad_response`; the loop continues."""
    mock_client = json_client({"error": "unavailable"}, status=503)
    # TOOL.handler takes no client argument (the loop calls handler(args, context)), so we
    # wrap the same handler in a Tool that injects the mock HTTP client. Name, description
    # and args model are TOOL's own, so the model sees exactly the real tool.
    tool = Tool(
        name=TOOL.name,
        description=TOOL.description,
        args_model=TOOL.args_model,
        handler=lambda a, c: search_federal_register(a, c, client=mock_client),
    )
    call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(
            name="search_federal_register", arguments=json.dumps({"term": "overtime"})
        ),
    )
    model = _FakeModelClient([_response(tool_calls=[call]), _response(content="Sorry.")])

    result = run_agent(
        messages=[{"role": "user", "content": "Any new overtime rules?"}],
        tools=[tool],
        providers=[Provider(client=model, model="m", input_per_million=0, output_per_million=0)],
        context=AgentContext(),
        limits=Limits(),
        clock=lambda: 0.0,
    )

    tool_steps = [s for s in result.steps if s.kind == "tool"]
    assert len(tool_steps) == 1
    assert tool_steps[0].name == "search_federal_register"
    assert tool_steps[0].outcome == "bad_response"
    assert len(model.calls) == 2
    tool_msg = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][-1]
    assert json.loads(tool_msg["content"])["error"] == "bad_response"
    assert result.stop_reason == "answer"
    assert result.answer == "Sorry."
