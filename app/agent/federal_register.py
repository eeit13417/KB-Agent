"""A live search of the Federal Register for the Department of Labor's newest documents.

Spec: docs/specs/agent-loop.md, docs/specs/fedreg-abstracts.md, docs/specs/fedreg-reply-from-tool.md,
docs/specs/demo-tools.md
"""

from typing import Literal

import httpx
import pydantic
from pydantic import Field

from app.agent.tools import (
    AgentContext,
    Tool,
    ToolBadResponse,
    ToolPermissionDenied,
    ToolTimeout,
)
from app.config import settings

API_URL = "https://www.federalregister.gov/api/v1/documents.json"  # the setting's default
AGENCY = "labor-department"
MAX_RESULTS = 5
TIMEOUT_S = 5.0


class FederalRegisterArgs(pydantic.BaseModel):
    term: str = Field(min_length=2, max_length=100)
    document_type: Literal["rule", "proposed_rule", "any"] = "any"


def search_federal_register(
    args: FederalRegisterArgs, context: AgentContext, client: httpx.Client | None = None
) -> str:
    params: list[tuple[str, str | int]] = [
        ("conditions[term]", args.term),
        ("conditions[agencies][]", AGENCY),
        ("order", "newest"),
        ("per_page", MAX_RESULTS),
    ]
    params += [("fields[]", field) for field in _FIELDS]
    if args.document_type in _TYPE_CODES:
        params.append(("conditions[type][]", _TYPE_CODES[args.document_type]))

    if client is None:
        with httpx.Client(timeout=TIMEOUT_S) as own_client:
            response = _get(own_client, params)
    else:
        response = _get(client, params)

    if response.status_code in (401, 403):
        raise ToolPermissionDenied(
            f"The Federal Register refused the request (HTTP {response.status_code})."
        )
    if response.status_code != 200:
        raise ToolBadResponse(f"The Federal Register returned HTTP {response.status_code}.")

    try:
        body = response.json()
    except ValueError as exc:
        raise ToolBadResponse("The Federal Register returned a body that is not JSON.") from exc
    if not isinstance(body, dict):
        raise ToolBadResponse("The Federal Register returned JSON that is not an object.")

    count = body.get("count")
    if not isinstance(count, int) or isinstance(count, bool):
        raise ToolBadResponse("The Federal Register response has no integer count.")
    results = body.get("results")
    if count > 0 and not isinstance(results, list):
        raise ToolBadResponse("The Federal Register response has a count but no results list.")
    if count == 0 or not results:
        return f'No Federal Register documents from the Department of Labor matched "{args.term}".'

    lines = [
        f'Newest Federal Register documents from the Department of Labor matching "{args.term}":'
    ]
    for number, result in enumerate(results, start=1):
        if not isinstance(result, dict) or not isinstance(result.get("title"), str):
            raise ToolBadResponse(f"Federal Register result {number} has no title.")
        lines += [
            "",
            f"{number}. **{result['title']}** ({_field(result, 'type')}, "
            f"published {_field(result, 'publication_date')}, "
            f"FR Doc. {_field(result, 'document_number')})",
            "",
            f"   {_abstract(result)}",
            "",
            f"   {_field(result, 'html_url')}",
        ]
    lines += [
        "",
        "Each summary is the document's official abstract, unedited. The search matches the "
        f'full text, so a document may mention "{args.term}" only in passing.',
    ]
    return "\n".join(lines)


_FIELDS = ("title", "type", "publication_date", "document_number", "html_url", "abstract")
_NO_ABSTRACT = "No abstract was published."
_TYPE_CODES = {"rule": "RULE", "proposed_rule": "PRORULE"}


def _get(client: httpx.Client, params: list[tuple[str, str | int]]) -> httpx.Response:
    try:
        return client.get(settings.federal_register_url, params=params)
    except httpx.TimeoutException as exc:
        raise ToolTimeout("The Federal Register did not answer in time.") from exc
    except httpx.HTTPError as exc:
        raise ToolBadResponse(
            f"The request to the Federal Register failed ({type(exc).__name__})."
        ) from exc


def _field(result: dict, key: str) -> str:
    value = result.get(key)
    return "unknown" if value is None else str(value)


def _abstract(result: dict) -> str:
    """The abstract with every run of whitespace collapsed to one space; never shortened."""
    value = result.get("abstract")
    if not isinstance(value, str):
        return _NO_ABSTRACT
    collapsed = " ".join(value.split())
    return collapsed or _NO_ABSTRACT


TOOL = Tool(
    name="search_federal_register",
    description=(
        "Search the live Federal Register for the newest documents from the U.S. Department of "
        "Labor on a topic: final rules, proposed rules, or both."
    ),
    args_model=FederalRegisterArgs,
    handler=search_federal_register,
    reads_external=True,
    replaces_answer=True,
)
