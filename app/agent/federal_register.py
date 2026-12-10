"""A live search of the Federal Register for the Department of Labor's newest documents.

Spec: docs/specs/agent-loop.md
"""

from typing import Literal

import httpx
import pydantic
from pydantic import Field

from app.agent.tools import AgentContext, Tool

API_URL = "https://www.federalregister.gov/api/v1/documents.json"
AGENCY = "labor-department"
MAX_RESULTS = 5
TIMEOUT_S = 5.0


class FederalRegisterArgs(pydantic.BaseModel):
    term: str = Field(min_length=2, max_length=100)
    document_type: Literal["rule", "proposed_rule", "any"] = "any"


def search_federal_register(
    args: FederalRegisterArgs, context: AgentContext, client: httpx.Client | None = None
) -> str:
    raise NotImplementedError


TOOL = Tool(
    name="search_federal_register",
    description=(
        "Search the live Federal Register for the newest documents from the U.S. Department of "
        "Labor on a topic: final rules, proposed rules, or both."
    ),
    args_model=FederalRegisterArgs,
    handler=search_federal_register,
)
