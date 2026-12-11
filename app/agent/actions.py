"""Tools that act: record a ticket, or hand the conversation to a person.

Spec: docs/specs/agent-actions.md
"""

from collections.abc import Callable
from typing import Literal

import pydantic
from pydantic import Field
from sqlalchemy.orm import Session

from app.agent.tools import Tool
from app.models import Handoff, Ticket


class TicketArgs(pydantic.BaseModel):
    category: Literal["wages", "overtime", "leave", "safety", "other"]
    summary: str = Field(min_length=10, max_length=500)


class HandoffArgs(pydantic.BaseModel):
    reason: str = Field(min_length=3, max_length=300)


def create_ticket(session: Session, user_id: int, category: str, summary: str) -> Ticket:
    raise NotImplementedError


def create_handoff(session: Session, user_id: int, reason: str, last_message: str) -> Handoff:
    raise NotImplementedError


def ticket_tool(session_factory: Callable[[], Session]) -> Tool:
    raise NotImplementedError


def handoff_tool(session_factory: Callable[[], Session]) -> Tool:
    raise NotImplementedError
