"""Tools that act: record a ticket, or hand the conversation to a person.

Spec: docs/specs/agent-actions.md
"""

from collections.abc import Callable
from typing import Literal

import pydantic
from pydantic import Field
from sqlalchemy.orm import Session

from app.agent.tools import AgentContext, Tool, ToolPermissionDenied
from app.models import OPEN, Handoff, HandoffWait, Ticket

TICKET_DESCRIPTION = (
    "Record a complaint or a request for follow-up for the support team, "
    "with a category and a short summary of the user's problem."
)
HANDOFF_DESCRIPTION = (
    "Pass the conversation to a person on the support team, when the user asks for one "
    "or the request is outside what this assistant can do."
)
LAST_MESSAGE_LIMIT = 500
# docs/specs/handoff-interrupt.md: the reply when the run will pause for a person
HANDOFF_WAIT_MESSAGE = "Handoff #{id} created. A person from the support team will reply here, in this chat."


class TicketArgs(pydantic.BaseModel):
    category: Literal["wages", "overtime", "leave", "safety", "other"]
    summary: str = Field(min_length=10, max_length=500)


class HandoffArgs(pydantic.BaseModel):
    reason: str = Field(min_length=3, max_length=300)


def create_ticket(session: Session, user_id: int, category: str, summary: str) -> Ticket:
    ticket = Ticket(user_id=user_id, category=category, summary=summary, status=OPEN)
    session.add(ticket)
    session.commit()
    return ticket


def create_handoff(session: Session, user_id: int, reason: str, last_message: str) -> Handoff:
    handoff = Handoff(
        user_id=user_id,
        reason=reason,
        last_message=last_message[:LAST_MESSAGE_LIMIT],
        status=OPEN,
    )
    session.add(handoff)
    session.commit()
    return handoff


def ticket_tool(session_factory: Callable[[], Session]) -> Tool:
    def handler(args: TicketArgs, context: AgentContext) -> str:
        if context.user_id is None:
            raise ToolPermissionDenied("Creating a ticket needs a signed-in user.")
        with session_factory() as session:
            ticket = create_ticket(session, context.user_id, args.category, args.summary)
            return (
                f"Ticket #{ticket.id} created ({ticket.category}). "
                "The support team will follow up by email."
            )

    return Tool(
        name="create_ticket",
        description=TICKET_DESCRIPTION,
        args_model=TicketArgs,
        handler=handler,
        side_effects=True,
    )


def handoff_tool(session_factory: Callable[[], Session]) -> Tool:
    def handler(args: HandoffArgs, context: AgentContext) -> str:
        if context.user_id is None:
            raise ToolPermissionDenied("Handing off needs a signed-in user.")
        with session_factory() as session:
            handoff = create_handoff(session, context.user_id, args.reason, context.last_user_message)
            if context.thread_id is None:
                return f"Handoff #{handoff.id} created. A person from the support team will reply by email."
            # docs/specs/handoff-interrupt.md: the run pauses on this thread until a person replies.
            session.add(HandoffWait(handoff_id=handoff.id, thread_id=context.thread_id))
            session.commit()
            return HANDOFF_WAIT_MESSAGE.format(id=handoff.id)

    return Tool(
        name="handoff_to_human",
        description=HANDOFF_DESCRIPTION,
        args_model=HandoffArgs,
        handler=handler,
        side_effects=True,
        awaits_reply=True,
    )
