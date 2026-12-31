"""The signed-in user's profile, and the admin's lists of hand-offs and tickets.

Spec: docs/specs/agent-actions.md; replies to paused hand-offs: docs/specs/handoff-interrupt.md
"""

from datetime import datetime, timezone
from typing import Annotated, Literal

import pydantic
from fastapi import APIRouter, Depends, HTTPException, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.router import build_tools, default_providers
from app.agent.tools import AgentContext
from app.api.deps import get_admin_user, get_current_user, get_db, is_admin
from app.config import settings
from app.db import SessionLocal
from app.models import CLOSED, OPEN, Handoff, HandoffWait, Ticket, User

router = APIRouter()

StatusFilter = Literal["open", "closed", "all"]

LIST_LIMIT = 200


def handoff_item(handoff: Handoff, user_email: str) -> dict:
    return {
        "id": handoff.id,
        "created_at": handoff.created_at.isoformat(),
        "user_email": user_email,
        "reason": handoff.reason,
        "last_message": handoff.last_message,
        "status": handoff.status,
    }


def ticket_item(ticket: Ticket, user_email: str) -> dict:
    return {
        "id": ticket.id,
        "created_at": ticket.created_at.isoformat(),
        "user_email": user_email,
        "category": ticket.category,
        "summary": ticket.summary,
        "status": ticket.status,
    }


def list_rows(session: Session, model: type[Handoff] | type[Ticket], status: StatusFilter):
    """(row, user email) pairs, newest first, filtered by status unless it is "all"."""
    query = select(model, User.email).join(User, model.user_id == User.id)
    if status != "all":
        query = query.where(model.status == status)
    query = query.order_by(model.created_at.desc(), model.id.desc()).limit(LIST_LIMIT)
    return session.execute(query).all()


def close_row(session: Session, model: type[Handoff] | type[Ticket], row_id: int):
    """Close the row (a no-op if already closed) and return it with its user's email."""
    row = session.get(model, row_id)
    if row is None:
        raise HTTPException(http_status.HTTP_404_NOT_FOUND, "Not found")
    if row.status != CLOSED:
        row.status = CLOSED
        session.commit()
    user_email = session.scalar(select(User.email).where(User.id == row.user_id))
    return row, user_email


@router.get("/me")
def me(user: User = Depends(get_current_user)) -> dict:
    return {"email": user.email, "is_admin": is_admin(user.email)}


@router.get("/admin/handoffs")
def list_handoffs(
    status: StatusFilter = "open",
    session: Session = Depends(get_db),
    admin: User = Depends(get_admin_user),
) -> list[dict]:
    return [handoff_item(row, email) for row, email in list_rows(session, Handoff, status)]


@router.post("/admin/handoffs/{handoff_id}/close")
def close_handoff(
    handoff_id: int, session: Session = Depends(get_db), admin: User = Depends(get_admin_user)
) -> dict:
    return handoff_item(*close_row(session, Handoff, handoff_id))


REPLY_MAX_CHARS = 2000


class HandoffReply(pydantic.BaseModel):
    """A person's reply to a paused hand-off (docs/specs/handoff-interrupt.md)."""

    text: Annotated[
        str, pydantic.StringConstraints(strip_whitespace=True, min_length=1, max_length=REPLY_MAX_CHARS)
    ]


@router.get("/admin/handoffs/waiting")
def list_waiting_handoffs(
    session: Session = Depends(get_db), admin: User = Depends(get_admin_user)
) -> list[dict]:
    """Open hand-offs paused for a reply, newest first (docs/specs/handoff-interrupt.md)."""
    query = (
        select(Handoff, User.email)
        .join(User, Handoff.user_id == User.id)
        .join(HandoffWait, HandoffWait.handoff_id == Handoff.id)
        .where(Handoff.status == OPEN, HandoffWait.reply.is_(None))
        .order_by(Handoff.created_at.desc(), Handoff.id.desc())
        .limit(LIST_LIMIT)
    )
    return [handoff_item(row, email) for row, email in session.execute(query).all()]


def _conflict(detail: str) -> HTTPException:
    return HTTPException(http_status.HTTP_409_CONFLICT, detail)


@router.post("/admin/handoffs/{handoff_id}/reply")
def reply_to_handoff(
    handoff_id: int,
    body: HandoffReply,
    session: Session = Depends(get_db),
    admin: User = Depends(get_admin_user),
) -> dict:
    """Resume the paused run with the reply and close the hand-off
    (docs/specs/handoff-interrupt.md)."""
    handoff = session.get(Handoff, handoff_id)
    if handoff is None:
        raise HTTPException(http_status.HTTP_404_NOT_FOUND, "Not found")
    if settings.agent_engine != "langgraph":
        raise _conflict("Replies need AGENT_ENGINE=langgraph; this hand-off is answered by email.")
    wait = session.get(HandoffWait, handoff_id)
    if wait is None:
        raise _conflict("This hand-off is not waiting for a reply in the chat.")
    if wait.reply is not None:
        raise _conflict("This hand-off already has a reply.")
    if handoff.status == CLOSED:
        raise _conflict("This hand-off is closed.")

    # Imported here: the graph engine needs langgraph, a dev dependency, and only this
    # engine can pause a run.
    from app.agent import graph

    try:
        graph.resume(
            wait.thread_id,
            body.text,
            build_tools(SessionLocal),
            default_providers(),
            AgentContext(user_id=handoff.user_id),
        )
    except LookupError:
        raise _conflict("No paused run was found for this hand-off.")

    wait.reply = body.text
    wait.replied_at = datetime.now(timezone.utc)
    handoff.status = CLOSED
    session.commit()
    user_email = session.scalar(select(User.email).where(User.id == handoff.user_id))
    return handoff_item(handoff, user_email)


@router.get("/admin/tickets")
def list_tickets(
    status: StatusFilter = "open",
    session: Session = Depends(get_db),
    admin: User = Depends(get_admin_user),
) -> list[dict]:
    return [ticket_item(row, email) for row, email in list_rows(session, Ticket, status)]


@router.post("/admin/tickets/{ticket_id}/close")
def close_ticket(
    ticket_id: int, session: Session = Depends(get_db), admin: User = Depends(get_admin_user)
) -> dict:
    return ticket_item(*close_row(session, Ticket, ticket_id))
