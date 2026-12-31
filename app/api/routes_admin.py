"""The signed-in user's profile, and the admin's lists of hand-offs and tickets.

Spec: docs/specs/agent-actions.md
"""

from typing import Literal

import pydantic
from fastapi import APIRouter, Depends, HTTPException, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_admin_user, get_current_user, get_db, is_admin
from app.models import CLOSED, Handoff, Ticket, User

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


class HandoffReply(pydantic.BaseModel):
    """A person's reply to a paused hand-off (docs/specs/handoff-interrupt.md)."""

    text: str


@router.get("/admin/handoffs/waiting")
def list_waiting_handoffs(
    session: Session = Depends(get_db), admin: User = Depends(get_admin_user)
) -> list[dict]:
    """Open hand-offs paused for a reply, newest first (docs/specs/handoff-interrupt.md)."""
    raise NotImplementedError


@router.post("/admin/handoffs/{handoff_id}/reply")
def reply_to_handoff(
    handoff_id: int,
    body: HandoffReply,
    session: Session = Depends(get_db),
    admin: User = Depends(get_admin_user),
) -> dict:
    """Resume the paused run with the reply and close the hand-off
    (docs/specs/handoff-interrupt.md)."""
    raise NotImplementedError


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
