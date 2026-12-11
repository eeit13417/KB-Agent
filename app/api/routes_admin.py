"""The signed-in user's profile, and the admin's lists of hand-offs and tickets.

Spec: docs/specs/agent-actions.md
"""

from typing import Literal

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_admin_user, get_current_user, get_db
from app.models import User

router = APIRouter()

StatusFilter = Literal["open", "closed", "all"]


@router.get("/me")
def me(user: User = Depends(get_current_user)) -> dict:
    raise NotImplementedError


@router.get("/admin/handoffs")
def list_handoffs(
    status: StatusFilter = "open",
    session: Session = Depends(get_db),
    admin: User = Depends(get_admin_user),
) -> list[dict]:
    raise NotImplementedError


@router.post("/admin/handoffs/{handoff_id}/close")
def close_handoff(
    handoff_id: int, session: Session = Depends(get_db), admin: User = Depends(get_admin_user)
) -> dict:
    raise NotImplementedError


@router.get("/admin/tickets")
def list_tickets(
    status: StatusFilter = "open",
    session: Session = Depends(get_db),
    admin: User = Depends(get_admin_user),
) -> list[dict]:
    raise NotImplementedError


@router.post("/admin/tickets/{ticket_id}/close")
def close_ticket(
    ticket_id: int, session: Session = Depends(get_db), admin: User = Depends(get_admin_user)
) -> dict:
    raise NotImplementedError
