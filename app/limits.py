"""Request limits per user and a daily budget for the whole site.

Spec: docs/specs/rate-limit.md
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.orm import Session

from app.db import SessionLocal  # noqa: F401  (settle opens its own session)

# What a request counts as until its real cost is known.
RESERVED_COST_USD: float = 0.002

MINUTE_MESSAGE = "You are sending questions too quickly. Please wait a moment and try again."
DAY_MESSAGE = "You have reached today's question limit. Please come back tomorrow."
BUDGET_MESSAGE = "The demo has reached its daily limit. Please come back tomorrow."


@dataclass(frozen=True)
class Rejection:
    """Why a request is turned away, and how many seconds until it is worth retrying."""

    status_code: int
    message: str
    retry_after: int


class LimitExceeded(Exception):
    def __init__(self, rejection: Rejection) -> None:
        super().__init__(rejection.message)
        self.rejection = rejection


def day_start(now: datetime) -> datetime:
    raise NotImplementedError


def decide(request_times: Sequence[datetime], spent_today: float, now: datetime) -> Rejection | None:
    raise NotImplementedError


def admit(session: Session, user_id: int) -> int:
    raise NotImplementedError


def settle(record_id: int, cost_usd: float) -> None:
    raise NotImplementedError
