"""Request limits and a daily budget per user, and a daily budget for the whole site.

Specs: docs/specs/rate-limit.md, docs/specs/per-user-budget.md
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal
from app.models import UsageRecord

logger = logging.getLogger(__name__)

# What a request counts as until its real cost is known.
RESERVED_COST_USD: float = 0.002

MINUTE_MESSAGE = "You are sending questions too quickly. Please wait a moment and try again."
DAY_MESSAGE = "You have reached today's question limit. Please come back tomorrow."
BUDGET_MESSAGE = "The demo has reached its daily limit. Please come back tomorrow."
USER_BUDGET_MESSAGE = "You have reached today's usage limit. Please come back tomorrow."

_MINUTE = timedelta(seconds=60)
# Any constant works, as long as nothing else in this database locks on the same number.
_ADMIT_LOCK_KEY = 7_295_410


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
    """Midnight UTC of now's UTC day."""
    return now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def _seconds_until(moment: datetime, now: datetime) -> int:
    return math.ceil((moment - now).total_seconds())


def decide(
    request_times: Sequence[datetime],
    spent_today: float,
    now: datetime,
    user_spent_today: float = 0.0,
) -> Rejection | None:
    """The first limit that rejects this request, longest wait first, or None to allow it."""
    today = day_start(now)
    until_midnight = _seconds_until(today + timedelta(days=1), now)

    if sum(t >= today for t in request_times) >= settings.rate_limit_per_day:
        return Rejection(429, DAY_MESSAGE, until_midnight)

    # The user's own cost, before the site's: it is this user's use that ends their day.
    if user_spent_today + RESERVED_COST_USD > settings.user_daily_budget_usd:
        return Rejection(429, USER_BUDGET_MESSAGE, until_midnight)

    if spent_today + RESERVED_COST_USD > settings.daily_budget_usd:
        return Rejection(503, BUDGET_MESSAGE, until_midnight)

    limit = settings.rate_limit_per_minute
    recent = sorted((t for t in request_times if t > now - _MINUTE), reverse=True)
    if len(recent) >= limit:
        # Once the limit-th most recent request expires, fewer than limit remain.
        wait = _seconds_until(recent[limit - 1] + _MINUTE, now) if limit > 0 else 60
        return Rejection(429, MINUTE_MESSAGE, wait)

    return None


def admit(session: Session, user_id: int) -> int:
    """Record the request at its reserved cost and return the record's id.

    Raises LimitExceeded, recording nothing, when a limit rejects it. Database errors are
    raised too: without a count, no request is answered.
    """
    # One lock for all users, because the budget is shared. Postgres releases it when the
    # transaction ends, so it is held only for the few queries below.
    session.execute(select(func.pg_advisory_xact_lock(_ADMIT_LOCK_KEY)))

    # Read the clock after the wait for the lock, so the windows match the rows counted.
    now = datetime.now(UTC)
    today = day_start(now)
    request_times = session.scalars(
        select(UsageRecord.created_at).where(
            UsageRecord.user_id == user_id,
            # Just after midnight, the minute window reaches into yesterday.
            UsageRecord.created_at >= min(today, now - _MINUTE),
        )
    ).all()
    spent_today = session.scalar(
        select(func.coalesce(func.sum(UsageRecord.cost_usd), 0.0)).where(
            UsageRecord.created_at >= today
        )
    )

    user_spent_today = session.scalar(
        select(func.coalesce(func.sum(UsageRecord.cost_usd), 0.0)).where(
            UsageRecord.user_id == user_id,
            UsageRecord.created_at >= today,
        )
    )

    rejection = decide(request_times, spent_today, now, user_spent_today)
    if rejection is not None:
        session.rollback()
        raise LimitExceeded(rejection)

    record = UsageRecord(user_id=user_id, created_at=now, cost_usd=RESERVED_COST_USD)
    session.add(record)
    session.flush()  # assigns the id
    record_id = record.id
    session.commit()
    return record_id


def settle(record_id: int, cost_usd: float) -> None:
    """Replace the record's reserved cost with the real one.

    Never raises: on failure the reserved cost stands. Uses its own session, because the
    request's may be closed when the stream ends.
    """
    try:
        with SessionLocal() as session:
            session.execute(
                update(UsageRecord).where(UsageRecord.id == record_id).values(cost_usd=cost_usd)
            )
            session.commit()
    except Exception:
        logger.warning("could not settle usage record %s", record_id, exc_info=True)
