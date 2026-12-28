"""Tests for the daily cost limit per user.

Spec: docs/specs/per-user-budget.md
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_current_user, get_db
from app.config import Settings, settings
from app.limits import (
    BUDGET_MESSAGE,
    DAY_MESSAGE,
    MINUTE_MESSAGE,
    USER_BUDGET_MESSAGE,
    LimitExceeded,
    Rejection,
    decide,
)
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[1]

NOW = datetime(2026, 12, 3, 10, 0, 0, tzinfo=UTC)
UNTIL_MIDNIGHT = 50400  # 10:00 to 24:00 is 14 hours


def at(hour, minute, second=0, day=3):
    return datetime(2026, 12, day, hour, minute, second, tzinfo=UTC)


# The five requests of rate-limit.md AC-2: 09:59:10, :20, :30, :40 and :50
LAST_MINUTE = [at(9, 59, second) for second in (10, 20, 30, 40, 50)]


def every_minute_from(start, count):
    return [start + timedelta(minutes=i) for i in range(count)]


@pytest.fixture(autouse=True)
def default_limits(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 5)
    monkeypatch.setattr(settings, "rate_limit_per_day", 50)
    monkeypatch.setattr(settings, "daily_budget_usd", 0.5)
    monkeypatch.setattr(settings, "user_daily_budget_usd", 0.1)


# --- decide -----------------------------------------------------------------------------


def test_nothing_spent_is_allowed():
    """AC-1: no requests and nothing spent, by anyone or by the user, give None."""
    assert decide([], 0.0, NOW, user_spent_today=0.0) is None


def test_user_budget_is_exceeded_by_the_reserved_cost():
    """AC-2: 0.099 + 0.002 is over 0.1 and is rejected until midnight; 0.097 is allowed."""
    assert decide([], 0.099, NOW, user_spent_today=0.099) == Rejection(
        429, USER_BUDGET_MESSAGE, UNTIL_MIDNIGHT
    )
    assert decide([], 0.097, NOW, user_spent_today=0.097) is None


def test_user_budget_of_zero_rejects_a_first_request(monkeypatch):
    """AC-3: with a user budget of 0, a user who spent nothing is rejected with 429."""
    monkeypatch.setattr(settings, "user_daily_budget_usd", 0)

    rejection = decide([], 0.0, NOW, user_spent_today=0.0)

    assert rejection is not None
    assert rejection.status_code == 429
    assert rejection.message == USER_BUDGET_MESSAGE


def test_day_limit_comes_before_user_budget():
    """AC-4: when the day count and the user budget are both exceeded, DAY_MESSAGE."""
    times = every_minute_from(at(1, 0), 50)  # 01:00 to 01:49

    rejection = decide(times, 0.099, NOW, user_spent_today=0.099)

    assert rejection is not None
    assert rejection.message == DAY_MESSAGE


def test_user_budget_comes_before_site_budget():
    """AC-4: when the user budget and the site budget are both exceeded, USER_BUDGET_MESSAGE."""
    rejection = decide([], 0.499, NOW, user_spent_today=0.099)

    assert rejection is not None
    assert rejection.message == USER_BUDGET_MESSAGE


def test_user_budget_comes_before_minute():
    """AC-4: when the user budget and the minute are both exceeded, USER_BUDGET_MESSAGE."""
    rejection = decide(LAST_MINUTE, 0.099, NOW, user_spent_today=0.099)

    assert rejection is not None
    assert rejection.message == USER_BUDGET_MESSAGE


def test_user_budget_does_not_count_other_users():
    """AC-5: 0.3 spent on the site by others, nothing by this user, gives None."""
    assert decide([], 0.3, NOW, user_spent_today=0.0) is None


def test_three_argument_call_behaves_as_before():
    """AC-6: the five requests of rate-limit.md AC-2, called with three arguments."""
    assert decide(LAST_MINUTE, 0.0, NOW) == Rejection(429, MINUTE_MESSAGE, 10)


def test_wait_of_half_a_second_until_midnight_is_one():
    """AC-7: at 23:59:59.500 a user over budget gets retry_after 1."""
    now = datetime(2026, 12, 3, 23, 59, 59, 500_000, tzinfo=UTC)

    rejection = decide([], 0.099, now, user_spent_today=0.099)

    assert rejection is not None
    assert rejection.message == USER_BUDGET_MESSAGE
    assert rejection.retry_after == 1


# --- settings and constants -------------------------------------------------------------


def test_user_budget_declared_default():
    """AC-8: the declared default of user_daily_budget_usd is 0.1."""
    assert Settings.model_fields["user_daily_budget_usd"].default == 0.1


@pytest.mark.parametrize(
    ("name", "default"),
    [("rate_limit_per_minute", 5), ("rate_limit_per_day", 50), ("daily_budget_usd", 0.5)],
)
def test_other_limit_defaults_are_unchanged(name, default):
    """AC-8: the other three limits keep their declared defaults."""
    assert Settings.model_fields[name].default == default


@pytest.mark.parametrize("other", [DAY_MESSAGE, BUDGET_MESSAGE, MINUTE_MESSAGE])
def test_user_budget_message_is_its_own(other):
    """AC-9: USER_BUDGET_MESSAGE differs from the other three messages."""
    assert USER_BUDGET_MESSAGE != other


def test_env_example_has_the_user_budget():
    """AC-10: .env.example has the line USER_DAILY_BUDGET_USD=0.1."""
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()

    assert "USER_DAILY_BUDGET_USD=0.1" in [line.strip() for line in lines]


# --- POST /api/chat ---------------------------------------------------------------------


@pytest.fixture
def chat(monkeypatch):
    """The chat endpoint with admit raising a user-budget rejection; `calls` holds names."""
    calls = []
    session = object()

    def admit(session, user_id):
        calls.append("admit")
        raise LimitExceeded(Rejection(429, USER_BUDGET_MESSAGE, 50400))

    def settle(record_id, cost_usd):
        calls.append("settle")

    def search(*args, **kwargs):
        calls.append("search")
        return []

    def stream_answer(*args, **kwargs):
        calls.append("stream_answer")
        yield "The answer"

    def write_trace(trace):
        calls.append("write_trace")

    def fake_db():
        yield session

    monkeypatch.setattr("app.api.routes_chat.admit", admit)
    monkeypatch.setattr("app.api.routes_chat.settle", settle)
    monkeypatch.setattr("app.api.routes_chat.search", search)
    monkeypatch.setattr("app.api.routes_chat.stream_answer", stream_answer)
    monkeypatch.setattr("app.api.routes_chat.write_trace", write_trace)
    monkeypatch.setattr(settings, "trace_file", "")

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=7, email="owner@example.com"
    )
    yield SimpleNamespace(client=TestClient(app), calls=calls)
    app.dependency_overrides.clear()


def test_user_budget_rejection_reaches_the_client(chat):
    """AC-11: a user-budget rejection becomes 429, its detail and Retry-After; no search."""
    response = chat.client.post("/api/chat", json={"question": "What is the salary level?"})

    assert response.status_code == 429
    assert response.json() == {"detail": USER_BUDGET_MESSAGE}
    assert response.headers["Retry-After"] == "50400"
    assert "search" not in chat.calls
    assert "settle" not in chat.calls
