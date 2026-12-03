"""Tests for the request limits and the daily budget.

Spec: docs/specs/rate-limit.md
"""

import logging
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_current_user, get_db
from app.config import Settings, settings
from app.limits import (
    BUDGET_MESSAGE,
    DAY_MESSAGE,
    MINUTE_MESSAGE,
    LimitExceeded,
    Rejection,
    day_start,
    decide,
    settle,
)
from app.main import app
from app.rag.retriever import RetrievedChunk

NOW = datetime(2026, 12, 3, 10, 0, 0, tzinfo=UTC)
UNTIL_MIDNIGHT = 50400  # 10:00 to 24:00 is 14 hours


def at(hour, minute, second=0, day=3):
    return datetime(2026, 12, day, hour, minute, second, tzinfo=UTC)


# 09:59:10, :20, :30, :40 and :50
LAST_MINUTE = [at(9, 59, second) for second in (10, 20, 30, 40, 50)]


def every_minute_from(start, count):
    return [start + timedelta(minutes=i) for i in range(count)]


@pytest.fixture(autouse=True)
def default_limits(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 5)
    monkeypatch.setattr(settings, "rate_limit_per_day", 50)
    monkeypatch.setattr(settings, "daily_budget_usd", 0.5)


# --- day_start and decide ---------------------------------------------------------------


def test_no_requests_and_nothing_spent_is_allowed():
    """AC-1: no requests and no spending give None."""
    assert decide([], 0.0, NOW) is None


@pytest.mark.parametrize(
    "now",
    [NOW, datetime(2026, 12, 3, 20, 0, tzinfo=timezone(timedelta(hours=10)))],
    ids=["utc", "utc+10"],
)
def test_day_start_is_midnight_utc(now):
    """AC-1: day_start is midnight UTC of the UTC day, timezone-aware."""
    start = day_start(now)

    assert start == datetime(2026, 12, 3, tzinfo=UTC)
    assert start.utcoffset() == timedelta(0)


def test_day_start_uses_the_utc_day_not_the_local_one():
    """AC-1: 05:00 on 3 December at UTC+10 is still 2 December in UTC."""
    now = datetime(2026, 12, 3, 5, 0, tzinfo=timezone(timedelta(hours=10)))

    assert day_start(now) == datetime(2026, 12, 2, tzinfo=UTC)


@pytest.mark.parametrize(
    "order", [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 4, 0, 3, 1]], ids=["oldest", "newest", "mixed"]
)
def test_minute_limit_in_any_input_order(order):
    """AC-2: five requests in the last minute are rejected until the oldest expires."""
    times = [LAST_MINUTE[i] for i in order]

    assert decide(times, 0.0, NOW) == Rejection(429, MINUTE_MESSAGE, 10)


def test_four_requests_in_the_last_minute_are_allowed():
    """AC-2: one request below the minute limit gives None."""
    assert decide(LAST_MINUTE[1:], 0.0, NOW) is None


def test_request_exactly_60_seconds_old_does_not_count():
    """AC-2: a request at 09:59:00 is outside the minute window."""
    assert decide([at(9, 59, 0), *LAST_MINUTE[1:]], 0.0, NOW) is None


def test_minute_wait_is_rounded_up():
    """AC-2: a wait of 9.5 seconds is reported as 10 (retry_after is rounded up)."""
    now = NOW + timedelta(milliseconds=500)

    assert decide(LAST_MINUTE, 0.0, now) == Rejection(429, MINUTE_MESSAGE, 10)


def test_minute_wait_depends_on_the_lth_most_recent_request(monkeypatch):
    """AC-3: with a limit of 2, the wait is until 09:59:40 is 60 seconds old."""
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)

    assert decide(LAST_MINUTE, 0.0, NOW) == Rejection(429, MINUTE_MESSAGE, 40)


def test_minute_limit_of_zero_rejects_with_60_seconds(monkeypatch):
    """AC-3: a minute limit of 0 rejects a first request, with a wait of 60."""
    monkeypatch.setattr(settings, "rate_limit_per_minute", 0)

    assert decide([], 0.0, NOW) == Rejection(429, MINUTE_MESSAGE, 60)


def test_day_limit_reached():
    """AC-4: 50 requests earlier today are rejected until midnight UTC."""
    times = every_minute_from(at(1, 0), 50)  # 01:00 to 01:49

    assert decide(times, 0.0, NOW) == Rejection(429, DAY_MESSAGE, UNTIL_MIDNIGHT)


def test_one_below_the_day_limit_is_allowed():
    """AC-4: 49 requests today give None."""
    assert decide(every_minute_from(at(1, 0), 49), 0.0, NOW) is None


def test_requests_from_yesterday_do_not_count_for_today():
    """AC-4: 50 requests yesterday, none in the last minute, give None."""
    assert decide(every_minute_from(at(1, 0, day=2), 50), 0.0, NOW) is None


def test_request_exactly_at_midnight_counts_for_today():
    """AC-4: the day includes requests at day_start itself ("at or after")."""
    times = every_minute_from(at(0, 0), 50)  # 00:00 to 00:49

    assert decide(times, 0.0, NOW) == Rejection(429, DAY_MESSAGE, UNTIL_MIDNIGHT)


def test_day_limit_of_zero_rejects_a_first_request(monkeypatch):
    """AC-4: a limit of 0 rejects every request."""
    monkeypatch.setattr(settings, "rate_limit_per_day", 0)

    assert decide([], 0.0, NOW) == Rejection(429, DAY_MESSAGE, UNTIL_MIDNIGHT)


def test_budget_is_exceeded_by_the_reserved_cost():
    """AC-5: 0.499 + 0.002 is over the budget of 0.5."""
    assert decide([], 0.499, NOW) == Rejection(503, BUDGET_MESSAGE, UNTIL_MIDNIGHT)


def test_budget_with_room_for_the_reserved_cost():
    """AC-5: 0.497 + 0.002 is within the budget of 0.5."""
    assert decide([], 0.497, NOW) is None


def test_budget_of_zero_is_an_off_switch(monkeypatch):
    """AC-5: with a budget of 0, the first request of the day is rejected."""
    monkeypatch.setattr(settings, "daily_budget_usd", 0)

    assert decide([], 0.0, NOW) == Rejection(503, BUDGET_MESSAGE, UNTIL_MIDNIGHT)


def test_day_limit_comes_before_budget_and_minute():
    """AC-6: when all three limits are exceeded, the day limit is reported."""
    times = every_minute_from(at(1, 0), 45) + LAST_MINUTE  # 50 today, 5 in the last minute

    assert decide(times, 0.499, NOW) == Rejection(429, DAY_MESSAGE, UNTIL_MIDNIGHT)


def test_budget_comes_before_minute():
    """AC-6: when the budget and the minute are exceeded, the budget is reported."""
    assert decide(LAST_MINUTE, 0.499, NOW) == Rejection(503, BUDGET_MESSAGE, UNTIL_MIDNIGHT)


def test_minute_window_ignores_midnight():
    """AC-7: requests just before midnight count for the minute just after it."""
    times = [at(23, 59, second, day=2) for second in (30, 35, 40, 45, 50)]

    # The oldest, 23:59:30, is 60 seconds old at 00:00:30.
    assert decide(times, 0.0, at(0, 0, 20)) == Rejection(429, MINUTE_MESSAGE, 10)


def test_wait_of_half_a_second_until_midnight_is_one():
    """AC-7: the wait until midnight is rounded up, so it is at least 1."""
    now = datetime(2026, 12, 3, 23, 59, 59, 500_000, tzinfo=UTC)

    assert decide(every_minute_from(at(1, 0), 50), 0.0, now) == Rejection(429, DAY_MESSAGE, 1)


# --- settle -----------------------------------------------------------------------------


def test_settle_logs_a_database_failure_and_does_not_raise(monkeypatch, caplog):
    """AC-8: a failure to open the session is a warning with the exception attached."""
    error = RuntimeError("down")

    def broken_session():
        raise error

    monkeypatch.setattr("app.limits.SessionLocal", broken_session)

    with caplog.at_level(logging.WARNING, logger="app.limits"):
        assert settle(1, 0.001) is None

    warnings = [
        r for r in caplog.records if r.name == "app.limits" and r.levelno == logging.WARNING
    ]
    assert any(r.exc_info and r.exc_info[1] is error for r in warnings)


# --- POST /api/chat ---------------------------------------------------------------------


class Chat:
    """The chat endpoint with every collaborator faked; `calls` holds (name, args) in order."""

    def __init__(self):
        self.session = object()
        self.calls = []
        self.rejection = None  # set to make admit raise LimitExceeded
        self.tokens = (1000, 500)  # (prompt, completion) set by the stream, or None
        self.stream_error = None  # raised by the stream after its first token
        self.client = TestClient(app)

    def admit(self, session, user_id):
        self.calls.append(("admit", (session, user_id)))
        if self.rejection is not None:
            raise LimitExceeded(self.rejection)
        return 42

    def settle(self, record_id, cost_usd):
        self.calls.append(("settle", (record_id, cost_usd)))

    def search(self, *args, **kwargs):
        self.calls.append(("search", ()))
        return [
            RetrievedChunk(
                title="Overtime Rule",
                chapter="Part 541",
                article_no="541.600",
                content="The salary level is set by this section.",
                source_url="https://example.com/541.600",
                distance=0.1,
                status="current",
            )
        ]

    def stream_answer(self, question, chunks, stats=None):
        self.calls.append(("stream_answer", ()))
        yield "The answer"
        if self.tokens is not None:
            stats.prompt_tokens, stats.completion_tokens = self.tokens
        if self.stream_error is not None:
            raise self.stream_error

    def write_trace(self, trace):
        self.calls.append(("write_trace", ()))

    def ask(self, question="What is the salary level?"):
        return self.client.post("/api/chat", json={"question": question})

    def names(self):
        return [name for name, _ in self.calls]

    def args_of(self, wanted):
        return [args for name, args in self.calls if name == wanted]


@pytest.fixture
def chat(monkeypatch):
    fake = Chat()

    def fake_db():
        yield fake.session

    for name in ("admit", "settle", "search", "stream_answer", "write_trace"):
        monkeypatch.setattr(f"app.api.routes_chat.{name}", getattr(fake, name))
    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(settings, "trace_questions", False)
    monkeypatch.setattr(settings, "input_per_million", 0.15)
    monkeypatch.setattr(settings, "output_per_million", 0.60)

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=7, email="owner@example.com"
    )
    yield fake
    app.dependency_overrides.clear()


def test_admit_is_called_once_before_search(chat):
    """AC-9: admit gets the request's session and the user id, before the search."""
    assert chat.ask().status_code == 200

    admitted = chat.args_of("admit")
    assert len(admitted) == 1
    session, user_id = admitted[0]
    assert session is chat.session
    assert user_id == 7
    assert chat.names().index("admit") < chat.names().index("search")


@pytest.mark.parametrize(
    ("rejection", "retry_after"),
    [
        (Rejection(429, MINUTE_MESSAGE, 10), "10"),
        (Rejection(503, BUDGET_MESSAGE, 50400), "50400"),
    ],
    ids=["429", "503"],
)
def test_rejected_request_gets_the_rejection_and_nothing_else_runs(
    chat, caplog, rejection, retry_after
):
    """AC-10: the response carries the rejection, one warning is logged, nothing else runs."""
    chat.rejection = rejection

    with caplog.at_level(logging.WARNING, logger="app.api.routes_chat"):
        response = chat.ask()

    assert response.status_code == rejection.status_code
    assert response.json() == {"detail": rejection.message}
    assert response.headers["Retry-After"] == retry_after
    assert chat.names() == ["admit"]
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == "app.api.routes_chat" and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "7" in warnings[0]
    assert str(rejection.status_code) in warnings[0]


def test_settle_gets_the_real_cost_after_the_trace(chat):
    """AC-11: 1000 * 0.15 / 1e6 + 500 * 0.60 / 1e6 = 0.00045, settled after the trace."""
    assert chat.ask().status_code == 200

    assert chat.args_of("settle") == [(42, pytest.approx(0.00045))]
    assert chat.names()[-2:] == ["write_trace", "settle"]


def test_no_settle_when_the_stream_fails_before_the_token_counts(chat):
    """AC-12: without token counts the reserved cost stands."""
    chat.tokens = None
    chat.stream_error = RuntimeError("model down")

    chat.ask()

    assert "stream_answer" in chat.names()
    assert "settle" not in chat.names()


def test_settle_when_the_stream_fails_after_the_token_counts(chat):
    """AC-12: a failure after the token counts still settles the real cost, once."""
    chat.stream_error = RuntimeError("model down")

    chat.ask()

    assert "stream_answer" in chat.names()
    assert chat.args_of("settle") == [(42, pytest.approx(0.00045))]


def test_request_without_sign_in_is_not_admitted(chat):
    """AC-13: a 401 does not count as a request."""
    del app.dependency_overrides[get_current_user]

    assert chat.ask().status_code == 401
    assert chat.names() == []


def test_empty_question_is_not_admitted(chat):
    """AC-13: a 422 does not count as a request."""
    assert chat.ask("").status_code == 422
    assert chat.names() == []


# --- settings ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "default"),
    [("rate_limit_per_minute", 5), ("rate_limit_per_day", 50), ("daily_budget_usd", 0.5)],
)
def test_declared_defaults(name, default):
    """AC-14: the declared defaults, whatever the local .env says."""
    assert Settings.model_fields[name].default == default
