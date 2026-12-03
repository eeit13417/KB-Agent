"""Shared test configuration.

Spec: docs/specs/rate-limit.md, "Existing tests".
"""

import pytest


@pytest.fixture(autouse=True)
def _no_request_limits(monkeypatch):
    """Let every /api/chat request through without a database.

    `admit` and `settle` need Postgres, and the chat tests use a fake session. Tests of the
    limits themselves patch over this, or call `app.limits` directly, which is not patched.
    """
    monkeypatch.setattr("app.api.routes_chat.admit", lambda session, user_id: 1)
    monkeypatch.setattr("app.api.routes_chat.settle", lambda record_id, cost_usd: None)
