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


@pytest.fixture(autouse=True)
def _route_to_rag(monkeypatch):
    """Send every /api/chat message down the RAG path without a routing model call.

    Spec: docs/specs/agent-chat.md, "tests/conftest.py". Tests of routing patch over this.
    """
    from app.agent.loop import AgentResult
    from app.agent.router import Route

    monkeypatch.setattr(
        "app.api.routes_chat.route_message",
        lambda *args, **kwargs: Route("rag", "", AgentResult("", "terminal_tool", [], 0.0)),
    )
    # build_tools and default_providers run before route_message; default_providers builds a
    # Groq client, which needs GROQ_API_KEY, and CI's backend tests have none.
    monkeypatch.setattr("app.api.routes_chat.build_tools", lambda *args, **kwargs: [])
    monkeypatch.setattr("app.api.routes_chat.default_providers", lambda *args, **kwargs: [])
