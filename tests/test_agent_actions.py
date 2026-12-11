"""Tests for the ticket and hand-off tools (docs/specs/agent-actions.md, AC-1 to AC-7)."""

import json
from types import SimpleNamespace

import pydantic
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.actions import (
    HandoffArgs,
    TicketArgs,
    create_handoff,
    create_ticket,
    handoff_tool,
    ticket_tool,
)
from app.agent.loop import Provider, run_agent
from app.agent.tools import AgentContext, ToolPermissionDenied
from app.models import OPEN, Base, Handoff, Ticket, User

TICKET_DESCRIPTION = (
    "Record a complaint or a request for follow-up for the support team, "
    "with a category and a short summary of the user's problem."
)
HANDOFF_DESCRIPTION = (
    "Pass the conversation to a person on the support team, when the user asks for one "
    "or the request is outside what this assistant can do."
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=[User.__table__, Ticket.__table__, Handoff.__table__])
    factory = sessionmaker(bind=engine)
    with factory() as session:
        user = User(email="worker@example.com", password_hash="x")
        session.add(user)
        session.commit()
        user_id = user.id
    yield SimpleNamespace(engine=engine, factory=factory, user_id=user_id)
    engine.dispose()


def count(factory, model):
    with factory() as session:
        return session.scalar(select(func.count()).select_from(model))


def all_rows(factory, model):
    with factory() as session:
        rows = session.scalars(select(model).order_by(model.id)).all()
        session.expunge_all()
        return rows


# --- Fake model client, as in docs/specs/agent-loop.md "Test setup" ---------------------------


def tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def response(content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
    )


class FakeClient:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.scripted.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def provider(client):
    return Provider(client=client, model="fake-model", input_per_million=0.0, output_per_million=0.0)


# --- AC-1 ------------------------------------------------------------------------------------


def test_create_ticket_returns_open_ticket_and_commits(db):
    """AC-1: create_ticket returns a Ticket with id, status open, category and summary, committed."""
    with db.factory() as session:
        ticket = create_ticket(session, db.user_id, "overtime", "Unpaid overtime for three months.")
        assert isinstance(ticket, Ticket)
        assert ticket.id is not None
        assert ticket.status == OPEN == "open"
        assert ticket.category == "overtime"
        assert ticket.summary == "Unpaid overtime for three months."
        assert ticket.user_id == db.user_id
        ticket_id = ticket.id

    with db.factory() as other:
        stored = other.get(Ticket, ticket_id)
        assert stored is not None
        assert stored.user_id == db.user_id
        assert stored.category == "overtime"
        assert stored.summary == "Unpaid overtime for three months."
        assert stored.status == "open"


# --- AC-2 ------------------------------------------------------------------------------------


def test_create_handoff_stores_reason_and_last_message(db):
    """AC-2: create_handoff stores the reason and the last message, status open, committed."""
    with db.factory() as session:
        handoff = create_handoff(session, db.user_id, "User asked for a person.", "Can I talk to someone?")
        assert isinstance(handoff, Handoff)
        assert handoff.id is not None
        assert handoff.status == "open"
        handoff_id = handoff.id

    with db.factory() as other:
        stored = other.get(Handoff, handoff_id)
        assert stored is not None
        assert stored.user_id == db.user_id
        assert stored.reason == "User asked for a person."
        assert stored.last_message == "Can I talk to someone?"
        assert stored.status == "open"


def test_create_handoff_cuts_last_message_to_500_characters(db):
    """AC-2: a last message of 600 characters is stored as its first 500."""
    message = "".join(str(i % 10) for i in range(600))
    with db.factory() as session:
        handoff = create_handoff(session, db.user_id, "Too long a question.", message)
        handoff_id = handoff.id

    with db.factory() as other:
        stored = other.get(Handoff, handoff_id)
        assert stored.last_message == message[:500]
        assert len(stored.last_message) == 500


# --- AC-3 ------------------------------------------------------------------------------------


def test_ticket_tool_definition(db):
    """AC-3: ticket_tool has name create_ticket, args TicketArgs, not terminal, documented description."""
    tool = ticket_tool(db.factory)
    assert tool.name == "create_ticket"
    assert tool.args_model is TicketArgs
    assert tool.terminal is False
    assert tool.description == TICKET_DESCRIPTION


def test_ticket_tool_handler_creates_ticket(db):
    """AC-3: the handler returns the exact confirmation for ticket #1 and the row exists."""
    tool = ticket_tool(db.factory)
    result = tool.handler(
        TicketArgs(category="wages", summary="Paid below minimum wage."),
        AgentContext(user_id=db.user_id),
    )
    assert result == "Ticket #1 created (wages). The support team will follow up by email."

    rows = all_rows(db.factory, Ticket)
    assert len(rows) == 1
    assert rows[0].id == 1
    assert rows[0].user_id == db.user_id
    assert rows[0].category == "wages"
    assert rows[0].summary == "Paid below minimum wage."
    assert rows[0].status == "open"


# --- AC-4 ------------------------------------------------------------------------------------


def test_handoff_tool_definition(db):
    """AC-4: handoff_tool has name handoff_to_human, args HandoffArgs, not terminal, documented description."""
    tool = handoff_tool(db.factory)
    assert tool.name == "handoff_to_human"
    assert tool.args_model is HandoffArgs
    assert tool.terminal is False
    assert tool.description == HANDOFF_DESCRIPTION


def test_handoff_tool_handler_creates_handoff(db):
    """AC-4: the handler returns the exact confirmation for hand-off #1; the row holds message and reason."""
    tool = handoff_tool(db.factory)
    result = tool.handler(
        HandoffArgs(reason="User asked for a person."),
        AgentContext(user_id=db.user_id, last_user_message="I want a person."),
    )
    assert result == "Handoff #1 created. A person from the support team will reply by email."

    rows = all_rows(db.factory, Handoff)
    assert len(rows) == 1
    assert rows[0].id == 1
    assert rows[0].user_id == db.user_id
    assert rows[0].reason == "User asked for a person."
    assert rows[0].last_message == "I want a person."
    assert rows[0].status == "open"


# --- AC-5 ------------------------------------------------------------------------------------


def test_ticket_tool_without_user_is_denied(db):
    """AC-5: the ticket handler without a user raises ToolPermissionDenied and writes nothing."""
    tool = ticket_tool(db.factory)
    with pytest.raises(ToolPermissionDenied) as excinfo:
        tool.handler(TicketArgs(category="wages", summary="Paid below minimum wage."), AgentContext())
    assert str(excinfo.value) == "Creating a ticket needs a signed-in user."
    assert count(db.factory, Ticket) == 0


def test_handoff_tool_without_user_is_denied(db):
    """AC-5: the hand-off handler without a user raises ToolPermissionDenied and writes nothing."""
    tool = handoff_tool(db.factory)
    with pytest.raises(ToolPermissionDenied) as excinfo:
        tool.handler(HandoffArgs(reason="User asked for a person."), AgentContext())
    assert str(excinfo.value) == "Handing off needs a signed-in user."
    assert count(db.factory, Handoff) == 0


# --- AC-6 ------------------------------------------------------------------------------------


@pytest.mark.parametrize("category", ["wages", "overtime", "leave", "safety", "other"])
def test_ticket_args_accepts_the_five_categories(category):
    """AC-6: TicketArgs accepts each of the five categories (control for the rejections)."""
    assert TicketArgs(category=category, summary="x" * 10).category == category


@pytest.mark.parametrize(
    "kwargs",
    [
        {"category": "billing", "summary": "Paid below minimum wage."},
        {"category": "wages", "summary": "x" * 9},
        {"category": "wages", "summary": "x" * 501},
    ],
    ids=["unknown-category", "summary-9", "summary-501"],
)
def test_ticket_args_rejects_invalid(kwargs):
    """AC-6: TicketArgs rejects a category outside the five, a summary of 9 and one of 501 characters."""
    with pytest.raises(pydantic.ValidationError):
        TicketArgs(**kwargs)


def test_ticket_args_bounds_are_inclusive():
    """AC-6: summaries of 10 and 500 characters are accepted (the limits are 10 and 500)."""
    TicketArgs(category="other", summary="x" * 10)
    TicketArgs(category="other", summary="x" * 500)


@pytest.mark.parametrize("reason", ["x" * 2, "x" * 301], ids=["reason-2", "reason-301"])
def test_handoff_args_rejects_invalid(reason):
    """AC-6: HandoffArgs rejects a reason of 2 characters and one of 301."""
    with pytest.raises(pydantic.ValidationError):
        HandoffArgs(reason=reason)


def test_handoff_args_bounds_are_inclusive():
    """AC-6: reasons of 3 and 300 characters are accepted."""
    HandoffArgs(reason="x" * 3)
    HandoffArgs(reason="x" * 300)


# --- AC-7 ------------------------------------------------------------------------------------

ARGS = json.dumps({"category": "overtime", "summary": "Unpaid overtime for three months."})


def test_ticket_tool_through_run_agent(db):
    """AC-7: through run_agent the ticket is created, the tool step is ok and the answer is "Done."."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "create_ticket", ARGS)]),
            response(content="Done."),
        ]
    )
    result = run_agent(
        [{"role": "user", "content": "My employer has not paid my overtime."}],
        [ticket_tool(db.factory)],
        [provider(client)],
        AgentContext(user_id=db.user_id),
    )

    assert result.answer == "Done."
    assert result.stop_reason == "answer"
    tool_steps = [s for s in result.steps if s.kind == "tool"]
    assert len(tool_steps) == 1
    assert tool_steps[0].name == "create_ticket"
    assert tool_steps[0].outcome == "ok"

    rows = all_rows(db.factory, Ticket)
    assert len(rows) == 1
    assert rows[0].user_id == db.user_id
    assert rows[0].category == "overtime"
    assert rows[0].summary == "Unpaid overtime for three months."

    # The model heard the confirmation.
    tool_messages = [m for m in client.calls[1]["messages"] if m.get("role") == "tool"]
    assert tool_messages[-1]["content"] == (
        f"Ticket #{rows[0].id} created (overtime). The support team will follow up by email."
    )


def test_ticket_tool_through_run_agent_without_user(db):
    """AC-7: with no user the tool step is permission_denied, the loop continues, nothing is written."""
    client = FakeClient(
        [
            response(tool_calls=[tool_call("call_1", "create_ticket", ARGS)]),
            response(content="Done."),
        ]
    )
    result = run_agent(
        [{"role": "user", "content": "My employer has not paid my overtime."}],
        [ticket_tool(db.factory)],
        [provider(client)],
        AgentContext(),
    )

    tool_steps = [s for s in result.steps if s.kind == "tool"]
    assert len(tool_steps) == 1
    assert tool_steps[0].outcome == "permission_denied"
    assert len(client.calls) == 2  # the loop went on to the next model call
    assert result.answer == "Done."
    assert result.stop_reason == "answer"
    assert count(db.factory, Ticket) == 0
