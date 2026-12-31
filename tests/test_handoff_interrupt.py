"""Tests for pausing a hand-off until a person replies in the chat.

Spec: docs/specs/handoff-interrupt.md

Graph tests replace `graph.get_checkpointer` with one in-memory saver per test, and use
scripted model clients; API tests use SQLite and replace `graph.resume` with a recorder.
Nothing here needs Postgres, the network or a real model.
"""

import collections
import copy
import json
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pydantic
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.agent.graph as graph
import app.agent.loop as loop
import app.agent.router as router_module
from app.agent.actions import HANDOFF_WAIT_MESSAGE, HandoffArgs, handoff_tool
from app.agent.loop import AgentResult, Limits, Provider, Step
from app.agent.tools import AgentContext, Tool, ToolError
from app.api.deps import get_current_user, get_db
from app.config import settings
from app.main import app
from app.models import CLOSED, OPEN, Base, Handoff, HandoffWait, User

LOOP_RUN_AGENT = loop.run_agent

ADMIN_EMAIL = "boss@example.com"
USER_EMAIL = "worker@example.com"
OTHER_EMAIL = "other@example.com"

HANDOFF_KEYS = {"id", "created_at", "user_email", "reason", "last_message", "status"}
REPLY_KEYS = {"handoff_id", "reply", "replied_at"}

PERSON_STEP = Step(kind="person", name="support_team", outcome="ok", seconds=0.0)
PAUSE_RESULT = "Handoff #3 created. A person from the support team will reply here, in this chat."


# --- helpers: settings ---------------------------------------------------------------------


def set_setting(monkeypatch, name: str, value) -> None:
    """Set a settings field for one test; fail without printing settings if it does not exist."""
    if name not in type(settings).model_fields:
        pytest.fail(f"Settings has no field {name!r}")
    monkeypatch.setattr(settings, name, value)


# --- helpers: scripted model clients (as in tests/test_langgraph_engine.py) -----------------


def usage(prompt: int = 100, completion: int = 10):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=None)


def tool_call(call_id: str, name: str, arguments):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(
        id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments)
    )


def response(content=None, calls=()):
    message = SimpleNamespace(
        role="assistant", content=content, tool_calls=list(calls) if calls else None
    )
    finish = "tool_calls" if calls else "stop"
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=message, finish_reason=finish)],
        usage=usage(),
    )


def text(content: str = "The answer."):
    return response(content=content)


def calls(*tool_calls):
    return response(calls=tool_calls)


class FakeClient:
    """Each create() returns, or raises, the next scripted item; every call is recorded."""

    def __init__(self, name: str, script, record: list):
        self.name = name
        self.script = list(script)
        self.record = record
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.record.append((self.name, copy.deepcopy(kwargs)))
        if not self.script:
            raise AssertionError(f"fake client {self.name} has no scripted response left")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClock:
    def __init__(self, tick: float = 0.25):
        self.t = 0.0
        self.tick = tick

    def __call__(self) -> float:
        self.t += self.tick
        return self.t


class QueryArgs(pydantic.BaseModel):
    query: str


class ReasonArgs(pydantic.BaseModel):
    reason: str = pydantic.Field(min_length=3)


class Builder:
    """Fresh tools whose handlers count their runs, and scripted providers."""

    def __init__(self):
        self.record: list = []
        self.runs: collections.Counter = collections.Counter()

    def tool(self, name: str, result="tool result", raises=None, args_model=QueryArgs, **flags) -> Tool:
        runs = self.runs

        def handler(args, context):
            runs[name] += 1
            if raises is not None:
                raise raises
            return result

        return Tool(
            name=name,
            description=f"The {name} tool.",
            args_model=args_model,
            handler=handler,
            **flags,
        )

    def pause_tool(self, **kwargs) -> Tool:
        kwargs.setdefault("result", PAUSE_RESULT)
        return self.tool("handoff_to_human", args_model=ReasonArgs, awaits_reply=True, **kwargs)

    def provider(self, script, name="model-a") -> Provider:
        return Provider(
            client=FakeClient(name, script, self.record),
            model=name,
            input_per_million=1.0,
            output_per_million=2.0,
        )


MESSAGES = [
    {"role": "system", "content": "You are a support agent."},
    {"role": "user", "content": "I want to talk to a person."},
]


def context(thread_id: str | None) -> AgentContext:
    return AgentContext(user_id=7, last_user_message="I want to talk to a person.", thread_id=thread_id)


def handoff_call(call_id: str = "c1", reason="Wants a person."):
    return tool_call(call_id, "handoff_to_human", {"reason": reason})


@pytest.fixture
def saver(monkeypatch):
    """One in-memory checkpointer for this test, in place of the Postgres saver."""
    memory = InMemorySaver()
    monkeypatch.setattr(graph, "get_checkpointer", lambda: memory)
    return memory


def pause(thread_id: str = "t1", result: str = PAUSE_RESULT):
    """Run the graph engine to a pause: the model asks for the hand-off tool, which returns ok.

    A second, scripted text response lets an engine that does not pause finish normally, so
    the tests fail on their assertions rather than on a missing script.
    """
    b = Builder()
    tools = [b.pause_tool(result=result)]
    providers = [b.provider([calls(handoff_call()), text("Anything else?")])]
    run = graph.run_agent(MESSAGES, tools, providers, context(thread_id), Limits(), FakeClock())
    return run, b


def checkpoints(memory: InMemorySaver, thread_id: str) -> list:
    return list(memory.list({"configurable": {"thread_id": thread_id}}))


# --- AC-1 ------------------------------------------------------------------------------------


def test_new_fields_default():
    """AC-1: AgentContext().thread_id is None; Tool.awaits_reply is False and not in schema()."""
    assert AgentContext().thread_id is None
    plain = Tool(name="t", description="A tool.", args_model=QueryArgs, handler=lambda a, c: "x")
    flagged = Tool(
        name="t", description="A tool.", args_model=QueryArgs, handler=lambda a, c: "x", awaits_reply=True
    )
    assert plain.awaits_reply is False
    assert plain.schema() == flagged.schema()
    dumped = json.dumps(flagged.schema()).lower()
    assert "awaits" not in dumped
    assert "awaits_reply" not in dumped


# --- AC-2 to AC-4: the hand-off tool ----------------------------------------------------------


def test_handoff_tool_awaits_reply():
    """AC-2: handoff_tool(...) has awaits_reply=True and side_effects=True."""
    tool = handoff_tool(lambda: None)
    assert tool.awaits_reply is True
    assert tool.side_effects is True


@pytest.fixture
def db(monkeypatch):
    """SQLite with users, handoffs and handoff_waits, three users, and the app's db overridden."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine, tables=[User.__table__, Handoff.__table__, HandoffWait.__table__]
    )
    factory = sessionmaker(bind=engine)
    setup_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with setup_factory() as session:
        admin = User(email=ADMIN_EMAIL, password_hash="x")
        worker = User(email=USER_EMAIL, password_hash="x")
        other = User(email=OTHER_EMAIL, password_hash="x")
        session.add_all([admin, worker, other])
        session.commit()

    def override_get_db():
        with factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    set_setting(monkeypatch, "admin_emails", ADMIN_EMAIL)
    yield SimpleNamespace(
        engine=engine, factory=factory, setup=setup_factory, admin=admin, worker=worker, other=other
    )
    app.dependency_overrides.clear()
    engine.dispose()


def all_rows(db, model):
    with db.setup() as session:
        return list(session.scalars(select(model)))


def test_handoff_without_thread_id_is_unchanged(db):
    """AC-3: with thread_id None the handler returns the "by email" text and adds no HandoffWait."""
    tool = handoff_tool(db.factory)
    result = tool.handler(
        HandoffArgs(reason="Wants a person."),
        AgentContext(user_id=db.worker.id, last_user_message="Can I talk to a person?"),
    )
    handoffs = all_rows(db, Handoff)
    assert len(handoffs) == 1
    assert result == (
        f"Handoff #{handoffs[0].id} created. A person from the support team will reply by email."
    )
    assert all_rows(db, HandoffWait) == []


def test_handoff_with_thread_id_adds_wait(db):
    """AC-4: with thread_id="t1" it returns the "in this chat" text and adds one HandoffWait."""
    tool = handoff_tool(db.factory)
    result = tool.handler(
        HandoffArgs(reason="Wants a person."),
        AgentContext(user_id=db.worker.id, last_user_message="Can I talk to a person?", thread_id="t1"),
    )
    handoffs = all_rows(db, Handoff)
    assert len(handoffs) == 1
    handoff_id = handoffs[0].id
    assert result == (
        f"Handoff #{handoff_id} created. A person from the support team will reply here, in this chat."
    )
    assert result == HANDOFF_WAIT_MESSAGE.format(id=handoff_id)
    waits = all_rows(db, HandoffWait)
    assert len(waits) == 1
    assert waits[0].handoff_id == handoff_id
    assert waits[0].thread_id == "t1"
    assert waits[0].reply is None
    assert waits[0].replied_at is None


# --- AC-5 to AC-11: the graph engine ----------------------------------------------------------


def test_pause_after_awaits_reply_tool(saver):
    """AC-5: thread id set, the awaits_reply tool returns ok: the run pauses after one model call."""
    run, b = pause("t1")
    assert run.stop_reason == "awaiting_person"
    assert run.stop_reason == graph.AWAITING_PERSON
    assert run.answer == PAUSE_RESULT
    assert [(s.kind, s.name, s.outcome) for s in run.steps] == [
        ("model", "model-a", "ok"),
        ("tool", "handoff_to_human", "ok"),
    ]
    assert len(b.record) == 1
    assert b.runs["handoff_to_human"] == 1
    assert run.cost_usd > 0


def test_pause_skips_later_tool_calls(saver):
    """AC-6: a tool call after the awaits_reply one in the same response is not run."""
    b = Builder()
    tools = [b.pause_tool(), b.tool("lookup", result="looked up")]
    providers = [
        b.provider(
            [
                calls(handoff_call("c1"), tool_call("c2", "lookup", {"query": "x"})),
                text("Anything else?"),
            ]
        )
    ]
    run = graph.run_agent(MESSAGES, tools, providers, context("t1"), Limits(), FakeClock())
    assert run.stop_reason == "awaiting_person"
    assert run.answer == PAUSE_RESULT
    assert b.runs["lookup"] == 0
    assert all(s.name != "lookup" for s in run.steps)
    assert len(b.record) == 1


def _failed_handoff_scenarios():
    return {
        "handler_raises": dict(
            raises=ToolError("Database unavailable."), call=handoff_call("c1")
        ),
        "invalid_arguments": dict(raises=None, call=handoff_call("c1", reason="")),
    }


@pytest.mark.parametrize("case", ["handler_raises", "invalid_arguments"])
def test_failed_or_rejected_call_does_not_pause(saver, case):
    """AC-7: a failed or rejected call of the awaits_reply tool does not pause; the run ends as
    the loop engine's does. With a thread id set, the run goes through the checkpointer."""
    scenario = _failed_handoff_scenarios()[case]

    def run_with(engine):
        b = Builder()
        tools = [b.pause_tool(raises=scenario["raises"])]
        providers = [b.provider([calls(scenario["call"]), text("Sorry, that did not work.")])]
        result = engine(MESSAGES, tools, providers, context("t1"), Limits(), FakeClock())
        return result, b.record, b.runs

    graph_result, graph_calls, graph_runs = run_with(graph.run_agent)
    loop_result, loop_calls, loop_runs = run_with(LOOP_RUN_AGENT)

    assert graph_result.stop_reason != "awaiting_person"
    assert graph_result == loop_result
    assert graph_calls == loop_calls
    assert graph_runs == loop_runs
    # The contract: with a thread id the graph is compiled with get_checkpointer() and run
    # under that thread id.
    assert checkpoints(saver, "t1"), "the run with a thread id did not use get_checkpointer()"


def test_no_thread_id_matches_loop_engine(saver):
    """AC-8: thread id None, AC-5's scenario ends exactly as app.agent.loop.run_agent does."""

    def run_with(engine):
        b = Builder()
        tools = [b.pause_tool()]
        providers = [b.provider([calls(handoff_call()), text("Anything else?")])]
        result = engine(MESSAGES, tools, providers, context(None), Limits(), FakeClock())
        return result, b.record, b.runs

    graph_result, graph_calls, graph_runs = run_with(graph.run_agent)
    loop_result, loop_calls, loop_runs = run_with(LOOP_RUN_AGENT)
    assert graph_result.stop_reason != "awaiting_person"
    assert graph_result == loop_result
    assert graph_calls == loop_calls
    assert graph_runs == loop_runs


def _resume_inputs():
    """Fresh tools and providers for resume: any model call or tool run is recorded."""
    b = Builder()
    tools = [b.pause_tool()]
    providers = [b.provider([text("A model should not be called.")], name="model-resume")]
    return tools, providers, b


def test_resume_returns_the_reply(saver):
    """AC-9: resume returns the reply, "person_replied", the paused steps plus the person step,
    the paused run's cost, with no model call and no tool run."""
    paused, paused_b = pause("t1")
    paused_calls = len(paused_b.record)
    tools, providers, b = _resume_inputs()

    result = graph.resume("t1", "Hi, this is Ana.", tools, providers, context("t1"))

    assert result.answer == "Hi, this is Ana."
    assert result.stop_reason == "person_replied"
    assert result.stop_reason == graph.PERSON_REPLIED
    assert result.steps == paused.steps + [PERSON_STEP]
    assert result.cost_usd == paused.cost_usd
    assert b.record == []
    assert sum(b.runs.values()) == 0
    assert len(paused_b.record) == paused_calls
    assert paused_b.runs["handoff_to_human"] == 1


def test_resume_unknown_thread_raises(saver):
    """AC-10: resume on a thread id that never ran raises LookupError."""
    tools, providers, b = _resume_inputs()
    with pytest.raises(LookupError):
        graph.resume("never-ran", "Hello.", tools, providers, context("never-ran"))
    assert b.record == []


def test_second_resume_raises(saver):
    """AC-10: a second resume on the thread of AC-9 raises LookupError."""
    pause("t1")
    tools, providers, b = _resume_inputs()
    graph.resume("t1", "Hi, this is Ana.", tools, providers, context("t1"))
    with pytest.raises(LookupError):
        graph.resume("t1", "Hi again.", tools, providers, context("t1"))
    assert b.record == []


def test_two_threads_resume_independently(saver):
    """AC-11: two paused threads resume independently, each with its own reply."""
    first, _ = pause("t1", result="Handoff #1 created. A person from the support team will reply here, in this chat.")
    second, _ = pause("t2", result="Handoff #2 created. A person from the support team will reply here, in this chat.")
    assert first.stop_reason == "awaiting_person"
    assert second.stop_reason == "awaiting_person"

    tools, providers, b = _resume_inputs()
    two = graph.resume("t2", "Reply for two.", tools, providers, context("t2"))
    assert two.answer == "Reply for two."
    assert two.steps == second.steps + [PERSON_STEP]

    one = graph.resume("t1", "Reply for one.", tools, providers, context("t1"))
    assert one.answer == "Reply for one."
    assert one.stop_reason == "person_replied"
    assert one.steps == first.steps + [PERSON_STEP]
    assert b.record == []


# --- AC-12: the router ------------------------------------------------------------------------


def test_router_routes_paused_run_to_agent(saver, monkeypatch):
    """AC-12: a graph run that stops with "awaiting_person" routes to "agent" with the tool's result."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    b = Builder()
    tools = [b.pause_tool()]
    providers = [b.provider([calls(handoff_call()), text("Anything else?")])]
    route = router_module.route_message(
        "I want to talk to a person.", tools, providers, context("t1"), Limits()
    )
    assert route.result.stop_reason == "awaiting_person"
    assert route.kind == "agent"
    assert route.answer == PAUSE_RESULT


# --- AC-13: the chat route sets the thread id ------------------------------------------------


class _StopAfterRouting(Exception):
    pass


@pytest.fixture
def chat_contexts(monkeypatch):
    """Record the AgentContext /api/chat passes to route_message, without a model or a database."""
    captured: list[AgentContext] = []

    def recorder(query, tools, providers, ctx, *args, **kwargs):
        captured.append(ctx)
        return router_module.Route("rag", "", AgentResult("", "terminal_tool", [], 0.0))

    def stop(*args, **kwargs):
        raise _StopAfterRouting()

    monkeypatch.setattr("app.api.routes_chat.route_message", recorder)
    monkeypatch.setattr("app.api.routes_chat.standalone_question", lambda question, previous: question)
    # The RAG path after routing would search Postgres and call a model: stop it there.
    monkeypatch.setattr("app.api.routes_chat.search", stop)
    monkeypatch.setattr("app.api.routes_chat.stream_answer", stop)
    monkeypatch.setattr("app.api.routes_chat.write_trace", lambda *args, **kwargs: None)

    def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=5, email=USER_EMAIL)
    yield captured
    app.dependency_overrides.clear()


def _post_chat():
    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.post("/api/chat", json={"question": "I want to talk to a person."})
        r.read()


def test_chat_sets_thread_id_with_langgraph(monkeypatch, chat_contexts):
    """AC-13: with agent_engine "langgraph" each request gets its own 32-character hex thread_id."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    _post_chat()
    _post_chat()
    assert len(chat_contexts) == 2
    for ctx in chat_contexts:
        assert ctx.user_id == 5
        assert ctx.last_user_message == "I want to talk to a person."
        assert isinstance(ctx.thread_id, str)
        assert re.fullmatch(r"[0-9a-f]{32}", ctx.thread_id)
    assert chat_contexts[0].thread_id != chat_contexts[1].thread_id


def test_chat_has_no_thread_id_with_loop(monkeypatch, chat_contexts):
    """AC-13: with agent_engine "loop" the context's thread_id is None."""
    set_setting(monkeypatch, "agent_engine", "loop")
    _post_chat()
    assert len(chat_contexts) == 1
    assert chat_contexts[0].user_id == 5
    assert chat_contexts[0].thread_id is None


# --- AC-14 to AC-18: the API ------------------------------------------------------------------


def sign_in(user):
    app.dependency_overrides[get_current_user] = lambda: user


def client():
    return TestClient(app)


BASE_TIME = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return BASE_TIME + timedelta(minutes=minutes)


def add(db, *rows):
    with db.setup() as session:
        session.add_all(rows)
        session.commit()


def handoff(handoff_id: int, user, status=OPEN, minutes=0) -> Handoff:
    return Handoff(
        id=handoff_id,
        user_id=user.id,
        reason=f"Reason {handoff_id}.",
        last_message=f"Message {handoff_id}.",
        status=status,
        created_at=at(minutes),
    )


def wait(handoff_id: int, reply=None, replied_minutes=None) -> HandoffWait:
    return HandoffWait(
        handoff_id=handoff_id,
        thread_id=f"thread-{handoff_id}",
        reply=reply,
        replied_at=at(replied_minutes) if replied_minutes is not None else None,
    )


def get_wait(db, handoff_id: int) -> HandoffWait | None:
    with db.setup() as session:
        return session.get(HandoffWait, handoff_id)


def get_handoff(db, handoff_id: int) -> Handoff | None:
    with db.setup() as session:
        return session.get(Handoff, handoff_id)


@pytest.fixture
def resume_calls(monkeypatch):
    """Replace graph.resume with a recorder, and the tools and providers with offline stand-ins."""
    recorded: list = []
    behavior = SimpleNamespace(raises=None)

    def recorder(thread_id, reply, tools, providers, ctx):
        recorded.append(SimpleNamespace(thread_id=thread_id, reply=reply, context=ctx))
        if behavior.raises is not None:
            raise behavior.raises
        return AgentResult(
            answer=reply, stop_reason="person_replied", steps=[PERSON_STEP], cost_usd=0.0
        )

    monkeypatch.setattr(graph, "resume", recorder)
    for target in ("app.agent.router", "app.api.routes_admin"):
        monkeypatch.setattr(f"{target}.build_tools", lambda *a, **k: [], raising=False)
        monkeypatch.setattr(f"{target}.default_providers", lambda *a, **k: [], raising=False)
    return SimpleNamespace(calls=recorded, behavior=behavior)


def test_replies_lists_own_replies_newest_first(db):
    """AC-14: only the signed-in user's replied hand-offs, newest reply first, with three keys."""
    add(
        db,
        handoff(1, db.worker, status=CLOSED, minutes=1),
        handoff(2, db.worker, status=CLOSED, minutes=2),
        handoff(3, db.worker, minutes=3),
        handoff(4, db.worker, minutes=4),
        handoff(5, db.other, status=CLOSED, minutes=5),
    )
    add(
        db,
        # Hand-off 1 was created first but replied last.
        wait(1, reply="Reply one.", replied_minutes=30),
        wait(2, reply="Reply two.", replied_minutes=20),
        wait(3),  # waiting, no reply
        wait(5, reply="Someone else's reply.", replied_minutes=40),
    )
    sign_in(db.worker)
    r = client().get("/api/handoffs/replies")
    assert r.status_code == 200
    items = r.json()
    assert [item["handoff_id"] for item in items] == [1, 2]
    for item in items:
        assert set(item) == REPLY_KEYS
        datetime.fromisoformat(item["replied_at"])
    assert [item["reply"] for item in items] == ["Reply one.", "Reply two."]
    assert [as_utc(item["replied_at"]) for item in items] == [at(30), at(20)]


def as_utc(value: str) -> datetime:
    """An ISO 8601 time as aware UTC; a time without offset is read as UTC (SQLite drops it)."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def test_replies_needs_token(db):
    """AC-14: without a token, GET /api/handoffs/replies answers 401."""
    r = client().get("/api/handoffs/replies")
    assert r.status_code == 401


def test_waiting_lists_open_unreplied_waits(db):
    """AC-15: open hand-offs with a wait row and no reply, newest first, with the list keys."""
    add(
        db,
        handoff(1, db.worker, minutes=1),
        handoff(2, db.other, minutes=2),
        handoff(3, db.worker, status=CLOSED, minutes=3),
        handoff(4, db.worker, minutes=4),
        handoff(5, db.worker, minutes=5),
    )
    add(
        db,
        wait(1),
        wait(2),
        wait(3),  # closed
        # 4 has no wait row
        wait(5, reply="Already answered.", replied_minutes=10),
    )
    sign_in(db.admin)
    r = client().get("/api/admin/handoffs/waiting")
    assert r.status_code == 200
    items = r.json()
    assert [item["id"] for item in items] == [2, 1]
    for item in items:
        assert set(item) == HANDOFF_KEYS
        assert item["status"] == OPEN
    assert items[0]["user_email"] == OTHER_EMAIL
    assert items[1]["user_email"] == USER_EMAIL
    assert items[1]["reason"] == "Reason 1."
    assert items[1]["last_message"] == "Message 1."


def test_waiting_forbidden_for_non_admin(db):
    """AC-15: a non-admin gets 403 on GET /api/admin/handoffs/waiting."""
    sign_in(db.worker)
    r = client().get("/api/admin/handoffs/waiting")
    assert r.status_code == 403


def test_reply_resumes_and_closes(db, resume_calls, monkeypatch):
    """AC-16: the reply resumes the run once with the stripped text, stores it and closes the
    hand-off; the user then sees it in GET /api/handoffs/replies."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    add(db, handoff(1, db.worker, minutes=1))
    add(db, wait(1))
    before = datetime.now(timezone.utc)

    sign_in(db.admin)
    r = client().post("/api/admin/handoffs/1/reply", json={"text": "  Hi, this is Ana.  "})
    assert r.status_code == 200
    item = r.json()
    assert set(item) == HANDOFF_KEYS
    assert item["id"] == 1
    assert item["status"] == CLOSED
    assert item["user_email"] == USER_EMAIL

    assert len(resume_calls.calls) == 1
    call = resume_calls.calls[0]
    assert call.thread_id == "thread-1"
    assert call.reply == "Hi, this is Ana."
    assert call.context.user_id == db.worker.id

    stored = get_wait(db, 1)
    assert stored.reply == "Hi, this is Ana."
    assert stored.replied_at is not None
    replied_at = stored.replied_at
    if replied_at.tzinfo is None:  # SQLite drops the offset; the value is UTC
        replied_at = replied_at.replace(tzinfo=timezone.utc)
    assert before - timedelta(seconds=5) <= replied_at <= datetime.now(timezone.utc) + timedelta(seconds=5)
    assert get_handoff(db, 1).status == CLOSED

    sign_in(db.worker)
    r = client().get("/api/handoffs/replies")
    assert r.status_code == 200
    replies = r.json()
    assert [reply["handoff_id"] for reply in replies] == [1]
    assert replies[0]["reply"] == "Hi, this is Ana."


def _assert_nothing_stored(db, resume_calls, handoff_id: int, status: str, reply=None):
    assert resume_calls.calls == []
    stored = get_wait(db, handoff_id)
    if stored is not None:
        assert stored.reply == reply
    found = get_handoff(db, handoff_id)
    if found is not None:
        assert found.status == status


def test_reply_unknown_handoff_404(db, resume_calls, monkeypatch):
    """AC-17: 404 for an unknown hand-off; resume is not called."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    sign_in(db.admin)
    r = client().post("/api/admin/handoffs/99/reply", json={"text": "Hello."})
    assert r.status_code == 404
    assert resume_calls.calls == []
    assert all_rows(db, HandoffWait) == []


def test_reply_conflicts_409(db, resume_calls, monkeypatch):
    """AC-17: 409 with agent_engine "loop", without a wait row, already replied, and closed;
    each 409's detail says which; nothing is resumed or stored."""
    add(
        db,
        handoff(1, db.worker, minutes=1),  # open, waiting: 409 only because of the engine
        handoff(2, db.worker, minutes=2),  # no wait row
        handoff(3, db.worker, minutes=3),  # already replied
        handoff(4, db.worker, status=CLOSED, minutes=4),  # closed
    )
    add(db, wait(1), wait(3, reply="Earlier reply.", replied_minutes=10), wait(4))
    sign_in(db.admin)
    details = []

    set_setting(monkeypatch, "agent_engine", "loop")
    r = client().post("/api/admin/handoffs/1/reply", json={"text": "Hello."})
    assert r.status_code == 409
    details.append(r.json()["detail"])
    _assert_nothing_stored(db, resume_calls, 1, OPEN)

    set_setting(monkeypatch, "agent_engine", "langgraph")
    r = client().post("/api/admin/handoffs/2/reply", json={"text": "Hello."})
    assert r.status_code == 409
    details.append(r.json()["detail"])
    _assert_nothing_stored(db, resume_calls, 2, OPEN)
    assert get_wait(db, 2) is None

    r = client().post("/api/admin/handoffs/3/reply", json={"text": "Hello."})
    assert r.status_code == 409
    details.append(r.json()["detail"])
    _assert_nothing_stored(db, resume_calls, 3, OPEN, reply="Earlier reply.")

    r = client().post("/api/admin/handoffs/4/reply", json={"text": "Hello."})
    assert r.status_code == 409
    details.append(r.json()["detail"])
    _assert_nothing_stored(db, resume_calls, 4, CLOSED)
    assert get_wait(db, 4).replied_at is None

    for detail in details:
        assert isinstance(detail, str) and detail.strip()
    assert len(set(details)) == 4, f"the 409 details do not say which case: {details}"


@pytest.mark.parametrize("text_value", ["", "   ", "x" * 2001], ids=["empty", "whitespace", "2001_chars"])
def test_reply_invalid_text_422(db, resume_calls, monkeypatch, text_value):
    """AC-17: 422 for an empty or whitespace-only text and for 2,001 characters."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    add(db, handoff(1, db.worker, minutes=1))
    add(db, wait(1))
    sign_in(db.admin)
    r = client().post("/api/admin/handoffs/1/reply", json={"text": text_value})
    assert r.status_code == 422
    _assert_nothing_stored(db, resume_calls, 1, OPEN)


def test_reply_accepts_2000_characters(db, resume_calls, monkeypatch):
    """AC-17 (boundary): 2,000 characters after stripping are accepted."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    add(db, handoff(1, db.worker, minutes=1))
    add(db, wait(1))
    sign_in(db.admin)
    r = client().post("/api/admin/handoffs/1/reply", json={"text": " " + "x" * 2000 + " "})
    assert r.status_code == 200
    assert resume_calls.calls[0].reply == "x" * 2000


def test_reply_forbidden_for_non_admin(db, resume_calls, monkeypatch):
    """AC-17: a non-admin gets 403; nothing is resumed or stored."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    add(db, handoff(1, db.worker, minutes=1))
    add(db, wait(1))
    sign_in(db.worker)
    r = client().post("/api/admin/handoffs/1/reply", json={"text": "Hello."})
    assert r.status_code == 403
    _assert_nothing_stored(db, resume_calls, 1, OPEN)


def test_reply_when_resume_finds_no_run(db, resume_calls, monkeypatch):
    """AC-18: when resume raises LookupError, 409; the wait has no reply and the hand-off stays open."""
    set_setting(monkeypatch, "agent_engine", "langgraph")
    resume_calls.behavior.raises = LookupError("no paused run")
    add(db, handoff(1, db.worker, minutes=1))
    add(db, wait(1))
    sign_in(db.admin)
    r = client().post("/api/admin/handoffs/1/reply", json={"text": "Hello."})
    assert r.status_code == 409
    assert len(resume_calls.calls) == 1
    stored = get_wait(db, 1)
    assert stored.reply is None
    assert stored.replied_at is None
    assert get_handoff(db, 1).status == OPEN
