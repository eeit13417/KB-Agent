"""Tests for admin access and the admin routes (docs/specs/agent-actions.md, AC-8 to AC-14)."""

from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_current_user, get_db, is_admin
from app.config import settings
from app.main import app
from app.models import CLOSED, OPEN, Base, Handoff, Ticket, User

ADMIN_EMAIL = "boss@example.com"
USER_EMAIL = "worker@example.com"

HANDOFF_KEYS = {"id", "created_at", "user_email", "reason", "last_message", "status"}
TICKET_KEYS = {"id", "created_at", "user_email", "category", "summary", "status"}

ADMIN_ROUTES = [
    ("get", "/api/admin/handoffs"),
    ("post", "/api/admin/handoffs/1/close"),
    ("get", "/api/admin/tickets"),
    ("post", "/api/admin/tickets/1/close"),
]


@pytest.fixture
def db(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=[User.__table__, Ticket.__table__, Handoff.__table__])
    factory = sessionmaker(bind=engine)
    setup_factory = sessionmaker(bind=engine, expire_on_commit=False)

    with setup_factory() as session:
        admin = User(email=ADMIN_EMAIL, password_hash="x")
        worker = User(email=USER_EMAIL, password_hash="x")
        session.add_all([admin, worker])
        session.commit()

    def override_get_db():
        with factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "admin_emails", ADMIN_EMAIL)
    yield SimpleNamespace(
        engine=engine, factory=factory, setup=setup_factory, admin=admin, worker=worker
    )
    app.dependency_overrides.clear()
    engine.dispose()


def sign_in(user):
    app.dependency_overrides[get_current_user] = lambda: user


def client():
    return TestClient(app)


def add(db, *rows):
    with db.setup() as session:
        session.add_all(rows)
        session.commit()
    return rows


def ids(items):
    return [item["id"] for item in items]


# --- AC-8 ------------------------------------------------------------------------------------


def test_is_admin_matches_listed_emails(monkeypatch):
    """AC-8: entries are stripped and lower-cased, empty entries ignored; others are false."""
    monkeypatch.setattr(settings, "admin_emails", " Boss@Example.com, ,ops@example.com")
    assert is_admin("boss@example.com") is True
    assert is_admin("OPS@example.com ") is True
    assert is_admin("user@example.com") is False
    assert is_admin("") is False


def test_is_admin_with_no_admins(monkeypatch):
    """AC-8: with admin_emails empty, every address is false."""
    monkeypatch.setattr(settings, "admin_emails", "")
    assert is_admin("boss@example.com") is False
    assert is_admin("") is False


def test_is_admin_reads_settings_at_call_time(monkeypatch):
    """AC-8: settings are read at call time, so a later change takes effect."""
    monkeypatch.setattr(settings, "admin_emails", "")
    assert is_admin("boss@example.com") is False
    monkeypatch.setattr(settings, "admin_emails", "boss@example.com")
    assert is_admin("boss@example.com") is True


# --- AC-9 ------------------------------------------------------------------------------------


def test_me_for_admin(db):
    """AC-9: GET /api/me returns the admin's email and is_admin true."""
    sign_in(db.admin)
    r = client().get("/api/me")
    assert r.status_code == 200
    assert r.json() == {"email": ADMIN_EMAIL, "is_admin": True}


def test_me_for_non_admin(db):
    """AC-9: GET /api/me returns a non-admin's email and is_admin false."""
    sign_in(db.worker)
    r = client().get("/api/me")
    assert r.status_code == 200
    assert r.json() == {"email": USER_EMAIL, "is_admin": False}


# --- AC-10 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
def test_non_admin_gets_403(db, method, path):
    """AC-10: a signed-in non-admin gets 403 "Admin access required" on every /api/admin route."""
    add(
        db,
        Handoff(id=1, user_id=db.worker.id, reason="Wants a person.", last_message="Hi.", status=OPEN),
        Ticket(id=1, user_id=db.worker.id, category="wages", summary="Paid too little.", status=OPEN),
    )
    sign_in(db.worker)
    r = getattr(client(), method)(path)
    assert r.status_code == 403
    assert r.json() == {"detail": "Admin access required"}


@pytest.mark.parametrize("method,path", ADMIN_ROUTES + [("get", "/api/me")])
def test_no_token_gets_401(db, method, path):
    """AC-10: without a get_current_user override and no token, every route is 401."""
    r = getattr(client(), method)(path)
    assert r.status_code == 401


# --- AC-11 -----------------------------------------------------------------------------------


@pytest.fixture
def handoffs(db):
    add(
        db,
        Handoff(
            id=1,
            user_id=db.worker.id,
            reason="Closed long ago.",
            last_message="Old question.",
            status=CLOSED,
            created_at=datetime(2026, 12, 1, 9, 0, 0),
        ),
        Handoff(
            id=2,
            user_id=db.worker.id,
            reason="Wants a person.",
            last_message="Can I talk to someone?",
            status=OPEN,
            created_at=datetime(2026, 12, 2, 9, 0, 0),
        ),
        Handoff(
            id=3,
            user_id=db.worker.id,
            reason="Outside scope.",
            last_message="Help with my visa.",
            status=OPEN,
            created_at=datetime(2026, 12, 3, 9, 0, 0),
        ),
    )
    sign_in(db.admin)
    return db


def test_handoff_list_default_is_open_newest_first(handoffs):
    """AC-11: the default list holds the two open hand-offs, newest first, with the documented keys."""
    r = client().get("/api/admin/handoffs")
    assert r.status_code == 200
    items = r.json()
    assert ids(items) == [3, 2]
    for item in items:
        assert set(item.keys()) == HANDOFF_KEYS
        assert item["user_email"] == USER_EMAIL
        assert item["status"] == "open"
        assert isinstance(item["created_at"], str)
        datetime.fromisoformat(item["created_at"])
    assert items[0]["reason"] == "Outside scope."
    assert items[0]["last_message"] == "Help with my visa."
    assert items[1]["reason"] == "Wants a person."
    assert items[1]["last_message"] == "Can I talk to someone?"


def test_handoff_list_explicit_open(handoffs):
    """AC-11: status=open gives the same as the default."""
    r = client().get("/api/admin/handoffs", params={"status": "open"})
    assert r.status_code == 200
    assert ids(r.json()) == [3, 2]


def test_handoff_list_closed_and_all(handoffs):
    """AC-11: status=closed gives the closed one, status=all all three newest first."""
    r = client().get("/api/admin/handoffs", params={"status": "closed"})
    assert r.status_code == 200
    assert ids(r.json()) == [1]
    assert r.json()[0]["status"] == "closed"
    assert set(r.json()[0].keys()) == HANDOFF_KEYS

    r = client().get("/api/admin/handoffs", params={"status": "all"})
    assert r.status_code == 200
    assert ids(r.json()) == [3, 2, 1]


def test_handoff_list_bogus_status_is_422(handoffs):
    """AC-11: status=bogus is 422."""
    r = client().get("/api/admin/handoffs", params={"status": "bogus"})
    assert r.status_code == 422


def test_handoff_list_ties_broken_by_id_descending(db):
    """AC-11: "newest first" is created_at descending, then id descending."""
    same = datetime(2026, 12, 5, 12, 0, 0)
    add(
        db,
        Handoff(id=4, user_id=db.worker.id, reason="First.", last_message="a", status=OPEN, created_at=same),
        Handoff(id=5, user_id=db.worker.id, reason="Second.", last_message="b", status=OPEN, created_at=same),
        Handoff(
            id=6,
            user_id=db.worker.id,
            reason="Older.",
            last_message="c",
            status=OPEN,
            created_at=datetime(2026, 12, 4, 12, 0, 0),
        ),
    )
    sign_in(db.admin)
    r = client().get("/api/admin/handoffs")
    assert r.status_code == 200
    assert ids(r.json()) == [5, 4, 6]


# --- AC-12 -----------------------------------------------------------------------------------


@pytest.fixture
def tickets(db):
    add(
        db,
        Ticket(
            id=1,
            user_id=db.worker.id,
            category="leave",
            summary="Closed long ago, leave denied.",
            status=CLOSED,
            created_at=datetime(2026, 12, 1, 9, 0, 0),
        ),
        Ticket(
            id=2,
            user_id=db.worker.id,
            category="wages",
            summary="Paid below minimum wage.",
            status=OPEN,
            created_at=datetime(2026, 12, 2, 9, 0, 0),
        ),
        Ticket(
            id=3,
            user_id=db.worker.id,
            category="overtime",
            summary="Unpaid overtime for three months.",
            status=OPEN,
            created_at=datetime(2026, 12, 3, 9, 0, 0),
        ),
    )
    sign_in(db.admin)
    return db


def test_ticket_list_default_is_open_newest_first(tickets):
    """AC-12: the default ticket list holds the two open tickets, newest first, with the ticket keys."""
    r = client().get("/api/admin/tickets")
    assert r.status_code == 200
    items = r.json()
    assert ids(items) == [3, 2]
    for item in items:
        assert set(item.keys()) == TICKET_KEYS
        assert item["user_email"] == USER_EMAIL
        assert item["status"] == "open"
        assert isinstance(item["created_at"], str)
        datetime.fromisoformat(item["created_at"])
    assert items[0]["category"] == "overtime"
    assert items[0]["summary"] == "Unpaid overtime for three months."
    assert items[1]["category"] == "wages"
    assert items[1]["summary"] == "Paid below minimum wage."


def test_ticket_list_closed_and_all(tickets):
    """AC-12: status=closed gives the closed ticket, status=all all three newest first."""
    r = client().get("/api/admin/tickets", params={"status": "closed"})
    assert r.status_code == 200
    assert ids(r.json()) == [1]
    assert r.json()[0]["status"] == "closed"
    assert set(r.json()[0].keys()) == TICKET_KEYS

    r = client().get("/api/admin/tickets", params={"status": "all"})
    assert r.status_code == 200
    assert ids(r.json()) == [3, 2, 1]


def test_ticket_list_bogus_status_is_422(tickets):
    """AC-12: status=bogus is 422 for tickets too."""
    r = client().get("/api/admin/tickets", params={"status": "bogus"})
    assert r.status_code == 422


# --- AC-13 -----------------------------------------------------------------------------------


def test_close_handoff(handoffs):
    """AC-13: closing a hand-off returns it closed; it then appears only under status=closed."""
    c = client()
    r = c.post("/api/admin/handoffs/3/close")
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == HANDOFF_KEYS
    assert body["id"] == 3
    assert body["status"] == "closed"
    assert body["user_email"] == USER_EMAIL
    assert body["reason"] == "Outside scope."

    assert 3 not in ids(c.get("/api/admin/handoffs", params={"status": "open"}).json())
    assert 3 in ids(c.get("/api/admin/handoffs", params={"status": "closed"}).json())

    with handoffs.factory() as session:
        assert session.get(Handoff, 3).status == "closed"


def test_close_handoff_twice_is_unchanged(handoffs):
    """AC-13: closing a closed hand-off returns 200 with status closed."""
    c = client()
    assert c.post("/api/admin/handoffs/2/close").status_code == 200
    r = c.post("/api/admin/handoffs/2/close")
    assert r.status_code == 200
    assert r.json()["id"] == 2
    assert r.json()["status"] == "closed"


def test_close_unknown_handoff_is_404(handoffs):
    """AC-13: closing an unknown hand-off id is 404."""
    r = client().post("/api/admin/handoffs/999/close")
    assert r.status_code == 404


def test_close_ticket(tickets):
    """AC-13: closing a ticket returns it closed; it then appears only under status=closed."""
    c = client()
    r = c.post("/api/admin/tickets/3/close")
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == TICKET_KEYS
    assert body["id"] == 3
    assert body["status"] == "closed"
    assert body["user_email"] == USER_EMAIL
    assert body["category"] == "overtime"

    assert 3 not in ids(c.get("/api/admin/tickets", params={"status": "open"}).json())
    assert 3 in ids(c.get("/api/admin/tickets", params={"status": "closed"}).json())

    with tickets.factory() as session:
        assert session.get(Ticket, 3).status == "closed"


def test_close_ticket_twice_is_unchanged(tickets):
    """AC-13: closing a closed ticket returns 200 with status closed."""
    c = client()
    assert c.post("/api/admin/tickets/2/close").status_code == 200
    r = c.post("/api/admin/tickets/2/close")
    assert r.status_code == 200
    assert r.json()["id"] == 2
    assert r.json()["status"] == "closed"


def test_close_unknown_ticket_is_404(tickets):
    """AC-13: closing an unknown ticket id is 404."""
    r = client().post("/api/admin/tickets/999/close")
    assert r.status_code == 404


# --- AC-14 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("method,path", ADMIN_ROUTES + [("get", "/api/me")])
def test_routes_respond_through_test_client(db, method, path):
    """AC-14: every path responds through TestClient(app) (not 404 or 405)."""
    r = getattr(client(), method)(path)
    assert r.status_code not in (404, 405)
