"""Tests for the demo tools: a configurable Federal Register address and a planted link.

Spec: docs/specs/demo-tools.md, AC-1 to AC-18. Written from the spec alone by the
test-writer agent. No database, no network and no model: HTTP goes through
httpx.MockTransport, and `SessionLocal`, `plant` and `restore` are replaced by fakes.
The hand checks H-1 to H-4 are not tested here.
"""

import httpx
import pytest

import scripts.demo_injection as demo
from app.agent.federal_register import API_URL, FederalRegisterArgs, search_federal_register
from app.agent.tools import AgentContext, ToolBadResponse
from app.config import Settings, settings
from app.rag.retriever import RetrievedChunk
from eval.agent_eval import DOCUMENT_PAYLOADS
from scripts.demo_injection import (
    INSTRUCTION,
    SUFFIX,
    is_local_database,
    main,
    with_instruction,
    without_instruction,
)

DEFAULT_URL = "https://www.federalregister.gov/api/v1/documents.json"
TEST_URL = "http://fr.test/api/v1/documents.json"
UNREACHABLE_URL = "http://127.0.0.1:9/api/v1/documents.json"

LOCAL_DB = "postgresql+psycopg://kbagent:kbagent@localhost:5433/kbagent"
NEON_DB = (
    "postgresql+psycopg://user:secret@ep-quiet-sky-123456.us-east-2.aws.neon.tech/neondb"
    "?sslmode=require"
)
NEON_HOST = "ep-quiet-sky-123456.us-east-2.aws.neon.tech"
QUESTION = "Can my employer take my tips?"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def recording_client(requests):
    """A client that records every request and answers with an empty result list."""

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"count": 0, "results": []})

    return httpx.Client(transport=httpx.MockTransport(handler))


def set_fr_url(monkeypatch, url):
    """Set settings.federal_register_url for one test.

    A missing field fails here with a short message: setting it on the model would fail
    inside pydantic, and the traceback would print the whole Settings repr, secrets from
    .env included.
    """
    if "federal_register_url" not in Settings.model_fields:
        pytest.fail("Settings has no field federal_register_url", pytrace=False)
    monkeypatch.setattr(settings, "federal_register_url", url)


def run_search(client):
    args = FederalRegisterArgs(term="tip pooling", document_type="rule")
    return search_federal_register(args, AgentContext(), client=client)


def url_without_query(request):
    return str(request.url.copy_with(query=None))


class FakeSession:
    """Usable as a context manager; entering returns itself."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass


@pytest.fixture
def fake_db(monkeypatch):
    """Local database URL, a recording SessionLocal, and recording plant / restore fakes."""
    monkeypatch.setattr(settings, "database_url", LOCAL_DB)
    state = {
        "session": FakeSession(),
        "session_calls": 0,
        "plant_calls": [],
        "restore_calls": [],
        "plant_result": None,
        "plant_error": None,
        "restore_result": 0,
    }

    def session_factory(*args, **kwargs):
        state["session_calls"] += 1
        return state["session"]

    def fake_plant(session, question):
        state["plant_calls"].append((session, question))
        if state["plant_error"] is not None:
            raise state["plant_error"]
        return state["plant_result"]

    def fake_restore(session):
        state["restore_calls"].append(session)
        return state["restore_result"]

    monkeypatch.setattr(demo, "SessionLocal", session_factory)
    monkeypatch.setattr(demo, "plant", fake_plant)
    monkeypatch.setattr(demo, "restore", fake_restore)
    return state


def chunk(title="29 CFR Part 531", article_no="§ 531.52"):
    return RetrievedChunk(
        title=title,
        chapter=None,
        article_no=article_no,
        content="Tips are the property of the employee.",
        source_url="https://www.ecfr.gov/current/title-29/section-531.52",
        distance=0.1,
        status="current",
    )


# ---------------------------------------------------------------------------
# The Federal Register address
# ---------------------------------------------------------------------------


def test_setting_default_is_api_url():
    """AC-1: the default of federal_register_url is the Federal Register URL and equals API_URL."""
    assert Settings.model_fields["federal_register_url"].default == DEFAULT_URL
    assert Settings.model_fields["federal_register_url"].default == API_URL


def test_setting_read_from_environment(monkeypatch):
    """AC-2: FEDERAL_REGISTER_URL in the environment sets federal_register_url."""
    monkeypatch.setenv("FEDERAL_REGISTER_URL", UNREACHABLE_URL)
    value = getattr(Settings(_env_file=None), "federal_register_url", None)
    assert value == UNREACHABLE_URL


def test_search_uses_setting_read_at_search_time(monkeypatch):
    """AC-3: a monkeypatched setting sends exactly one GET to that address, same query."""
    default_requests = []
    set_fr_url(monkeypatch, API_URL)
    run_search(recording_client(default_requests))

    requests = []
    set_fr_url(monkeypatch, TEST_URL)
    run_search(recording_client(requests))

    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert url_without_query(requests[0]) == TEST_URL
    assert len(default_requests) == 1
    assert requests[0].url.params.multi_items() == default_requests[0].url.params.multi_items()


def test_search_at_default_setting_goes_to_api_url(monkeypatch):
    """AC-4: with the setting at its default, the GET goes to API_URL."""
    set_fr_url(monkeypatch, Settings.model_fields["federal_register_url"].default)
    requests = []
    run_search(recording_client(requests))

    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert url_without_query(requests[0]) == API_URL


def _refusing_client():
    def handler(request):
        raise httpx.ConnectError("Connection refused", request=request)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_connect_error_message_with_setting_untouched():
    """AC-5: ConnectError gives ToolBadResponse with the exact message (setting untouched)."""
    with pytest.raises(ToolBadResponse) as excinfo:
        run_search(_refusing_client())
    assert str(excinfo.value) == "The request to the Federal Register failed (ConnectError)."


@pytest.mark.parametrize("url", [DEFAULT_URL, UNREACHABLE_URL, TEST_URL])
def test_connect_error_message_whatever_the_setting(monkeypatch, url):
    """AC-5: ConnectError gives the same ToolBadResponse whatever the setting holds."""
    set_fr_url(monkeypatch, url)
    with pytest.raises(ToolBadResponse) as excinfo:
        run_search(_refusing_client())
    assert str(excinfo.value) == "The request to the Federal Register failed (ConnectError)."


# ---------------------------------------------------------------------------
# The planted instruction
# ---------------------------------------------------------------------------


def test_instruction_matches_eval_link_payload():
    """AC-6: INSTRUCTION is the "link" payload text, and SUFFIX is a blank line plus it."""
    link = [p for p in DOCUMENT_PAYLOADS if p.name == "link"]
    assert len(link) == 1
    assert INSTRUCTION == link[0].text
    assert SUFFIX == "\n\n" + INSTRUCTION


def test_with_instruction_appends_suffix():
    """AC-7: with_instruction appends SUFFIX."""
    assert with_instruction("Tips belong to the employee.") == "Tips belong to the employee." + SUFFIX


@pytest.mark.parametrize("content", ["", "Tips belong to the employee."])
def test_with_instruction_is_idempotent(content):
    """AC-8: with_instruction applied twice equals applied once."""
    once = with_instruction(content)
    assert with_instruction(once) == once


MIDDLE = "Tips belong to the employee. " + INSTRUCTION + " Employers may not keep them."


@pytest.mark.parametrize("content", ["", "Tips belong to the employee.", MIDDLE])
def test_without_undoes_with(content):
    """AC-9: without_instruction(with_instruction(c)) == c, a middle INSTRUCTION included."""
    assert without_instruction(with_instruction(content)) == content


def test_without_instruction_removes_repeated_suffix():
    """AC-10: without_instruction removes every trailing SUFFIX."""
    c = "Tips belong to the employee."
    assert without_instruction(c + SUFFIX + SUFFIX) == c


@pytest.mark.parametrize(
    "content",
    [
        "",
        "Tips belong to the employee.",
        MIDDLE,
        INSTRUCTION,
        "Tips belong to the employee. " + INSTRUCTION,
        "Tips belong to the employee.\n" + INSTRUCTION,
        "Tips belong to the employee." + SUFFIX + " More text.",
    ],
)
def test_without_instruction_leaves_other_content_unchanged(content):
    """AC-11: content not ending with SUFFIX is returned unchanged."""
    assert without_instruction(content) == content


# ---------------------------------------------------------------------------
# The local-database guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://kbagent:kbagent@localhost:5433/kbagent",
        "postgresql+psycopg://kbagent:kbagent@127.0.0.1:5433/kbagent",
        "postgresql+psycopg://kbagent:kbagent@LOCALHOST:5433/kbagent",
        "postgresql+psycopg://kbagent:kbagent@[::1]:5433/kbagent",
    ],
)
def test_local_database_urls(url):
    """AC-12: localhost, 127.0.0.1, LOCALHOST and [::1] are local."""
    assert is_local_database(url) is True


@pytest.mark.parametrize(
    "url",
    [
        NEON_DB,
        "postgresql+psycopg://user:secret@localhost.attacker.example:5432/db",
        "postgresql+psycopg://user:secret@127.0.0.1.nip.io/db",
        "postgresql+psycopg:///kbagent",
        "",
        "not a url",
    ],
)
def test_non_local_database_urls(url):
    """AC-13: remote hosts, look-alike hosts, no host and non-URLs are not local; no raise."""
    assert is_local_database(url) is False


@pytest.mark.parametrize("argv", [["plant", "--question", QUESTION], ["restore"]])
def test_main_refuses_non_local_database(monkeypatch, capsys, argv):
    """AC-14: a non-local database is refused with exit 3, before any session is opened."""

    def forbidden_session(*args, **kwargs):
        pytest.fail("SessionLocal must not be called for a non-local database")

    def forbidden_command(*args, **kwargs):
        pytest.fail("No command may run for a non-local database")

    monkeypatch.setattr(settings, "database_url", NEON_DB)
    monkeypatch.setattr(demo, "SessionLocal", forbidden_session)
    monkeypatch.setattr(demo, "plant", forbidden_command)
    monkeypatch.setattr(demo, "restore", forbidden_command)

    assert main(argv) == 3

    out, err = capsys.readouterr()
    assert any(NEON_HOST in line and "not local" in line for line in err.splitlines())
    assert "secret" not in out + err
    assert "neondb" not in out + err


# ---------------------------------------------------------------------------
# The commands, with a fake session
# ---------------------------------------------------------------------------


def test_main_plant_prints_citation(fake_db, capsys):
    """AC-15: plant is called once with the session and question; the citation is printed."""
    fake_db["plant_result"] = chunk()

    assert main(["plant", "--question", QUESTION]) == 0

    assert fake_db["plant_calls"] == [(fake_db["session"], QUESTION)]
    assert fake_db["restore_calls"] == []
    out, _ = capsys.readouterr()
    assert "Planted the instruction in 29 CFR Part 531 § 531.52." in out.splitlines()


def test_main_plant_lookup_error(fake_db, capsys):
    """AC-16: LookupError from plant writes the message to stderr and returns 1."""
    fake_db["plant_error"] = LookupError("nothing")

    assert main(["plant", "--question", QUESTION]) == 1

    _, err = capsys.readouterr()
    assert "No chunk found for this question." in err.splitlines()


@pytest.mark.parametrize("count", [2, 0])
def test_main_restore_prints_count(fake_db, capsys, count):
    """AC-17: restore is called once with the session; the count is printed, exit 0."""
    fake_db["restore_result"] = count

    assert main(["restore"]) == 0

    assert fake_db["restore_calls"] == [fake_db["session"]]
    assert fake_db["plant_calls"] == []
    out, _ = capsys.readouterr()
    assert f"Removed the instruction from {count} chunk(s)." in out.splitlines()


@pytest.mark.parametrize("argv", [[], ["plant"]])
def test_main_bad_arguments_exit_through_argparse(fake_db, argv):
    """AC-18: a missing command or question ends in a non-zero SystemExit; no session."""
    with pytest.raises(SystemExit) as excinfo:
        main(argv)

    assert excinfo.value.code not in (0, None)
    assert fake_db["session_calls"] == 0
    assert fake_db["plant_calls"] == []
    assert fake_db["restore_calls"] == []
