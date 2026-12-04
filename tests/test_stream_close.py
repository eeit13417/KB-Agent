"""Tests for closing the /chat stream's generator when the response ends.

Spec: docs/specs/stream-close.md
"""

import gc
import json
import threading
import time
from types import SimpleNamespace

import anyio
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from app.api.streaming import ClosingStreamingResponse

TIMEOUT = 5


@pytest.fixture(autouse=True)
def _gc_off(monkeypatch):
    """Disable garbage collection so a generator can only be closed explicitly.

    Depends on monkeypatch so that this teardown runs before the patches are undone: any
    generator a failing test leaked is collected while the fakes are still in place.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    yield
    gc.collect()
    if was_enabled:
        gc.enable()


# ---------------------------------------------------------------------------
# Helpers for ClosingStreamingResponse
# ---------------------------------------------------------------------------


def recording_gen(events, values, *, delay=0.0, raise_after=None):
    """Record "start", each yielded value, "exit" and "finally" with their thread ids."""
    events.append(("start", threading.get_ident()))
    try:
        for value in values:
            if delay:
                time.sleep(delay)
            events.append((value, threading.get_ident()))
            yield value
        if raise_after is not None:
            raise raise_after
    except GeneratorExit:
        events.append(("exit", threading.get_ident()))
        raise
    finally:
        events.append(("finally", threading.get_ident()))


def names(events):
    return [name for name, _ in events]


def http_scope(spec_version):
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "root_path": "",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }


def body_messages(sent):
    return [m for m in sent if m["type"] == "http.response.body"]


def run_with_timeout(func):
    async def main():
        with anyio.fail_after(TIMEOUT):
            return await func()

    return anyio.run(main)


# ---------------------------------------------------------------------------
# ClosingStreamingResponse
# ---------------------------------------------------------------------------


def test_completed_stream_sends_everything_and_runs_finally_once():
    """AC-1: a completed stream sends all bodies and finishes the generator once."""
    events = []
    gen = recording_gen(events, ["a", "b"])
    sent = []
    snapshot = {}

    async def receive():
        await anyio.Event().wait()

    async def send(message):
        sent.append(message)

    async def call():
        response = ClosingStreamingResponse(gen, media_type="text/plain")
        await response(http_scope("2.4"), receive, send)
        snapshot["events"] = list(events)

    try:
        run_with_timeout(call)
    finally:
        gen.close()

    assert sent[0]["type"] == "http.response.start"
    bodies = body_messages(sent)
    assert [m["body"] for m in bodies] == [b"a", b"b", b""]
    assert [m.get("more_body", False) for m in bodies] == [True, True, False]
    recorded = names(snapshot["events"])
    assert recorded.count("finally") == 1
    assert "exit" not in recorded


def _run_spec_24_disconnect():
    events = []
    gen = recording_gen(events, [f"v{i}" for i in range(100)])
    result = {}

    async def receive():
        await anyio.Event().wait()

    body_count = 0

    async def send(message):
        nonlocal body_count
        if message["type"] == "http.response.body":
            body_count += 1
            if body_count == 2:
                raise OSError("connection reset")

    async def call():
        result["loop_thread"] = threading.get_ident()
        response = ClosingStreamingResponse(gen, media_type="text/plain")
        try:
            await response(http_scope("2.4"), receive, send)
        except BaseException as exc:  # noqa: BLE001 - recorded and checked by the test
            result["raised"] = exc
        result["events"] = list(events)

    try:
        run_with_timeout(call)
    finally:
        gen.close()
    return result


def test_spec_24_send_oserror_raises_client_disconnect_and_closes_generator():
    """AC-2: an OSError from send becomes ClientDisconnect after the generator is closed."""
    result = _run_spec_24_disconnect()

    assert isinstance(result.get("raised"), ClientDisconnect)
    recorded = names(result["events"])
    assert recorded.count("exit") == 1
    assert recorded.count("finally") == 1
    assert recorded.index("exit") < recorded.index("finally")


def _run_spec_23_disconnect():
    events = []
    gen = recording_gen(events, [f"v{i}" for i in range(100)], delay=0.01)
    result = {}
    first_body_sent = None

    async def receive():
        await first_body_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first_body_sent.set()

    async def call():
        nonlocal first_body_sent
        first_body_sent = anyio.Event()
        result["loop_thread"] = threading.get_ident()
        response = ClosingStreamingResponse(gen, media_type="text/plain")
        try:
            await response(http_scope("2.3"), receive, send)
        except BaseException as exc:  # noqa: BLE001 - recorded and checked by the test
            result["raised"] = exc
        result["events"] = list(events)

    try:
        run_with_timeout(call)
    finally:
        gen.close()
    return result


def test_spec_23_disconnect_returns_and_closes_generator():
    """AC-3: a disconnect under spec 2.3 ends the call normally with the generator closed."""
    result = _run_spec_23_disconnect()

    assert "raised" not in result, f"__call__ raised {result.get('raised')!r}"
    recorded = names(result["events"])
    yielded = [n for n in recorded if n.startswith("v")]
    assert len(yielded) < 100
    assert "exit" in recorded
    assert "finally" in recorded


def test_finally_runs_off_the_event_loop_thread_spec_24():
    """AC-4: under spec 2.4 the generator's finally runs on a worker thread."""
    result = _run_spec_24_disconnect()

    finally_threads = [tid for name, tid in result["events"] if name == "finally"]
    assert finally_threads, "the generator's finally did not run before __call__ ended"
    assert finally_threads[0] != result["loop_thread"]


def test_finally_runs_off_the_event_loop_thread_spec_23():
    """AC-4: under spec 2.3 the generator's finally runs on a worker thread."""
    result = _run_spec_23_disconnect()

    finally_threads = [tid for name, tid in result["events"] if name == "finally"]
    assert finally_threads, "the generator's finally did not run before __call__ ended"
    assert finally_threads[0] != result["loop_thread"]


def test_generator_exception_is_reraised_unchanged():
    """AC-5: an exception from the generator propagates unwrapped, finally runs once."""
    events = []
    boom = RuntimeError("boom")
    gen = recording_gen(events, ["a"], raise_after=boom)
    result = {}

    async def receive():
        await anyio.Event().wait()

    async def send(message):
        pass

    async def call():
        response = ClosingStreamingResponse(gen, media_type="text/plain")
        try:
            await response(http_scope("2.4"), receive, send)
        except BaseException as exc:  # noqa: BLE001 - recorded and checked by the test
            result["raised"] = exc
        result["events"] = list(events)

    try:
        run_with_timeout(call)
    finally:
        gen.close()

    assert result.get("raised") is boom
    assert names(result["events"]).count("finally") == 1


# ---------------------------------------------------------------------------
# POST /api/chat
# ---------------------------------------------------------------------------


def _chunks():
    from app.rag.retriever import RetrievedChunk

    return [
        RetrievedChunk(
            "Overtime rule",
            "Chapter V",
            "541.600",
            "The salary level is set by rule.",
            "https://example.com/541.600",
            0.1,
            status="current",
        )
    ]


@pytest.fixture
def chat_app(monkeypatch):
    """The app with dependencies overridden and the chat collaborators faked."""
    from app.api import routes_chat
    from app.api.deps import get_current_user, get_db
    from app.config import settings
    from app.main import app

    monkeypatch.setattr(settings, "trace_file", "")
    monkeypatch.setattr(settings, "trace_questions", False)

    sentinel = object()

    def fake_db():
        yield sentinel

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=7, email="owner@example.com"
    )

    traces = []
    settled = []
    state = SimpleNamespace(traces=traces, settled=settled, token_count=3)

    def fake_stream_answer(question, chunks, stats=None):
        for i in range(state.token_count):
            yield f"tok{i} "

    monkeypatch.setattr(routes_chat, "search", lambda *a, **k: _chunks())
    monkeypatch.setattr(routes_chat, "stream_answer", fake_stream_answer)
    monkeypatch.setattr(routes_chat, "write_trace", lambda trace: traces.append(trace))
    monkeypatch.setattr(routes_chat, "admit", lambda session, user_id: 1)
    monkeypatch.setattr(
        routes_chat, "settle", lambda record_id, cost_usd: settled.append((record_id, cost_usd))
    )

    state.app = app
    try:
        yield state
    finally:
        app.dependency_overrides.clear()


def _sse_events(text):
    events = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


def test_chat_route_uses_closing_response_and_streams_as_before(chat_app, monkeypatch):
    """AC-6: /api/chat returns a ClosingStreamingResponse with the same events and one trace."""
    used = []
    original_call = ClosingStreamingResponse.__call__

    async def spy_call(self, scope, receive, send):
        used.append(type(self))
        return await original_call(self, scope, receive, send)

    monkeypatch.setattr(ClosingStreamingResponse, "__call__", spy_call)

    with TestClient(chat_app.app) as client:
        response = client.post(
            "/api/chat",
            json={"question": "What is the salary level?"},
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 200
    events = _sse_events(response.text)
    types = [e["type"] for e in events]
    assert types[0] == "citations"
    assert types[-1] == "done"
    assert types[1:-1] == ["token"] * chat_app.token_count
    assert "error" not in types
    assert len(chat_app.traces) == 1
    assert chat_app.traces[0].error is None
    assert used, "the /api/chat response was not a ClosingStreamingResponse"


def test_chat_disconnect_writes_trace_before_asgi_call_ends(chat_app):
    """AC-7: a 2.4 disconnect on /api/chat writes one 'client disconnected' trace in time."""
    chat_app.token_count = 100
    body = json.dumps({"question": "What is the salary level?"}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/chat",
        "raw_path": b"/api/chat",
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    result = {}

    async def call():
        disconnected = anyio.Event()
        request_sent = False
        body_count = 0

        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            # Spec 2.4: nothing should listen for disconnects; if something does, it only
            # hears one after the connection has actually failed.
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal body_count
            if message["type"] == "http.response.body":
                body_count += 1
                if body_count == 2:
                    disconnected.set()
                    raise OSError("connection reset")

        try:
            await chat_app.app(scope, receive, send)
        except Exception as exc:  # noqa: BLE001 - the AC allows the call to raise
            result["raised"] = exc
        result["traces"] = list(chat_app.traces)
        result["settled"] = list(chat_app.settled)
        result["body_count"] = body_count

    run_with_timeout(call)

    assert result["body_count"] >= 2, "the stream never reached its second body message"
    assert len(result["traces"]) == 1, (
        f"expected one trace by the end of the ASGI call, got {len(result['traces'])}"
    )
    assert result["traces"][0].error == "client disconnected"
    assert result["settled"] == []
