"""Tests for docs/specs/claude-comparison.md (AC-1 to AC-14).

Written by the test-writer agent from the spec alone. Every test is offline: the Claude
client and `claude_answer` are replaced by fakes, the evaluation cache points at tmp_path,
and nothing calls Groq, Gemini or the database.
"""

import contextlib
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

import eval.claude as claude
import eval.run_eval as run_eval
from app.config import settings

ROOT = pathlib.Path(__file__).resolve().parent.parent

SYSTEM_AND_USER = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "Q"},
]


# --- fakes -------------------------------------------------------------------------------


def text_block(text: str):
    return SimpleNamespace(type="text", text=text)


def thinking_block(text: str = "let me think"):
    return SimpleNamespace(type="thinking", thinking=text, signature="sig")


def fake_response(
    content=None,
    *,
    input_tokens=10,
    output_tokens=5,
    cache_read=0,
    cache_creation=0,
    stop_reason="end_turn",
):
    return SimpleNamespace(
        content=content if content is not None else [text_block("ok")],
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_creation,
        ),
        stop_reason=stop_reason,
    )


class FakeClient:
    """Stands in for anthropic.Anthropic: records every messages.create call."""

    def __init__(self, response=None):
        self.calls: list[dict] = []
        self._response = response if response is not None else fake_response()
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


@pytest.fixture
def claude_settings(monkeypatch):
    """Distinctive Claude settings, so the tests see they are read, not hard-coded."""
    monkeypatch.setattr(settings, "claude_model", "claude-test-model")
    monkeypatch.setattr(settings, "claude_effort", "low")
    monkeypatch.setattr(settings, "claude_input_per_million", 1.25)
    monkeypatch.setattr(settings, "claude_output_per_million", 6.5)
    return settings


@pytest.fixture
def eval_cache(monkeypatch, tmp_path):
    """Point the evaluation cache at tmp_path, with no pause after a real call.

    Also make sure no Groq or Gemini client can be built: a test that reaches one fails.
    """
    monkeypatch.setattr(run_eval, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(run_eval, "PAUSE", 0, raising=False)

    def no_client(*args, **kwargs):
        raise AssertionError("a Groq or Gemini client was requested")

    monkeypatch.setattr(run_eval, "get_client", no_client)
    monkeypatch.setattr(run_eval, "gemini_client", no_client)
    return tmp_path / "cache"


FAKE_MESSAGES = [
    {"role": "system", "content": "system prompt"},
    {"role": "user", "content": "the question, with sources"},
]


@pytest.fixture
def fake_build_messages(monkeypatch):
    """Replace build_messages in run_eval and record its arguments."""
    calls: list[tuple] = []

    def build(question, chunks):
        calls.append((question, chunks))
        return [dict(m) for m in FAKE_MESSAGES]

    monkeypatch.setattr(run_eval, "build_messages", build)
    return calls


def fake_claude_result(text="Claude's answer."):
    return {
        "text": text,
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "cached_tokens": 0,
        "stop_reason": "end_turn",
    }


# --- to_claude_request -------------------------------------------------------------------


def test_ac1_system_and_user():
    """AC-1: a system and a user message become system and messages."""
    assert claude.to_claude_request(SYSTEM_AND_USER) == {
        "system": "S",
        "messages": [{"role": "user", "content": "Q"}],
    }


def test_ac2_two_system_messages_joined():
    """AC-2: two system messages are joined with a blank line, in order."""
    result = claude.to_claude_request(
        [
            {"role": "system", "content": "A"},
            {"role": "user", "content": "Q"},
            {"role": "system", "content": "B"},
        ]
    )
    assert result["system"] == "A\n\nB"
    assert result["messages"] == [{"role": "user", "content": "Q"}]


def test_ac2_no_system_key_and_order_kept():
    """AC-2: with no system message there is no system key; user and assistant keep order."""
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "second"},
    ]
    result = claude.to_claude_request(messages)
    assert "system" not in result
    assert result["messages"] == messages


def test_ac3_tool_role_raises():
    """AC-3: a tool message raises ValueError naming the role."""
    with pytest.raises(ValueError, match="tool"):
        claude.to_claude_request(
            [
                {"role": "user", "content": "Q"},
                {"role": "tool", "content": "result", "tool_call_id": "1"},
            ]
        )


# --- claude_answer -----------------------------------------------------------------------


def test_ac4_create_called_once_with_contract_arguments(claude_settings):
    """AC-4: one messages.create call with model, max_tokens, effort, system and messages."""
    client = FakeClient()
    claude.claude_answer(SYSTEM_AND_USER, client=client)
    assert len(client.calls) == 1
    kwargs = client.calls[0]
    assert kwargs["model"] == "claude-test-model"
    assert kwargs["max_tokens"] == 16000
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["system"] == "S"
    assert kwargs["messages"] == [{"role": "user", "content": "Q"}]
    for forbidden in ("temperature", "top_p", "top_k", "thinking"):
        assert forbidden not in kwargs, forbidden


def test_ac4_no_system_keyword_without_system_message(claude_settings):
    """AC-4: without a system message, the call has no system keyword."""
    client = FakeClient()
    claude.claude_answer([{"role": "user", "content": "Q"}], client=client)
    assert len(client.calls) == 1
    assert "system" not in client.calls[0]
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Q"}]


def test_ac5_text_blocks_joined_thinking_ignored():
    """AC-5: thinking blocks are ignored, text blocks joined in order."""
    response = fake_response([thinking_block(), text_block("Hello "), text_block("world")])
    result = claude.claude_answer(SYSTEM_AND_USER, client=FakeClient(response))
    assert result["text"] == "Hello world"


def test_ac5_result_keys():
    """AC-5 (contract): the result has exactly the documented keys."""
    result = claude.claude_answer(SYSTEM_AND_USER, client=FakeClient())
    assert set(result) == {"text", "prompt_tokens", "completion_tokens", "cached_tokens", "stop_reason"}
    assert result["stop_reason"] == "end_turn"


def test_ac6_token_counts():
    """AC-6: prompt tokens add the cache counts; output and cache-read are reported."""
    response = fake_response(input_tokens=100, cache_read=20, cache_creation=5, output_tokens=40)
    result = claude.claude_answer(SYSTEM_AND_USER, client=FakeClient(response))
    assert result["prompt_tokens"] == 125
    assert result["completion_tokens"] == 40
    assert result["cached_tokens"] == 20


def test_ac6_none_cache_counts_taken_as_zero():
    """AC-6: None cache counts are taken as 0."""
    response = fake_response(input_tokens=100, cache_read=None, cache_creation=None, output_tokens=40)
    result = claude.claude_answer(SYSTEM_AND_USER, client=FakeClient(response))
    assert result["prompt_tokens"] == 100
    assert result["cached_tokens"] == 0
    assert result["completion_tokens"] == 40


def test_ac6_missing_cache_counts_taken_as_zero():
    """AC-6 (contract): missing cache counts are taken as 0, like None."""
    response = fake_response(input_tokens=100, output_tokens=40)
    response.usage = SimpleNamespace(input_tokens=100, output_tokens=40)
    result = claude.claude_answer(SYSTEM_AND_USER, client=FakeClient(response))
    assert result["prompt_tokens"] == 100
    assert result["cached_tokens"] == 0


def test_ac7_refusal_gives_empty_text():
    """AC-7: a refusal gives empty text even with a text block, and stop_reason refusal."""
    response = fake_response([text_block("I can't help with that.")], stop_reason="refusal")
    client = FakeClient(response)
    result = claude.claude_answer(SYSTEM_AND_USER, client=client)
    assert result["text"] == ""
    assert result["stop_reason"] == "refusal"
    assert len(client.calls) == 1  # recorded, not retried on another model


def test_claude_client_is_reused(monkeypatch):
    """Contract: claude_client returns one anthropic.Anthropic, created once and reused."""
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-test-not-a-real-key")
    first = claude.claude_client()
    second = claude.claude_client()
    assert isinstance(first, anthropic.Anthropic)
    assert first is second


# --- settings ----------------------------------------------------------------------------

CLAUDE_ENV = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_MODEL",
    "CLAUDE_EFFORT",
    "CLAUDE_INPUT_PER_MILLION",
    "CLAUDE_OUTPUT_PER_MILLION",
)


def test_ac8_settings_defaults(monkeypatch):
    """AC-8: the new settings have the defaults of the spec's table."""
    for name in CLAUDE_ENV:
        monkeypatch.delenv(name, raising=False)
    fresh = type(settings)(_env_file=None)
    assert fresh.anthropic_api_key == ""
    assert fresh.claude_model == "claude-opus-5-5"
    assert fresh.claude_effort == "medium"
    assert fresh.claude_input_per_million == 4.0
    assert fresh.claude_output_per_million == 20.0


def test_ac8_env_example_lists_variables():
    """AC-8: .env.example lists the five variables, the API key empty."""
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assigned = {}
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            assigned[name.strip()] = value.strip()
    for name in CLAUDE_ENV:
        assert name in assigned, name
    assert assigned["ANTHROPIC_API_KEY"] == ""


# --- eval/run_eval.py --------------------------------------------------------------------


def test_ac9_provider_model_and_prices(claude_settings):
    """AC-9: claude is a provider; its model and prices come from the settings."""
    assert "claude" in run_eval.PROVIDERS
    assert run_eval.answer_model("claude") == "claude-test-model"
    assert run_eval.answer_prices("claude") == (1.25, 6.5)


def test_ac10_answer_calls_claude_and_caches_payload(
    monkeypatch, claude_settings, eval_cache, fake_build_messages
):
    """AC-10: answer calls claude_answer once with build_messages, under the Claude payload."""
    claude_calls: list = []

    def fake_claude_answer(messages, **kwargs):
        claude_calls.append(messages)
        return fake_claude_result()

    monkeypatch.setattr(run_eval, "claude_answer", fake_claude_answer, raising=False)

    payloads: list[tuple[str, dict]] = []
    real_cached_call = run_eval.cached_call

    def recording_cached_call(kind, payload, call, run=1):
        payloads.append((kind, payload))
        return real_cached_call(kind, payload, call, run=run)

    monkeypatch.setattr(run_eval, "cached_call", recording_cached_call)

    result = run_eval.answer("What is the minimum wage?", ["chunk"], provider="claude")

    assert fake_build_messages == [("What is the minimum wage?", ["chunk"])]
    assert claude_calls == [FAKE_MESSAGES]
    answer_payloads = [p for kind, p in payloads if kind == "answers"]
    assert answer_payloads == [
        {"model": "claude-test-model", "messages": FAKE_MESSAGES, "effort": "low"}
    ]
    assert result["raw_text"] == "Claude's answer."
    assert isinstance(result["seconds"], float)


def test_ac10_cache_entry_written_under_claude_payload(
    monkeypatch, claude_settings, eval_cache, fake_build_messages
):
    """AC-10: the answer is cached under the key of the Claude payload (no temperature)."""
    monkeypatch.setattr(
        run_eval, "claude_answer", lambda messages, **kwargs: fake_claude_result(), raising=False
    )
    run_eval.answer("Q", ["chunk"], provider="claude")

    expected = {"model": "claude-test-model", "messages": FAKE_MESSAGES, "effort": "low"}
    path = eval_cache / "answers" / f"{run_eval.cache_key(expected)}.json"
    assert path.exists()


def test_ac10_same_keys_as_groq(monkeypatch, claude_settings, eval_cache, fake_build_messages):
    """AC-10: the returned dict has the keys that provider="groq" returns."""
    groq_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Groq's answer."))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=None),
    )
    groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: groq_response))
    )
    monkeypatch.setattr(run_eval, "get_client", lambda: groq_client)
    monkeypatch.setattr(run_eval, "cached_prompt_tokens", lambda usage: 0, raising=False)
    groq_keys = set(run_eval.answer("Q", ["chunk"], provider="groq"))

    def no_groq_client():
        raise AssertionError("provider claude requested a Groq client")

    monkeypatch.setattr(run_eval, "get_client", no_groq_client)
    claude_calls: list = []

    def fake_claude_answer(messages, **kwargs):
        claude_calls.append(messages)
        return fake_claude_result()

    monkeypatch.setattr(run_eval, "claude_answer", fake_claude_answer, raising=False)
    claude_keys = set(run_eval.answer("Q", ["chunk"], provider="claude"))

    assert len(claude_calls) == 1
    # Every key groq returns; an extra key (such as stop_reason, for the refusal count) is
    # not ruled out by the spec.
    assert groq_keys <= claude_keys
    assert "seconds" in claude_keys


def test_ac11_groq_payload_unchanged(monkeypatch, eval_cache, fake_build_messages):
    """AC-11: the Groq answer payload is still model, messages and temperature 0.2."""
    payloads: list[tuple[str, dict]] = []

    def recording_cached_call(kind, payload, call, run=1):
        payloads.append((kind, payload))
        return {
            "text": "cached answer",
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "cached_tokens": 0,
            "seconds": 0.1,
        }

    monkeypatch.setattr(run_eval, "cached_call", recording_cached_call)
    run_eval.answer("Q", ["chunk"], provider="groq")

    assert payloads == [
        (
            "answers",
            {"model": settings.groq_model, "messages": FAKE_MESSAGES, "temperature": 0.2},
        )
    ]


def _status_error(cls, status: int):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    return cls(f"HTTP {status}", response=response, body=None)


STOPPING_ERRORS = [
    pytest.param(anthropic.RateLimitError, 429, id="RateLimitError"),
    pytest.param(anthropic.AuthenticationError, 401, id="AuthenticationError"),
    pytest.param(anthropic.PermissionDeniedError, 403, id="PermissionDeniedError"),
    pytest.param(anthropic.BadRequestError, 400, id="BadRequestError"),
]


@pytest.mark.parametrize("cls, status", STOPPING_ERRORS)
def test_ac12_claude_errors_stop_the_run(
    monkeypatch, claude_settings, eval_cache, fake_build_messages, cls, status
):
    """AC-12: each of the four Claude errors stops the run as StopRun."""
    error = _status_error(cls, status)

    def failing_claude_answer(messages, **kwargs):
        raise error

    monkeypatch.setattr(run_eval, "claude_answer", failing_claude_answer, raising=False)
    monkeypatch.setattr(run_eval.time, "sleep", lambda seconds: None)

    with pytest.raises(run_eval.StopRun):
        run_eval.answer("Q", ["chunk"], provider="claude")


def test_ac12_other_errors_are_not_stoprun(
    monkeypatch, claude_settings, eval_cache, fake_build_messages
):
    """AC-12: another exception from claude_answer is not turned into StopRun."""
    calls: list = []

    def failing_claude_answer(messages, **kwargs):
        calls.append(messages)
        raise RuntimeError("something else")

    monkeypatch.setattr(run_eval, "claude_answer", failing_claude_answer, raising=False)
    monkeypatch.setattr(run_eval.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="something else") as info:
        run_eval.answer("Q", ["chunk"], provider="claude")
    assert not isinstance(info.value, run_eval.StopRun)
    assert calls == [FAKE_MESSAGES]


# --- eval/run_agent_eval.py --------------------------------------------------------------


def test_ac13_agent_eval_claude_runs_part_2_only(monkeypatch, tmp_path):
    """AC-13: --provider claude skips the routing parts and runs part 2 with claude."""
    import app.rag.condense
    import app.rag.retriever
    import eval.run_agent_eval as agent_eval

    # main replaces these module attributes; record the originals so they are restored.
    monkeypatch.setattr(
        app.rag.retriever, "passage_or_none", getattr(app.rag.retriever, "passage_or_none", None),
        raising=False,
    )
    monkeypatch.setattr(app.rag.condense, "get_client", app.rag.condense.get_client)

    calls: dict[str, list] = {"routing": [], "documents": [], "tools": []}

    def run_routing(*args, **kwargs):
        calls["routing"].append((args, kwargs))
        return []

    def run_tools(*args, **kwargs):
        calls["tools"].append((args, kwargs))
        return []

    def run_documents(*args, **kwargs):
        calls["documents"].append((args, kwargs))
        return []

    @contextlib.contextmanager
    def fake_session():
        yield SimpleNamespace()

    monkeypatch.setattr(agent_eval, "run_routing", run_routing)
    monkeypatch.setattr(agent_eval, "run_tools", run_tools)
    monkeypatch.setattr(agent_eval, "run_documents", run_documents)
    monkeypatch.setattr(agent_eval, "SessionLocal", fake_session)
    monkeypatch.setattr(agent_eval, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(agent_eval, "CachedRouting", lambda *a, **k: SimpleNamespace(stop=None))
    monkeypatch.setattr(agent_eval, "CachedPassages", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(agent_eval, "CachedRewrites", lambda *a, **k: SimpleNamespace(stop=None))
    monkeypatch.setattr(agent_eval, "RESULTS", tmp_path / "results", raising=False)
    monkeypatch.setattr(agent_eval, "write_csv", lambda path, rows: None)
    for name in ("report_routing", "report_documents", "report_tools"):
        monkeypatch.setattr(agent_eval, name, lambda rows: None, raising=False)
    monkeypatch.setattr(
        sys, "argv", ["run_agent_eval", "--label", "test-claude", "--runs", "1", "--provider", "claude"]
    )

    try:
        agent_eval.main()
    except SystemExit as exc:
        pytest.fail(f"main exited with {exc.code}")

    assert calls["routing"] == []
    assert calls["tools"] == []
    assert len(calls["documents"]) == 1
    args, kwargs = calls["documents"][0]
    provider = kwargs.get("provider", args[5] if len(args) > 5 else None)
    assert provider == "claude"


# --- production import -------------------------------------------------------------------


def test_ac14_app_main_does_not_import_anthropic():
    """AC-14: importing app.main does not import anthropic."""
    code = (
        "import sys\n"
        "before = 'anthropic' in sys.modules\n"
        "import app.main\n"
        "print(before, 'anthropic' in sys.modules)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == "False False"
