"""Tests for app.rag.condense (docs/specs/multi-turn.md, AC-1 to AC-6)."""

import logging
import string
from types import SimpleNamespace

import pytest

import app.rag.condense as condense
from app.config import Settings, settings
from app.rag.condense import (
    MAX_QUESTION_CHARS,
    REWRITE_PROMPT,
    rewrite_question,
    standalone_question,
)

PREVIOUS = "What does the learned professional exemption require?"
QUESTION = "Does that cover nurses?"
REWRITE = "Does the learned professional exemption cover nurses?"


class FakeClient:
    """Stands in for get_client(): records create(**kwargs), returns content or raises."""

    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient(content=REWRITE)
    monkeypatch.setattr(condense, "get_client", lambda: client)
    monkeypatch.setattr(settings, "history_turns", 3)
    return client


def conversation_in_prompt(call: dict) -> str:
    """Recover the conversation from the prompt sent in one recorded call."""
    content = call["messages"][0]["content"]
    head, _, rest = REWRITE_PROMPT.partition("{conversation}")
    tail = rest.partition("{question}")[0]
    assert content.startswith(head)
    return content[len(head):].split(tail, 1)[0]


# --- AC-1 -------------------------------------------------------------------


def test_rewrite_question_call_arguments(fake):
    """AC-1: one create call with the model, temperature, token limit, effort and prompt."""
    fake.content = "  Does the learned professional exemption cover nurses?\n"
    rewrite_question(QUESTION, [PREVIOUS])
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["model"] == settings.rewrite_model
    assert call["temperature"] == 0
    assert call["max_completion_tokens"] == 200
    assert call["reasoning_effort"] == "none"
    assert call["messages"] == [
        {
            "role": "user",
            "content": REWRITE_PROMPT.format(conversation=f"User: {PREVIOUS}", question=QUESTION),
        }
    ]


def test_rewrite_question_returns_stripped_content(fake):
    """AC-1: surrounding whitespace is removed from the returned rewrite."""
    fake.content = "  Does the learned professional exemption cover nurses?\n"
    assert rewrite_question(QUESTION, [PREVIOUS]) == REWRITE


# --- AC-2 -------------------------------------------------------------------


def test_conversation_keeps_last_three(fake):
    """AC-2: history_turns 3 keeps the last three previous questions, oldest first."""
    rewrite_question("And?", ["Q1", "Q2", "Q3", "Q4", "Q5"])
    assert len(fake.calls) == 1
    assert conversation_in_prompt(fake.calls[0]) == "User: Q3\nUser: Q4\nUser: Q5"
    assert fake.calls[0]["messages"][0]["content"] == REWRITE_PROMPT.format(
        conversation="User: Q3\nUser: Q4\nUser: Q5", question="And?"
    )


def test_conversation_keeps_last_one(fake, monkeypatch):
    """AC-2: history_turns 1 keeps only the last previous question."""
    monkeypatch.setattr(settings, "history_turns", 1)
    rewrite_question("And?", ["Q1", "Q2", "Q3", "Q4", "Q5"])
    assert len(fake.calls) == 1
    assert fake.calls[0]["messages"][0]["content"] == REWRITE_PROMPT.format(
        conversation="User: Q5", question="And?"
    )


# --- AC-3 -------------------------------------------------------------------


def test_rewrite_question_none_content(fake):
    """AC-3: content None -> empty string."""
    fake.content = None
    assert rewrite_question(QUESTION, [PREVIOUS]) == ""


def test_rewrite_question_raises_client_error(fake):
    """AC-3: an error from the client is raised unchanged."""
    error = RuntimeError("down")
    fake.error = error
    with pytest.raises(RuntimeError, match="down") as info:
        rewrite_question(QUESTION, [PREVIOUS])
    assert info.value is error


# --- AC-4 -------------------------------------------------------------------


def test_standalone_without_previous_skips_client(fake):
    """AC-4: no previous questions -> the question unchanged, client never called."""
    assert standalone_question("What is FMLA leave?", []) == "What is FMLA leave?"
    assert fake.calls == []


# --- AC-5 -------------------------------------------------------------------


def test_standalone_returns_stripped_rewrite(fake):
    """AC-5: with a previous question, the stripped rewrite is returned."""
    fake.content = "  Does the learned professional exemption cover nurses?\n"
    assert standalone_question(QUESTION, [PREVIOUS]) == REWRITE
    assert len(fake.calls) == 1


def test_standalone_falls_back_on_error_and_logs(fake, caplog):
    """AC-5: client error -> question unchanged, no raise, WARNING with exc_info on the logger."""
    error = RuntimeError("down")
    fake.error = error
    with caplog.at_level(logging.WARNING, logger="app.rag.condense"):
        result = standalone_question(QUESTION, [PREVIOUS])
    assert result == QUESTION
    records = [
        r
        for r in caplog.records
        if r.name == "app.rag.condense" and r.levelno == logging.WARNING
    ]
    assert records, "expected a WARNING record from app.rag.condense"
    assert any(r.exc_info and r.exc_info[1] is error for r in records)


@pytest.mark.parametrize(
    "content",
    ["", "   ", None, "x" * 501],
    ids=["empty", "whitespace", "none", "501-chars"],
)
def test_standalone_falls_back_on_unusable_rewrite(fake, content):
    """AC-5: empty, whitespace-only, None or over-500-character rewrite -> question unchanged."""
    fake.content = content
    assert standalone_question(QUESTION, [PREVIOUS]) == QUESTION
    assert len(fake.calls) == 1


def test_standalone_accepts_500_character_rewrite(fake):
    """AC-5: a rewrite of exactly 500 characters is returned."""
    rewrite = "y" * 500
    fake.content = rewrite
    assert standalone_question(QUESTION, [PREVIOUS]) == rewrite


# --- AC-6 -------------------------------------------------------------------


def test_rewrite_prompt_fields():
    """AC-6: exactly one {conversation} and one {question} field, ending with the question."""
    fields = [name for _, name, _, _ in string.Formatter().parse(REWRITE_PROMPT) if name is not None]
    assert sorted(fields) == ["conversation", "question"]
    assert REWRITE_PROMPT.format(conversation="User: A", question="B?").endswith("Last question: B?")


def test_max_question_chars():
    """AC-6: MAX_QUESTION_CHARS is 500."""
    assert MAX_QUESTION_CHARS == 500


def test_setting_defaults():
    """AC-6: rewrite_model defaults to qwen/qwen3.8-27b and history_turns to 3."""
    assert Settings.model_fields["rewrite_model"].default == "qwen/qwen3.8-27b"
    assert Settings.model_fields["history_turns"].default == 3
