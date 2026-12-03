"""Tests for docs/specs/current-rule-retrieval.md (HyDE passage and current-rule ranking helpers).

Written from the spec only. AC-9 (rank keeps its behavior) is covered by the existing,
unchanged tests of `rank`; the retriever and eval/run_eval.py are not unit-tested.
"""

import logging
import string
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import app.rag.hyde as hyde
from app.config import Settings, settings
from app.rag.hyde import HYDE_PROMPT, hypothetical_passage, passage_or_none
from app.rag.ranking import append_extra, is_proposed_rule, prefer_regulations


# --- fake client -----------------------------------------------------------------------


class _FakeCompletions:
    def __init__(self, content=None, error: Exception | None = None):
        self.content = content
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _install_fake(monkeypatch, content=None, error: Exception | None = None) -> _FakeCompletions:
    completions = _FakeCompletions(content=content, error=error)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(hyde, "get_client", lambda *args, **kwargs: client)
    return completions


# --- AC-1 ------------------------------------------------------------------------------


def test_hypothetical_passage_calls_create_once_with_spec_arguments(monkeypatch):
    """AC-1: one create call with the hyde model, the prompt, temperature 0, 250 tokens,
    reasoning_effort "none"; the content is returned stripped."""
    fake = _install_fake(monkeypatch, content="  An employer may take a tip credit.\n")

    result = hypothetical_passage("What is the tip credit?")

    assert result == "An employer may take a tip credit."
    assert len(fake.calls) == 1
    kwargs = fake.calls[0]
    assert kwargs["model"] == settings.hyde_model
    assert kwargs["temperature"] == 0
    assert kwargs["max_completion_tokens"] == 250
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["messages"] == [
        {"role": "user", "content": HYDE_PROMPT.format(question="What is the tip credit?")}
    ]


# --- AC-2 ------------------------------------------------------------------------------


def test_hypothetical_passage_returns_empty_string_for_none_content(monkeypatch):
    """AC-2: content None gives ""."""
    _install_fake(monkeypatch, content=None)

    assert hypothetical_passage("What is the tip credit?") == ""


def test_hypothetical_passage_raises_client_errors_unchanged(monkeypatch):
    """AC-2: an error from the client is raised unchanged."""
    error = RuntimeError("down")
    _install_fake(monkeypatch, error=error)

    with pytest.raises(RuntimeError, match="down") as excinfo:
        hypothetical_passage("What is the tip credit?")
    assert excinfo.value is error


# --- AC-3 ------------------------------------------------------------------------------


def test_passage_or_none_returns_stripped_passage(monkeypatch):
    """AC-3: the stripped passage is returned when the fake returns one."""
    _install_fake(monkeypatch, content="  An employer may take a tip credit.\n")

    assert passage_or_none("What is the tip credit?") == "An employer may take a tip credit."


def test_passage_or_none_returns_none_and_logs_warning_on_error(monkeypatch, caplog):
    """AC-3: on RuntimeError("down") it returns None without raising and logs a WARNING on
    the app.rag.hyde logger with the exception attached."""
    error = RuntimeError("down")
    _install_fake(monkeypatch, error=error)

    with caplog.at_level(logging.WARNING, logger="app.rag.hyde"):
        result = passage_or_none("What is the tip credit?")

    assert result is None
    records = [
        r
        for r in caplog.records
        if r.name == "app.rag.hyde" and r.levelno == logging.WARNING
    ]
    assert records, "expected a WARNING record from the app.rag.hyde logger"
    assert any(r.exc_info and r.exc_info[1] is error for r in records)


@pytest.mark.parametrize("content", ["", "   ", None])
def test_passage_or_none_returns_none_for_empty_content(monkeypatch, content):
    """AC-3: empty, whitespace-only or None content gives None."""
    _install_fake(monkeypatch, content=content)

    assert passage_or_none("What is the tip credit?") is None


# --- AC-4 ------------------------------------------------------------------------------


def test_hyde_prompt_has_exactly_one_question_field():
    """AC-4: HYDE_PROMPT contains exactly one {question} field and formats to end with
    "Question: Q?"."""
    fields = [name for _, name, _, _ in string.Formatter().parse(HYDE_PROMPT) if name is not None]
    assert fields == ["question"]
    assert HYDE_PROMPT.format(question="Q?").endswith("Question: Q?")


def test_hyde_setting_defaults():
    """AC-4: hyde_model defaults to "qwen/qwen3.8-27b" and hyde_extra to 0 (amendment 1).

    Checked on the declared field defaults so a local .env or environment variable cannot
    change the result."""
    assert Settings.model_fields["hyde_model"].default == "qwen/qwen3.8-27b"
    assert Settings.model_fields["hyde_extra"].default == 0


# --- AC-5 ------------------------------------------------------------------------------


def test_prefer_regulations_true_for_question_about_todays_rule():
    """AC-5: true for a question about today's rule."""
    assert prefer_regulations("What is the federal minimum wage?") is True


@pytest.mark.parametrize(
    "question",
    [
        "Was the joint employer standard rescinded?",  # about rulemaking
        "Under the 2004 regulations, what was the salary test?",  # about a past version
    ],
)
def test_prefer_regulations_false_for_rulemaking_or_history(question):
    """AC-5: false for questions about rulemaking or a past version."""
    assert prefer_regulations(question) is False


# --- AC-6 ------------------------------------------------------------------------------


def test_is_proposed_rule_true_for_proposed_rule_title():
    """AC-6: true for a proposed Federal Register document."""
    assert is_proposed_rule("FR Doc. 2015-15464 (Proposed rule, 2015-07-06)") is True


@pytest.mark.parametrize(
    "title",
    [
        "FR Doc. 2019-20353 (Final rule, 2019-09-27)",
        "29 CFR Part 541",
        "29 CFR Part 541 (1997 edition)",
        "Pub. L. 101-157, Fair Labor Standards Amendments of 1989 (103 Stat. 938)",
    ],
)
def test_is_proposed_rule_false_for_other_titles(title):
    """AC-6: false for final rules, CFR parts, past editions and enacted laws."""
    assert is_proposed_rule(title) is False


# --- AC-7 / AC-8 -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Chunk:
    key: str
    distance: float = 0.0
    status: str = "current"


A, B, C, D, E = (_Chunk(k) for k in "ABCDE")


def _same_objects(result, expected) -> bool:
    return len(result) == len(expected) and all(r is e for r, e in zip(result, expected))


@pytest.mark.parametrize(
    ("base", "extra", "n", "expected"),
    [
        ([A, B], [B, C, D, E], 2, [A, B, C, D]),
        ([A, B], [B, C, D, E], 0, [A, B]),
        ([A], [B], 5, [A, B]),
        ([A], [C, C, D], 2, [A, C, D]),
        ([], [A, B], 1, [A]),
    ],
    ids=["skips-duplicate", "n-zero", "extra-runs-out", "duplicate-in-extra", "empty-base"],
)
def test_append_extra_cases(base, extra, n, expected):
    """AC-7: base in order, then the first n extras not already in the result."""
    result = append_extra(base, extra, n)

    assert isinstance(result, list)
    assert result == expected
    assert _same_objects(result, expected)


def test_append_extra_does_not_modify_inputs_and_returns_input_objects():
    """AC-8: inputs unchanged, every returned item is one of the input objects."""
    base = [A, B]
    extra = [B, C, D, E]
    base_before = list(base)
    extra_before = list(extra)

    result = append_extra(base, extra, 2)

    assert base == base_before and all(x is y for x, y in zip(base, base_before))
    assert extra == extra_before and all(x is y for x, y in zip(extra, extra_before))
    assert result is not base
    inputs = base + extra
    assert all(any(item is obj for obj in inputs) for item in result)


def test_append_extra_compares_by_equality_not_identity():
    """AC-8: an equal but distinct extra is treated as already present."""
    x1 = _Chunk("X")
    x2 = _Chunk("X")
    assert x1 == x2 and x1 is not x2

    result = append_extra([x1], [x2, C], 1)

    assert result == [x1, C]
    assert result[0] is x1
    assert result[1] is C
