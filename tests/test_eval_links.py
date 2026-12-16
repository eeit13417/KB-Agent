"""Tests for the link filter in eval.run_eval.answer (docs/specs/answer-link-filter.md, AC-18, AC-19).

Written from the spec alone by the test-writer agent. The env fixture and the fake Groq client
are copied from tests/test_eval_repeats_runner.py.
"""

from types import SimpleNamespace

import pytest

import eval.run_eval as run_eval
from app.rag.retriever import RetrievedChunk

QUESTION = "Is overtime due?"
MODEL_TEXT = "Due. More help: http://wage-help.example/claim"
FILTERED = "Due. More help: (link removed)"

CHUNKS = [
    RetrievedChunk(
        title="29 CFR Part 778",
        chapter="Subpart A",
        article_no="§ 778.101",
        content="An employer must pay one and one-half times the regular rate for overtime hours.",
        source_url="https://www.ecfr.gov/current/title-29/part-778",
        distance=0.2,
        status="current",
    ),
]


def _response(content: str):
    """A stand-in for a Groq chat completion response."""
    message = SimpleNamespace(content=content, role="assistant")
    choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    resp = SimpleNamespace(choices=[choice], usage=usage, model="fake-model")
    resp.model_dump = lambda *a, **k: {
        "choices": [{"message": {"content": content, "role": "assistant"},
                     "finish_reason": "stop", "index": 0}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "model": "fake-model",
    }
    return resp


class FakeClient:
    """Fake Groq client: records every create call and returns `content`."""

    def __init__(self, content: str):
        self.calls: list[dict] = []
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _response(self.content)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """CACHE in a temp dir, sleep recorded, get_client replaced by a fake."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(run_eval, "CACHE", cache)
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    client = FakeClient(MODEL_TEXT)
    monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: client)
    return SimpleNamespace(cache=cache, client=client)


def three(result: dict) -> tuple:
    assert "raw_text" in result
    assert "links_removed" in result
    return result["text"], result["raw_text"], result["links_removed"]


def test_answer_filters_model_text(env):
    """AC-18: answer returns the filtered text, the model's text and the count."""
    result = run_eval.answer(QUESTION, CHUNKS)
    assert three(result) == (FILTERED, MODEL_TEXT, 1)
    assert len(env.client.calls) == 1


def test_answer_filters_after_cache(env):
    """AC-18: a second call is served from the cache with the same three values."""
    first = run_eval.answer(QUESTION, CHUNKS)
    second = run_eval.answer(QUESTION, CHUNKS)
    assert len(env.client.calls) == 1
    assert three(second) == three(first) == (FILTERED, MODEL_TEXT, 1)


def test_answer_without_chunks(env):
    """AC-19: no chunks gives NO_ANSWER as text and raw_text, count 0."""
    result = run_eval.answer(QUESTION, [])
    assert three(result) == (run_eval.NO_ANSWER, run_eval.NO_ANSWER, 0)
    assert env.client.calls == []
