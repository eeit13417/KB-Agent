"""Tests for the repeated-run changes to eval/run_eval.py.

Spec: docs/specs/eval-repeats.md (AC-1 to AC-8). Written from the spec alone.
"""

import csv
import hashlib
import json
from types import SimpleNamespace

import groq
import httpx
import pytest

import eval.run_eval as run_eval
from eval.metrics import summarize


# ---------------------------------------------------------------- helpers


def _key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def _bad_request() -> groq.BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
    return groq.BadRequestError("bad request", response=response, body=None)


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
    """Fake Groq client: records the keyword arguments of every create call.

    `script` is a list of items consumed one per call: an Exception is raised, a str is
    returned as the message content. When the list is exhausted, `default` is used.
    """

    def __init__(self, script=None, default="fake answer"):
        self.calls: list[dict] = []
        self.script = list(script or [])
        self.default = default
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, BaseException):
            raise item
        return _response(item)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """CACHE in a temp dir, sleep recorded, get_client replaced by a fake."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(run_eval, "CACHE", cache)
    sleeps: list[float] = []
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: sleeps.append(s))
    client = FakeClient()
    monkeypatch.setattr(run_eval, "get_client", lambda *a, **k: client)
    return SimpleNamespace(cache=cache, sleeps=sleeps, client=client, monkeypatch=monkeypatch)


class CallRecorder:
    def __init__(self, result):
        self.result = result
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return dict(self.result)


PAYLOAD = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.2}

JUDGE_ROW = {
    "question": "What is the minimum wage?",
    "previous_question": "",
    "expected_behavior": "answer",
    "expected_answer": "$7.25 per hour.",
}


# ---------------------------------------------------------------- AC-1


def test_parse_args_defaults():
    """AC-1: defaults are runs 1, pause 1, quick False."""
    args = run_eval.parse_args(["--label", "x"])
    assert args.label == "x"
    assert args.runs == 1
    assert args.pause == 1
    assert args.quick is False


def test_parse_args_all_options():
    """AC-1: --runs, --pause and --quick are parsed with their types."""
    args = run_eval.parse_args(["--label", "x", "--runs", "3", "--pause", "0.5", "--quick"])
    assert args.runs == 3
    assert isinstance(args.runs, int)
    assert args.pause == 0.5
    assert args.quick is True


@pytest.mark.parametrize(
    "argv",
    [
        ["--label", "x", "--runs", "0"],
        ["--label", "x", "--pause", "-1"],
        [],
        ["--runs", "2"],
    ],
    ids=["runs-0", "pause-negative", "no-args", "missing-label"],
)
def test_parse_args_errors(argv):
    """AC-1: --runs 0, --pause -1 and a missing --label raise SystemExit."""
    with pytest.raises(SystemExit):
        run_eval.parse_args(argv)


# ---------------------------------------------------------------- AC-2


def test_cached_call_run1_uses_existing_key(env):
    """AC-2: run 1 (default or explicit) reads today's cache key, no call, no sleep."""
    answers = env.cache / "answers"
    answers.mkdir()
    (answers / f"{_key(PAYLOAD)}.json").write_text(json.dumps({"text": "cached"}), encoding="utf-8")
    call = CallRecorder({"text": "fresh"})

    assert run_eval.cached_call("answers", PAYLOAD, call) == {"text": "cached"}
    assert run_eval.cached_call("answers", PAYLOAD, call, run=1) == {"text": "cached"}
    assert call.count == 0
    assert env.sleeps == []


# ---------------------------------------------------------------- AC-3


def test_cached_call_later_runs_use_own_keys(env):
    """AC-3: run 2 and run 3 each get their own cache entry, distinct from run 1's."""
    env.monkeypatch.setattr(run_eval, "PAUSE", 0.5)
    answers = env.cache / "answers"
    answers.mkdir()
    run1_file = answers / f"{_key(PAYLOAD)}.json"
    run1_file.write_text(json.dumps({"text": "cached"}), encoding="utf-8")
    call = CallRecorder({"text": "fresh"})

    result = run_eval.cached_call("answers", PAYLOAD, call, run=2)
    assert result == {"text": "fresh"}
    assert call.count == 1
    new_files = [p for p in answers.iterdir() if p.is_file() and p != run1_file]
    assert len(new_files) == 1
    assert env.sleeps == [0.5]
    assert json.loads(run1_file.read_text(encoding="utf-8")) == {"text": "cached"}

    again = run_eval.cached_call("answers", PAYLOAD, call, run=2)
    assert again == {"text": "fresh"}
    assert call.count == 1
    assert env.sleeps == [0.5]

    run_eval.cached_call("answers", PAYLOAD, call, run=3)
    assert call.count == 2
    files_after = [p for p in answers.iterdir() if p.is_file()]
    assert len(files_after) == 3


# ---------------------------------------------------------------- AC-4


def test_cached_call_sleeps_pause_only_after_real_call(env):
    """AC-4: with PAUSE 0.25 a real call sleeps once for 0.25; a cache hit does not sleep."""
    env.monkeypatch.setattr(run_eval, "PAUSE", 0.25)
    call = CallRecorder({"text": "fresh"})
    payload = {"model": "m", "messages": [{"role": "user", "content": "pause"}]}

    run_eval.cached_call("answers", payload, call)
    assert call.count == 1
    assert env.sleeps == [0.25]

    # The same holds for a later run: one real call, one sleep of PAUSE; then a hit.
    run_eval.cached_call("answers", payload, call, run=2)
    assert call.count == 2
    assert env.sleeps == [0.25, 0.25]
    run_eval.cached_call("answers", payload, call, run=2)
    assert call.count == 2
    assert env.sleeps == [0.25, 0.25]

    # Run 1 again: a cache hit, so no call and no sleep.
    run_eval.cached_call("answers", payload, call)
    assert call.count == 2
    assert env.sleeps == [0.25, 0.25]


def test_pause_default_is_one():
    """AC-4 (contract): PAUSE defaults to 1, no longer 15."""
    assert run_eval.PAUSE == 1


# ---------------------------------------------------------------- AC-5


def test_answer_run_changes_cache_not_payload(env):
    """AC-5: answer with run=2 and run 1 send the same model/messages/temperature, once each."""
    env.monkeypatch.setattr(run_eval, "PAUSE", 0)
    chunks = [SimpleNamespace(citation="29 CFR Part 541 | § 541.600", content="Salary level text.")]

    first = run_eval.answer("Q?", chunks, run=2)
    second = run_eval.answer("Q?", chunks)
    assert isinstance(first, dict)
    assert isinstance(second, dict)
    calls = env.client.calls
    assert len(calls) == 2
    for field in ("model", "messages", "temperature"):
        assert field in calls[0]
        assert calls[0][field] == calls[1][field]

    run_eval.answer("Q?", chunks, run=2)
    run_eval.answer("Q?", chunks)
    run_eval.answer("Q?", chunks, run=1)
    assert len(env.client.calls) == 2


# ---------------------------------------------------------------- AC-6


def test_judge_gives_up_after_three_bad_requests(env):
    """AC-6: three BadRequestErrors give verdict None with a reason, no cache file; later retry works."""
    env.monkeypatch.setattr(run_eval, "PAUSE", 0)
    env.client.script = [_bad_request() for _ in range(10)]

    result = run_eval.judge(JUDGE_ROW, "answer")
    assert isinstance(result, dict)
    assert result["verdict"] is None
    assert isinstance(result["reason"], str) and result["reason"].strip()
    assert len(env.client.calls) == 3
    judge_dir = env.cache / "judge"
    assert not judge_dir.exists() or not any(p.is_file() for p in judge_dir.rglob("*"))

    env.client.script = []
    env.client.default = json.dumps({"verdict": "correct", "reason": "ok"})
    result = run_eval.judge(JUDGE_ROW, "answer")
    assert len(env.client.calls) == 4
    assert result["verdict"] == "correct"


# ---------------------------------------------------------------- AC-7


def test_judge_retries_once_then_caches(env):
    """AC-7: one BadRequestError then a valid verdict: returned after 2 calls, cached."""
    env.monkeypatch.setattr(run_eval, "PAUSE", 0)
    env.client.script = [_bad_request(), json.dumps({"verdict": "partial", "reason": "half"})]

    result = run_eval.judge(JUDGE_ROW, "answer")
    assert result["verdict"] == "partial"
    assert len(env.client.calls) == 2
    judge_dir = env.cache / "judge"
    assert judge_dir.exists()
    assert any(p.is_file() for p in judge_dir.rglob("*"))


# ---------------------------------------------------------------- AC-8


def _rows():
    # Run 1: both correct. Run 2: q1 correct, q2 incorrect. All 4 rows: accuracy 0.75.
    # context_hit is not in the spec's field list; the current report reads it, so it is
    # supplied here to let the test reach the behavior AC-8 specifies.
    base = {"type": "current", "expected_behavior": "answer", "recall_hit": True,
            "context_hit": True, "latency_s": 1.0, "cost_usd": 0.001}
    return [
        {"id": "q1", "run": 1, "verdict": "correct", **base},
        {"id": "q2", "run": 1, "verdict": "correct", **base},
        {"id": "q1", "run": 2, "verdict": "correct", **base},
        {"id": "q2", "run": 2, "verdict": "incorrect", **base},
    ]


def _report(tmp_path, monkeypatch, *, label, quick, runs, rows, sub="results"):
    results_dir = tmp_path / sub
    results_dir.mkdir()
    rounds = results_dir / "rounds.md"
    rounds.write_text("# Rounds\n", encoding="utf-8")
    monkeypatch.setattr(run_eval, "RESULTS", results_dir)
    monkeypatch.setattr(run_eval, "ROUNDS", rounds)
    args = SimpleNamespace(label=label, quick=quick, runs=runs, pause=1)
    run_eval.report(args, rows)
    appended = rounds.read_text(encoding="utf-8")[len("# Rounds\n"):]
    return results_dir, appended


def test_report_two_runs(tmp_path, monkeypatch):
    """AC-8: the CSV holds all 4 rows with run; rounds.md gets 'r9 (2 runs)' and the mean accuracy; runs 1 gives 'r9' alone."""
    rows = _rows()
    assert summarize(rows)["accuracy"] == pytest.approx(0.75)
    results_dir, appended = _report(tmp_path, monkeypatch, label="r9", quick=False, runs=2, rows=rows)

    csvs = [p for p in results_dir.glob("*.csv") if p.name.endswith("-r9.csv")]
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8-sig", newline="") as f:
        written = list(csv.DictReader(f))
    assert len(written) == 4
    assert "run" in written[0]
    assert sorted((r["id"], str(r["run"])) for r in written) == [
        ("q1", "1"), ("q1", "2"), ("q2", "1"), ("q2", "2"),
    ]

    assert "r9 (2 runs)" in appended
    # 0.75 however it is formatted (0.75, 75%, 75.0%); run 1 alone would be 1.0, run 2 alone 0.5.
    assert "75" in appended

    # With runs 1 the label is "r9" alone, without a runs suffix.
    single = [r for r in rows if r["run"] == 1]
    _, appended_single = _report(tmp_path, monkeypatch, label="r9", quick=False, runs=1,
                                 rows=single, sub="results_single")
    assert "r9" in appended_single
    assert "runs)" not in appended_single
    assert "(quick)" not in appended_single


def test_report_quick_and_runs_label(tmp_path, monkeypatch):
    """AC-8: quick with runs 3 gives 'r9 (quick) (3 runs)'."""
    rows = _rows() + [dict(r, run=3) for r in _rows() if r["run"] == 1]
    results_dir, appended = _report(tmp_path, monkeypatch, label="r9", quick=True, runs=3, rows=rows)
    assert "r9 (quick) (3 runs)" in appended
    assert any(p.name.endswith("-r9-quick.csv") for p in results_dir.glob("*.csv"))
