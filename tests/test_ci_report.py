"""Tests for eval/ci_report.py.

Spec: docs/specs/eval-ci.md (acceptance criteria AC-1 to AC-10).
Written from the spec alone by the test-writer agent.
"""

import csv
import json
from pathlib import Path

import pytest

from eval.ci_report import build_report, main

FIXTURES = Path(__file__).parent / "fixtures" / "eval-ci"
CORPUS = "corpus-2026-12-08"
LOG_TAIL = "Stopped at 7 of 20.\nRate limit reached"

COLUMNS = [
    "id", "run", "type", "expected_behavior", "query", "recall_hit", "context_hit",
    "document_hit", "verdict", "reason", "latency_s", "prompt_tokens",
    "completion_tokens", "cost_usd", "retrieved", "answer",
]


def _read(name: str) -> list[dict]:
    with open(FIXTURES / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def baseline() -> list[dict]:
    return _read("baseline.csv")


@pytest.fixture
def new() -> list[dict]:
    return _read("new.csv")


def _report(baseline, new, **kwargs) -> str:
    kwargs.setdefault("baseline_name", "b.csv")
    kwargs.setdefault("corpus", CORPUS)
    return build_report(baseline, new, **kwargs)


def _row(qid: str, run: int, verdict: str, *, qtype: str = "current",
         behavior: str = "answer", latency: str = "1.0", hit: str = "True") -> dict:
    """A results row with every column, all values strings, as csv.DictReader gives it."""
    row = dict.fromkeys(COLUMNS, "")
    row.update(
        id=qid, run=str(run), type=qtype, expected_behavior=behavior, query=f"Question {qid}?",
        recall_hit=hit, context_hit=hit, document_hit=hit, verdict=verdict, reason="r",
        latency_s=latency, prompt_tokens="100", completion_tokens="10", cost_usd="0.0001",
        retrieved="Doc | 1", answer="An answer.",
    )
    return row


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _table_rows(report: str, ids: list[str]) -> dict[str, tuple[int, str]]:
    """Map each id to (line index, line) of the table rows whose cells include it."""
    found: dict[str, tuple[int, str]] = {}
    for index, line in enumerate(report.splitlines()):
        if not line.strip().startswith("|"):
            continue
        cells = _cells(line)
        for qid in ids:
            if qid in cells:
                assert qid not in found, f"more than one table row for {qid}"
                found[qid] = (index, line)
    return found


# AC-1


def test_first_line_counts_correct_against_baseline(baseline, new):
    """AC-1: the first line gives this run's correct count and the baseline's mean per run."""
    report = _report(baseline, new)
    assert report.splitlines()[0] == "## Quick set: 13 of 20 correct (baseline 13.67 per run)"


# AC-2


def test_lists_broken_fixed_and_unstable(baseline, new):
    """AC-2: h037 is broken, nothing is fixed, h047 is unstable in the baseline."""
    lines = _report(baseline, new).splitlines()
    assert "**Broken:** h037" in lines
    assert "**Fixed:** none" in lines
    assert "**Unstable in the baseline:** h047" in lines


# AC-3


def test_table_has_one_row_per_question_in_new_order(baseline, new):
    """AC-3: the per-question table has 20 rows, in the order the questions appear in new."""
    ids = [row["id"] for row in new]
    rows = _table_rows(_report(baseline, new), ids)
    assert set(rows) == set(ids)
    assert len(rows) == 20
    ordered = sorted(rows, key=lambda qid: rows[qid][0])
    assert ordered == ids


def test_table_rows_hold_id_type_baseline_counts_and_verdict(baseline, new):
    """AC-3: each row holds the id, type, baseline verdict counts and this run's verdict."""
    ids = [row["id"] for row in new]
    rows = _table_rows(_report(baseline, new), ids)
    for row in new:
        cells = _cells(rows[row["id"]][1])
        assert row["type"] in cells, row["id"]
        verdict_cells = [c for c in cells if "×" not in c and c.split() and c.split()[0] == row["verdict"]]
        assert verdict_cells, f"{row['id']}: no cell with this run's verdict {row['verdict']!r}"

    assert "correct ×2, partial ×1" in _cells(rows["h047"][1])
    assert "correct ×3" in _cells(rows["c013"][1])


def test_table_marks_broken_row(baseline, new):
    """AC-3: the h037 row is marked as broken."""
    rows = _table_rows(_report(baseline, new), ["h037"])
    assert "⚠️ broken" in rows["h037"][1]


def test_baseline_counts_order_and_omit_zero():
    """AC-3: counts are written in the order correct, partial, incorrect, omitting zeros."""
    baseline = [
        _row("q1", 1, "incorrect"), _row("q1", 2, "correct"), _row("q1", 3, "partial"),
        _row("q2", 1, "incorrect"), _row("q2", 2, "incorrect"), _row("q2", 3, "partial"),
    ]
    new = [_row("q1", 1, "correct"), _row("q2", 1, "incorrect")]
    rows = _table_rows(_report(baseline, new), ["q1", "q2"])
    assert "correct ×1, partial ×1, incorrect ×1" in _cells(rows["q1"][1])
    assert "partial ×1, incorrect ×2" in _cells(rows["q2"][1])


# AC-4


def test_declines_context_and_latency(baseline, new):
    """AC-4: declines, expected source in context and P50 latency, each against the baseline."""
    report = _report(baseline, new)
    assert "Declined correctly: 3 of 3 (baseline 3.00 per run)" in report
    assert "Expected source in context: 12 of 17 (baseline 12.00 per run)" in report
    assert "P50 latency: 1.32 s (baseline 1.18 s)" in report


# AC-5


def test_names_baseline_and_corpus_and_says_report_only(baseline, new):
    """AC-5: the report names the baseline file and corpus, says one run vs three, not blocking."""
    report = _report(baseline, new, baseline_name="b.csv", corpus="corpus-2026-12-08")
    assert "b.csv" in report
    assert "corpus-2026-12-08" in report
    lower = report.lower()
    assert "one run" in lower
    assert "three" in lower
    assert "block" in lower and "merge" in lower


# AC-6


def test_baseline_restricted_to_questions_in_new(baseline, new):
    """AC-6: baseline rows for questions not in new change nothing in the report."""
    extra = [
        _row("x999", run, "correct", behavior="decline", latency="99.0", hit="True")
        for run in (1, 2, 3)
    ]
    assert _report(baseline + extra, new) == _report(baseline, new)


def test_baseline_restricted_first_line_unchanged(baseline, new):
    """AC-6: with an extra baseline question, AC-1's first line still holds."""
    extra = [_row("x999", run, "correct") for run in (1, 2, 3)]
    report = _report(baseline + extra, new)
    assert report.splitlines()[0] == "## Quick set: 13 of 20 correct (baseline 13.67 per run)"


# AC-7


def test_question_missing_from_baseline_raises():
    """AC-7: a question in new but not in baseline raises ValueError naming its id."""
    baseline = [_row("q1", run, "correct") for run in (1, 2, 3)]
    new = [_row("q1", 1, "correct"), _row("zz42", 1, "correct")]
    with pytest.raises(ValueError, match="zz42"):
        _report(baseline, new)


# AC-8


def test_run_did_not_finish(baseline):
    """AC-8: new=None gives a 'did not finish' report with the log tail in a code block."""
    report = _report(baseline, None, log_tail=LOG_TAIL)
    lines = report.splitlines()
    assert lines[0] == "## Quick set: did not finish"

    fences = [i for i, line in enumerate(lines) if line.strip().startswith("```")]
    assert len(fences) >= 2, "no code block"
    block = "\n".join(lines[fences[0] + 1:fences[1]])
    assert "Stopped at 7 of 20." in block
    assert "Rate limit reached" in block

    lower = report.lower()
    assert "cache" in lower
    assert "continue" in lower


# AC-9


def test_all_incorrect_then_correct_is_fixed():
    """AC-9: baseline all incorrect and new correct: listed under Fixed, row marked fixed."""
    baseline = [_row("q1", run, "incorrect") for run in (1, 2, 3)]
    baseline += [_row("q2", run, "correct") for run in (1, 2, 3)]
    new = [_row("q1", 1, "correct"), _row("q2", 1, "correct")]
    report = _report(baseline, new)
    assert "**Fixed:** q1" in report.splitlines()
    rows = _table_rows(report, ["q1"])
    assert "✅ fixed" in rows["q1"][1]


# AC-10


def _write_config(tmp_path: Path, baseline: str) -> Path:
    config = tmp_path / "ci.json"
    config.write_text(
        json.dumps({"baseline": baseline, "corpus": {"release": CORPUS, "asset": "corpus.dump"}}),
        encoding="utf-8",
    )
    return config


def _run_main(argv: list[str]) -> None:
    try:
        main(argv)
    except SystemExit as exc:
        assert exc.code in (0, None), f"main exited with {exc.code}"


def test_main_missing_results_prints_did_not_finish(tmp_path, capsys):
    """AC-10: --results pointing to a missing file prints the did-not-finish report, exits 0."""
    config = _write_config(tmp_path, str(FIXTURES / "baseline.csv"))
    log = tmp_path / "run.log"
    log.write_text("\n".join(f"line-{i:02d}" for i in range(1, 26)) + "\n", encoding="utf-8")

    _run_main(["--config", str(config), "--results", str(tmp_path / "missing.csv"), "--log", str(log)])

    out = capsys.readouterr().out
    assert out.splitlines()[0] == "## Quick set: did not finish"
    assert "line-25" in out and "line-06" in out
    assert "line-05" not in out, "more than the last 20 lines of the log"


def test_main_missing_results_without_log(tmp_path, capsys):
    """AC-10: with no --log and no results file, main still prints the report and exits 0."""
    config = _write_config(tmp_path, str(FIXTURES / "baseline.csv"))
    _run_main(["--config", str(config), "--results", str(tmp_path / "missing.csv")])
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "## Quick set: did not finish"


def test_main_with_fixtures_prints_build_report(tmp_path, capsys, monkeypatch, baseline, new):
    """AC-10: with the fixtures and a config naming baseline.csv, main prints build_report's text."""
    monkeypatch.chdir(FIXTURES)
    config = _write_config(tmp_path, "baseline.csv")

    _run_main(["--config", str(config), "--results", "new.csv"])

    out = capsys.readouterr().out
    expected = build_report(baseline, new, baseline_name="baseline.csv", corpus=CORPUS)
    assert out.rstrip("\n") == expected.rstrip("\n")
