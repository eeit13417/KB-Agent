"""Tests for the merge gate of the CI quick-set report.

Spec: docs/specs/eval-ci-gate.md (written by the test-writer agent from the spec alone).
"""

import copy
import csv
import json
from pathlib import Path

import pytest

from eval.ci_report import MAX_DROP, build_report, gate, main

FIXTURES = Path(__file__).parent / "fixtures" / "eval-ci"
BASELINE_CSV = FIXTURES / "baseline.csv"
NEW_CSV = FIXTURES / "new.csv"

FIRST_LINE = "## Quick set: 13 of 20 correct (baseline 13.67 per run)"
HEADER = (
    "This is one run against the baseline's three. The merge is blocked when a question "
    "correct in every baseline run is now incorrect, when correct answers fall 2 or more below "
    "the baseline's mean per run, or when the run did not finish or left a question "
    "unjudged. Partial answers and latency never block."
)
PASSED = "**Merge check:** passed"
FAILED = "**Merge check:** failed"
RULE1 = "correct in every baseline run, now incorrect: "


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def baseline() -> list[dict]:
    return _read(BASELINE_CSV)


@pytest.fixture
def new() -> list[dict]:
    return _read(NEW_CSV)


def _with(rows: list[dict], **verdicts: str) -> list[dict]:
    """Copy of rows with the verdicts of the given question ids replaced."""
    out = copy.deepcopy(rows)
    for row in out:
        if row["id"] in verdicts:
            row["verdict"] = verdicts[row["id"]]
    missing = set(verdicts) - {row["id"] for row in out}
    assert not missing, f"test bug: ids not in rows: {missing}"
    return out


def _report(baseline: list[dict], new: list[dict] | None, log_tail: str = "") -> str:
    return build_report(
        baseline, new, baseline_name="baseline.csv", corpus="test-corpus", log_tail=log_tail
    )


def _row(qid: str, run: int, verdict: str) -> dict:
    return {
        "id": qid,
        "run": str(run),
        "type": "current",
        "expected_behavior": "answer",
        "verdict": verdict,
        "context_hit": "True",
        "latency_s": "1.0",
    }


def _runs(verdicts: list[str], runs: list[int]) -> list[dict]:
    """One row per question per run, question i getting verdicts[i] in every run."""
    return [_row(f"q{i:02d}", run, v) for run in runs for i, v in enumerate(verdicts)]


# --- gate -----------------------------------------------------------------------------------


def test_max_drop_is_two():
    """AC-5/AC-6: the total rule uses MAX_DROP = 2."""
    assert MAX_DROP == 2


def test_ac1_fixtures_pass(baseline, new):
    """AC-1: both fixtures pass (h037 partial, 13 is 0.67 below 13.67)."""
    assert gate(baseline, new) == []


def test_ac2_stable_question_now_incorrect(baseline, new):
    """AC-2: c013 incorrect blocks with exactly the rule 1 reason."""
    assert gate(baseline, _with(new, c013="incorrect")) == [RULE1 + "c013"]


def test_ac3_two_stable_questions_in_order_of_new(baseline, new):
    """AC-3: h037 and c013 incorrect are named in the order of new, joined with ", "."""
    assert gate(baseline, _with(new, h037="incorrect", c013="incorrect")) == [RULE1 + "c013, h037"]


def test_ac3_order_follows_new_not_baseline(baseline, new):
    """AC-3: with new's rows reversed, the ids follow that order."""
    rows = list(reversed(_with(new, h037="incorrect", c013="incorrect")))
    assert gate(baseline, rows) == [RULE1 + "h037, c013"]


def test_ac4_not_stable_question_incorrect_does_not_block(baseline, new):
    """AC-4: h047 (correct x2, partial x1 in the baseline) now incorrect gives no rule 1 reason."""
    reasons = gate(baseline, _with(new, h047="incorrect"))
    assert not any(r.startswith(RULE1) for r in reasons)
    assert reasons == []  # 12 correct, 1.67 below: no other rule applies either


def test_ac4_always_incorrect_question_does_not_block(baseline, new):
    """AC-4: c064, incorrect in every baseline run and still incorrect, gives no rule 1 reason."""
    assert next(r for r in new if r["id"] == "c064")["verdict"] == "incorrect"
    reasons = gate(baseline, new)
    assert not any(r.startswith(RULE1) for r in reasons)


def test_ac5_two_fewer_correct_blocks(baseline, new):
    """AC-5: two correct answers turned partial (11 correct) block on the total."""
    rows = _with(new, c031="partial", h047="partial")
    assert gate(baseline, rows) == ["11 correct, 2.67 below the baseline's 13.67 per run"]


def test_ac5_one_fewer_correct_passes(baseline, new):
    """AC-5: one correct answer turned partial (12 correct, 1.67 below) passes."""
    assert gate(baseline, _with(new, c031="partial")) == []


def test_ac6_exact_drop_of_two_blocks():
    """AC-6: baseline 14.00 per run, new 12 correct and none incorrect: a drop of 2.00 blocks."""
    base = _runs(["correct"] * 14 + ["partial"] * 6, [1, 2, 3])
    new_rows = _runs(["correct"] * 12 + ["partial"] * 8, [1])
    assert gate(base, new_rows) == ["12 correct, 2.00 below the baseline's 14.00 per run"]


def test_ac6_drop_below_two_passes():
    """AC-6: baseline 14.00 per run, new 13 correct: passes."""
    base = _runs(["correct"] * 14 + ["partial"] * 6, [1, 2, 3])
    new_rows = _runs(["correct"] * 13 + ["partial"] * 7, [1])
    assert gate(base, new_rows) == []


def test_ac7_empty_verdict_is_unjudged(baseline, new):
    """AC-7: a row with an empty verdict gives `unjudged: <id>` as the first reason."""
    reasons = gate(baseline, _with(new, c031=""))
    assert reasons
    assert reasons[0] == "unjudged: c031"


def test_ac7_unknown_verdict_is_unjudged(baseline, new):
    """AC-7: a verdict outside correct/partial/incorrect is unjudged."""
    reasons = gate(baseline, _with(new, h043="maybe"))
    assert reasons
    assert reasons[0] == "unjudged: h043"


def test_ac7_several_unjudged_in_order_of_new(baseline, new):
    """AC-7: several unjudged rows are named in one reason, in the order of new."""
    reasons = gate(baseline, _with(new, h043="maybe", c031=""))
    assert reasons[0] == "unjudged: c031, h043"


def test_ac8_reasons_in_order(baseline, new):
    """AC-8: with every rule applying, reasons come as unjudged, rule 1, rule 2."""
    rows = _with(new, c031="", c013="incorrect", c053="incorrect")
    assert gate(baseline, rows) == [
        "unjudged: c031",
        RULE1 + "c013, c053",
        "10 correct, 3.67 below the baseline's 13.67 per run",
    ]


def test_ac9_run_did_not_finish(baseline):
    """AC-9: gate(baseline, None) returns exactly the did-not-finish reason."""
    assert gate(baseline, None) == ["the run did not finish"]


def test_ac10_question_not_in_baseline_raises(baseline, new):
    """AC-10: a question id in new and not in baseline raises ValueError naming it."""
    extra = copy.deepcopy(new[0])
    extra["id"] = "z999"
    with pytest.raises(ValueError, match="z999"):
        gate(baseline, new + [extra])


def test_ac10_extra_baseline_questions_change_nothing(baseline, new):
    """AC-10: baseline rows for questions not in new are ignored (else the mean would be 16.67)."""
    extra = [
        _row(f"z{i}", run, "correct") for run in (1, 2, 3) for i in range(3)
    ]
    assert gate(baseline + extra, new) == []
    # The same holds when a gate reason is given: the mean stays 13.67.
    rows = _with(new, c031="partial", h047="partial")
    assert gate(baseline + extra, rows) == ["11 correct, 2.67 below the baseline's 13.67 per run"]


def test_ac10_baseline_restricted_to_questions_of_new(baseline, new):
    """AC-10: a new run without a stable question is not blocked for it."""
    rows = [row for row in new if row["id"] != "c013"]
    # Baseline restricted to 19 questions: 12.67 per run; new has 12 correct.
    assert gate(baseline, rows) == []


# --- build_report ---------------------------------------------------------------------------


def test_ac11_report_header_and_passed(baseline, new):
    """AC-11: first line unchanged, exact header paragraph, then `**Merge check:** passed`."""
    lines = _report(baseline, new).splitlines()
    assert lines[0] == FIRST_LINE
    assert HEADER in lines
    i = lines.index(HEADER)
    assert lines[i + 1] == ""
    assert lines[i + 2] == PASSED
    assert FAILED not in lines


def test_ac11_rest_of_report_kept(baseline, new):
    """AC-11: the rest of the report (broken, fixed, table) is still there."""
    report = _report(baseline, new)
    assert "**Broken:**" in report
    assert "**Fixed:**" in report
    assert "| Question | Type |" in report


def test_ac12_report_failed_with_reason(baseline, new):
    """AC-12: c013 incorrect gives `**Merge check:** failed` and the rule 1 reason next."""
    lines = _report(baseline, _with(new, c013="incorrect")).splitlines()
    assert FAILED in lines
    i = lines.index(FAILED)
    assert lines[i + 1] == "- " + RULE1 + "c013"
    assert PASSED not in lines
    i_header = lines.index(HEADER)
    assert lines[i_header + 1] == ""
    assert lines[i_header + 2] == FAILED


def test_ac13_did_not_finish_report(baseline):
    """AC-13: new=None gives the did-not-finish report with the gate's failure."""
    report = _report(baseline, None, log_tail="last line of the log")
    lines = report.splitlines()
    assert lines[0] == "## Quick set: did not finish"
    assert HEADER in lines
    i = lines.index(HEADER)
    assert lines[i + 1] == ""
    assert lines[i + 2] == FAILED
    assert lines[i + 3] == "- the run did not finish"
    # The rest of the existing did-not-finish report is kept.
    assert "The run stopped before answering every question" in report
    assert "Last lines of the run:" in report
    assert "last line of the log" in report


# --- main -----------------------------------------------------------------------------------


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "ci.json"
    path.write_text(
        json.dumps({"baseline": str(BASELINE_CSV), "corpus": {"release": "test-corpus"}}),
        encoding="utf-8",
    )
    return path


def _write(path: Path, rows: list[dict]) -> Path:
    with NEW_CSV.open(encoding="utf-8-sig", newline="") as f:
        fieldnames = csv.DictReader(f).fieldnames
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_ac14_gate_passes(tmp_path, capsys):
    """AC-14: --gate with the fixtures prints the report and returns normally."""
    main(["--config", str(_config(tmp_path)), "--results", str(NEW_CSV), "--gate"])
    out = capsys.readouterr().out
    assert out.startswith(FIRST_LINE)
    assert PASSED in out.splitlines()


def test_ac14_gate_fails_on_stable_question(tmp_path, capsys, new):
    """AC-14: --gate with c013 incorrect prints the report and exits with code 1."""
    results = _write(tmp_path / "results.csv", _with(new, c013="incorrect"))
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(_config(tmp_path)), "--results", str(results), "--gate"])
    assert exc.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert FAILED in lines
    assert "- " + RULE1 + "c013" in lines


def test_ac14_gate_fails_on_missing_results(tmp_path, capsys):
    """AC-14: --gate with a missing results file prints the report and exits with code 1."""
    missing = tmp_path / "missing.csv"
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(_config(tmp_path)), "--results", str(missing), "--gate"])
    assert exc.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "## Quick set: did not finish"
    assert FAILED in lines
    assert "- the run did not finish" in lines


def test_ac14_without_gate_failing_results_return(tmp_path, capsys, new):
    """AC-14: without --gate, c013 incorrect prints the (failed) report and returns normally."""
    results = _write(tmp_path / "results.csv", _with(new, c013="incorrect"))
    main(["--config", str(_config(tmp_path)), "--results", str(results)])
    lines = capsys.readouterr().out.splitlines()
    assert FAILED in lines
    assert "- " + RULE1 + "c013" in lines


def test_ac14_without_gate_missing_results_return(tmp_path, capsys):
    """AC-14: without --gate, a missing results file prints the report and returns normally."""
    main(["--config", str(_config(tmp_path)), "--results", str(tmp_path / "missing.csv")])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "## Quick set: did not finish"
    assert FAILED in lines
    assert "- the run did not finish" in lines
