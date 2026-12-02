"""Tests for eval/compare.py.

Spec: docs/specs/eval-repeats.md (AC-9 to AC-14). Written from the spec alone.
"""

import csv

import pytest

from eval.compare import changes, correct_by_type, main, verdicts_by_question


# ---------------------------------------------------------------- AC-9


def test_verdicts_by_question_orders_by_run():
    """AC-9: verdicts ordered by run, string runs, missing run is run 1, empty verdict is None."""
    rows = [
        {"id": "a", "run": "2", "verdict": "partial"},
        {"id": "a", "run": "1", "verdict": "correct"},
        {"id": "b", "verdict": ""},
    ]
    assert verdicts_by_question(rows) == {"a": ["correct", "partial"], "b": [None]}


def test_verdicts_by_question_int_and_empty_run():
    """AC-9 (contract): run may be an int; an empty run string counts as run 1."""
    rows = [
        {"id": "a", "run": 3, "verdict": "incorrect"},
        {"id": "a", "run": 1, "verdict": "correct"},
        {"id": "a", "run": 2, "verdict": None},
        {"id": "b", "run": "", "verdict": "correct"},
    ]
    assert verdicts_by_question(rows) == {"a": ["correct", None, "incorrect"], "b": ["correct"]}


# ---------------------------------------------------------------- AC-10


def test_changes_three_runs():
    """AC-10: fixed, broken and unstable over three runs, with the 0.5 boundaries."""
    base = {
        "q1": ["incorrect"] * 3,
        "q2": ["correct"] * 3,
        "q3": ["correct", "incorrect", "correct"],
        "q4": ["correct"] * 3,
        "q5": ["partial"] * 3,
    }
    new = {
        "q1": ["correct", "correct", "incorrect"],
        "q2": ["correct", "incorrect", "incorrect"],
        "q3": ["incorrect"] * 3,
        "q4": ["correct", "incorrect", "correct"],
        "q5": ["partial", "correct", None],
    }
    result = changes(base, new)
    assert result["fixed"] == ["q1"]
    assert result["broken"] == ["q2"]
    assert result["unstable"] == ["q3"]


def test_changes_lists_sorted():
    """AC-10 (contract): each list is sorted alphabetically."""
    base = {"z": ["incorrect"], "a": ["incorrect"], "m": ["correct"], "b": ["correct"],
            "y": ["correct", "incorrect"], "c": ["incorrect", "correct"]}
    new = {"z": ["correct"], "a": ["correct"], "m": ["incorrect"], "b": [None],
           "y": ["correct", "correct"], "c": ["correct", "correct"]}
    result = changes(base, new)
    assert result["fixed"] == ["a", "z"]
    assert result["broken"] == ["b", "m"]
    assert result["unstable"] == ["c", "y"]


# ---------------------------------------------------------------- AC-11


def test_changes_single_run():
    """AC-11: a single run on each side; None counts as not correct."""
    result = changes({"q1": ["incorrect"], "q2": ["correct"]}, {"q1": ["correct"], "q2": [None]})
    assert result == {"fixed": ["q1"], "broken": ["q2"], "unstable": []}


# ---------------------------------------------------------------- AC-12


def test_changes_new_lacks_question():
    """AC-12: ValueError when new lacks a question of base."""
    with pytest.raises(ValueError):
        changes({"q1": ["correct"], "q2": ["correct"]}, {"q1": ["correct"]})


def test_changes_new_has_extra_question():
    """AC-12: ValueError when new has a question base lacks."""
    with pytest.raises(ValueError):
        changes({"q1": ["correct"]}, {"q1": ["correct"], "q2": ["correct"]})


# ---------------------------------------------------------------- AC-13


def test_correct_by_type_three_runs():
    """AC-13: correct rows of a type divided by the number of runs."""
    rows = [
        {"id": "a", "type": "cross", "run": "1", "verdict": "correct"},
        {"id": "a", "type": "cross", "run": "2", "verdict": "correct"},
        {"id": "a", "type": "cross", "run": "3", "verdict": "correct"},
        {"id": "b", "type": "cross", "run": "1", "verdict": "incorrect"},
        {"id": "b", "type": "cross", "run": "2", "verdict": "correct"},
        {"id": "b", "type": "cross", "run": "3", "verdict": "partial"},
    ]
    result = correct_by_type(rows)
    assert set(result) == {"cross"}
    assert result["cross"] == pytest.approx(4 / 3)


def test_correct_by_type_no_run_field():
    """AC-13: rows without a run field divide by 1."""
    rows = [
        {"id": "a", "type": "cross", "verdict": "correct"},
        {"id": "b", "type": "cross", "verdict": "correct"},
        {"id": "c", "type": "current", "verdict": "incorrect"},
        {"id": "d", "type": "current", "verdict": "correct"},
    ]
    result = correct_by_type(rows)
    assert result["cross"] == pytest.approx(2.0)
    assert result["current"] == pytest.approx(1.0)


# ---------------------------------------------------------------- AC-14


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_main_prints_fixed_and_broken(tmp_path, capsys):
    """AC-14: main reads two BOM CSVs (one with run, one without) and prints fixed and broken ids."""
    base = tmp_path / "base.csv"
    new = tmp_path / "new.csv"
    _write_csv(base, ["id", "type", "verdict", "run"], [
        {"id": "qfix01", "type": "current", "verdict": "incorrect", "run": "1"},
        {"id": "qfix01", "type": "current", "verdict": "incorrect", "run": "2"},
        {"id": "qbrk02", "type": "history", "verdict": "correct", "run": "1"},
        {"id": "qbrk02", "type": "history", "verdict": "correct", "run": "2"},
        {"id": "qsame03", "type": "history", "verdict": "correct", "run": "1"},
        {"id": "qsame03", "type": "history", "verdict": "correct", "run": "2"},
    ])
    _write_csv(new, ["id", "type", "verdict"], [
        {"id": "qfix01", "type": "current", "verdict": "correct"},
        {"id": "qbrk02", "type": "history", "verdict": "incorrect"},
        {"id": "qsame03", "type": "history", "verdict": "correct"},
    ])

    main([str(base), str(new)])
    out = capsys.readouterr().out
    assert "qfix01" in out
    assert "qbrk02" in out
