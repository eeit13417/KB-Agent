"""Report one quick-set run from CI next to the baseline, as Markdown for the job summary.

Spec: docs/specs/eval-ci.md, docs/specs/eval-ci-gate.md (the merge check)

The baseline is restricted to the questions of the new run before anything is counted, so a
baseline file with more questions (or a full round) still compares like for like. Baseline
numbers are means per run; the new run has one run.

Run:
    uv run python -m eval.ci_report --config eval/ci.json --results eval/results/DATE-ci-quick.csv --log run.log [--gate]
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from eval.compare import _run, changes, verdicts_by_question
from eval.metrics import percentile

VERDICT_ORDER = ("correct", "partial", "incorrect")
LOG_LINES = 20
# Correct answers this far below the baseline's mean per run block the merge
# (docs/specs/eval-ci-gate.md)
MAX_DROP = 2


def _restrict(baseline: list[dict], new: list[dict]) -> list[dict]:
    """Baseline rows of the questions in new; a question of new missing from it is an error."""
    new_ids = list(dict.fromkeys(row["id"] for row in new))
    baseline_ids = {row["id"] for row in baseline}
    missing = [qid for qid in new_ids if qid not in baseline_ids]
    if missing:
        raise ValueError(f"questions not in the baseline: {', '.join(missing)}")
    wanted = set(new_ids)
    return [row for row in baseline if row["id"] in wanted]


def gate(baseline: list[dict], new: list[dict] | None) -> list[str]:
    """Reasons the merge is blocked, in a fixed order; empty when it passes."""
    if new is None:
        return ["the run did not finish"]
    base = _restrict(baseline, new)
    reasons = []

    unjudged = [row["id"] for row in new if row.get("verdict") not in VERDICT_ORDER]
    if unjudged:
        reasons.append(f"unjudged: {', '.join(unjudged)}")

    base_verdicts = verdicts_by_question(base)
    regressed = [
        row["id"] for row in new
        if row.get("verdict") == "incorrect"
        and all(v == "correct" for v in base_verdicts[row["id"]])
    ]
    if regressed:
        reasons.append(f"correct in every baseline run, now incorrect: {', '.join(regressed)}")

    # Compared in integers (base_correct / runs - new_correct >= MAX_DROP, times runs), so a
    # drop of exactly MAX_DROP blocks without depending on float rounding.
    runs, base_correct, new_correct = _runs(base), _correct(base), _correct(new)
    if base_correct - new_correct * runs >= MAX_DROP * runs:
        mean = base_correct / runs
        reasons.append(
            f"{new_correct} correct, {mean - new_correct:.2f} below the baseline's {mean:.2f} per run"
        )
    return reasons


def _runs(rows: list[dict]) -> int:
    return len({_run(row) for row in rows}) or 1


def _correct(rows: list[dict]) -> int:
    return sum(row.get("verdict") == "correct" for row in rows)


def _declines(rows: list[dict]) -> tuple[int, int]:
    """(declined correctly, questions expected to be declined)."""
    declines = [row for row in rows if row.get("expected_behavior") == "decline"]
    return _correct(declines), len(declines)


def _context(rows: list[dict]) -> tuple[int, int]:
    """(expected source in context, rows with an expected source)."""
    with_source = [row for row in rows if row.get("context_hit") not in (None, "")]
    return sum(row["context_hit"] == "True" for row in with_source), len(with_source)


def _p50(rows: list[dict]) -> float:
    return round(percentile([float(row["latency_s"]) for row in rows], 50), 2)


def _counts(verdicts: list[str | None]) -> str:
    counter = Counter(verdicts)
    parts = [f"{v} ×{counter[v]}" for v in VERDICT_ORDER if counter[v]]
    unjudged = sum(n for v, n in counter.items() if v not in VERDICT_ORDER)
    if unjudged:
        parts.append(f"unjudged ×{unjudged}")
    return ", ".join(parts)


def _ids(ids: list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _header(baseline_name: str, corpus: str) -> list[str]:
    return [
        f"Baseline: `{baseline_name}`. Corpus: `{corpus}`.",
        "",
        "This is one run against the baseline's three. The merge is blocked when a question "
        "correct in every baseline run is now incorrect, when correct answers fall 2 or more "
        "below the baseline's mean per run, or when the run did not finish or left a question "
        "unjudged. Partial answers and latency never block.",
    ]


def _merge_check(reasons: list[str]) -> list[str]:
    if not reasons:
        return ["**Merge check:** passed"]
    return ["**Merge check:** failed"] + [f"- {reason}" for reason in reasons]


def _did_not_finish(baseline_name: str, corpus: str, log_tail: str) -> str:
    lines = ["## Quick set: did not finish", ""]
    lines += _header(baseline_name, corpus)
    lines += [""] + _merge_check(gate([], None))
    lines += [
        "",
        "The run stopped before answering every question (the daily token limit, a provider "
        "error or a crash). Answers and verdicts so far are cached, and the next run continues "
        "from where this one stopped.",
        "",
        "Last lines of the run:",
        "",
        "```",
        log_tail.rstrip("\n") if log_tail else "(no log)",
        "```",
    ]
    return "\n".join(lines) + "\n"


def build_report(
    baseline: list[dict],
    new: list[dict] | None,
    *,
    baseline_name: str,
    corpus: str,
    log_tail: str = "",
) -> str:
    if new is None:
        return _did_not_finish(baseline_name, corpus, log_tail)

    base = _restrict(baseline, new)
    runs = _runs(base)

    base_verdicts = verdicts_by_question(base)
    new_verdicts = verdicts_by_question(new)
    result = changes(base_verdicts, new_verdicts)
    marks = {qid: "⚠️ broken" for qid in result["broken"]}
    marks.update({qid: "✅ fixed" for qid in result["fixed"]})

    new_declined, new_declines = _declines(new)
    base_declined, _ = _declines(base)
    new_context, new_sources = _context(new)
    base_context, _ = _context(base)

    lines = [
        f"## Quick set: {_correct(new)} of {len(new)} correct (baseline {_correct(base) / runs:.2f} per run)",
        "",
    ]
    lines += _header(baseline_name, corpus)
    lines += [""] + _merge_check(gate(baseline, new))
    lines += [
        "",
        f"**Broken:** {_ids(result['broken'])}",
        "",
        f"**Fixed:** {_ids(result['fixed'])}",
        "",
        f"**Unstable in the baseline:** {_ids(result['unstable'])}",
        "",
        f"- Declined correctly: {new_declined} of {new_declines} (baseline {base_declined / runs:.2f} per run)",
        f"- Expected source in context: {new_context} of {new_sources} (baseline {base_context / runs:.2f} per run)",
        f"- P50 latency: {_p50(new):.2f} s (baseline {_p50(base):.2f} s)",
        "",
        f"| Question | Type | Baseline ({runs} runs) | This run | Change |",
        "|---|---|---|---|---|",
    ]
    for row in new:
        qid = row["id"]
        lines.append(
            f"| {qid} | {row['type']} | {_counts(base_verdicts[qid])} | "
            f"{row.get('verdict') or 'unjudged'} | {marks.get(qid, '')} |"
        )
    return "\n".join(lines) + "\n"


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _tail(path: Path, n: int = LOG_LINES) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def main(argv: list[str] | None = None) -> None:
    """Print the report; with --gate, exit with 1 when the merge check fails."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="eval/ci.json")
    parser.add_argument("--results", required=True, help="results CSV of the CI run (may be missing)")
    parser.add_argument("--log", help="output of the run; its last lines are shown if it did not finish")
    parser.add_argument("--gate", action="store_true", help="exit with 1 when the merge check fails")
    args = parser.parse_args(argv)

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    baseline_path = Path(config["baseline"])
    results = Path(args.results)
    new = _read(results) if results.is_file() else None
    log_tail = _tail(Path(args.log)) if args.log and Path(args.log).is_file() else ""

    baseline = _read(baseline_path)
    print(build_report(
        baseline, new,
        baseline_name=baseline_path.name, corpus=config["corpus"]["release"], log_tail=log_tail,
    ), end="")
    if args.gate and gate(baseline, new):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
