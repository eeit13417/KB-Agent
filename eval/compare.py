"""Compare two evaluation rounds question by question.

Spec: docs/specs/eval-repeats.md

A question's correct share in a round is the number of its runs judged correct divided by
its number of runs. A change "fixed" a question when no base run was correct and most new
runs are; it "broke" one when every base run was correct and fewer than half the new runs
are. Questions with mixed verdicts in the base vary on their own and are listed apart.

Run:
    uv run python -m eval.compare eval/results/BASE.csv eval/results/NEW.csv
"""

import argparse
import csv
from collections import defaultdict


def _run(row: dict) -> int:
    """A missing or empty run counts as run 1 (CSV files from before runs existed)."""
    value = row.get("run")
    return 1 if value is None or value == "" else int(value)


def _correct_share(verdicts: list[str | None]) -> float:
    return sum(v == "correct" for v in verdicts) / len(verdicts)


def verdicts_by_question(rows: list[dict]) -> dict[str, list[str | None]]:
    by_id: dict[str, list[tuple[int, str | None]]] = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append((_run(row), row.get("verdict") or None))
    return {qid: [v for _, v in sorted(pairs, key=lambda p: p[0])] for qid, pairs in by_id.items()}


def changes(base: dict[str, list[str | None]], new: dict[str, list[str | None]]) -> dict[str, list[str]]:
    if set(base) != set(new):
        only_base, only_new = sorted(set(base) - set(new)), sorted(set(new) - set(base))
        raise ValueError(f"rounds differ in questions: only in base {only_base}, only in new {only_new}")
    result: dict[str, list[str]] = {"fixed": [], "broken": [], "unstable": []}
    for qid in sorted(base):
        before, after = _correct_share(base[qid]), _correct_share(new[qid])
        if before == 0 and after > 0.5:
            result["fixed"].append(qid)
        elif before == 1 and after < 0.5:
            result["broken"].append(qid)
        elif 0 < before < 1:
            result["unstable"].append(qid)
    return result


def correct_by_type(rows: list[dict]) -> dict[str, float]:
    runs = len({_run(row) for row in rows}) or 1
    correct: dict[str, int] = defaultdict(int)
    for row in rows:
        correct[row["type"]] += row.get("verdict") == "correct"
    return {kind: count / runs for kind, count in correct.items()}


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="CSV of the earlier round")
    parser.add_argument("new", help="CSV of the round to compare with it")
    args = parser.parse_args(argv)

    base_rows, new_rows = _read(args.base), _read(args.new)
    base_runs, new_runs = len({_run(r) for r in base_rows}), len({_run(r) for r in new_rows})
    print(f"base: {args.base} ({base_runs} run{'s' if base_runs != 1 else ''})")
    print(f"new:  {args.new} ({new_runs} run{'s' if new_runs != 1 else ''})")

    base_types, new_types = correct_by_type(base_rows), correct_by_type(new_rows)
    print("\nmean correct per run, by type")
    print(f"  {'type':<12} {'base':>6} {'new':>6}")
    for kind in sorted(set(base_types) | set(new_types)):
        print(f"  {kind:<12} {base_types.get(kind, 0):>6.2f} {new_types.get(kind, 0):>6.2f}")
    print(f"  {'total':<12} {sum(base_types.values()):>6.2f} {sum(new_types.values()):>6.2f}")

    result = changes(verdicts_by_question(base_rows), verdicts_by_question(new_rows))
    for name in ("fixed", "broken", "unstable"):
        ids = result[name]
        print(f"\n{name} ({len(ids)}): {', '.join(ids) if ids else '-'}")


if __name__ == "__main__":
    main()
