"""Judge corrected test-set questions again in an existing results CSV.

When a reference answer is corrected (see "Test set" in eval/README.md), both rounds being
compared are judged again against it. Answers are copied unchanged: only the rows of the
given questions get a new verdict and reason, from eval.run_eval.judge against the current
eval/testset.csv (cached like a round). Every other row is copied as it is.

Run:
    uv run python -m eval.rejudge eval/results/IN.csv eval/results/IN-rejudged.csv h041
"""

import argparse
import csv

import eval.run_eval as run_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="results CSV written by eval.run_eval")
    parser.add_argument("out", help="where to write the re-judged copy")
    parser.add_argument("ids", nargs="+", help="questions whose reference answer was corrected")
    args = parser.parse_args()

    with open("eval/testset.csv", encoding="utf-8-sig", newline="") as f:
        tests = {r["id"]: r for r in csv.DictReader(f)}
    unknown = set(args.ids) - set(tests)
    if unknown:
        parser.error(f"not in eval/testset.csv: {sorted(unknown)}")

    with open(args.source, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)

    for row in rows:
        if row["id"] in args.ids:
            before = row["verdict"]
            verdict = run_eval.judge(tests[row["id"]], row["answer"])
            row["verdict"], row["reason"] = verdict["verdict"] or "", verdict["reason"]
            print(f"{row['id']} run {row['run']}: {before} -> {row['verdict']} | {row['reason']}")

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
