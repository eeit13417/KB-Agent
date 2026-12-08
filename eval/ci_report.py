"""Report one quick-set run from CI next to the baseline, as Markdown for the job summary.

Spec: docs/specs/eval-ci.md

Run:
    uv run python -m eval.ci_report --config eval/ci.json --results eval/results/DATE-ci-quick.csv --log run.log
"""


def build_report(
    baseline: list[dict],
    new: list[dict] | None,
    *,
    baseline_name: str,
    corpus: str,
    log_tail: str = "",
) -> str:
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    raise NotImplementedError
