"""Compare two evaluation rounds question by question.

Spec: docs/specs/eval-repeats.md

Run:
    uv run python -m eval.compare eval/results/BASE.csv eval/results/NEW.csv
"""


def verdicts_by_question(rows: list[dict]) -> dict[str, list[str | None]]:
    raise NotImplementedError


def changes(base: dict[str, list[str | None]], new: dict[str, list[str | None]]) -> dict[str, list[str]]:
    raise NotImplementedError


def correct_by_type(rows: list[dict]) -> dict[str, float]:
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
