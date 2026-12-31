"""What each agent engine adds to a request's time, on a fake client that answers at once.

    uv run python -m eval.bench_engines [--n 200]

Spec: docs/specs/langgraph-engine.md
"""

from collections.abc import Callable

from app.agent.loop import AgentResult


def bench(run: Callable[..., AgentResult], scenario: str, n: int) -> list[float]:
    """Wall time in seconds of each of `n` runs of `run` on scenario "answer" or "tool"."""
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
