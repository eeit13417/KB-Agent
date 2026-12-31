"""What each agent engine adds to a request's time, on a fake client that answers at once.

    uv run python -m eval.bench_engines [--n 200]

Spec: docs/specs/langgraph-engine.md
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from types import SimpleNamespace

import pydantic

from app.agent import loop
from app.agent.loop import AgentResult, Limits, Provider
from app.agent.tools import AgentContext, Tool

SCENARIOS = ("answer", "tool")
_MESSAGES = [
    {"role": "system", "content": "You are a support agent."},
    {"role": "user", "content": "hi"},
]


class _QueryArgs(pydantic.BaseModel):
    query: str


def _response(content: str | None, tool_calls: list | None) -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=None),
    )


_ANSWER = _response("The answer.", None)
_TOOL_CALL = _response(
    None,
    [
        SimpleNamespace(
            id="c1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments=json.dumps({"query": "wage"})),
        )
    ],
)


class _InstantClient:
    """Returns its scripted responses in turn, at once."""

    def __init__(self, script: list):
        self._script = list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        return self._script.pop(0)


def _tool() -> Tool:
    return Tool(
        name="lookup",
        description="Look something up.",
        args_model=_QueryArgs,
        handler=lambda args, context: "found it",
    )


def bench(run: Callable[..., AgentResult], scenario: str, n: int) -> list[float]:
    """Wall time in seconds of each of `n` runs of `run` on scenario "answer" or "tool"."""
    if scenario == "answer":
        script = [_ANSWER]
    elif scenario == "tool":
        script = [_TOOL_CALL, _ANSWER]
    else:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")

    tools = [_tool()]
    context = AgentContext(user_id=None, last_user_message="hi")
    limits = Limits()
    times = []
    for _ in range(n):
        providers = [Provider(_InstantClient(script), "fake", 0.0, 0.0)]
        began = time.perf_counter()
        result = run(_MESSAGES, tools, providers, context, limits)
        times.append(time.perf_counter() - began)
        if result.stop_reason != "answer":
            raise RuntimeError(f"{scenario}: the run stopped with {result.stop_reason}")
    return times


def _percentile(values: list[float], q: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=200, help="runs per engine and scenario (default 200)")
    args = parser.parse_args()

    from app.agent import graph  # needs the langgraph dev dependency

    for engine, run in (("loop", loop.run_agent), ("langgraph", graph.run_agent)):
        for scenario in SCENARIOS:
            ms = [t * 1000 for t in bench(run, scenario, args.n)]
            print(f"{engine:<10} {scenario:<7} P50 {_percentile(ms, 50):8.3f} ms  "
                  f"P95 {_percentile(ms, 95):8.3f} ms")


if __name__ == "__main__":
    main()
