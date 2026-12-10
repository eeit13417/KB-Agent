"""A hand-written agent loop: model calls, tool calls, limits and provider fallback.

Spec: docs/specs/agent-loop.md
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.agent.tools import AgentContext, Tool


@dataclass(frozen=True)
class Limits:
    max_steps: int = 5  # model calls per request
    max_cost_usd: float = 0.01  # summed over model calls
    timeout_s: float = 30.0  # wall clock, checked before each model call
    max_invalid_calls: int = 2  # rejected tool calls tolerated; one more stops the loop


@dataclass(frozen=True)
class Provider:
    client: Any  # has .chat.completions.create(**kwargs)
    model: str
    input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class Step:
    kind: str  # "model" or "tool"
    name: str  # the provider's model, or the tool name as the model gave it
    outcome: str
    seconds: float
    arguments: dict | None = None  # tool steps: parsed arguments, when they parsed
    detail: str = ""


@dataclass(frozen=True)
class AgentResult:
    answer: str
    stop_reason: str
    steps: list[Step]
    cost_usd: float


STOPPED_ANSWER = "I couldn't finish this request. Please try again, or ask to talk to a person."


def run_agent(
    messages: list[dict],
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
    limits: Limits = Limits(),
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    raise NotImplementedError
