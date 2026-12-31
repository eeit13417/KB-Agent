"""The agent loop as a LangGraph state graph, with the same behavior as app/agent/loop.py.

Spec: docs/specs/langgraph-engine.md
"""

import time
from collections.abc import Callable

from app.agent.loop import AgentResult, Limits, Provider
from app.agent.tools import AgentContext, Tool


def build_graph(
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
    limits: Limits = Limits(),
    clock: Callable[[], float] = time.monotonic,
):
    """A compiled LangGraph graph with nodes "model" and "tools"."""
    raise NotImplementedError


def run_agent(
    messages: list[dict],
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
    limits: Limits = Limits(),
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    """Same signature, types and behavior as app.agent.loop.run_agent."""
    raise NotImplementedError
