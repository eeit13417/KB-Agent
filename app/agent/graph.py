"""The agent loop as a LangGraph state graph, with the same behavior as app/agent/loop.py.

Two nodes take turns: "model" checks the limits and makes one model call (with provider
failover), "tools" runs the tool calls of that response. Either one ends the run by setting
`result`; otherwise "model" goes on to "tools" and "tools" back to "model".

For the same model responses, every model call is sent with the same arguments, in the same
order, and the clock is read at the same points as in the hand-written loop, so both engines
give equal results (docs/specs/langgraph-engine.md).

Spec: docs/specs/langgraph-engine.md
"""

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent.loop import (
    STOPPED_ANSWER,
    AgentResult,
    Limits,
    Provider,
    Step,
    _call_cost,
    _run_tool_call,
    _tool_call_dict,
)
from app.agent.tools import AgentContext, Tool
from app.config import settings
from app.llm import cached_prompt_tokens
from app.retry import call_with_retry


# docs/specs/handoff-interrupt.md: a run paused for a person, and one a person resumed
AWAITING_PERSON = "awaiting_person"
PERSON_REPLIED = "person_replied"


_checkpointer = None
_checkpointer_lock = threading.Lock()


def get_checkpointer():
    """The Postgres saver for runs with a thread id, set up on first use; the same object
    on every call (docs/specs/handoff-interrupt.md)."""
    global _checkpointer
    with _checkpointer_lock:
        if _checkpointer is None:
            # Imported here: only runs with a thread id need Postgres checkpoints.
            from langgraph.checkpoint.postgres import PostgresSaver
            from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            # SQLAlchemy's "postgresql+psycopg://" is not a libpq URL.
            url = settings.database_url.replace("+psycopg", "", 1)
            pool = ConnectionPool(
                url,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=True,
            )
            # The state holds these dataclasses; LangGraph reads back only types it is told of.
            serde = JsonPlusSerializer(
                allowed_msgpack_modules=[("app.agent.loop", "Step"), ("app.agent.loop", "AgentResult")]
            )
            saver = PostgresSaver(pool, serde=serde)
            saver.setup()
            _checkpointer = saver
        return _checkpointer


def resume(
    thread_id: str,
    reply: str,
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
) -> AgentResult:
    """Continue the run paused on `thread_id` with a person's reply; LookupError when no run
    is paused there (docs/specs/handoff-interrupt.md)."""
    graph = build_graph(tools, providers, context, checkpointer=get_checkpointer())
    config = {"configurable": {"thread_id": thread_id}}
    # A paused run waits before "person"; an unknown thread, or one already resumed, has
    # nothing next.
    if "person" not in graph.get_state(config).next:
        raise LookupError(f"No run is paused for a reply on thread {thread_id!r}.")
    final = graph.invoke(Command(resume=reply), config=config)
    return final["result"]


class _State(TypedDict):
    start: float  # clock() when the run began
    conversation: list[dict]  # the messages sent to the model; never the caller's list
    steps: list[Step]
    cost: float
    model_calls: int
    rejected: int
    # docs/specs/agent-tool-guard.md: set once a reads_external tool returns ok in this request.
    read_external: bool
    # docs/specs/fedreg-reply-from-tool.md: the latest ok result of a replaces_answer tool.
    kept: str | None
    # docs/specs/agent-tool-failure.md: names of tools whose handler raised in this request.
    failed: frozenset[str]
    # docs/specs/agent-tool-failure-2.md: the latest ok result of a side_effects tool.
    action_result: str | None
    pending: list[dict]  # the last model response's tool calls, as _tool_call_dict gives them
    result: AgentResult | None  # set when the run ends


def _call_from_dict(entry: dict) -> SimpleNamespace:
    """A tool call from its dict form, with the attributes _run_tool_call reads."""
    function = entry["function"]
    return SimpleNamespace(
        id=entry["id"],
        function=SimpleNamespace(name=function["name"], arguments=function["arguments"]),
    )


def _stopped(state: _State, reason: str) -> AgentResult:
    """The result of a stop on a limit: kept content, else the action's result, else STOPPED_ANSWER."""
    if state["kept"] is not None:
        answer = state["kept"]
    elif state["action_result"] is not None:
        answer = state["action_result"]
    else:
        answer = STOPPED_ANSWER
    return AgentResult(
        answer=answer, stop_reason=reason, steps=state["steps"], cost_usd=state["cost"]
    )


def build_graph(
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
    limits: Limits = Limits(),
    clock: Callable[[], float] = time.monotonic,
    checkpointer=None,
):
    """A compiled LangGraph graph with nodes "model" and "tools"."""
    schemas = [t.schema() for t in tools]
    tools_by_name = {t.name: t for t in tools}

    def model_node(state: _State) -> dict:
        if clock() - state["start"] >= limits.timeout_s:
            return {"result": _stopped(state, "timeout")}
        if state["cost"] >= limits.max_cost_usd:
            return {"result": _stopped(state, "max_cost")}
        if state["model_calls"] >= limits.max_steps:
            return {"result": _stopped(state, "max_steps")}

        conversation = state["conversation"]
        steps = list(state["steps"])
        cost = state["cost"]
        # One turn is one model call, however many providers it takes (docs/specs/agent-loop.md,
        # amendment 1): failover never spends steps.
        model_calls = state["model_calls"] + 1
        response = None
        for provider in providers:
            began = clock()
            retries = 0

            def count_retry() -> None:
                nonlocal retries
                retries += 1

            # Left out when None (docs/specs/ollama-local.md).
            extra = {}
            if provider.reasoning_effort is not None:
                extra["reasoning_effort"] = provider.reasoning_effort

            try:
                response = call_with_retry(
                    lambda: provider.client.chat.completions.create(
                        model=provider.model,
                        messages=list(conversation),
                        tools=schemas,
                        tool_choice="auto",
                        temperature=0,
                        **extra,
                    ),
                    on_retry=count_retry,
                )
            except Exception as exc:
                steps.append(
                    Step(
                        kind="model",
                        name=provider.model,
                        outcome="provider_error",
                        seconds=clock() - began,
                        detail=type(exc).__name__,
                        retries=retries,
                    )
                )
                continue
            steps.append(
                Step(
                    kind="model",
                    name=provider.model,
                    outcome="ok",
                    seconds=clock() - began,
                    cached_tokens=cached_prompt_tokens(getattr(response, "usage", None)),
                    retries=retries,
                )
            )
            cost += _call_cost(response, provider)
            break

        update: dict = {"steps": steps, "cost": cost, "model_calls": model_calls}
        if response is None:
            update["result"] = _stopped({**state, **update}, "provider_error")
            return update

        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            kept = state["kept"]
            answer = kept if kept is not None else (message.content or "").strip()
            update["result"] = AgentResult(
                answer=answer, stop_reason="answer", steps=steps, cost_usd=cost
            )
            return update

        call_dicts = [_tool_call_dict(call) for call in tool_calls]
        update["conversation"] = conversation + [
            {"role": "assistant", "content": message.content or "", "tool_calls": call_dicts}
        ]
        # Plain dicts, so that a checkpointer can save the state
        # (docs/specs/handoff-interrupt.md).
        update["pending"] = call_dicts
        return update

    def tools_node(state: _State) -> dict:
        conversation = list(state["conversation"])
        steps = list(state["steps"])
        read_external = state["read_external"]
        kept = state["kept"]
        failed = set(state["failed"])
        action_result = state["action_result"]
        rejected = state["rejected"]

        def update(result: AgentResult | None = None) -> dict:
            return {
                "conversation": conversation,
                "steps": steps,
                "read_external": read_external,
                "kept": kept,
                "failed": frozenset(failed),
                "action_result": action_result,
                "rejected": rejected,
                "pending": [],
                "result": result,
            }

        for call in map(_call_from_dict, state["pending"]):
            began = clock()
            outcome = _run_tool_call(call, tools_by_name, context, read_external, failed)
            if outcome.failed:
                failed.add(call.function.name)
            tool = tools_by_name.get(call.function.name)
            if tool is not None and tool.reads_external and outcome.outcome == "ok":
                read_external = True
            if tool is not None and tool.replaces_answer and outcome.outcome == "ok":
                kept = outcome.content
            if tool is not None and tool.side_effects and outcome.outcome == "ok":
                action_result = outcome.content
            conversation.append(
                {"role": "tool", "tool_call_id": call.id, "content": outcome.content}
            )
            steps.append(
                Step(
                    kind="tool",
                    name=call.function.name,
                    outcome=outcome.outcome,
                    seconds=clock() - began,
                    arguments=outcome.arguments,
                    detail=outcome.detail,
                )
            )
            if outcome.terminal:
                return update(
                    AgentResult(
                        answer=outcome.content,
                        stop_reason="terminal_tool",
                        steps=steps,
                        cost_usd=state["cost"],
                    )
                )
            # docs/specs/handoff-interrupt.md: with a thread id, the run pauses right after an
            # awaits_reply tool returns ok; later calls in the same response are not run.
            if (
                context.thread_id is not None
                and tool is not None
                and tool.awaits_reply
                and outcome.outcome == "ok"
            ):
                return update(
                    AgentResult(
                        answer=outcome.content,
                        stop_reason=AWAITING_PERSON,
                        steps=steps,
                        cost_usd=state["cost"],
                    )
                )
            if outcome.rejected:
                rejected += 1
                if rejected > limits.max_invalid_calls:
                    current = update()
                    return update(_stopped({**state, **current}, "invalid_calls"))
        return update()

    def person_node(state: _State) -> dict:
        # docs/specs/handoff-interrupt.md: the run waits here, saved by the checkpointer, until
        # resume() passes the person's reply. No model call, no tool.
        paused = state["result"]
        reply = interrupt(paused.answer)
        return {
            "result": AgentResult(
                answer=reply,
                stop_reason=PERSON_REPLIED,
                steps=list(paused.steps)
                + [Step(kind="person", name="support_team", outcome="ok", seconds=0.0)],
                cost_usd=paused.cost_usd,
            )
        }

    def after(state: _State) -> str:
        return "done" if state["result"] is not None else "next"

    def after_tools(state: _State) -> str:
        result = state["result"]
        if result is not None and result.stop_reason == AWAITING_PERSON:
            return "wait"
        return after(state)

    builder = StateGraph(_State)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_node("person", person_node)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", after, {"done": END, "next": "tools"})
    builder.add_conditional_edges(
        "tools", after_tools, {"done": END, "next": "model", "wait": "person"}
    )
    builder.add_edge("person", END)
    return builder.compile(checkpointer=checkpointer)


def run_agent(
    messages: list[dict],
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
    limits: Limits = Limits(),
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    """Same signature, types and behavior as app.agent.loop.run_agent."""
    # docs/specs/handoff-interrupt.md: only a run with a thread id is checkpointed, so only it
    # can pause.
    checkpointer = get_checkpointer() if context.thread_id is not None else None
    graph = build_graph(tools, providers, context, limits, clock, checkpointer)
    start = clock()
    initial: _State = {
        "start": start,
        "conversation": list(messages),  # a new list: the caller's is never touched
        "steps": [],
        "cost": 0.0,
        "model_calls": 0,
        "rejected": 0,
        "read_external": False,
        "kept": None,
        "failed": frozenset(),
        "action_result": None,
        "pending": [],
        "result": None,
    }
    # Each turn is two graph steps ("model", then "tools"), plus the "model" step that stops on
    # max_steps: the recursion limit is set so that only `limits` ever stop a run.
    recursion_limit = 2 * max(limits.max_steps, 0) + 10
    config: dict = {"recursion_limit": recursion_limit}
    if context.thread_id is not None:
        config["configurable"] = {"thread_id": context.thread_id}
    final = graph.invoke(initial, config=config)
    # A paused run stops before "person", with the awaiting_person result already in state.
    return final["result"]
