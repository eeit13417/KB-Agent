"""A hand-written agent loop: model calls, tool calls, limits and provider fallback.

Spec: docs/specs/agent-loop.md
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pydantic

from app.agent.tools import AgentContext, Tool, ToolError
from app.llm import cached_prompt_tokens
from app.retry import call_with_retry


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
    # Price of cached input tokens; None prices them at input_per_million (docs/specs/prompt-caching.md)
    cached_input_per_million: float | None = None
    # Sent as reasoning_effort on every model call when not None (docs/specs/ollama-local.md)
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class Step:
    kind: str  # "model" or "tool"
    name: str  # the provider's model, or the tool name as the model gave it
    outcome: str
    seconds: float
    arguments: dict | None = None  # tool steps: parsed arguments, when they parsed
    detail: str = ""
    cached_tokens: int | None = None  # ok model steps: cached prompt tokens (docs/specs/prompt-caching.md)
    retries: int = 0  # model steps: retries made for this call (docs/specs/llm-retry.md)


@dataclass(frozen=True)
class AgentResult:
    answer: str
    stop_reason: str
    steps: list[Step]
    cost_usd: float

    @property
    def reply_model(self) -> str | None:
        """The model of the last model call that worked, which wrote the reply when
        stop_reason is "answer"; None when none worked (docs/specs/agent-trace-model.md)."""
        for step in reversed(self.steps):
            if step.kind == "model" and step.outcome == "ok":
                return step.name
        return None


STOPPED_ANSWER = "I couldn't finish this request. Please try again, or ask to talk to a person."


def run_agent(
    messages: list[dict],
    tools: list[Tool],
    providers: list[Provider],
    context: AgentContext,
    limits: Limits = Limits(),
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    start = clock()
    conversation = list(messages)  # a new list: appending never touches the caller's
    schemas = [t.schema() for t in tools]
    tools_by_name = {t.name: t for t in tools}
    steps: list[Step] = []
    cost = 0.0
    model_calls = 0
    rejected = 0
    # docs/specs/agent-tool-guard.md: set once a reads_external tool returns ok in this request.
    read_external = False
    # docs/specs/fedreg-reply-from-tool.md: the latest ok result of a replaces_answer tool, which
    # becomes the answer unless a terminal tool ends the run.
    kept: str | None = None
    # docs/specs/agent-tool-failure.md: names of tools whose handler raised in this request.
    failed: set[str] = set()
    # docs/specs/agent-tool-failure-2.md: the latest ok result of a side_effects tool, the answer
    # when the loop stops on a limit and no replaces_answer content was kept.
    action_result: str | None = None

    def stopped(reason: str) -> AgentResult:
        if kept is not None:
            answer = kept
        elif action_result is not None:
            answer = action_result
        else:
            answer = STOPPED_ANSWER
        return AgentResult(answer=answer, stop_reason=reason, steps=steps, cost_usd=cost)

    while True:
        if clock() - start >= limits.timeout_s:
            return stopped("timeout")
        if cost >= limits.max_cost_usd:
            return stopped("max_cost")
        if model_calls >= limits.max_steps:
            return stopped("max_steps")

        # One turn is one model call, however many providers it takes (docs/specs/agent-loop.md,
        # amendment 1): failover never spends steps or runs past max_steps.
        model_calls += 1
        response = None
        for provider in providers:
            began = clock()
            # Failover happens only once this provider's retries are used up, or its error is
            # not retryable (docs/specs/llm-retry.md).
            retries = 0

            def count_retry() -> None:
                nonlocal retries
                retries += 1

            # Left out when None, so calls to Groq and Gemini are unchanged (docs/specs/ollama-local.md).
            extra = {}
            if provider.reasoning_effort is not None:
                extra["reasoning_effort"] = provider.reasoning_effort

            try:
                response = call_with_retry(
                    lambda: provider.client.chat.completions.create(
                        model=provider.model,
                        messages=list(conversation),  # a snapshot: the loop keeps appending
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
        if response is None:
            return stopped("provider_error")

        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            answer = kept if kept is not None else (message.content or "").strip()
            return AgentResult(answer=answer, stop_reason="answer", steps=steps, cost_usd=cost)

        conversation.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [_tool_call_dict(call) for call in tool_calls],
            }
        )

        for call in tool_calls:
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
                return AgentResult(
                    answer=outcome.content, stop_reason="terminal_tool", steps=steps, cost_usd=cost
                )
            if outcome.rejected:
                rejected += 1
                if rejected > limits.max_invalid_calls:
                    return stopped("invalid_calls")


def _tool_call_dict(call: Any) -> dict:
    """A tool call as sent back on the next turn. Gemini 3 needs its extra_content (a thought
    signature) returned unchanged (docs/specs/gemini-fallback.md); Groq has none."""
    entry = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }
    extra_content = getattr(call, "extra_content", None)
    if extra_content is not None:
        entry["extra_content"] = extra_content
    return entry


def _call_cost(response: Any, provider: Provider) -> float:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0.0
    # Cached prompt tokens at the cached price, or in full when the provider has none
    # (docs/specs/prompt-caching.md).
    cached = min(cached_prompt_tokens(usage), usage.prompt_tokens)
    cached_price = provider.cached_input_per_million
    if cached_price is None:
        cached_price = provider.input_per_million
    return (
        (usage.prompt_tokens - cached) * provider.input_per_million / 1e6
        + cached * cached_price / 1e6
        + usage.completion_tokens * provider.output_per_million / 1e6
    )


@dataclass(frozen=True)
class _CallOutcome:
    content: str
    outcome: str
    arguments: dict | None = None
    detail: str = ""
    rejected: bool = False
    terminal: bool = False
    failed: bool = False  # the handler was called and raised


def _error(kind: str, message: str) -> str:
    return json.dumps({"error": kind, "message": message})


# docs/specs/agent-tool-failure.md: the reply to a call of a tool that failed earlier in the request.
UNAVAILABLE_MESSAGE = (
    "This tool failed earlier in this request and is not called again. "
    "Use another tool, or reply."
)

NOT_ALLOWED_MESSAGE = (
    "This action is not allowed after reading external content in this request. "
    "Only the user can ask for it."
)


def _run_tool_call(
    call: Any,
    tools_by_name: dict[str, Tool],
    context: AgentContext,
    read_external: bool,
    failed: set[str],
) -> _CallOutcome:
    """Handle one tool call; never raises.

    After external content was read in this request, a side_effects tool is refused without
    running, so a tool result cannot trigger an action (docs/specs/agent-tool-guard.md).
    A tool whose handler raised earlier in this request is refused without running, whatever
    the arguments (docs/specs/agent-tool-failure.md).
    """
    name = call.function.name
    raw = call.function.arguments

    try:
        parsed = json.loads(raw)
        json_ok = True
    except (TypeError, ValueError):
        parsed = None
        json_ok = False
    arguments = parsed if isinstance(parsed, dict) else None

    tool = tools_by_name.get(name)
    if tool is None:
        return _CallOutcome(
            content=_error("unknown_tool", f"No tool named {name}."),
            outcome="unknown_tool",
            arguments=arguments,
            rejected=True,
        )

    if not json_ok:
        return _CallOutcome(
            content=_error("invalid_arguments", "The arguments are not valid JSON."),
            outcome="invalid_arguments",
            rejected=True,
        )
    try:
        args = tool.args_model.model_validate(parsed)
    except pydantic.ValidationError as exc:
        return _CallOutcome(
            content=_error("invalid_arguments", _describe_validation_error(exc)),
            outcome="invalid_arguments",
            arguments=arguments,
            rejected=True,
        )

    if read_external and tool.side_effects:
        return _CallOutcome(
            content=_error("not_allowed", NOT_ALLOWED_MESSAGE),
            outcome="not_allowed",
            arguments=arguments,
            rejected=True,
        )

    if name in failed:
        return _CallOutcome(
            content=_error("unavailable", UNAVAILABLE_MESSAGE),
            outcome="unavailable",
            arguments=arguments,
            rejected=True,
        )

    try:
        result = tool.handler(args, context)
    except ToolError as exc:
        return _CallOutcome(
            content=_error(exc.kind, str(exc)),
            outcome=exc.kind,
            arguments=arguments,
            failed=True,
        )
    except Exception as exc:
        return _CallOutcome(
            content=_error("error", "The tool failed."),
            outcome="error",
            arguments=arguments,
            detail=type(exc).__name__,
            failed=True,
        )
    return _CallOutcome(content=result, outcome="ok", arguments=arguments, terminal=tool.terminal)


def _describe_validation_error(exc: pydantic.ValidationError) -> str:
    """One clause per failing field, e.g. `text: String should have at least 1 character`."""
    parts = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"]) or "(arguments)"
        parts.append(f"{field}: {error['msg']}")
    return "Invalid arguments: " + "; ".join(parts) + "."
