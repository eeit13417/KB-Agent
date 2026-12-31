"""Tools the agent can call: definition, schema and the errors a tool may raise.

Spec: docs/specs/agent-loop.md
"""

from collections.abc import Callable
from dataclasses import dataclass

import pydantic


class ToolError(Exception):
    """A tool failed in a way the model should hear about."""

    kind: str = "error"


class ToolTimeout(ToolError):
    kind = "timeout"


class ToolBadResponse(ToolError):
    kind = "bad_response"


class ToolPermissionDenied(ToolError):
    kind = "permission_denied"


@dataclass(frozen=True)
class AgentContext:
    user_id: int | None = None
    last_user_message: str = ""
    # docs/specs/handoff-interrupt.md: set when the run may pause for a person's reply
    thread_id: str | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[pydantic.BaseModel]
    handler: Callable[[pydantic.BaseModel, AgentContext], str]
    terminal: bool = False
    # docs/specs/agent-tool-guard.md: once a reads_external tool has returned in a request,
    # a side_effects tool may no longer run in it. Not shown to the model.
    reads_external: bool = False
    side_effects: bool = False
    # docs/specs/fedreg-reply-from-tool.md: once such a tool has returned ok, the run's answer
    # is its latest result unless a terminal tool ends the run. Not shown to the model.
    replaces_answer: bool = False
    # docs/specs/handoff-interrupt.md: with a thread id, the graph engine pauses after this tool
    # returns ok, until a person replies. Not shown to the model.
    awaits_reply: bool = False

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }
