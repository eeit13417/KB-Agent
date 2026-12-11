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


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[pydantic.BaseModel]
    handler: Callable[[pydantic.BaseModel, AgentContext], str]
    terminal: bool = False

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }
