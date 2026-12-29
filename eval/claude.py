"""Claude as a third answer model, for the evaluation only.

Spec: docs/specs/claude-comparison.md

The only module that calls Claude. It uses the official `anthropic` SDK (a dev dependency,
not in the production image); nothing under app/ imports it.
"""


def to_claude_request(messages: list[dict]) -> dict:
    raise NotImplementedError


def claude_client():
    raise NotImplementedError


def claude_answer(messages: list[dict], *, client=None) -> dict:
    raise NotImplementedError
