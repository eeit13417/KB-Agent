"""Claude as a third answer model, for the evaluation only.

Spec: docs/specs/claude-comparison.md

The only module that calls Claude. It uses the official `anthropic` SDK (a dev dependency,
not in the production image); nothing under app/ imports it.
"""

import anthropic

from app.config import settings

_client: anthropic.Anthropic | None = None


def to_claude_request(messages: list[dict]) -> dict:
    """Turn OpenAI-style messages into Claude's top-level `system` and `messages`."""
    system: list[str] = []
    turns: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            system.append(message["content"])
        elif role in ("user", "assistant"):
            turns.append({"role": role, "content": message["content"]})
        else:
            raise ValueError(f"unsupported message role for Claude: {role!r}")
    request: dict = {"messages": turns}
    if system:
        request["system"] = "\n\n".join(system)
    return request


def claude_client() -> anthropic.Anthropic:
    """One client, created on first use. An empty key lets the SDK find credentials itself."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    return _client


def _count(usage, name: str) -> int:
    return getattr(usage, name, None) or 0


def claude_answer(messages: list[dict], *, client=None) -> dict:
    """One answer from Claude, with its token counts. A refusal is recorded, not rescued."""
    client = client or claude_client()
    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=16000,
        output_config={"effort": settings.claude_effort},
        **to_claude_request(messages),
    )
    stop_reason = str(response.stop_reason)
    text = "" if stop_reason == "refusal" else "".join(
        block.text for block in response.content if block.type == "text"
    )
    usage = response.usage
    cached = _count(usage, "cache_read_input_tokens")
    return {
        "text": text,
        "prompt_tokens": _count(usage, "input_tokens") + cached + _count(usage, "cache_creation_input_tokens"),
        "completion_tokens": _count(usage, "output_tokens"),
        "cached_tokens": cached,
        "stop_reason": stop_reason,
    }
