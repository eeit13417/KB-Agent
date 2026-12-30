"""One JSON line per /chat request: what was asked, found, answered, how long and how costly.

Spec: docs/specs/chat-trace.md
"""

import dataclasses
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.rag import generator

logger = logging.getLogger(__name__)


@dataclass
class ChatTrace:
    request_id: str
    timestamp: str
    user_id: int
    question: str | None
    question_chars: int
    include_history: bool
    about_rulemaking: bool
    sources: list[dict]
    model: str
    prompt_version: str
    top_k: int
    retrieval_ms: int
    first_token_ms: int | None
    total_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    llm_queue_ms: int | None
    cost_usd: float | None
    declined: bool
    answer_chars: int
    error: str | None
    # Follow-up questions (docs/specs/multi-turn.md)
    previous_questions: int = 0
    rewritten: bool = False
    rewrite_ms: int | None = None
    standalone_question: str | None = None
    # Routing (docs/specs/agent-chat.md)
    route: str | None = None  # "rag" or "agent"
    route_ms: int | None = None
    agent_steps: list[dict] | None = None  # {"kind", "name", "outcome", "ms"}; no arguments
    agent_stop_reason: str | None = None
    # Links replaced in the reply (docs/specs/answer-link-filter.md)
    links_removed: int = 0
    # Cached prompt tokens of the answer (docs/specs/prompt-caching.md)
    cached_tokens: int | None = None
    # Phone numbers replaced in the reply (docs/specs/phone-filter.md)
    phones_removed: int = 0
    # Retries of LLM calls, routing and answer together (docs/specs/llm-retry.md)
    llm_retries: int = 0


def prompt_version() -> str:
    """A version that changes with every edit of the system prompt."""
    # Read through the module so the current prompt is hashed, not one captured at import.
    return hashlib.sha256(generator.SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


def cost_usd(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    model: str | None = None,
    cached_tokens: int | None = None,
) -> float | None:
    """The answer's price in USD at the configured per-million-token prices: Gemini's for the
    Gemini model, nothing for the local Ollama model, Groq's otherwise
    (docs/specs/gemini-fallback.md, docs/specs/ollama-local.md). On Groq, cached prompt
    tokens are priced at the cached-input price; Gemini ignores them
    (docs/specs/prompt-caching.md)."""
    if prompt_tokens is None or completion_tokens is None:
        return None
    if model is not None and model == settings.ollama_model:
        return 0.0  # the local model runs on this machine (docs/specs/ollama-local.md)
    if model is not None and model == settings.gemini_model:
        return (
            prompt_tokens * settings.gemini_input_per_million / 1e6
            + completion_tokens * settings.gemini_output_per_million / 1e6
        )
    cached = min(cached_tokens or 0, prompt_tokens)
    return (
        (prompt_tokens - cached) * settings.input_per_million / 1e6
        + cached * settings.cached_input_per_million / 1e6
        + completion_tokens * settings.output_per_million / 1e6
    )


def to_json_line(trace: ChatTrace) -> str:
    """The trace as one line of JSON, keys in field order, without a trailing newline."""
    # json.dumps escapes newlines inside strings, so the line never contains one.
    return json.dumps(dataclasses.asdict(trace), ensure_ascii=False)


def write_trace(trace: ChatTrace) -> None:
    """Print the trace to stdout (Cloud Logging) and append it to settings.trace_file if set.

    Never raises: a trace that cannot be written must not fail the request.
    """
    try:
        line = to_json_line(trace)
    except Exception:
        logger.warning("could not serialize trace %s", trace.request_id, exc_info=True)
        return

    try:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except Exception:
        logger.warning("could not write trace %s to stdout", trace.request_id, exc_info=True)

    if not settings.trace_file:
        return
    try:
        path = Path(settings.trace_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        logger.warning(
            "could not append trace %s to %s", trace.request_id, settings.trace_file, exc_info=True
        )
