"""Turn retrieved chunks into a streamed, cited answer."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from groq import Groq

from app.config import settings
from app.llm import cached_prompt_tokens, gemini_client, local_mode, ollama_client
from app.retry import call_with_retry, with_client_options

if TYPE_CHECKING:
    # Type hints only: the retriever imports app.rag.hyde, which imports get_client from
    # here, so a runtime import would be a cycle.
    from app.rag.retriever import RetrievedChunk

SYSTEM_PROMPT = """You are a support assistant for U.S. federal labor regulations.

Rules:
1. Answer only from the excerpts provided. Do not use any other knowledge.
2. After every claim, cite its excerpt using the label shown in square brackets,
   for example (29 CFR Part 785 § 785.11).
3. If the excerpts are not enough to answer, reply exactly: "I couldn't find this in the
   knowledge base." Do not guess.
4. Write in plain English. Give the conclusion first, then the supporting rules."""

NO_ANSWER = "I couldn't find this in the knowledge base."



def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    context = "\n\n".join(f"[{c.citation}]\n{c.content}" for c in chunks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},

    ]


@lru_cache(maxsize=1)
def get_client() -> Groq:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return Groq(api_key=settings.groq_api_key)


@dataclass
class AnswerStats:
    """Token usage of one answer, filled in by stream_answer (docs/specs/chat-trace.md)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    queue_seconds: float | None = None
    # The model that gave the answer (docs/specs/gemini-fallback.md)
    model: str | None = None
    # Cached prompt tokens of the answer (docs/specs/prompt-caching.md)
    cached_tokens: int | None = None
    # Retries before the answer began, over both providers (docs/specs/llm-retry.md)
    retries: int = 0


def stream_answer(
    question: str, chunks: list[RetrievedChunk], stats: AnswerStats | None = None
) -> Iterator[str]:
    if settings.llm_provider not in ("groq", "ollama"):
        raise ValueError(f"unsupported LLM_PROVIDER: {settings.llm_provider}")

    # Nothing retrieved means nothing to ground an answer on; don't spend quota asking.
    if not chunks:
        yield NO_ANSWER
        return

    messages = build_messages(question, chunks)
    if local_mode():
        # The local model alone, with no cloud fallback: an error is raised as it is
        # (docs/specs/ollama-local.md). ollama_client() already has max_retries=0 and the
        # Ollama timeout; thinking is off for answers.
        yield from _stream_with_usage(
            ollama_client(), settings.ollama_model, messages, stats, reasoning_effort="none"
        )
        return

    # Groq first. If it fails before any text, Gemini answers instead (when its key is set);
    # a half-written answer is never restarted (docs/specs/gemini-fallback.md).
    yielded = False
    try:
        # Only creating the stream is retried; an error while reading it is not
        # (docs/specs/llm-retry.md).
        client = with_client_options(get_client())
        stream = call_with_retry(
            lambda: client.chat.completions.create(
                model=settings.groq_model,
                messages=messages,
                stream=True,
                temperature=0.2,
            ),
            on_retry=lambda: _count_retry(stats),
        )
        for chunk in stream:
            # Groq sends token usage on the last chunk only.
            usage = getattr(chunk, "usage", None)
            if stats is not None and usage is not None:
                stats.prompt_tokens = usage.prompt_tokens
                stats.completion_tokens = usage.completion_tokens
                stats.queue_seconds = usage.queue_time
                stats.cached_tokens = cached_prompt_tokens(usage)
            text = chunk.choices[0].delta.content if chunk.choices else None
            if text:
                if not yielded and stats is not None:
                    stats.model = settings.groq_model
                yielded = True
                yield text
    except Exception as groq_error:
        if yielded:
            raise
        gemini = gemini_client()
        if gemini is None:
            raise
        if stats is not None:
            # Nothing Groq reported belongs to the answer the user gets.
            stats.prompt_tokens = stats.completion_tokens = stats.queue_seconds = None
            stats.cached_tokens = None
        try:
            for text in _stream_gemini(gemini, messages, stats):
                yielded = True
                yield text
        except Exception as gemini_error:
            if yielded:
                raise  # Gemini failed after its text began: that error, not Groq's
            raise groq_error from gemini_error


def _count_retry(stats: AnswerStats | None) -> None:
    if stats is not None:
        stats.retries += 1


def _stream_gemini(client, messages: list[dict[str, str]], stats: AnswerStats | None) -> Iterator[str]:
    return _stream_with_usage(with_client_options(client), settings.gemini_model, messages, stats)


def _stream_with_usage(
    client, model: str, messages: list[dict[str, str]], stats: AnswerStats | None, **extra
) -> Iterator[str]:
    """Stream an answer from an OpenAI-compatible endpoint that reports usage on a final chunk
    (Gemini, Ollama), filling `stats`. Only creating the stream is retried."""
    stream = call_with_retry(
        lambda: client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.2,
            stream_options={"include_usage": True},
            **extra,
        ),
        on_retry=lambda: _count_retry(stats),
    )
    for chunk in stream:
        usage = getattr(chunk, "usage", None)
        if stats is not None and usage is not None:
            stats.prompt_tokens = usage.prompt_tokens
            stats.completion_tokens = usage.completion_tokens
            stats.cached_tokens = cached_prompt_tokens(usage)
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            if stats is not None:
                stats.model = model
            yield text
