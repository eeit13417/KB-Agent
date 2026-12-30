"""The second model provider: Gemini through its OpenAI-compatible endpoint
(docs/specs/gemini-fallback.md)."""

from functools import lru_cache

from openai import OpenAI

from app.config import settings

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def gemini_client() -> OpenAI | None:
    """The Gemini client, or None without GEMINI_API_KEY; the same object on every call."""
    if not settings.gemini_api_key:
        return None
    return _client(settings.gemini_api_key)


def cached_prompt_tokens(usage) -> int:
    """Prompt tokens the provider served from its cache: usage.prompt_tokens_details.cached_tokens,
    or 0 when any part of it is missing (docs/specs/prompt-caching.md). Never raises."""
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None)
    try:
        return int(cached) if cached is not None else 0
    except (TypeError, ValueError):
        return 0


def ollama_client() -> OpenAI:
    """The client for Ollama's OpenAI-compatible endpoint at settings.ollama_base_url; the same
    object on every call while the settings are unchanged (docs/specs/ollama-local.md)."""
    raise NotImplementedError


def local_mode() -> bool:
    """True when LLM_PROVIDER is "ollama" (docs/specs/ollama-local.md)."""
    raise NotImplementedError


@lru_cache(maxsize=1)
def _client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
