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


@lru_cache(maxsize=1)
def _client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
