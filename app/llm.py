"""The second model provider: Gemini through its OpenAI-compatible endpoint
(docs/specs/gemini-fallback.md)."""

from openai import OpenAI

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def gemini_client() -> OpenAI | None:
    raise NotImplementedError
