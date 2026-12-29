"""Retries with exponential backoff for the LLM calls a user waits for.

Spec: docs/specs/llm-retry.md
"""

import math
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

import groq
import openai

from app.config import settings

T = TypeVar("T")

_CONNECTION_ERRORS = (groq.APIConnectionError, openai.APIConnectionError)  # timeouts included
_STATUS_ERRORS = (groq.APIStatusError, openai.APIStatusError)
_RETRYABLE_STATUSES = {408, 409, 429}


def is_retryable(exc: BaseException) -> bool:
    """Connection errors, timeouts, and HTTP 408, 409, 429 or 5xx from the Groq or OpenAI SDK."""
    if isinstance(exc, _CONNECTION_ERRORS):
        return True
    if isinstance(exc, _STATUS_ERRORS):
        return exc.status_code in _RETRYABLE_STATUSES or exc.status_code >= 500
    return False


def retry_delay(retry: int, retry_after: float | None, rand: float) -> float | None:
    """Seconds to wait before retry number `retry` (from 1), or None to stop retrying."""
    cap = settings.llm_retry_max_s
    if retry_after is not None and retry_after > 0:
        # The provider asked for a wait: honour it if it is short, else let the fallback answer.
        return retry_after if retry_after <= cap else None
    # Jitter only shortens the wait, by at most a quarter.
    return min(settings.llm_retry_base_s * 2 ** (retry - 1), cap) * (1 - 0.25 * rand)


def call_with_retry(
    call: Callable[[], T],
    *,
    on_retry: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
) -> T:
    """Call `call()`, retrying retryable errors at most settings.llm_max_retries times.

    The exception raised is always the last one, unchanged.
    """
    retries = 0
    while True:
        try:
            return call()
        except Exception as exc:
            if not is_retryable(exc) or retries >= settings.llm_max_retries:
                raise
            delay = retry_delay(retries + 1, _retry_after(exc), rand())
            if delay is None:
                raise
            retries += 1
            if on_retry is not None:
                on_retry()
            sleep(delay)


def client_options() -> dict:
    """Options for client.with_options(): our retries replace the SDK's, with a per-attempt timeout."""
    return {"max_retries": 0, "timeout": settings.llm_timeout_s}


def with_client_options(client: Any) -> Any:
    """`client.with_options(**client_options())`, or the client as it is when it has no
    with_options (fake clients in tests)."""
    with_options = getattr(client, "with_options", None)
    if with_options is None:
        return client
    return with_options(**client_options())


def _retry_after(exc: BaseException) -> float | None:
    """The Retry-After header in seconds, when the error has a response and it is a number."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(seconds) else seconds
