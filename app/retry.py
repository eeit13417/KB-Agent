"""Retries with exponential backoff for the LLM calls a user waits for.

Spec: docs/specs/llm-retry.md
"""

import random
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def is_retryable(exc: BaseException) -> bool:
    raise NotImplementedError


def retry_delay(retry: int, retry_after: float | None, rand: float) -> float | None:
    raise NotImplementedError


def call_with_retry(
    call: Callable[[], T],
    *,
    on_retry: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
) -> T:
    raise NotImplementedError


def client_options() -> dict:
    raise NotImplementedError
