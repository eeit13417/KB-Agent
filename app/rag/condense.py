"""Rewrite a follow-up question so that it stands alone, before searching.

Spec: docs/specs/multi-turn.md
"""

import logging

from app.config import settings  # noqa: F401
from app.rag.generator import get_client  # noqa: F401  (imported by name so tests can patch it)

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """Rewrite the user's last question so that it can be understood without the conversation before it. Replace words such as "it", "they", "them" and "that" with what they refer to in the conversation. Keep the user's own wording otherwise. Do not answer the question and do not add facts. If the question already stands alone, return it unchanged. Output the rewritten question only.

Conversation:
{conversation}

Last question: {question}"""

MAX_QUESTION_CHARS: int = 500


def rewrite_question(question: str, previous: list[str]) -> str:
    raise NotImplementedError


def standalone_question(question: str, previous: list[str]) -> str:
    raise NotImplementedError
