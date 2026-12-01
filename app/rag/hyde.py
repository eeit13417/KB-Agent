"""A hypothetical regulation-style passage to search with (HyDE).

Spec: docs/specs/current-rule-retrieval.md
"""

import logging

from app.config import settings  # noqa: F401  (used by the implementation)
from app.rag.generator import get_client  # noqa: F401  (imported by name so tests can patch it)

logger = logging.getLogger(__name__)

HYDE_PROMPT = """Write a short passage, two to four sentences, that would answer the question below as it would appear in U.S. federal labor regulations (29 CFR) or a Federal Register rule. Use the formal wording regulations use. If you do not know an exact figure or date, write a plausible placeholder; do not refuse. Output the passage only.

Question: {question}"""


def hypothetical_passage(question: str) -> str:
    """Spec: docs/specs/current-rule-retrieval.md"""
    raise NotImplementedError


def passage_or_none(question: str) -> str | None:
    """Spec: docs/specs/current-rule-retrieval.md"""
    raise NotImplementedError
