"""A hypothetical regulation-style passage to search with (HyDE).

Spec: docs/specs/current-rule-retrieval.md
"""

import logging

from app.config import settings
from app.llm import local_mode, ollama_client  # ollama_client by name, so tests can patch it
from app.rag.generator import get_client  # by name, so tests can patch it

logger = logging.getLogger(__name__)

HYDE_PROMPT = """Write a short passage, two to four sentences, that would answer the question below as it would appear in U.S. federal labor regulations (29 CFR) or a Federal Register rule. Use the formal wording regulations use. If you do not know an exact figure or date, write a plausible placeholder; do not refuse. Output the passage only.

Question: {question}"""


def hypothetical_passage(question: str) -> str:
    """A short regulation-style passage answering the question, used only to search.

    Errors from the client are raised unchanged.
    """
    client, model = _client_and_model()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": HYDE_PROMPT.format(question=question)}],
        temperature=0,
        max_completion_tokens=250,
        reasoning_effort="none",
    )
    content = response.choices[0].message.content
    return "" if content is None else content.strip()


def passage_or_none(question: str) -> str | None:
    """The passage, or None when it fails or is empty. Never raises, so a failed passage
    cannot fail a search."""
    try:
        passage = hypothetical_passage(question)
    except Exception:
        logger.warning("hypothetical passage failed; searching with the question only", exc_info=True)
        return None
    return passage or None


def _client_and_model():
    """The local model in local mode (docs/specs/ollama-local.md), Groq's otherwise."""
    if local_mode():
        return ollama_client(), settings.ollama_model
    return get_client(), settings.hyde_model
