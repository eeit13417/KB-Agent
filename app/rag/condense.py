"""Rewrite a follow-up question so that it stands alone, before searching.

Spec: docs/specs/multi-turn.md
"""

import logging

from app.config import settings
from app.llm import local_mode, ollama_client  # ollama_client by name, so tests can patch it
from app.rag.generator import get_client  # by name, so tests can patch it

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """Rewrite the user's last question so that it can be understood without the conversation before it. Replace words such as "it", "they", "them" and "that" with what they refer to in the conversation. Keep the user's own wording otherwise. Do not answer the question and do not add facts. If the question already stands alone, return it unchanged. Output the rewritten question only.

Conversation:
{conversation}

Last question: {question}"""

MAX_QUESTION_CHARS: int = 500


def rewrite_question(question: str, previous: list[str]) -> str:
    """The question rewritten to stand alone, given the previous questions (oldest first).

    Only the last settings.history_turns previous questions are sent. Errors from the client
    are raised unchanged.
    """
    recent = previous[-settings.history_turns:] if settings.history_turns > 0 else []
    conversation = "\n".join(f"User: {item}" for item in recent)
    client, model = _client_and_model()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": REWRITE_PROMPT.format(conversation=conversation, question=question),
            }
        ],
        temperature=0,
        max_completion_tokens=200,
        reasoning_effort="none",
    )
    content = response.choices[0].message.content
    return "" if content is None else content.strip()


def standalone_question(question: str, previous: list[str]) -> str:
    """The question to search and answer with. Never raises.

    Without previous questions, the question itself, with no model call. Otherwise the
    rewrite, unless it fails, is empty or is longer than MAX_QUESTION_CHARS: then the user's
    own words, so a failed rewrite never fails a question.
    """
    if not previous:
        return question
    try:
        rewrite = rewrite_question(question, previous)
    except Exception:
        logger.warning("question rewrite failed; using the question as asked", exc_info=True)
        return question
    rewrite = rewrite.strip()
    if not rewrite or len(rewrite) > MAX_QUESTION_CHARS:
        return question
    return rewrite


def _client_and_model():
    """The local model in local mode (docs/specs/ollama-local.md), Groq's otherwise."""
    if local_mode():
        return ollama_client(), settings.ollama_model
    return get_client(), settings.rewrite_model
