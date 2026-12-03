"""Rank the regulation above rulemaking text for questions about today's rules.

Spec: docs/specs/prefer-regulations.md
"""

import re
from collections.abc import Sequence
from typing import Protocol, TypeVar

from app.models import RULEMAKING
from app.rag.versions import needs_history

RULEMAKING_PENALTY: float = 0.1
CANDIDATE_POOL: int = 50

# Words and phrases that mark a question as being about rulemaking. Matched as whole
# words, case-insensitively; "rule" is the singular only ("rules" means a past edition).
_RULEMAKING_TERMS = (
    "rulemaking",
    "rule",
    "proposal",
    "proposed",
    "proposes",
    "FR Doc",
    "Federal Register",
    "comment",
    "comments",
    "vacate",
    "vacated",
    "rescind",
    "rescinded",
    "pending",
    "technical amendment",
    "final approval",
    "take effect",
    "takes effect",
    "took effect",
)

_RULEMAKING_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(r"\s+".join(map(re.escape, term.split())) for term in _RULEMAKING_TERMS)
    + r")(?!\w)",
    re.IGNORECASE,
)


class _Ranked(Protocol):
    distance: float
    status: str


T = TypeVar("T", bound=_Ranked)


def about_rulemaking(question: str) -> bool:
    """Whether the question's wording asks about rulemaking rather than today's rules."""
    return _RULEMAKING_PATTERN.search(question) is not None


def adjusted_distance(distance: float, status: str, prefer_regulations: bool) -> float:
    """The distance used for ranking: rulemaking chunks are pushed back when preferring
    regulations."""
    if prefer_regulations and status == RULEMAKING:
        return distance + RULEMAKING_PENALTY
    return distance


def prefer_regulations(question: str) -> bool:
    """Whether the question asks about today's rules: neither about rulemaking nor about a
    past version (amendment 1 of docs/specs/prefer-regulations.md)."""
    return not about_rulemaking(question) and not needs_history(question)


def is_proposed_rule(title: str) -> bool:
    """Whether the document title is that of a proposed Federal Register rule."""
    return "(Proposed rule," in title


def append_extra(base: Sequence[T], extra: Sequence[T], n: int) -> list[T]:
    """base in order, then the first n chunks of extra not equal to one already in the
    result. Neither input is modified; the same objects are returned."""
    result = list(base)
    added = 0
    for chunk in extra:
        if added >= n:
            break
        if chunk not in result:
            result.append(chunk)
            added += 1
    return result


def rank(chunks: Sequence[T], question: str, top_k: int) -> list[T]:
    """The top_k chunks by adjusted distance (stable), as the same unchanged objects."""
    # Rulemaking text is the evidence of how a rule changed, so questions about past
    # versions keep it in place too (amendment 1).
    prefer = prefer_regulations(question)
    ordered = sorted(
        chunks,
        key=lambda c: adjusted_distance(c.distance, c.status, prefer),
    )
    return ordered[:top_k]
