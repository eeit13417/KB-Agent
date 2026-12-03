"""Find the chunks most similar in meaning to a question."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.ingest.embedder import embed_query
from app.models import CURRENT, LIVE_STATUSES, RULEMAKING, Chunk, Document
from app.rag.hyde import passage_or_none
from app.rag.ranking import (
    CANDIDATE_POOL,
    append_extra,
    is_proposed_rule,
    prefer_regulations,
    rank,
)
from app.rag.versions import Scope, search_scope, title_matches_year


@dataclass(frozen=True)
class RetrievedChunk:
    title: str
    chapter: str | None
    article_no: str
    content: str
    source_url: str
    distance: float
    status: str

    @property
    def citation(self) -> str:
        return f"{self.title} {self.article_no}"


def search(
    session: Session,
    query: str,
    top_k: int | None = None,
    include_history: bool | None = None,
) -> list[RetrievedChunk]:
    """The chunks closest in meaning to the query, then up to hyde_extra chunks closest to a
    hypothetical passage answering it (docs/specs/current-rule-retrieval.md).

    Documents in force or in rulemaking are always searched. Past CFR editions and
    enacting laws are added when the query's wording asks about the past (or when
    include_history is True); if it names years, only those years' editions and laws.
    Within that scope the CANDIDATE_POOL closest chunks are re-ranked so that, unless the
    query is about rulemaking, regulation sections win over nearly-as-close rulemaking text.
    For questions about today's rules, proposed rules are left out: they are not law.
    """
    scope = search_scope(query, include_history)
    current_rule = prefer_regulations(query)

    excluded = _proposed_documents(session) if current_rule else []
    candidates = _closest(session, embed_query(query), scope, excluded=excluded)
    question_chunks = rank(candidates, query, top_k or settings.top_k)

    if settings.hyde_extra <= 0:
        return question_chunks
    passage = passage_or_none(query)
    if passage is None:
        return question_chunks
    # For today's rules the passage searches only the regulation text in force.
    nearby = _closest(session, embed_query(passage), scope, current_only=current_rule)
    # Ranked with the user's question, so the rulemaking test never reads the passage.
    passage_chunks = rank(nearby, query, CANDIDATE_POOL)
    return append_extra(question_chunks, passage_chunks, settings.hyde_extra)


def _closest(
    session: Session,
    vector,
    scope: Scope,
    current_only: bool = False,
    excluded: list[int] | None = None,
) -> list[RetrievedChunk]:
    """The CANDIDATE_POOL chunks closest to the vector, within the scope (or, when
    current_only, among documents in force), leaving out the excluded documents."""
    distance = Chunk.embedding.cosine_distance(vector)
    statement = (
        select(
            Document.title,
            Chunk.chapter,
            Chunk.article_no,
            Chunk.content,
            Document.source_url,
            distance.label("distance"),
            Document.status,
        )
        .select_from(Chunk)
        .join(Chunk.document)
    )
    if current_only:
        statement = statement.where(Document.status == CURRENT)
    elif not scope.include_history:
        statement = statement.where(Document.status.in_(LIVE_STATUSES))
    elif scope.years:
        statement = statement.where(
            Document.status.in_(LIVE_STATUSES)
            | Document.id.in_(_past_documents_of(session, scope.years))
        )
    if excluded:
        statement = statement.where(Document.id.not_in(excluded))
    rows = session.execute(statement.order_by(distance).limit(CANDIDATE_POOL))
    return [RetrievedChunk(*row) for row in rows]


def _proposed_documents(session: Session) -> list[int]:
    """Ids of the proposed Federal Register rules."""
    rows = session.execute(
        select(Document.id, Document.title).where(Document.status == RULEMAKING)
    )
    return [doc_id for doc_id, title in rows if is_proposed_rule(title)]


def _past_documents_of(session: Session, years: tuple[int, ...]) -> list[int]:
    """Ids of the past editions and enacting laws whose title names one of the years."""
    rows = session.execute(
        select(Document.id, Document.title).where(Document.status.not_in(LIVE_STATUSES))
    )
    return [
        doc_id for doc_id, title in rows if any(title_matches_year(title, y) for y in years)
    ]
