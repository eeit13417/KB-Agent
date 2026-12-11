import json
import logging
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone

import groq
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.models import User
from app.api.deps import get_db, get_current_user
from app.api.streaming import ClosingStreamingResponse
from app.config import settings
from app.limits import LimitExceeded, admit, settle
from app.agent.router import Route, build_tools, default_providers, route_message  # noqa: F401  (used from docs/specs/agent-chat.md)
from app.rag.condense import standalone_question
from app.rag.generator import NO_ANSWER, AnswerStats, stream_answer
from app.rag.ranking import about_rulemaking
from app.rag.retriever import search
from app.rag.versions import search_scope
from app.schemas import Citation, ChatRequest
from app.trace import ChatTrace, cost_usd, prompt_version, write_trace

logger = logging.getLogger(__name__)

router = APIRouter()

BUSY_MESSAGE = "The assistant is busy right now. Please try again in a few minutes."
ERROR_MESSAGE = "Something went wrong while answering. Please try again."


def user_error_message(exc: Exception) -> str:
    """The message shown to the user when answering fails.

    Never includes the exception's own text: provider messages carry account details
    (the Groq organization id) and are not written for users.
    """
    if isinstance(exc, groq.RateLimitError):
        return BUSY_MESSAGE
    return ERROR_MESSAGE


def sse(payload: dict) -> str:
    # Answers contain newlines, which would break raw SSE framing, so send JSON.
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _utc_timestamp(at: datetime) -> str:
    # ISO 8601 with milliseconds and Z, for example 2026-11-27T08:15:02.123Z
    return at.strftime("%Y-%m-%dT%H:%M:%S.") + f"{at.microsecond // 1000:03d}Z"


@router.post("/chat")
def chat(request: ChatRequest, session: Session = Depends(get_db), user: User = Depends(get_current_user)) -> ClosingStreamingResponse:
    arrived = time.perf_counter()
    arrived_at = datetime.now(timezone.utc)
    request_id = uuid.uuid4().hex
    question = request.question
    # Read before admit: its rollback expires the user object.
    user_id = user.id

    try:
        record_id = admit(session, user_id)
    except LimitExceeded as exc:
        rejection = exc.rejection
        logger.warning("Request of user %s rejected with status %s", user_id, rejection.status_code)
        raise HTTPException(
            rejection.status_code,
            rejection.message,
            {"Retry-After": str(rejection.retry_after)},
        ) from exc

    # A follow-up is rewritten to stand alone; the rewrite is what is searched and answered.
    previous = request.previous_questions
    rewrite_started = time.perf_counter()
    query = standalone_question(question, previous)
    rewrite_ms = _ms(time.perf_counter() - rewrite_started) if previous else None
    rewritten = query != question

    # Retrieve before streaming starts, so the database session is done being used
    # by the time the response body begins.
    search_started = time.perf_counter()
    chunks = search(session, query)
    retrieval_ms = _ms(time.perf_counter() - search_started)
    citations = [
        Citation(
            title=c.title,
            article_no=c.article_no,
            chapter=c.chapter,
            source_url=c.source_url,
            distance=c.distance,
        )
        for c in chunks
    ]

    def build_trace(answer: str, first_token_ms: int | None, stats: AnswerStats, error: str | None) -> ChatTrace:
        return ChatTrace(
            request_id=request_id,
            timestamp=_utc_timestamp(arrived_at),
            user_id=user_id,
            question=question if settings.trace_questions else None,
            question_chars=len(question),
            include_history=search_scope(query).include_history,
            about_rulemaking=about_rulemaking(query),
            sources=[
                {"title": c.title, "article_no": c.article_no, "status": c.status, "distance": c.distance}
                for c in chunks
            ],
            model=settings.groq_model,
            prompt_version=prompt_version(),
            top_k=settings.top_k,
            retrieval_ms=retrieval_ms,
            first_token_ms=first_token_ms,
            total_ms=_ms(time.perf_counter() - arrived),
            prompt_tokens=stats.prompt_tokens,
            completion_tokens=stats.completion_tokens,
            llm_queue_ms=None if stats.queue_seconds is None else _ms(stats.queue_seconds),
            cost_usd=cost_usd(stats.prompt_tokens, stats.completion_tokens),
            declined=answer == NO_ANSWER,
            answer_chars=len(answer),
            error=error,
            previous_questions=len(previous),
            rewritten=rewritten,
            rewrite_ms=rewrite_ms,
            standalone_question=query if rewritten and settings.trace_questions else None,
        )

    def events() -> Iterator[str]:
        stats = AnswerStats()
        parts: list[str] = []
        first_token_ms: int | None = None
        error: str | None = None
        try:
            if rewritten:
                yield sse({"type": "query", "question": query})
            yield sse({"type": "citations", "items": [c.model_dump() for c in citations]})
            for token in stream_answer(query, chunks, stats=stats):
                if first_token_ms is None:
                    first_token_ms = _ms(time.perf_counter() - arrived)
                parts.append(token)
                yield sse({"type": "token", "text": token})
            yield sse({"type": "done"})
        except GeneratorExit:
            error = "client disconnected"
            raise
        except Exception as exc:
            # The response has already started, so an HTTP error status is no longer
            # possible: log the details, tell the client in an error event, and end the
            # stream cleanly without a done event.
            error = f"{type(exc).__name__}: {exc}"
            logger.exception("Answer generation failed (request %s)", request_id)
            yield sse({"type": "error", "message": user_error_message(exc)})
        finally:
            # One trace per request, however the stream ended; write_trace never raises.
            write_trace(build_trace("".join(parts), first_token_ms, stats, error))
            # Without token counts the reserved cost stands, so stopping early is never free.
            cost = cost_usd(stats.prompt_tokens, stats.completion_tokens)
            if cost is not None:
                settle(record_id, cost)

    return ClosingStreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id},
    )
