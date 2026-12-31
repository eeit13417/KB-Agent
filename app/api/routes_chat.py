import json
import logging
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone

import groq
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models import Handoff, HandoffWait, User
from app.api.deps import get_db, get_current_user
from app.api.streaming import ClosingStreamingResponse
from app.config import settings
from app.limits import LimitExceeded, admit, settle
from app.agent.router import ANSWER_TOOL, Route, build_tools, default_providers, route_message
from app.agent.tools import AgentContext
from app.db import SessionLocal
from app.rag.condense import standalone_question
from app.rag.generator import NO_ANSWER, AnswerStats, stream_answer
from app.rag.ranking import about_rulemaking
from app.rag.reply_filter import ReplyFilter, filter_reply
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


def _routing_retries(route: Route) -> int:
    """Retries of the routing's model calls (docs/specs/llm-retry.md)."""
    return sum(s.retries for s in route.result.steps if s.kind == "model")


def _agent_steps(route: Route) -> list[dict]:
    # No arguments, so no question text in the trace. Model steps carry their cached prompt
    # tokens; tool steps have no such key (docs/specs/prompt-caching.md).
    steps = []
    for s in route.result.steps:
        entry = {"kind": s.kind, "name": s.name, "outcome": s.outcome, "ms": _ms(s.seconds)}
        if s.kind == "model":
            entry["cached_tokens"] = s.cached_tokens
        steps.append(entry)
    return steps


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

    # Routing (docs/specs/agent-chat.md): questions take the RAG path below, requests to act
    # are handled by the agent with its tools.
    route_started = time.perf_counter()
    route = route_message(
        query,
        build_tools(SessionLocal),
        default_providers(),
        AgentContext(
            user_id=user_id,
            last_user_message=question,
            # docs/specs/handoff-interrupt.md: only the graph engine can pause for a person.
            thread_id=uuid.uuid4().hex if settings.agent_engine == "langgraph" else None,
        ),
    )
    route_ms = _ms(time.perf_counter() - route_started)
    routing_cost = route.result.cost_usd
    agent_steps = _agent_steps(route)

    if route.kind == "agent":
        return _agent_response(
            route=route,
            route_ms=route_ms,
            agent_steps=agent_steps,
            request_id=request_id,
            record_id=record_id,
            arrived=arrived,
            arrived_at=arrived_at,
            user_id=user_id,
            question=question,
            previous=previous,
            query=query,
            rewritten=rewritten,
            rewrite_ms=rewrite_ms,
        )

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

    def build_trace(
        answer: str, first_token_ms: int | None, stats: AnswerStats, error: str | None, filters: ReplyFilter
    ) -> ChatTrace:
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
            # The model that answered: Gemini when Groq failed (docs/specs/gemini-fallback.md).
            model=stats.model or settings.groq_model,
            prompt_version=prompt_version(),
            top_k=settings.top_k,
            retrieval_ms=retrieval_ms,
            first_token_ms=first_token_ms,
            total_ms=_ms(time.perf_counter() - arrived),
            prompt_tokens=stats.prompt_tokens,
            completion_tokens=stats.completion_tokens,
            llm_queue_ms=None if stats.queue_seconds is None else _ms(stats.queue_seconds),
            cost_usd=cost_usd(
                stats.prompt_tokens, stats.completion_tokens, model=stats.model, cached_tokens=stats.cached_tokens
            ),
            declined=answer == NO_ANSWER,
            answer_chars=len(answer),
            error=error,
            previous_questions=len(previous),
            rewritten=rewritten,
            rewrite_ms=rewrite_ms,
            standalone_question=query if rewritten and settings.trace_questions else None,
            route=route.kind,
            route_ms=route_ms,
            agent_steps=agent_steps,
            agent_stop_reason=route.result.stop_reason,
            links_removed=filters.links_removed,
            cached_tokens=stats.cached_tokens,
            phones_removed=filters.phones_removed,
            llm_retries=_routing_retries(route) + stats.retries,
        )

    hidden_steps = [
        {"tool": s.name, "outcome": s.outcome}
        for s in route.result.steps
        if s.kind == "tool" and s.name != ANSWER_TOOL
    ]

    def events() -> Iterator[str]:
        stats = AnswerStats()
        # Links off .gov hosts and phone numbers that are not official never reach the user
        # (docs/specs/answer-link-filter.md, docs/specs/phone-filter.md).
        filters = ReplyFilter()
        parts: list[str] = []
        first_token_ms: int | None = None
        error: str | None = None
        try:
            if rewritten:
                yield sse({"type": "query", "question": query})
            if hidden_steps:
                # docs/specs/agent-tool-guard.md: no action hidden behind an ordinary answer.
                yield sse({"type": "steps", "items": hidden_steps})
            yield sse({"type": "citations", "items": [c.model_dump() for c in citations]})
            for token in stream_answer(query, chunks, stats=stats):
                text = filters.feed(token)
                if text:
                    if first_token_ms is None:
                        first_token_ms = _ms(time.perf_counter() - arrived)
                    parts.append(text)
                    yield sse({"type": "token", "text": text})
            text = filters.finish()
            if text:
                if first_token_ms is None:
                    first_token_ms = _ms(time.perf_counter() - arrived)
                parts.append(text)
                yield sse({"type": "token", "text": text})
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
            write_trace(build_trace("".join(parts), first_token_ms, stats, error, filters))
            # Without token counts the reserved cost stands, so stopping early is never free.
            cost = cost_usd(
                stats.prompt_tokens, stats.completion_tokens, model=stats.model, cached_tokens=stats.cached_tokens
            )
            if cost is not None:
                settle(record_id, cost + routing_cost)

    return ClosingStreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id},
    )


@router.get("/handoffs/replies")
def handoff_replies(session: Session = Depends(get_db), user: User = Depends(get_current_user)) -> list[dict]:
    """The signed-in user's replied hand-offs, newest reply first
    (docs/specs/handoff-interrupt.md)."""
    rows = session.execute(
        select(HandoffWait)
        .join(Handoff, HandoffWait.handoff_id == Handoff.id)
        .where(Handoff.user_id == user.id, HandoffWait.reply.is_not(None))
        .order_by(HandoffWait.replied_at.desc(), HandoffWait.handoff_id.desc())
    ).scalars()
    return [
        {"handoff_id": wait.handoff_id, "reply": wait.reply, "replied_at": wait.replied_at.isoformat()}
        for wait in rows
    ]


def _agent_response(
    *,
    route: Route,
    route_ms: int,
    agent_steps: list[dict],
    request_id: str,
    record_id: int,
    arrived: float,
    arrived_at: datetime,
    user_id: int,
    question: str,
    previous: list[str],
    query: str,
    rewritten: bool,
    rewrite_ms: int | None,
) -> ClosingStreamingResponse:
    """The agent acted: report its tool steps and its reply. No retrieval, no answer model."""
    routing_cost = route.result.cost_usd
    filtered = filter_reply(route.answer)
    reply = filtered.text

    def build_trace(first_token_ms: int | None, error: str | None) -> ChatTrace:
        return ChatTrace(
            request_id=request_id,
            timestamp=_utc_timestamp(arrived_at),
            user_id=user_id,
            question=question if settings.trace_questions else None,
            question_chars=len(question),
            include_history=search_scope(query).include_history,
            about_rulemaking=about_rulemaking(query),
            sources=[],
            # The model that replied: Gemini when Groq failed (docs/specs/agent-trace-model.md).
            model=route.result.reply_model or settings.groq_model,
            prompt_version=prompt_version(),
            top_k=settings.top_k,
            retrieval_ms=0,
            first_token_ms=first_token_ms,
            total_ms=_ms(time.perf_counter() - arrived),
            prompt_tokens=None,
            completion_tokens=None,
            llm_queue_ms=None,
            cost_usd=routing_cost,
            declined=False,
            answer_chars=len(reply),
            error=error,
            previous_questions=len(previous),
            rewritten=rewritten,
            rewrite_ms=rewrite_ms,
            standalone_question=query if rewritten and settings.trace_questions else None,
            route=route.kind,
            route_ms=route_ms,
            agent_steps=agent_steps,
            agent_stop_reason=route.result.stop_reason,
            links_removed=filtered.links_removed,
            phones_removed=filtered.phones_removed,
            llm_retries=_routing_retries(route),
        )

    def events() -> Iterator[str]:
        first_token_ms: int | None = None
        error: str | None = None
        try:
            if rewritten:
                yield sse({"type": "query", "question": query})
            items = [
                {"tool": s.name, "outcome": s.outcome} for s in route.result.steps if s.kind == "tool"
            ]
            yield sse({"type": "steps", "items": items})
            first_token_ms = _ms(time.perf_counter() - arrived)
            yield sse({"type": "token", "text": reply})
            yield sse({"type": "done"})
        except GeneratorExit:
            error = "client disconnected"
            raise
        finally:
            write_trace(build_trace(first_token_ms, error))
            settle(record_id, routing_cost)

    return ClosingStreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id},
    )
