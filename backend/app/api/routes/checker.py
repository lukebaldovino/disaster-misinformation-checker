import asyncio
import contextlib
import inspect
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from threading import Lock
from typing import Any, TypeVar

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from models.claims import ClaimAssessment, ClaimRequest
from rag.retrieval import search_similar_chunks
from services.llm import GeminiAssessmentError, assess_claim
from services.tavily_search import search_live_web
from services.temporal import ClaimTemporalProfile, analyze_claim_temporality

router = APIRouter()
logger = logging.getLogger(__name__)
Result = TypeVar("Result")
EventEmitter = Callable[[str, dict[str, Any]], None]

_DEFAULT_SEARCH_SIMILAR_CHUNKS = search_similar_chunks
_DEFAULT_SEARCH_LIVE_WEB = search_live_web
_DEFAULT_ASSESS_CLAIM = assess_claim
_CACHE_LOCK = Lock()
_ASSESSMENT_CACHE: dict[tuple[str, str, int], tuple[float, ClaimAssessment]] = {}


def _cache_ttl_seconds() -> int:
    raw = os.getenv("TAMARAW_CHECK_CACHE_TTL_SECONDS", "300")
    try:
        return max(0, int(raw))
    except ValueError:
        return 300


def clear_assessment_cache() -> None:
    """Clear the short-TTL claim assessment cache (useful in tests)."""
    with _CACHE_LOCK:
        _ASSESSMENT_CACHE.clear()


def _invoke_with_optional_profile(
    operation: Callable[..., Result],
    *args: object,
    profile: ClaimTemporalProfile,
    on_stage: Callable[[str, str, str | None], None] | None = None,
    **kwargs: object,
) -> Result:
    extra_kwargs: dict[str, object] = {}
    try:
        sig = inspect.signature(operation)
        if "temporal_profile" in sig.parameters:
            extra_kwargs["temporal_profile"] = profile
        if on_stage is not None and "on_stage" in sig.parameters:
            extra_kwargs["on_stage"] = on_stage
    except (TypeError, ValueError):
        pass
    return operation(*args, **extra_kwargs, **kwargs)


def _supports_stage_callback(operation: Callable[..., Any]) -> bool:
    try:
        return "on_stage" in inspect.signature(operation).parameters
    except (TypeError, ValueError):
        return False


def _format_sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


async def _run_provider(
    provider: str,
    operation: Callable[..., Result],
    claim: str,
    profile: ClaimTemporalProfile,
) -> Result | None:
    try:
        return await asyncio.to_thread(
            _invoke_with_optional_profile,
            operation,
            claim,
            profile=profile,
        )
    except Exception as exc:
        logger.warning(
            "%s evidence retrieval failed (%s)",
            provider,
            type(exc).__name__,
        )
        return None


async def _execute_claim_check(
    claim: str,
    *,
    emit: EventEmitter | None = None,
) -> ClaimAssessment:
    def emit_stage(stage: str, stage_status: str, detail: str | None = None) -> None:
        if emit is not None:
            payload: dict[str, Any] = {"stage": stage, "status": stage_status}
            if detail:
                payload["detail"] = detail
            emit("stage", payload)

    emit_stage("reading_claim", "in_progress", "Reading and validating your claim...")
    profile = analyze_claim_temporality(claim)
    ttl = _cache_ttl_seconds()
    providers_are_default = (
        search_similar_chunks is _DEFAULT_SEARCH_SIMILAR_CHUNKS
        and search_live_web is _DEFAULT_SEARCH_LIVE_WEB
        and assess_claim is _DEFAULT_ASSESS_CLAIM
    )
    cache_key = (
        " ".join(claim.casefold().split()),
        profile.manila_date_str,
        profile.manila_now.hour,
    )

    if ttl > 0 and providers_are_default:
        now_mono = time.monotonic()
        with _CACHE_LOCK:
            cached = _ASSESSMENT_CACHE.get(cache_key)
            if cached is not None and cached[0] > now_mono:
                emit_stage("reading_claim", "completed", "Claim validated.")
                emit_stage(
                    "gathering_evidence",
                    "completed",
                    "Loaded from recent verification cache.",
                )
                emit_stage(
                    "analyzing_evidence",
                    "completed",
                    "Loaded from recent verification cache.",
                )
                emit_stage("preparing_verdict", "completed", "Verdict ready.")
                return cached[1]

    emit_stage("reading_claim", "completed", "Claim validated.")
    emit_stage(
        "gathering_evidence",
        "in_progress",
        "Searching PAGASA, PHIVOLCS, NDRRMC, and live web sources...",
    )

    matches, live_evidence = await asyncio.gather(
        _run_provider("Pinecone", search_similar_chunks, claim, profile),
        _run_provider("Tavily", search_live_web, claim, profile),
    )
    indexed_matches = matches or []
    live_items = live_evidence or []
    total_hits = len(indexed_matches) + len(live_items)
    hit_noun = "source" if total_hits == 1 else "sources"
    emit_stage(
        "gathering_evidence",
        "completed",
        f"Collected {total_hits} {hit_noun} for analysis."
        if total_hits
        else "No direct source hits retrieved.",
    )

    accepts_stage = _supports_stage_callback(assess_claim)
    if not accepts_stage:
        emit_stage("analyzing_evidence", "in_progress", "Analyzing evidence with Gemini...")

    try:
        assessment = await asyncio.to_thread(
            _invoke_with_optional_profile,
            assess_claim,
            claim,
            indexed_matches,
            profile=profile,
            on_stage=emit_stage if accepts_stage else None,
            live_evidence=live_items,
        )
    except GeminiAssessmentError as exc:
        if not accepts_stage:
            emit_stage("analyzing_evidence", "failed", str(exc))
        raise

    if not accepts_stage:
        emit_stage("analyzing_evidence", "completed", "Evidence analysis complete.")
        emit_stage("preparing_verdict", "in_progress", "Preparing verdict and evidence...")
        emit_stage("preparing_verdict", "completed", "Verdict and evidence ready.")

    if ttl > 0 and providers_are_default:
        now_mono = time.monotonic()
        with _CACHE_LOCK:
            expired_keys = [
                key
                for key, (expires_at, _) in _ASSESSMENT_CACHE.items()
                if expires_at <= now_mono
            ]
            for key in expired_keys:
                _ASSESSMENT_CACHE.pop(key, None)
            _ASSESSMENT_CACHE[cache_key] = (now_mono + ttl, assessment)

    return assessment


@router.post("/check", response_model=ClaimAssessment)
async def check_claim(request: ClaimRequest):
    try:
        return await _execute_claim_check(request.claim)
    except GeminiAssessmentError as exc:
        logger.exception("Claim assessment failed")
        http_status = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if exc.status_code == 503
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(
            status_code=http_status,
            detail=str(exc),
        ) from exc


@router.post("/check/stream")
async def check_claim_stream(request: ClaimRequest, http_request: Request):
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    loop_thread_id = threading.get_ident()

    def push(item: tuple[str, dict[str, Any]] | None) -> None:
        if threading.get_ident() == loop_thread_id:
            queue.put_nowait(item)
        else:
            loop.call_soon_threadsafe(queue.put_nowait, item)

    async def run_pipeline() -> None:
        last_stage = "reading_claim"

        def tracked_emit(event_name: str, payload: dict[str, Any]) -> None:
            nonlocal last_stage
            if event_name == "stage" and isinstance(payload.get("stage"), str):
                last_stage = payload["stage"]
            push((event_name, payload))

        try:
            assessment = await _execute_claim_check(request.claim, emit=tracked_emit)
            push(("result", assessment.model_dump(mode="json")))
        except GeminiAssessmentError as exc:
            logger.exception("Claim assessment failed during SSE stream")
            push(
                (
                    "error",
                    {
                        "stage": last_stage,
                        "status_code": exc.status_code or status.HTTP_502_BAD_GATEWAY,
                        "detail": str(exc),
                        "retryable": exc.retryable,
                    },
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unexpected error during SSE claim check")
            push(
                (
                    "stage",
                    {
                        "stage": last_stage,
                        "status": "failed",
                        "detail": "An unexpected error occurred while verifying the claim.",
                    },
                )
            )
            push(
                (
                    "error",
                    {
                        "stage": last_stage,
                        "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                        "detail": "The claim could not be checked right now. Please try again.",
                        "retryable": True,
                    },
                )
            )
        finally:
            push(None)

    worker = asyncio.create_task(run_pipeline())

    async def event_generator() -> AsyncIterator[str]:
        try:
            while True:
                if await http_request.is_disconnected():
                    worker.cancel()
                    break
                item = await queue.get()
                if item is None:
                    break
                event_name, payload = item
                yield _format_sse_event(event_name, payload)
        finally:
            if not worker.done():
                worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
