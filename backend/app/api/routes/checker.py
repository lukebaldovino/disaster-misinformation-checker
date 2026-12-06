import asyncio
import contextlib
import inspect
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from threading import Lock
from typing import Any, TypeVar
from weakref import WeakKeyDictionary

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from models.claims import (
    ClaimAssessment,
    ClaimRejection,
    ClaimRequest,
    PublicCheckItem,
    RecentChecksResponse,
    Verdict,
)
from rag.retrieval import search_similar_chunks
from services.input_guard import evaluate_claim_input
from services.latest_checks_db import (
    DEFAULT_LIST_LIMIT,
    MAX_LIST_LIMIT,
    get_claim_check_by_public_id,
    is_valid_public_id,
    list_recent_checks,
    save_claim_check,
)
from services.llm import GeminiAssessmentError, assess_claim
from services.rate_limit import (
    RateLimitExceeded,
    SlidingWindowRateLimiter,
    client_identifier,
    rate_limit_config_from_env,
)
from services.tavily_search import search_live_web
from services.temporal import ClaimTemporalProfile, analyze_claim_temporality, format_manila_iso
from services.thumbnail_classifier import classify_thumbnail_category

router = APIRouter()
logger = logging.getLogger(__name__)
Result = TypeVar("Result")
EventEmitter = Callable[[str, dict[str, Any]], None]

_DEFAULT_SEARCH_SIMILAR_CHUNKS = search_similar_chunks
_DEFAULT_SEARCH_LIVE_WEB = search_live_web
_DEFAULT_ASSESS_CLAIM = assess_claim
_CACHE_LOCK = Lock()
_ASSESSMENT_CACHE: OrderedDict[tuple[str, str, int], tuple[float, ClaimAssessment]] = OrderedDict()

_RATE_LIMIT_LOCK = Lock()
_RATE_LIMITER = SlidingWindowRateLimiter()
_SEMAPHORE_LOCK = Lock()
_LOOP_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]] = (
    WeakKeyDictionary()
)


def _cache_ttl_seconds() -> int:
    raw = os.getenv("TAMARAW_CHECK_CACHE_TTL_SECONDS", "300")
    try:
        return max(0, int(raw))
    except ValueError:
        return 300


def _cache_max_items() -> int:
    raw = os.getenv("TAMARAW_CHECK_CACHE_MAX_ITEMS", "256")
    try:
        return max(16, int(raw))
    except ValueError:
        return 256


def _max_concurrent_checks() -> int:
    raw = os.getenv("TAMARAW_MAX_CONCURRENT_CHECKS", "6")
    try:
        return max(1, int(raw))
    except ValueError:
        return 6


def _concurrency_acquire_timeout_seconds() -> float:
    raw = os.getenv("TAMARAW_CONCURRENCY_TIMEOUT_SECONDS", "15")
    try:
        return max(0.5, float(raw))
    except ValueError:
        return 15.0


def _get_loop_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    limit = _max_concurrent_checks()
    with _SEMAPHORE_LOCK:
        entry = _LOOP_SEMAPHORES.get(loop)
        if entry is None or entry[0] != limit:
            sem = asyncio.Semaphore(limit)
            _LOOP_SEMAPHORES[loop] = (limit, sem)
            return sem
        return entry[1]


def clear_assessment_cache() -> None:
    """Clear the short-TTL claim assessment cache (useful in tests)."""
    with _CACHE_LOCK:
        _ASSESSMENT_CACHE.clear()


def clear_rate_limiter() -> None:
    """Clear in-memory rate limit buckets (useful in tests)."""
    with _RATE_LIMIT_LOCK:
        _RATE_LIMITER.clear()


def _enforce_rate_limit(http_request: Request | None) -> None:
    if http_request is None:
        return
    max_requests, window_seconds = rate_limit_config_from_env()
    with _RATE_LIMIT_LOCK:
        if (
            _RATE_LIMITER.max_requests != max_requests
            or _RATE_LIMITER.window_seconds != window_seconds
        ):
            _RATE_LIMITER.max_requests = max_requests
            _RATE_LIMITER.window_seconds = window_seconds
            _RATE_LIMITER.clear()
        limiter = _RATE_LIMITER

    key = client_identifier(http_request)
    try:
        limiter.check(key)
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc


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


def _persist_public_check(assessment: ClaimAssessment) -> None:
    """Persist an eligible completed disaster assessment without failing the check pipeline."""
    if assessment.verdict not in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"):
        return
    try:
        category = classify_thumbnail_category(
            assessment.claim,
            assessment.verdict_summary,
        )
        record = save_claim_check(
            claim=assessment.claim,
            verdict=assessment.verdict,
            summary=assessment.verdict_summary,
            thumbnail_category=category,
        )
        assessment.public_id = record.public_id
        assessment.created_at = record.created_at
    except Exception as exc:
        logger.error("Failed to save public verification result (%s)", type(exc).__name__)
        assessment.public_id = None
        assessment.created_at = None


async def _execute_claim_check(
    claim: str,
    *,
    emit: EventEmitter | None = None,
) -> ClaimAssessment | ClaimRejection:
    def emit_stage(stage: str, stage_status: str, detail: str | None = None) -> None:
        if emit is not None:
            payload: dict[str, Any] = {"stage": stage, "status": stage_status}
            if detail:
                payload["detail"] = detail
            emit("stage", payload)

    emit_stage(
        "reading_claim",
        "in_progress",
        "Validating claim, safety, and disaster relevance...",
    )

    guard = evaluate_claim_input(claim)
    if guard.decision != "ALLOW":
        assert guard.reason_code is not None
        assert guard.title is not None
        assert guard.explanation is not None
        emit_stage("reading_claim", "failed", guard.stage_detail)
        emit_stage(
            "gathering_evidence",
            "skipped",
            "Skipped because the submission did not pass initial checks.",
        )
        emit_stage(
            "analyzing_evidence",
            "skipped",
            "Skipped because evidence gathering was not run.",
        )
        emit_stage(
            "preparing_verdict",
            "skipped",
            "Skipped because evidence analysis was not run.",
        )
        return ClaimRejection(
            reason_code=guard.reason_code,
            claim=claim,
            title=guard.title,
            explanation=guard.explanation,
        )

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
                _ASSESSMENT_CACHE.move_to_end(cache_key)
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

    semaphore = _get_loop_semaphore()
    try:
        await asyncio.wait_for(
            semaphore.acquire(),
            timeout=_concurrency_acquire_timeout_seconds(),
        )
    except TimeoutError as exc:
        raise GeminiAssessmentError(
            "The verification service is busy handling other requests. Please try again shortly.",
            status_code=503,
            retryable=True,
        ) from exc

    try:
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

        if not assessment.verification_timestamp:
            assessment.verification_timestamp = format_manila_iso()

        await asyncio.to_thread(_persist_public_check, assessment)

        if ttl > 0 and providers_are_default and assessment.public_id is not None:
            now_mono = time.monotonic()
            max_items = _cache_max_items()
            with _CACHE_LOCK:
                expired_keys = [
                    key
                    for key, (expires_at, _) in _ASSESSMENT_CACHE.items()
                    if expires_at <= now_mono
                ]
                for key in expired_keys:
                    _ASSESSMENT_CACHE.pop(key, None)
                _ASSESSMENT_CACHE[cache_key] = (now_mono + ttl, assessment)
                _ASSESSMENT_CACHE.move_to_end(cache_key)
                while len(_ASSESSMENT_CACHE) > max_items:
                    _ASSESSMENT_CACHE.popitem(last=False)

        return assessment
    finally:
        semaphore.release()


@router.post("/check", response_model=ClaimAssessment | ClaimRejection)
async def check_claim(request: ClaimRequest, http_request: Request = None):  # type: ignore[assignment]
    _enforce_rate_limit(http_request)
    try:
        return await _execute_claim_check(request.claim)
    except GeminiAssessmentError as exc:
        logger.error(
            "Claim assessment failed (%s, status=%s)",
            type(exc).__name__,
            exc.status_code,
        )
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
    _enforce_rate_limit(http_request)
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
            outcome = await _execute_claim_check(request.claim, emit=tracked_emit)
            if isinstance(outcome, ClaimRejection):
                push(("rejected", outcome.model_dump(mode="json")))
            else:
                push(("result", outcome.model_dump(mode="json")))
        except GeminiAssessmentError as exc:
            logger.error(
                "Claim assessment failed during SSE stream (%s, status=%s)",
                type(exc).__name__,
                exc.status_code,
            )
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
        except Exception as exc:
            logger.error(
                "Unexpected error during SSE claim check (%s)",
                type(exc).__name__,
            )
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


@router.get("/checks/recent", response_model=RecentChecksResponse)
async def get_recent_checks(
    search: str | None = Query(default=None, max_length=200),
    verdict: Verdict | None = Query(default=None),
    limit: int = Query(default=DEFAULT_LIST_LIMIT, ge=1, le=MAX_LIST_LIMIT),
    offset: int = Query(default=0, ge=0, le=10000),
) -> RecentChecksResponse:
    try:
        records, total = await asyncio.to_thread(
            list_recent_checks,
            search=search,
            verdict=verdict,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        logger.error("Failed to list public checks (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Latest checks are temporarily unavailable.",
        ) from exc

    items = [
        PublicCheckItem(
            public_id=record.public_id,
            claim=record.claim,
            verdict=record.verdict,
            summary=record.summary,
            thumbnail_category=record.thumbnail_category,
            created_at=record.created_at,
        )
        for record in records
    ]
    return RecentChecksResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(items)) < total,
    )


@router.get("/checks/{public_id}", response_model=PublicCheckItem)
async def get_public_check(public_id: str) -> PublicCheckItem:
    normalized_id = public_id.strip().lower()
    if not is_valid_public_id(normalized_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Verification result not found or has expired.",
        )
    try:
        record = await asyncio.to_thread(get_claim_check_by_public_id, normalized_id)
    except Exception as exc:
        logger.error("Failed to fetch public check (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Verification result could not be loaded right now.",
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Verification result not found or has expired.",
        )
    return PublicCheckItem(
        public_id=record.public_id,
        claim=record.claim,
        verdict=record.verdict,
        summary=record.summary,
        thumbnail_category=record.thumbnail_category,
        created_at=record.created_at,
    )
