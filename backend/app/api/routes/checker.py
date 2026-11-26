import asyncio
import inspect
import logging
import os
import time
from collections.abc import Callable
from threading import Lock
from typing import TypeVar

from fastapi import APIRouter, HTTPException, status

from models.claims import ClaimAssessment, ClaimRequest
from rag.retrieval import search_similar_chunks
from services.llm import GeminiAssessmentError, assess_claim
from services.tavily_search import search_live_web
from services.temporal import ClaimTemporalProfile, analyze_claim_temporality

router = APIRouter()
logger = logging.getLogger(__name__)
Result = TypeVar("Result")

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
    **kwargs: object,
) -> Result:
    try:
        sig = inspect.signature(operation)
        if "temporal_profile" in sig.parameters:
            return operation(*args, temporal_profile=profile, **kwargs)
    except (TypeError, ValueError):
        pass
    return operation(*args, **kwargs)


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


@router.post("/check", response_model=ClaimAssessment)
async def check_claim(request: ClaimRequest):
    profile = analyze_claim_temporality(request.claim)
    ttl = _cache_ttl_seconds()
    providers_are_default = (
        search_similar_chunks is _DEFAULT_SEARCH_SIMILAR_CHUNKS
        and search_live_web is _DEFAULT_SEARCH_LIVE_WEB
        and assess_claim is _DEFAULT_ASSESS_CLAIM
    )
    cache_key = (
        " ".join(request.claim.casefold().split()),
        profile.manila_date_str,
        profile.manila_now.hour,
    )

    if ttl > 0 and providers_are_default:
        now_mono = time.monotonic()
        with _CACHE_LOCK:
            cached = _ASSESSMENT_CACHE.get(cache_key)
            if cached is not None and cached[0] > now_mono:
                return cached[1]

    matches, live_evidence = await asyncio.gather(
        _run_provider("Pinecone", search_similar_chunks, request.claim, profile),
        _run_provider("Tavily", search_live_web, request.claim, profile),
    )

    try:
        assessment = _invoke_with_optional_profile(
            assess_claim,
            request.claim,
            matches or [],
            profile=profile,
            live_evidence=live_evidence or [],
        )
    except GeminiAssessmentError as exc:
        logger.exception("Claim assessment failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    if ttl > 0 and providers_are_default:
        now_mono = time.monotonic()
        with _CACHE_LOCK:
            expired_keys = [key for key, (expires_at, _) in _ASSESSMENT_CACHE.items() if expires_at <= now_mono]
            for key in expired_keys:
                _ASSESSMENT_CACHE.pop(key, None)
            _ASSESSMENT_CACHE[cache_key] = (now_mono + ttl, assessment)

    return assessment
