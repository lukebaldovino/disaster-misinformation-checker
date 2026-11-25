import asyncio
import logging
from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, HTTPException, status

from models.claims import ClaimAssessment, ClaimRequest
from rag.retrieval import search_similar_chunks
from services.llm import GeminiAssessmentError, assess_claim
from services.tavily_search import search_live_web

router = APIRouter()
logger = logging.getLogger(__name__)
Result = TypeVar("Result")


async def _run_provider(
    provider: str,
    operation: Callable[[str], Result],
    claim: str,
) -> Result | None:
    try:
        return await asyncio.to_thread(operation, claim)
    except Exception as exc:
        logger.warning(
            "%s evidence retrieval failed (%s)",
            provider,
            type(exc).__name__,
        )
        return None


@router.post("/check", response_model=ClaimAssessment)
async def check_claim(request: ClaimRequest):
    matches, live_evidence = await asyncio.gather(
        _run_provider("Pinecone", search_similar_chunks, request.claim),
        _run_provider("Tavily", search_live_web, request.claim),
    )

    try:
        return assess_claim(
            request.claim,
            matches or [],
            live_evidence=live_evidence or [],
        )
    except GeminiAssessmentError as exc:
        logger.exception("Claim assessment failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
