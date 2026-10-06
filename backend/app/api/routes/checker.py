import logging

from fastapi import APIRouter, HTTPException, status
from pinecone.exceptions import PineconeException

from models.claims import ClaimAssessment, ClaimRequest
from rag.retrieval import search_similar_chunks
from services.llm import GeminiAssessmentError, assess_claim

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/check", response_model=ClaimAssessment)
async def check_claim(request: ClaimRequest):
    try:
        matches = search_similar_chunks(request.claim)
    except (PineconeException, ValueError) as exc:
        logger.exception("Evidence retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Evidence retrieval failed.",
        ) from exc

    try:
        return assess_claim(request.claim, matches)
    except GeminiAssessmentError as exc:
        logger.exception("Claim assessment failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
