from fastapi import APIRouter

from models.claims import ClaimRequest
from rag.retrieval import search_similar_chunks

router = APIRouter()


@router.post("/check")
async def check_claim(request: ClaimRequest):
	matches = search_similar_chunks(request.claim)

	return {
		"claim": request.claim,
		"matches": matches,
	}
