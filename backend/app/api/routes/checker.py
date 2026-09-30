from fastapi import APIRouter

from models.claims import ClaimRequest

router = APIRouter()


@router.post("/check")
async def check_claim(request: ClaimRequest):
	return {
		"claim": request.claim,
		"message": "Claim received. Fact-checking is not implemented yet.",
	}
