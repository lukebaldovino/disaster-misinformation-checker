import sys
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parents[2]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api.routes import checker
from models.claims import ClaimAssessment, ClaimRequest, EvidenceItem


class CheckClaimTests(unittest.IsolatedAsyncioTestCase):
    async def test_starts_both_sources_concurrently_and_combines_results(self) -> None:
        barrier = Barrier(2)
        indexed_matches = [
            {"metadata": {"text": "Indexed bulletin", "source": "PAGASA"}}
        ]
        live_evidence = [
            EvidenceItem(
                text="Live search snippet",
                title="Live advisory",
                url="https://example.com/advisory",
                source_type="live_web",
            )
        ]
        assessment = ClaimAssessment(
            claim="Test claim",
            verdict="SUPPORTED",
            explanation="Evidence was available.",
            evidence=live_evidence,
        )

        def retrieve_indexed(claim):
            barrier.wait(timeout=2)
            return indexed_matches

        def search_live(claim):
            barrier.wait(timeout=2)
            return live_evidence

        with (
            patch.object(checker, "search_similar_chunks", retrieve_indexed),
            patch.object(checker, "search_live_web", search_live),
            patch.object(checker, "assess_claim", return_value=assessment) as assess,
        ):
            result = await checker.check_claim(ClaimRequest(claim="Test claim"))

        self.assertIs(result, assessment)
        assess.assert_called_once_with(
            "Test claim",
            indexed_matches,
            live_evidence=live_evidence,
        )

    async def test_pinecone_failure_falls_back_to_live_evidence(self) -> None:
        live_evidence = [
            EvidenceItem(text="Live content", source_type="live_web")
        ]
        assessment = ClaimAssessment(
            claim="Test claim",
            verdict="INSUFFICIENT_EVIDENCE",
            explanation="Only live content was available.",
            evidence=live_evidence,
        )

        with (
            patch.object(
                checker,
                "search_similar_chunks",
                side_effect=RuntimeError("Pinecone unavailable"),
            ),
            patch.object(checker, "search_live_web", return_value=live_evidence),
            patch.object(checker, "assess_claim", return_value=assessment) as assess,
        ):
            result = await checker.check_claim(ClaimRequest(claim="Test claim"))

        self.assertIs(result, assessment)
        assess.assert_called_once_with(
            "Test claim",
            [],
            live_evidence=live_evidence,
        )

    async def test_tavily_failure_falls_back_to_indexed_evidence(self) -> None:
        indexed_matches = [
            {"metadata": {"text": "Indexed bulletin", "source": "PAGASA"}}
        ]
        assessment = ClaimAssessment(
            claim="Test claim",
            verdict="INSUFFICIENT_EVIDENCE",
            explanation="Only indexed content was available.",
            evidence=[],
        )

        with (
            patch.object(
                checker,
                "search_similar_chunks",
                return_value=indexed_matches,
            ),
            patch.object(
                checker,
                "search_live_web",
                side_effect=RuntimeError("Tavily unavailable"),
            ),
            patch.object(checker, "assess_claim", return_value=assessment) as assess,
        ):
            result = await checker.check_claim(ClaimRequest(claim="Test claim"))

        self.assertIs(result, assessment)
        assess.assert_called_once_with(
            "Test claim",
            indexed_matches,
            live_evidence=[],
        )

    async def test_no_evidence_from_either_source_returns_insufficient(self) -> None:
        with (
            patch.object(
                checker,
                "search_similar_chunks",
                side_effect=RuntimeError("Pinecone unavailable"),
            ),
            patch.object(
                checker,
                "search_live_web",
                side_effect=RuntimeError("Tavily unavailable"),
            ),
        ):
            result = await checker.check_claim(ClaimRequest(claim="Test claim"))

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.evidence, [])

    def test_api_response_preserves_fields_and_serializes_evidence_source_type(self) -> None:
        app = FastAPI()
        app.include_router(checker.router, prefix="/api")
        indexed_matches = [
            {"metadata": {"text": "Indexed bulletin", "source": "PAGASA"}}
        ]
        live_evidence = [
            EvidenceItem(text="Live snippet", source_type="live_web")
        ]
        assessment = ClaimAssessment(
            claim="Test claim",
            verdict="SUPPORTED",
            explanation="Evidence was available.",
            evidence=[
                EvidenceItem(text="Indexed bulletin"),
                *live_evidence,
            ],
        )

        with (
            patch.object(
                checker,
                "search_similar_chunks",
                return_value=indexed_matches,
            ),
            patch.object(checker, "search_live_web", return_value=live_evidence),
            patch.object(checker, "assess_claim", return_value=assessment),
        ):
            response = TestClient(app).post("/api/check", json={"claim": "Test claim"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(
            set(payload),
            {"claim", "verdict", "explanation", "evidence"},
        )
        self.assertEqual(payload["evidence"][0]["sourceType"], "indexed")
        self.assertEqual(payload["evidence"][1]["sourceType"], "live_web")


if __name__ == "__main__":
    unittest.main()
