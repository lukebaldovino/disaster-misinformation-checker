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
from models.claims import (
    ClaimAssessment,
    ClaimComparison,
    ClaimRequest,
    EvidenceItem,
    EvidenceStrength,
    SourceCitation,
)


def _sample_assessment(sources: list[SourceCitation] | None = None) -> ClaimAssessment:
    source_list = sources if sources is not None else [
        SourceCitation(
            id="S1",
            title="Live advisory",
            source_name="PAGASA",
            domain="pagasa.dost.gov.ph",
            url="https://www.pagasa.dost.gov.ph/advisory",
            source_type="official_agency",
            source_type_label="Official",
            subtitle="Official weather advisory · pagasa.dost.gov.ph",
            is_official=True,
            origin="tavily",
            relevance="high",
            stance="supports",
        )
    ]
    return ClaimAssessment(
        claim="Test claim",
        verdict="SUPPORTED",
        verdict_summary="Official advisories confirm this claim.",
        explanation="PAGASA's advisory matches the submitted claim.",
        comparison=ClaimComparison(
            claim_points=["Storm signal raised"],
            source_points=["PAGASA issued matching advisory"],
        ),
        evidence_strength=EvidenceStrength(
            level="MODERATE",
            label="Moderate",
            bars=3,
            source_count=len(source_list),
            independent_source_count=len(source_list),
            summary=f"Moderate · {len(source_list)} {'source' if len(source_list) == 1 else 'sources'}",
        ),
        sources=source_list,
    )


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
                url="https://www.pagasa.dost.gov.ph/advisory",
                source_type="live_web",
            )
        ]
        assessment = _sample_assessment()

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
        assessment = _sample_assessment([])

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
        assessment = _sample_assessment([])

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
        self.assertEqual(result.sources, [])
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.evidence_strength.bars, 0)

    def test_api_response_returns_citation_metadata_without_raw_text(self) -> None:
        app = FastAPI()
        app.include_router(checker.router, prefix="/api")
        indexed_matches = [
            {"metadata": {"text": "Indexed bulletin", "source": "PAGASA"}}
        ]
        live_evidence = [
            EvidenceItem(
                text="Live snippet",
                url="https://www.pagasa.dost.gov.ph/advisory",
                source_type="live_web",
            )
        ]
        assessment = _sample_assessment()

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
            {
                "claim",
                "verdict",
                "verdict_summary",
                "explanation",
                "comparison",
                "evidence_strength",
                "sources",
            },
        )
        source = payload["sources"][0]
        self.assertNotIn("text", source)
        self.assertNotIn("page", source)
        self.assertNotIn("score", source)
        self.assertEqual(source["source_type_label"], "Official")


if __name__ == "__main__":
    unittest.main()
