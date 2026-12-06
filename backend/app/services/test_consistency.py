import json
import os
import random
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api.routes import checker
from models.claims import ClaimRequest, EvidenceItem
from services.llm import assess_claim
from services.temporal import MANILA_TZ


class RepeatedClaimConsistencyTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "TAMARAW_CHECK_CACHE_TTL_SECONDS": "0"})
    @patch("services.llm.genai.Client")
    def test_shuffled_evidence_produces_identical_ordered_sources_and_verdict(self, client_class) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        client_class.return_value.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(
                {
                    "verdict": "SUPPORTED",
                    "verdict_summary": "Official advisories confirm rainfall warning today.",
                    "explanation": {
                        "summary": "Current PAGASA and LGU advisories match the claim.",
                        "evidence_assessment": "Official weather and LGU notices confirm the rainfall warning and suspension.",
                        "limitation": "Coverage is limited to the retrieved advisories.",
                    },
                    "claim_points": ["Heavy rainfall warning today"],
                    "source_points": ["PAGASA issued current rainfall warning"],
                    "source_assessments": [
                        {"id": "S1", "classification": "RELEVANT", "relevance": "high", "stance": "supports", "corroboration_group": "rain-1"},
                        {"id": "S2", "classification": "RELEVANT", "relevance": "high", "stance": "supports", "corroboration_group": "rain-2"},
                        {"id": "S3", "classification": "RELEVANT", "relevance": "medium", "stance": "supports", "corroboration_group": "rain-2"},
                    ],
                }
            )
        )

        indexed_matches = [
            {
                "id": "p1",
                "score": 0.87,
                "metadata": {
                    "text": "PAGASA rainfall advisory for Nov 26, 2026.",
                    "source": "PAGASA",
                    "agency": "PAGASA",
                    "title": "PAGASA Daily Weather Forecast",
                    "published_date": "2026-11-26",
                    "url": "https://www.pagasa.dost.gov.ph/forecast",
                },
            }
        ]
        live_items = [
            EvidenceItem(
                text="Batangas LGU class suspension notice Nov 26, 2026.",
                score=0.81,
                title="Batangas LGU Advisory",
                date="2026-11-26",
                url="https://batangascity.gov.ph/suspension",
                source_type="live_web",
            ),
            EvidenceItem(
                text="News report on Batangas suspension Nov 26, 2026.",
                score=0.90,
                title="Rappler Batangas Update",
                date="2026-11-26",
                url="https://www.rappler.com/nation/batangas-today",
                source_type="live_web",
            ),
        ]

        baseline = None
        rng = random.Random(12345)
        for _ in range(10):
            shuffled_live = list(live_items)
            rng.shuffle(shuffled_live)
            result = assess_claim(
                "Classes have been suspended in Batangas City due to heavy rainfall today.",
                indexed_matches,
                live_evidence=shuffled_live,
                now=fixed_now,
            )
            snapshot = (
                result.verdict,
                result.evidence_strength.level,
                [(src.id, src.url, src.source_type) for src in result.sources],
            )
            if baseline is None:
                baseline = snapshot
            else:
                self.assertEqual(snapshot, baseline)

    async def test_short_ttl_cache_stabilizes_immediate_repeats(self) -> None:
        checker.clear_assessment_cache()
        gemini_calls = 0

        def fake_generate(*args, **kwargs):
            nonlocal gemini_calls
            gemini_calls += 1
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "verdict": "INSUFFICIENT_EVIDENCE",
                        "verdict_summary": "No current official advisory found.",
                        "explanation": {
                            "summary": "Retrieved sources lack current confirmation.",
                            "evidence_assessment": "The available notice is undated and cannot verify a current event.",
                            "limitation": "No dated official advisory for today was retrieved.",
                        },
                        "claim_points": ["Rainfall suspension today"],
                        "source_points": [],
                        "source_assessments": [
                            {"id": "S1", "classification": "CONTEXTUAL", "relevance": "low", "stance": "neutral_or_context"}
                        ],
                    }
                )
            )

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.dict(
                os.environ,
                {
                    "TAMARAW_CHECK_CACHE_TTL_SECONDS": "300",
                    "TAMARAW_LATEST_CHECKS_DB": str(Path(tmpdir) / "latest_checks.db"),
                    "GEMINI_API_KEY": "test-key",
                    "TAVILY_API_KEY": "test-key",
                },
            ),
            patch("rag.retrieval.PineconeRetriever") as retriever_cls,
            patch("services.tavily_search.TavilyClient") as tavily_cls,
            patch("services.llm.genai.Client") as genai_cls,
        ):
            retriever_cls.return_value.query_text.return_value = {"matches": []}
            tavily_cls.return_value.search.return_value = {
                "results": [
                    {
                        "title": "Undated advisory",
                        "url": "https://batangascity.gov.ph/advisory",
                        "content": "Advisory notice.",
                    }
                ]
            }
            genai_cls.return_value.models.generate_content.side_effect = fake_generate

            r1 = await checker.check_claim(ClaimRequest(claim="Batangas rainfall today"))
            r2 = await checker.check_claim(ClaimRequest(claim="  batangas   rainfall TODAY  "))

            self.assertEqual(r1.verdict, "INSUFFICIENT_EVIDENCE")
            self.assertEqual(r1, r2)
            self.assertEqual(gemini_calls, 1)
            self.assertEqual(tavily_cls.return_value.search.call_count, 1)

        checker.clear_assessment_cache()


if __name__ == "__main__":
    unittest.main()
