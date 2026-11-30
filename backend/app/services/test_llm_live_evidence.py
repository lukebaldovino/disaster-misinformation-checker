import json
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from google.genai import errors

from models.claims import EvidenceItem
from services.llm import (
    GeminiAssessmentError,
    _build_prompt,
    _to_evidence_item,
    assess_claim,
)
from services.source_classifier import prepare_merged_sources
from services.temporal import MANILA_TZ


class LiveEvidencePromptTests(unittest.TestCase):
    def test_prompt_distinguishes_indexed_and_live_evidence_with_full_text(self) -> None:
        indexed = _to_evidence_item(
            {
                "score": 0.8,
                "metadata": {
                    "text": "Indexed bulletin content.",
                    "source": "PAGASA",
                    "agency": "PAGASA",
                    "title": "Indexed advisory",
                    "url": "https://www.pagasa.dost.gov.ph/bulletin",
                },
            }
        )
        live = EvidenceItem(
            text="Search result snippet content.",
            source="rappler.com",
            title="Live report",
            url="https://www.rappler.com/nation/report",
            source_type="live_web",
        )
        merged = prepare_merged_sources([indexed, live])
        prompt = _build_prompt("A disaster claim", merged)

        self.assertEqual(len(merged), 2)
        self.assertIn("Source ID: S1", prompt)
        self.assertIn("Retrieval origin: Indexed document", prompt)
        self.assertIn("Retrieval origin: Live web search result (snippet; not independently verified)", prompt)
        self.assertIn("Indexed bulletin content.", prompt)
        self.assertIn("Search result snippet content.", prompt)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_assessment_sends_text_to_gemini_and_returns_citation_only_sources(self, client_class) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        live = EvidenceItem(
            text="Full live search content with user comments that should stay internal.",
            title="Live report",
            date="2026-11-26",
            url="https://www.rappler.com/nation/weather-update",
            source_type="live_web",
        )
        client_class.return_value.models.generate_content.return_value = (
            SimpleNamespace(
                text=json.dumps(
                    {
                        "verdict": "SUPPORTED",
                        "verdict_summary": "News reports align with the claim.",
                        "explanation": {
                            "summary": "The retrieved report confirms the weather update.",
                            "evidence_assessment": "A current news report from Rappler directly supports the claim.",
                            "limitation": "No direct official agency bulletin was retrieved alongside the news report.",
                        },
                        "claim_points": ["Weather update issued"],
                        "source_points": ["Rappler reported the advisory"],
                        "source_assessments": [
                            {
                                "id": "S1",
                                "classification": "RELEVANT",
                                "relevance": "high",
                                "stance": "supports",
                                "corroboration_group": "weather-update-1",
                            }
                        ],
                    }
                )
            )
        )

        assessment = assess_claim("Test claim", [], live_evidence=[live], now=fixed_now)

        self.assertEqual(assessment.verdict, "SUPPORTED")
        self.assertEqual(assessment.verdict_summary, "News reports align with the claim.")
        self.assertEqual(assessment.comparison.claim_points, ["Weather update issued"])
        self.assertEqual(assessment.comparison.source_points, ["Rappler reported the advisory"])
        self.assertEqual(len(assessment.sources), 1)
        citation_dict = assessment.sources[0].model_dump()
        self.assertNotIn("text", citation_dict)
        self.assertEqual(citation_dict["source_type"], "news")
        self.assertEqual(citation_dict["domain"], "rappler.com")

        request_contents = (
            client_class.return_value.models.generate_content.call_args.kwargs["contents"]
        )
        self.assertIn("Live web search result", request_contents)
        self.assertIn("Full live search content with user comments", request_contents)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_all_irrelevant_sources_force_insufficient_evidence(self, client_class) -> None:
        live = EvidenceItem(
            text="Unrelated cooking recipe.",
            title="Unrelated page",
            url="https://example.com/recipe",
            source_type="live_web",
        )
        client_class.return_value.models.generate_content.return_value = (
            SimpleNamespace(
                text=json.dumps(
                    {
                        "verdict": "SUPPORTED",
                        "verdict_summary": "Should be overridden.",
                        "explanation": {
                            "summary": "Sources were off-topic.",
                            "evidence_assessment": "The retrieved page discusses an unrelated topic.",
                            "limitation": "No relevant disaster evidence was retrieved.",
                        },
                        "claim_points": ["Claim point"],
                        "source_points": ["Irrelevant point"],
                        "source_assessments": [
                            {
                                "id": "S1",
                                "classification": "UNRELATED",
                                "relevance": "low",
                                "stance": "irrelevant",
                            }
                        ],
                    }
                )
            )
        )

        assessment = assess_claim("Typhoon claim", [], live_evidence=[live])

        self.assertEqual(assessment.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(assessment.sources_retrieved, 1)
        self.assertEqual(assessment.relevant_sources, 0)
        self.assertEqual(len(assessment.sources), 1)
        self.assertEqual(assessment.sources[0].classification, "UNRELATED")
        self.assertEqual(assessment.comparison.source_points, [])
        self.assertEqual(assessment.evidence_strength.level, "NONE")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_outdated_or_undated_sources_cannot_support_current_claim(self, client_class) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        old_official = EvidenceItem(
            text="Classes suspended in Batangas City on August 5, 2026.",
            title="Batangas City Suspension",
            date="2026-08-05",
            url="https://batangascity.gov.ph/suspension-aug",
            source_type="live_web",
        )
        undated_news = EvidenceItem(
            text="Batangas City suspended classes due to heavy rainfall.",
            title="Batangas Suspension Update",
            url="https://www.rappler.com/nation/batangas-suspension",
            source_type="live_web",
        )
        client_class.return_value.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(
                {
                    "verdict": "SUPPORTED",
                    "verdict_summary": "Sources confirm suspension.",
                    "explanation": {
                        "summary": "Batangas City announced suspension.",
                        "evidence_assessment": "Old and undated notices mention Batangas suspension.",
                        "limitation": "Dates do not confirm today's status.",
                    },
                    "claim_points": ["Classes suspended in Batangas City today"],
                    "source_points": ["Suspension notice found"],
                    "source_assessments": [
                        {"id": "S1", "classification": "RELEVANT", "relevance": "high", "stance": "supports"},
                        {"id": "S2", "classification": "RELEVANT", "relevance": "high", "stance": "supports"},
                    ],
                }
            )
        )

        assessment = assess_claim(
            "Classes have been suspended in Batangas City due to heavy rainfall today.",
            [],
            live_evidence=[old_official, undated_news],
            now=fixed_now,
        )

        self.assertEqual(assessment.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertIn("outdated or lacked verified current dates", assessment.verdict_summary)
        self.assertEqual(assessment.relevant_sources, 0)
        self.assertEqual(assessment.evidence_strength.level, "NONE")
        self.assertTrue(all(src.stance == "neutral_or_context" for src in assessment.sources))
        self.assertEqual({src.classification for src in assessment.sources}, {"OUTDATED", "CONTEXTUAL"})
        config = client_class.return_value.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.seed, 42)

    @patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "test-key",
            "TAMARAW_GEMINI_MAX_ATTEMPTS": "3",
            "TAMARAW_GEMINI_RETRY_DELAY_SECONDS": "0",
        },
    )
    @patch("services.llm.genai.Client")
    def test_503_retries_emit_status_and_succeed(self, client_class) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        live = EvidenceItem(
            text="PAGASA issued a rainfall advisory today.",
            title="Rainfall Advisory",
            date="2026-11-26",
            url="https://www.pagasa.dost.gov.ph/rainfall",
            source_type="live_web",
        )
        success_response = SimpleNamespace(
            text=json.dumps(
                {
                    "verdict": "SUPPORTED",
                    "verdict_summary": "PAGASA confirms the rainfall advisory.",
                    "explanation": {
                        "summary": "Official advisory confirms heavy rain.",
                        "evidence_assessment": "A current PAGASA bulletin directly confirms the rainfall advisory.",
                        "limitation": "Only one official source was retrieved.",
                    },
                    "claim_points": ["Heavy rain advisory issued"],
                    "source_points": ["PAGASA issued rainfall advisory"],
                    "source_assessments": [
                        {"id": "S1", "classification": "RELEVANT", "relevance": "high", "stance": "supports"}
                    ],
                }
            )
        )
        client_class.return_value.models.generate_content.side_effect = [
            errors.ServerError(503, {"error": {"message": "Service Unavailable"}}, None),
            errors.ServerError(503, {"error": {"message": "Service Unavailable"}}, None),
            success_response,
        ]

        stages: list[tuple[str, str, str | None]] = []
        assessment = assess_claim(
            "PAGASA issued a rainfall advisory today.",
            [],
            live_evidence=[live],
            now=fixed_now,
            on_stage=lambda stage, status, detail: stages.append((stage, status, detail)),
        )

        self.assertEqual(assessment.verdict, "SUPPORTED")
        self.assertEqual(client_class.return_value.models.generate_content.call_count, 3)
        self.assertIn(
            ("analyzing_evidence", "in_progress", "Gemini AI service is busy (503). Retrying attempt 2 of 3..."),
            stages,
        )
        self.assertIn(
            ("analyzing_evidence", "in_progress", "Gemini AI service is busy (503). Retrying attempt 3 of 3..."),
            stages,
        )
        self.assertEqual(stages[-2][0:2], ("preparing_verdict", "in_progress"))
        self.assertEqual(stages[-1][0:2], ("preparing_verdict", "completed"))

    @patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "test-key",
            "TAMARAW_GEMINI_MAX_ATTEMPTS": "3",
            "TAMARAW_GEMINI_RETRY_DELAY_SECONDS": "0",
        },
    )
    @patch("services.llm.genai.Client")
    def test_503_exhausted_raises_retryable_error_and_marks_stage_failed(self, client_class) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        live = EvidenceItem(
            text="PAGASA advisory text.",
            title="Advisory",
            date="2026-11-26",
            url="https://www.pagasa.dost.gov.ph/advisory",
            source_type="live_web",
        )
        client_class.return_value.models.generate_content.side_effect = errors.ServerError(
            503, {"error": {"message": "Service Unavailable"}}, None
        )

        stages: list[tuple[str, str, str | None]] = []
        with self.assertRaises(GeminiAssessmentError) as ctx:
            assess_claim(
                "PAGASA advisory today.",
                [],
                live_evidence=[live],
                now=fixed_now,
                on_stage=lambda stage, status, detail: stages.append((stage, status, detail)),
            )

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(client_class.return_value.models.generate_content.call_count, 3)
        self.assertEqual(stages[-1][0], "analyzing_evidence")
        self.assertEqual(stages[-1][1], "failed")

    def test_no_evidence_emits_stage_progression_without_calling_gemini(self) -> None:
        stages: list[tuple[str, str, str | None]] = []
        assessment = assess_claim(
            "Unverified claim",
            [],
            live_evidence=[],
            on_stage=lambda stage, status, detail: stages.append((stage, status, detail)),
        )

        self.assertEqual(assessment.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(
            [(stage, status) for stage, status, _ in stages],
            [
                ("analyzing_evidence", "completed"),
                ("preparing_verdict", "in_progress"),
                ("preparing_verdict", "completed"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
