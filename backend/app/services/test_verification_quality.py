import json
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from models.claims import EvidenceItem
from services.llm import GeminiAssessmentError, assess_claim
from services.temporal import MANILA_TZ


def _gemini_json(**overrides) -> SimpleNamespace:
    payload = {
        "verdict": "INSUFFICIENT_EVIDENCE",
        "verdict_summary": "Insufficient evidence.",
        "explanation": {
            "summary": "No reliable evidence confirms the claim.",
            "evidence_assessment": "Retrieved sources do not establish the claim.",
            "limitation": "Relevant official records are missing.",
        },
        "claim_points": ["Claim point"],
        "source_points": [],
        "source_assessments": [],
    }
    payload.update(overrides)
    return SimpleNamespace(text=json.dumps(payload))


class VerificationQualityTests(unittest.TestCase):
    FIXED_NOW = datetime(2026, 11, 30, 14, 0, tzinfo=MANILA_TZ)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_01_strong_directly_relevant_official_evidence(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="PAGASA and NDRRMC confirm Signal No. 2 in Batangas today.",
            explanation={
                "summary": "Official bulletins confirm Tropical Cyclone Wind Signal No. 2 is raised in Batangas.",
                "evidence_assessment": "Both PAGASA's current cyclone bulletin and NDRRMC's situation report directly state Signal No. 2 covers Batangas.",
                "limitation": "Signal levels may change with subsequent bulletins; monitor live updates.",
            },
            claim_points=["Signal No. 2 is raised in Batangas today"],
            source_points=[
                "PAGASA TCB #5 places Batangas under Signal No. 2",
                "NDRRMC SitRep confirms Signal No. 2 in Batangas",
            ],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "supports",
                    "corroboration_group": "pagasa-tcb-5",
                },
                {
                    "id": "S2",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "supports",
                    "corroboration_group": "ndrrmc-sitrep-5",
                },
            ],
        )

        matches = [
            {
                "score": 0.91,
                "metadata": {
                    "text": "PAGASA Tropical Cyclone Bulletin #5: Batangas is under Signal No. 2.",
                    "source": "PAGASA",
                    "agency": "PAGASA",
                    "title": "PAGASA TCB #5",
                    "published_date": "2026-11-30",
                    "url": "https://www.pagasa.dost.gov.ph/tcb-5",
                },
            }
        ]
        live = [
            EvidenceItem(
                text="NDRRMC SitRep #5 confirms Batangas under Signal No. 2 on Nov 30, 2026.",
                title="NDRRMC SitRep #5",
                date="2026-11-30",
                url="https://ndrrmc.gov.ph/sitrep-5",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "Signal No. 2 is raised in Batangas today.",
            matches,
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "SUPPORTED")
        self.assertEqual(result.evidence_strength.level, "STRONG")
        self.assertEqual(result.evidence_strength.bars, 4)
        self.assertEqual(result.sources_retrieved, 2)
        self.assertEqual(result.relevant_sources, 2)
        self.assertTrue(result.verification_timestamp.endswith("+08:00"))
        self.assertEqual([s.classification for s in result.sources], ["RELEVANT", "RELEVANT"])

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_02_relevant_evidence_contradicting_claim(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="CONTRADICTED",
            verdict_summary="PHIVOLCS bulletin shows Taal Volcano remains at Alert Level 1, not Level 4.",
            explanation={
                "summary": "Official PHIVOLCS monitoring contradicts the claim that Taal is under Alert Level 4.",
                "evidence_assessment": "PHIVOLCS's November 30, 2026 bulletin explicitly states Taal Volcano is under Alert Level 1.",
                "limitation": "Alert levels are subject to change if volcanic unrest escalates.",
            },
            claim_points=["Taal Volcano is under Alert Level 4 today"],
            source_points=["PHIVOLCS maintains Taal Volcano at Alert Level 1 on November 30, 2026"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "contradicts",
                    "corroboration_group": "phivolcs-taal-nov30",
                }
            ],
        )

        live = [
            EvidenceItem(
                text="Taal Volcano Bulletin 30 November 2026: Alert Level 1 (Low-level unrest) remains in effect.",
                title="Taal Volcano Bulletin",
                date="2026-11-30",
                url="https://www.phivolcs.dost.gov.ph/taal-nov-30",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "Taal Volcano is under Alert Level 4 today.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "CONTRADICTED")
        self.assertEqual(result.evidence_strength.level, "MODERATE")
        self.assertEqual(result.relevant_sources, 1)
        self.assertEqual(result.sources[0].classification, "RELEVANT")
        self.assertEqual(result.sources[0].stance, "contradicts")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_03_only_unrelated_sources_force_insufficient_and_none_strength(self, client_cls) -> None:
        # Even if Gemini erroneously marks verdict=SUPPORTED, UNRELATED sources force override + consistent explanation.
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="Claim is supported.",
            explanation={
                "summary": "Claim confirmed.",
                "evidence_assessment": "Confirmed by retrieved pages.",
                "limitation": "None.",
            },
            source_points=["Unrelated volcano monitoring"],
            source_assessments=[
                {"id": "S1", "classification": "UNRELATED", "relevance": "low", "stance": "irrelevant"},
                {"id": "S2", "classification": "UNRELATED", "relevance": "low", "stance": "irrelevant"},
            ],
        )

        live = [
            EvidenceItem(
                text="Mayon Volcano daily monitoring bulletin in Albay.",
                title="Mayon Bulletin",
                date="2026-11-30",
                url="https://www.phivolcs.dost.gov.ph/mayon",
                source_type="live_web",
            ),
            EvidenceItem(
                text="PAGASA marine gale warning for northern Luzon seaboards.",
                title="Gale Warning",
                date="2026-11-30",
                url="https://www.pagasa.dost.gov.ph/gale",
                source_type="live_web",
            ),
        ]

        result = assess_claim(
            "An earthquake occurred in Laguna today.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.evidence_strength.bars, 0)
        self.assertEqual(result.sources_retrieved, 2)
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.comparison.source_points, [])
        self.assertIn("did not directly address", result.explanation.summary.lower())
        self.assertIn("does not prove", result.explanation.limitation.lower())

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_04_contextual_only_sources_do_not_inflate_strength(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="INSUFFICIENT_EVIDENCE",
            verdict_summary="No reliable evidence confirms an earthquake in Laguna today.",
            explanation={
                "summary": "No reliable evidence was found confirming an earthquake in Laguna on November 30, 2026.",
                "evidence_assessment": "Retrieved documents only provide general earthquake preparedness guidance and do not report a specific event in Laguna.",
                "limitation": "Location-specific and date-specific seismic bulletins are missing.",
            },
            source_points=[],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "CONTEXTUAL",
                    "relevance": "medium",
                    "stance": "supports",  # Backend guardrail must cap CONTEXTUAL stance to neutral_or_context
                }
            ],
        )

        matches = [
            {
                "score": 0.72,
                "metadata": {
                    "text": "PHIVOLCS Earthquake Preparedness Guide: Drop, cover, and hold on.",
                    "source": "PHIVOLCS",
                    "agency": "PHIVOLCS",
                    "title": "Earthquake Preparedness Guide",
                    "temporal_scope": "evergreen_guide",
                    "url": "https://www.phivolcs.dost.gov.ph/preparedness",
                },
            }
        ]

        result = assess_claim(
            "An earthquake occurred in Laguna today.",
            matches,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.sources_retrieved, 1)
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.evidence_strength.bars, 0)
        self.assertEqual(result.sources[0].classification, "CONTEXTUAL")
        self.assertEqual(result.sources[0].stance, "neutral_or_context")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_05_time_sensitive_claim_with_outdated_sources(self, client_cls) -> None:
        # Source is 2 days older than today's date (2026-11-28 vs 2026-11-30) -> must be OUTDATED for "today"
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="An earthquake occurred in Laguna.",
            explanation={
                "summary": "Confirmed by PHIVOLCS.",
                "evidence_assessment": "PHIVOLCS reported a tremor.",
                "limitation": "None.",
            },
            source_points=["Earthquake reported on Nov 28"],
            source_assessments=[
                {"id": "S1", "classification": "RELEVANT", "relevance": "high", "stance": "supports"}
            ],
        )

        live = [
            EvidenceItem(
                text="Earthquake Information No. 1: Magnitude 3.2 tremor in Laguna on 28 November 2026.",
                title="PHIVOLCS Earthquake Info Nov 28",
                date="2026-11-28",
                url="https://www.phivolcs.dost.gov.ph/eq-nov-28",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "An earthquake occurred in Laguna today.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.sources[0].classification, "OUTDATED")
        self.assertEqual(result.sources[0].classification_label, "Outdated")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_06_claim_with_undated_sources(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="Claim supported.",
            explanation={
                "summary": "Flooding confirmed.",
                "evidence_assessment": "Undated LGU notice mentions flooding.",
                "limitation": "No date on notice.",
            },
            source_points=["Flooding notice"],
            source_assessments=[
                {"id": "S1", "classification": "RELEVANT", "relevance": "high", "stance": "supports"}
            ],
        )

        live = [
            EvidenceItem(
                text="Flood advisory in low-lying barangays of Laguna.",
                title="Laguna Flood Notice",
                url="https://laguna.gov.ph/flood-advisory",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "Severe flooding is happening in Laguna right now.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.sources[0].classification, "CONTEXTUAL")
        self.assertEqual(result.sources[0].stance, "neutral_or_context")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_07_wrong_geographic_location_classified_unrelated(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="INSUFFICIENT_EVIDENCE",
            verdict_summary="No reliable evidence confirms an earthquake in Laguna today.",
            explanation={
                "summary": "No evidence was found confirming an earthquake in Laguna on November 30, 2026.",
                "evidence_assessment": "Retrieved earthquake reports pertain to Davao Oriental, not Laguna.",
                "limitation": "No Laguna-specific seismic data was retrieved.",
            },
            source_points=[],
            source_assessments=[
                {"id": "S1", "classification": "UNRELATED", "relevance": "low", "stance": "irrelevant"}
            ],
        )

        live = [
            EvidenceItem(
                text="Magnitude 4.8 earthquake struck Davao Oriental on November 30, 2026.",
                title="Davao Earthquake Bulletin",
                date="2026-11-30",
                url="https://www.phivolcs.dost.gov.ph/eq-davao-nov-30",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "An earthquake occurred in Laguna today.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.sources_retrieved, 1)
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.sources[0].classification, "UNRELATED")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_08_multiple_chunks_from_single_document_deduplicated(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="A single PAGASA bulletin confirms Signal No. 1 in Batangas.",
            explanation={
                "summary": "PAGASA Tropical Cyclone Bulletin #2 confirms Signal No. 1 in Batangas.",
                "evidence_assessment": "Multiple sections of the same PAGASA bulletin confirm Signal No. 1.",
                "limitation": "Only one official document was retrieved; no independent second agency report was found.",
            },
            claim_points=["Signal No. 1 in Batangas"],
            source_points=["PAGASA TCB #2 raises Signal No. 1 over Batangas"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "supports",
                    "corroboration_group": "pagasa-tcb-2",
                }
            ],
        )

        matches = [
            {
                "score": 0.90,
                "metadata": {
                    "text": "TCB #2 Section 1: Batangas under Signal No. 1.",
                    "source": "PAGASA",
                    "agency": "PAGASA",
                    "document_id": "pagasa-tcb-2",
                    "title": "PAGASA TCB #2",
                    "published_date": "2026-11-30",
                },
            },
            {
                "score": 0.88,
                "metadata": {
                    "text": "TCB #2 Section 2: Winds of 39-61 km/h expected in Batangas.",
                    "source": "PAGASA",
                    "agency": "PAGASA",
                    "document_id": "pagasa-tcb-2",
                    "title": "PAGASA TCB #2",
                    "published_date": "2026-11-30",
                },
            },
            {
                "score": 0.86,
                "metadata": {
                    "text": "TCB #2 Section 3: Next bulletin at 11:00 PM.",
                    "source": "PAGASA",
                    "agency": "PAGASA",
                    "document_id": "pagasa-tcb-2",
                    "title": "PAGASA TCB #2",
                    "published_date": "2026-11-30",
                },
            },
        ]

        result = assess_claim(
            "Signal No. 1 is raised in Batangas today.",
            matches,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.sources_retrieved, 1)
        self.assertEqual(result.relevant_sources, 1)
        self.assertEqual(result.evidence_strength.independent_source_count, 1)
        self.assertEqual(result.evidence_strength.level, "MODERATE")

    def test_09_no_retrieved_sources_returns_transparent_insufficient(self) -> None:
        result = assess_claim(
            "An earthquake occurred in Laguna today.",
            [],
            live_evidence=[],
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.sources_retrieved, 0)
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.evidence_strength.level, "NONE")
        self.assertEqual(result.evidence_strength.bars, 0)
        self.assertEqual(result.sources, [])
        self.assertIn("does not prove", result.explanation.limitation.lower())
        self.assertTrue(result.verification_timestamp.endswith("+08:00"))

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_10_conflicting_pinecone_and_tavily_caps_strength_at_weak(self, client_cls) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="Sources conflict on the class suspension status.",
            explanation={
                "summary": "Official and news sources conflict regarding class suspension today.",
                "evidence_assessment": "Indexed LGU advisory supports suspension while live news reports classes resumed.",
                "limitation": "Conflicting reports prevent strong verification.",
            },
            claim_points=["Classes suspended in Batangas today"],
            source_points=["Sources give conflicting suspension updates"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "supports",
                    "corroboration_group": "lgu-notice",
                },
                {
                    "id": "S2",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "contradicts",
                    "corroboration_group": "news-update",
                },
            ],
        )

        matches = [
            {
                "score": 0.89,
                "metadata": {
                    "text": "Batangas LGU suspends classes on Nov 30, 2026.",
                    "source": "PAGASA",
                    "agency": "DILG",
                    "title": "Suspension Notice",
                    "published_date": "2026-11-30",
                    "url": "https://batangascity.gov.ph/suspend-nov30",
                },
            }
        ]
        live = [
            EvidenceItem(
                text="Classes in Batangas City have resumed as of Nov 30, 2026 afternoon.",
                title="Rappler Batangas Update",
                date="2026-11-30",
                url="https://www.rappler.com/nation/batangas-resume",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "Classes are suspended in Batangas today.",
            matches,
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.evidence_strength.level, "WEAK")
        self.assertEqual(result.evidence_strength.bars, 2)
        self.assertEqual(result.relevant_sources, 2)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_11_malformed_or_incomplete_gemini_response_raises_safe_error(self, client_cls) -> None:
        live = [
            EvidenceItem(
                text="PAGASA advisory.",
                title="Advisory",
                date="2026-11-30",
                url="https://www.pagasa.dost.gov.ph/advisory",
                source_type="live_web",
            )
        ]

        for bad_text in (
            "{bad json",
            json.dumps(
                {
                    "verdict": "SUPPORTED",
                    "verdict_summary": "Missing limitation field.",
                    "explanation": {
                        "summary": "Only summary provided.",
                        "evidence_assessment": "Assessment provided.",
                    },
                    "claim_points": [],
                    "source_points": [],
                    "source_assessments": [],
                }
            ),
        ):
            with self.subTest(bad_text=bad_text[:30]):
                client_cls.return_value.models.generate_content.return_value = SimpleNamespace(
                    text=bad_text
                )
                with self.assertRaises(GeminiAssessmentError):
                    assess_claim(
                        "Flood warning in Batangas today",
                        [],
                        live_evidence=live,
                        now=self.FIXED_NOW,
                    )

    @patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "test-key",
            "TAMARAW_GEMINI_MAX_ATTEMPTS": "2",
            "TAMARAW_GEMINI_RETRY_DELAY_SECONDS": "0",
        },
    )
    @patch("services.llm.genai.Client")
    def test_12_gemini_503_raises_retryable_503_error(self, client_cls) -> None:
        live = [
            EvidenceItem(
                text="PAGASA advisory.",
                title="Advisory",
                date="2026-11-30",
                url="https://www.pagasa.dost.gov.ph/advisory",
                source_type="live_web",
            )
        ]
        client_cls.return_value.models.generate_content.side_effect = errors.ServerError(
            503, {"error": {"message": "Service Unavailable"}}, None
        )

        with self.assertRaises(GeminiAssessmentError) as ctx:
            assess_claim(
                "Flood warning in Batangas today",
                [],
                live_evidence=live,
                now=self.FIXED_NOW,
            )

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertTrue(ctx.exception.retryable)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_13_prediction_claim_preserves_insufficient_evidence_and_uses_scientific_context(
        self, client_cls
    ) -> None:
        # Even if Gemini mislabels an evergreen scientific guide as CONTRADICTED, backend guardrail
        # keeps it as SCIENTIFIC_CONTEXT and preserves INSUFFICIENT_EVIDENCE for "The Big One will hit tomorrow."
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="CONTRADICTED",
            verdict_summary="Earthquakes cannot be predicted.",
            explanation={
                "summary": "No earthquake will hit tomorrow.",
                "evidence_assessment": "PHIVOLCS says earthquakes cannot be predicted.",
                "limitation": "None.",
            },
            source_points=["PHIVOLCS states earthquakes cannot be predicted"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "contradicts",
                }
            ],
        )

        live = [
            EvidenceItem(
                text="PHIVOLCS clarifies that earthquakes, including along the West Valley Fault, cannot be predicted by date or time.",
                title="PHIVOLCS Earthquake Prediction Guidance",
                date="2024-03-15",
                url="https://www.phivolcs.dost.gov.ph/faq-earthquake-prediction",
                temporal_scope="evergreen_guide",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "The Big One will hit tomorrow.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.claim_type, "specific_prediction")
        self.assertEqual(result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.relevant_sources, 0)
        self.assertEqual(result.scientific_context_sources, 1)
        self.assertEqual(result.evidence_strength.level, "WEAK")
        self.assertEqual(result.evidence_strength.bars, 1)
        self.assertEqual(result.sources[0].classification, "SCIENTIFIC_CONTEXT")
        self.assertEqual(result.sources[0].classification_label, "Scientific Context")
        self.assertIn("does not prove", result.explanation.limitation.lower())

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_14_agency_attributed_prediction_claim_distinguishes_scientific_context_vs_refutation(
        self, client_cls
    ) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="CONTRADICTED",
            verdict_summary="PHIVOLCS explicitly states it does not issue earthquake predictions.",
            explanation={
                "summary": "Official PHIVOLCS guidance contradicts the claim that PHIVOLCS predicted an earthquake for next week.",
                "evidence_assessment": "An official PHIVOLCS statement confirms the agency never issues date-specific earthquake predictions.",
                "limitation": "While PHIVOLCS did not predict an earthquake, seismic hazards can still occur without warning.",
            },
            claim_points=["PHIVOLCS predicted a major earthquake next week"],
            source_points=["PHIVOLCS states it cannot and does not predict earthquakes"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "contradicts",
                    "corroboration_group": "phivolcs-no-prediction",
                }
            ],
        )

        live = [
            EvidenceItem(
                text="PHIVOLCS Advisory: PHIVOLCS has not issued any prediction of a major earthquake next week and reiterates earthquakes cannot be predicted.",
                title="PHIVOLCS Official Advisory",
                date="2026-11-30",
                url="https://www.phivolcs.dost.gov.ph/advisory-no-prediction",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "PHIVOLCS has predicted that a major earthquake will happen next week.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.claim_type, "specific_prediction")
        self.assertEqual(result.verdict, "CONTRADICTED")
        self.assertEqual(result.relevant_sources, 1)
        self.assertEqual(result.evidence_strength.level, "MODERATE")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_15_general_scientific_statement_contradicted_by_authoritative_guidance(
        self, client_cls
    ) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="CONTRADICTED",
            verdict_summary="Authoritative scientific guidance confirms earthquakes cannot be accurately predicted days in advance.",
            explanation={
                "summary": "Scientific evidence contradicts the claim that earthquakes can be accurately predicted days ahead.",
                "evidence_assessment": "PHIVOLCS and DOST scientific documentation explicitly state no reliable method exists to predict earthquake dates.",
                "limitation": "Short-term earthquake early warning only detects seismic waves seconds after rupture begins.",
            },
            claim_points=["Earthquakes can be predicted accurately days before they happen"],
            source_points=["PHIVOLCS states earthquakes cannot be reliably predicted in advance"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "contradicts",
                    "corroboration_group": "phivolcs-eq-science",
                }
            ],
        )

        matches = [
            {
                "score": 0.89,
                "metadata": {
                    "text": "PHIVOLCS Guide: No scientific method currently exists to accurately predict earthquakes days in advance.",
                    "source": "PHIVOLCS",
                    "agency": "PHIVOLCS",
                    "title": "PHIVOLCS Earthquake Preparedness & Science Guide",
                    "temporal_scope": "evergreen_guide",
                    "url": "https://www.phivolcs.dost.gov.ph/eq-science",
                },
            }
        ]

        result = assess_claim(
            "Earthquakes can be predicted accurately several days before they happen.",
            matches,
            now=self.FIXED_NOW,
        )

        self.assertEqual(result.claim_type, "general_scientific")
        self.assertEqual(result.verdict, "CONTRADICTED")
        self.assertEqual(result.relevant_sources, 1)
        self.assertEqual(result.evidence_strength.level, "MODERATE")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_16_unanchored_warning_allows_recent_and_undated_official_sources(
        self, client_cls
    ) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="SUPPORTED",
            verdict_summary="PAGASA issued a flood advisory covering Batangas.",
            explanation={
                "summary": "Official PAGASA flood advisory confirms active flood warnings in Batangas.",
                "evidence_assessment": "PAGASA's recent flood advisory places Batangas under flood watch.",
                "limitation": "Monitor official PAGASA bulletins for subsequent updates.",
            },
            claim_points=["Flood warning in Batangas"],
            source_points=["PAGASA flood advisory lists Batangas"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "supports",
                    "corroboration_group": "pagasa-flood-batangas",
                }
            ],
        )

        # Case A: 3-day-old recent bulletin should still verify an unanchored claim.
        recent_live = [
            EvidenceItem(
                text="PAGASA General Flood Advisory: Minor to moderate flooding expected in Batangas.",
                title="PAGASA Flood Advisory - Batangas",
                date="2026-11-27",
                url="https://www.pagasa.dost.gov.ph/flood-advisory-batangas",
                source_type="live_web",
            )
        ]
        recent_result = assess_claim(
            "Flood warning in Batangas",
            [],
            live_evidence=recent_live,
            now=self.FIXED_NOW,
        )
        self.assertEqual(recent_result.verdict, "SUPPORTED")
        self.assertEqual(recent_result.relevant_sources, 1)

        # Case B: Undated live official agency bulletin should also verify an unanchored claim.
        undated_live = [
            EvidenceItem(
                text="PAGASA Flood Advisory: Heavy rain and flooding warning active for Batangas.",
                title="PAGASA Flood Advisory",
                date=None,
                url="https://www.pagasa.dost.gov.ph/flood-advisory",
                source_type="live_web",
            )
        ]
        undated_result = assess_claim(
            "Flood warning in Batangas",
            [],
            live_evidence=undated_live,
            now=self.FIXED_NOW,
        )
        self.assertEqual(undated_result.verdict, "SUPPORTED")
        self.assertEqual(undated_result.relevant_sources, 1)

        # Case C: Undated social-media post must still NOT verify even an unanchored claim.
        undated_social = [
            EvidenceItem(
                text="May flood warning daw sa Batangas sabi ng post.",
                title="Facebook User Post",
                date=None,
                url="https://www.facebook.com/random/posts/999",
                source_type="live_web",
            )
        ]
        social_result = assess_claim(
            "Flood warning in Batangas",
            [],
            live_evidence=undated_social,
            now=self.FIXED_NOW,
        )
        self.assertEqual(social_result.verdict, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(social_result.relevant_sources, 0)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_17_official_undated_source_can_contradict_day_pinned_claim(
        self, client_cls
    ) -> None:
        client_cls.return_value.models.generate_content.return_value = _gemini_json(
            verdict="CONTRADICTED",
            verdict_summary="PHIVOLCS advisory states no tsunami warning has been issued.",
            explanation={
                "summary": "Official PHIVOLCS guidance contradicts the claimed tsunami warning.",
                "evidence_assessment": "The PHIVOLCS bulletin states no tsunami threat or warning is in effect.",
                "limitation": "Only official PHIVOLCS tsunami bulletins were evaluated.",
            },
            claim_points=["PHIVOLCS issued an earthquake tsunami warning today"],
            source_points=["PHIVOLCS states no tsunami warning is in effect"],
            source_assessments=[
                {
                    "id": "S1",
                    "classification": "RELEVANT",
                    "relevance": "high",
                    "stance": "contradicts",
                    "corroboration_group": "phivolcs-tsunami",
                }
            ],
        )

        live = [
            EvidenceItem(
                text="PHIVOLCS Tsunami Information: No tsunami threat to the Philippines; no tsunami warning issued.",
                title="PHIVOLCS Tsunami Information",
                date=None,
                url="https://www.phivolcs.dost.gov.ph/tsunami-info",
                source_type="live_web",
            )
        ]

        result = assess_claim(
            "PHIVOLCS issued a tsunami warning today.",
            [],
            live_evidence=live,
            now=self.FIXED_NOW,
        )
        self.assertEqual(result.verdict, "CONTRADICTED")
        self.assertEqual(result.relevant_sources, 1)


if __name__ == "__main__":
    unittest.main()
