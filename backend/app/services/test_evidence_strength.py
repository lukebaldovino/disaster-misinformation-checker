import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from models.claims import EvidenceItem, SourceAssessment
from services.evidence_strength import build_citations_and_strength
from services.source_classifier import prepare_merged_sources


class EvidenceStrengthTests(unittest.TestCase):
    def test_strong_requires_official_and_independent_corroboration(self) -> None:
        merged = prepare_merged_sources(
            [
                EvidenceItem(
                    text="PAGASA bulletin.",
                    url="https://www.pagasa.dost.gov.ph/bulletin",
                    title="PAGASA Bulletin",
                    source_type="indexed",
                ),
                EvidenceItem(
                    text="NDRRMC sitrep.",
                    url="https://ndrrmc.gov.ph/sitrep",
                    title="NDRRMC SitRep",
                    source_type="live_web",
                ),
            ]
        )
        assessments = [
            SourceAssessment(id="S1", relevance="high", stance="contradicts", corroboration_group="pagasa-tcb"),
            SourceAssessment(id="S2", relevance="high", stance="contradicts", corroboration_group="ndrrmc-sitrep"),
        ]

        citations, strength = build_citations_and_strength(
            verdict="CONTRADICTED",
            merged_sources=merged,
            source_assessments=assessments,
        )

        self.assertEqual(len(citations), 2)
        self.assertEqual(strength.level, "STRONG")
        self.assertEqual(strength.bars, 4)
        self.assertEqual(strength.independent_source_count, 2)
        self.assertEqual(strength.summary, "Strong · 2 sources")

    def test_syndicated_articles_repeating_same_announcement_do_not_inflate_to_strong(self) -> None:
        merged = prepare_merged_sources(
            [
                EvidenceItem(
                    text="PAGASA bulletin #4.",
                    url="https://www.pagasa.dost.gov.ph/bulletin-4",
                    title="PAGASA Bulletin #4",
                    source_type="indexed",
                ),
                EvidenceItem(
                    text="Rappler quoting PAGASA bulletin #4.",
                    url="https://www.rappler.com/bulletin-4",
                    title="Rappler: PAGASA Bulletin #4",
                    source_type="live_web",
                ),
                EvidenceItem(
                    text="Inquirer quoting PAGASA bulletin #4.",
                    url="https://newsinfo.inquirer.net/bulletin-4",
                    title="Inquirer: PAGASA Bulletin #4",
                    source_type="live_web",
                ),
            ]
        )
        assessments = [
            SourceAssessment(id="S1", relevance="high", stance="supports", corroboration_group="pagasa-b4"),
            SourceAssessment(id="S2", relevance="high", stance="supports", corroboration_group="pagasa-b4"),
            SourceAssessment(id="S3", relevance="high", stance="supports", corroboration_group="pagasa-b4"),
        ]

        citations, strength = build_citations_and_strength(
            verdict="SUPPORTED",
            merged_sources=merged,
            source_assessments=assessments,
        )

        self.assertEqual(len(citations), 3)
        self.assertEqual(strength.independent_source_count, 1)
        self.assertEqual(strength.level, "MODERATE")
        self.assertEqual(strength.bars, 3)

    def test_conflicting_credible_sources_cap_strength_at_weak(self) -> None:
        merged = prepare_merged_sources(
            [
                EvidenceItem(
                    text="Official bulletin.",
                    url="https://www.pagasa.dost.gov.ph/a",
                    title="PAGASA",
                    source_type="indexed",
                ),
                EvidenceItem(
                    text="Conflicting news report.",
                    url="https://www.rappler.com/b",
                    title="Rappler",
                    source_type="live_web",
                ),
            ]
        )
        assessments = [
            SourceAssessment(id="S1", relevance="high", stance="supports", corroboration_group="a"),
            SourceAssessment(id="S2", relevance="high", stance="contradicts", corroboration_group="b"),
        ]

        _, strength = build_citations_and_strength(
            verdict="SUPPORTED",
            merged_sources=merged,
            source_assessments=assessments,
        )

        self.assertEqual(strength.level, "WEAK")
        self.assertEqual(strength.bars, 2)

    def test_social_only_sources_stay_weak(self) -> None:
        merged = prepare_merged_sources(
            [
                EvidenceItem(
                    text="Facebook claim.",
                    url="https://www.facebook.com/post/1",
                    title="PAGASA Official",
                    source_type="live_web",
                )
            ]
        )
        assessments = [
            SourceAssessment(id="S1", relevance="high", stance="supports", corroboration_group="fb-1")
        ]

        _, strength = build_citations_and_strength(
            verdict="SUPPORTED",
            merged_sources=merged,
            source_assessments=assessments,
        )

        self.assertEqual(strength.level, "WEAK")
        self.assertEqual(strength.bars, 1)

    def test_contextual_and_outdated_only_sources_return_none_strength(self) -> None:
        merged = prepare_merged_sources(
            [
                EvidenceItem(
                    text="General volcano preparedness tips.",
                    url="https://www.phivolcs.dost.gov.ph/guide",
                    title="Volcano Guide",
                    source_type="indexed",
                ),
                EvidenceItem(
                    text="Old earthquake report from August.",
                    url="https://www.phivolcs.dost.gov.ph/old",
                    title="Old Earthquake",
                    date="2026-08-01",
                    source_type="live_web",
                ),
            ]
        )
        assessments = [
            SourceAssessment(id="S1", classification="CONTEXTUAL", relevance="medium", stance="neutral_or_context"),
            SourceAssessment(id="S2", classification="OUTDATED", relevance="medium", stance="neutral_or_context"),
        ]

        citations, strength = build_citations_and_strength(
            verdict="INSUFFICIENT_EVIDENCE",
            merged_sources=merged,
            source_assessments=assessments,
        )

        self.assertEqual(len(citations), 2)
        self.assertEqual(strength.level, "NONE")
        self.assertEqual(strength.bars, 0)
        self.assertEqual(strength.source_count, 0)
        self.assertEqual(strength.independent_source_count, 0)

    def test_scientific_context_only_yields_weak_strength_instead_of_none(self) -> None:
        merged = prepare_merged_sources(
            [
                EvidenceItem(
                    text="PHIVOLCS guidance: earthquakes cannot be predicted.",
                    url="https://www.phivolcs.dost.gov.ph/faq-earthquake-prediction",
                    title="PHIVOLCS Earthquake Prediction FAQ",
                    source_type="live_web",
                )
            ]
        )
        assessments = [
            SourceAssessment(
                id="S1",
                classification="SCIENTIFIC_CONTEXT",
                relevance="medium",
                stance="neutral_or_context",
            )
        ]

        citations, strength = build_citations_and_strength(
            verdict="INSUFFICIENT_EVIDENCE",
            merged_sources=merged,
            source_assessments=assessments,
        )

        self.assertEqual(citations[0].classification, "SCIENTIFIC_CONTEXT")
        self.assertEqual(citations[0].classification_label, "Scientific Context")
        self.assertEqual(strength.level, "WEAK")
        self.assertEqual(strength.bars, 1)
        self.assertEqual(strength.independent_source_count, 0)
        self.assertIn("scientific context", strength.summary)


if __name__ == "__main__":
    unittest.main()
