import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from models.claims import EvidenceItem
from services.source_classifier import prepare_merged_sources, sanitize_http_url


class SourceClassifierTests(unittest.TestCase):
    def test_official_agency_and_lgu_domains_are_marked_official(self) -> None:
        items = [
            EvidenceItem(
                text="Tropical cyclone bulletin text.",
                title="Severe Weather Bulletin #4",
                url="https://www.pagasa.dost.gov.ph/weather/bulletin?utm_source=test",
                source_type="live_web",
            ),
            EvidenceItem(
                text="Batangas City advisory text.",
                title="Preventive Evacuation Notice",
                url="https://batangascity.gov.ph/advisory",
                source_type="live_web",
            ),
        ]
        merged = prepare_merged_sources(items)

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].source_type, "official_agency")
        self.assertEqual(merged[0].source_type_label, "Official")
        self.assertTrue(merged[0].is_official)
        self.assertEqual(merged[0].domain, "pagasa.dost.gov.ph")
        self.assertEqual(merged[0].url, "https://www.pagasa.dost.gov.ph/weather/bulletin")

        self.assertEqual(merged[1].source_type, "lgu")
        self.assertEqual(merged[1].source_type_label, "Official")
        self.assertTrue(merged[1].is_official)

    def test_social_media_impersonating_agency_name_is_never_official(self) -> None:
        items = [
            EvidenceItem(
                text="PAGASA Official Update: City-wide evacuation! Comment: Is this real?",
                title="PAGASA Batangas City LGU NDRRMC Official Page",
                url="https://www.facebook.com/randompage/posts/12345?fbclid=abc",
                source_type="live_web",
            ),
            EvidenceItem(
                text="Breaking thread on X.",
                title="NDRRMC Alert",
                url="https://x.com/someuser/status/999",
                source_type="live_web",
            ),
        ]
        merged = prepare_merged_sources(items)

        for source in merged:
            self.assertEqual(source.source_type, "social_media")
            self.assertEqual(source.source_type_label, "Social Media")
            self.assertFalse(source.is_official)

    def test_merges_pinecone_chunks_and_overlapping_tavily_url(self) -> None:
        items = [
            EvidenceItem(
                text="Chunk 1 from bulletin.",
                score=0.81,
                source="PHIVOLCS",
                agency="PHIVOLCS",
                document_id="doc-phivolcs-1",
                title="Mayon Volcano Bulletin",
                url="https://wovodat.phivolcs.dost.gov.ph/bulletin/activity-mvo?bid=10&lang=en",
                source_type="indexed",
            ),
            EvidenceItem(
                text="Chunk 2 from same bulletin.",
                score=0.92,
                source="PHIVOLCS",
                agency="PHIVOLCS",
                document_id="doc-phivolcs-1",
                title="Mayon Volcano Bulletin",
                url="https://wovodat.phivolcs.dost.gov.ph/bulletin/activity-mvo?bid=10&lang=en",
                source_type="indexed",
            ),
            EvidenceItem(
                text="Live snippet from same URL.",
                score=0.88,
                url="https://wovodat.phivolcs.dost.gov.ph/bulletin/activity-mvo?lang=en&bid=10&utm_medium=web",
                source_type="live_web",
            ),
        ]

        merged = prepare_merged_sources(items)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].origin, "both")
        self.assertEqual(merged[0].max_score, 0.92)
        self.assertIn("Chunk 1 from bulletin.", merged[0].combined_text)
        self.assertIn("Chunk 2 from same bulletin.", merged[0].combined_text)
        self.assertIn("Live snippet from same URL.", merged[0].combined_text)

    def test_missing_title_uses_safe_non_fabricated_fallback_and_rejects_unsafe_urls(self) -> None:
        self.assertIsNone(sanitize_http_url("javascript:alert(1)"))
        self.assertIsNone(sanitize_http_url("https://user:pass@example.com/a"))

        items = [
            EvidenceItem(
                text="Local indexed PAGASA PDF report.",
                source="PAGASA",
                agency="PAGASA",
                document_id="local-pdf-1",
                document_type="report",
                url=None,
                source_type="indexed",
            ),
            EvidenceItem(
                text="Other website content.",
                url="https://example.org/notice",
                source_type="live_web",
            ),
        ]
        merged = prepare_merged_sources(items)

        self.assertEqual(merged[0].title, "PAGASA report")
        self.assertTrue(merged[0].is_official)
        self.assertIsNone(merged[0].url)

        self.assertEqual(merged[1].title, "Source from example.org")
        self.assertEqual(merged[1].source_type, "other")
        self.assertFalse(merged[1].is_official)


if __name__ == "__main__":
    unittest.main()
