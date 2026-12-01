import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from backend.app.document_management.registry import DocumentRegistry
from backend.app.rag.pdf_ingestion import ReportChunk
from backend.app.rag.retrieval import build_vectors, search_similar_chunks
from backend.app.services.temporal import MANILA_TZ, analyze_claim_temporality
from backend.app.worker import source_checker as source_checker_module
from backend.app.worker.models import DiscoveredDocument, DiscoveryResult
from backend.app.worker.source_checker import SourceChecker


class _FakeRetriever:
    def __init__(self, matches: list[dict]) -> None:
        self.matches = matches
        self.last_filter = None
        self.last_query_text = None

    def query_text(self, text: str, *, top_k: int = 5, model_name: str = "", filter=None):
        self.last_query_text = text
        self.last_filter = filter
        return {"matches": self.matches}


class TemporalRetrievalTests(unittest.TestCase):
    def test_build_vectors_persists_temporal_metadata(self) -> None:
        chunk = ReportChunk(
            "Forecast text",
            "pf.pdf",
            1,
            0,
            published_date="2026-11-26",
            published_ts=1795651200,
            valid_until="2026-11-27T00:00:00+08:00",
            valid_until_ts=1795737600,
            temporal_scope="daily_forecast",
            is_current=True,
            is_active=True,
            is_test=False,
        )
        vector = build_vectors([chunk], [[0.1] * 384])[0]
        meta = vector["metadata"]
        self.assertEqual(meta["published_ts"], 1795651200)
        self.assertEqual(meta["valid_until_ts"], 1795737600)
        self.assertEqual(meta["temporal_scope"], "daily_forecast")
        self.assertTrue(meta["is_active"])
        self.assertFalse(meta["is_test"])

    def test_search_filters_out_expired_historical_and_test_chunks_for_current_claims(self) -> None:
        now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        matches = [
            {
                "id": "old-tcb",
                "score": 0.95,
                "metadata": {
                    "text": "TCB Maymay",
                    "date": "05 August 2026",
                    "temporal_scope": "historical",
                    "is_current": False,
                },
            },
            {
                "id": "expired-pf",
                "score": 0.93,
                "metadata": {
                    "text": "Old daily forecast",
                    "published_date": "2026-11-24",
                    "valid_until": (now - timedelta(hours=2)).isoformat(),
                    "temporal_scope": "daily_forecast",
                },
            },
            {
                "id": "test-doc",
                "score": 0.99,
                "metadata": {
                    "text": "Test fixture",
                    "is_test": True,
                },
            },
            {
                "id": "fresh-pf",
                "score": 0.85,
                "metadata": {
                    "text": "Current forecast",
                    "published_date": "2026-11-26",
                    "valid_until": (now + timedelta(hours=12)).isoformat(),
                    "temporal_scope": "daily_forecast",
                    "is_current": True,
                },
            },
        ]
        retriever = _FakeRetriever(matches)
        profile = analyze_claim_temporality("Heavy rainfall warning in Batangas today", now=now)

        results = search_similar_chunks(
            "Heavy rainfall warning in Batangas today",
            retriever=retriever,
            temporal_profile=profile,
            now=now,
        )

        self.assertEqual([item["id"] for item in results], ["fresh-pf"])
        self.assertEqual(retriever.last_filter["is_test"], {"$ne": True})
        self.assertEqual(retriever.last_filter["temporal_scope"], {"$ne": "historical"})

    def test_search_allows_historical_chunks_for_historical_claims(self) -> None:
        now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        matches = [
            {
                "id": "old-tcb",
                "score": 0.91,
                "metadata": {
                    "text": "TCB #9 Maymay",
                    "date": "05 August 2026",
                    "temporal_scope": "historical",
                    "is_current": False,
                },
            }
        ]
        retriever = _FakeRetriever(matches)
        profile = analyze_claim_temporality("Was Signal No. 2 raised during Maymay in August 2026?", now=now)

        results = search_similar_chunks(
            "Was Signal No. 2 raised during Maymay in August 2026?",
            retriever=retriever,
            temporal_profile=profile,
            now=now,
        )

        self.assertEqual([item["id"] for item in results], ["old-tcb"])
        self.assertNotIn("temporal_scope", retriever.last_filter)

    def test_prediction_claim_uses_enriched_query_and_prioritizes_evergreen_science_by_score(self) -> None:
        now = datetime(2026, 11, 30, 10, 0, tzinfo=MANILA_TZ)
        matches = [
            {
                "id": "unrelated-current-volcano",
                "score": 0.28,
                "metadata": {
                    "text": "Mayon Volcano daily bulletin.",
                    "published_date": "2026-11-30",
                    "temporal_scope": "volcano_bulletin",
                    "is_current": True,
                },
            },
            {
                "id": "evergreen-eq-guide",
                "score": 0.84,
                "metadata": {
                    "text": "PHIVOLCS guidance on West Valley Fault and earthquake predictability.",
                    "temporal_scope": "evergreen_guide",
                    "document_type": "guide",
                    "is_current": True,
                },
            },
        ]
        retriever = _FakeRetriever(matches)
        profile = analyze_claim_temporality("The Big One will hit tomorrow.", now=now)

        results = search_similar_chunks(
            "The Big One will hit tomorrow.",
            retriever=retriever,
            temporal_profile=profile,
            top_k=2,
            now=now,
        )

        self.assertIn("PHIVOLCS", retriever.last_query_text)
        self.assertIn("West Valley Fault", retriever.last_query_text)
        self.assertEqual([item["id"] for item in results], ["evergreen-eq-guide", "unrelated-current-volcano"])

    def test_volcano_stream_retires_prior_bulletin_versions(self) -> None:
        class _TwoDayVolcanoAdapter:
            source_name = "PHIVOLCS"

            def __init__(self, bid: str, date_str: str) -> None:
                self.bid = bid
                self.date_str = date_str

            def discover(self) -> DiscoveryResult:
                return DiscoveryResult((
                    DiscoveredDocument(
                        source_url=f"https://wovodat.phivolcs.dost.gov.ph/bulletin/activity-mvo?bid={self.bid}&lang=en",
                        title=f"Mayon Volcano Summary Bulletin {self.date_str}",
                        document_type="volcano bulletin",
                        hazard_type="volcano",
                        published_date=self.date_str,
                        source_key=f"wovodat-bulletin:{self.bid}:en:activity-mvo",
                        bulletin_id=self.bid,
                        bulletin_date=self.date_str,
                        language="en",
                        temporal_scope="volcano_bulletin",
                        stream_key="PHIVOLCS:volcano:activity-mvo",
                    ),
                ))

        with tempfile.TemporaryDirectory() as directory:
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                writer = Mock()
                writer.upsert_chunks.side_effect = lambda chunks, _emb: len(chunks)
                checker = SourceChecker(registry, vector_writer=writer, attempts=1)

                with patch.object(source_checker_module, "extract_url_document", return_value=object()), \
                     patch.object(
                         source_checker_module,
                         "document_chunks",
                         side_effect=[
                             [ReportChunk("Mayon day 1", "src1", 1, 0)],
                             [ReportChunk("Mayon day 2", "src2", 1, 0)],
                         ],
                     ):
                    checker.run("PHIVOLCS", _TwoDayVolcanoAdapter("15180", "2026-11-23"))
                    checker.run("PHIVOLCS", _TwoDayVolcanoAdapter("15192", "2026-11-26"))

                writer.update_metadata.assert_called_once()
                retired_ids, metadata_patch = writer.update_metadata.call_args.args
                self.assertEqual(len(retired_ids), 1)
                self.assertFalse(metadata_patch["is_current"])
                self.assertEqual(metadata_patch["temporal_scope"], "historical")


if __name__ == "__main__":
    unittest.main()

