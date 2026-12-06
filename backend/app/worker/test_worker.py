from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from backend.app.document_management.registry import DocumentRegistry
from backend.app.document_management.hashing import stable_document_id
from backend.app.rag.pdf_ingestion import ReportChunk

from .adapters.pagasa import PagasaAdapter
from .adapters.phivolcs import PhivolcsWovodatAdapter
from .migrate_registry import migrate_json
from .models import DiscoveredDocument, DiscoveryResult
from .scheduler import build_scheduler
from . import source_checker as source_checker_module
from .source_checker import SourceChecker


class FixtureAdapter:
    source_name = "PAGASA"

    def discover(self) -> DiscoveryResult:
        return DiscoveryResult((
            DiscoveredDocument("https://pagasa.test/advisory", title="Advisory"),
        ))


class WorkerTests(unittest.TestCase):
    def test_pagasa_discovery_returns_fixed_forecast_pdf(self) -> None:
        result = PagasaAdapter().discover()
        self.assertEqual(len(result.documents), 1)
        document = result.documents[0]
        self.assertEqual(document.source_url, PagasaAdapter.DEFAULT_FORECAST_URL)
        self.assertEqual(document.document_type, "report")
        self.assertEqual(document.source_key, "PAGASA:daily-weather-forecast")

    def test_migration_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "registry.json"
            source.write_text(
                '{"legacy": [{"source_url": "https://example.test/a", "content_hash": "abc",'
                ' "vector_ids": ["v1"], "retrieved_at": "2026-01-01T00:00:00+00:00"}]}',
                encoding="utf-8",
            )
            with DocumentRegistry(root / "registry.db") as registry:
                self.assertEqual(migrate_json(source, registry)["imported"], 1)
                self.assertEqual(migrate_json(source, registry)["skipped"], 1)
                self.assertEqual(len(registry.documents_by_agency("HTML")), 1)
                self.assertEqual(len(registry.source_configs()), 0)

    def test_dry_run_does_not_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                indexer = Mock(return_value=1)
                checker = SourceChecker(registry, indexer=indexer)
                with patch.object(
                    source_checker_module, "extract_url_document", return_value=object()
                ), patch.object(
                    source_checker_module,
                    "document_chunks",
                    return_value=[ReportChunk("usable text", "source", 1, 0)],
                ):
                    result = checker.run("PAGASA", FixtureAdapter(), dry_run=True)
                self.assertEqual(result["skipped"], 1)
                indexer.assert_not_called()

    def test_changed_pdf_creates_new_version_and_unchanged_pdf_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                writer = Mock()
                writer.upsert_chunks.side_effect = lambda chunks, _embeddings: len(chunks)
                checker = SourceChecker(registry, vector_writer=writer, attempts=1)
                response = Mock(content=b"%PDF-forecast")
                chunks = [ReportChunk("forecast text", "source", 1, 0)]
                with patch.object(source_checker_module, "fetch_source", return_value=response), \
                     patch.object(source_checker_module, "collect_pdf_chunks", return_value=(chunks, None)):
                    first = checker.run("PAGASA", PagasaAdapter())
                    second = checker.run("PAGASA", PagasaAdapter())
                self.assertEqual(first["processed"], 1)
                self.assertEqual(writer.upsert_chunks.call_args.args[1], [])
                self.assertEqual(second["processed"], 0)
                self.assertEqual(second["skipped"], 1)
                self.assertEqual(len(registry.versions(
                    stable_document_id("PAGASA", "PAGASA:daily-weather-forecast")
                )), 1)
                response.content = b"%PDF-forecast-v2"
                changed_chunks = [ReportChunk("changed forecast", "source", 1, 0)]
                with patch.object(source_checker_module, "fetch_source", return_value=response), \
                     patch.object(source_checker_module, "collect_pdf_chunks",
                                  return_value=(changed_chunks, None)):
                    changed = checker.run("PAGASA", PagasaAdapter())
                self.assertEqual(changed["processed"], 1)
                self.assertEqual(len(registry.versions(
                    stable_document_id("PAGASA", "PAGASA:daily-weather-forecast")
                )), 2)

    def test_download_failure_preserves_active_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                writer = Mock()
                writer.upsert_chunks.side_effect = lambda chunks, _embeddings: len(chunks)
                checker = SourceChecker(registry, vector_writer=writer, attempts=1)
                with patch.object(source_checker_module, "fetch_source", return_value=Mock(content=b"%PDF")), \
                     patch.object(source_checker_module, "collect_pdf_chunks",
                                  return_value=([ReportChunk("forecast text", "source", 1, 0)], None)):
                    checker.run("PAGASA", PagasaAdapter())
                active_before = registry.active_version(
                    stable_document_id("PAGASA", "PAGASA:daily-weather-forecast")
                )
                with patch.object(
                    source_checker_module, "fetch_source", side_effect=RuntimeError("HTTP 404")
                ):
                    result = checker.run("PAGASA", PagasaAdapter())
                active_after = registry.active_version(
                    stable_document_id("PAGASA", "PAGASA:daily-weather-forecast")
                )
                self.assertEqual(result["status"], "failed")
                self.assertEqual(active_after.version_id, active_before.version_id)

    def test_scheduler_uses_independent_12_hour_and_hourly_intervals(self) -> None:
        registry = Mock()
        scheduler = build_scheduler(registry, index_url=PagasaAdapter.DEFAULT_FORECAST_URL)
        pagasa = scheduler.get_job("source:PAGASA")
        phivolcs = scheduler.get_job("source:PHIVOLCS")
        self.assertIsNotNone(pagasa)
        self.assertIsNotNone(phivolcs)
        self.assertEqual(str(pagasa.trigger.timezone), "Asia/Manila")
        self.assertEqual(str(phivolcs.trigger.timezone), "Asia/Manila")
        self.assertEqual(pagasa.trigger.interval.total_seconds(), 43200)
        self.assertEqual(phivolcs.trigger.interval.total_seconds(), 3600)
        self.assertEqual(pagasa.max_instances, 1)
        self.assertEqual(phivolcs.max_instances, 1)

    def test_phivolcs_adapter_discovers_english_entries(self) -> None:
        html = """
        <html><body>
        <a href="/bulletin/activity-bvo?bid=15181&lang=en">
          <p>Bulusan Volcano Summary Bulletin English 23 November 2026</p>
        </a>
        <a href="/bulletin/activity-mvo?bid=15180&lang=en">
          <p>Mayon Volcano Summary Bulletin English 23 November 2026</p>
        </a>
        </body></html>
        """
        response = Mock(
            text=html,
            url="https://wovodat.phivolcs.dost.gov.ph/bulletin/list-of-bulletin",
            headers={"Content-Type": "text/html"},
        )
        response.raise_for_status.return_value = None
        adapter = PhivolcsWovodatAdapter()
        with patch("backend.app.worker.adapters.phivolcs.requests.get", return_value=response):
            result = adapter.discover()
        self.assertEqual(len(result.documents), 2)
        bulusan = next(document for document in result.documents if document.volcano_name.startswith("Bulusan"))
        self.assertEqual(bulusan.bulletin_id, "15181")
        self.assertEqual(bulusan.language, "en")
        self.assertEqual(bulusan.bulletin_date, "23 November 2026")
        self.assertIn("lang=en", bulusan.source_url)

    def test_worker_skips_when_source_lock_is_held(self) -> None:
        from . import worker as worker_module

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "registry.db"
            with DocumentRegistry(db_path) as registry:
                self.assertTrue(registry.acquire_lock("source:PAGASA", "other-runner", ttl_seconds=600))
            result = worker_module.run_source("PAGASA", registry_path=db_path, dry_run=True)
            self.assertEqual(result["status"], "locked")
            self.assertEqual(result["processed"], 0)

    def test_worker_cli_exits_nonzero_on_failed_run(self) -> None:
        from . import worker as worker_module

        with (
            patch.object(worker_module, "run_source", return_value={"status": "failed", "errors": ["boom"]}),
            patch.object(sys, "argv", ["worker.py", "--source", "PAGASA"]),
        ):
            with self.assertRaises(SystemExit) as ctx:
                worker_module.main()
            self.assertEqual(ctx.exception.code, 1)

    def test_adapter_registry_builds_both_pagasa_and_phivolcs(self) -> None:
        from .adapters.registry import build_adapter

        pagasa = build_adapter("PAGASA", {"adapter": "pagasa"})
        phivolcs = build_adapter("PHIVOLCS", {"adapter": "phivolcs_wovodat"})
        self.assertEqual(pagasa.source_name, "PAGASA")
        self.assertEqual(phivolcs.source_name, "PHIVOLCS")


if __name__ == "__main__":
    unittest.main()
