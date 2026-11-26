from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app.document_management.hashing import content_hash, stable_document_id
from backend.app.document_management.ingestion_manager import IngestionManager
from backend.app.document_management.registry import DocumentRegistry
from backend.app.document_management.registry_models import DocumentIdentity, VersionStatus
from backend.app.rag.pdf_ingestion import ReportChunk


class FakePinecone:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail = False

    def upsert_chunks(self, chunks, embeddings) -> int:
        if self.fail:
            raise RuntimeError("simulated Pinecone failure")
        ids = [f"{chunk.document_id}:{chunk.content_hash[:16]}:{chunk.chunk_index}" for chunk in chunks]
        self.calls.append(ids)
        return len(ids)


def document(agency: str, url: str, text: str) -> tuple[DocumentIdentity, list[ReportChunk]]:
    identity = DocumentIdentity(stable_document_id(agency, url), url, agency, "advisory", "earthquake")
    chunks = [ReportChunk(text, url, 1, 0, url=url)]
    return identity, chunks


class SQLiteRegistryTests(unittest.TestCase):
    def test_new_duplicate_update_agencies_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.db"
            writer = FakePinecone()
            with DocumentRegistry(path) as registry:
                identity, chunks = document("PAGASA", "https://pagasa.gov/a", "first clean report")
                manager = IngestionManager(registry, writer)
                first = manager.ingest(identity, chunks, [[0.1]])
                duplicate = manager.ingest(identity, chunks, [[0.1]])
                self.assertEqual((first.version_number, first.status), (1, VersionStatus.INDEXED))
                self.assertFalse(duplicate.created)
                self.assertEqual(len(writer.calls), 1)

                changed = manager.ingest(identity, document("PAGASA", "https://pagasa.gov/a", "updated report")[1], [[0.1]])
                self.assertEqual(changed.version_number, 2)
                self.assertEqual([version.status for version in registry.versions(identity.document_id)],
                                 [VersionStatus.SUPERSEDED, VersionStatus.INDEXED])

                for agency in ("PHIVOLCS", "NDRRMC"):
                    other, other_chunks = document(agency, f"https://{agency.lower()}.gov/a", agency)
                    manager.ingest(other, other_chunks, [[0.1]])
                self.assertEqual(len(registry.documents_by_agency("PHIVOLCS")), 1)

            with DocumentRegistry(path) as reopened:
                self.assertEqual(len(reopened.versions(identity.document_id)), 2)
                self.assertEqual(len(reopened.vector_ids(first.version_id)), 1)

    def test_failed_ingestion_preserves_active_version_and_records_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = FakePinecone()
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                identity, chunks = document("PAGASA", "https://pagasa.gov/failure", "stable")
                manager = IngestionManager(registry, writer)
                active = manager.ingest(identity, chunks, [[0.1]])
                writer.fail = True
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    manager.ingest(identity, document("PAGASA", "https://pagasa.gov/failure", "changed")[1], [[0.1]])
                versions = registry.versions(identity.document_id)
                self.assertEqual(registry.get_version(active.version_id).status, VersionStatus.INDEXED)
                self.assertEqual(versions[-1].status, VersionStatus.FAILED)
                self.assertIn("simulated", versions[-1].error_message or "")

    def test_constraints_and_hashes(self) -> None:
        self.assertEqual(content_hash("a\r\nb"), content_hash("a\nb"))
        with tempfile.TemporaryDirectory() as directory:
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                identity, chunks = document("PAGASA", "https://pagasa.gov/c", "content")
                manager = IngestionManager(registry, FakePinecone())
                result = manager.ingest(identity, chunks, [[0.1]])
                with self.assertRaisesRegex(Exception, "UNIQUE"):
                    registry.add_chunks(result.version_id, registry.vector_ids(result.version_id))
                with self.assertRaisesRegex(Exception, "FOREIGN KEY"):
                    registry.add_chunks(999999, ["orphan"])

    def test_retry_after_failed_version_with_existing_chunks_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = FakePinecone()
            with DocumentRegistry(Path(directory) / "registry.db") as registry:
                identity, chunks = document("PAGASA", "https://pagasa.gov/retry", "forecast body")
                manager = IngestionManager(registry, writer)
                first = manager.ingest(identity, chunks, [[0.1]])
                # Simulate a version left in FAILED state after chunks were already persisted.
                registry.mark_failed(first.version_id, "post-index failure")

                retried = manager.ingest(identity, chunks, [[0.1]])
                self.assertEqual(retried.version_id, first.version_id)
                self.assertEqual(retried.status, VersionStatus.INDEXED)
                self.assertEqual(len(registry.vector_ids(first.version_id)), 1)


if __name__ == "__main__":
    unittest.main()
