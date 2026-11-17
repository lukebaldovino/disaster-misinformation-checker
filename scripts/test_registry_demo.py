from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.document_management.hashing import stable_document_id
from backend.app.document_management.ingestion_manager import IngestionManager
from backend.app.document_management.registry import DocumentRegistry
from backend.app.document_management.registry_models import DocumentIdentity, VersionStatus
from backend.app.rag.pdf_ingestion import ReportChunk


class DemoPinecone:
    def __init__(self) -> None:
        self.fail = False
        self.vector_ids: list[str] = []

    def upsert_chunks(self, chunks, embeddings) -> int:
        if self.fail:
            raise RuntimeError("demo Pinecone failure")
        self.vector_ids.extend(
            f"{chunk.document_id}:{chunk.content_hash[:16]}:{chunk.chunk_index}" for chunk in chunks
        )
        return len(chunks)


def run() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "registry.db"
        pinecone = DemoPinecone()
        with DocumentRegistry(path) as registry:
            manager = IngestionManager(registry, pinecone)
            identity = DocumentIdentity(
                stable_document_id("PAGASA", "https://pagasa.gov.ph/demo"),
                "https://pagasa.gov.ph/demo", "PAGASA", "advisory", "typhoon",
            )

            print("[TEST 1] Registering new PAGASA document")
            first = manager.ingest(identity, [ReportChunk("Initial advisory", "demo", 1, 0)], [[0.1]])
            print(f"Document ID: {first.document_id}\nVersion: {first.version_number}\nStatus: {first.status.upper()}")
            print(f"Result: {'PASS' if first.version_number == 1 and first.status is VersionStatus.INDEXED else 'FAIL'}\n")

            print("[TEST 2] Registering identical document")
            duplicate = manager.ingest(identity, [ReportChunk("Initial advisory", "demo", 1, 0)], [[0.1]])
            print("Existing document detected.")
            print(f"Existing version: {duplicate.version_number}\nNew version created: {'NO' if not duplicate.created else 'YES'}")
            print(f"Result: {'PASS' if not duplicate.created and len(pinecone.vector_ids) == 1 else 'FAIL'}\n")

            print("[TEST 3] Registering updated document")
            updated = manager.ingest(identity, [ReportChunk("Updated advisory", "demo", 1, 0)], [[0.1]])
            versions = registry.versions(identity.document_id)
            print(f"Previous version: {versions[0].version_number}\nNew version: {updated.version_number}")
            print(f"Previous status: {versions[0].status.upper()}\nNew status: {updated.status.upper()}")
            print(f"Result: {'PASS' if versions[0].status is VersionStatus.SUPERSEDED else 'FAIL'}\n")

            print("[TEST 4] Registering PHIVOLCS document")
            other = DocumentIdentity(stable_document_id("PHIVOLCS", "https://phivolcs.gov.ph/demo"),
                                     "https://phivolcs.gov.ph/demo", "PHIVOLCS", "advisory", "earthquake")
            manager.ingest(other, [ReportChunk("Earthquake advisory", "demo", 1, 0)], [[0.1]])
            print(f"Document successfully registered.\nResult: {'PASS' if len(registry.documents_by_agency('PHIVOLCS')) == 1 else 'FAIL'}\n")

            print("[TEST 5] Simulating failed ingestion")
            pinecone.fail = True
            try:
                manager.ingest(identity, [ReportChunk("Failed replacement", "demo", 1, 0)], [[0.1]])
            except RuntimeError:
                pass
            failed = registry.versions(identity.document_id)[-1]
            preserved = registry.versions(identity.document_id)[-2].status is VersionStatus.INDEXED
            print(f"Previous active version preserved: {'YES' if preserved else 'NO'}\nError recorded: {'YES' if failed.error_message else 'NO'}")
            print(f"Result: {'PASS' if preserved and failed.status is VersionStatus.FAILED else 'FAIL'}\n")

        with DocumentRegistry(path) as reopened:
            print("[TEST 6] Database persistence")
            records = reopened.documents_by_agency("PAGASA")
            print(f"Records successfully retrieved after reopening database.\nResult: {'PASS' if records else 'FAIL'}")


if __name__ == "__main__":
    run()
