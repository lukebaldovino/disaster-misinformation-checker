from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from backend.app.rag.pdf_ingestion import ReportChunk
from backend.app.rag.retrieval import chunk_id

from .hashing import content_hash
from .registry import DocumentRegistry
from .registry_models import DocumentIdentity, VersionResult, VersionStatus


class VectorWriter(Protocol):
    def upsert_chunks(self, chunks: Sequence[ReportChunk], embeddings: Sequence[Sequence[float]]) -> int:
        ...


class IndexerWriter:
    """Adapt the existing embedding/indexing function to the coordinator."""

    def __init__(self, indexer) -> None:
        self.indexer = indexer

    def upsert_chunks(self, chunks, embeddings) -> int:
        return self.indexer(chunks)


class IngestionManager:
    """Coordinate one extracted document through registry and vector storage."""

    def __init__(self, registry: DocumentRegistry, vector_writer: VectorWriter) -> None:
        self.registry = registry
        self.vector_writer = vector_writer

    def ingest(
        self,
        identity: DocumentIdentity,
        chunks: Sequence[ReportChunk],
        embeddings: Sequence[Sequence[float]],
        *,
        published_date: str | None = None,
    ) -> VersionResult:
        if not chunks:
            raise ValueError("chunks must not be empty")
        cleaned_text = "\n\n".join(chunk.text for chunk in chunks)
        digest = content_hash(cleaned_text)
        result = self.registry.register_document(
            identity, digest, published_date=published_date
        )
        if not result.created:
            if result.status is VersionStatus.INDEXED:
                return result
            if result.status is VersionStatus.FAILED:
                self.registry.set_status(result.version_id, VersionStatus.PROCESSING)
            else:
                self.registry.set_status(result.version_id, VersionStatus.PROCESSING)
        else:
            self.registry.set_status(result.version_id, VersionStatus.PROCESSING)

        prepared = [
            replace(
                chunk,
                document_id=identity.document_id,
                source_id=identity.source_id,
                agency=identity.agency,
                document_type=identity.document_type,
                hazard_type=identity.hazard_type,
                content_hash=digest,
            )
            for chunk in chunks
        ]
        vector_ids = [chunk_id(chunk) for chunk in prepared]
        try:
            count = self.vector_writer.upsert_chunks(prepared, embeddings)
            if count != len(vector_ids):
                raise ValueError(f"Vector writer stored {count} of {len(vector_ids)} chunks")
            self.registry.complete_indexing(result.version_id, vector_ids)
        except Exception as exc:
            self.registry.mark_failed(result.version_id, str(exc))
            raise
        return self.registry.get_version_result(result.version_id)
