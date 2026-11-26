from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from backend.app.rag.pdf_ingestion import ReportChunk
from backend.app.rag.retrieval import chunk_id

from .hashing import content_hash
from .registry import DocumentRegistry
from .registry_models import DocumentIdentity, VersionResult, VersionStatus

LOGGER = logging.getLogger(__name__)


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
        valid_until: str | None = None,
        is_current: bool = True,
        is_test: bool = False,
        preserve_history: bool = False,
    ) -> VersionResult:
        if not chunks:
            raise ValueError("chunks must not be empty")
        cleaned_text = "\n\n".join(chunk.text for chunk in chunks)
        digest = content_hash(cleaned_text)
        previous = self.registry.active_version(identity.document_id)
        old_vector_ids = self.registry.vector_ids(previous.version_id) if previous else []
        resolved_published = published_date or chunks[0].published_date or chunks[0].date
        resolved_valid_until = valid_until or chunks[0].valid_until
        result = self.registry.register_document(
            identity,
            digest,
            published_date=resolved_published,
            valid_until=resolved_valid_until,
            is_current=is_current,
            is_test=is_test,
        )
        if not result.created:
            if result.status is VersionStatus.INDEXED:
                return result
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
                temporal_scope=chunk.temporal_scope or identity.temporal_scope,
                published_date=chunk.published_date or resolved_published,
                valid_until=chunk.valid_until or resolved_valid_until,
                is_current=is_current if chunk.is_current is None else chunk.is_current,
                is_active=is_current and not is_test if chunk.is_active else False,
                is_test=is_test or chunk.is_test,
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

        retired_stream_ids: list[str] = []
        if identity.stream_key:
            try:
                retired_stream_ids = self.registry.retire_prior_stream_versions(
                    identity.stream_key,
                    identity.document_id,
                )
            except Exception as exc:
                LOGGER.warning(
                    "New stream version indexed but prior stream retirement failed for %s: %s",
                    identity.stream_key,
                    exc,
                )

        update_metadata = getattr(self.vector_writer, "update_metadata", None)
        delete_vectors = getattr(self.vector_writer, "delete_vectors", None)

        if retired_stream_ids and callable(update_metadata):
            try:
                update_metadata(
                    retired_stream_ids,
                    {"is_current": False, "is_active": False, "temporal_scope": "historical"},
                )
            except Exception as exc:
                LOGGER.warning(
                    "New stream version indexed but prior stream metadata update failed for %s: %s",
                    identity.stream_key,
                    exc,
                )

        stale_same_doc_ids = [vector_id for vector_id in old_vector_ids if vector_id not in vector_ids]
        if stale_same_doc_ids:
            if preserve_history and callable(update_metadata):
                try:
                    update_metadata(
                        stale_same_doc_ids,
                        {"is_current": False, "is_active": False, "temporal_scope": "historical"},
                    )
                except Exception as exc:
                    LOGGER.warning(
                        "Replacement indexed but old-vector metadata update failed for %s: %s",
                        identity.document_id,
                        exc,
                    )
            elif callable(delete_vectors):
                try:
                    delete_vectors(stale_same_doc_ids)
                except Exception as exc:
                    LOGGER.warning(
                        "Replacement indexed but old-vector cleanup failed for %s: %s",
                        identity.document_id,
                        exc,
                    )
        return self.registry.get_version_result(result.version_id)
