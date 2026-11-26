from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from backend.app.rag.embeddings import embed_chunks
from backend.app.rag.pdf_ingestion import ReportChunk
from backend.app.rag.retrieval import PineconeRetriever


class PineconeVectorWriter:
    """Embed chunks and expose verified upsert plus exact cleanup operations."""

    def __init__(self, retriever: PineconeRetriever | None = None) -> None:
        self.retriever = retriever

    def _retriever(self, embeddings: Sequence[Sequence[float]] = ()) -> PineconeRetriever:
        if self.retriever is None:
            if embeddings:
                self.retriever = PineconeRetriever(dimension=len(embeddings[0]))
            else:
                self.retriever = PineconeRetriever()
        return self.retriever

    def upsert_chunks(
        self, chunks: Sequence[ReportChunk], embeddings: Sequence[Sequence[float]]
    ) -> int:
        resolved = list(embeddings)
        if not resolved:
            resolved = embed_chunks(chunks)
        return self._retriever(resolved).upsert_chunks(chunks, resolved)

    def delete_vectors(self, vector_ids: Sequence[str]) -> None:
        if vector_ids:
            self._retriever().delete_vectors(vector_ids)

    def update_metadata(
        self,
        vector_ids: Sequence[str],
        set_metadata: Mapping[str, Any],
    ) -> None:
        retriever = self._retriever()
        for vector_id in vector_ids:
            retriever.update_metadata(vector_id, set_metadata)
