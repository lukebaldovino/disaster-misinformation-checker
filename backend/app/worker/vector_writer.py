from __future__ import annotations

from collections.abc import Sequence

from backend.app.rag.embeddings import embed_chunks
from backend.app.rag.pdf_ingestion import ReportChunk
from backend.app.rag.retrieval import PineconeRetriever


class PineconeVectorWriter:
    """Embed chunks and expose verified upsert plus exact cleanup operations."""

    def __init__(self, retriever: PineconeRetriever | None = None) -> None:
        self.retriever = retriever

    def _retriever(self, embeddings: Sequence[Sequence[float]]) -> PineconeRetriever:
        if self.retriever is None:
            if not embeddings:
                raise ValueError("embeddings are required to infer Pinecone dimensions")
            self.retriever = PineconeRetriever(dimension=len(embeddings[0]))
        return self.retriever

    def upsert_chunks(
        self, chunks: Sequence[ReportChunk], embeddings: Sequence[Sequence[float]]
    ) -> int:
        resolved = list(embeddings)
        if not resolved:
            resolved = embed_chunks(chunks)
        return self._retriever(resolved).upsert_chunks(chunks, resolved)

    def delete_vectors(self, vector_ids: Sequence[str]) -> None:
        if self.retriever is not None:
            self.retriever.delete_vectors(vector_ids)
