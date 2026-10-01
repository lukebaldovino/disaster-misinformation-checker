"""Create local vector embeddings for retrieval-ready report chunks."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer

from .pdf_ingestion import ReportChunk

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Load and cache a local Sentence Transformers model."""
    if not model_name:
        raise ValueError("model_name must not be empty")
    return SentenceTransformer(model_name)


def embed_chunks(
    chunks: Sequence[str | ReportChunk],
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
    normalize_embeddings: bool = True,
) -> list[list[float]]:
    """Convert text chunks to embeddings in the same order as the input.

    Strings are embedded directly. ``ReportChunk`` instances contribute their
    text while retaining their source metadata for the caller to store beside
    the resulting vectors later.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    texts = [chunk.text if isinstance(chunk, ReportChunk) else chunk for chunk in chunks]
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("chunks must contain only strings or ReportChunk instances")
    if not texts:
        return []

    embeddings = get_embedding_model(model_name).encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
    )
    return embeddings.tolist()