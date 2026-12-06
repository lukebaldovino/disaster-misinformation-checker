"""Create local vector embeddings for retrieval-ready report chunks."""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from typing import TYPE_CHECKING, Sequence

from .chunk_models import ReportChunk
from .onnx_embeddings import get_onnx_embedding_model, is_onnx_model_ready

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def resolve_embedding_backend(model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Resolve active embedding backend ('onnx' or 'sentence_transformers')."""
    configured = os.getenv("TAMARAW_EMBEDDING_BACKEND", "auto").strip().lower()
    if configured == "onnx":
        return "onnx"
    if configured in {"sentence_transformers", "sentence-transformers", "st", "torch"}:
        return "sentence_transformers"

    if model_name == DEFAULT_MODEL_NAME and is_onnx_model_ready():
        return "onnx"
    if importlib.util.find_spec("sentence_transformers") is not None:
        return "sentence_transformers"
    return "onnx"


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> "SentenceTransformer":
    """Load and cache a local Sentence Transformers model."""
    if not model_name:
        raise ValueError("model_name must not be empty")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def preload_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Eagerly initialize the configured embedding singleton and return its backend name."""
    backend = resolve_embedding_backend(model_name)
    if backend == "onnx":
        get_onnx_embedding_model()
    else:
        get_embedding_model(model_name)
    return backend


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

    backend = resolve_embedding_backend(model_name)
    if backend == "onnx":
        embeddings = get_onnx_embedding_model().encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
        )
        return embeddings.tolist()

    embeddings = get_embedding_model(model_name).encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def embed_text(
    text: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    normalize_embeddings: bool = True,
) -> list[float]:
    """Encode a single query string using the active embedding backend."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    return embed_chunks(
        [text],
        model_name=model_name,
        batch_size=1,
        normalize_embeddings=normalize_embeddings,
    )[0]
