"""Store and search report embeddings in Pinecone."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from threading import Lock
from typing import Any

from pinecone import Pinecone, ServerlessSpec

try:
    from services.temporal import (
        ClaimTemporalProfile,
        analyze_claim_temporality,
        classify_evidence_freshness,
    )
except ImportError:
    from backend.app.services.temporal import (
        ClaimTemporalProfile,
        analyze_claim_temporality,
        classify_evidence_freshness,
    )

from .embeddings import DEFAULT_MODEL_NAME, embed_chunks, get_embedding_model
from .pdf_ingestion import ReportChunk
from dotenv import load_dotenv 

load_dotenv()

DEFAULT_INDEX_NAME = "disaster-report-chunks"
DEFAULT_NAMESPACE = "reports"
DEFAULT_DIMENSION = 384
DEFAULT_METRIC = "cosine"
DEFAULT_CLOUD = "aws"
DEFAULT_REGION = "us-east-1"


def chunk_id(chunk: ReportChunk) -> str:
    """Return a stable Pinecone ID for a source chunk."""
    if chunk.document_id and chunk.content_hash:
        return f"{chunk.document_id}:{chunk.content_hash[:16]}:{chunk.chunk_index}"
    source_id = chunk.source_id or chunk.source
    return f"{source_id}:{chunk.pipeline_version}:{chunk.page}:{chunk.chunk_index}"


def build_vectors(
    chunks: Sequence[ReportChunk],
    embeddings: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    """Combine embeddings with the chunk text and citation metadata."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Expected one embedding per chunk, got {len(chunks)} chunks and "
            f"{len(embeddings)} embeddings"
        )

    vectors: list[dict[str, Any]] = []
    for chunk, embedding in zip(chunks, embeddings):
        if not embedding:
            raise ValueError(f"Embedding for {chunk_id(chunk)} must not be empty")
        vectors.append(
            {
                "id": chunk_id(chunk),
                "values": list(embedding),
                "metadata": {
                    "text": chunk.text,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    **{
                        key: value
                        for key, value in {
                            "page": chunk.page,
                            "title": chunk.title,
                            "date": chunk.date,
                            "url": chunk.url,
                            "extraction_method": chunk.extraction_method,
                            "document_id": chunk.document_id,
                            "agency": chunk.agency,
                            "hazard_type": chunk.hazard_type,
                            "document_type": chunk.document_type,
                            "published_date": chunk.published_date,
                            "retrieved_at": chunk.retrieved_at,
                            "content_hash": chunk.content_hash,
                            "is_current": chunk.is_current,
                            "volcano_name": chunk.volcano_name,
                            "alert_level": chunk.alert_level,
                            "magnitude": chunk.magnitude,
                            "earthquake_location": chunk.earthquake_location,
                            "depth_km": chunk.depth_km,
                            "advisory_status": chunk.advisory_status,
                            "source_id": chunk.source_id or chunk.source,
                            "pipeline_version": chunk.pipeline_version,
                            "text_cleaned": chunk.text_cleaned,
                            "bulletin_id": chunk.bulletin_id,
                            "bulletin_date": chunk.bulletin_date,
                            "language": chunk.language,
                            "source_type": chunk.source_type,
                            "issued_at": chunk.issued_at,
                            "published_ts": chunk.published_ts,
                            "valid_until": chunk.valid_until,
                            "valid_until_ts": chunk.valid_until_ts,
                            "temporal_scope": chunk.temporal_scope,
                            "is_active": chunk.is_active,
                            "is_test": chunk.is_test,
                        }.items()
                        if value is not None
                    },
                },
            }
        )
    return vectors


class PineconeRetriever:
    """Create, populate, and query the Pinecone report index."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        index_name: str = DEFAULT_INDEX_NAME,
        dimension: int = DEFAULT_DIMENSION,
        namespace: str = DEFAULT_NAMESPACE,
        metric: str = DEFAULT_METRIC,
        cloud: str = DEFAULT_CLOUD,
        region: str = DEFAULT_REGION,
    ) -> None:
        if not index_name:
            raise ValueError("index_name must not be empty")
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero")
        self.index_name = index_name
        self.dimension = dimension
        self.namespace = namespace
        resolved_api_key = api_key or os.environ.get("PINECONE_API_KEY")
        if not resolved_api_key:
            raise ValueError("Set PINECONE_API_KEY or pass api_key explicitly")
        self._client = Pinecone(api_key=resolved_api_key)
        self._index = None
        self._spec = ServerlessSpec(cloud=cloud, region=region)
        self._metric = metric

    @property
    def index(self):
        """Return the connected index, creating it when necessary."""
        if self._index is None:
            index_names = self._client.list_indexes().names()
            if self.index_name not in index_names:
                self._client.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric=self._metric,
                    spec=self._spec,
                )
            self._index = self._client.Index(self.index_name)
        return self._index

    def upsert_chunks(
        self,
        chunks: Sequence[ReportChunk],
        embeddings: Sequence[Sequence[float]],
        *,
        batch_size: int = 100,
    ) -> int:
        """Upsert chunk vectors and return the number of records written."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        vectors = build_vectors(chunks, embeddings)
        for vector in vectors:
            if len(vector["values"]) != self.dimension:
                raise ValueError(
                    f"Vector {vector['id']} has dimension {len(vector['values'])}; "
                    f"the index requires {self.dimension}"
                )

        for start in range(0, len(vectors), batch_size):
            self.index.upsert(
                vectors=vectors[start : start + batch_size],
                namespace=self.namespace,
            )
        return len(vectors)

    def delete_vectors(self, vector_ids: Sequence[str]) -> None:
        """Delete exact vector IDs from this retriever's namespace."""
        ids = list(vector_ids)
        if ids:
            self.index.delete(ids=ids, namespace=self.namespace)

    def update_metadata(self, vector_id: str, set_metadata: Mapping[str, Any]) -> None:
        """Update metadata fields on an existing vector without re-embedding."""
        if not vector_id or not set_metadata:
            return
        self.index.update(
            id=vector_id,
            set_metadata=dict(set_metadata),
            namespace=self.namespace,
        )

    def fetch_vectors(self, vector_ids: Sequence[str]) -> dict[str, Any]:
        """Fetch vectors and metadata by exact IDs."""
        ids = list(vector_ids)
        if not ids:
            return {}
        response = self.index.fetch(ids=ids, namespace=self.namespace)
        vectors = response.get("vectors", {}) if isinstance(response, Mapping) else getattr(response, "vectors", {})
        return dict(vectors or {})

    def list_vector_ids(self, *, prefix: str | None = None) -> list[str]:
        """List all vector IDs in this retriever's namespace."""
        kwargs: dict[str, Any] = {"namespace": self.namespace}
        if prefix:
            kwargs["prefix"] = prefix
        collected: list[str] = []
        for page in self.index.list(**kwargs):
            if isinstance(page, str):
                collected.append(page)
            else:
                collected.extend(str(item) for item in page)
        return collected

    def replace_source_chunks(
        self,
        chunks: Sequence[ReportChunk],
        embeddings: Sequence[Sequence[float]],
        old_vector_ids: Sequence[str],
    ) -> int:
        """Verify new vectors can be written before removing old source IDs."""
        count = self.upsert_chunks(chunks, embeddings)
        new_ids = {chunk_id(chunk) for chunk in chunks}
        if len(new_ids) != count:
            raise ValueError("Replacement chunks contain duplicate vector IDs")
        self.delete_vectors([vector_id for vector_id in old_vector_ids if vector_id not in new_ids])
        return count

    def query(
        self,
        embedding: Sequence[float],
        *,
        top_k: int = 3,
        filter: Mapping[str, Any] | None = None,
    ) -> Any:
        """Find the most similar stored chunks for an embedding."""
        if len(embedding) != self.dimension:
            raise ValueError(
                f"Query embedding has dimension {len(embedding)}; "
                f"the index requires {self.dimension}"
            )
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        return self.index.query(
            vector=list(embedding),
            top_k=top_k,
            namespace=self.namespace,
            include_metadata=True,
            filter=dict(filter) if filter is not None else None,
        )

    def query_text(
        self,
        text: str,
        *,
        top_k: int = 5,
        model_name: str = DEFAULT_MODEL_NAME,
        filter: Mapping[str, Any] | None = None,
    ) -> Any:
        """Embed a claim and return its nearest report chunks."""
        if not text.strip():
            raise ValueError("text must not be empty")
        embedding = get_embedding_model(model_name).encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()
        return self.query(embedding, top_k=top_k, filter=filter)

    def query_current(
        self,
        embedding: Sequence[float],
        document_id: str,
        registry: Any,
        *,
        top_k: int = 3,
        filter: Mapping[str, Any] | None = None,
    ) -> Any:
        """Query only the registry's active content hash for one document."""
        active = registry.active_version(document_id)
        if active is None:
            return self.query(embedding, top_k=top_k, filter=filter)
        current_filter = dict(filter or {})
        current_filter["document_id"] = {"$eq": document_id}
        current_filter["content_hash"] = {"$eq": active.content_hash}
        return self.query(embedding, top_k=top_k, filter=current_filter)


_ORIGINAL_PINECONE_RETRIEVER: type[PineconeRetriever] | None = None
_DEFAULT_RETRIEVER_LOCK = Lock()
_DEFAULT_RETRIEVER_CACHE: dict[tuple[str, str, str], PineconeRetriever] = {}


def clear_default_retriever_cache() -> None:
    """Clear cached PineconeRetriever instances (useful in tests)."""
    with _DEFAULT_RETRIEVER_LOCK:
        _DEFAULT_RETRIEVER_CACHE.clear()


def _get_default_retriever() -> PineconeRetriever:
    """Return a cached PineconeRetriever unless the class was monkeypatched in tests."""
    if PineconeRetriever is not _ORIGINAL_PINECONE_RETRIEVER:
        return PineconeRetriever()

    api_key = os.environ.get("PINECONE_API_KEY") or ""
    cache_key = (api_key, DEFAULT_INDEX_NAME, DEFAULT_NAMESPACE)
    with _DEFAULT_RETRIEVER_LOCK:
        cached = _DEFAULT_RETRIEVER_CACHE.get(cache_key)
        if cached is None:
            cached = PineconeRetriever(api_key=api_key or None)
            _DEFAULT_RETRIEVER_CACHE[cache_key] = cached
        return cached


def _default_temporal_filter(temporal_profile: ClaimTemporalProfile) -> dict[str, Any]:
    """Build a Pinecone metadata filter appropriate for the claim's temporal intent."""
    base: dict[str, Any] = {"is_test": {"$ne": True}}
    if temporal_profile.intent != "historical":
        base["is_active"] = {"$ne": False}
        base["is_current"] = {"$ne": False}
        base["temporal_scope"] = {"$ne": "historical"}
    return base


def _freshness_rank(
    intent: str,
    freshness_status: str,
    claim_type: str | None = None,
) -> int:
    if claim_type in {"specific_prediction", "general_scientific"} or intent == "evergreen":
        order = {"evergreen": 0, "current": 0, "recent": 0, "undated": 1, "stale": 2}
    elif intent == "historical":
        order = {"historical": 0, "stale": 1, "recent": 2, "current": 3, "evergreen": 4, "undated": 5, "expired": 6}
    else:
        order = {"current": 0, "recent": 1, "evergreen": 2, "undated": 3}
    return order.get(freshness_status, 9)


def search_similar_chunks(
    claim: str,
    *,
    retriever: PineconeRetriever | None = None,
    top_k: int = 3,
    model_name: str = DEFAULT_MODEL_NAME,
    filter: Mapping[str, Any] | None = None,
    temporal_profile: ClaimTemporalProfile | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Embed a claim and return its nearest temporally valid chunks with scores and metadata."""
    if not claim.strip():
        raise ValueError("claim must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    profile = temporal_profile or analyze_claim_temporality(claim, now=now)
    anchor_now = now or profile.manila_now
    effective_filter = dict(filter) if filter is not None else _default_temporal_filter(profile)
    query_top_k = max(top_k * 4, 12) if filter is None else top_k
    query_string = (
        profile.pinecone_query.strip()
        if filter is None and getattr(profile, "pinecone_query", "").strip()
        else claim
    )

    response = (retriever or _get_default_retriever()).query_text(
        query_string,
        top_k=query_top_k,
        model_name=model_name,
        filter=effective_filter,
    )
    matches = response.get("matches", []) if isinstance(response, Mapping) else response.matches

    candidates: list[tuple[int, float, str, dict[str, Any]]] = []
    for match in matches:
        if isinstance(match, Mapping):
            match_id = match.get("id")
            score = match.get("score")
            metadata = match.get("metadata") or {}
        else:
            match_id = getattr(match, "id", None)
            score = getattr(match, "score", None)
            metadata = getattr(match, "metadata", None) or {}

        meta_dict = dict(metadata)
        if filter is None:
            if meta_dict.get("is_test") is True:
                continue
            freshness_status, _, _ = classify_evidence_freshness(
                date_str=meta_dict.get("published_date") or meta_dict.get("bulletin_date") or meta_dict.get("date"),
                published_ts=meta_dict.get("published_ts"),
                valid_until=meta_dict.get("valid_until"),
                valid_until_ts=meta_dict.get("valid_until_ts"),
                temporal_scope=meta_dict.get("temporal_scope"),
                is_current=meta_dict.get("is_current"),
                url=meta_dict.get("url"),
                text=meta_dict.get("text"),
                title=meta_dict.get("title"),
                now=anchor_now,
            )
            if profile.intent == "current_event" and freshness_status in {"expired", "historical", "stale"}:
                if not (
                    profile.claim_type == "specific_prediction"
                    and freshness_status == "stale"
                    and meta_dict.get("document_type") == "guide"
                ):
                    continue
            if profile.intent == "evergreen" and freshness_status in {"expired", "historical"}:
                continue
            rank = _freshness_rank(profile.intent, freshness_status, profile.claim_type)
        else:
            rank = 0

        numeric_score = float(score) if score is not None else 0.0
        item = {
            "id": match_id,
            "score": float(score) if score is not None else None,
            "metadata": meta_dict,
        }
        candidates.append((rank, -round(numeric_score, 4), str(match_id or ""), item))

    candidates.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return [entry[3] for entry in candidates[:top_k]]


_ORIGINAL_PINECONE_RETRIEVER = PineconeRetriever


def index_chunks(
    chunks: Sequence[ReportChunk],
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE,
) -> int:
    """Embed and store report chunks using environment-based Pinecone config."""
    embeddings = embed_chunks(chunks, model_name=model_name)
    if not embeddings:
        return 0
    retriever = PineconeRetriever(
        index_name=index_name,
        namespace=namespace,
        dimension=len(embeddings[0]),
    )
    return retriever.upsert_chunks(chunks, embeddings)