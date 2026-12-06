"""Lightweight chunk dataclass shared across retrieval and ingestion."""

from __future__ import annotations

from dataclasses import dataclass

from .text_preprocessing import PIPELINE_VERSION


@dataclass(frozen=True)
class ReportChunk:
    """A text chunk with enough provenance to cite its source during retrieval."""

    text: str
    source: str
    page: int | None
    chunk_index: int
    title: str | None = None
    date: str | None = None
    url: str | None = None
    extraction_method: str = "text"
    document_id: str | None = None
    agency: str | None = None
    hazard_type: str | None = None
    document_type: str | None = None
    published_date: str | None = None
    retrieved_at: str | None = None
    content_hash: str | None = None
    is_current: bool | None = None
    volcano_name: str | None = None
    alert_level: str | None = None
    magnitude: str | None = None
    earthquake_location: str | None = None
    depth_km: float | None = None
    advisory_status: str | None = None
    source_id: str | None = None
    pipeline_version: str = PIPELINE_VERSION
    text_cleaned: bool = True
    bulletin_id: str | None = None
    bulletin_date: str | None = None
    language: str | None = None
    source_type: str | None = None
    issued_at: str | None = None
    published_ts: int | None = None
    valid_until: str | None = None
    valid_until_ts: int | None = None
    temporal_scope: str | None = None
    is_active: bool = True
    is_test: bool = False
