from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiscoveredDocument:
    source_url: str
    title: str | None = None
    document_type: str = "advisory"
    hazard_type: str | None = None
    published_date: str | None = None
    content_type: str | None = None
    source_key: str | None = None
    volcano_name: str | None = None
    bulletin_id: str | None = None
    bulletin_date: str | None = None
    language: str | None = None
    verify: str | bool | None = None
    temporal_scope: str | None = None
    stream_key: str | None = None


@dataclass(frozen=True)
class DiscoveryResult:
    documents: tuple[DiscoveredDocument, ...]
    unavailable: bool = False
    message: str | None = None
