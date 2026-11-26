from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class VersionStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"
    SUPERSEDED = "superseded"


@dataclass(frozen=True)
class DocumentIdentity:
    source_id: str
    source_url: str | None
    agency: str
    document_type: str | None = None
    hazard_type: str | None = None
    temporal_scope: str | None = None
    stream_key: str | None = None

    @property
    def document_id(self) -> str:
        return self.source_id


@dataclass(frozen=True)
class VersionResult:
    document_id: str
    version_id: int
    version_number: int
    content_hash: str
    status: VersionStatus
    created: bool


@dataclass(frozen=True)
class DocumentVersion:
    version_id: int
    document_id: str
    version_number: int
    content_hash: str
    status: VersionStatus
    published_date: str | None
    fetched_at: str
    indexed_at: str | None
    error_message: str | None
    valid_until: str | None = None
    is_current: bool = True
    is_test: bool = False
    is_deleted: bool = False
