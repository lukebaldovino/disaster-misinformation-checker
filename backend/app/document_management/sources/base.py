from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from backend.app.rag.pdf_ingestion import ReportChunk


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    source_url: str | None
    agency: str
    document_type: str | None
    hazard_type: str | None
    published_date: str | None
    chunks: Sequence[ReportChunk]


class SourceAdapter(Protocol):
    def discover(self) -> Sequence[SourceDocument]:
        ...
