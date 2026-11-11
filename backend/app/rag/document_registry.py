"""Small JSON registry for HTML document versions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .html_ingestion import HTMLDocument


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    source_url: str
    content_hash: str
    retrieved_at: str
    published_date: str | None
    is_current: bool | None
    vector_ids: list[str]
    pipeline_version: str | None = None
    text_cleaned: bool | None = None


class DocumentRegistry:
    """Persist document versions without removing historical records."""

    def __init__(self, path: str | Path = Path("data") / "document-registry.json") -> None:
        self.path = Path(path)

    def _read(self) -> dict[str, list[dict[str, object]]]:
        if not self.path.exists():
            return {}
        with self.path.open(encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError(f"Document registry must contain an object: {self.path}")
        return data

    def find_hash(self, document_id: str, content_hash: str) -> DocumentRecord | None:
        for item in self._read().get(document_id, []):
            if item.get("content_hash") == content_hash:
                return DocumentRecord(**item)
        return None

    def record(self, document: HTMLDocument, vector_ids: list[str]) -> DocumentRecord:
        record = DocumentRecord(
            document_id=document.document_id,
            source_url=document.source_url,
            content_hash=document.content_hash,
            retrieved_at=document.retrieved_at,
            published_date=document.published_date,
            is_current=document.is_current,
            vector_ids=vector_ids,
            pipeline_version=document.pipeline_version,
            text_cleaned=document.text_cleaned,
        )
        data = self._read()
        versions = [item for item in data.get(document.document_id, []) if item.get("content_hash") != document.content_hash]
        versions.append(asdict(record))
        data[document.document_id] = versions
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
        return record
