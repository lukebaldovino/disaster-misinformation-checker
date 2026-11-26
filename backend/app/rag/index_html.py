"""Index manually supplied official HTML advisory URLs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .document_registry import DocumentRegistry
from backend.app.document_management.hashing import stable_document_id
from backend.app.document_management.ingestion_manager import IndexerWriter, IngestionManager
from backend.app.document_management.registry import DocumentRegistry as SQLiteDocumentRegistry
from backend.app.document_management.registry_models import DocumentIdentity
from .html_ingestion import document_chunks, extract_url_document
from .retrieval import chunk_id, index_chunks


def load_sources(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict) and isinstance(data.get("sources"), list):
        default_agency = data.get("agency")
        return [
            {"agency": default_agency, **item} if default_agency and not item.get("agency") else item
            for item in data["sources"]
        ]
    if isinstance(data, list):
        return data
    raise ValueError("Source registry must be a list or an object containing sources")


def index_html_sources(
    source_path: str | Path,
    *,
    registry: DocumentRegistry | None = None,
    indexer=index_chunks,
    timeout: float = 20,
    check_robots: bool = True,
    verify: str | bool | None = None,
    sqlite_registry: SQLiteDocumentRegistry | None = None,
) -> int:
    document_registry = registry or DocumentRegistry()
    total = 0
    for source in load_sources(source_path):
        document = extract_url_document(
            source["url"],
            agency=source.get("agency"),
            hazard_type=source.get("hazard_type"),
            document_type=source.get("document_type", "advisory"),
            timeout=timeout,
            check_robots=check_robots,
            verify=verify,
        )
        chunks = document_chunks(document)
        if sqlite_registry is not None:
            identity = DocumentIdentity(
                source_id=stable_document_id(document.agency or "unknown", document.source_url),
                source_url=document.source_url,
                agency=document.agency or "unknown",
                document_type=document.document_type,
                hazard_type=document.hazard_type,
            )
            chunks = [
                chunk.__class__(**{**chunk.__dict__, "document_id": identity.document_id})
                for chunk in chunks
            ]
            result = IngestionManager(sqlite_registry, IndexerWriter(indexer)).ingest(
                identity,
                chunks,
                [[] for _ in chunks],
                published_date=document.published_date,
            )
            if result.created:
                document_registry.record(document, [f"{identity.document_id}:{document.content_hash[:16]}:{i}" for i in range(len(chunks))])
            total += len(chunks) if result.created else 0
            continue
        if document_registry.find_hash(document.document_id, document.content_hash):
            continue
        total += indexer(chunks)
        document_registry.record(document, [chunk_id(chunk) for chunk in chunks])
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data") / "sources.json")
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--skip-robots", action="store_true")
    parser.add_argument("--registry-db", type=Path, help="Enable coordinated SQLite registry ingestion")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable HTTPS certificate verification; use only for local troubleshooting",
    )
    args = parser.parse_args()
    if args.registry_db:
        with SQLiteDocumentRegistry(args.registry_db) as registry:
            count = index_html_sources(
                args.sources, timeout=args.timeout, check_robots=not args.skip_robots,
                verify=False if args.insecure else None, sqlite_registry=registry,
            )
    else:
        count = index_html_sources(
            args.sources, timeout=args.timeout, check_robots=not args.skip_robots,
            verify=False if args.insecure else None,
        )
    print(f"Indexed {count} HTML chunks.")


if __name__ == "__main__":
    main()
