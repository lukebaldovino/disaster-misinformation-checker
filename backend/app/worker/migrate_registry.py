from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)
from backend.app.document_management.registry_models import DocumentIdentity
from backend.app.document_management.hashing import stable_document_id


def migrate_json(json_path: str | Path, registry: DocumentRegistry, *, dry_run: bool = False) -> dict[str, int]:
    path = Path(json_path)
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("JSON registry must contain an object keyed by document ID")
    imported = skipped = conflicts = 0
    for old_id, records in data.items():
        if not isinstance(records, list):
            conflicts += 1
            continue
        for record in records:
            if not isinstance(record, dict) or not record.get("content_hash") or not record.get("source_url"):
                conflicts += 1
                continue
            source_url = str(record["source_url"])
            document_id = stable_document_id("HTML", source_url)
            identity = DocumentIdentity(document_id, source_url, "HTML", "advisory")
            if dry_run:
                imported += 1
                continue
            result = registry.register_document(
                identity, str(record["content_hash"]),
                published_date=record.get("published_date"),
                fetched_at=record.get("retrieved_at"),
            )
            if not result.created:
                skipped += 1
                continue
            vector_ids = record.get("vector_ids") or []
            if not isinstance(vector_ids, list) or not all(isinstance(item, str) for item in vector_ids):
                registry.mark_failed(result.version_id, "Imported record has invalid vector_ids")
                conflicts += 1
                continue
            if not vector_ids:
                registry.mark_failed(result.version_id, "Imported record has no vector IDs to verify")
                conflicts += 1
                continue
            registry.complete_indexing(result.version_id, vector_ids)
            imported += 1
    return {"imported": imported, "skipped": skipped, "conflicts": conflicts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the legacy JSON registry into SQLite.")
    parser.add_argument("--json", type=Path, default=Path("data") / "document-registry.json")
    parser.add_argument("--db", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with DocumentRegistry(args.db) as registry:
        print(migrate_json(args.json, registry, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
