"""Index manually supplied official HTML advisory URLs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .document_registry import DocumentRegistry
from .html_ingestion import document_chunks, extract_url_document
from .retrieval import chunk_id, index_chunks


def load_sources(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict) and isinstance(data.get("sources"), list):
        return data["sources"]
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
        if document_registry.find_hash(document.document_id, document.content_hash):
            continue
        chunks = document_chunks(document)
        total += indexer(chunks)
        document_registry.record(document, [chunk_id(chunk) for chunk in chunks])
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data") / "sources.json")
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--skip-robots", action="store_true")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable HTTPS certificate verification; use only for local troubleshooting",
    )
    args = parser.parse_args()
    count = index_html_sources(
        args.sources,
        timeout=args.timeout,
        check_robots=not args.skip_robots,
        verify=False if args.insecure else None,
    )
    print(f"Indexed {count} HTML chunks.")


if __name__ == "__main__":
    main()
