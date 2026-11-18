from __future__ import annotations

import argparse
from pathlib import Path

from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)

from .adapters.pagasa import PagasaAdapter
from .source_checker import SourceChecker
from .vector_writer import PineconeVectorWriter

DEFAULT_FORECAST_URL = PagasaAdapter.DEFAULT_FORECAST_URL


def run_source(
    source: str,
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    index_url: str = DEFAULT_FORECAST_URL,
    dry_run: bool = False,
) -> dict[str, int | str | list[str]]:
    if source.upper() != "PAGASA":
        raise ValueError(f"Only PAGASA is implemented; no adapter for {source!r}")
    with DocumentRegistry(registry_path) as registry:
        registry.upsert_source_config(
            "PAGASA", "PAGASA", "pagasa", check_interval_seconds=3600
        )
        return SourceChecker(
            registry,
            vector_writer=PineconeVectorWriter(),
            fetch_timeout=PagasaAdapter(index_url).timeout,
        ).run(
            "PAGASA", PagasaAdapter(index_url), dry_run=dry_run
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tama Raw source ingestion once.")
    parser.add_argument("--source", default="PAGASA")
    parser.add_argument("--all", action="store_true", help="Run all enabled sources (currently PAGASA).")
    parser.add_argument("--once", action="store_true", help="Compatibility flag; one run is always performed.")
    parser.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--index-url", default=DEFAULT_FORECAST_URL, help="PAGASA forecast PDF URL")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    source = "PAGASA" if args.all else args.source
    print(run_source(source, registry_path=args.registry_db, index_url=args.index_url, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
