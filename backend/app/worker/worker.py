from __future__ import annotations

import argparse
from pathlib import Path

from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)

from .adapters.pagasa import PagasaAdapter
from .adapters.phivolcs import PhivolcsWovodatAdapter
from .source_checker import SourceChecker
from .vector_writer import PineconeVectorWriter

DEFAULT_FORECAST_URL = PagasaAdapter.DEFAULT_FORECAST_URL


def run_source(
    source: str,
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    index_url: str = DEFAULT_FORECAST_URL,
    dry_run: bool = False,
    insecure_tls: bool = False,
    ca_bundle: str | None = None,
) -> dict[str, int | str | list[str]]:
    with DocumentRegistry(registry_path) as registry:
        source_name = source.upper()
        if source_name == "PAGASA":
            registry.upsert_source_config(
                "PAGASA", "PAGASA", "pagasa", check_interval_seconds=43200
            )
            adapter = PagasaAdapter(index_url)
        elif source_name == "PHIVOLCS":
            registry.upsert_source_config(
                "PHIVOLCS", "PHIVOLCS", "phivolcs_wovodat", check_interval_seconds=3600
            )
            verify: str | bool | None = ca_bundle or None
            if insecure_tls:
                verify = False
            adapter = PhivolcsWovodatAdapter(verify=verify)
        else:
            raise ValueError(f"No adapter for {source_name!r}")
        return SourceChecker(
            registry,
            vector_writer=PineconeVectorWriter(),
            fetch_timeout=adapter.timeout,
        ).run(
            source_name, adapter, dry_run=dry_run
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tama Raw source ingestion once.")
    parser.add_argument("--source", default="PAGASA")
    parser.add_argument("--all", action="store_true", help="Run all supported sources.")
    parser.add_argument("--once", action="store_true", help="Compatibility flag; one run is always performed.")
    parser.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--index-url", default=DEFAULT_FORECAST_URL, help="PAGASA forecast PDF URL")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS verification for local troubleshooting only",
    )
    parser.add_argument(
        "--ca-bundle",
        help="Use a PEM CA bundle instead of the bundled certifi certificate set",
    )
    args = parser.parse_args()
    if args.all:
        results = {
            "PAGASA": run_source("PAGASA", registry_path=args.registry_db, index_url=args.index_url, dry_run=args.dry_run),
            "PHIVOLCS": run_source(
                "PHIVOLCS",
                registry_path=args.registry_db,
                dry_run=args.dry_run,
                insecure_tls=args.insecure,
                ca_bundle=args.ca_bundle,
            ),
        }
        print(results)
        return
    source = args.source
    print(run_source(
        source,
        registry_path=args.registry_db,
        index_url=args.index_url,
        dry_run=args.dry_run,
        insecure_tls=args.insecure,
        ca_bundle=args.ca_bundle,
    ))


if __name__ == "__main__":
    main()
