from __future__ import annotations

import argparse
import logging
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

try:
    from db.postgres import close_postgres_pools
except ImportError:
    from backend.app.db.postgres import close_postgres_pools

from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)

from .adapters.pagasa import PagasaAdapter
from .adapters.phivolcs import PhivolcsWovodatAdapter
from .source_checker import SourceChecker
from .vector_writer import PineconeVectorWriter

LOGGER = logging.getLogger("tamaraw.worker")
DEFAULT_FORECAST_URL = PagasaAdapter.DEFAULT_FORECAST_URL


def run_source(
    source: str,
    *,
    registry_path: str | Path | None = None,
    index_url: str = DEFAULT_FORECAST_URL,
    dry_run: bool = False,
    insecure_tls: bool = False,
    ca_bundle: str | None = None,
    fail_if_locked: bool = False,
) -> dict[str, int | str | list[str]]:
    target_path = registry_path if registry_path is not None else DEFAULT_REGISTRY_PATH
    with DocumentRegistry(target_path) as registry:
        source_name = source.upper()
        if source_name == "PAGASA":
            registry.upsert_source_config(
                "PAGASA", "PAGASA", "pagasa", check_interval_seconds=43200
            )
            adapter = PagasaAdapter(index_url)
            lock_ttl = 3500
        elif source_name == "PHIVOLCS":
            registry.upsert_source_config(
                "PHIVOLCS", "PHIVOLCS", "phivolcs_wovodat", check_interval_seconds=3600
            )
            verify: str | bool | None = ca_bundle or None
            if insecure_tls:
                verify = False
            adapter = PhivolcsWovodatAdapter(verify=verify)
            lock_ttl = 3400
        else:
            raise ValueError(f"No adapter for {source_name!r}")

        owner = f"{os.getpid()}:{uuid.uuid4().hex[:8]}:{source_name}"
        lock_key = f"source:{source_name}"
        if not registry.acquire_lock(lock_key, owner, ttl_seconds=lock_ttl):
            message = f"Skipping {source_name}: another worker run holds lock {lock_key}"
            LOGGER.warning(message)
            status = "failed" if fail_if_locked else "locked"
            return {
                "run_id": "",
                "status": status,
                "discovered": 0,
                "processed": 0,
                "skipped": 0,
                "errors": [message] if fail_if_locked else [],
            }
        try:
            return SourceChecker(
                registry,
                vector_writer=PineconeVectorWriter(),
                fetch_timeout=adapter.timeout,
            ).run(source_name, adapter, dry_run=dry_run)
        finally:
            registry.release_lock(lock_key, owner)


def _has_failure(result: dict[str, int | str | list[str]]) -> bool:
    return result.get("status") == "failed"


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Tama Raw source ingestion once.")
    parser.add_argument("--source", default="PAGASA")
    parser.add_argument("--all", action="store_true", help="Run all supported sources.")
    parser.add_argument("--once", action="store_true", help="Compatibility flag; one run is always performed.")
    parser.add_argument(
        "--registry-db",
        type=Path,
        default=None,
        help="Optional local SQLite path override (defaults to TAMARAW_DATABASE_URL or data/document_registry.db).",
    )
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
    parser.add_argument(
        "--fail-on-partial",
        action="store_true",
        help="Exit non-zero if any document in a run fails (partial status).",
    )
    args = parser.parse_args()

    try:
        if args.all:
            results = {
                "PAGASA": run_source(
                    "PAGASA",
                    registry_path=args.registry_db,
                    index_url=args.index_url,
                    dry_run=args.dry_run,
                ),
                "PHIVOLCS": run_source(
                    "PHIVOLCS",
                    registry_path=args.registry_db,
                    dry_run=args.dry_run,
                    insecure_tls=args.insecure,
                    ca_bundle=args.ca_bundle,
                ),
            }
            print(results)
            failed = any(
                _has_failure(res) or (args.fail_on_partial and res.get("status") == "partial")
                for res in results.values()
            )
            if failed:
                sys.exit(1)
            return

        result = run_source(
            args.source,
            registry_path=args.registry_db,
            index_url=args.index_url,
            dry_run=args.dry_run,
            insecure_tls=args.insecure,
            ca_bundle=args.ca_bundle,
        )
        print(result)
        if _has_failure(result) or (args.fail_on_partial and result.get("status") == "partial"):
            sys.exit(1)
    finally:
        close_postgres_pools()


if __name__ == "__main__":
    main()
