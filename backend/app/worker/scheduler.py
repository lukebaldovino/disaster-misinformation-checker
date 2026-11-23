from __future__ import annotations

import argparse
import logging
import os
import signal
from datetime import UTC, datetime, timedelta
from pathlib import Path

from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)

from .adapters.pagasa import PagasaAdapter
from .adapters.phivolcs import PhivolcsWovodatAdapter
from .source_checker import SourceChecker
from .vector_writer import PineconeVectorWriter

LOGGER = logging.getLogger("tamaraw.worker.scheduler")
DEFAULT_FORECAST_URL = PagasaAdapter.DEFAULT_FORECAST_URL


def build_scheduler(
    registry: DocumentRegistry,
    *,
    index_url: str = DEFAULT_FORECAST_URL,
    background: bool = False,
    registry_path: str | Path | None = None,
    pagasa_interval_seconds: int = 43200,
    phivolcs_interval_seconds: int = 3600,
    phivolcs_verify: str | bool | None = None,
):
    try:
        from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.interval import IntervalTrigger
    except ImportError as exc:
        raise RuntimeError("Install APScheduler to run the scheduler") from exc

    scheduler = BackgroundScheduler() if background else BlockingScheduler()

    def execute_pagasa() -> None:
        run_registry = registry
        owned_registry = False
        if registry_path is not None:
            run_registry = DocumentRegistry(registry_path)
            owned_registry = True
        owner = f"{os.getpid()}:PAGASA"
        try:
            if not run_registry.acquire_lock("source:PAGASA", owner, ttl_seconds=3500):
                LOGGER.warning("Skipping PAGASA because another run holds the source lock")
                return
            try:
                result = SourceChecker(
                    run_registry,
                    vector_writer=PineconeVectorWriter(),
                    fetch_timeout=PagasaAdapter(index_url).timeout,
                ).run("PAGASA", PagasaAdapter(index_url), dry_run=False)
                LOGGER.info("PAGASA run result: %s", result)
            finally:
                run_registry.release_lock("source:PAGASA", owner)
        finally:
            if owned_registry:
                run_registry.close()

    def execute_phivolcs() -> None:
        run_registry = registry
        owned_registry = False
        if registry_path is not None:
            run_registry = DocumentRegistry(registry_path)
            owned_registry = True
        owner = f"{os.getpid()}:PHIVOLCS"
        try:
            if not run_registry.acquire_lock("source:PHIVOLCS", owner, ttl_seconds=3400):
                LOGGER.warning("Skipping PHIVOLCS because another run holds the source lock")
                return
            try:
                result = SourceChecker(
                    run_registry,
                    vector_writer=PineconeVectorWriter(),
                    fetch_timeout=PhivolcsWovodatAdapter(verify=phivolcs_verify).timeout,
                ).run(
                    "PHIVOLCS",
                    PhivolcsWovodatAdapter(verify=phivolcs_verify),
                    dry_run=False,
                )
                LOGGER.info("PHIVOLCS run result: %s", result)
            finally:
                run_registry.release_lock("source:PHIVOLCS", owner)
        finally:
            if owned_registry:
                run_registry.close()

    def listener(event) -> None:
        if event.exception:
            LOGGER.error("Scheduled job failed: %s", event.exception)
        else:
            LOGGER.info("Scheduled job completed: %s", event.job_id)

    scheduler.add_listener(listener, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)
    scheduler.add_job(
        execute_pagasa,
        IntervalTrigger(seconds=pagasa_interval_seconds, timezone="Asia/Manila"),
        id="source:PAGASA",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
        misfire_grace_time=3600,
    )
    scheduler.add_job(
        execute_phivolcs,
        IntervalTrigger(seconds=phivolcs_interval_seconds, timezone="Asia/Manila"),
        id="source:PHIVOLCS",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
        misfire_grace_time=3600,
    )
    return scheduler


def run_startup_catch_up(registry: DocumentRegistry, *, index_url: str) -> None:
    """Run at most one overdue check per enabled source after a restart."""
    rows = registry.source_configs(enabled_only=True)
    now = datetime.now(UTC)
    for row in rows:
        due = row["next_scheduled_check"]
        if due is None or datetime.fromisoformat(due) > now:
            continue
        owner = f"{os.getpid()}:{row['source_id']}"
        if not registry.acquire_lock(f"source:{row['source_id']}", owner, ttl_seconds=3500):
            continue
        try:
            if row["source_id"] == "PAGASA":
                adapter = PagasaAdapter(index_url)
            elif row["source_id"] == "PHIVOLCS":
                adapter = PhivolcsWovodatAdapter()
            else:
                continue
            result = SourceChecker(
                registry,
                vector_writer=PineconeVectorWriter(),
                fetch_timeout=adapter.timeout,
            ).run(row["source_id"], adapter, dry_run=False)
            LOGGER.info("Startup catch-up result: %s", result)
            interval = int(row["check_interval_seconds"])
            registry.mark_source_scheduled(
                row["source_id"], (now + timedelta(seconds=interval)).isoformat()
            )
        finally:
            registry.release_lock(f"source:{row['source_id']}", owner)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the independent Tama Raw scheduler.")
    parser.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--index-url", default=DEFAULT_FORECAST_URL, help="PAGASA forecast PDF URL")
    parser.add_argument("--pagasa-interval-seconds", type=int, default=43200)
    parser.add_argument("--phivolcs-interval-seconds", type=int, default=3600)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with DocumentRegistry(args.registry_db) as registry:
        scheduler = build_scheduler(
            registry,
            index_url=args.index_url,
            pagasa_interval_seconds=args.pagasa_interval_seconds,
            phivolcs_interval_seconds=args.phivolcs_interval_seconds,
        )
        registry.upsert_source_config(
            "PAGASA", "PAGASA", "pagasa", check_interval_seconds=args.pagasa_interval_seconds
        )
        registry.upsert_source_config(
            "PHIVOLCS", "PHIVOLCS", "phivolcs_wovodat",
            check_interval_seconds=args.phivolcs_interval_seconds,
        )
        run_startup_catch_up(registry, index_url=args.index_url)
        stopped = False

        def stop(*_args: object) -> None:
            nonlocal stopped
            if not stopped:
                stopped = True
                scheduler.shutdown(wait=True)

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        LOGGER.info(
            "Starting shared scheduler: PAGASA=%ss, PHIVOLCS=%ss",
            args.pagasa_interval_seconds,
            args.phivolcs_interval_seconds,
        )
        try:
            scheduler.start()
        finally:
            if not stopped:
                scheduler.shutdown(wait=True)


if __name__ == "__main__":
    main()
