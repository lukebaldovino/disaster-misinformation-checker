"""Idempotent migration of local SQLite databases to Supabase PostgreSQL.

Migrates ONLY:
  - data/document_registry.db (documents, versions, chunks, configs, runs)
  - backend/data/latest_checks.db (non-expired public claim checks)

Explicitly excludes the stray backend/app/data/document_registry.db file.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend" / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend" / "app"))

load_dotenv(REPO_ROOT / ".env")

from backend.app.db.postgres import (
    apply_sql_migration,
    close_postgres_pools,
    get_postgres_pool,
    resolve_postgres_dsn,
)

DEFAULT_REGISTRY_SQLITE = REPO_ROOT / "data" / "document_registry.db"
DEFAULT_LATEST_CHECKS_SQLITE = REPO_ROOT / "backend" / "data" / "latest_checks.db"
EXCLUDED_STRAY_DB = (REPO_ROOT / "backend" / "app" / "data" / "document_registry.db").resolve()


def _sqlite_rows(db_path: Path, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(query, params).fetchall()
    finally:
        conn.close()


def _reset_serial_sequence(conn: Any, table: str, column: str) -> None:
    conn.execute(
        f"""
        SELECT setval(
            pg_get_serial_sequence('{table}', '{column}'),
            COALESCE((SELECT MAX({column}) FROM {table}), 1),
            (SELECT MAX({column}) FROM {table}) IS NOT NULL
        )
        """
    )


def migrate_registry(
    sqlite_path: Path,
    *,
    dsn: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    if sqlite_path.resolve() == EXCLUDED_STRAY_DB:
        raise ValueError(f"Refusing to migrate excluded stray DB: {sqlite_path}")
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite registry not found: {sqlite_path}")

    docs = _sqlite_rows(sqlite_path, "SELECT * FROM documents ORDER BY created_at, document_id")
    versions = _sqlite_rows(sqlite_path, "SELECT * FROM document_versions ORDER BY version_id")
    chunks = _sqlite_rows(sqlite_path, "SELECT * FROM document_chunks ORDER BY chunk_id")
    configs = _sqlite_rows(sqlite_path, "SELECT * FROM source_configs ORDER BY source_id")
    runs = _sqlite_rows(sqlite_path, "SELECT * FROM ingestion_runs ORDER BY started_at, run_id")
    run_docs = _sqlite_rows(sqlite_path, "SELECT * FROM ingestion_run_documents ORDER BY run_id, source_url")

    summary = {
        "documents": len(docs),
        "document_versions": len(versions),
        "document_chunks": len(chunks),
        "source_configs": len(configs),
        "ingestion_runs": len(runs),
        "ingestion_run_documents": len(run_docs),
    }
    if dry_run:
        return summary

    pool = get_postgres_pool(dsn)
    with pool.connection() as conn:
        with conn.transaction():
            for row in docs:
                keys = row.keys()
                conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, source_id, source_url, agency, document_type,
                        hazard_type, temporal_scope, stream_key, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id) DO UPDATE SET
                        source_url=EXCLUDED.source_url,
                        agency=EXCLUDED.agency,
                        document_type=EXCLUDED.document_type,
                        hazard_type=EXCLUDED.hazard_type,
                        temporal_scope=COALESCE(EXCLUDED.temporal_scope, documents.temporal_scope),
                        stream_key=COALESCE(EXCLUDED.stream_key, documents.stream_key)
                    """,
                    (
                        row["document_id"],
                        row["source_id"],
                        row["source_url"],
                        row["agency"],
                        row["document_type"],
                        row["hazard_type"],
                        row["temporal_scope"] if "temporal_scope" in keys else None,
                        row["stream_key"] if "stream_key" in keys else None,
                        row["created_at"],
                    ),
                )

            for row in versions:
                keys = row.keys()
                conn.execute(
                    """
                    INSERT INTO document_versions (
                        version_id, document_id, version_number, content_hash, status,
                        published_date, fetched_at, indexed_at, error_message,
                        valid_until, is_current, is_test, is_deleted
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id, content_hash) DO NOTHING
                    """,
                    (
                        int(row["version_id"]),
                        row["document_id"],
                        int(row["version_number"]),
                        row["content_hash"],
                        row["status"],
                        row["published_date"],
                        row["fetched_at"],
                        row["indexed_at"],
                        row["error_message"],
                        row["valid_until"] if "valid_until" in keys else None,
                        bool(row["is_current"]) if "is_current" in keys else True,
                        bool(row["is_test"]) if "is_test" in keys else False,
                        bool(row["is_deleted"]) if "is_deleted" in keys else False,
                    ),
                )

            for row in chunks:
                conn.execute(
                    """
                    INSERT INTO document_chunks (chunk_id, version_id, pinecone_vector_id)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (pinecone_vector_id) DO NOTHING
                    """,
                    (int(row["chunk_id"]), int(row["version_id"]), row["pinecone_vector_id"]),
                )

            for row in configs:
                conn.execute(
                    """
                    INSERT INTO source_configs (
                        source_id, source_name, adapter_key, enabled,
                        check_interval_seconds, timeout_seconds,
                        last_successful_check, next_scheduled_check, created_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id) DO UPDATE SET
                        source_name=EXCLUDED.source_name,
                        adapter_key=EXCLUDED.adapter_key,
                        enabled=EXCLUDED.enabled,
                        check_interval_seconds=EXCLUDED.check_interval_seconds,
                        timeout_seconds=EXCLUDED.timeout_seconds,
                        last_successful_check=COALESCE(EXCLUDED.last_successful_check, source_configs.last_successful_check),
                        next_scheduled_check=COALESCE(EXCLUDED.next_scheduled_check, source_configs.next_scheduled_check),
                        updated_at=EXCLUDED.updated_at
                    """,
                    (
                        row["source_id"],
                        row["source_name"],
                        row["adapter_key"],
                        bool(row["enabled"]),
                        int(row["check_interval_seconds"]),
                        float(row["timeout_seconds"]),
                        row["last_successful_check"],
                        row["next_scheduled_check"],
                        row["created_at"],
                        row["updated_at"],
                    ),
                )

            for row in runs:
                conn.execute(
                    """
                    INSERT INTO ingestion_runs (
                        run_id, source_id, started_at, finished_at, status,
                        documents_discovered, documents_processed, documents_skipped, errors
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (run_id) DO NOTHING
                    """,
                    (
                        row["run_id"],
                        row["source_id"],
                        row["started_at"],
                        row["finished_at"],
                        row["status"],
                        int(row["documents_discovered"]),
                        int(row["documents_processed"]),
                        int(row["documents_skipped"]),
                        row["errors"],
                    ),
                )

            for row in run_docs:
                conn.execute(
                    """
                    INSERT INTO ingestion_run_documents (
                        run_id, document_id, source_url, status, error_message
                    ) VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (run_id, source_url) DO NOTHING
                    """,
                    (
                        row["run_id"],
                        row["document_id"],
                        row["source_url"],
                        row["status"],
                        row["error_message"],
                    ),
                )

            _reset_serial_sequence(conn, "document_versions", "version_id")
            _reset_serial_sequence(conn, "document_chunks", "chunk_id")

    return summary


def migrate_latest_checks(
    sqlite_path: Path,
    *,
    dsn: str | None = None,
    include_expired: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite latest_checks DB not found: {sqlite_path}")

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if include_expired:
        rows = _sqlite_rows(sqlite_path, "SELECT * FROM claim_checks ORDER BY id")
    else:
        rows = _sqlite_rows(
            sqlite_path,
            "SELECT * FROM claim_checks WHERE expires_at > ? ORDER BY id",
            (now_iso,),
        )

    summary = {"claim_checks": len(rows)}
    if dry_run:
        return summary

    pool = get_postgres_pool(dsn)
    with pool.connection() as conn:
        with conn.transaction():
            for row in rows:
                conn.execute(
                    """
                    INSERT INTO claim_checks (
                        public_id, claim, verdict, summary,
                        thumbnail_category, created_at, expires_at
                    ) VALUES (%s::uuid, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (public_id) DO NOTHING
                    """,
                    (
                        row["public_id"],
                        row["claim"],
                        row["verdict"],
                        row["summary"],
                        row["thumbnail_category"],
                        row["created_at"],
                        row["expires_at"],
                    ),
                )
            _reset_serial_sequence(conn, "claim_checks", "id")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_SQLITE)
    parser.add_argument("--latest-checks-db", type=Path, default=DEFAULT_LATEST_CHECKS_SQLITE)
    parser.add_argument("--include-expired", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-schema", action="store_true")
    args = parser.parse_args()

    dsn = resolve_postgres_dsn()
    if not args.dry_run:
        if not dsn:
            raise SystemExit("Set TAMARAW_DATABASE_URL before running live migration.")
        if not args.skip_schema:
            applied = apply_sql_migration(dsn=dsn)
            print(f"Applied SQL migration: {applied}")

    try:
        reg_summary = migrate_registry(args.registry_db, dsn=dsn, dry_run=args.dry_run)
        checks_summary = migrate_latest_checks(
            args.latest_checks_db,
            dsn=dsn,
            include_expired=args.include_expired,
            dry_run=args.dry_run,
        )
        mode = "DRY RUN" if args.dry_run else "MIGRATED"
        print(f"[{mode}] registry={reg_summary} latest_checks={checks_summary}")
    finally:
        close_postgres_pools()


if __name__ == "__main__":
    main()
