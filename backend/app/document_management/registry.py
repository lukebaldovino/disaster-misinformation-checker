from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from .registry_models import DocumentIdentity, DocumentVersion, VersionResult, VersionStatus

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "document_registry.db"
)


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL UNIQUE,
    source_url TEXT,
    agency TEXT NOT NULL,
    document_type TEXT,
    hazard_type TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','processing','indexed','failed','superseded')),
    published_date TEXT,
    fetched_at TEXT NOT NULL,
    indexed_at TEXT,
    error_message TEXT,
    UNIQUE(document_id, version_number),
    UNIQUE(document_id, content_hash)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_version
    ON document_versions(document_id) WHERE status = 'indexed';
CREATE INDEX IF NOT EXISTS versions_by_document
    ON document_versions(document_id, version_number);
CREATE INDEX IF NOT EXISTS documents_by_agency ON documents(agency);
CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL REFERENCES document_versions(version_id) ON DELETE CASCADE,
    pinecone_vector_id TEXT NOT NULL UNIQUE,
    UNIQUE(version_id, pinecone_vector_id)
);
CREATE INDEX IF NOT EXISTS chunks_by_version ON document_chunks(version_id);
CREATE TABLE IF NOT EXISTS schema_info (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_configs (
    source_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL UNIQUE,
    adapter_key TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    check_interval_seconds INTEGER NOT NULL CHECK (check_interval_seconds > 0),
    timeout_seconds REAL NOT NULL DEFAULT 20 CHECK (timeout_seconds > 0),
    last_successful_check TEXT,
    next_scheduled_check TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('running','succeeded','partial','failed')),
    documents_discovered INTEGER NOT NULL DEFAULT 0,
    documents_processed INTEGER NOT NULL DEFAULT 0,
    documents_skipped INTEGER NOT NULL DEFAULT 0,
    errors TEXT
);
CREATE TABLE IF NOT EXISTS ingestion_run_documents (
    run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id) ON DELETE CASCADE,
    document_id TEXT,
    source_url TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processed','skipped','failed','unavailable')),
    error_message TEXT,
    PRIMARY KEY (run_id, source_url)
);
CREATE TABLE IF NOT EXISTS worker_locks (
    lock_key TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_by_source ON ingestion_runs(source_id, started_at);
CREATE INDEX IF NOT EXISTS due_sources ON source_configs(enabled, next_scheduled_check);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class DocumentRegistry:
    def __init__(self, path: str | Path = DEFAULT_REGISTRY_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)
        self._migrate_schema()
        self.connection.commit()

    def _migrate_schema(self) -> None:
        doc_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "temporal_scope" not in doc_columns:
            self.connection.execute("ALTER TABLE documents ADD COLUMN temporal_scope TEXT")
        if "stream_key" not in doc_columns:
            self.connection.execute("ALTER TABLE documents ADD COLUMN stream_key TEXT")

        version_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(document_versions)").fetchall()
        }
        if "valid_until" not in version_columns:
            self.connection.execute("ALTER TABLE document_versions ADD COLUMN valid_until TEXT")
        if "is_current" not in version_columns:
            self.connection.execute(
                "ALTER TABLE document_versions ADD COLUMN is_current INTEGER NOT NULL DEFAULT 1"
            )
        if "is_test" not in version_columns:
            self.connection.execute(
                "ALTER TABLE document_versions ADD COLUMN is_test INTEGER NOT NULL DEFAULT 0"
            )
        if "is_deleted" not in version_columns:
            self.connection.execute(
                "ALTER TABLE document_versions ADD COLUMN is_deleted INTEGER NOT NULL DEFAULT 0"
            )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS documents_by_stream ON documents(stream_key)"
        )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "DocumentRegistry":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register_document(
        self,
        identity: DocumentIdentity,
        content_hash_value: str,
        *,
        published_date: str | None = None,
        fetched_at: str | None = None,
        valid_until: str | None = None,
        is_current: bool = True,
        is_test: bool = False,
    ) -> VersionResult:
        fetched_at = fetched_at or _now()
        with self.connection:
            self.connection.execute(
                """INSERT INTO documents
                (document_id, source_id, source_url, agency, document_type, hazard_type, temporal_scope, stream_key, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    source_url=excluded.source_url,
                    agency=excluded.agency,
                    document_type=excluded.document_type,
                    hazard_type=excluded.hazard_type,
                    temporal_scope=COALESCE(excluded.temporal_scope, documents.temporal_scope),
                    stream_key=COALESCE(excluded.stream_key, documents.stream_key)""",
                (identity.source_id, identity.source_id, identity.source_url, identity.agency,
                 identity.document_type, identity.hazard_type, identity.temporal_scope,
                 identity.stream_key, fetched_at),
            )
            existing = self.connection.execute(
                """SELECT * FROM document_versions
                   WHERE document_id = ? AND content_hash = ?
                   ORDER BY version_number DESC LIMIT 1""",
                (identity.source_id, content_hash_value),
            ).fetchone()
            if existing:
                return VersionResult(identity.source_id, existing["version_id"], existing["version_number"],
                                     content_hash_value, VersionStatus(existing["status"]), False)
            latest = self.connection.execute(
                "SELECT COALESCE(MAX(version_number), 0) FROM document_versions WHERE document_id = ?",
                (identity.source_id,),
            ).fetchone()[0]
            cursor = self.connection.execute(
                """INSERT INTO document_versions
                (document_id, version_number, content_hash, status, published_date, fetched_at, valid_until, is_current, is_test)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (identity.source_id, latest + 1, content_hash_value, VersionStatus.PENDING,
                 published_date, fetched_at, valid_until, int(is_current), int(is_test)),
            )
            return VersionResult(identity.source_id, cursor.lastrowid, latest + 1,
                                 content_hash_value, VersionStatus.PENDING, True)

    def set_status(self, version_id: int, status: VersionStatus, error_message: str | None = None) -> None:
        indexed_at = _now() if status is VersionStatus.INDEXED else None
        with self.connection:
            if status is VersionStatus.INDEXED:
                self.connection.execute(
                    "UPDATE document_versions SET status='superseded', is_current=0 WHERE document_id = "
                    "(SELECT document_id FROM document_versions WHERE version_id=?) AND status='indexed'",
                    (version_id,),
                )
            self.connection.execute(
                "UPDATE document_versions SET status=?, indexed_at=COALESCE(?, indexed_at), error_message=? "
                "WHERE version_id=?",
                (status, indexed_at, error_message, version_id),
            )

    def add_chunks(self, version_id: int, vector_ids: Iterable[str]) -> None:
        ids = list(vector_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("vector IDs must be unique")
        with self.connection:
            self.connection.executemany(
                "INSERT INTO document_chunks(version_id, pinecone_vector_id) VALUES (?, ?)",
                [(version_id, vector_id) for vector_id in ids],
            )

    def complete_indexing(self, version_id: int, vector_ids: Iterable[str]) -> None:
        """Atomically persist mappings and activate this replacement version."""
        ids = list(vector_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("vector IDs must be unique")
        with self.connection:
            row = self.connection.execute(
                "SELECT document_id FROM document_versions WHERE version_id=?", (version_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown version_id: {version_id}")
            self.connection.execute(
                "DELETE FROM document_chunks WHERE version_id=?", (version_id,)
            )
            self.connection.executemany(
                "INSERT INTO document_chunks(version_id, pinecone_vector_id) VALUES (?, ?)",
                [(version_id, vector_id) for vector_id in ids],
            )
            self.connection.execute(
                "UPDATE document_versions SET status='superseded', is_current=0 "
                "WHERE document_id=? AND status='indexed'", (row["document_id"],)
            )
            self.connection.execute(
                "UPDATE document_versions SET status='indexed', indexed_at=?, error_message=NULL "
                "WHERE version_id=?", (_now(), version_id)
            )

    def mark_failed(self, version_id: int, error_message: str) -> None:
        self.set_status(version_id, VersionStatus.FAILED, error_message)

    def get_version(self, version_id: int) -> DocumentVersion | None:
        row = self.connection.execute("SELECT * FROM document_versions WHERE version_id=?", (version_id,)).fetchone()
        return self._version(row) if row else None

    def get_version_result(self, version_id: int) -> VersionResult:
        version = self.get_version(version_id)
        if version is None:
            raise KeyError(f"Unknown version_id: {version_id}")
        return VersionResult(version.document_id, version.version_id, version.version_number,
                             version.content_hash, version.status, True)

    def versions(self, document_id: str) -> list[DocumentVersion]:
        rows = self.connection.execute(
            "SELECT * FROM document_versions WHERE document_id=? ORDER BY version_number", (document_id,)
        ).fetchall()
        return [self._version(row) for row in rows]

    def documents_by_agency(self, agency: str) -> list[sqlite3.Row]:
        return self.connection.execute(
            "SELECT * FROM documents WHERE agency=? ORDER BY document_id", (agency,)
        ).fetchall()

    def vector_ids(self, version_id: int) -> list[str]:
        rows = self.connection.execute(
            "SELECT pinecone_vector_id FROM document_chunks WHERE version_id=? ORDER BY chunk_id", (version_id,)
        ).fetchall()
        return [row[0] for row in rows]

    def active_version(self, document_id: str) -> DocumentVersion | None:
        row = self.connection.execute(
            "SELECT * FROM document_versions WHERE document_id=? AND status='indexed'",
            (document_id,),
        ).fetchone()
        return self._version(row) if row else None

    def start_run(self, run_id: str, source_id: str, started_at: str | None = None) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO ingestion_runs(run_id, source_id, started_at, status) VALUES (?, ?, ?, 'running')",
                (run_id, source_id, started_at or _now()),
            )

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        discovered: int,
        processed: int,
        skipped: int,
        errors: list[str] | None = None,
        finished_at: str | None = None,
    ) -> None:
        if status not in {"succeeded", "partial", "failed"}:
            raise ValueError(f"Invalid run status: {status}")
        with self.connection:
            self.connection.execute(
                """UPDATE ingestion_runs
                   SET finished_at=?, status=?, documents_discovered=?,
                       documents_processed=?, documents_skipped=?, errors=?
                   WHERE run_id=?""",
                (finished_at or _now(), status, discovered, processed, skipped,
                 "\n".join(errors or []) or None, run_id),
            )

    def record_run_document(
        self,
        run_id: str,
        source_url: str,
        *,
        status: str,
        document_id: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if status not in {"processed", "skipped", "failed", "unavailable"}:
            raise ValueError(f"Invalid document run status: {status}")
        with self.connection:
            self.connection.execute(
                """INSERT OR REPLACE INTO ingestion_run_documents
                   (run_id, document_id, source_url, status, error_message)
                   VALUES (?, ?, ?, ?, ?)""",
                (run_id, document_id, source_url, status, error_message),
            )

    def upsert_source_config(
        self,
        source_id: str,
        source_name: str,
        adapter_key: str,
        *,
        enabled: bool = True,
        check_interval_seconds: int = 3600,
        timeout_seconds: float = 20,
    ) -> None:
        now = _now()
        with self.connection:
            self.connection.execute(
                """INSERT INTO source_configs
                   (source_id, source_name, adapter_key, enabled,
                    check_interval_seconds, timeout_seconds, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET
                    source_name=excluded.source_name, adapter_key=excluded.adapter_key,
                    enabled=excluded.enabled, check_interval_seconds=excluded.check_interval_seconds,
                    timeout_seconds=excluded.timeout_seconds, updated_at=excluded.updated_at""",
                (source_id, source_name, adapter_key, int(enabled),
                 check_interval_seconds, timeout_seconds, now, now),
            )

    def source_configs(self, *, enabled_only: bool = False) -> list[sqlite3.Row]:
        query = "SELECT * FROM source_configs"
        if enabled_only:
            query += " WHERE enabled=1"
        return self.connection.execute(query + " ORDER BY source_name").fetchall()

    def mark_source_scheduled(self, source_id: str, next_scheduled_check: str) -> None:
        with self.connection:
            self.connection.execute(
                """UPDATE source_configs
                   SET next_scheduled_check=?, updated_at=?
                   WHERE source_id=?""",
                (next_scheduled_check, _now(), source_id),
            )

    def acquire_lock(self, lock_key: str, owner: str, ttl_seconds: int = 900) -> bool:
        now = datetime.now(UTC)
        expires = now.timestamp() + ttl_seconds
        with self.connection:
            self.connection.execute(
                "DELETE FROM worker_locks WHERE lock_key=? AND expires_at <= ?",
                (lock_key, now.isoformat()),
            )
            cursor = self.connection.execute(
                """INSERT OR IGNORE INTO worker_locks
                   (lock_key, owner, acquired_at, expires_at) VALUES (?, ?, ?, ?)""",
                (lock_key, owner, now.isoformat(), datetime.fromtimestamp(expires, UTC).isoformat()),
            )
            return cursor.rowcount == 1

    def release_lock(self, lock_key: str, owner: str) -> None:
        with self.connection:
            self.connection.execute(
                "DELETE FROM worker_locks WHERE lock_key=? AND owner=?", (lock_key, owner)
            )

    def retire_prior_stream_versions(self, stream_key: str, keep_document_id: str) -> list[str]:
        """Mark prior active versions in the same stream non-current and return their vector IDs."""
        with self.connection:
            rows = self.connection.execute(
                """SELECT dv.version_id
                   FROM document_versions dv
                   JOIN documents d ON d.document_id = dv.document_id
                   WHERE d.stream_key = ? AND d.document_id != ?
                     AND dv.status = 'indexed' AND dv.is_deleted = 0""",
                (stream_key, keep_document_id),
            ).fetchall()
            if not rows:
                return []
            version_ids = [int(row["version_id"]) for row in rows]
            placeholders = ",".join("?" for _ in version_ids)
            chunk_rows = self.connection.execute(
                f"SELECT pinecone_vector_id FROM document_chunks WHERE version_id IN ({placeholders})",
                version_ids,
            ).fetchall()
            self.connection.execute(
                f"UPDATE document_versions SET status='superseded', is_current=0 WHERE version_id IN ({placeholders})",
                version_ids,
            )
            return [row[0] for row in chunk_rows]

    def mark_version_lifecycle(
        self,
        version_id: int,
        *,
        status: VersionStatus | None = None,
        is_current: bool | None = None,
        is_deleted: bool | None = None,
        valid_until: str | None = None,
        published_date: str | None = None,
    ) -> None:
        """Update lifecycle fields on a version during migration or cleanup."""
        updates: list[str] = []
        params: list[object] = []
        if status is not None:
            updates.append("status=?")
            params.append(status)
        if is_current is not None:
            updates.append("is_current=?")
            params.append(int(is_current))
        if is_deleted is not None:
            updates.append("is_deleted=?")
            params.append(int(is_deleted))
        if valid_until is not None:
            updates.append("valid_until=?")
            params.append(valid_until)
        if published_date is not None:
            updates.append("published_date=?")
            params.append(published_date)
        if not updates:
            return
        params.append(version_id)
        with self.connection:
            self.connection.execute(
                f"UPDATE document_versions SET {', '.join(updates)} WHERE version_id=?",
                params,
            )

    def update_document_metadata(
        self,
        document_id: str,
        *,
        agency: str | None = None,
        temporal_scope: str | None = None,
        stream_key: str | None = None,
    ) -> None:
        updates: list[str] = []
        params: list[object] = []
        if agency is not None:
            updates.append("agency=?")
            params.append(agency)
        if temporal_scope is not None:
            updates.append("temporal_scope=?")
            params.append(temporal_scope)
        if stream_key is not None:
            updates.append("stream_key=?")
            params.append(stream_key)
        if not updates:
            return
        params.append(document_id)
        with self.connection:
            self.connection.execute(
                f"UPDATE documents SET {', '.join(updates)} WHERE document_id=?",
                params,
            )

    @staticmethod
    def _version(row: sqlite3.Row) -> DocumentVersion:
        keys = row.keys()
        return DocumentVersion(
            row["version_id"],
            row["document_id"],
            row["version_number"],
            row["content_hash"],
            VersionStatus(row["status"]),
            row["published_date"],
            row["fetched_at"],
            row["indexed_at"],
            row["error_message"],
            row["valid_until"] if "valid_until" in keys else None,
            bool(row["is_current"]) if "is_current" in keys else True,
            bool(row["is_test"]) if "is_test" in keys else False,
            bool(row["is_deleted"]) if "is_deleted" in keys else False,
        )
