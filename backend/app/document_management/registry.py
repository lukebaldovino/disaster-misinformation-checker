from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from .registry_models import DocumentIdentity, DocumentVersion, VersionResult, VersionStatus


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
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class DocumentRegistry:
    def __init__(self, path: str | Path = Path("data") / "document_registry.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)
        self.connection.commit()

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
    ) -> VersionResult:
        fetched_at = fetched_at or _now()
        with self.connection:
            self.connection.execute(
                """INSERT INTO documents
                (document_id, source_id, source_url, agency, document_type, hazard_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    source_url=excluded.source_url,
                    agency=excluded.agency,
                    document_type=excluded.document_type,
                    hazard_type=excluded.hazard_type""",
                (identity.source_id, identity.source_id, identity.source_url, identity.agency,
                 identity.document_type, identity.hazard_type, fetched_at),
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
                (document_id, version_number, content_hash, status, published_date, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (identity.source_id, latest + 1, content_hash_value, VersionStatus.PENDING,
                 published_date, fetched_at),
            )
            return VersionResult(identity.source_id, cursor.lastrowid, latest + 1,
                                 content_hash_value, VersionStatus.PENDING, True)

    def set_status(self, version_id: int, status: VersionStatus, error_message: str | None = None) -> None:
        indexed_at = _now() if status is VersionStatus.INDEXED else None
        with self.connection:
            if status is VersionStatus.INDEXED:
                self.connection.execute(
                    "UPDATE document_versions SET status='superseded' WHERE document_id = "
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
            self.connection.executemany(
                "INSERT INTO document_chunks(version_id, pinecone_vector_id) VALUES (?, ?)",
                [(version_id, vector_id) for vector_id in ids],
            )
            self.connection.execute(
                "UPDATE document_versions SET status='superseded' "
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

    @staticmethod
    def _version(row: sqlite3.Row) -> DocumentVersion:
        return DocumentVersion(row["version_id"], row["document_id"], row["version_number"],
                               row["content_hash"], VersionStatus(row["status"]), row["published_date"],
                               row["fetched_at"], row["indexed_at"], row["error_message"])
