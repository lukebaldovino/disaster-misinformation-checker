"""Dedicated SQLite repository for public verification results (Latest Checks & Sharing).

This store is strictly separate from the RAG document registry (`document_registry.db`)
and Pinecone vector index. It stores only public verification summaries and metadata
needed for Latest Checks and canonical `/checks/{public_id}` pages, with a fixed 30-day TTL.
"""

from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

from models.claims import ThumbnailCategory, Verdict

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LATEST_CHECKS_DB_PATH = REPOSITORY_ROOT / "backend" / "data" / "latest_checks.db"
RETENTION_DAYS = 30
SQLITE_BUSY_TIMEOUT_MS = 5000
MAX_LIST_LIMIT = 50
DEFAULT_LIST_LIMIT = 10

_UTC_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
_CANONICAL_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_VALID_VERDICTS: frozenset[str] = frozenset(
    {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"}
)
_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "Earthquake",
        "Typhoon / Tropical Cyclone",
        "Flood / Heavy Rainfall",
        "Volcano",
        "Tsunami",
        "Landslide",
        "Other / General Disaster",
    }
)

_INIT_LOCK = Lock()
_INITIALIZED_PATHS: set[Path] = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS claim_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    public_id TEXT NOT NULL UNIQUE,
    claim TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE')),
    summary TEXT NOT NULL,
    thumbnail_category TEXT NOT NULL CHECK (thumbnail_category IN (
        'Earthquake',
        'Typhoon / Tropical Cyclone',
        'Flood / Heavy Rainfall',
        'Volcano',
        'Tsunami',
        'Landslide',
        'Other / General Disaster'
    )),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_checks_public_id
    ON claim_checks(public_id);
CREATE INDEX IF NOT EXISTS idx_claim_checks_created_at
    ON claim_checks(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_claim_checks_verdict_created_at
    ON claim_checks(verdict, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_claim_checks_expires_at
    ON claim_checks(expires_at);
"""


@dataclass(frozen=True)
class PublicCheckRecord:
    """Publicly shareable projection of a stored claim check (excludes internal IDs and TTL)."""

    public_id: str
    claim: str
    verdict: Verdict
    summary: str
    thumbnail_category: ThumbnailCategory
    created_at: str


def resolve_latest_checks_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from argument, environment, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("TAMARAW_LATEST_CHECKS_DB")
    if env_path and env_path.strip():
        return Path(env_path.strip())
    return DEFAULT_LATEST_CHECKS_DB_PATH


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as a fixed-width UTC ISO-8601 string for exact text ordering."""
    return _utc_now(dt).strftime(_UTC_TIMESTAMP_FORMAT)


def is_valid_public_id(public_id: str) -> bool:
    """Return True if ``public_id`` is a canonical 36-char lowercase/case-insensitive UUID."""
    if not isinstance(public_id, str) or len(public_id) != 36:
        return False
    lowered = public_id.lower()
    if not _CANONICAL_UUID_RE.fullmatch(lowered):
        return False
    try:
        parsed = uuid.UUID(lowered)
    except ValueError:
        return False
    return str(parsed) == lowered


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_latest_checks_db(db_path: str | Path | None = None) -> Path:
    """Initialize the public verification results SQLite database, WAL mode, and indexes."""
    path = resolve_latest_checks_db_path(db_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _INIT_LOCK:
        with contextlib.closing(_connect(path)) as conn:
            with conn:
                conn.executescript(SCHEMA)
        _INITIALIZED_PATHS.add(path)
    return path


def _ensure_initialized(db_path: str | Path | None = None) -> Path:
    path = resolve_latest_checks_db_path(db_path).resolve()
    if path in _INITIALIZED_PATHS and path.exists():
        return path
    return init_latest_checks_db(path)


def _row_to_record(row: sqlite3.Row) -> PublicCheckRecord:
    return PublicCheckRecord(
        public_id=row["public_id"],
        claim=row["claim"],
        verdict=row["verdict"],
        summary=row["summary"],
        thumbnail_category=row["thumbnail_category"],
        created_at=row["created_at"],
    )


def save_claim_check(
    *,
    claim: str,
    verdict: Verdict,
    summary: str,
    thumbnail_category: ThumbnailCategory,
    db_path: str | Path | None = None,
    now: datetime | None = None,
    id_generator: Callable[[], str] | None = None,
) -> PublicCheckRecord:
    """Persist an eligible completed disaster claim check with a 30-day expiration."""
    if verdict not in _VALID_VERDICTS:
        raise ValueError(f"Unsupported verdict: {verdict}")
    if thumbnail_category not in _VALID_CATEGORIES:
        raise ValueError(f"Unsupported thumbnail_category: {thumbnail_category}")

    cleaned_claim = claim.strip()
    cleaned_summary = summary.strip()
    if not cleaned_claim or not cleaned_summary:
        raise ValueError("claim and summary must not be empty")

    path = _ensure_initialized(db_path)
    created_dt = _utc_now(now)
    expires_dt = created_dt + timedelta(days=RETENTION_DAYS)
    created_at = format_utc_timestamp(created_dt)
    expires_at = format_utc_timestamp(expires_dt)
    make_id = id_generator or (lambda: str(uuid.uuid4()))

    max_attempts = 3
    for attempt in range(max_attempts):
        candidate_id = make_id().lower()
        if not is_valid_public_id(candidate_id):
            raise ValueError("Generated public_id is not a valid UUID")
        try:
            with contextlib.closing(_connect(path)) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO claim_checks (
                            public_id,
                            claim,
                            verdict,
                            summary,
                            thumbnail_category,
                            created_at,
                            expires_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            candidate_id,
                            cleaned_claim,
                            verdict,
                            cleaned_summary,
                            thumbnail_category,
                            created_at,
                            expires_at,
                        ),
                    )
            return PublicCheckRecord(
                public_id=candidate_id,
                claim=cleaned_claim,
                verdict=verdict,
                summary=cleaned_summary,
                thumbnail_category=thumbnail_category,
                created_at=created_at,
            )
        except sqlite3.IntegrityError as exc:
            if "public_id" in str(exc).lower() and attempt + 1 < max_attempts:
                continue
            raise

    raise RuntimeError("Failed to generate a unique public_id")


def list_recent_checks(
    *,
    search: str | None = None,
    verdict: Verdict | None = None,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> tuple[list[PublicCheckRecord], int]:
    """Return non-expired public checks ordered newest-first with total matching count."""
    if limit < 1 or limit > MAX_LIST_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIST_LIMIT}")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    if verdict is not None and verdict not in _VALID_VERDICTS:
        raise ValueError(f"Unsupported verdict filter: {verdict}")

    path = _ensure_initialized(db_path)
    now_iso = format_utc_timestamp(_utc_now(now))
    where_clauses = ["expires_at > ?"]
    params: list[object] = [now_iso]

    if verdict is not None:
        where_clauses.append("verdict = ?")
        params.append(verdict)

    if search is not None:
        trimmed_search = search.strip()
        if trimmed_search:
            where_clauses.append(r"LOWER(claim) LIKE LOWER(?) ESCAPE '\'")
            params.append(f"%{_escape_like(trimmed_search)}%")

    where_sql = " AND ".join(where_clauses)

    with contextlib.closing(_connect(path)) as conn:
        total_row = conn.execute(
            f"SELECT COUNT(*) AS total FROM claim_checks WHERE {where_sql}",
            params,
        ).fetchone()
        total = int(total_row["total"]) if total_row is not None else 0

        rows = conn.execute(
            f"""
            SELECT
                public_id,
                claim,
                verdict,
                summary,
                thumbnail_category,
                created_at
            FROM claim_checks
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

    return [_row_to_record(row) for row in rows], total


def get_claim_check_by_public_id(
    public_id: str,
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> PublicCheckRecord | None:
    """Retrieve a single non-expired public check by UUID without modifying its TTL."""
    if not isinstance(public_id, str):
        return None
    normalized_id = public_id.strip().lower()
    if not is_valid_public_id(normalized_id):
        return None

    path = _ensure_initialized(db_path)
    now_iso = format_utc_timestamp(_utc_now(now))

    with contextlib.closing(_connect(path)) as conn:
        row = conn.execute(
            """
            SELECT
                public_id,
                claim,
                verdict,
                summary,
                thumbnail_category,
                created_at
            FROM claim_checks
            WHERE public_id = ? AND expires_at > ?
            LIMIT 1
            """,
            (normalized_id, now_iso),
        ).fetchone()

    return _row_to_record(row) if row is not None else None


def delete_expired_checks(
    *,
    db_path: str | Path | None = None,
    now: datetime | None = None,
) -> int:
    """Delete records whose expiration timestamp has passed and return the deleted count."""
    path = _ensure_initialized(db_path)
    now_iso = format_utc_timestamp(_utc_now(now))

    with contextlib.closing(_connect(path)) as conn:
        with conn:
            cursor = conn.execute(
                "DELETE FROM claim_checks WHERE expires_at <= ?",
                (now_iso,),
            )
            return int(cursor.rowcount)
