"""Repository for public verification results (Latest Checks & Sharing).

Supports Supabase PostgreSQL (when ``TAMARAW_DATABASE_URL`` is configured) and
SQLite (local fallback and isolated unit tests). Strictly separate from the RAG
document registry and Pinecone vector index, with a fixed 30-day TTL and zero
user IP or PII tracking.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

try:
    from db.postgres import get_postgres_pool, is_postgres_dsn, resolve_postgres_dsn
    from models.claims import ThumbnailCategory, Verdict
except ImportError:
    from backend.app.db.postgres import get_postgres_pool, is_postgres_dsn, resolve_postgres_dsn
    from backend.app.models.claims import ThumbnailCategory, Verdict

LOGGER = logging.getLogger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LATEST_CHECKS_DB_PATH = REPOSITORY_ROOT / "backend" / "data" / "latest_checks.db"
RETENTION_DAYS = 30
SQLITE_BUSY_TIMEOUT_MS = 5000
MAX_LIST_LIMIT = 50
DEFAULT_LIST_LIMIT = 10
_PG_PURGE_INTERVAL_SECONDS = 86400.0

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
_INITIALIZED_DSNS: set[str] = set()
_PURGE_LOCK = Lock()
_LAST_PG_PURGE_MONO = 0.0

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

PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS claim_checks (
    id BIGSERIAL PRIMARY KEY,
    public_id UUID NOT NULL UNIQUE,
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
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_checks_public_id
    ON claim_checks(public_id);
CREATE INDEX IF NOT EXISTS idx_claim_checks_created_at
    ON claim_checks(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_claim_checks_verdict_created_at
    ON claim_checks(verdict, created_at DESC, id DESC);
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


def _resolve_backend(db_path: str | Path | None = None) -> tuple[str, Path | str]:
    """Return ('postgres', dsn) or ('sqlite', Path).

    An explicit ``db_path`` file or a non-default ``TAMARAW_LATEST_CHECKS_DB``
    override (such as temporary test databases) takes precedence over
    ``TAMARAW_DATABASE_URL`` so isolated SQLite tests never hit live Postgres.
    """
    if db_path is not None:
        if isinstance(db_path, str) and is_postgres_dsn(db_path):
            return "postgres", resolve_postgres_dsn(db_path) or db_path
        return "sqlite", Path(db_path)

    env_path = os.getenv("TAMARAW_LATEST_CHECKS_DB")
    if env_path and env_path.strip():
        candidate = Path(env_path.strip())
        resolved_candidate = (
            candidate if candidate.is_absolute() else (Path.cwd() / candidate)
        ).resolve()
        if resolved_candidate != DEFAULT_LATEST_CHECKS_DB_PATH.resolve():
            return "sqlite", candidate

    dsn = resolve_postgres_dsn()
    if dsn:
        return "postgres", dsn
    return "sqlite", resolve_latest_checks_db_path(None)


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def format_utc_timestamp(dt: datetime | str) -> str:
    """Format a datetime (or ISO string) as a fixed-width UTC ISO-8601 string."""
    if isinstance(dt, str):
        return dt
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


def init_latest_checks_db(db_path: str | Path | None = None) -> Path | str:
    """Initialize the public verification results database (PostgreSQL or SQLite)."""
    backend, target = _resolve_backend(db_path)
    if backend == "postgres":
        dsn = str(target)
        with _INIT_LOCK:
            pool = get_postgres_pool(dsn)
            with pool.connection() as conn:
                with conn.transaction():
                    conn.execute(PG_SCHEMA)
            _INITIALIZED_DSNS.add(dsn)
        return dsn

    path = Path(target).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _INIT_LOCK:
        with contextlib.closing(_connect(path)) as conn:
            with conn:
                conn.executescript(SCHEMA)
        _INITIALIZED_PATHS.add(path)
    return path


def _ensure_initialized(db_path: str | Path | None = None) -> tuple[str, Path | str]:
    backend, target = _resolve_backend(db_path)
    if backend == "postgres":
        dsn = str(target)
        if dsn not in _INITIALIZED_DSNS:
            init_latest_checks_db(dsn)
        return "postgres", dsn

    path = Path(target).resolve()
    if path in _INITIALIZED_PATHS and path.exists():
        return "sqlite", path
    return "sqlite", Path(init_latest_checks_db(path))


def _row_to_record(row: Any) -> PublicCheckRecord:
    return PublicCheckRecord(
        public_id=str(row["public_id"]),
        claim=row["claim"],
        verdict=row["verdict"],
        summary=row["summary"],
        thumbnail_category=row["thumbnail_category"],
        created_at=format_utc_timestamp(row["created_at"]),
    )


def _maybe_purge_expired_pg(dsn: str, now_dt: datetime) -> None:
    """Opportunistically purge expired rows in PostgreSQL at most once per 24h."""
    global _LAST_PG_PURGE_MONO
    if os.getenv("TAMARAW_AUTO_PURGE_EXPIRED", "1") != "1":
        return
    mono = time.monotonic()
    with _PURGE_LOCK:
        if mono - _LAST_PG_PURGE_MONO < _PG_PURGE_INTERVAL_SECONDS:
            return
        _LAST_PG_PURGE_MONO = mono
    try:
        delete_expired_checks(db_path=dsn, now=now_dt)
    except Exception as exc:
        LOGGER.warning("Opportunistic expired checks purge failed (%s)", type(exc).__name__)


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

    backend, target = _ensure_initialized(db_path)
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

        if backend == "postgres":
            from psycopg.errors import UniqueViolation

            dsn = str(target)
            pool = get_postgres_pool(dsn)
            try:
                with pool.connection() as conn:
                    with conn.transaction():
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
                            ) VALUES (%s::uuid, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                candidate_id,
                                cleaned_claim,
                                verdict,
                                cleaned_summary,
                                thumbnail_category,
                                created_dt,
                                expires_dt,
                            ),
                        )
                _maybe_purge_expired_pg(dsn, created_dt)
                return PublicCheckRecord(
                    public_id=candidate_id,
                    claim=cleaned_claim,
                    verdict=verdict,
                    summary=cleaned_summary,
                    thumbnail_category=thumbnail_category,
                    created_at=created_at,
                )
            except UniqueViolation:
                if attempt + 1 < max_attempts:
                    continue
                raise
        else:
            path = Path(target)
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

    backend, target = _ensure_initialized(db_path)
    now_dt = _utc_now(now)

    if backend == "postgres":
        where_clauses = ["expires_at > %s"]
        params: list[object] = [now_dt]
        if verdict is not None:
            where_clauses.append("verdict = %s")
            params.append(verdict)
        if search is not None:
            trimmed_search = search.strip()
            if trimmed_search:
                where_clauses.append(r"claim ILIKE %s ESCAPE '\'")
                params.append(f"%{_escape_like(trimmed_search)}%")

        where_sql = " AND ".join(where_clauses)
        pool = get_postgres_pool(str(target))
        with pool.connection() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS total FROM claim_checks WHERE {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["total"]) if total_row is not None else 0

            rows = conn.execute(
                f"""
                SELECT
                    public_id::text AS public_id,
                    claim,
                    verdict,
                    summary,
                    thumbnail_category,
                    created_at
                FROM claim_checks
                WHERE {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT %s OFFSET %s
                """,
                [*params, limit, offset],
            ).fetchall()
        return [_row_to_record(row) for row in rows], total

    path = Path(target)
    now_iso = format_utc_timestamp(now_dt)
    where_clauses = ["expires_at > ?"]
    params = [now_iso]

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

    backend, target = _ensure_initialized(db_path)
    now_dt = _utc_now(now)

    if backend == "postgres":
        pool = get_postgres_pool(str(target))
        with pool.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    public_id::text AS public_id,
                    claim,
                    verdict,
                    summary,
                    thumbnail_category,
                    created_at
                FROM claim_checks
                WHERE public_id = %s::uuid AND expires_at > %s
                LIMIT 1
                """,
                (normalized_id, now_dt),
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    path = Path(target)
    now_iso = format_utc_timestamp(now_dt)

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
    backend, target = _ensure_initialized(db_path)
    now_dt = _utc_now(now)

    if backend == "postgres":
        pool = get_postgres_pool(str(target))
        with pool.connection() as conn:
            with conn.transaction():
                cursor = conn.execute(
                    "DELETE FROM claim_checks WHERE expires_at <= %s",
                    (now_dt,),
                )
                return int(cursor.rowcount)

    path = Path(target)
    now_iso = format_utc_timestamp(now_dt)

    with contextlib.closing(_connect(path)) as conn:
        with conn:
            cursor = conn.execute(
                "DELETE FROM claim_checks WHERE expires_at <= ?",
                (now_iso,),
            )
            return int(cursor.rowcount)
