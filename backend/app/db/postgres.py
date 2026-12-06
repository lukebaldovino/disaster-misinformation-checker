"""Shared PostgreSQL connection pool for Supabase (PgBouncer-compatible)."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
MIGRATIONS_DIR = REPOSITORY_ROOT / "migrations"

_POOL_LOCK = Lock()
_POOLS: dict[str, Any] = {}
_ATEXIT_REGISTERED = False


def is_postgres_dsn(value: str | Path | None) -> bool:
    """Return True if ``value`` looks like a PostgreSQL connection URI."""
    if not isinstance(value, str):
        return False
    lowered = value.strip().lower()
    return lowered.startswith("postgresql://") or lowered.startswith("postgres://")


def resolve_postgres_dsn(dsn: str | None = None) -> str | None:
    """Resolve a PostgreSQL DSN from argument or environment variables."""
    for candidate in (
        dsn,
        os.getenv("TAMARAW_DATABASE_URL"),
        os.getenv("DATABASE_URL"),
    ):
        if isinstance(candidate, str) and is_postgres_dsn(candidate):
            return _normalize_postgres_dsn(candidate.strip())
    return None


def _normalize_postgres_dsn(dsn: str) -> str:
    parsed = urlparse(dsn)
    hostname = (parsed.hostname or "").lower()
    query_items = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if "sslmode" not in query_items and hostname not in {"localhost", "127.0.0.1", "::1"}:
        query_items["sslmode"] = "require"
    return urlunparse(parsed._replace(query=urlencode(query_items)))


def _pool_max_size() -> int:
    raw = os.getenv("TAMARAW_PG_POOL_MAX_SIZE", "5")
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def get_postgres_pool(dsn: str | None = None) -> Any:
    """Return a cached psycopg_pool.ConnectionPool configured for Supabase Pooler."""
    resolved = resolve_postgres_dsn(dsn)
    if not resolved:
        raise RuntimeError("TAMARAW_DATABASE_URL is not configured.")

    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    with _POOL_LOCK:
        global _ATEXIT_REGISTERED
        if not _ATEXIT_REGISTERED:
            atexit.register(close_postgres_pools)
            _ATEXIT_REGISTERED = True
        pool = _POOLS.get(resolved)
        if pool is None:
            pool = ConnectionPool(
                conninfo=resolved,
                min_size=1,
                max_size=_pool_max_size(),
                timeout=10.0,
                open=True,
                kwargs={
                    "row_factory": dict_row,
                    # Required for Supabase PgBouncer transaction pooler (port 6543).
                    "prepare_threshold": None,
                },
            )
            _POOLS[resolved] = pool
        return pool


def close_postgres_pools() -> None:
    """Close all open PostgreSQL connection pools (call on app shutdown)."""
    with _POOL_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            pass


def apply_sql_migration(
    migration_file: Path | None = None,
    *,
    dsn: str | None = None,
) -> Path:
    """Execute the idempotent SQL migration script against PostgreSQL."""
    path = migration_file or (MIGRATIONS_DIR / "001_init.sql")
    sql = path.read_text(encoding="utf-8")
    pool = get_postgres_pool(dsn)
    with pool.connection() as conn:
        with conn.transaction():
            conn.execute(sql)
    return path
