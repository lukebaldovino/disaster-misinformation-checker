from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from db.postgres import is_postgres_dsn, resolve_postgres_dsn
from document_management.registry import DocumentRegistry
from services import latest_checks_db


class _FakePool:
    def __init__(self, *, fetchone_result=None, fetchall_result=None, rowcount=1) -> None:
        self.executed: list[tuple[str, object]] = []
        self.fetchone_result = fetchone_result
        self.fetchall_result = fetchall_result if fetchall_result is not None else []
        self.rowcount = rowcount

    @contextmanager
    def connection(self):
        pool = self

        class _FakeCursor:
            def __init__(self, rowcount: int) -> None:
                self.rowcount = rowcount

            def fetchone(self):
                return pool.fetchone_result

            def fetchall(self):
                return pool.fetchall_result

        class _FakeConn:
            @contextmanager
            def transaction(self):
                yield

            def execute(self, sql, params=None):
                pool.executed.append((sql, params))
                return _FakeCursor(pool.rowcount)

        yield _FakeConn()


class PostgresRoutingTests(unittest.TestCase):
    def test_resolve_postgres_dsn_adds_sslmode_for_remote_hosts(self) -> None:
        self.assertTrue(is_postgres_dsn("postgresql://user:pass@host.supabase.com:6543/postgres"))
        self.assertFalse(is_postgres_dsn("data/document_registry.db"))

        with patch.dict(
            os.environ,
            {"TAMARAW_DATABASE_URL": "postgresql://user:pass@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres"},
            clear=False,
        ):
            dsn = resolve_postgres_dsn()
        self.assertIsNotNone(dsn)
        assert dsn is not None
        self.assertIn("sslmode=require", dsn)

    def test_explicit_sqlite_path_stays_sqlite_even_when_database_url_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "local.db"
            reg_file = Path(tmp) / "reg.db"
            with patch.dict(
                os.environ,
                {
                    "TAMARAW_DATABASE_URL": "postgresql://user:pass@example.com:6543/postgres",
                    "TAMARAW_LATEST_CHECKS_DB": str(db_file),
                },
            ):
                backend, target = latest_checks_db._resolve_backend(db_file)
                self.assertEqual(backend, "sqlite")
                self.assertEqual(target, db_file)

                backend_env, target_env = latest_checks_db._resolve_backend(None)
                self.assertEqual(backend_env, "sqlite")
                self.assertEqual(target_env, db_file)

                with DocumentRegistry(reg_file) as reg:
                    self.assertEqual(reg.backend, "sqlite")

    def test_latest_checks_uses_postgres_when_database_url_set(self) -> None:
        dsn = "postgresql://user:pass@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres?sslmode=require"
        fake_pool = _FakePool(
            fetchone_result={
                "total": 1,
                "public_id": "550e8400-e29b-41d4-a716-446655440000",
                "claim": "Flood warning in Batangas",
                "verdict": "SUPPORTED",
                "summary": "PAGASA confirms flood warning.",
                "thumbnail_category": "Flood / Heavy Rainfall",
                "created_at": datetime(2026, 12, 6, 8, 0, tzinfo=UTC),
            },
            fetchall_result=[
                {
                    "public_id": "550e8400-e29b-41d4-a716-446655440000",
                    "claim": "Flood warning in Batangas",
                    "verdict": "SUPPORTED",
                    "summary": "PAGASA confirms flood warning.",
                    "thumbnail_category": "Flood / Heavy Rainfall",
                    "created_at": datetime(2026, 12, 6, 8, 0, tzinfo=UTC),
                }
            ],
            rowcount=2,
        )

        fake_psycopg_errors = type("errors", (), {"UniqueViolation": Exception})
        fake_psycopg = type("psycopg", (), {"errors": fake_psycopg_errors})

        with (
            patch.dict(
                os.environ,
                {
                    "TAMARAW_DATABASE_URL": dsn,
                    "TAMARAW_AUTO_PURGE_EXPIRED": "0",
                },
            ),
            patch.dict(sys.modules, {"psycopg": fake_psycopg, "psycopg.errors": fake_psycopg_errors}),
            patch.object(latest_checks_db, "get_postgres_pool", return_value=fake_pool),
        ):
            latest_checks_db._INITIALIZED_DSNS.add(dsn)
            try:
                saved = latest_checks_db.save_claim_check(
                    claim="Flood warning in Batangas",
                    verdict="SUPPORTED",
                    summary="PAGASA confirms flood warning.",
                    thumbnail_category="Flood / Heavy Rainfall",
                    id_generator=lambda: "550e8400-e29b-41d4-a716-446655440000",
                )
                self.assertEqual(saved.public_id, "550e8400-e29b-41d4-a716-446655440000")

                items, total = latest_checks_db.list_recent_checks(search="100%_test", verdict="SUPPORTED")
                self.assertEqual(total, 1)
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0].created_at, "2026-12-06T08:00:00.000000Z")

                fetched = latest_checks_db.get_claim_check_by_public_id("550e8400-e29b-41d4-a716-446655440000")
                self.assertIsNotNone(fetched)

                deleted = latest_checks_db.delete_expired_checks()
                self.assertEqual(deleted, 2)
            finally:
                latest_checks_db._INITIALIZED_DSNS.discard(dsn)


if __name__ == "__main__":
    unittest.main()
