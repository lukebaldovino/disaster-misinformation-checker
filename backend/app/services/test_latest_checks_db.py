import os
import sqlite3
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from services.latest_checks_db import (
    RETENTION_DAYS,
    delete_expired_checks,
    format_utc_timestamp,
    get_claim_check_by_public_id,
    init_latest_checks_db,
    is_valid_public_id,
    list_recent_checks,
    save_claim_check,
)


class LatestChecksDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "latest_checks.db"
        init_latest_checks_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_schema_wal_timeout_indexes_and_no_ip_columns(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(str(journal_mode).lower(), "wal")

            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(claim_checks)").fetchall()
            }
            self.assertEqual(
                cols,
                {
                    "id",
                    "public_id",
                    "claim",
                    "verdict",
                    "summary",
                    "thumbnail_category",
                    "created_at",
                    "expires_at",
                },
            )
            self.assertFalse(any("ip" in col.lower() for col in cols))

            indexes = {
                row[1]
                for row in conn.execute("PRAGMA index_list(claim_checks)").fetchall()
            }
            self.assertTrue(
                {
                    "idx_claim_checks_public_id",
                    "idx_claim_checks_created_at",
                    "idx_claim_checks_verdict_created_at",
                    "idx_claim_checks_expires_at",
                }.issubset(indexes)
            )
        finally:
            conn.close()

    def test_save_and_retrieve_all_eligible_verdicts_with_30_day_ttl(self) -> None:
        fixed_now = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
        verdicts = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")
        saved_ids: list[str] = []

        for idx, verdict in enumerate(verdicts):
            record = save_claim_check(
                claim=f"Disaster claim {idx}",
                verdict=verdict,
                summary=f"Summary for {verdict}",
                thumbnail_category="Typhoon / Tropical Cyclone",
                db_path=self.db_path,
                now=fixed_now + timedelta(minutes=idx),
            )
            self.assertTrue(is_valid_public_id(record.public_id))
            saved_ids.append(record.public_id)

        self.assertEqual(len(set(saved_ids)), 3)

        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute(
                "SELECT created_at, expires_at FROM claim_checks WHERE public_id = ?",
                (saved_ids[0],),
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], format_utc_timestamp(fixed_now))
            self.assertEqual(
                row[1],
                format_utc_timestamp(fixed_now + timedelta(days=RETENTION_DAYS)),
            )
        finally:
            conn.close()

        fetched = get_claim_check_by_public_id(
            saved_ids[1],
            db_path=self.db_path,
            now=fixed_now + timedelta(days=5),
        )
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.verdict, "CONTRADICTED")
        self.assertEqual(fetched.summary, "Summary for CONTRADICTED")

    def test_duplicate_public_id_retries_cleanly(self) -> None:
        duplicate_id = "11111111-1111-4111-8111-111111111111"
        unique_id = "22222222-2222-4222-8222-222222222222"

        first = save_claim_check(
            claim="First typhoon claim",
            verdict="SUPPORTED",
            summary="Confirmed.",
            thumbnail_category="Typhoon / Tropical Cyclone",
            db_path=self.db_path,
            id_generator=lambda: duplicate_id,
        )
        self.assertEqual(first.public_id, duplicate_id)

        attempts = iter([duplicate_id, unique_id])
        second = save_claim_check(
            claim="Second typhoon claim",
            verdict="CONTRADICTED",
            summary="Refuted.",
            thumbnail_category="Typhoon / Tropical Cyclone",
            db_path=self.db_path,
            id_generator=lambda: next(attempts),
        )
        self.assertEqual(second.public_id, unique_id)

        with self.assertRaises(sqlite3.IntegrityError):
            save_claim_check(
                claim="Always colliding claim",
                verdict="SUPPORTED",
                summary="Fails after retries.",
                thumbnail_category="Earthquake",
                db_path=self.db_path,
                id_generator=lambda: duplicate_id,
            )

    def test_search_filter_pagination_ordering_and_sql_injection_safety(self) -> None:
        base_time = datetime(2026, 11, 10, 8, 0, tzinfo=UTC)
        samples = [
            ("Flood warning in Batangas City", "SUPPORTED", "Flood / Heavy Rainfall"),
            ("Earthquake magnitude 6.5 in Mindanao", "CONTRADICTED", "Earthquake"),
            ("Flood advisory in Marikina River", "CONTRADICTED", "Flood / Heavy Rainfall"),
            ("Taal Volcano Alert Level 3", "INSUFFICIENT_EVIDENCE", "Volcano"),
            ("100% heavy flood expected today", "SUPPORTED", "Flood / Heavy Rainfall"),
        ]
        for idx, (claim, verdict, category) in enumerate(samples):
            save_claim_check(
                claim=claim,
                verdict=verdict,
                summary=f"Summary {idx}",
                thumbnail_category=category,
                db_path=self.db_path,
                now=base_time + timedelta(minutes=idx),
            )

        # Newest-first ordering & pagination
        page1, total = list_recent_checks(limit=2, offset=0, db_path=self.db_path, now=base_time)
        page2, total2 = list_recent_checks(limit=2, offset=2, db_path=self.db_path, now=base_time)
        self.assertEqual(total, 5)
        self.assertEqual(total2, 5)
        self.assertEqual(
            [item.claim for item in page1],
            ["100% heavy flood expected today", "Taal Volcano Alert Level 3"],
        )
        self.assertEqual(
            [item.claim for item in page2],
            ["Flood advisory in Marikina River", "Earthquake magnitude 6.5 in Mindanao"],
        )

        # Combined search + verdict filter
        filtered, filtered_total = list_recent_checks(
            search="flood",
            verdict="SUPPORTED",
            db_path=self.db_path,
            now=base_time,
        )
        self.assertEqual(filtered_total, 2)
        self.assertEqual(
            [item.claim for item in filtered],
            ["100% heavy flood expected today", "Flood warning in Batangas City"],
        )

        # Wildcard literal escaping ('100%')
        percent_items, percent_total = list_recent_checks(
            search="100%",
            db_path=self.db_path,
            now=base_time,
        )
        self.assertEqual(percent_total, 1)
        self.assertEqual(percent_items[0].claim, "100% heavy flood expected today")

        # SQL injection attempt returns empty safely without dropping table
        sqli_items, sqli_total = list_recent_checks(
            search="' OR '1'='1'; DROP TABLE claim_checks; --",
            db_path=self.db_path,
            now=base_time,
        )
        self.assertEqual(sqli_total, 0)
        self.assertEqual(sqli_items, [])

        # Table still intact
        _, intact_total = list_recent_checks(db_path=self.db_path, now=base_time)
        self.assertEqual(intact_total, 5)

    def test_ttl_expiration_exclusion_and_cleanup_do_not_extend_ttl(self) -> None:
        created = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
        expired = save_claim_check(
            claim="Old typhoon claim",
            verdict="SUPPORTED",
            summary="Old summary",
            thumbnail_category="Typhoon / Tropical Cyclone",
            db_path=self.db_path,
            now=created,
        )
        active = save_claim_check(
            claim="Fresh earthquake claim",
            verdict="CONTRADICTED",
            summary="Fresh summary",
            thumbnail_category="Earthquake",
            db_path=self.db_path,
            now=created + timedelta(days=20),
        )

        check_time = created + timedelta(days=31)
        items, total = list_recent_checks(db_path=self.db_path, now=check_time)
        self.assertEqual(total, 1)
        self.assertEqual(items[0].public_id, active.public_id)

        self.assertIsNone(
            get_claim_check_by_public_id(expired.public_id, db_path=self.db_path, now=check_time)
        )
        self.assertIsNotNone(
            get_claim_check_by_public_id(active.public_id, db_path=self.db_path, now=check_time)
        )

        # Opening active check does not extend its expires_at
        conn = sqlite3.connect(self.db_path)
        try:
            expires_row = conn.execute(
                "SELECT expires_at FROM claim_checks WHERE public_id = ?",
                (active.public_id,),
            ).fetchone()
            self.assertEqual(
                expires_row[0],
                format_utc_timestamp(created + timedelta(days=20 + RETENTION_DAYS)),
            )
        finally:
            conn.close()

        deleted = delete_expired_checks(db_path=self.db_path, now=check_time)
        self.assertEqual(deleted, 1)

    def test_invalid_public_ids_rejected(self) -> None:
        for invalid in ("", "123", "not-a-uuid", "../../etc/passwd", "' OR 1=1 --"):
            self.assertFalse(is_valid_public_id(invalid))
            self.assertIsNone(get_claim_check_by_public_id(invalid, db_path=self.db_path))

    def test_concurrent_reads_and_writes_under_wal(self) -> None:
        base_time = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)

        def worker(idx: int) -> str:
            rec = save_claim_check(
                claim=f"Concurrent disaster claim #{idx}",
                verdict="SUPPORTED",
                summary=f"Concurrent summary #{idx}",
                thumbnail_category="Earthquake",
                db_path=self.db_path,
                now=base_time + timedelta(seconds=idx),
            )
            fetched = get_claim_check_by_public_id(
                rec.public_id,
                db_path=self.db_path,
                now=base_time + timedelta(seconds=idx + 1),
            )
            assert fetched is not None
            return fetched.public_id

        with ThreadPoolExecutor(max_workers=6) as pool:
            ids = list(pool.map(worker, range(18)))

        self.assertEqual(len(set(ids)), 18)
        _, total = list_recent_checks(limit=50, db_path=self.db_path, now=base_time + timedelta(minutes=1))
        self.assertEqual(total, 18)


if __name__ == "__main__":
    unittest.main()
