import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from services.temporal import (
    MANILA_TZ,
    analyze_claim_temporality,
    classify_evidence_freshness,
    parse_date_to_manila,
)


class TemporalAnalysisTests(unittest.TestCase):
    def test_manila_timezone_crossing_utc_midnight(self) -> None:
        # 2026-11-25 23:30 UTC is already 2026-11-26 07:30 in Asia/Manila.
        utc_now = datetime(2026, 11, 25, 23, 30, tzinfo=UTC)
        profile = analyze_claim_temporality(
            "Classes have been suspended in Batangas City due to heavy rainfall today.",
            now=utc_now,
        )
        self.assertEqual(profile.intent, "current_event")
        self.assertTrue(profile.is_time_sensitive)
        self.assertEqual(profile.manila_date_str, "2026-11-26")
        self.assertIn("today", profile.matched_triggers)
        self.assertIn("November 26 2026", profile.tavily_query)
        self.assertEqual(profile.tavily_time_range, "week")

    def test_classifies_evergreen_and_historical_claims(self) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)

        evergreen = analyze_claim_temporality(
            "What does PAGASA Red Rainfall Warning mean?",
            now=fixed_now,
        )
        self.assertEqual(evergreen.intent, "evergreen")
        self.assertFalse(evergreen.is_time_sensitive)
        self.assertIsNone(evergreen.tavily_time_range)

        historical = analyze_claim_temporality(
            "Tropical Storm Maymay reached Signal No. 2 on 05 August 2026.",
            now=fixed_now,
        )
        self.assertEqual(historical.intent, "historical")
        self.assertFalse(historical.is_time_sensitive)

    def test_freshness_classification_covers_expired_stale_undated_and_evergreen(self) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)

        status_current, _, _ = classify_evidence_freshness(
            date_str="2026-11-26",
            now=fixed_now,
        )
        self.assertEqual(status_current, "current")

        status_expired, _, _ = classify_evidence_freshness(
            date_str="2026-11-25",
            valid_until=(fixed_now - timedelta(hours=1)).isoformat(),
            temporal_scope="daily_forecast",
            now=fixed_now,
        )
        self.assertEqual(status_expired, "expired")

        status_stale, age_days, _ = classify_evidence_freshness(
            date_str="05 August 2026",
            now=fixed_now,
        )
        self.assertEqual(status_stale, "stale")
        self.assertGreater(age_days, 100)

        status_undated, _, _ = classify_evidence_freshness(
            text="No publication date mentioned here.",
            now=fixed_now,
        )
        self.assertEqual(status_undated, "undated")

        status_evergreen, _, _ = classify_evidence_freshness(
            temporal_scope="evergreen_guide",
            now=fixed_now,
        )
        self.assertEqual(status_evergreen, "evergreen")

    def test_parses_bulletin_and_iso_dates_into_manila(self) -> None:
        dt = parse_date_to_manila("05 August 2026")
        self.assertIsNotNone(dt)
        self.assertEqual(dt.date().isoformat(), "2026-08-05")
        self.assertEqual(dt.tzinfo, MANILA_TZ)


if __name__ == "__main__":
    unittest.main()

