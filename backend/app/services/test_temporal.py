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
    is_source_outdated_for_claim,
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

    def test_distinguishes_prediction_current_future_warning_past_and_scientific_claims(self) -> None:
        fixed_now = datetime(2026, 11, 30, 10, 0, tzinfo=MANILA_TZ)

        big_one = analyze_claim_temporality("The Big One will hit tomorrow.", now=fixed_now)
        self.assertEqual(big_one.claim_type, "specific_prediction")
        self.assertEqual(big_one.hazard_category, "earthquake")
        self.assertEqual(big_one.target_date.isoformat(), "2026-12-01")
        self.assertIsNone(big_one.tavily_time_range)
        self.assertIn("PHIVOLCS", big_one.tavily_query)
        self.assertIn("cannot predict", big_one.tavily_query)
        self.assertNotIn("November 30 2026", big_one.tavily_query)
        self.assertIn("West Valley Fault", big_one.pinecone_query)

        phivolcs_pred = analyze_claim_temporality(
            "PHIVOLCS has predicted that a major earthquake will happen next week.",
            now=fixed_now,
        )
        self.assertEqual(phivolcs_pred.claim_type, "specific_prediction")
        self.assertEqual(phivolcs_pred.target_date.isoformat(), "2026-12-07")
        self.assertIsNone(phivolcs_pred.tavily_time_range)
        self.assertIn("earthquake prediction", phivolcs_pred.tavily_query)

        laguna_eq = analyze_claim_temporality(
            "A magnitude 6.0 earthquake occurred in Laguna today.",
            now=fixed_now,
        )
        self.assertEqual(laguna_eq.claim_type, "current_event")
        self.assertEqual(laguna_eq.target_date.isoformat(), "2026-11-30")
        self.assertEqual(laguna_eq.tavily_time_range, "week")
        self.assertIn("November 30 2026", laguna_eq.tavily_query)
        self.assertIn("Laguna", laguna_eq.tavily_query)

        science_stmt = analyze_claim_temporality(
            "Earthquakes can be predicted accurately several days before they happen.",
            now=fixed_now,
        )
        self.assertEqual(science_stmt.claim_type, "general_scientific")
        self.assertEqual(science_stmt.intent, "evergreen")
        self.assertFalse(science_stmt.is_time_sensitive)
        self.assertIsNone(science_stmt.tavily_time_range)
        self.assertNotIn("November 30 2026", science_stmt.tavily_query)

        forecast = analyze_claim_temporality(
            "Heavy rainfall is expected in Metro Manila tomorrow.",
            now=fixed_now,
        )
        self.assertEqual(forecast.claim_type, "future_forecast")
        self.assertEqual(forecast.tavily_time_range, "week")

        warning = analyze_claim_temporality(
            "Signal No. 3 is raised in Batangas.",
            now=fixed_now,
        )
        self.assertEqual(warning.claim_type, "official_warning")
        self.assertEqual(warning.tavily_time_range, "week")

        historical = analyze_claim_temporality(
            "Tropical Storm Maymay reached Signal No. 2 on 05 August 2026.",
            now=fixed_now,
        )
        self.assertEqual(historical.claim_type, "past_event")

    def test_unanchored_claims_general_questions_and_historical_prose_dates(self) -> None:
        fixed_now = datetime(2026, 11, 30, 10, 0, tzinfo=MANILA_TZ)

        unanchored = analyze_claim_temporality(
            "Flood warning in Batangas",
            now=fixed_now,
        )
        self.assertEqual(unanchored.claim_type, "official_warning")
        self.assertTrue(unanchored.is_time_sensitive)
        self.assertFalse(unanchored.has_explicit_day_anchor)
        self.assertNotIn("November 30 2026", unanchored.tavily_query)
        self.assertFalse(
            is_source_outdated_for_claim(
                freshness_status="recent",
                source_date="2026-11-27",
                valid_until=None,
                temporal_scope=None,
                profile=unanchored,
            )
        )

        anchored = analyze_claim_temporality(
            "Flood warning in Batangas today.",
            now=fixed_now,
        )
        self.assertTrue(anchored.has_explicit_day_anchor)
        self.assertIn("November 30 2026", anchored.tavily_query)
        self.assertTrue(
            is_source_outdated_for_claim(
                freshness_status="recent",
                source_date="2026-11-27",
                valid_until=None,
                temporal_scope=None,
                profile=anchored,
            )
        )

        general_q = analyze_claim_temporality(
            "Does a magnitude 4 earthquake cause a tsunami?",
            now=fixed_now,
        )
        self.assertEqual(general_q.claim_type, "general_scientific")
        self.assertFalse(general_q.is_time_sensitive)
        self.assertIsNone(general_q.tavily_time_range)

        filler = "Monitoring details and preparedness reminders. " * 8
        freshness_status, _, resolved_date = classify_evidence_freshness(
            date_str=None,
            title="PHIVOLCS Taal Volcano Bulletin",
            url="https://www.phivolcs.dost.gov.ph/taal-bulletin",
            text=f"{filler} Alert guidelines have been referenced since January 12, 2020.",
            now=fixed_now,
        )
        self.assertEqual(freshness_status, "undated")
        self.assertIsNone(resolved_date)

        pub_status, _, pub_date = classify_evidence_freshness(
            date_str=None,
            title="PHIVOLCS Taal Volcano Bulletin",
            url="https://www.phivolcs.dost.gov.ph/taal-bulletin",
            text=f"{filler} Published: November 29, 2026.",
            now=fixed_now,
        )
        self.assertEqual(pub_status, "current")
        self.assertEqual(pub_date, "2026-11-29")


if __name__ == "__main__":
    unittest.main()

