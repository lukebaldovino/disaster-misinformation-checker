import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from services.tavily_search import TavilySearchError, search_live_web
from services.temporal import MANILA_TZ


class TavilySearchTests(unittest.TestCase):
    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("services.tavily_search.TavilyClient")
    def test_normalizes_search_results_and_prefers_reputable_domains(
        self, client_class
    ) -> None:
        client_class.return_value.search.return_value = {
            "results": [
                {
                    "title": "Latest advisory",
                    "url": "https://www.pagasa.dost.gov.ph/advisory",
                    "content": "A sample weather advisory.",
                    "published_date": "2026-11-25",
                    "score": 0.91,
                }
            ]
        }

        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        evidence = search_live_web("A storm is approaching the Philippines", now=fixed_now)

        self.assertEqual(len(evidence), 1)
        item = evidence[0]
        self.assertEqual(item.source_type, "live_web")
        self.assertEqual(item.title, "Latest advisory")
        self.assertEqual(item.source, "www.pagasa.dost.gov.ph")
        self.assertEqual(item.text, "A sample weather advisory.")
        self.assertEqual(item.date, "2026-11-25")
        self.assertEqual(item.score, 0.91)
        client_class.return_value.search.assert_called_once()
        search_kwargs = client_class.return_value.search.call_args.kwargs
        self.assertEqual(search_kwargs["search_depth"], "basic")
        self.assertEqual(search_kwargs["max_results"], 5)
        self.assertEqual(search_kwargs["timeout"], 10)
        self.assertEqual(search_kwargs["include_domains_mode"], "prefer")
        self.assertIn("phivolcs.dost.gov.ph", search_kwargs["include_domains"])

    @patch.dict(os.environ, {"TAVILY_API_KEY": ""})
    @patch("services.tavily_search.TavilyClient")
    def test_missing_api_key_raises_safe_error(self, client_class) -> None:
        with self.assertRaisesRegex(TavilySearchError, "not configured"):
            search_live_web("Test claim")
        client_class.assert_not_called()

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("services.tavily_search.TavilyClient")
    def test_sdk_errors_do_not_expose_exception_details(self, client_class) -> None:
        client_class.side_effect = RuntimeError("request contained test-key")

        with self.assertRaises(TavilySearchError) as error:
            search_live_web("Test claim")

        self.assertNotIn("test-key", str(error.exception))

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("services.tavily_search.TavilyClient")
    def test_malformed_response_raises_safe_error(self, client_class) -> None:
        client_class.return_value.search.return_value = {"items": []}

        with self.assertRaisesRegex(TavilySearchError, "malformed"):
            search_live_web("Test claim")

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("services.tavily_search.TavilyClient")
    def test_empty_results_and_unsafe_urls_are_not_evidence(self, client_class) -> None:
        client_class.return_value.search.return_value = {
            "results": [
                {"title": "Unsafe", "url": "javascript:alert(1)", "content": "Text"},
                {"title": "No content", "url": "https://example.com"},
            ]
        }

        self.assertEqual(search_live_web("Test claim"), [])

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("services.tavily_search.TavilyClient")
    def test_time_sensitive_claim_anchors_manila_date_filters_stale_and_tags_undated(
        self, client_class
    ) -> None:
        fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=MANILA_TZ)
        client_class.return_value.search.return_value = {
            "results": [
                {
                    "title": "Old class suspension in Batangas",
                    "url": "https://batangascity.gov.ph/2026/08/05/suspension",
                    "content": "Classes suspended on 05 August 2026.",
                    "published_date": "2026-08-05",
                    "score": 0.95,
                },
                {
                    "title": "Undated LGU notice",
                    "url": "https://batangascity.gov.ph/advisory",
                    "content": "Advisory regarding heavy rain preparations.",
                    "score": 0.80,
                },
                {
                    "title": "Today PAGASA update",
                    "url": "https://www.pagasa.dost.gov.ph/rainfall-today",
                    "content": "Heavy rainfall advisory issued November 26, 2026.",
                    "published_date": "2026-11-26",
                    "score": 0.88,
                },
            ]
        }

        evidence = search_live_web(
            "Classes have been suspended in Batangas City due to heavy rainfall today.",
            now=fixed_now,
        )

        search_call = client_class.return_value.search.call_args
        self.assertIn("November 26 2026", search_call.args[0])
        self.assertEqual(search_call.kwargs["time_range"], "week")
        self.assertEqual(len(evidence), 2)
        self.assertEqual(evidence[0].url, "https://www.pagasa.dost.gov.ph/rainfall-today")
        self.assertEqual(evidence[0].freshness_status, "current")
        self.assertEqual(evidence[1].url, "https://batangascity.gov.ph/advisory")
        self.assertEqual(evidence[1].freshness_status, "undated")

    @patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"})
    @patch("services.tavily_search.TavilyClient")
    def test_specific_prediction_retains_older_official_scientific_guidance(
        self, client_class
    ) -> None:
        fixed_now = datetime(2026, 11, 30, 10, 0, tzinfo=MANILA_TZ)
        client_class.return_value.search.return_value = {
            "results": [
                {
                    "title": "PHIVOLCS FAQ on Earthquake Prediction",
                    "url": "https://www.phivolcs.dost.gov.ph/faq-earthquake-prediction",
                    "content": "Currently, there is no reliable method to predict when an earthquake will occur.",
                    "published_date": "2024-03-15",
                    "score": 0.92,
                },
                {
                    "title": "Old tabloid rumor blog",
                    "url": "https://randomblog.example.com/quake-2023",
                    "content": "Unverified prediction from 2023.",
                    "published_date": "2023-05-01",
                    "score": 0.85,
                },
            ]
        }

        evidence = search_live_web("The Big One will hit tomorrow.", now=fixed_now)

        search_call = client_class.return_value.search.call_args
        self.assertNotIn("time_range", search_call.kwargs)
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].url, "https://www.phivolcs.dost.gov.ph/faq-earthquake-prediction")


if __name__ == "__main__":
    unittest.main()
