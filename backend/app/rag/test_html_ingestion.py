import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from backend.app.rag.html_ingestion import (
    HTMLIngestionError,
    document_chunks,
    extract_html_document,
    fetch_html,
)
from backend.app.rag.retrieval import build_vectors


HTML = """
<html><head><title>PHIVOLCS Earthquake Information</title></head>
<body><nav>Menu</nav><main>
<h1>Earthquake Information</h1>
<p>Issued 05 November 2026 10:30 PM. Magnitude: 5.2.</p>
<p>Epicenter: 12.3 N, 125.4 E. Depth: 10 km.</p>
<ul><li>Location: Eastern Samar</li><li>Monitor for aftershocks.</li></ul>
</main><footer>Unrelated links</footer></body></html>
"""


class HTMLIngestionTests(unittest.TestCase):
    def test_fixture_categories_preserve_tabular_advisory_content(self) -> None:
        fixture_dir = Path(__file__).parent / "fixtures"
        earthquake = extract_html_document(
            (fixture_dir / "earthquake.html").read_text(encoding="utf-8"),
            "https://earthquake.phivolcs.dost.gov.ph/",
            agency="PHIVOLCS",
        )
        tsunami = extract_html_document(
            (fixture_dir / "tsunami.html").read_text(encoding="utf-8"),
            "https://tsunami.phivolcs.dost.gov.ph/",
            agency="PHIVOLCS",
        )
        self.assertIn("Eastern Samar", earthquake.text)
        self.assertEqual(earthquake.hazard_type, "earthquake")
        self.assertEqual(tsunami.hazard_type, "tsunami")
        self.assertEqual(tsunami.advisory_status, "initial")
        self.assertTrue(tsunami.is_current)

    def test_html_vector_omits_null_page_metadata(self) -> None:
        document = extract_html_document(
            HTML,
            "https://example.gov/advisory",
            agency="PHIVOLCS",
        )
        vector = build_vectors(document_chunks(document), [[0.1] * 384])[0]
        self.assertNotIn("page", vector["metadata"])

    def test_extracts_content_and_specialized_metadata(self) -> None:
        document = extract_html_document(
            HTML,
            "https://example.gov/advisory#section",
            agency="PHIVOLCS",
        )
        self.assertEqual(document.source_url, "https://example.gov/advisory")
        self.assertEqual(document.hazard_type, "earthquake")
        self.assertEqual(document.magnitude, "5.2")
        self.assertEqual(document.depth_km, 10.0)
        self.assertNotIn("Unrelated links", document.text)
        self.assertTrue(document_chunks(document))

    def test_rejects_empty_or_irrelevant_html(self) -> None:
        with self.assertRaises(HTMLIngestionError):
            extract_html_document("<html><body><p>tiny</p></body></html>", "https://example.gov")

    @patch("backend.app.rag.html_ingestion.requests.get")
    def test_fetch_checks_robots_and_content_type(self, get: Mock) -> None:
        robots = Mock(status_code=404, ok=False)
        page = Mock(status_code=200, ok=True, text=HTML, headers={"Content-Type": "text/html"})
        page.url = "https://example.gov/advisory"
        get.side_effect = [robots, page]
        body, url = fetch_html("https://example.gov/advisory")
        self.assertEqual(body, HTML)
        self.assertEqual(url, "https://example.gov/advisory")

    @patch("backend.app.rag.html_ingestion.requests.get")
    def test_fetch_rejects_non_html(self, get: Mock) -> None:
        robots = Mock(status_code=404, ok=False)
        page = Mock(status_code=200, ok=True, text="pdf", headers={"Content-Type": "application/pdf"})
        get.side_effect = [robots, page]
        with self.assertRaisesRegex(HTMLIngestionError, "Unsupported content type"):
            fetch_html("https://example.gov/advisory")


if __name__ == "__main__":
    unittest.main()
