import tempfile
import unittest
from pathlib import Path

from backend.app.rag.document_registry import DocumentRegistry
from backend.app.rag.html_ingestion import extract_html_document


class DocumentRegistryTests(unittest.TestCase):
    def test_records_versions_and_detects_duplicate_hash(self) -> None:
        html = "<html><title>Advisory</title><body><main><p>Published 05 November 2026. A meaningful advisory with enough text for extraction.</p></main></body></html>"
        document = extract_html_document(html, "https://example.gov/advisory")
        with tempfile.TemporaryDirectory() as directory:
            registry = DocumentRegistry(Path(directory) / "registry.json")
            registry.record(document, ["vector-1"])
            self.assertIsNotNone(registry.find_hash(document.document_id, document.content_hash))
            registry.record(document, ["vector-1"])
            self.assertEqual(len(registry._read()[document.document_id]), 1)


if __name__ == "__main__":
    unittest.main()
