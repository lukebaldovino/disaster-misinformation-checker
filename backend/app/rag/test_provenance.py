import unittest
from pathlib import Path

from backend.app.rag.pdf_ingestion import extract_pdf_chunks
from backend.app.rag.retrieval import build_vectors


class ProvenanceTests(unittest.TestCase):
    def test_extracts_document_provenance_from_pdf(self) -> None:
        chunks = extract_pdf_chunks(
            Path("data/raw/PAGASA/TCB/TCB#9_maymay.pdf"),
            chunk_size=1200,
            overlap=200,
        )

        self.assertTrue(chunks)
        self.assertEqual(
            chunks[0].title,
            "TROPICAL CYCLONE BULLETIN NR. 9 - Tropical Storm MAYMAY (KUJIRA)",
        )
        self.assertEqual(chunks[0].date, "05 August 2026")
        self.assertEqual(chunks[0].url, "https://bagong.pagasa.dost.gov.ph")

    def test_stores_provenance_in_vector_metadata(self) -> None:
        chunks = extract_pdf_chunks(
            Path("data/raw/PAGASA/TCB/TCB#9_maymay.pdf")
        )
        vector = build_vectors(chunks[:1], [[0.1] * 384])[0]

        self.assertEqual(vector["metadata"]["title"], chunks[0].title)
        self.assertEqual(vector["metadata"]["date"], chunks[0].date)
        self.assertEqual(vector["metadata"]["url"], chunks[0].url)


if __name__ == "__main__":
    unittest.main()
