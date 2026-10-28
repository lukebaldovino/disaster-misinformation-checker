import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from backend.app.rag.pdf_ingestion import (
    DocumentIngestionError,
    extract_image_chunks,
    extract_pdf_chunks,
)


class OcrIngestionTests(unittest.TestCase):
    def test_ocr_fills_an_image_only_pdf_page(self) -> None:
        page = MagicMock()
        page.extract_text.return_value = ""
        reader = MagicMock()
        reader.pages = [page]
        reader.metadata = None

        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "scan.pdf"
            pdf_path.touch()
            document_page = MagicMock()
            document_page.get_pixmap.return_value = MagicMock(
                width=1,
                height=1,
                samples=b"\x00\x00\x00",
            )
            document = MagicMock()
            document.__getitem__.return_value = document_page

            with (
                patch(
                    "backend.app.rag.pdf_ingestion.PdfReader",
                    return_value=reader,
                ),
                patch(
                    "backend.app.rag.pdf_ingestion.fitz.open",
                    return_value=document,
                ),
                patch(
                    "backend.app.rag.pdf_ingestion._ocr_image",
                    return_value="Text from scanned bulletin",
                ),
            ):
                chunks = extract_pdf_chunks(pdf_path)

        self.assertEqual(chunks[0].text, "Text from scanned bulletin")
        self.assertEqual(chunks[0].page, 1)
        self.assertEqual(chunks[0].extraction_method, "ocr")

    def test_extracts_standalone_image_with_ocr(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "bulletin.png"
            Image.new("RGB", (2, 2), "white").save(image_path)
            with patch(
                "backend.app.rag.pdf_ingestion._ocr_image",
                return_value="Image bulletin text",
            ):
                chunks = extract_image_chunks(image_path)

        self.assertEqual(chunks[0].source, "bulletin.png")
        self.assertEqual(chunks[0].page, 1)
        self.assertEqual(chunks[0].extraction_method, "ocr")

    def test_ocr_failure_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "unreadable.png"
            Image.new("RGB", (2, 2), "white").save(image_path)
            with patch(
                "backend.app.rag.pdf_ingestion._ocr_image",
                side_effect=DocumentIngestionError("tesseract unavailable"),
            ):
                with self.assertRaisesRegex(
                    DocumentIngestionError, "tesseract unavailable"
                ):
                    extract_image_chunks(image_path)


if __name__ == "__main__":
    unittest.main()
