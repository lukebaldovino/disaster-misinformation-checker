import unittest

from backend.app.rag.text_preprocessing import (
    ExtractedPage,
    PreprocessingError,
    SourceType,
    clean_html_text,
    clean_ocr_text,
    clean_pdf_pages,
    normalize_text,
    preprocess_text,
)


class TextPreprocessingTests(unittest.TestCase):
    def test_normalization_preserves_paragraphs_and_numbers(self) -> None:
        text = "Alert  \r\n\r\nLevel: 3\x00\n\nMagnitude: 5.2"
        self.assertEqual(
            normalize_text(text),
            "Alert\n\nLevel: 3\n\nMagnitude: 5.2",
        )

    def test_repeated_pdf_edges_are_removed_after_first_page(self) -> None:
        pages = [
            ExtractedPage("Agency Bulletin\nPage content one\nFooter text", 1, SourceType.PDF),
            ExtractedPage("Agency Bulletin\nPage content two\nFooter text", 2, SourceType.PDF),
        ]
        cleaned = clean_pdf_pages(pages)
        self.assertIn("Agency Bulletin", cleaned[0])
        self.assertIn("Page content one", cleaned[0])
        self.assertNotIn("Agency Bulletin", cleaned[1])
        self.assertNotIn("Footer text", cleaned[1])
        self.assertIn("Page content two", cleaned[1])

    def test_single_page_edge_content_is_not_removed(self) -> None:
        cleaned = clean_pdf_pages(
            [ExtractedPage("Warning level 3\nImportant content\n1", 1, SourceType.PDF)]
        )
        self.assertIn("Warning level 3", cleaned[0])
        self.assertIn("Important content", cleaned[0])

    def test_ocr_and_html_reject_unusable_text(self) -> None:
        with self.assertRaises(PreprocessingError):
            clean_ocr_text("|||")
        with self.assertRaises(PreprocessingError):
            clean_html_text("\x00")

    def test_orchestrator_selects_source_specific_cleaner(self) -> None:
        self.assertEqual(preprocess_text("A  5.2", SourceType.OCR), "A 5.2")
        self.assertEqual(
            preprocess_text("Advisory text\n\nImportant facts", SourceType.HTML),
            "Advisory text\n\nImportant facts",
        )


if __name__ == "__main__":
    unittest.main()
