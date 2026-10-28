import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.rag.index_pdfs import collect_pdf_chunks, index_pdf_directory
from backend.app.rag.pdf_ingestion import ReportChunk


class IndexPdfsTests(unittest.TestCase):
    def test_collects_all_pdfs_in_stable_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            (data_dir / "zulu.pdf").touch()
            (data_dir / "Alpha.pdf").touch()
            (data_dir / "middle.png").touch()
            expected_chunks = {
                "Alpha.pdf": [ReportChunk("alpha", "Alpha.pdf", 1, 0)],
                "middle.png": [ReportChunk("middle", "middle.png", 1, 0, extraction_method="ocr")],
                "zulu.pdf": [ReportChunk("zulu", "zulu.pdf", 1, 0)],
            }

            def fake_extract(path: Path, **_: int) -> list[ReportChunk]:
                return expected_chunks[path.name]

            with (
                patch("backend.app.rag.index_pdfs.extract_pdf_chunks", fake_extract),
                patch("backend.app.rag.index_pdfs.extract_image_chunks", fake_extract),
            ):
                chunks, paths = collect_pdf_chunks(data_dir)

            self.assertEqual(
                [path.name for path in paths],
                ["Alpha.pdf", "middle.png", "zulu.pdf"],
            )
            self.assertEqual(
                [chunk.source for chunk in chunks],
                ["Alpha.pdf", "middle.png", "zulu.pdf"],
            )

    def test_indexes_all_chunks_without_deleting_existing_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            (data_dir / "report.pdf").touch()
            chunks = [ReportChunk("report", "report.pdf", 1, 0)]
            indexed: list[ReportChunk] = []

            with patch(
                "backend.app.rag.index_pdfs.extract_pdf_chunks",
                return_value=chunks,
            ):
                count, paths = index_pdf_directory(
                    data_dir,
                    indexer=lambda received: indexed.extend(received) or len(received),
                )

            self.assertEqual(count, 1)
            self.assertEqual(paths, [data_dir / "report.pdf"])
            self.assertEqual(indexed, chunks)

    def test_collects_one_supported_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "report.pdf"
            pdf_path.touch()
            chunks = [ReportChunk("report", "report.pdf", 1, 0)]

            with patch(
                "backend.app.rag.index_pdfs.extract_pdf_chunks",
                return_value=chunks,
            ):
                collected, paths = collect_pdf_chunks(pdf_path)

            self.assertEqual(collected, chunks)
            self.assertEqual(paths, [pdf_path])

    def test_requires_a_directory_with_supported_documents(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(FileNotFoundError):
                collect_pdf_chunks(Path(temporary_directory))


if __name__ == "__main__":
    unittest.main()
