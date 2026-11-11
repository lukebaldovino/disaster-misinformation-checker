import unittest
from unittest.mock import Mock, patch

from backend.app.rag.migrate_index import replace_source
from backend.app.rag.pdf_ingestion import ReportChunk
from backend.app.rag.retrieval import chunk_id


class IndexMigrationTests(unittest.TestCase):
    def test_replacement_upserts_then_deletes_exact_old_ids(self) -> None:
        chunks = [ReportChunk("clean evidence", "report.pdf", 1, 0)]
        retriever = Mock()
        retriever.replace_source_chunks.return_value = 1
        with patch(
            "backend.app.rag.migrate_index.embed_chunks",
            return_value=[[0.1] * 384],
        ):
            count = replace_source(
                chunks,
                ["report.pdf:1:0", "unrelated:1:0"],
                retriever=retriever,
            )
        self.assertEqual(count, 1)
        retriever.replace_source_chunks.assert_called_once()
        self.assertEqual(
            retriever.replace_source_chunks.call_args.args[2],
            ["report.pdf:1:0", "unrelated:1:0"],
        )

    def test_dry_run_does_not_touch_pinecone(self) -> None:
        chunks = [ReportChunk("clean evidence", "report.pdf", 1, 0)]
        retriever = Mock()
        with patch(
            "backend.app.rag.migrate_index.embed_chunks",
            return_value=[[0.1] * 384],
        ):
            self.assertEqual(replace_source(chunks, [], retriever=retriever, dry_run=True), 1)
        retriever.replace_source_chunks.assert_not_called()

    def test_pipeline_version_is_in_non_html_chunk_id(self) -> None:
        chunk = ReportChunk("evidence", "report.pdf", 1, 0)
        self.assertIn(chunk.pipeline_version, chunk_id(chunk))


if __name__ == "__main__":
    unittest.main()
