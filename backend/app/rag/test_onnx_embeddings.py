import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.app.rag import embeddings
from backend.app.rag.onnx_embeddings import l2_normalize, mean_pool, resolve_onnx_model_dir
from backend.app.rag.pdf_ingestion import ReportChunk


class OnnxEmbeddingUnitTests(unittest.TestCase):
    def test_mean_pool_respects_attention_mask(self) -> None:
        token_embeddings = np.array(
            [
                [[2.0, 4.0], [4.0, 8.0], [100.0, 200.0]],
            ],
            dtype=np.float32,
        )
        attention_mask = np.array([[1, 1, 0]], dtype=np.int64)
        pooled = mean_pool(token_embeddings, attention_mask)
        np.testing.assert_allclose(pooled, np.array([[3.0, 6.0]], dtype=np.float32), atol=1e-6)

    def test_l2_normalize_produces_unit_vectors_and_handles_zero_row(self) -> None:
        vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        normalized = l2_normalize(vectors)
        np.testing.assert_allclose(normalized[0], np.array([0.6, 0.8], dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(normalized[1], np.array([0.0, 0.0], dtype=np.float32), atol=1e-6)

    def test_resolve_onnx_model_dir_supports_relative_env_path(self) -> None:
        with patch.dict(os.environ, {"TAMARAW_ONNX_MODEL_DIR": "models/custom-onnx"}):
            resolved = resolve_onnx_model_dir()
        self.assertTrue(resolved.is_absolute())
        self.assertEqual(resolved.parts[-2:], ("models", "custom-onnx"))

    def test_backend_resolution_prefers_onnx_when_configured_or_model_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "model.onnx").write_bytes(b"fake")
            (model_dir / "tokenizer.json").write_text(json.dumps({}), encoding="utf-8")
            with patch.dict(
                os.environ,
                {"TAMARAW_EMBEDDING_BACKEND": "auto", "TAMARAW_ONNX_MODEL_DIR": str(model_dir)},
            ):
                self.assertEqual(embeddings.resolve_embedding_backend(), "onnx")

        with patch.dict(os.environ, {"TAMARAW_EMBEDDING_BACKEND": "sentence_transformers"}):
            self.assertEqual(embeddings.resolve_embedding_backend(), "sentence_transformers")

    def test_embed_chunks_and_embed_text_use_onnx_backend_when_selected(self) -> None:
        class _FakeOnnx:
            def __init__(self) -> None:
                self.calls = []

            def encode(self, texts, *, batch_size=32, normalize_embeddings=True):
                self.calls.append((list(texts), batch_size, normalize_embeddings))
                return np.ones((len(texts), 384), dtype=np.float32)

        fake = _FakeOnnx()
        chunk = ReportChunk(text="PAGASA Signal No. 2", source="pf.pdf", page=1, chunk_index=0)
        with (
            patch.dict(os.environ, {"TAMARAW_EMBEDDING_BACKEND": "onnx"}),
            patch.object(embeddings, "get_onnx_embedding_model", return_value=fake),
        ):
            vecs = embeddings.embed_chunks([chunk, "Flood alert"], batch_size=16)
            single = embeddings.embed_text("Earthquake update")

        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), 384)
        self.assertEqual(len(single), 384)
        self.assertEqual(fake.calls[0], (["PAGASA Signal No. 2", "Flood alert"], 16, True))
        self.assertEqual(fake.calls[1], (["Earthquake update"], 1, True))


if __name__ == "__main__":
    unittest.main()
