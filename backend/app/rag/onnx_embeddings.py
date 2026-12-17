"""ONNX Runtime embedding service compatible with sentence-transformers/all-MiniLM-L6-v2."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ONNX_MODEL_DIR = REPOSITORY_ROOT / "models" / "all-minilm-l6-v2-onnx"
DEFAULT_MAX_SEQ_LENGTH = 256
EMBEDDING_DIMENSION = 384


def resolve_onnx_model_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve the local ONNX model directory from argument, env, or default."""
    if model_dir is not None:
        return Path(model_dir)
    env_dir = os.getenv("TAMARAW_ONNX_MODEL_DIR")
    if env_dir and env_dir.strip():
        candidate = Path(env_dir.strip())
        return candidate if candidate.is_absolute() else (REPOSITORY_ROOT / candidate)
    return DEFAULT_ONNX_MODEL_DIR


def is_onnx_model_ready(model_dir: str | Path | None = None) -> bool:
    """Return True when the required ONNX model and tokenizer files exist locally."""
    directory = resolve_onnx_model_dir(model_dir)
    return (directory / "model.onnx").is_file() and (directory / "tokenizer.json").is_file()


def _load_max_seq_length(model_dir: Path) -> int:
    config_path = model_dir / "sentence_bert_config.json"
    if config_path.is_file():
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            max_len = int(payload.get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH))
            if max_len > 0:
                return max_len
        except (ValueError, TypeError, OSError):
            pass
    return DEFAULT_MAX_SEQ_LENGTH


def _load_pooling_mode(model_dir: Path) -> str:
    pooling_path = model_dir / "1_Pooling" / "config.json"
    if not pooling_path.is_file():
        pooling_path = model_dir / "pooling_config.json"
    if pooling_path.is_file():
        try:
            payload = json.loads(pooling_path.read_text(encoding="utf-8"))
            if payload.get("pooling_mode_cls_token"):
                return "cls"
            if payload.get("pooling_mode_max_tokens"):
                return "max"
        except (ValueError, TypeError, OSError):
            pass
    return "mean"


def _intra_op_threads() -> int:
    raw = os.getenv("TAMARAW_ONNX_INTRA_OP_THREADS", "1")
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def mean_pool(token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Apply SentenceTransformer-compatible attention-masked mean pooling."""
    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    summed = np.sum(token_embeddings.astype(np.float32) * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return summed / counts


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows with numerical stability matching PyTorch F.normalize."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, a_min=1e-12, a_max=None)


def _load_configured_tokenizer(tokenizer_path: Path, max_seq_length: int) -> Any:
    """Load ``tokenizer.json`` and configure truncation/padding for tokenizers 0.x or 1.x."""
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tokenizer, "compile"):
        # tokenizers >= 1.0 separates editable Tokenizer config from CompiledTokenizer execution.
        compiled = tokenizer.compile()
        pad_id = compiled.token_to_id("[PAD]")
        tokenizer.truncation = tokenizers.Truncation(max_length=max_seq_length)
        tokenizer.padding = tokenizers.Padding(
            pad_id=pad_id if pad_id is not None else 0,
            pad_token="[PAD]",
        )
        return tokenizer.compile()

    pad_id = tokenizer.token_to_id("[PAD]")
    tokenizer.enable_truncation(max_length=max_seq_length)
    tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="[PAD]")
    return tokenizer


class OnnxEmbeddingModel:
    """Singleton-friendly ONNX Runtime encoder for all-MiniLM-L6-v2."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = resolve_onnx_model_dir(model_dir)
        model_path = self.model_dir / "model.onnx"
        tokenizer_path = self.model_dir / "tokenizer.json"
        if not model_path.is_file() or not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"ONNX model files not found in {self.model_dir}. "
                "Run `python scripts/download_onnx_model.py` first."
            )

        self.max_seq_length = _load_max_seq_length(self.model_dir)
        self.pooling_mode = _load_pooling_mode(self.model_dir)

        self.tokenizer = _load_configured_tokenizer(tokenizer_path, self.max_seq_length)

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = _intra_op_threads()
        session_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = frozenset(inp.name for inp in self.session.get_inputs())
        self.output_names = [out.name for out in self.session.get_outputs()]

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        """Encode texts into a float32 numpy array of shape ``(len(texts), 384)``."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if not texts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

        batches: list[np.ndarray] = []
        text_list = list(texts)
        for start in range(0, len(text_list), batch_size):
            batch_texts = text_list[start : start + batch_size]
            encoded = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
            attention_mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)

            feeds: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.asarray(
                    [item.type_ids for item in encoded],
                    dtype=np.int64,
                )

            outputs = self.session.run(None, feeds)
            pooled = self._pool_outputs(outputs, attention_mask)
            if normalize_embeddings:
                pooled = l2_normalize(pooled)
            batches.append(pooled.astype(np.float32, copy=False))

        return np.vstack(batches) if len(batches) > 1 else batches[0]

    def _pool_outputs(self, outputs: list[Any], attention_mask: np.ndarray) -> np.ndarray:
        if "sentence_embedding" in self.output_names:
            idx = self.output_names.index("sentence_embedding")
            tensor = np.asarray(outputs[idx], dtype=np.float32)
            if tensor.ndim == 2:
                return tensor

        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        if token_embeddings.ndim == 2:
            return token_embeddings
        if self.pooling_mode == "cls":
            return token_embeddings[:, 0, :]
        if self.pooling_mode == "max":
            mask = np.expand_dims(attention_mask, axis=-1) == 0
            masked = np.where(mask, -1e9, token_embeddings)
            return np.max(masked, axis=1)
        return mean_pool(token_embeddings, attention_mask)


@lru_cache(maxsize=2)
def get_onnx_embedding_model(model_dir: str | None = None) -> OnnxEmbeddingModel:
    """Load and cache the singleton ONNX Runtime embedding model."""
    return OnnxEmbeddingModel(model_dir=model_dir)
