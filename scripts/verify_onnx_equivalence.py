"""Verify numerical equivalence between SentenceTransformer and ONNX Runtime all-MiniLM-L6-v2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.rag.embeddings import DEFAULT_MODEL_NAME, get_embedding_model
from backend.app.rag.onnx_embeddings import DEFAULT_ONNX_MODEL_DIR, OnnxEmbeddingModel

SAMPLE_TEXTS = [
    "Flood warning in Batangas",
    "PAGASA Tropical Cyclone Wind Signal No. 3 over Metro Manila and Cavite",
    "Taal Volcano Alert Level 1 advisory issued by PHIVOLCS",
    "Is there a 7.2 magnitude earthquake predicted tomorrow along the West Valley Fault?",
    "May bagyo ba ngayon sa Bicol region at Albay?",
    "Walang pasok sa Quezon City bukas dahil sa habagat at pagbaha",
    "PHIVOLCS tsunami advisory for Davao Oriental coastal communities",
    "MGB landslide susceptibility warning after three days of heavy monsoon rain",
    "Can earthquakes be accurately predicted days in advance?",
    "PAGASA Daily Weather Forecast valid for 24 hours beginning 4:00 PM today.",
    "Lahar flow warning around Mayon Volcano river channels during intense rainfall.",
    "Angat Dam spilling operations and water level update as of 6:00 AM.",
    " ".join(["Tropical Cyclone Bulletin issued by PAGASA for northern Luzon."] * 25),
    "Short alert",
    "Mayon Volcano Bulletin: Alert Level 2 (Moderate Unrest) remains in effect.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_ONNX_MODEL_DIR)
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--max-abs-diff", type=float, default=1e-4)
    args = parser.parse_args()

    st_model = get_embedding_model(DEFAULT_MODEL_NAME)
    onnx_model = OnnxEmbeddingModel(model_dir=args.model_dir)

    st_vecs = np.asarray(
        st_model.encode(
            SAMPLE_TEXTS,
            batch_size=8,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    onnx_vecs = onnx_model.encode(SAMPLE_TEXTS, batch_size=8, normalize_embeddings=True)

    if st_vecs.shape != onnx_vecs.shape:
        raise RuntimeError(f"Shape mismatch: {st_vecs.shape} vs {onnx_vecs.shape}")
    if st_vecs.shape[1] != 384:
        raise RuntimeError(f"Unexpected embedding dimension: {st_vecs.shape[1]}")

    st_norms = np.linalg.norm(st_vecs, axis=1)
    onnx_norms = np.linalg.norm(onnx_vecs, axis=1)
    cosines = np.sum(st_vecs * onnx_vecs, axis=1)
    max_diffs = np.max(np.abs(st_vecs - onnx_vecs), axis=1)

    min_cosine_seen = float(np.min(cosines))
    worst_abs_diff = float(np.max(max_diffs))
    max_norm_err = float(np.max(np.abs(onnx_norms - 1.0)))

    print(f"Samples tested: {len(SAMPLE_TEXTS)}")
    print(f"Embedding shape: {onnx_vecs.shape}")
    print(f"Min cosine similarity: {min_cosine_seen:.8f}")
    print(f"Max element-wise abs diff: {worst_abs_diff:.8e}")
    print(f"Max L2 norm deviation from 1.0: {max_norm_err:.8e}")
    print(f"Sample ST norms range: [{float(np.min(st_norms)):.6f}, {float(np.max(st_norms)):.6f}]")

    if min_cosine_seen < args.min_cosine:
        raise RuntimeError(
            f"Cosine similarity {min_cosine_seen:.8f} fell below {args.min_cosine}"
        )
    if worst_abs_diff > args.max_abs_diff:
        raise RuntimeError(
            f"Max element-wise diff {worst_abs_diff:.8e} exceeded {args.max_abs_diff}"
        )
    if max_norm_err > 1e-5:
        raise RuntimeError(f"L2 normalization error {max_norm_err:.8e} exceeded 1e-5")

    print("ONNX embedding equivalence verification PASSED.")


if __name__ == "__main__":
    main()
