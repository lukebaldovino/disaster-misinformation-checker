"""Download the verified ONNX all-MiniLM-L6-v2 model and tokenizer for runtime inference."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "models" / "all-minilm-l6-v2-onnx"

# Map upstream Hugging Face repo paths -> local target paths inside model_dir.
_ARTIFACT_MAP: dict[str, str] = {
    "onnx/model.onnx": "model.onnx",
    "tokenizer.json": "tokenizer.json",
    "tokenizer_config.json": "tokenizer_config.json",
    "sentence_bert_config.json": "sentence_bert_config.json",
    "special_tokens_map.json": "special_tokens_map.json",
    "vocab.txt": "vocab.txt",
    "1_Pooling/config.json": "1_Pooling/config.json",
}


def download_onnx_model(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    repo_id: str = REPO_ID,
    revision: str = "main",
    force: bool = False,
) -> Path:
    """Download ONNX weights and tokenizer config from Hugging Face Hub."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_file = target_dir / "model.onnx"
    tokenizer_file = target_dir / "tokenizer.json"
    pooling_file = target_dir / "1_Pooling" / "config.json"
    if not force and model_file.is_file() and tokenizer_file.is_file() and pooling_file.is_file():
        if model_file.stat().st_size > 0 and tokenizer_file.stat().st_size > 0:
            print(f"ONNX model already present at {target_dir}; skipping download.")
            return target_dir

    for remote_path, local_rel in _ARTIFACT_MAP.items():
        cached_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_path,
                revision=revision,
                force_download=force,
            )
        )
        dest_path = target_dir / local_rel
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_path, dest_path)

    print(f"Downloaded ONNX model artifacts to {target_dir}")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for model.onnx and tokenizer files",
    )
    parser.add_argument("--revision", default="main", help="Hugging Face git revision/tag")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()
    download_onnx_model(args.output_dir, revision=args.revision, force=args.force)


if __name__ == "__main__":
    main()
