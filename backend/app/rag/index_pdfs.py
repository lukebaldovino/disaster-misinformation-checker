"""Batch-index PDF reports into the configured Pinecone namespace."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from .pdf_ingestion import ReportChunk, extract_pdf_chunks
from .retrieval import index_chunks

ChunkIndexer = Callable[[Sequence[ReportChunk]], int]


def collect_pdf_chunks(
    data_dir: str | Path,
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> tuple[list[ReportChunk], list[Path]]:
    """Extract chunks from every PDF in ``data_dir`` in filename order."""
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {directory}")

    pdf_paths = sorted(directory.glob("*.pdf"), key=lambda path: path.name.lower())
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files were found in {directory}")

    chunks: list[ReportChunk] = []
    for pdf_path in pdf_paths:
        chunks.extend(
            extract_pdf_chunks(
                pdf_path,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return chunks, pdf_paths


def index_pdf_directory(
    data_dir: str | Path,
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
    indexer: ChunkIndexer = index_chunks,
) -> tuple[int, list[Path]]:
    """Extract and index all PDFs without deleting existing Pinecone records."""
    chunks, pdf_paths = collect_pdf_chunks(
        data_dir,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    indexed_count = indexer(chunks) if chunks else 0
    return indexed_count, pdf_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data") / "raw",
        help="Directory containing PDF reports (default: data/raw)",
    )
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    indexed_count, pdf_paths = index_pdf_directory(
        args.data_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(f"Indexed {indexed_count} chunks from {len(pdf_paths)} PDFs.")
    for pdf_path in pdf_paths:
        print(f"- {pdf_path.name}")


if __name__ == "__main__":
    main()
