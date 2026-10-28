"""Batch-index PDF reports into the configured Pinecone namespace."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from .pdf_ingestion import ReportChunk, extract_image_chunks, extract_pdf_chunks
from .retrieval import index_chunks

ChunkIndexer = Callable[[Sequence[ReportChunk]], int]
SUPPORTED_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def collect_pdf_chunks(
    data_dir: str | Path,
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> tuple[list[ReportChunk], list[Path]]:
    """Extract chunks from supported documents in ``data_dir`` in filename order."""
    directory = Path(data_dir)
    if directory.is_file():
        document_paths = [directory] if directory.suffix.lower() in SUPPORTED_SUFFIXES else []
    elif directory.is_dir():
        document_paths = sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            ),
            key=lambda path: path.name.lower(),
        )
    else:
        raise FileNotFoundError(f"Document path does not exist: {directory}")

    if not document_paths:
        raise FileNotFoundError(
            f"No supported PDF or image document was found at {directory}"
        )

    chunks: list[ReportChunk] = []
    for document_path in document_paths:
        extractor = (
            extract_pdf_chunks
            if document_path.suffix.lower() == ".pdf"
            else extract_image_chunks
        )
        chunks.extend(
            extractor(
                document_path,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return chunks, document_paths


def index_pdf_directory(
    data_dir: str | Path,
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
    indexer: ChunkIndexer = index_chunks,
) -> tuple[int, list[Path]]:
    """Extract and index documents without deleting existing Pinecone records."""
    chunks, document_paths = collect_pdf_chunks(
        data_dir,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    indexed_count = indexer(chunks) if chunks else 0
    return indexed_count, document_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data") / "raw",
        help="Directory or one PDF/image report (default: data/raw)",
    )
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    indexed_count, document_paths = index_pdf_directory(
        args.data_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(f"Indexed {indexed_count} chunks from {len(document_paths)} documents.")
    for document_path in document_paths:
        print(f"- {document_path.name}")


if __name__ == "__main__":
    main()
