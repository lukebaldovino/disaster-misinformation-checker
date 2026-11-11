"""Safely reprocess and replace vectors for one source at a time."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .embeddings import DEFAULT_MODEL_NAME, embed_chunks
from .pdf_ingestion import ReportChunk, extract_image_chunks, extract_pdf_chunks
from .retrieval import DEFAULT_INDEX_NAME, DEFAULT_NAMESPACE, PineconeRetriever, chunk_id


def replace_source(
    chunks: Sequence[ReportChunk],
    old_vector_ids: Sequence[str],
    *,
    retriever: PineconeRetriever,
    model_name: str = DEFAULT_MODEL_NAME,
    dry_run: bool = False,
) -> int:
    """Upsert verified replacement vectors and delete only supplied old IDs."""
    if not chunks:
        raise ValueError("replacement source produced no chunks")
    if any((chunk.source_id or chunk.source) != (chunks[0].source_id or chunks[0].source) for chunk in chunks):
        raise ValueError("replacement chunks must belong to one source")
    embeddings = embed_chunks(chunks, model_name=model_name)
    if dry_run:
        return len(chunks)
    return retriever.replace_source_chunks(chunks, embeddings, old_vector_ids)


def reprocess_pdf(
    path: str | Path,
    old_vector_ids: Sequence[str],
    *,
    retriever: PineconeRetriever | None = None,
    chunk_size: int = 1200,
    overlap: int = 200,
    model_name: str = DEFAULT_MODEL_NAME,
    dry_run: bool = False,
) -> int:
    """Reprocess one PDF/image source with explicit old IDs."""
    source = Path(path)
    extractor = extract_pdf_chunks if source.suffix.lower() == ".pdf" else extract_image_chunks
    chunks = extractor(source, chunk_size=chunk_size, overlap=overlap)
    return replace_source(
        chunks,
        old_vector_ids,
        retriever=retriever or PineconeRetriever(
            index_name=DEFAULT_INDEX_NAME,
            namespace=DEFAULT_NAMESPACE,
        ),
        model_name=model_name,
        dry_run=dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--old-vector-id",
        action="append",
        default=[],
        help="Exact legacy vector ID to remove after replacement; repeat as needed",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    count = reprocess_pdf(args.source, args.old_vector_id, dry_run=args.dry_run)
    mode = "Would replace" if args.dry_run else "Replaced"
    print(f"{mode} {count} vectors for {args.source.name}.")


if __name__ == "__main__":
    main()
