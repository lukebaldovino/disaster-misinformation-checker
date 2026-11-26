"""Batch-index PDF reports into the configured Pinecone namespace."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from .pdf_ingestion import ReportChunk, extract_image_chunks, extract_pdf_chunks
from .retrieval import index_chunks
from backend.app.document_management.hashing import stable_document_id
from backend.app.document_management.ingestion_manager import IndexerWriter, IngestionManager
from backend.app.document_management.registry import DocumentRegistry as SQLiteDocumentRegistry
from backend.app.document_management.registry_models import DocumentIdentity

ChunkIndexer = Callable[[Sequence[ReportChunk]], int]
SUPPORTED_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_KNOWN_AGENCIES = {"PAGASA", "PHIVOLCS", "NDRRMC", "OCD", "DOST", "MGB", "DSWD", "DOH", "DILG", "PIA"}


def _resolve_agency(path: Path) -> str:
    for parent in path.parents:
        candidate = parent.name.strip().upper()
        if candidate in _KNOWN_AGENCIES:
            return candidate
    return path.parent.name if path.parent.name else "unknown"


def _infer_temporal_scope(path: Path, *, historical: bool = False) -> str:
    if historical:
        return "historical"
    lowered_parts = {part.lower() for part in path.parts}
    if "guides" in lowered_parts:
        return "evergreen_guide"
    if "tcb" in lowered_parts:
        return "cyclone_bulletin"
    if "public-weather-forecast" in lowered_parts:
        return "daily_forecast"
    return "report"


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
    sqlite_registry: SQLiteDocumentRegistry | None = None,
    temporal_scope: str | None = None,
    historical: bool = False,
    is_test: bool = False,
) -> tuple[int, list[Path]]:
    """Extract and index documents without deleting existing Pinecone records."""
    chunks, document_paths = collect_pdf_chunks(
        data_dir,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    if sqlite_registry is None:
        indexed_count = indexer(chunks) if chunks else 0
    else:
        indexed_count = 0
        writer = IndexerWriter(indexer)
        for path in document_paths:
            document_chunks = [chunk for chunk in chunks if chunk.source == path.name]
            if not document_chunks:
                continue
            agency = _resolve_agency(path)
            resolved_scope = temporal_scope or _infer_temporal_scope(path, historical=historical)
            is_current = False if resolved_scope == "historical" else True
            is_active = not historical and not is_test
            document_chunks = [
                replace(
                    chunk,
                    agency=agency,
                    temporal_scope=resolved_scope,
                    is_current=is_current,
                    is_active=is_active,
                    is_test=is_test,
                )
                for chunk in document_chunks
            ]
            source_key = str(path.resolve())
            identity = DocumentIdentity(
                source_id=stable_document_id(agency, source_key),
                source_url=document_chunks[0].url,
                agency=agency,
                document_type=document_chunks[0].document_type or "report",
                hazard_type=document_chunks[0].hazard_type,
                temporal_scope=resolved_scope,
            )
            result = IngestionManager(sqlite_registry, writer).ingest(
                identity, document_chunks, [[] for _ in document_chunks],
                published_date=document_chunks[0].published_date or document_chunks[0].date,
                valid_until=document_chunks[0].valid_until,
                is_current=is_current,
                is_test=is_test,
            )
            if result.created:
                indexed_count += len(document_chunks)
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
    parser.add_argument("--registry-db", type=Path, help="Enable coordinated SQLite registry ingestion")
    parser.add_argument("--temporal-scope", help="Override inferred temporal scope")
    parser.add_argument("--historical", action="store_true", help="Mark documents as historical (is_current=False)")
    parser.add_argument("--is-test", action="store_true", help="Mark documents as test fixtures")
    args = parser.parse_args()

    if args.registry_db:
        with SQLiteDocumentRegistry(args.registry_db) as registry:
            indexed_count, document_paths = index_pdf_directory(
                args.data_dir, chunk_size=args.chunk_size, overlap=args.overlap,
                sqlite_registry=registry, temporal_scope=args.temporal_scope,
                historical=args.historical, is_test=args.is_test,
            )
    else:
        indexed_count, document_paths = index_pdf_directory(
            args.data_dir, chunk_size=args.chunk_size, overlap=args.overlap,
        )
    print(f"Indexed {indexed_count} chunks from {len(document_paths)} documents.")
    for document_path in document_paths:
        print(f"- {document_path.name}")


if __name__ == "__main__":
    main()
