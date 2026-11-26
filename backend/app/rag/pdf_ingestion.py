"""Extract disaster-report documents and split them into retrieval-friendly chunks."""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytesseract
from PIL import Image
from pypdf import PdfReader

try:
    from services.temporal import MANILA_TZ, parse_date_to_manila, to_epoch_seconds
except ImportError:
    from backend.app.services.temporal import MANILA_TZ, parse_date_to_manila, to_epoch_seconds

from .text_preprocessing import (
    PIPELINE_VERSION,
    ExtractedPage,
    SourceType,
    clean_pdf_pages,
    clean_ocr_text,
    normalize_text,
)

_ISSUED_DATE_PATTERN = re.compile(
    r"Issued at (?:(?P<time>\d{1,2}:\d{2}\s*(?:AM|PM)),?\s*)?(?P<date>\d{1,2} [A-Za-z]+ \d{4})",
    re.IGNORECASE,
)
_VALID_FORECAST_PATTERN = re.compile(
    r"Valid (?:from|for)\b[^\n]*?(?:until|to)\s+(?P<until>[^\n.;]+)",
    re.IGNORECASE,
)
_URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_MIN_NATIVE_TEXT_LENGTH = 20


@dataclass(frozen=True)
class ReportChunk:
    """A text chunk with enough provenance to cite its source during retrieval."""

    text: str
    source: str
    page: int
    chunk_index: int
    title: str | None = None
    date: str | None = None
    url: str | None = None
    extraction_method: str = "text"
    document_id: str | None = None
    agency: str | None = None
    hazard_type: str | None = None
    document_type: str | None = None
    published_date: str | None = None
    retrieved_at: str | None = None
    content_hash: str | None = None
    is_current: bool | None = None
    volcano_name: str | None = None
    alert_level: str | None = None
    magnitude: str | None = None
    earthquake_location: str | None = None
    depth_km: float | None = None
    advisory_status: str | None = None
    source_id: str | None = None
    pipeline_version: str = PIPELINE_VERSION
    text_cleaned: bool = True
    bulletin_id: str | None = None
    bulletin_date: str | None = None
    language: str | None = None
    source_type: str | None = None
    issued_at: str | None = None
    published_ts: int | None = None
    valid_until: str | None = None
    valid_until_ts: int | None = None
    temporal_scope: str | None = None
    is_active: bool = True
    is_test: bool = False


class DocumentIngestionError(RuntimeError):
    """Raised when a source cannot be converted into usable indexed text."""


def _document_metadata(text: str, pdf_metadata: Any) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = " - ".join(lines[:2]) if len(lines) >= 2 else (lines[0] if lines else None)

    issued_match = _ISSUED_DATE_PATTERN.search(text)
    date = issued_match.group("date") if issued_match else None
    issued_time = issued_match.group("time") if issued_match else None

    url_match = _URL_PATTERN.search(text)
    url = url_match.group(0).rstrip(".,);]") if url_match else None

    if date is None and pdf_metadata is not None:
        creation_date = pdf_metadata.get("/CreationDate")
        if isinstance(creation_date, str):
            metadata_date = re.match(r"D:(\d{4})(\d{2})(\d{2})", creation_date)
            if metadata_date:
                date = "-".join(metadata_date.groups())

    issued_dt = parse_date_to_manila(date)
    if issued_dt is not None and issued_time:
        try:
            parsed_time = datetime.strptime(" ".join(issued_time.upper().split()), "%I:%M %p")
            issued_dt = issued_dt.replace(hour=parsed_time.hour, minute=parsed_time.minute)
        except ValueError:
            pass

    issued_at = issued_dt.isoformat() if issued_dt is not None else None
    published_date = issued_dt.date().isoformat() if issued_dt is not None else None
    published_ts = to_epoch_seconds(issued_dt)

    valid_until: str | None = None
    valid_until_ts: int | None = None
    if issued_dt is not None and title and "TROPICAL CYCLONE BULLETIN" in title.upper():
        valid_dt = issued_dt + timedelta(hours=12)
        valid_until = valid_dt.isoformat()
        valid_until_ts = int(valid_dt.timestamp())
    elif issued_dt is not None and _VALID_FORECAST_PATTERN.search(text):
        valid_dt = issued_dt + timedelta(hours=24)
        valid_until = valid_dt.isoformat()
        valid_until_ts = int(valid_dt.timestamp())

    return {
        "title": title,
        "date": date,
        "url": url,
        "issued_at": issued_at,
        "published_date": published_date,
        "published_ts": published_ts,
        "valid_until": valid_until,
        "valid_until_ts": valid_until_ts,
    }


def _normalize_text(text: str) -> str:
    """Backward-compatible alias for the shared normalizer."""
    return normalize_text(text)


def _split_long_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    words = paragraph.split()
    parts: list[str] = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > chunk_size:
            parts.append(current)
            current = word
        else:
            current = candidate

    if current:
        parts.append(current)
    return parts


def _paragraphs(text: str, chunk_size: int) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    result: list[str] = []
    for paragraph in paragraphs:
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        result.extend(_split_long_paragraph(paragraph, chunk_size))
    return result


def _chunk_page(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""

    for paragraph in _paragraphs(text, chunk_size):
        candidate = f"{current}\n\n{paragraph}".strip()
        if current and len(candidate) > chunk_size:
            chunks.append(current)
            available_overlap = max(0, chunk_size - len(paragraph) - 2)
            overlap_length = min(overlap, available_overlap)
            overlap_text = current[-overlap_length:].lstrip() if overlap_length else ""
            current = f"{overlap_text}\n\n{paragraph}".strip()
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


def _ocr_image(image: Image.Image, source: Path, page: int) -> str:
    try:
        configured_tesseract = os.environ.get("TESSERACT_CMD")
        if configured_tesseract:
            pytesseract.pytesseract.tesseract_cmd = configured_tesseract
        return clean_ocr_text(pytesseract.image_to_string(image))
    except Exception as exc:
        raise DocumentIngestionError(
            f"OCR failed for {source.name}, page {page}: {exc}"
        ) from exc


def _chunks_from_pages(
    pages: list[tuple[str, int, str]],
    *,
    source: Path,
    metadata_source: Any,
    chunk_size: int,
    overlap: int,
) -> list[ReportChunk]:
    metadata_text = next((text for text, _, _ in pages if text), "")
    metadata = _document_metadata(metadata_text, metadata_source)
    chunks: list[ReportChunk] = []
    for text, page_number, extraction_method in pages:
        for page_chunk in _chunk_page(text, chunk_size, overlap):
            chunks.append(
                ReportChunk(
                    text=page_chunk,
                    source=source.name,
                    page=page_number,
                    chunk_index=len(chunks),
                    title=metadata["title"],
                    date=metadata["date"],
                    url=metadata["url"],
                    extraction_method=extraction_method,
                    published_date=metadata["published_date"],
                    issued_at=metadata["issued_at"],
                    published_ts=metadata["published_ts"],
                    valid_until=metadata["valid_until"],
                    valid_until_ts=metadata["valid_until_ts"],
                    source_id=source.name,
                )
            )
    if not chunks:
        raise DocumentIngestionError(
            f"No usable text was extracted from {source.name}"
        )
    return chunks


def extract_pdf_chunks(
    pdf_path: str | Path,
    *,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[ReportChunk]:
    """Extract text from a PDF and return page-aware chunks for RAG.

    ``chunk_size`` and ``overlap`` are measured in characters. Text is kept
    within its source page so page numbers remain reliable for citations.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages: list[tuple[str, int, str]] = []
    try:
        document = fitz.open(path)
        try:
            for page_number, page in enumerate(reader.pages, start=1):
                text = normalize_text(page.extract_text() or "")
                extraction_method = "text"
                if len(text) < _MIN_NATIVE_TEXT_LENGTH:
                    rendered = document[page_number - 1].get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False,
                    )
                    image = Image.frombytes(
                        "RGB",
                        [rendered.width, rendered.height],
                        rendered.samples,
                    )
                    text = _ocr_image(image, path, page_number)
                    extraction_method = "ocr"
                pages.append((text, page_number, extraction_method))
        finally:
            document.close()
    except DocumentIngestionError:
        raise
    except Exception as exc:
        raise DocumentIngestionError(
            f"Could not read or OCR {path.name}: {exc}"
        ) from exc

    cleaned_texts = clean_pdf_pages(
        [
            ExtractedPage(
                text=text,
                page=page_number,
                source_type=SourceType.OCR if extraction_method == "ocr" else SourceType.PDF,
            )
            for text, page_number, extraction_method in pages
        ]
    )
    return _chunks_from_pages(
        list(zip(cleaned_texts, [page for _, page, _ in pages], [method for _, _, method in pages])),
        source=path,
        metadata_source=reader.metadata,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def extract_image_chunks(
    image_path: str | Path,
    *,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[ReportChunk]:
    """OCR a standalone image and return page-compatible chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    path = Path(image_path)
    try:
        with Image.open(path) as image:
            text = _ocr_image(image.convert("RGB"), path, 1)
    except DocumentIngestionError:
        raise
    except Exception as exc:
        raise DocumentIngestionError(
            f"Could not read image {path.name}: {exc}"
        ) from exc

    return _chunks_from_pages(
        [(clean_ocr_text(text), 1, "ocr")],
        source=path,
        metadata_source=None,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to the disaster report PDF")
    parser.add_argument("-o", "--output", type=Path, help="Write chunks as JSON")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    chunks = extract_pdf_chunks(
        args.pdf,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    payload = [asdict(chunk) for chunk in chunks]
    rendered = json.dumps(payload, indent=2, ensure_ascii=True)

    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()