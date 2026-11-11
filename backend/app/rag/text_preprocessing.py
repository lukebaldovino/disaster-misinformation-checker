"""Deterministic, format-aware preprocessing for indexed evidence text."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


PIPELINE_VERSION = "2026-11-11"
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PAGE_NUMBER = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)


class SourceType(StrEnum):
    PDF = "pdf"
    OCR = "ocr"
    HTML = "html"


class PreprocessingError(ValueError):
    """Raised when extracted content has no usable text after cleaning."""


@dataclass(frozen=True)
class ExtractedPage:
    text: str
    page: int
    source_type: SourceType
    top_lines: tuple[str, ...] = ()
    bottom_lines: tuple[str, ...] = ()


def normalize_text(text: str) -> str:
    """Normalize text without removing factual content or paragraph breaks."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"(?<!\n)-\n(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().casefold()


def clean_pdf_pages(pages: Sequence[ExtractedPage]) -> list[str]:
    """Remove only repeated page-edge boilerplate from PDF page text."""
    if not pages:
        return []

    edge_lines: list[str] = []
    for page_index, page in enumerate(pages):
        page_lines = normalize_text(page.text).splitlines()
        top_lines = page.top_lines or tuple(page_lines[:2])
        bottom_lines = page.bottom_lines or tuple(page_lines[-2:])
        edge_lines.extend(
            set(
            _line_key(line)
            for line in (*top_lines, *bottom_lines)
            if line.strip() and not _PAGE_NUMBER.fullmatch(line.strip())
            )
        )
    repeated = {
        line
        for line, count in Counter(edge_lines).items()
        if count >= 2 and len(line) >= 3
    }

    cleaned: list[str] = []
    for page_index, page in enumerate(pages):
        lines = normalize_text(page.text).splitlines()
        result: list[str] = []
        top_lines = page.top_lines or tuple(lines[:2])
        bottom_lines = page.bottom_lines or tuple(lines[-2:])
        top = {_line_key(line) for line in top_lines}
        bottom = {_line_key(line) for line in bottom_lines}
        edge = top | bottom
        for line in lines:
            key = _line_key(line)
            if key in repeated and key in edge and page_index > 0:
                continue
            if _PAGE_NUMBER.fullmatch(line.strip()) and (key in edge or len(pages) > 1):
                continue
            result.append(line)
        cleaned.append(normalize_text("\n".join(result)))
    return cleaned


def clean_ocr_text(text: str) -> str:
    """Apply conservative OCR cleanup while preserving uncertain characters."""
    cleaned = normalize_text(text)
    cleaned = re.sub(r"(?m)^[|]{2,}$", "", cleaned)
    cleaned = re.sub(r"(?m)^[._-]{4,}$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = normalize_text(cleaned)
    if len(re.sub(r"\W", "", cleaned, flags=re.UNICODE)) < 3:
        raise PreprocessingError("No usable OCR text remains after preprocessing")
    return cleaned


def clean_html_text(text: str) -> str:
    """Normalize already-selected HTML article/advisory text."""
    cleaned = normalize_text(text)
    if len(re.sub(r"\W", "", cleaned, flags=re.UNICODE)) < 3:
        raise PreprocessingError("No usable HTML text remains after preprocessing")
    return cleaned


def preprocess_text(text: str, source_type: SourceType) -> str:
    """Run the mandatory source-specific and general text preprocessing path."""
    if source_type is SourceType.OCR:
        return clean_ocr_text(text)
    if source_type is SourceType.HTML:
        return clean_html_text(text)
    cleaned = normalize_text(text)
    if not cleaned:
        raise PreprocessingError("No usable text remains after preprocessing")
    return cleaned
