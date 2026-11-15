from __future__ import annotations

import hashlib
import re
from urllib.parse import urldefrag, urlsplit, urlunsplit

from backend.app.rag.text_preprocessing import normalize_text


def normalized_content(text: str) -> str:
    """Return the exact cleaned representation used for hashing."""
    return normalize_text(text)


def content_hash(text: str) -> str:
    return hashlib.sha256(normalized_content(text).encode("utf-8")).hexdigest()


def canonical_source(source: str) -> str:
    value = source.strip()
    parts = urlsplit(value)
    if parts.scheme and parts.netloc:
        value = urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, ""))
    else:
        value = re.sub(r"\\", "/", value)
    return value


def stable_document_id(agency: str, source: str) -> str:
    agency_key = re.sub(r"[^a-z0-9]+", "_", agency.strip().lower()).strip("_") or "unknown"
    digest = hashlib.sha256(f"{agency_key}:{canonical_source(source)}".encode("utf-8")).hexdigest()[:24]
    return f"{agency_key}_{digest}"
