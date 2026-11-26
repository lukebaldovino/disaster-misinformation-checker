"""Retrieve and extract authoritative HTML advisories for the RAG index."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
import certifi
import trafilatura
from bs4 import BeautifulSoup

try:
    from services.temporal import to_epoch_seconds
except ImportError:
    from backend.app.services.temporal import to_epoch_seconds

from .pdf_ingestion import ReportChunk, _chunk_page
from .text_preprocessing import PIPELINE_VERSION, clean_html_text

DEFAULT_TIMEOUT = 20
USER_AGENT = "TamaRaw/0.1 (+https://github.com/lukebaldovino/disaster-misinformation-checker)"


def _tls_verification() -> str | bool:
    """Resolve the CA bundle while keeping certificate verification enabled."""
    if os.environ.get("TAMARAW_INSECURE_TLS") == "1":
        return False
    return os.environ.get("TAMARAW_CA_BUNDLE") or certifi.where()


class HTMLIngestionError(RuntimeError):
    """Raised when an HTML page cannot be safely converted into evidence."""


@dataclass(frozen=True)
class HTMLDocument:
    """Normalized HTML document and metadata shared by all generated chunks."""

    text: str
    source_url: str
    title: str | None
    agency: str | None
    hazard_type: str | None
    document_type: str | None
    published_date: str | None
    content_hash: str
    document_id: str
    retrieved_at: str
    is_current: bool | None = None
    volcano_name: str | None = None
    alert_level: str | None = None
    magnitude: str | None = None
    earthquake_location: str | None = None
    depth_km: float | None = None
    advisory_status: str | None = None
    pipeline_version: str = PIPELINE_VERSION
    text_cleaned: bool = True
    published_ts: int | None = None
    valid_until: str | None = None
    valid_until_ts: int | None = None
    temporal_scope: str | None = None


def canonicalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("url must be an absolute HTTP or HTTPS URL")
    clean = parsed._replace(fragment="")
    return urldefrag(clean.geturl())[0]


def _robots_allowed(
    url: str,
    *,
    timeout: float,
    user_agent: str,
    verify: str | bool | None = None,
) -> bool:
    parsed = urlparse(url)
    robots_url = urljoin(f"{parsed.scheme}://{parsed.netloc}", "/robots.txt")
    parser = RobotFileParser()
    parser.set_url(robots_url)
    try:
        response = requests.get(
            robots_url,
            headers={"User-Agent": user_agent},
            timeout=timeout,
            allow_redirects=True,
            verify=_tls_verification() if verify is None else verify,
        )
    except requests.RequestException as exc:
        raise HTMLIngestionError(f"Could not inspect robots.txt for {url}: {exc}") from exc
    if response.status_code == 404:
        return True
    if not response.ok:
        raise HTMLIngestionError(
            f"Could not inspect robots.txt for {url}: HTTP {response.status_code}"
        )
    parser.parse(response.text.splitlines())
    return parser.can_fetch(user_agent, url)


def fetch_html(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    user_agent: str = USER_AGENT,
    check_robots: bool = True,
    verify: str | bool | None = None,
) -> tuple[str, str]:
    """Fetch one HTML page and return its body and final URL."""
    canonical_url = canonicalize_url(url)
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")
    if check_robots and not _robots_allowed(
        canonical_url,
        timeout=timeout,
        user_agent=user_agent,
        verify=verify,
    ):
        raise HTMLIngestionError(f"robots.txt disallows ingestion of {canonical_url}")
    try:
        response = requests.get(
            canonical_url,
            headers={"Accept": "text/html,application/xhtml+xml", "User-Agent": user_agent},
            timeout=timeout,
            allow_redirects=True,
            verify=_tls_verification() if verify is None else verify,
        )
        response.raise_for_status()
    except requests.Timeout as exc:
        raise HTMLIngestionError(f"Timed out retrieving {canonical_url}") from exc
    except requests.HTTPError as exc:
        raise HTMLIngestionError(
            f"HTTP error retrieving {canonical_url}: {response.status_code}"
        ) from exc
    except requests.RequestException as exc:
        raise HTMLIngestionError(f"Network error retrieving {canonical_url}: {exc}") from exc
    content_type = response.headers.get("Content-Type", "").lower()
    if "html" not in content_type:
        raise HTMLIngestionError(
            f"Unsupported content type for {canonical_url}: {content_type or 'unknown'}"
        )
    if not response.text.strip():
        raise HTMLIngestionError(f"Empty HTML response from {canonical_url}")
    return response.text, canonicalize_url(response.url)


def _visible_text(soup: BeautifulSoup) -> str:
    for element in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
        element.decompose()
    candidates = soup.select("main, article, [role='main'], .article, .content, .entry-content")
    container = max(candidates, key=lambda item: len(item.get_text(" ", strip=True)), default=soup.body)
    if container is None:
        raise HTMLIngestionError("HTML page has no body content")
    for element in container.select(".advertisement, .ads, .sidebar, .share, .breadcrumb"):
        element.decompose()
    parts: list[str] = []
    for element in container.find_all(
        ["h1", "h2", "h3", "h4", "p", "li", "dt", "dd", "tr"]
    ):
        value = " ".join(element.get_text(" ", strip=True).split())
        if value and (not parts or value != parts[-1]):
            parts.append(value)
    selected_text = "\n\n".join(parts)
    text = clean_html_text(selected_text) if selected_text else ""
    if len(text) < 40:
        fallback = trafilatura.extract(str(soup), include_links=True, include_tables=True)
        text = clean_html_text(fallback or "") if fallback else ""
    if len(text) < 40:
        raise HTMLIngestionError("Could not identify reliable main advisory content")
    return text


def _first_match(pattern: str, text: str, flags: int = re.IGNORECASE) -> str | None:
    match = re.search(pattern, text, flags)
    return match.group(1).strip() if match else None


def _specialized_metadata(text: str, title: str | None) -> dict[str, object | None]:
    combined = f"{title or ''}\n{text}"
    lowered = combined.lower()
    hazard = (
        "tsunami" if "tsunami" in lowered else
        "volcano" if any(word in lowered for word in ("volcanic", "alert level", "volcano")) else
        "earthquake" if any(word in lowered for word in ("earthquake", "epicenter", "magnitude")) else
        None
    )
    depth = _first_match(r"(?:depth|深)\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*km", combined)
    return {
        "hazard_type": hazard,
        "volcano_name": _first_match(
            r"(?:volcano|bulkan)\s*[:\-]\s*([A-Za-z][A-Za-z -]+?)(?:[.;\n]|$)",
            combined,
        ),
        "alert_level": _first_match(
            r"alert\s+level\s*[:\-]?\s*([A-Za-z0-9 -]+?)(?:[.;\n]|$)",
            combined,
        ),
        "magnitude": _first_match(r"(?:magnitude|mag\.?)\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)", combined),
        "earthquake_location": _first_match(r"(?:epicenter|location)\s*[:\-]\s*([^\n]+)", combined),
        "depth_km": float(depth) if depth else None,
        "advisory_status": (
            "cancelled" if re.search(r"\b(cancelled|terminated)\b", lowered) else
            "update" if re.search(r"\b(update|advisory\s+\d+|bulletin\s+\d+)\b", lowered) else
            "initial" if re.search(r"\b(initial|first)\b", lowered) else
            None
        ),
    }


def extract_html_document(
    html: str,
    source_url: str,
    *,
    agency: str | None = None,
    hazard_type: str | None = None,
    document_type: str = "advisory",
    retrieved_at: str | None = None,
) -> HTMLDocument:
    """Extract a validated document from an HTML string."""
    if not html.strip():
        raise HTMLIngestionError("HTML body must not be empty")
    canonical_url = canonicalize_url(source_url)
    soup = BeautifulSoup(html, "html.parser")
    title = (
        (soup.find("meta", attrs={"property": "og:title"}) or {}).get("content")
        if soup.find("meta", attrs={"property": "og:title"})
        else None
    ) or (soup.title.get_text(" ", strip=True) if soup.title else None)
    text = _visible_text(soup)
    published_date = _first_match(
        r"(?:published|issued|posted|date)\s*(?:on|at|:)?\s*"
        r"([0-9]{1,2}\s+[A-Za-z]+\s+[0-9]{4}(?:[^,\n]*\d{1,2}:\d{2})?)",
        text,
    )
    specialized = _specialized_metadata(text, title)
    resolved_hazard = hazard_type or specialized["hazard_type"]
    specialized["hazard_type"] = resolved_hazard
    status = specialized["advisory_status"]
    is_current = False if status == "cancelled" else True if status in {"initial", "update"} else None
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document_id = hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:24]
    return HTMLDocument(
        text=text,
        source_url=canonical_url,
        title=title.strip() if title else None,
        agency=agency,
        document_type=document_type,
        published_date=published_date,
        content_hash=content_hash,
        document_id=document_id,
        retrieved_at=retrieved_at or datetime.now(UTC).isoformat(),
        is_current=is_current,
        published_ts=to_epoch_seconds(published_date),
        pipeline_version=PIPELINE_VERSION,
        text_cleaned=True,
        **specialized,
    )


def extract_url_document(url: str, **kwargs: object) -> HTMLDocument:
    """Fetch and extract one URL."""
    html, final_url = fetch_html(
        url,
        **{
            key: value
            for key, value in kwargs.items()
            if key in {"timeout", "user_agent", "check_robots", "verify"}
        },
    )
    extraction_kwargs = {key: value for key, value in kwargs.items() if key in {"agency", "hazard_type", "document_type", "retrieved_at"}}
    return extract_html_document(html, final_url, **extraction_kwargs)


def document_chunks(document: HTMLDocument, *, chunk_size: int = 1200, overlap: int = 200) -> list[ReportChunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be greater than zero and overlap must be smaller than chunk_size")
    chunks = _chunk_page(document.text, chunk_size, overlap)
    if not chunks:
        raise HTMLIngestionError(f"No usable text was extracted from {document.source_url}")
    return [
        ReportChunk(
            text=text,
            source=document.source_url,
            page=None,
            chunk_index=index,
            title=document.title,
            date=document.published_date,
            url=document.source_url,
            extraction_method="html",
            document_id=document.document_id,
            agency=document.agency,
            hazard_type=document.hazard_type,
            document_type=document.document_type,
            published_date=document.published_date,
            retrieved_at=document.retrieved_at,
            content_hash=document.content_hash,
            is_current=document.is_current,
            volcano_name=document.volcano_name,
            alert_level=document.alert_level,
            magnitude=document.magnitude,
            earthquake_location=document.earthquake_location,
            depth_km=document.depth_km,
            advisory_status=document.advisory_status,
            source_id=document.document_id,
            pipeline_version=document.pipeline_version,
            text_cleaned=document.text_cleaned,
            published_ts=document.published_ts,
            valid_until=document.valid_until,
            valid_until_ts=document.valid_until_ts,
            temporal_scope=document.temporal_scope,
        )
        for index, text in enumerate(chunks)
    ]
