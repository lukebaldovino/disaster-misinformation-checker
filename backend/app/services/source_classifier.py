"""Source URL canonicalization, domain classification, and deduplication."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from models.claims import EvidenceItem, RetrievalOrigin, SourceCategory
from services.temporal import FreshnessStatus, classify_evidence_freshness

_TRACKING_QUERY_PARAMS = {
    "fbclid",
    "gclid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "ref",
    "si",
}

_OFFICIAL_AGENCY_DOMAINS: dict[str, tuple[str, str]] = {
    "pagasa.dost.gov.ph": ("PAGASA", "Official weather advisory"),
    "phivolcs.dost.gov.ph": ("PHIVOLCS", "Official volcano & earthquake bulletin"),
    "ndrrmc.gov.ph": ("NDRRMC", "Official bulletin"),
    "ocd.gov.ph": ("OCD", "Official civil defense advisory"),
    "dost.gov.ph": ("DOST", "Official science & hazard advisory"),
    "mgb.gov.ph": ("MGB", "Official geological advisory"),
    "dswd.gov.ph": ("DSWD", "Official relief & welfare advisory"),
    "doh.gov.ph": ("DOH", "Official health advisory"),
    "dilg.gov.ph": ("DILG", "Official government advisory"),
    "pia.gov.ph": ("PIA", "Official government information"),
    "pna.gov.ph": ("Philippine News Agency", "Official news agency"),
    "deped.gov.ph": ("DepEd", "Official education advisory"),
    "officialgazette.gov.ph": ("Official Gazette", "Official government publication"),
}

_TRUSTED_INGESTION_AGENCIES: dict[str, tuple[str, str]] = {
    "PAGASA": ("PAGASA", "Official weather advisory"),
    "PHIVOLCS": ("PHIVOLCS", "Official volcano & earthquake bulletin"),
    "NDRRMC": ("NDRRMC", "Official bulletin"),
    "OCD": ("OCD", "Official civil defense advisory"),
    "DOST": ("DOST", "Official science & hazard advisory"),
    "MGB": ("MGB", "Official geological advisory"),
    "DSWD": ("DSWD", "Official relief & welfare advisory"),
    "DOH": ("DOH", "Official health advisory"),
    "DILG": ("DILG", "Official government advisory"),
    "PIA": ("PIA", "Official government information"),
}

_SOCIAL_MEDIA_DOMAINS: dict[str, str] = {
    "facebook.com": "Facebook",
    "fb.com": "Facebook",
    "fb.watch": "Facebook",
    "x.com": "X",
    "twitter.com": "X",
    "t.co": "X",
    "tiktok.com": "TikTok",
    "instagram.com": "Instagram",
    "youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "reddit.com": "Reddit",
    "threads.net": "Threads",
}

_NEWS_DOMAINS: dict[str, str] = {
    "rappler.com": "Rappler",
    "inquirer.net": "Philippine Daily Inquirer",
    "philstar.com": "Philstar",
    "abs-cbn.com": "ABS-CBN News",
    "gmanetwork.com": "GMA News",
    "manilatimes.net": "The Manila Times",
    "mb.com.ph": "Manila Bulletin",
    "bworldonline.com": "BusinessWorld",
    "tribune.net.ph": "Daily Tribune",
    "sunstar.com.ph": "SunStar",
    "businessmirror.com.ph": "BusinessMirror",
    "interaksyon.com": "Interaksyon",
    "cnnphilippines.com": "CNN Philippines",
    "news5.com.ph": "News5",
    "tv5.com.ph": "TV5",
    "reuters.com": "Reuters",
    "apnews.com": "AP News",
    "bbc.com": "BBC News",
    "bbc.co.uk": "BBC News",
}

_MAX_COMBINED_TEXT_CHARS = 2500
_MAX_MERGED_SOURCES = 8
_MAX_TITLE_CHARS = 240
_MAX_NAME_CHARS = 120
_MAX_URL_CHARS = 500
_MAX_META_FIELD_CHARS = 64

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BOUNDARY_TAG_RE = re.compile(
    r"</?\s*(?:untrusted_claim|untrusted_evidence|system|instruction|prompt)\b[^>]*>",
    re.IGNORECASE,
)


def sanitize_untrusted_text(value: str, *, max_chars: int, collapse_whitespace: bool = False) -> str:
    """Strip control chars, neutralize prompt delimiter tags, and bound length."""
    cleaned = _CONTROL_CHAR_RE.sub("", value)
    cleaned = _BOUNDARY_TAG_RE.sub("[redacted-tag]", cleaned)
    if collapse_whitespace:
        cleaned = " ".join(cleaned.split())
    cleaned = cleaned.strip()
    if len(cleaned) > max_chars:
        if max_chars <= 3:
            return cleaned[:max_chars]
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


@dataclass(frozen=True)
class SourceClassification:
    """Normalized classification metadata for a citation."""

    source_name: str
    domain: str | None
    source_type: SourceCategory
    source_type_label: str
    subtitle: str
    is_official: bool


@dataclass(frozen=True)
class MergedSource:
    """Deduplicated internal source combining chunks/URLs across providers."""

    id: str
    title: str
    source_name: str
    domain: str | None
    url: str | None
    source_type: SourceCategory
    source_type_label: str
    subtitle: str
    is_official: bool
    origin: RetrievalOrigin
    date: str | None
    combined_text: str
    max_score: float | None
    document_type: str | None = None
    temporal_scope: str | None = None
    is_current: bool | None = None
    valid_until: str | None = None
    freshness_status: FreshnessStatus = "undated"
    age_days: int | None = None


def _clean_text(value: str | None, *, max_chars: int = 512) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = sanitize_untrusted_text(
        value,
        max_chars=max_chars,
        collapse_whitespace=True,
    )
    return normalized or None


def sanitize_http_url(url: str | None) -> str | None:
    """Validate an HTTP/HTTPS URL without embedded credentials and strip tracking params."""
    raw = _clean_text(url, max_chars=_MAX_URL_CHARS)
    if not raw:
        return None

    parsed = urlparse(raw)
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        return None

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_QUERY_PARAMS
    ]
    cleaned = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        query=urlencode(filtered_query, doseq=True),
        fragment="",
    )
    return urlunparse(cleaned)


def url_dedup_key(url: str | None) -> str | None:
    """Return a canonical deduplication key for a validated URL."""
    safe_url = sanitize_http_url(url)
    if not safe_url:
        return None

    parsed = urlparse(safe_url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if parsed.port and parsed.port not in {80, 443}:
        host = f"{host}:{parsed.port}"

    path = parsed.path.rstrip("/") or "/"
    sorted_query = urlencode(sorted(parse_qsl(parsed.query, keep_blank_values=True)))
    return f"{host}{path}?{sorted_query}" if sorted_query else f"{host}{path}"


def extract_domain(url: str | None, fallback_source: str | None = None) -> str | None:
    """Extract normalized domain from a validated URL or hostname-like fallback."""
    safe_url = sanitize_http_url(url)
    if safe_url:
        hostname = urlparse(safe_url).hostname
        return hostname.lower().removeprefix("www.") if hostname else None

    fallback = _clean_text(fallback_source)
    if fallback and "." in fallback and " " not in fallback and "/" not in fallback:
        return fallback.lower().removeprefix("www.")
    return None


def _match_social_domain(domain: str | None) -> str | None:
    if not domain:
        return None
    for candidate, name in _SOCIAL_MEDIA_DOMAINS.items():
        if domain == candidate or domain.endswith(f".{candidate}"):
            return name
    return None


def _match_agency_domain(domain: str | None) -> tuple[str, str] | None:
    if not domain:
        return None
    # Check most specific domains first (e.g. pagasa.dost.gov.ph before dost.gov.ph).
    for candidate in sorted(_OFFICIAL_AGENCY_DOMAINS, key=len, reverse=True):
        if domain == candidate or domain.endswith(f".{candidate}"):
            return _OFFICIAL_AGENCY_DOMAINS[candidate]
    return None


def _match_news_domain(domain: str | None) -> str | None:
    if not domain:
        return None
    for candidate, outlet in _NEWS_DOMAINS.items():
        if domain == candidate or domain.endswith(f".{candidate}"):
            return outlet
    return None


def _is_gov_ph_domain(domain: str | None) -> bool:
    return bool(domain and (domain == "gov.ph" or domain.endswith(".gov.ph")))


def _format_lgu_name(domain: str) -> str:
    label = domain.removesuffix(".gov.ph").split(".")[-1]
    cleaned = label.replace("-", " ").strip()
    if not cleaned:
        return "Local Government Unit"
    words = cleaned.title()
    return words if "LGU" in words.upper() else f"{words} LGU"


def classify_source(
    *,
    url: str | None,
    domain: str | None,
    agency: str | None,
    origin: RetrievalOrigin,
) -> SourceClassification:
    """Classify a source using verified domain ownership and ingestion provenance.

    Social media platforms are never auto-classified as official based on page titles
    or displayed author names.
    """
    social_platform = _match_social_domain(domain)
    if social_platform:
        return SourceClassification(
            source_name=social_platform,
            domain=domain,
            source_type="social_media",
            source_type_label="Social Media",
            subtitle=f"Social media post · {social_platform}",
            is_official=False,
        )

    agency_match = _match_agency_domain(domain)
    if agency_match:
        agency_name, descriptor = agency_match
        return SourceClassification(
            source_name=agency_name,
            domain=domain,
            source_type="official_agency",
            source_type_label="Official",
            subtitle=f"{descriptor} · {domain}",
            is_official=True,
        )

    if _is_gov_ph_domain(domain):
        assert domain is not None
        lgu_name = _format_lgu_name(domain)
        return SourceClassification(
            source_name=lgu_name,
            domain=domain,
            source_type="lgu",
            source_type_label="Official",
            subtitle=f"Official LGU advisory · {domain}",
            is_official=True,
        )

    # Curated Pinecone documents without an external URL (e.g., local official PDFs)
    # retain official classification only when backed by verified ingestion agency provenance.
    normalized_agency = _clean_text(agency)
    if (
        origin in {"pinecone", "both"}
        and normalized_agency
        and not url
        and not domain
        and normalized_agency.upper() in _TRUSTED_INGESTION_AGENCIES
    ):
        agency_name, descriptor = _TRUSTED_INGESTION_AGENCIES[normalized_agency.upper()]
        return SourceClassification(
            source_name=agency_name,
            domain=None,
            source_type="official_agency",
            source_type_label="Official",
            subtitle=descriptor,
            is_official=True,
        )

    news_outlet = _match_news_domain(domain)
    if news_outlet:
        return SourceClassification(
            source_name=news_outlet,
            domain=domain,
            source_type="news",
            source_type_label="News",
            subtitle=f"News report · {domain}",
            is_official=False,
        )

    display_name = domain or normalized_agency or "Web source"
    subtitle = f"Web source · {domain}" if domain else "Indexed document"
    return SourceClassification(
        source_name=display_name,
        domain=domain,
        source_type="other",
        source_type_label="Other",
        subtitle=subtitle,
        is_official=False,
    )


def _fallback_title(
    title: str | None,
    classification: SourceClassification,
    document_type: str | None,
) -> str:
    cleaned = _clean_text(title)
    if cleaned:
        return cleaned
    doc_type = _clean_text(document_type)
    if classification.is_official and doc_type:
        return f"{classification.source_name} {doc_type}"
    if classification.is_official:
        return f"{classification.source_name} advisory"
    if classification.domain:
        return f"Source from {classification.domain}"
    return "Untitled source"


def _combine_origin(existing: RetrievalOrigin, incoming: RetrievalOrigin) -> RetrievalOrigin:
    if existing == incoming:
        return existing
    return "both"


def _append_unique_text(existing_texts: list[str], new_text: str) -> None:
    stripped = new_text.strip()
    if stripped and stripped not in existing_texts:
        existing_texts.append(stripped)


def _join_bounded_text(texts: Sequence[str], max_chars: int = _MAX_COMBINED_TEXT_CHARS) -> str:
    sanitized_parts = [
        sanitize_untrusted_text(part, max_chars=max_chars)
        for part in texts
        if isinstance(part, str) and part.strip()
    ]
    combined = "\n---\n".join(part for part in sanitized_parts if part)
    if len(combined) <= max_chars:
        return combined
    return combined[: max_chars - 3].rstrip() + "..."


def _freshness_sort_rank(status: FreshnessStatus) -> int:
    return {
        "current": 0,
        "recent": 1,
        "evergreen": 2,
        "undated": 3,
        "stale": 4,
        "expired": 5,
        "historical": 6,
    }.get(status, 7)


def _authority_sort_rank(category: SourceCategory) -> int:
    return {
        "official_agency": 0,
        "lgu": 1,
        "news": 2,
        "other": 3,
        "social_media": 4,
    }.get(category, 5)


def prepare_merged_sources(
    items: Sequence[EvidenceItem],
    *,
    now: datetime | None = None,
) -> list[MergedSource]:
    """Deduplicate chunks and overlapping Pinecone/Tavily URLs into deterministic source records."""
    buckets: dict[str, dict[str, object]] = {}
    ordered_keys: list[str] = []

    for index, item in enumerate(items):
        if not isinstance(item.text, str) or not item.text.strip():
            continue

        origin: RetrievalOrigin = "tavily" if item.source_type == "live_web" else "pinecone"
        safe_url = sanitize_http_url(item.url)
        dedup_url = url_dedup_key(safe_url)
        domain = extract_domain(safe_url, item.source)

        if dedup_url:
            key = f"url:{dedup_url}"
        elif item.document_id:
            key = f"doc:{item.document_id}"
        else:
            clean_title = _clean_text(item.title, max_chars=_MAX_TITLE_CHARS)
            clean_source = _clean_text(item.source, max_chars=_MAX_NAME_CHARS)
            clean_date = _clean_text(item.date, max_chars=_MAX_META_FIELD_CHARS)
            if clean_title:
                fallback_parts = [clean_source or "", clean_title, clean_date or ""]
                key = f"title:{origin}:{'|'.join(part.casefold() for part in fallback_parts)}"
            else:
                fallback_id = clean_source or str(index)
                key = f"raw:{origin}:{fallback_id.casefold()}"

        agency = _clean_text(item.agency) or (
            _clean_text(item.source)
            if origin == "pinecone"
            and _clean_text(item.source)
            and _clean_text(item.source).upper() in _TRUSTED_INGESTION_AGENCIES
            else None
        )

        if key not in buckets:
            buckets[key] = {
                "url": safe_url,
                "domain": domain,
                "agency": _clean_text(agency, max_chars=_MAX_NAME_CHARS),
                "title": _clean_text(item.title, max_chars=_MAX_TITLE_CHARS),
                "date": _clean_text(item.date, max_chars=_MAX_META_FIELD_CHARS),
                "document_type": _clean_text(item.document_type, max_chars=_MAX_META_FIELD_CHARS),
                "temporal_scope": _clean_text(item.temporal_scope, max_chars=_MAX_META_FIELD_CHARS),
                "is_current": item.is_current,
                "valid_until": _clean_text(item.valid_until, max_chars=_MAX_META_FIELD_CHARS),
                "valid_until_ts": item.valid_until_ts,
                "published_ts": item.published_ts,
                "origin": origin,
                "texts": [item.text.strip()],
                "max_score": item.score,
            }
            ordered_keys.append(key)
            continue

        bucket = buckets[key]
        bucket["origin"] = _combine_origin(bucket["origin"], origin)  # type: ignore[arg-type]
        if not bucket["url"] and safe_url:
            bucket["url"] = safe_url
        if not bucket["domain"] and domain:
            bucket["domain"] = domain
        if not bucket["agency"] and agency:
            bucket["agency"] = _clean_text(agency, max_chars=_MAX_NAME_CHARS)
        if not bucket["title"] and _clean_text(item.title, max_chars=_MAX_TITLE_CHARS):
            bucket["title"] = _clean_text(item.title, max_chars=_MAX_TITLE_CHARS)
        if not bucket["date"] and _clean_text(item.date, max_chars=_MAX_META_FIELD_CHARS):
            bucket["date"] = _clean_text(item.date, max_chars=_MAX_META_FIELD_CHARS)
        if not bucket["document_type"] and _clean_text(item.document_type, max_chars=_MAX_META_FIELD_CHARS):
            bucket["document_type"] = _clean_text(item.document_type, max_chars=_MAX_META_FIELD_CHARS)
        if not bucket["temporal_scope"] and _clean_text(item.temporal_scope, max_chars=_MAX_META_FIELD_CHARS):
            bucket["temporal_scope"] = _clean_text(item.temporal_scope, max_chars=_MAX_META_FIELD_CHARS)
        if bucket["is_current"] is None and item.is_current is not None:
            bucket["is_current"] = item.is_current
        if not bucket["valid_until"] and _clean_text(item.valid_until, max_chars=_MAX_META_FIELD_CHARS):
            bucket["valid_until"] = _clean_text(item.valid_until, max_chars=_MAX_META_FIELD_CHARS)
        if bucket["valid_until_ts"] is None and item.valid_until_ts is not None:
            bucket["valid_until_ts"] = item.valid_until_ts
        if bucket["published_ts"] is None and item.published_ts is not None:
            bucket["published_ts"] = item.published_ts
        _append_unique_text(bucket["texts"], item.text)  # type: ignore[arg-type]

        current_max = bucket["max_score"]
        if item.score is not None and (current_max is None or item.score > current_max):  # type: ignore[operator]
            bucket["max_score"] = item.score

    prepared_rows: list[tuple[tuple[int, int, float, str], dict[str, object]]] = []
    for key in ordered_keys:
        bucket = buckets[key]
        classification = classify_source(
            url=bucket["url"],  # type: ignore[arg-type]
            domain=bucket["domain"],  # type: ignore[arg-type]
            agency=bucket["agency"],  # type: ignore[arg-type]
            origin=bucket["origin"],  # type: ignore[arg-type]
        )
        title = _fallback_title(
            bucket["title"],  # type: ignore[arg-type]
            classification,
            bucket["document_type"],  # type: ignore[arg-type]
        )
        combined_text = _join_bounded_text(bucket["texts"])  # type: ignore[arg-type]
        freshness_status, age_days, resolved_date = classify_evidence_freshness(
            date_str=bucket["date"],  # type: ignore[arg-type]
            published_ts=bucket["published_ts"],  # type: ignore[arg-type]
            valid_until=bucket["valid_until"],  # type: ignore[arg-type]
            valid_until_ts=bucket["valid_until_ts"],  # type: ignore[arg-type]
            temporal_scope=bucket["temporal_scope"],  # type: ignore[arg-type]
            is_current=bucket["is_current"],  # type: ignore[arg-type]
            url=bucket["url"],  # type: ignore[arg-type]
            text=combined_text,
            title=title,
            now=now,
        )
        max_score = bucket["max_score"]
        numeric_score = float(max_score) if isinstance(max_score, (int, float)) else 0.0
        sort_key = (
            _freshness_sort_rank(freshness_status),
            _authority_sort_rank(classification.source_type),
            -round(numeric_score, 4),
            key,
        )
        prepared_rows.append(
            (
                sort_key,
                {
                    "classification": classification,
                    "title": title,
                    "bucket": bucket,
                    "combined_text": combined_text,
                    "freshness_status": freshness_status,
                    "age_days": age_days,
                    "date": bucket["date"] or resolved_date,
                },
            )
        )

    prepared_rows.sort(key=lambda row: row[0])

    merged: list[MergedSource] = []
    for idx, (_, row) in enumerate(prepared_rows[:_MAX_MERGED_SOURCES], start=1):
        classification = row["classification"]  # type: ignore[assignment]
        bucket = row["bucket"]  # type: ignore[assignment]
        merged.append(
            MergedSource(
                id=f"S{idx}",
                title=sanitize_untrusted_text(str(row["title"]), max_chars=_MAX_TITLE_CHARS, collapse_whitespace=True),
                source_name=sanitize_untrusted_text(classification.source_name, max_chars=_MAX_NAME_CHARS, collapse_whitespace=True),
                domain=classification.domain,
                url=bucket["url"],  # type: ignore[arg-type]
                source_type=classification.source_type,
                source_type_label=classification.source_type_label,
                subtitle=classification.subtitle,
                is_official=classification.is_official,
                origin=bucket["origin"],  # type: ignore[arg-type]
                date=row["date"],  # type: ignore[arg-type]
                combined_text=row["combined_text"],  # type: ignore[arg-type]
                max_score=bucket["max_score"],  # type: ignore[arg-type]
                document_type=bucket["document_type"],  # type: ignore[arg-type]
                temporal_scope=bucket["temporal_scope"],  # type: ignore[arg-type]
                is_current=bucket["is_current"],  # type: ignore[arg-type]
                valid_until=bucket["valid_until"],  # type: ignore[arg-type]
                freshness_status=row["freshness_status"],  # type: ignore[arg-type]
                age_days=row["age_days"],  # type: ignore[arg-type]
            )
        )
    return merged
