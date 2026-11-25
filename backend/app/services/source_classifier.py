"""Source URL canonicalization, domain classification, and deduplication."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from models.claims import EvidenceItem, RetrievalOrigin, SourceCategory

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

_MAX_COMBINED_TEXT_CHARS = 3000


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


def _clean_text(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split()).strip()
    return normalized or None


def sanitize_http_url(url: str | None) -> str | None:
    """Validate an HTTP/HTTPS URL without embedded credentials and strip tracking params."""
    raw = _clean_text(url)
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
    combined = "\n---\n".join(texts)
    if len(combined) <= max_chars:
        return combined
    return combined[: max_chars - 3].rstrip() + "..."


def prepare_merged_sources(items: Sequence[EvidenceItem]) -> list[MergedSource]:
    """Deduplicate chunks and overlapping Pinecone/Tavily URLs into source-level records."""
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
            fallback_id = _clean_text(item.source) or _clean_text(item.title) or str(index)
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
                "agency": agency,
                "title": _clean_text(item.title),
                "date": _clean_text(item.date),
                "document_type": _clean_text(item.document_type),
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
            bucket["agency"] = agency
        if not bucket["title"] and _clean_text(item.title):
            bucket["title"] = _clean_text(item.title)
        if not bucket["date"] and _clean_text(item.date):
            bucket["date"] = _clean_text(item.date)
        if not bucket["document_type"] and _clean_text(item.document_type):
            bucket["document_type"] = _clean_text(item.document_type)
        _append_unique_text(bucket["texts"], item.text)  # type: ignore[arg-type]

        current_max = bucket["max_score"]
        if item.score is not None and (current_max is None or item.score > current_max):  # type: ignore[operator]
            bucket["max_score"] = item.score

    merged: list[MergedSource] = []
    for idx, key in enumerate(ordered_keys, start=1):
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
        merged.append(
            MergedSource(
                id=f"S{idx}",
                title=title,
                source_name=classification.source_name,
                domain=classification.domain,
                url=bucket["url"],  # type: ignore[arg-type]
                source_type=classification.source_type,
                source_type_label=classification.source_type_label,
                subtitle=classification.subtitle,
                is_official=classification.is_official,
                origin=bucket["origin"],  # type: ignore[arg-type]
                date=bucket["date"],  # type: ignore[arg-type]
                combined_text=_join_bounded_text(bucket["texts"]),  # type: ignore[arg-type]
                max_score=bucket["max_score"],  # type: ignore[arg-type]
            )
        )
    return merged
