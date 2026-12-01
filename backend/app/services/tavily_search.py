"""Request-scoped live search using Tavily's Search API."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from datetime import datetime
from math import isfinite
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

from models.claims import EvidenceItem
from services.temporal import (
    ClaimTemporalProfile,
    analyze_claim_temporality,
    classify_evidence_freshness,
)

load_dotenv()
logger = logging.getLogger(__name__)

MAX_RESULTS = 5
MAX_QUERY_CHARS = 400
MAX_TITLE_CHARS = 240
MAX_SNIPPET_CHARS = 2500
SEARCH_TIMEOUT_SECONDS = 10
PREFERRED_DOMAINS = (
    "pagasa.dost.gov.ph",
    "phivolcs.dost.gov.ph",
    "ndrrmc.gov.ph",
    "ocd.gov.ph",
    "dost.gov.ph",
    "deped.gov.ph",
    "pia.gov.ph",
    "pna.gov.ph",
    "dilg.gov.ph",
    "gov.ph",
)


class TavilySearchError(RuntimeError):
    """Raised when live evidence cannot be retrieved or normalized."""


def _as_text(value: Any, *, max_chars: int | None = None) -> str | None:
    if isinstance(value, str) and value.strip():
        cleaned = value.strip()
        if max_chars is not None and len(cleaned) > max_chars:
            return cleaned[: max_chars - 3].rstrip() + "..."
        return cleaned
    return None


def _domain_priority(hostname: str | None) -> int:
    if not hostname:
        return 3
    host = hostname.lower().removeprefix("www.")
    for domain in PREFERRED_DOMAINS[:-1]:
        if host == domain or host.endswith(f".{domain}"):
            return 0
    if host == "gov.ph" or host.endswith(".gov.ph"):
        return 1
    return 2


def _freshness_priority(freshness_status: str | None) -> int:
    return {
        "current": 0,
        "recent": 1,
        "evergreen": 2,
        "undated": 3,
        "stale": 4,
        "expired": 5,
        "historical": 6,
    }.get(freshness_status or "undated", 7)


def _normalize_result(
    result: Any,
    *,
    profile: ClaimTemporalProfile | None = None,
    anchor_now: datetime | None = None,
) -> EvidenceItem | None:
    if not isinstance(result, Mapping):
        return None

    text = _as_text(result.get("content"), max_chars=MAX_SNIPPET_CHARS) or _as_text(
        result.get("snippet"), max_chars=MAX_SNIPPET_CHARS
    )
    url = _as_text(result.get("url"), max_chars=500)
    if not text or not url:
        return None

    parsed_url = urlparse(url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.hostname
        or parsed_url.username
        or parsed_url.password
    ):
        return None

    raw_score = result.get("score")
    score = (
        float(raw_score)
        if isinstance(raw_score, (int, float))
        and not isinstance(raw_score, bool)
        and isfinite(raw_score)
        else None
    )
    title = _as_text(result.get("title"), max_chars=MAX_TITLE_CHARS)
    raw_date = _as_text(result.get("published_date"), max_chars=64) or _as_text(
        result.get("date"), max_chars=64
    )
    freshness_status, _, resolved_date = classify_evidence_freshness(
        date_str=raw_date,
        url=url,
        text=text,
        title=title,
        now=anchor_now,
    )
    allow_older_official_science = (
        profile is not None
        and getattr(profile, "claim_type", None) == "specific_prediction"
        and freshness_status == "stale"
        and _domain_priority(parsed_url.hostname) == 0
    )
    if (
        profile is not None
        and profile.is_time_sensitive
        and freshness_status in {"stale", "expired", "historical"}
        and not allow_older_official_science
    ):
        return None

    return EvidenceItem(
        text=text,
        score=score,
        source=parsed_url.hostname,
        title=title,
        date=raw_date or resolved_date,
        url=url,
        source_type="live_web",
        freshness_status=freshness_status,
    )


def search_live_web(
    claim: str,
    *,
    temporal_profile: ClaimTemporalProfile | None = None,
    now: datetime | None = None,
) -> list[EvidenceItem]:
    """Search the web for a claim with temporal awareness and return live evidence."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key or not api_key.strip():
        raise TavilySearchError("TAVILY_API_KEY is not configured.")
    if not claim.strip():
        raise ValueError("claim must not be blank")

    profile = temporal_profile or analyze_claim_temporality(claim, now=now)
    search_kwargs: dict[str, Any] = {
        "search_depth": "basic",
        "max_results": MAX_RESULTS,
        "include_domains": PREFERRED_DOMAINS,
        "include_domains_mode": "prefer",
        "country": "philippines",
        "timeout": SEARCH_TIMEOUT_SECONDS,
        "include_raw_content": False,
    }
    if profile.tavily_time_range is not None:
        search_kwargs["time_range"] = profile.tavily_time_range
    elif profile.tavily_start_date and profile.tavily_end_date:
        search_kwargs["start_date"] = profile.tavily_start_date
        search_kwargs["end_date"] = profile.tavily_end_date

    try:
        query_text = profile.tavily_query[:MAX_QUERY_CHARS].strip()
        response = TavilyClient(api_key=api_key).search(
            query_text,
            **search_kwargs,
        )
    except Exception:
        logger.warning("Tavily search failed")
        raise TavilySearchError("Live web search is currently unavailable.") from None

    if not isinstance(response, Mapping) or not isinstance(response.get("results"), list):
        raise TavilySearchError("Tavily returned a malformed search response.")

    results = response["results"]
    items = [
        item
        for result in results[:MAX_RESULTS]
        if (item := _normalize_result(result, profile=profile, anchor_now=profile.manila_now)) is not None
    ]
    if getattr(profile, "claim_type", None) in {"specific_prediction", "general_scientific"}:
        items.sort(
            key=lambda item: (
                _domain_priority(item.source),
                -round(item.score or 0.0, 4),
                _freshness_priority(item.freshness_status),
                item.url or "",
            )
        )
    else:
        items.sort(
            key=lambda item: (
                _freshness_priority(item.freshness_status),
                _domain_priority(item.source),
                -round(item.score or 0.0, 4),
                item.url or "",
            )
        )
    return items
