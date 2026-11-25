"""Request-scoped live search using Tavily's Search API."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from math import isfinite
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

from models.claims import EvidenceItem

load_dotenv()
logger = logging.getLogger(__name__)

MAX_RESULTS = 5
SEARCH_TIMEOUT_SECONDS = 10
PREFERRED_DOMAINS = (
    "pagasa.dost.gov.ph",
    "phivolcs.dost.gov.ph",
    "ndrrmc.gov.ph",
    "ocd.gov.ph",
    "dost.gov.ph",
    "gov.ph",
)


class TavilySearchError(RuntimeError):
    """Raised when live evidence cannot be retrieved or normalized."""


def _as_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _normalize_result(result: Any) -> EvidenceItem | None:
    if not isinstance(result, Mapping):
        return None

    text = _as_text(result.get("content")) or _as_text(result.get("snippet"))
    url = _as_text(result.get("url"))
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
    return EvidenceItem(
        text=text,
        score=score,
        source=parsed_url.hostname,
        title=_as_text(result.get("title")),
        date=_as_text(result.get("published_date")) or _as_text(result.get("date")),
        url=url,
        source_type="live_web",
    )


def search_live_web(claim: str) -> list[EvidenceItem]:
    """Search the web for a claim and return request-scoped live evidence."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key or not api_key.strip():
        raise TavilySearchError("TAVILY_API_KEY is not configured.")
    if not claim.strip():
        raise ValueError("claim must not be blank")

    try:
        response = TavilyClient(api_key=api_key).search(
            claim,
            search_depth="basic",
            max_results=MAX_RESULTS,
            include_domains=PREFERRED_DOMAINS,
            include_domains_mode="prefer",
            country="philippines",
            timeout=SEARCH_TIMEOUT_SECONDS,
            include_raw_content=False,
        )
    except Exception as exc:
        logger.warning("Tavily search failed (%s)", type(exc).__name__)
        raise TavilySearchError("Live web search is currently unavailable.") from None

    if not isinstance(response, Mapping) or not isinstance(response.get("results"), list):
        raise TavilySearchError("Tavily returned a malformed search response.")

    results = response["results"]
    return [
        item
        for result in results[:MAX_RESULTS]
        if (item := _normalize_result(result)) is not None
    ]
