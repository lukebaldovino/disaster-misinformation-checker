from __future__ import annotations

import os
import re
from urllib.parse import parse_qs, urljoin, urlsplit

import certifi
import requests
from bs4 import BeautifulSoup

from backend.app.rag.html_ingestion import canonicalize_url
from backend.app.services.temporal import parse_date_to_manila

from ..models import DiscoveredDocument, DiscoveryResult


class PhivolcsWovodatAdapter:
    source_name = "PHIVOLCS"
    DEFAULT_LISTING_URL = "https://wovodat.phivolcs.dost.gov.ph/bulletin/list-of-bulletin"

    def __init__(
        self,
        listing_url: str = DEFAULT_LISTING_URL,
        *,
        timeout: float = 20,
        verify: str | bool | None = None,
    ) -> None:
        self.listing_url = canonicalize_url(listing_url)
        self.timeout = timeout
        self.verify = verify

    def discover(self) -> DiscoveryResult:
        verify = self.verify
        if verify is None:
            verify = certifi.where()
            if os.environ.get("TAMARAW_INSECURE_TLS") == "1":
                verify = False
            elif os.environ.get("TAMARAW_CA_BUNDLE"):
                verify = os.environ["TAMARAW_CA_BUNDLE"]
        try:
            response = requests.get(
                self.listing_url,
                headers={
                    "Accept": "text/html,application/xhtml+xml",
                    "User-Agent": "TamaRaw/0.1 (+https://github.com/lukebaldovino/disaster-misinformation-checker)",
                },
                timeout=self.timeout,
                allow_redirects=True,
                verify=verify,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Unable to retrieve WOVOdat bulletin listing: {exc}") from exc

        content_type = response.headers.get("Content-Type", "").lower()
        if "html" not in content_type:
            raise RuntimeError(f"Unexpected WOVOdat listing content type: {content_type or 'unknown'}")

        soup = BeautifulSoup(response.text, "html.parser")
        discovered: dict[str, DiscoveredDocument] = {}
        for anchor in soup.select('a[href*="/bulletin/activity-"]'):
            href = anchor.get("href")
            if not isinstance(href, str):
                continue
            url = canonicalize_url(urljoin(response.url, href))
            parsed = urlsplit(url)
            route = parsed.path.rsplit("/", 1)[-1]
            query = parse_qs(parsed.query)
            bid = next(iter(query.get("bid", [])), None)
            language = "en" if "en" in query.get("lang", []) else "fil"
            if language != "en":
                continue
            bid_key = re.sub(r"\s+", "-", bid or "")
            source_key = f"wovodat-bulletin:{bid_key}:{language}:{route}" if bid else f"wovodat-bulletin:{url}"
            card_text = " ".join(anchor.stripped_strings)
            volcano_name = self._volcano_name(card_text, route)
            bulletin_date = self._bulletin_date(card_text)
            parsed_bulletin = parse_date_to_manila(bulletin_date)
            published_date = parsed_bulletin.date().isoformat() if parsed_bulletin else None
            title = card_text or f"{volcano_name or 'Volcano'} volcano bulletin"
            document = DiscoveredDocument(
                source_url=url,
                title=title,
                document_type="volcano bulletin",
                hazard_type="volcano",
                published_date=published_date,
                content_type="text/html",
                source_key=source_key,
                volcano_name=volcano_name,
                bulletin_id=bid,
                bulletin_date=bulletin_date,
                language=language,
                verify=self.verify,
                temporal_scope="volcano_bulletin",
                stream_key=f"PHIVOLCS:volcano:{route}",
            )
            discovered[source_key] = document

        if not discovered:
            raise RuntimeError("WOVOdat listing contained no recognizable English bulletin entries")
        return DiscoveryResult(tuple(discovered.values()))

    @staticmethod
    def _volcano_name(card_text: str, route: str) -> str | None:
        for name in ("Mayon", "Kanlaon", "Taal", "Bulusan", "Pinatubo"):
            if re.search(rf"\b{name}\b", card_text, re.IGNORECASE):
                return f"{name} Volcano"
        route_map = {
            "activity-bvo": "Bulusan",
            "activity-mvo": "Mayon",
            "activity-kvo": "Kanlaon",
            "activity-tvo": "Taal",
        }
        name = route_map.get(route)
        return f"{name} Volcano" if name else None

    @staticmethod
    def _bulletin_date(card_text: str) -> str | None:
        match = re.search(
            r"\b([0-3]?\d\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
            card_text,
            re.IGNORECASE,
        )
        return match.group(1) if match else None
