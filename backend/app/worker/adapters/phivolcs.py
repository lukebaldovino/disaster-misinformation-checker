from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from threading import Lock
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
    _INTERMEDIATE_PEM = (
        Path(__file__).resolve().parents[1] / "certs" / "globalsign-r46-ov-tls-ca-2025.pem"
    )
    _BUNDLE_LOCK = Lock()
    _CACHED_BUNDLE_PATH: str | None = None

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

    @classmethod
    def _default_ca_bundle(cls) -> str:
        base_bundle = certifi.where()
        if not cls._INTERMEDIATE_PEM.is_file():
            return base_bundle
        with cls._BUNDLE_LOCK:
            if cls._CACHED_BUNDLE_PATH and Path(cls._CACHED_BUNDLE_PATH).is_file():
                return cls._CACHED_BUNDLE_PATH
            combined = (
                Path(base_bundle).read_text(encoding="utf-8").rstrip()
                + "\n"
                + cls._INTERMEDIATE_PEM.read_text(encoding="utf-8").strip()
                + "\n"
            )
            bundle_path = Path(tempfile.gettempdir()) / "tamaraw-wovodat-ca-bundle.pem"
            bundle_path.write_text(combined, encoding="utf-8")
            cls._CACHED_BUNDLE_PATH = str(bundle_path)
            return cls._CACHED_BUNDLE_PATH

    def discover(self) -> DiscoveryResult:
        verify = self.verify
        if verify is None:
            if os.environ.get("TAMARAW_INSECURE_TLS") == "1":
                verify = False
            elif os.environ.get("TAMARAW_CA_BUNDLE"):
                verify = os.environ["TAMARAW_CA_BUNDLE"]
            else:
                verify = self._default_ca_bundle()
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
                verify=verify,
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
