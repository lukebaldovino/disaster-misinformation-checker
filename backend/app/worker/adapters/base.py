from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol
from urllib.parse import urljoin

import requests

from backend.app.rag.html_ingestion import canonicalize_url

from ..models import DiscoveryResult


class SourceAdapter(Protocol):
    source_name: str

    def discover(self) -> DiscoveryResult:
        ...


def fetch_source(
    url: str,
    *,
    timeout: float,
    verify: str | bool | None = None,
) -> requests.Response:
    canonical = canonicalize_url(url)
    try:
        request_kwargs = {
            "headers": {
                "Accept": "text/html,application/xhtml+xml,application/pdf",
                "User-Agent": "TamaRaw/0.1",
            },
            "timeout": timeout,
            "allow_redirects": True,
        }
        if verify is not None:
            request_kwargs["verify"] = verify
        response = requests.get(canonical, **request_kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        raise RuntimeError(f"Unable to retrieve {canonical}: {exc}") from exc


def absolute_url(base_url: str, href: str) -> str:
    return canonicalize_url(urljoin(base_url, href.strip()))


def source_config_from_mapping(mapping: Mapping[str, object]) -> tuple[str, str, bool, int, float]:
    name = str(mapping.get("name") or mapping.get("agency") or "")
    if not name:
        raise ValueError("source configuration requires name")
    interval = int(mapping.get("check_interval_seconds", 3600))
    timeout = float(mapping.get("timeout_seconds", 20))
    if interval <= 0 or timeout <= 0:
        raise ValueError("source interval and timeout must be positive")
    return name, str(mapping.get("adapter", name.lower())), bool(mapping.get("enabled", True)), interval, timeout
