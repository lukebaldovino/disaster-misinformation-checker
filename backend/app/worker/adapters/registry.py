from __future__ import annotations

from collections.abc import Mapping

from .base import SourceAdapter
from .pagasa import PagasaAdapter
from .phivolcs import PhivolcsWovodatAdapter


def build_adapter(name: str, config: Mapping[str, object]) -> SourceAdapter:
    key = str(config.get("adapter", name)).lower().replace("-", "_")
    timeout = float(config.get("timeout_seconds", 20))
    if key == "pagasa":
        index_url = str(config.get("index_url") or PagasaAdapter.DEFAULT_FORECAST_URL)
        return PagasaAdapter(index_url, timeout=timeout)
    if key in {"phivolcs", "phivolcs_wovodat"}:
        listing_url = str(config.get("index_url") or PhivolcsWovodatAdapter.DEFAULT_LISTING_URL)
        return PhivolcsWovodatAdapter(listing_url, timeout=timeout)
    raise ValueError(f"No adapter registered for source {name!r}")
