from __future__ import annotations

from collections.abc import Mapping

from .base import SourceAdapter
from .pagasa import PagasaAdapter


def build_adapter(name: str, config: Mapping[str, object]) -> SourceAdapter:
    key = str(config.get("adapter", name)).lower().replace("-", "_")
    if key == "pagasa":
        index_url = str(config.get("index_url") or PagasaAdapter.DEFAULT_FORECAST_URL)
        return PagasaAdapter(index_url, timeout=float(config.get("timeout_seconds", 20)))
    raise ValueError(f"No adapter registered for source {name!r}")
