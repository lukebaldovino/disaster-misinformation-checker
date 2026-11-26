from __future__ import annotations

from ..models import DiscoveredDocument, DiscoveryResult


class PagasaAdapter:
    source_name = "PAGASA"
    DEFAULT_FORECAST_URL = "https://pubfiles.pagasa.dost.gov.ph/tamss/weather/pf.pdf"

    def __init__(self, forecast_url: str = DEFAULT_FORECAST_URL, *, timeout: float = 20) -> None:
        self.forecast_url = forecast_url
        self.timeout = timeout

    def discover(self) -> DiscoveryResult:
        return DiscoveryResult((
            DiscoveredDocument(
                source_url=self.forecast_url,
                title="PAGASA Daily Weather Forecast",
                document_type="report",
                source_key="PAGASA:daily-weather-forecast",
                content_type="application/pdf",
                temporal_scope="daily_forecast",
            ),
        ))
