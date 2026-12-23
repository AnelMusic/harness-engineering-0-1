"""HTTP client for the forecast API."""

import requests

from weather_cli import cache
from weather_cli.config import API_BASE_URL, MAX_RETRIES, REQUEST_TIMEOUT, USER_AGENT
from weather_cli.retry import with_retries


class WeatherAPIError(Exception):
    """Raised when the API answers with an error."""


class WeatherClient:
    """Fetches current weather and forecasts."""

    def __init__(self, timeout=None):
        # None means the configured default
        self.timeout = timeout if timeout is not None else REQUEST_TIMEOUT
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def _get(self, path, params):
        key = path.strip("/") + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
        cached = cache.get(key)
        if cached is not None:
            return cached

        def call():
            try:
                response = self.session.get(
                    f"{API_BASE_URL}{path}",
                    params=params,
                    timeout=self.timeout,
                )
            except requests.ConnectionError as error:
                raise ConnectionError(str(error)) from error
            if response.status_code != 200:
                raise WeatherAPIError(f"API returned {response.status_code}")
            return response.json()

        data = with_retries(call, MAX_RETRIES)
        cache.put(key, data)
        return data

    def current(self, lat, lon):
        return self._get("/forecast", {"latitude": lat, "longitude": lon, "current_weather": "true"})

    def daily(self, lat, lon, days=3):
        return self._get(
            "/forecast",
            {"latitude": lat, "longitude": lon, "daily": "temperature_2m_max,temperature_2m_min", "forecast_days": days},
        )
