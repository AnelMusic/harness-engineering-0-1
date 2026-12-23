"""Static configuration. Values can be overridden through environment variables."""

import os

# Base URL of the forecast service
API_BASE_URL = os.getenv("WEATHER_API_URL", "https://api.open-meteo.com/v1")

# Identifies this client to the service
USER_AGENT = "weather-cli/0.3"

# Seconds to wait for the weather API before giving up
REQUEST_TIMEOUT = 10

# How many times a failed request is retried
MAX_RETRIES = 3

# Default unit system, "metric" or "imperial"
DEFAULT_UNITS = os.getenv("WEATHER_UNITS", "metric")

# Where cached responses are stored
CACHE_DIR = os.path.expanduser("~/.cache/weather_cli")
