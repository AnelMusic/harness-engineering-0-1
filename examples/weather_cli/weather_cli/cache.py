"""A tiny file cache so repeated lookups do not hit the API."""

import json
import os
import time

from weather_cli.config import CACHE_DIR

# Cached forecasts expire after 15 minutes
CACHE_TTL_SECONDS = 15 * 60


def _path(key):
    return os.path.join(CACHE_DIR, f"{key}.json")


def get(key):
    path = _path(key)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        entry = json.load(f)
    if time.time() - entry["stored_at"] > CACHE_TTL_SECONDS:
        return None
    return entry["value"]


def put(key, value):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(_path(key), "w", encoding="utf-8") as f:
        json.dump({"stored_at": time.time(), "value": value}, f)
