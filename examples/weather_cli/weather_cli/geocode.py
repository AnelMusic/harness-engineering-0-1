"""Turns a city name into coordinates using a small built-in table."""

CITIES = {
    "berlin": (52.52, 13.41),
    "london": (51.51, -0.13),
    "new york": (40.71, -74.01),
    "tokyo": (35.68, 139.69),
    "sydney": (-33.87, 151.21),
}


def lookup(name):
    try:
        return CITIES[name.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown city {name!r}, known cities are {', '.join(sorted(CITIES))}")
