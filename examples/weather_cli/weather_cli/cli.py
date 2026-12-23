"""Command line entry point."""

import argparse

from weather_cli import geocode
from weather_cli.client import WeatherAPIError, WeatherClient
from weather_cli.config import DEFAULT_UNITS
from weather_cli.formatting import format_current, format_daily
from weather_cli.models import CurrentWeather, DailyForecast


def build_parser():
    parser = argparse.ArgumentParser(prog="weather", description="Show the weather for a city.")
    parser.add_argument("city", help="City name, for example Berlin")
    parser.add_argument("--days", type=int, default=0, help="Show a forecast for this many days")
    parser.add_argument("--units", choices=["metric", "imperial"], default=DEFAULT_UNITS)
    parser.add_argument("--timeout", type=float, default=None, help="Seconds to wait for the API, overrides the configured default")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        lat, lon = geocode.lookup(args.city)
    except ValueError as error:
        print(error)
        return 2
    client = WeatherClient(timeout=args.timeout)
    try:
        if args.days:
            data = client.daily(lat, lon, args.days)["daily"]
            days = [DailyForecast(d, hi, lo) for d, hi, lo in zip(data["time"], data["temperature_2m_max"], data["temperature_2m_min"])]
            print(format_daily(days, args.units))
        else:
            current = client.current(lat, lon)["current_weather"]
            print(format_current(CurrentWeather(current["temperature"], current["windspeed"], current["weathercode"]), args.units))
    except WeatherAPIError as error:
        print(f"error: {error}")
        return 1
    return 0
