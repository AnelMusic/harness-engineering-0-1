"""Formats results for the terminal."""

from weather_cli.units import convert_temperature

SYMBOL = {"metric": "°C", "imperial": "°F"}


def format_current(weather, units):
    temp = convert_temperature(weather.temperature, units)
    return f"{temp:.1f}{SYMBOL[units]}, wind {weather.windspeed:.0f} km/h"


def format_daily(forecasts, units):
    lines = []
    for day in forecasts:
        high = convert_temperature(day.temp_max, units)
        low = convert_temperature(day.temp_min, units)
        lines.append(f"{day.date}  {low:5.1f} / {high:5.1f}{SYMBOL[units]}")
    return "\n".join(lines)
