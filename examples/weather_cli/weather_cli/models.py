"""Plain data classes for API results."""

from dataclasses import dataclass


@dataclass
class CurrentWeather:
    temperature: float
    windspeed: float
    weathercode: int


@dataclass
class DailyForecast:
    date: str
    temp_max: float
    temp_min: float
