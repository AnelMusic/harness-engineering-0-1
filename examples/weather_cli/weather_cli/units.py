"""Unit conversions."""


def celsius_to_fahrenheit(value):
    return value * 9 / 5 + 32


def kmh_to_mph(value):
    return value * 0.621371


def convert_temperature(value, units):
    return celsius_to_fahrenheit(value) if units == "imperial" else value
