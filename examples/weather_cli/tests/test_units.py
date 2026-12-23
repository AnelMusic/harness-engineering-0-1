from weather_cli.units import celsius_to_fahrenheit, convert_temperature


def test_freezing_point():
    assert celsius_to_fahrenheit(0) == 32


def test_metric_is_unchanged():
    assert convert_temperature(21.5, "metric") == 21.5
