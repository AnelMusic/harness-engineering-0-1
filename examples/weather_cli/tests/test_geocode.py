import pytest

from weather_cli.geocode import lookup


def test_known_city_is_case_insensitive():
    assert lookup("  BERLIN ") == (52.52, 13.41)


def test_unknown_city_raises():
    with pytest.raises(ValueError):
        lookup("Atlantis")
