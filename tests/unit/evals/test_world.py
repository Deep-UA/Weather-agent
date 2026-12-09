from datetime import date, timedelta
from itertools import pairwise

import pytest

from evals.world import NOW, WorldProvider, daily_numbers, normalize
from weather_core.errors import DateOutOfRangeError, InvalidRequestError

pytestmark = [pytest.mark.unit, pytest.mark.anyio]


@pytest.mark.parametrize(
    ("query", "country", "names"),
    [
        ("Pulawy", None, ["Puławy"]),
        ("puławy", "PL", ["Puławy"]),
        ("Warsaw", None, ["Warszawa"]),
        ("Пулавах", None, []),  # an inflected name finds nothing, as with the real geocoder
        ("Krakowie", None, []),
        ("Xyzzyqqplorf", None, []),
        ("Paris", "FR", ["Paris"]),
    ],
)
async def test_search_folds_case_and_diacritics(query: str, country: str | None, names: list[str]) -> None:
    found = await WorldProvider().search_locations(query, country_code=country)

    assert [place.name for place in found] == names


async def test_search_orders_by_population() -> None:
    paris = await WorldProvider().search_locations("Paris")
    springfield = await WorldProvider().search_locations("Springfield")

    assert [place.country_code for place in paris] == ["FR", "US"]
    assert [place.region for place in springfield] == ["Missouri", "Massachusetts", "Illinois"]


def test_normalize_handles_the_polish_l() -> None:
    assert normalize("Kraków") == normalize("Krakow") == normalize("Cracow")
    assert normalize("Puławy") == "pulawy"


def test_daily_numbers_are_distinct_between_days_and_never_whole() -> None:
    days = [date(2026, 11, 1) + timedelta(days=offset) for offset in range(61)]
    figures = [daily_numbers(day) for day in days]

    for index in (0, 1, 2, 4):  # tmax, tmin, rain, wind; the chance is a whole percentage
        values = [figure[index] for figure in figures]
        assert all(value != int(value) for value in values)
        # Neighbouring days share no value, so a number from the wrong day shows up as a different figure.
        assert all(a != b for a, b in pairwise(values))


async def test_forecast_is_the_same_every_time() -> None:
    first = await WorldProvider().get_forecast(52.2, 21.0, date(2026, 12, 9), date(2026, 12, 11))
    second = await WorldProvider().get_forecast(52.2, 21.0, date(2026, 12, 9), date(2026, 12, 11))

    assert first == second
    assert [day.date for day in first.days] == [date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)]
    assert first.current is not None
    assert first.source == "forecast"


@pytest.mark.parametrize(
    ("start", "end", "error"),
    [
        (date(2026, 12, 9), date(2026, 12, 31), InvalidRequestError),  # 23 days in one call
        (date(2027, 1, 7), date(2027, 1, 7), DateOutOfRangeError),  # 30 days ahead
        (date(1900, 1, 1), date(1900, 1, 1), DateOutOfRangeError),  # before the archive begins
        (date(2026, 12, 10), date(2026, 12, 9), InvalidRequestError),  # backwards
    ],
)
async def test_forecast_refuses_what_open_meteo_refuses(start: date, end: date, error: type[Exception]) -> None:
    with pytest.raises(error):
        await WorldProvider().get_forecast(52.2, 21.0, start, end)


async def test_old_dates_come_from_the_archive_without_a_rain_chance() -> None:
    old = NOW.date() - timedelta(days=120)

    forecast = await WorldProvider().get_forecast(52.2, 21.0, old, old)

    assert forecast.source == "archive"
    assert forecast.current is None
    assert forecast.days[0].precipitation_probability_max is None
