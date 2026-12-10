"""A frozen world for evals: a fixed clock, a few places and deterministic forecasts.

Real weather changes between runs, which would make a comparison across models meaningless. This world
answers the same way every time. Forecast numbers are chosen to differ from day to day and to be
non-integers (7.3, not 7), so a number the model invents is unlikely to match one that was given.
"""

import unicodedata
from datetime import UTC, date, datetime, timedelta

from weather_core.dates import ARCHIVE_EARLIEST, forecast_window
from weather_core.errors import DateOutOfRangeError, InvalidRequestError
from weather_core.models import CurrentConditions, DailyWeather, Forecast, Location, UnitLabels, Units

# 23:30 UTC on 8 December: already the 9th in Warsaw, Kyiv and Tokyo, still the 8th in New York.
NOW = datetime(2026, 12, 8, 23, 30, tzinfo=UTC)
MAX_FORECAST_DAYS = 16

PLACES: tuple[Location, ...] = (
    Location(
        name="Warszawa",
        latitude=52.22977,
        longitude=21.01178,
        timezone="Europe/Warsaw",
        country="Poland",
        country_code="PL",
        region="Mazovia",
        population=1702139,
    ),
    Location(
        name="Puławy",
        latitude=51.41655,
        longitude=21.96939,
        timezone="Europe/Warsaw",
        country="Poland",
        country_code="PL",
        region="Lublin",
        population=49759,
    ),
    Location(
        name="Kraków",
        latitude=50.06143,
        longitude=19.93658,
        timezone="Europe/Warsaw",
        country="Poland",
        country_code="PL",
        region="Lesser Poland",
        population=755050,
    ),
    Location(
        name="Kyiv",
        latitude=50.45466,
        longitude=30.5238,
        timezone="Europe/Kyiv",
        country="Ukraine",
        country_code="UA",
        region="Kyiv City",
        population=2797553,
    ),
    Location(
        name="Tokyo",
        latitude=35.6895,
        longitude=139.69171,
        timezone="Asia/Tokyo",
        country="Japan",
        country_code="JP",
        region="Tokyo",
        population=8336599,
    ),
    Location(
        name="Paris",
        latitude=48.85341,
        longitude=2.3488,
        timezone="Europe/Paris",
        country="France",
        country_code="FR",
        region="Île-de-France",
        population=2138551,
    ),
    Location(
        name="Paris",
        latitude=33.66094,
        longitude=-95.55551,
        timezone="America/Chicago",
        country="United States",
        country_code="US",
        region="Texas",
        population=24912,
    ),
    Location(
        name="Springfield",
        latitude=39.80172,
        longitude=-89.64371,
        timezone="America/Chicago",
        country="United States",
        country_code="US",
        region="Illinois",
        population=114394,
    ),
    Location(
        name="Springfield",
        latitude=37.21533,
        longitude=-93.29824,
        timezone="America/Chicago",
        country="United States",
        country_code="US",
        region="Missouri",
        population=169176,
    ),
    Location(
        name="Springfield",
        latitude=42.10148,
        longitude=-72.58981,
        timezone="America/New_York",
        country="United States",
        country_code="US",
        region="Massachusetts",
        population=153606,
    ),
)

ALIASES = {
    "warsaw": "warszawa",
    "kiev": "kyiv",
    "киів": "kyiv",
    "krakow": "krakow",
    "cracow": "krakow",
    "tokio": "tokyo",
}


def normalize(name: str) -> str:
    """Case and diacritics folded away, as Open-Meteo's geocoder does: "Pulawy" finds Puławy.

    The Polish "ł" has no decomposition, so it is mapped by hand.
    """
    folded = unicodedata.normalize("NFKD", name.replace("ł", "l").replace("Ł", "L"))
    plain = "".join(char for char in folded if not unicodedata.combining(char)).casefold().strip()
    return ALIASES.get(plain, plain)


def _figure(seed: int, whole_factor: int, tenth_factor: int, base: int, span: int) -> float:
    """A number with a one-digit fraction that is never .0, so it can't pass for a rounded integer."""
    return round(base + (seed * whole_factor) % span + (1 + (seed * tenth_factor) % 9) / 10, 1)


def daily_numbers(day: date) -> tuple[float, float, float, int, float]:
    """(max temp, min temp, precipitation, precipitation chance, wind) for `day`, the same everywhere."""
    seed = day.toordinal()
    # Mixed with large odd multipliers so neighbouring days differ in every figure.
    tmax = _figure(seed, 7919, 104729, -2, 10)
    # Independent of tmax (a difference of two fractions can come out whole), yet always below it.
    tmin = _figure(seed, 15485863, 32452843, -9, 7)
    rain = _figure(seed, 49979687, 67867967, 0, 9)
    chance = 3 + (seed * 179424673) % 94
    wind = _figure(seed, 86028121, 122949823, 6, 20)
    return tmax, tmin, rain, chance, wind


class WorldProvider:
    """A `WeatherProvider` over the frozen world. `forecast_error` makes every forecast call raise it."""

    def __init__(self, *, now: datetime = NOW, forecast_error: Exception | None = None) -> None:
        self._now = now
        self._forecast_error = forecast_error

    async def search_locations(
        self, query: str, *, country_code: str | None = None, count: int = 10, language: str = "en"
    ) -> list[Location]:
        wanted = normalize(query)
        matches = [
            place
            for place in PLACES
            if normalize(place.name) == wanted and (country_code is None or place.country_code == country_code.upper())
        ]
        return sorted(matches, key=lambda place: -(place.population or 0))[:count]

    async def get_forecast(
        self, latitude: float, longitude: float, start_date: date, end_date: date, units: Units = Units.METRIC
    ) -> Forecast:
        if self._forecast_error is not None:
            raise self._forecast_error
        if end_date < start_date:
            raise InvalidRequestError("end_date is before start_date.")
        if (end_date - start_date).days + 1 > MAX_FORECAST_DAYS:
            raise InvalidRequestError(f"At most {MAX_FORECAST_DAYS} days per call.")
        first_served, last_served = forecast_window(self._now.date())
        if start_date < ARCHIVE_EARLIEST or end_date > last_served:
            raise DateOutOfRangeError(
                f"Dates must be between {ARCHIVE_EARLIEST} and {last_served}; asked for {start_date} to {end_date}."
            )
        archive = start_date < first_served
        days = [
            DailyWeather(
                date=day,
                weather_code=3,
                weather="Overcast",
                temperature_max=tmax,
                temperature_min=tmin,
                precipitation_sum=rain,
                precipitation_probability_max=None if archive else chance,
                wind_speed_max=wind,
            )
            for day in (start_date + timedelta(days=offset) for offset in range((end_date - start_date).days + 1))
            for tmax, tmin, rain, chance, wind in [daily_numbers(day)]
        ]
        current = None if archive else self._current(latitude, longitude)
        return Forecast(
            latitude=latitude,
            longitude=longitude,
            timezone="Europe/Warsaw",
            units=UnitLabels(temperature="°C", precipitation="mm", wind_speed="km/h"),
            current=current,
            days=days,
            source="archive" if archive else "forecast",
            fetched_at=self._now,
        )

    def _current(self, latitude: float, longitude: float) -> CurrentConditions:
        return CurrentConditions(
            time=datetime(2026, 12, 9, 0, 30),
            temperature=4.7,
            apparent_temperature=1.9,
            relative_humidity=83,
            precipitation=0.0,
            weather_code=3,
            weather="Overcast",
            wind_speed=17.4,
        )
