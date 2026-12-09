from datetime import UTC, date, datetime

from weather_core.models import CurrentConditions, DailyWeather, Forecast, Location, UnitLabels, Units

# Midday UTC on the day the Open-Meteo fixtures were captured.
FIXTURE_DAY = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


class RecordingSleep:
    """A drop-in for `asyncio.sleep` that returns at once and records each delay."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


PULAWY = Location(
    name="Puławy",
    latitude=51.41655,
    longitude=21.96939,
    timezone="Europe/Warsaw",
    country="Poland",
    country_code="PL",
    region="Lublin",
    population=49759,
)


def make_forecast(start: date, end: date) -> Forecast:
    """A small, fixed forecast with one day per date in the range."""
    days = [
        DailyWeather(
            date=date.fromordinal(ordinal),
            weather_code=3,
            weather="Overcast",
            temperature_max=2.0,
            temperature_min=-1.0,
            precipitation_sum=0.0,
            precipitation_probability_max=10,
            wind_speed_max=20.0,
        )
        for ordinal in range(start.toordinal(), end.toordinal() + 1)
    ]
    return Forecast(
        latitude=51.41,
        longitude=21.97,
        timezone="Europe/Warsaw",
        units=UnitLabels(temperature="°C", precipitation="mm", wind_speed="km/h"),
        current=CurrentConditions(
            time=datetime(2026, 12, 8, 12, 0),
            temperature=1.0,
            apparent_temperature=-3.0,
            relative_humidity=80,
            precipitation=0.0,
            weather_code=3,
            weather="Overcast",
            wind_speed=15.0,
        ),
        days=days,
        source="forecast",
        fetched_at=FIXTURE_DAY,
    )


class FakeWeatherProvider:
    """A `WeatherProvider` that records its calls and either answers from fixed data or raises `error`."""

    def __init__(self, *, error: Exception | None = None, places: list[Location] | None = None) -> None:
        self.error = error
        self.places = [PULAWY] if places is None else places
        self.searches: list[str] = []
        self.forecasts: list[tuple[float, float, date, date, Units]] = []

    async def search_locations(
        self, query: str, *, country_code: str | None = None, count: int = 10, language: str = "en"
    ) -> list[Location]:
        self.searches.append(query)
        return self.places

    async def get_forecast(
        self, latitude: float, longitude: float, start_date: date, end_date: date, units: Units = Units.METRIC
    ) -> Forecast:
        self.forecasts.append((latitude, longitude, start_date, end_date, units))
        if self.error is not None:
            error, self.error = self.error, None  # fail once, so a corrected call can succeed
            raise error
        return make_forecast(start_date, end_date)
