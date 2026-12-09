"""Date arithmetic for forecast windows. Every function takes `now` explicitly so tests can freeze it."""

from datetime import UTC, date, datetime, timedelta
from functools import cache
from zoneinfo import ZoneInfo, available_timezones

# Open-Meteo's forecast endpoint serves today plus 15 days ahead and 92 days back; older dates come
# from the archive, which starts in 1940.
FORECAST_DAYS_AHEAD = 15
FORECAST_DAYS_BACK = 92
ARCHIVE_EARLIEST = date(1940, 1, 1)


def utc_now() -> datetime:
    return datetime.now(UTC)


def resolve_timezone(name: str | None) -> str:
    """`name` if it is a known IANA timezone, else "UTC". Callers pass untrusted client input here."""
    # `ZoneInfo` reads files named by its argument, so check the name against the bundled list instead.
    return name if name in _known_timezones() else "UTC"


@cache
def _known_timezones() -> frozenset[str]:
    # Scanning the tz database takes milliseconds; do it once per process.
    return frozenset(available_timezones())


def local_today(now: datetime, timezone: str) -> date:
    """The calendar date at `timezone` when it is `now` (an aware datetime) everywhere."""
    return now.astimezone(ZoneInfo(timezone)).date()


def forecast_window(today: date) -> tuple[date, date]:
    """First and last dates the forecast endpoint serves, relative to `today`."""
    return today - timedelta(days=FORECAST_DAYS_BACK), today + timedelta(days=FORECAST_DAYS_AHEAD)
