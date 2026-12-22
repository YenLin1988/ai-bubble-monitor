"""US stock market (NYSE) trading days and the last finished session.

Standard library only, so the workflow can decide whether a check is due before
installing anything. One-off closures (e.g. a national day of mourning) are not
known here: such a day looks like a session whose prices never arrive.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
# One hour after the regular 16:00 close, so final index values have been published.
FINAL_AFTER = dt.time(17, 0)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return dt.date(year, month, day + 1)


def _observed(day: dt.date) -> dt.date:
    return day + dt.timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


@lru_cache(maxsize=None)
def holidays(year: int) -> frozenset[dt.date]:
    new_year = dt.date(year, 1, 1)
    memorial = dt.date(year, 5, 31)
    days = {
        _nth_weekday(year, 1, 0, 3),   # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),   # Presidents' Day
        _easter(year) - dt.timedelta(days=2),  # Good Friday
        memorial - dt.timedelta(days=memorial.weekday()),
        _observed(dt.date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),   # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(dt.date(year, 12, 25)),
    }
    if new_year.weekday() != 5:  # the NYSE does not close on Friday for a Saturday New Year's Day
        days.add(_observed(new_year))
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))  # Juneteenth
    return frozenset(days)


def is_trading_day(day: dt.date) -> bool:
    return day.weekday() < 5 and day not in holidays(day.year)


def next_trading_day(day: dt.date) -> dt.date:
    day += dt.timedelta(days=1)
    while not is_trading_day(day):
        day += dt.timedelta(days=1)
    return day


def last_closed_session(now: dt.datetime) -> dt.date:
    """Latest trading day whose closing prices are final at ``now`` (timezone-aware)."""
    local = now.astimezone(NEW_YORK)
    day = local.date()
    if local.time() < FINAL_AFTER:
        day -= dt.timedelta(days=1)
    while not is_trading_day(day):
        day -= dt.timedelta(days=1)
    return day


def is_last_session_of_week(day: dt.date) -> bool:
    return next_trading_day(day).isocalendar()[:2] != day.isocalendar()[:2]


def is_last_session_of_month(day: dt.date) -> bool:
    return next_trading_day(day).month != day.month
