"""Independent temporal reference over validated native days and ticks."""

from __future__ import annotations

from bisect import bisect_right
from enum import Enum
from typing import TypeAlias


class TemporalEpoch(Enum):
    UNIX = 1970
    POSTGRES = 2000


class TemporalInfinity(Enum):
    NEGATIVE = b"-infinity"
    POSITIVE = b"infinity"


TemporalValue: TypeAlias = int | TemporalInfinity | None

_COMMON_MONTH_STARTS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
_LEAP_MONTH_STARTS = (0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335)


def _years_to_days(years: int) -> int:
    return years * 365 + years // 4 - years // 100 + years // 400


_YEAR_STARTS = tuple(_years_to_days(years) for years in range(401))


def _calendar_date(days: int, epoch: TemporalEpoch) -> str:
    # Each January-based cycle starts with calendar year 1, 401, and so on.
    ordinal = days + _years_to_days(epoch.value - 1)
    cycle, within_cycle = divmod(ordinal, _YEAR_STARTS[-1])
    year_offset = bisect_right(_YEAR_STARTS, within_cycle) - 1
    year = cycle * 400 + year_offset + 1
    day_of_year = within_cycle - _YEAR_STARTS[year_offset]
    leap = _YEAR_STARTS[year_offset + 1] - _YEAR_STARTS[year_offset] == 366
    month_starts = _LEAP_MONTH_STARTS if leap else _COMMON_MONTH_STARTS
    month = bisect_right(month_starts, day_of_year)
    day = day_of_year - month_starts[month - 1] + 1
    if not -9_999_999 <= year <= 9_999_999:
        raise ValueError("Year exceeds the temporal canonical format")
    year_text = f"{year:04d}" if 1 <= year <= 9999 else f"{year:+08d}"
    return f"{year_text}-{month:02d}-{day:02d}"


def canonical_date(value: TemporalValue, epoch: TemporalEpoch) -> bytes | None:
    """Format a date from signed days relative to its native epoch."""
    if value is None:
        return None
    if isinstance(value, TemporalInfinity):
        return value.value
    if type(value) is not int:
        raise TypeError("Expected integer native days")
    return _calendar_date(value, epoch).encode("ascii")


def canonical_timestamp(
    value: TemporalValue,
    epoch: TemporalEpoch,
    native_digits: int,
    precision: int | None = None,
    *,
    utc: bool = False,
) -> bytes | None:
    """Format native ticks as wall time or as a UTC instant."""
    if type(native_digits) is not int or not 0 <= native_digits <= 9:
        raise ValueError("Invalid native timestamp tick precision")
    if precision is not None and (type(precision) is not int or not 0 <= precision <= 9):
        raise ValueError("Invalid timestamp precision")
    if value is None:
        return None
    if isinstance(value, TemporalInfinity):
        return value.value
    if type(value) is not int:
        raise TypeError("Expected integer native timestamp ticks")

    ticks_per_second = 10**native_digits
    days, ticks = divmod(value, 86_400 * ticks_per_second)
    seconds, fraction = divmod(ticks, ticks_per_second)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    p = 9 if precision is None else precision
    nanos = fraction * 10 ** (9 - native_digits)
    suffix = f".{nanos:09d}"[: p + 1] if p else ""
    zone = "Z" if utc else ""
    date = _calendar_date(days, epoch)
    return f"{date}T{hours:02d}:{minutes:02d}:{seconds:02d}{suffix}{zone}".encode("ascii")
