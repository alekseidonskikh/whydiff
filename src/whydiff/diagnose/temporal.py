from __future__ import annotations

import datetime as dt
import re

from whydiff.diagnose.common import Pair, _count, _most_common

# These v2 tokens are outside the legacy timestamp renderer's output.
_V2_TIMESTAMP = re.compile(r"^[+-][0-9]{7}-|\.[0-9]{7,9}$|Z$")


def _legacy_timestamp_pair(x: str, y: str) -> bool:
    return _V2_TIMESTAMP.search(x) is None and _V2_TIMESTAMP.search(y) is None


def _ts(value: str) -> dt.datetime:
    # normalized timestamps keep 0..6 fractional digits; fromisoformat takes any
    return dt.datetime.fromisoformat(value)


def _fmt_delta(delta: dt.timedelta) -> str:
    sign = "-" if delta < dt.timedelta(0) else "+"
    delta = abs(delta)
    hours, rest = divmod(delta.seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    text = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    if delta.microseconds:
        text += f".{delta.microseconds:06d}".rstrip("0")
    if delta.days:
        text = f"{delta.days} day{'s' if delta.days != 1 else ''} {text}"
    return sign + text


def _time_shift(pairs: list[Pair]) -> tuple[int, str, str] | None:
    deltas: list[object] = []
    for x, y in pairs:
        if x is not None and y is not None and _legacy_timestamp_pair(x, y):
            deltas.append(_ts(y) - _ts(x))
    top = _most_common(deltas)
    if top is None:
        return None
    delta, n = top
    assert isinstance(delta, dt.timedelta)
    text = f"shifted by exactly {_fmt_delta(delta)}"
    whole_hours = delta.microseconds == 0 and delta.seconds % 1800 == 0
    if whole_hours and abs(delta) <= dt.timedelta(hours=14):
        return n, "timezone", f"{text} -> likely a time zone mismatch"
    if delta.microseconds == 0 and delta.seconds == 0:
        return n, "time_shift", f"{text} -> likely an off-by-days error"
    return n, "time_shift", text


def _time_precision(pairs: list[Pair]) -> tuple[int, str, str] | None:
    # the largest number of digits that explains the most rows is what the target kept
    best: tuple[int, str, str] | None = None
    for digits in range(0, 6):
        width = 19 if digits == 0 else 20 + digits

        def truncated(x: str, y: str, width: int = width) -> bool:
            return (
                _legacy_timestamp_pair(x, y)
                and x[:width] == y[:width]
                and set(y[width:].lstrip(".")) <= {"0"}
            )

        n = _count(pairs, truncated)
        if n and (best is None or n >= best[0]):
            best = (
                n,
                "time_precision",
                f"target keeps {digits} fractional second digits"
                f" -> --timestamp-precision {digits} would make them equal",
            )
    return best


def _date_shift(pairs: list[Pair]) -> tuple[int, str, str] | None:
    days: list[object] = []
    for x, y in pairs:
        if x is not None and y is not None:
            days.append((dt.date.fromisoformat(y) - dt.date.fromisoformat(x)).days)
    top = _most_common(days)
    if top is None:
        return None
    d, n = top
    assert isinstance(d, int)
    return n, "date_shift", f"shifted by exactly {d:+d} day{'s' if abs(d) != 1 else ''}"
