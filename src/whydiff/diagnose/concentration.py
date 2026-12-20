from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from contextlib import suppress

from whydiff import defaults
from whydiff.diagnose.common import _most_common
from whydiff.diagnose.temporal import _ts
from whydiff.model import TIMESTAMP_FAMILIES, Row, TypeFamily
from whydiff.report.models import Diagnosis
from whydiff.security.redact import redact_report_value

_NUMERIC = (TypeFamily.INTEGER, TypeFamily.DECIMAL, TypeFamily.FLOAT)
_ORDERED = (*_NUMERIC, *TIMESTAMP_FAMILIES, TypeFamily.DATE)


def _number(value: str | None, family: TypeFamily) -> float | None:
    """An ordered value as a float, or None for NULL and values that can't be parsed."""
    if value is None:
        return None
    with suppress(ValueError, OverflowError):
        if family in _NUMERIC:
            number = float(value)
            return number if math.isfinite(number) else None
        # Normalized timestamps are UTC or naive; either way, compare as UTC.
        if family in TIMESTAMP_FAMILIES:
            return _ts(value).replace(tzinfo=dt.UTC).timestamp()
        if family is TypeFamily.DATE:
            return float(dt.date.fromisoformat(value).toordinal())
    return None


def _concentration(
    scope: str,
    noun: str,
    names: Sequence[str],
    families: Sequence[TypeFamily],
    n_keys: int,
    affected: list[Row],
    unchanged: Sequence[Row],
) -> list[Diagnosis]:
    found: list[Diagnosis] = []
    n = len(affected)

    # a contiguous range of the key, or a narrow window of an ordered column
    ranged = False
    for i in range(len(names)):
        if families[i] not in _ORDERED or (i < n_keys and n_keys > 1):
            continue
        values = [
            (v, row[i]) for row in affected if (v := _number(row[i], families[i])) is not None
        ]
        others = [v for row in unchanged if (v := _number(row[i], families[i])) is not None]
        if len(values) < n * 0.95 or len(others) < defaults.CONCENTRATION_MIN_ROWS:
            continue
        low, high = min(values), max(values)
        inside = sum(1 for v in others if low[0] <= v <= high[0])
        span = high[0] - low[0]
        whole = max(others) - min(others)
        if inside == 0 and (i < n_keys or (whole > 0 and span <= whole * 0.1)):
            what = "a contiguous range" if i < n_keys else "a narrow window"
            left, right = redact_report_value(low[1]), redact_report_value(high[1])
            found.append(
                Diagnosis(
                    kind="range",
                    scope=scope,
                    column=names[i],
                    rows=n,
                    of_rows=n,
                    message=f"{noun} all have {names[i]} in {left} .. {right}"
                    f" ({what} with no unchanged rows)",
                )
            )
            ranged = True
            break  # the key range is enough; correlated columns add nothing

    # one value of a column that is otherwise spread out
    for i in range(n_keys, len(names)):
        if families[i] in _ORDERED and ranged:
            continue
        top = _most_common([row[i] for row in affected])
        if top is None:
            continue
        value, count = top
        base = sum(1 for row in unchanged if row[i] == value)
        share, base_share = count / n, base / len(unchanged) if unchanged else 1.0
        if share >= 0.9 and base_share <= 0.5 and len(unchanged) >= defaults.CONCENTRATION_MIN_ROWS:
            display_value = redact_report_value(value) if isinstance(value, str) else value
            shown = "NULL" if display_value is None else repr(display_value)
            found.append(
                Diagnosis(
                    kind="concentrated",
                    scope=scope,
                    column=names[i],
                    rows=count,
                    of_rows=n,
                    message=f"{share:.0%} of {noun} have {names[i]} = {shown}"
                    f" (vs {base_share:.0%} of unchanged rows)",
                )
            )
    return found
