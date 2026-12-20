"""Diagnose repeated keys and surplus copies in already compared rows."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise

from whydiff import defaults
from whydiff.model import TIMESTAMP_FAMILIES, Row, TypeFamily
from whydiff.report.models import Diagnosis
from whydiff.security.redact import redact_report_value


def _interval_columns(rows: Counter[Row], families: Sequence[TypeFamily], n_keys: int) -> bool:
    """Only suggest versioned data if distinct rows have disjoint time intervals."""
    time_columns = [
        i
        for i in range(n_keys, len(families))
        if families[i] in (*TIMESTAMP_FAMILIES, TypeFamily.DATE)
    ]
    for start in time_columns:
        for end in time_columns:
            if start == end or families[start] is not families[end]:
                continue
            intervals: list[tuple[dt.datetime, dt.datetime | None]] = []
            for row in rows:
                left, right = row[start], row[end]
                if left is None:
                    break
                try:
                    low = dt.datetime.fromisoformat(left)
                    high = (
                        dt.datetime.fromisoformat(right)
                        if right is not None and right != "infinity"
                        else None
                    )
                    if high is not None and low >= high:
                        break
                except (ValueError, TypeError):
                    break
                intervals.append((low, high))
            if len(intervals) != len(rows):
                continue
            try:
                intervals.sort(key=lambda pair: pair[0])
                if all(
                    high is not None and high <= next_low
                    for (_, high), (next_low, _) in pairwise(intervals)
                ):
                    return True
            except TypeError:
                # Mixed aware and naive timestamps are not a usable interval.
                continue
    return False


def _duplicate_key_diagnosis(
    groups: Mapping[Row, Row | Counter[Row]],
    names: Sequence[str],
    families: Sequence[TypeFamily],
    n_keys: int,
    side: str,
    duplicate_keys: int,
) -> Diagnosis | None:
    count = 0
    columns: set[str] = set()
    versioned = 0
    for rows in groups.values():
        if not isinstance(rows, Counter) or len(rows) <= 1:
            continue
        count += 1
        columns.update(
            names[i] for i in range(n_keys, len(names)) if len({row[i] for row in rows}) > 1
        )
        if _interval_columns(rows, families, n_keys):
            versioned += 1
    if not count:
        return None
    message = (
        f"{side} has multiple distinct rows per key; check deduplication or the key. "
        f"Columns that vary within a key: {', '.join(sorted(columns))}"
    )
    if versioned:
        message += (
            f"; {versioned:,} keys have rows resembling non-overlapping time intervals "
            "(possible SCD2 history; --scd2 is planned)"
        )
    return Diagnosis(
        kind="duplicate_keys",
        scope=f"{side} duplicate keys",
        rows=count,
        of_rows=duplicate_keys,
        message=message,
    )


def _duplicate_row_diagnoses(
    extra: Counter[Row], common: Sequence[Row], names: Sequence[str], n_keys: int, side: str
) -> list[Diagnosis]:
    count = extra.total()
    if not count:
        return []
    scope = f"{side} extra copies"
    message = f"{side} has extra copies of matched or paired rows"
    if count >= defaults.DIAGNOSIS_MIN_ROWS:
        message += "; possible repeated load"
    found = [
        Diagnosis(
            kind="duplicate_rows",
            scope=scope,
            rows=count,
            of_rows=count,
            message=message,
        )
    ]
    if count < defaults.CONCENTRATION_MIN_ROWS or len(common) < defaults.CONCENTRATION_MIN_ROWS:
        return found
    for i in range(n_keys, len(names)):
        values: Counter[str | None] = Counter()
        for row, n in extra.items():
            values[row[i]] += n
        value, n = min(values.items(), key=lambda item: (-item[1], repr(item[0])))
        share = n / count
        background = sum(row[i] == value for row in common) / len(common)
        if (
            share >= defaults.DIAGNOSIS_MIN_SHARE
            and background <= defaults.CONCENTRATION_MAX_BASE_SHARE
        ):
            shown = "NULL" if value is None else repr(redact_report_value(value))
            found.append(
                Diagnosis(
                    kind="concentrated",
                    scope=scope,
                    column=names[i],
                    rows=n,
                    of_rows=count,
                    message=f"{share:.0%} of {scope} have {names[i]} = {shown}"
                    f" (vs {background:.0%} of matching rows)",
                )
            )
    return found
