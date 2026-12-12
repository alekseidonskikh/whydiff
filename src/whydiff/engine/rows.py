"""Compare normalized rows by key and multiplicity, without database access."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from whydiff import defaults
from whydiff.diagnose import Affected
from whydiff.model import TIMESTAMP_FAMILIES, Row, TypeFamily
from whydiff.report.models import ColumnChange, Diagnosis, DiffResult, RowSample
from whydiff.security.redact import redact_report_value

_RowGroup = Row | Counter[Row]


def _index(rows: list[Row], n_keys: int) -> tuple[dict[Row, _RowGroup], int]:
    # Most keys are unique. Allocate a counter only when a key repeats.
    index: dict[Row, _RowGroup] = {}
    duplicates = 0
    for row in rows:
        key = row[:n_keys]
        previous = index.get(key)
        if previous is None:
            index[key] = row
        elif isinstance(previous, Counter):
            previous[row] += 1
        else:
            index[key] = Counter((previous, row))
            duplicates += 1
    return index, duplicates


def _counts(group: _RowGroup | None) -> Counter[Row]:
    if isinstance(group, Counter):
        return group
    if group is None:
        return Counter()
    return Counter((group,))


def _row_order(row: Row) -> tuple[tuple[bool, str], ...]:
    return tuple((value is not None, value or "") for value in row)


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
    groups: dict[Row, _RowGroup],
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


def _compare_rows(
    result: DiffResult,
    rows_src: list[Row],
    rows_tgt: list[Row],
    n_keys: int,
    names: list[str],
    sample_limit: int,
    families: Sequence[TypeFamily],
) -> Affected:
    """Compare multisets; pair remaining distinct rows in canonical order, not by history."""
    src, result.duplicate_keys_source = _index(rows_src, n_keys)
    tgt, result.duplicate_keys_target = _index(rows_tgt, n_keys)
    per_column: Counter[str] = Counter()
    samples: dict[str, list[RowSample]] = {
        "removed": [],
        "added": [],
        "changed": [],
        "duplicated": [],
    }

    def as_dict(row: Row) -> dict[str, str | None]:
        return dict(zip(names, row, strict=True))

    def keep(kind: str, k: Row, **fields: Any) -> None:
        samples[kind].append(
            RowSample(kind=kind, key=dict(zip(names[:n_keys], k, strict=True)), **fields)
        )

    removed: list[Row] = []
    added: list[Row] = []
    changed_rows: list[tuple[Row, Row]] = []
    unchanged: list[Row] = []
    extra_src: Counter[Row] = Counter()
    extra_tgt: Counter[Row] = Counter()

    def record_change(k: Row, a: Row, b: Row, *, ambiguous: bool = False) -> None:
        changed = [names[i] for i in range(n_keys, len(names)) if a[i] != b[i]]
        result.changed += 1
        per_column.update(changed)
        if len(samples["changed"]) < sample_limit:
            keep("changed", k, source=as_dict(a), target=as_dict(b), changed_columns=changed)
        if not ambiguous:
            changed_rows.append((a, b))

    def record_removed(k: Row, row: Row, *, ambiguous: bool = False) -> None:
        result.removed += 1
        if len(samples["removed"]) < sample_limit:
            keep("removed", k, source=as_dict(row))
        if not ambiguous:
            removed.append(row)

    def record_added(k: Row, row: Row, *, ambiguous: bool = False) -> None:
        result.added += 1
        if len(samples["added"]) < sample_limit:
            keep("added", k, target=as_dict(row))
        if not ambiguous:
            added.append(row)

    def record_duplicate(k: Row, row: Row, a_count: int, b_count: int, n: int) -> None:
        result.duplicated += n
        extra = extra_src if a_count > b_count else extra_tgt
        extra[row] += n
        if len(samples["duplicated"]) < sample_limit:
            keep(
                "duplicated",
                k,
                source=as_dict(row) if a_count else None,
                target=as_dict(row) if b_count else None,
                source_count=a_count,
                target_count=b_count,
                extra_copies=n,
            )

    for k in sorted(src.keys() | tgt.keys(), key=_row_order):
        left_group = src.get(k)
        right_group = tgt.get(k)
        if not isinstance(left_group, Counter) and not isinstance(right_group, Counter):
            if left_group is None:
                assert right_group is not None
                record_added(k, right_group)
            elif right_group is None:
                record_removed(k, left_group)
            elif left_group == right_group:
                unchanged.append(left_group)
            else:
                record_change(k, left_group, right_group)
            continue
        left, right = _counts(left_group), _counts(right_group)
        shared = left.keys() & right.keys()
        for row in sorted(shared, key=_row_order):
            a_count, b_count = left[row], right[row]
            unchanged.extend([row] * min(a_count, b_count))
            if a_count != b_count:
                record_duplicate(k, row, a_count, b_count, abs(a_count - b_count))

        # All copies of shared rows have been accounted for. The rest are
        # paired in a stable order; these pairs do not establish update history.
        left_only = left.keys() - shared
        right_only = right.keys() - shared
        a_rows = [row for row in sorted(left_only, key=_row_order) for _ in range(left[row])]
        b_rows = [row for row in sorted(right_only, key=_row_order) for _ in range(right[row])]
        paired = min(len(a_rows), len(b_rows))
        ambiguous = len(left_only) > 1 or len(right_only) > 1
        if paired and ambiguous:
            result.paired_duplicate_rows += paired
        for a, b in zip(a_rows[:paired], b_rows[:paired], strict=True):
            record_change(k, a, b, ambiguous=ambiguous)
        # Copies of a row already paired as changed are surplus, not removals
        # or additions. Completely unpaired values still count as missing rows.
        paired_left = set(a_rows[:paired])
        paired_right = set(b_rows[:paired])
        for row, n in Counter(a_rows[paired:]).items():
            if row in paired_left:
                record_duplicate(k, row, left[row], 0, n)
            else:
                for _ in range(n):
                    record_removed(k, row, ambiguous=bool(paired and ambiguous))
        for row, n in Counter(b_rows[paired:]).items():
            if row in paired_right:
                record_duplicate(k, row, 0, right[row], n)
            else:
                for _ in range(n):
                    record_added(k, row, ambiguous=bool(paired and ambiguous))

    result.duplicated_source = extra_src.total()
    result.duplicated_target = extra_tgt.total()
    for groups, side, count in (
        (src, "source", result.duplicate_keys_source),
        (tgt, "target", result.duplicate_keys_target),
    ):
        finding = _duplicate_key_diagnosis(groups, names, families, n_keys, side, count)
        if finding is not None:
            result.diagnoses.append(finding)
    result.diagnoses.extend(_duplicate_row_diagnoses(extra_src, unchanged, names, n_keys, "source"))
    result.diagnoses.extend(_duplicate_row_diagnoses(extra_tgt, unchanged, names, n_keys, "target"))
    result.column_changes = [
        ColumnChange(column=c, rows_changed=n) for c, n in per_column.most_common()
    ]
    result.samples = [
        *samples["removed"],
        *samples["added"],
        *samples["changed"],
        *samples["duplicated"],
    ]
    return Affected(changed=changed_rows, removed=removed, added=added, unchanged=unchanged)
