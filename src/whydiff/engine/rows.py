"""Compare normalized rows by key and multiplicity, without database access."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from whydiff.diagnose import Affected
from whydiff.diagnose.duplicates import _duplicate_key_diagnosis, _duplicate_row_diagnoses
from whydiff.model import Row, TypeFamily
from whydiff.report.models import ColumnChange, DiffResult, RowSample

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

    # Finish duplicate diagnosis here so the key groups can be released before value diagnosis.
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
