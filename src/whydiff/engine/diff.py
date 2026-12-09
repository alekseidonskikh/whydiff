"""Compare two tables that may live in different databases.

1. Schema: match columns by name, harmonize types.
2. Count rows on both sides.
3. Hash every row into one of N buckets by its key and compute, per bucket,
   ``count(*)`` and ``sum(row_hash)`` inside each database. Only these
   checksums leave the database.
4. Bisect: split each differing bucket that is still large into ``factor``
   children (``key_hash % (N * factor)``) and compare their checksums, level
   by level, until segments are small. Each level is one more scan per side,
   so it runs only when it saves downloading more than ``bisection_threshold``
   rows.
5. Download normalized rows only from the differing leaf segments and compare
   them by key: removed, added, changed, and extra copies of matched or paired rows.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from collections import Counter
from collections.abc import Sequence
from functools import partial
from itertools import pairwise
from typing import Any

from whydiff import defaults
from whydiff.connectors.base import Connector, get_columns, resolve_table
from whydiff.constants import MAX_BUCKETS
from whydiff.diagnose import Affected, diagnose
from whydiff.dialects.base import check_filter
from whydiff.engine.hash import _hash_diff
from whydiff.engine.parallel import _both
from whydiff.engine.schema import _diagnosis_family, _prepare_schema
from whydiff.engine.side import _Side
from whydiff.log import get_logger
from whydiff.model import TIMESTAMP_FAMILIES, TableRef, TypeFamily
from whydiff.model import Row as Row
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import (
    ColumnChange,
    Diagnosis,
    DiffResult,
    RowCounts,
    RowSample,
    Status,
)

log = get_logger("engine")

_RowGroup = Row | Counter[Row]


def diff_tables(
    source: Connector,
    source_table: str | TableRef,
    target: Connector,
    target_table: str | TableRef,
    key: Sequence[str],
    *,
    columns: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
    rules: NormalizationRules | None = None,
    where: str | None = None,
    target_where: str | None = None,
    bucket_size: int = defaults.BUCKET_SIZE,
    leaf_size: int = defaults.LEAF_SIZE,
    bisection_factor: int = defaults.BISECTION_FACTOR,
    bisection_threshold: int = defaults.BISECTION_THRESHOLD,
    max_bisection_levels: int = defaults.MAX_BISECTION_LEVELS,
    max_rows: int = defaults.MAX_ROWS,
    sample_limit: int = defaults.SAMPLE_LIMIT,
    count_duplicate_keys: bool = False,
) -> DiffResult:
    """Diff two tables. ``where`` applies to both sides unless ``target_where`` is given.

    Bisection splits differing buckets larger than ``leaf_size`` rows into
    ``bisection_factor`` children per level, at most ``max_bisection_levels``
    levels, and only while the rows it would avoid downloading exceed
    ``bisection_threshold``. ``max_rows`` caps the rows downloaded per side.
    ``count_duplicate_keys`` also counts extra rows per native key over each
    filtered table, using the database's grouping semantics.
    """
    started = time.perf_counter()
    rules = rules or NormalizationRules()
    src_ref = TableRef.parse(source_table) if isinstance(source_table, str) else source_table
    tgt_ref = TableRef.parse(target_table) if isinstance(target_table, str) else target_table
    tgt_where = target_where if target_where is not None else where
    for text in (where, target_where):
        if text:
            check_filter(text)
    if not key:
        raise ValueError("At least one key column is required")
    if bisection_factor < 2:
        raise ValueError("bisection_factor must be at least 2")
    for name, value, least in (
        ("bucket_size", bucket_size, 1),
        ("leaf_size", leaf_size, 1),
        ("max_rows", max_rows, 1),
        ("max_bisection_levels", max_bisection_levels, 0),
        ("sample_limit", sample_limit, 0),
    ):
        if value < least:
            raise ValueError(f"{name} must be at least {least}")
    parallel = source is not target
    conns = (source, target)
    src_ref, tgt_ref = _both(
        parallel,
        partial(resolve_table, source, src_ref, "source table"),
        partial(resolve_table, target, tgt_ref, "target table"),
        conns,
    )
    log.info(
        "diff %s:%s -> %s:%s, key %s",
        source.dialect.name,
        src_ref,
        target.dialect.name,
        tgt_ref,
        ", ".join(key),
    )
    log.debug("normalization: %s", rules.model_dump())

    # 1. schema
    src_cols, tgt_cols = _both(
        parallel,
        lambda: get_columns(source, src_ref, "source columns"),
        lambda: get_columns(target, tgt_ref, "target columns"),
        conns,
    )
    keys, values, schema = _prepare_schema(src_cols, tgt_cols, key, columns, exclude)
    compared = [*keys, *values]
    log.info(
        "schema: %d columns compared, %d only in source, %d only in target, %d type mismatches",
        len(compared),
        len(schema.only_in_source),
        len(schema.only_in_target),
        len(schema.type_mismatches),
    )
    for m in schema.type_mismatches:
        log.info(
            "  %s: %s vs %s, compared as %s", m.column, m.source_type, m.target_type, m.compared_as
        )
    src = _Side(
        "source",
        source,
        src_ref,
        [p.source for p in keys],
        [p.source for p in compared],
        [p.source for p in values],
        where,
    )
    tgt = _Side(
        "target",
        target,
        tgt_ref,
        [p.target for p in keys],
        [p.target for p in compared],
        [p.target for p in values],
        tgt_where,
    )

    # 2. counts
    n_src, n_tgt = _both(parallel, src.count, tgt.count, conns)
    buckets = max(1, min(MAX_BUCKETS, math.ceil(max(n_src, n_tgt) / bucket_size)))
    log.info("rows: %s in source, %s in target", f"{n_src:,}", f"{n_tgt:,}")

    duplicate_src: int | None = None
    duplicate_tgt: int | None = None
    if count_duplicate_keys:
        duplicate_src, duplicate_tgt = _both(
            parallel, src.duplicate_key_rows, tgt.duplicate_key_rows, conns
        )

    rows_src, rows_tgt, stats = _hash_diff(
        src,
        tgt,
        rules,
        parallel=parallel,
        conns=conns,
        buckets=buckets,
        leaf_size=leaf_size,
        bisection_factor=bisection_factor,
        bisection_threshold=bisection_threshold,
        max_bisection_levels=max_bisection_levels,
        max_rows=max_rows,
    )
    truncated = stats.inspected < stats.segments

    result = DiffResult(
        status=Status.IDENTICAL,
        source=f"{source.dialect.name}:{src_ref}",
        target=f"{target.dialect.name}:{tgt_ref}",
        key=[p.name for p in keys],
        where=where,
        target_where=target_where,
        rules=rules,
        schema_diff=schema,
        counts=RowCounts(source=n_src, target=n_tgt),
        duplicate_key_rows_source_total=duplicate_src,
        duplicate_key_rows_target_total=duplicate_tgt,
        buckets=stats,
        truncated=truncated,
        row_comparison=(
            ("partial" if stats.inspected else "not_inspected") if truncated else "complete"
        ),
    )
    names = [p.name for p in compared]
    if stats.inspected:
        families = [_diagnosis_family(p) for p in compared]
        affected = _compare_rows(
            result, rows_src, rows_tgt, len(keys), names, sample_limit, families
        )
        result.diagnoses.extend(diagnose(names, families, len(keys), affected))
    if stats.differing or n_src != n_tgt or schema.differs:
        result.status = Status.DIFFERENT
    result.elapsed_seconds = round(time.perf_counter() - started, 3)
    for label, n in (
        ("source", result.duplicate_keys_source),
        ("target", result.duplicate_keys_target),
    ):
        if n:
            log.warning("%s duplicate keys in inspected %s segments", f"{n:,}", label)
    for d in result.diagnoses:
        log.info("diagnosis: %s%s", f"{d.column}: " if d.column else "", d.message)
    if truncated and not stats.inspected:
        log.info("%s: no rows inspected in %.2fs", result.status.value, result.elapsed_seconds)
    else:
        log.info(
            "%s: %s removed, %s added, %s changed, %s duplicated%s in %.2fs",
            result.status.value,
            f"{result.removed:,}",
            f"{result.added:,}",
            f"{result.changed:,}",
            f"{result.duplicated:,}",
            " (inspected segments only)" if truncated else "",
            result.elapsed_seconds,
        )
    return result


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
            shown = "NULL" if value is None else repr(value)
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
