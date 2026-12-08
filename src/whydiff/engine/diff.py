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
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from typing import Any, TypeVar

from whydiff import defaults
from whydiff.connectors.base import Connector, get_columns, resolve_table, run_query
from whydiff.constants import CHECKSUM_MODULUS, HASH_SPACE, IDS_PER_QUERY, MAX_BUCKETS
from whydiff.diagnose import Affected, diagnose
from whydiff.dialects.base import check_filter
from whydiff.log import get_logger
from whydiff.model import Column, TableRef, TypeFamily
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import (
    BucketStats,
    ColumnChange,
    Diagnosis,
    DiffResult,
    RowCounts,
    RowSample,
    SchemaDiff,
    Status,
    TypeMismatch,
)

log = get_logger("engine")

_NUMERIC_RANK = {TypeFamily.INTEGER: 0, TypeFamily.DECIMAL: 1, TypeFamily.FLOAT: 2}
_TIME = (TypeFamily.TIMESTAMP, TypeFamily.TIMESTAMPTZ)

T = TypeVar("T")
Row = tuple[str | None, ...]
_RowGroup = Row | Counter[Row]


@dataclass(frozen=True)
class _Pair:
    """The same logical column on both sides, with harmonized types."""

    name: str
    source: Column
    target: Column


def _harmonize(src: Column, tgt: Column) -> tuple[Column, Column, bool]:
    """Return columns normalized the same way, and whether the types differed."""
    if src.family is tgt.family:
        if src.family is TypeFamily.DECIMAL and src.scale != tgt.scale:
            # decimals are compared without trailing zeros, so the scale is only reported
            return src, tgt, True
        if src.family is TypeFamily.FLOAT and src.precision != tgt.precision:
            # a single and a double compare as singles; as doubles nearly every row
            # would differ by the rounding of the single side
            narrow = min(p for p in (src.precision, tgt.precision) if p is not None)
            return replace(src, precision=narrow), replace(tgt, precision=narrow), True
        return src, tgt, False
    if src.family in _NUMERIC_RANK and tgt.family in _NUMERIC_RANK:
        wide = max(src.family, tgt.family, key=lambda f: _NUMERIC_RANK[f])
        precisions = [c.precision for c in (src, tgt) if c.precision is not None]
        precision = min(precisions) if wide is TypeFamily.FLOAT and precisions else None
        return (
            replace(src, family=wide, precision=precision),
            replace(tgt, family=wide, precision=precision),
            True,
        )
    return src, tgt, True


def _diagnosis_family(pair: _Pair) -> TypeFamily:
    """Family to diagnose a column pair as, or OTHER if the sides can't be compared."""
    src, tgt = pair.source.family, pair.target.family
    if src is tgt:
        return src
    if src in _TIME and tgt in _TIME:  # both normalize to the same text, timestamptz in UTC
        return TypeFamily.TIMESTAMP
    return TypeFamily.OTHER


def _resolve_name(name: str, aliases: Sequence[tuple[str, ...]]) -> int | None:
    """Resolve an exact name first, then an unambiguous case-insensitive alias."""
    matches = [i for i, names in enumerate(aliases) if name in names]
    if not matches:
        lname = name.lower()
        matches = [i for i, names in enumerate(aliases) if any(n.lower() == lname for n in names)]
    if len(matches) > 1:
        raise LookupError(
            f"Column {name!r} matches several columns that differ only in case; "
            "write the name with the exact case"
        )
    return matches[0] if matches else None


def _match_columns(
    source: list[Column],
    target: list[Column],
    wanted: Sequence[str] | None,
    exclude: set[str],
    *,
    key: Sequence[str] = (),
) -> tuple[list[_Pair], SchemaDiff]:
    """Pair columns by exact name, then by a unique case-insensitive match.

    A selection or exclusion can name either side of a pair. Ignored columns
    do not count as a schema difference even if only one side has them.
    """
    target_by_name = {c.name: c for c in target}
    matches = {c.name: target_by_name[c.name] for c in source if c.name in target_by_name}
    exact_targets = {c.name for c in matches.values()}
    source_groups: dict[str, list[Column]] = {}
    target_groups: dict[str, list[Column]] = {}
    for c in source:
        if c.name not in matches:
            source_groups.setdefault(c.name.lower(), []).append(c)
    for c in target:
        if c.name not in exact_targets:
            target_groups.setdefault(c.name.lower(), []).append(c)
    ambiguous: set[str] = set()
    for lname, group in source_groups.items():
        candidates = target_groups.get(lname, [])
        if not candidates:
            continue
        if len(group) == len(candidates) == 1:
            matches[group[0].name] = candidates[0]
        else:
            ambiguous.update(c.name for c in (*group, *candidates))

    # Keep unmatched columns in the name lookup so an exact name cannot
    # accidentally select a different, paired column with the same lowercase name.
    matched_targets = {c.name for c in matches.values()}
    entries: list[tuple[Column | None, Column | None]] = [(c, matches.get(c.name)) for c in source]
    entries.extend((None, c) for c in target if c.name not in matched_targets)
    aliases = [tuple(c.name for c in entry if c is not None) for entry in entries]
    excluded_ids: set[int] = set()
    unknown: list[str] = []
    for name in sorted(exclude):
        index = _resolve_name(name, aliases)
        if index is None:
            unknown.append(name)
        else:
            excluded_ids.add(index)
    if unknown:
        raise LookupError(f"Excluded columns not found in either table: {unknown}")
    key_ids = [_resolve_name(name, aliases) for name in key]
    if excluded_ids.intersection(key_ids):
        raise ValueError("Key columns cannot be excluded")
    wanted_by_name = {name: _resolve_name(name, aliases) for name in wanted or ()}
    wanted_ids = set(wanted_by_name.values())

    pairs: list[_Pair] = []
    mismatches: list[TypeMismatch] = []
    only_in_source: list[str] = []
    only_in_target: list[str] = []
    paired_ids: set[int] = set()
    for i, (src, tgt) in enumerate(entries):
        if i in excluded_ids or (wanted is not None and i not in wanted_ids):
            continue
        if ambiguous.intersection(aliases[i]):
            names = sorted(name for name in ambiguous if name.lower() == aliases[i][0].lower())
            raise LookupError(
                f"Columns {names} cannot be paired unambiguously; "
                "exclude them with --exclude or select other columns with --columns"
            )
        if src is None:
            assert tgt is not None
            only_in_target.append(tgt.name)
            continue
        if tgt is None:
            only_in_source.append(src.name)
            continue
        paired_ids.add(i)
        s, t, differed = _harmonize(src, tgt)
        if differed:
            mismatches.append(
                TypeMismatch(
                    column=src.name,
                    source_type=src.native_type,
                    target_type=tgt.native_type,
                    compared_as=(
                        s.family.value
                        if s.family is t.family
                        else f"{s.family.value} vs {t.family.value}"
                    ),
                )
            )
        pairs.append(_Pair(src.name, s, t))
    missing_keys = [name for name, i in zip(key, key_ids, strict=True) if i not in paired_ids]
    if missing_keys:
        raise LookupError(f"Key columns not found in both tables: {missing_keys}")
    if len(set(key_ids)) != len(key_ids):
        raise ValueError("Key columns must be distinct")
    missing = sorted(name for name, i in wanted_by_name.items() if i not in paired_ids)
    if missing:
        raise LookupError(f"Columns not found in both tables: {missing}")
    schema = SchemaDiff(
        compared_columns=[p.name for p in pairs],
        only_in_source=only_in_source,
        only_in_target=only_in_target,
        type_mismatches=mismatches,
    )
    return pairs, schema


def _cancel(*conns: object) -> None:
    """Stop running queries; connectors without ``cancel()`` are left to finish."""
    for conn in conns:
        cancel = getattr(conn, "cancel", None)
        if cancel is not None:
            try:
                cancel()
            except Exception:
                log.debug("cancel failed", exc_info=True)


def _both(parallel: bool, left: Any, right: Any, conns: Sequence[object] = ()) -> tuple[Any, Any]:
    """Run two queries, one per side, at the same time when the sides differ.

    If one fails, or Ctrl+C arrives while waiting, the other query is cancelled:
    leaving the pool waits for its threads, which would otherwise mean waiting
    for a long scan to finish.
    """
    if not parallel:
        return left(), right()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(left), pool.submit(right)
        try:
            done, _ = wait((a, b), return_when=FIRST_EXCEPTION)
            for future in (a, b):
                if future in done:
                    future.result()
            return a.result(), b.result()
        except BaseException:
            a.cancel()
            b.cancel()
            _cancel(*conns)
            raise


def _chunks(items: Sequence[T], size: int) -> Iterable[Sequence[T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


@dataclass(frozen=True)
class _Side:
    """One table to compare, with its columns resolved and harmonized."""

    name: str  # "source" or "target", for logs
    conn: Connector
    table: TableRef
    keys: list[Column]
    columns: list[Column]  # keys + compared values, for checksums
    values: list[Column]  # compared values only, for downloaded rows
    where: str | None

    def checksums(
        self, rules: NormalizationRules, modulus: int, parent: tuple[int, Sequence[int]] | None
    ) -> dict[int, tuple[int, int]]:
        d = self.conn.dialect
        result: dict[int, tuple[int, int]] = {}
        parents: Iterable[tuple[int, Sequence[int]] | None] = (
            [None]
            if parent is None
            else [(parent[0], ids) for ids in _chunks(parent[1], IDS_PER_QUERY)]
        )
        for p in parents:
            sql = d.segment_checksums_query(
                self.table, self.keys, self.columns, rules, modulus, self.where, p
            )
            rows = run_query(self.conn, sql, f"{self.name} checksums % {modulus}")
            result.update({int(b): (int(n), int(h) % CHECKSUM_MODULUS) for b, n, h in rows})
        return result

    def duplicate_key_rows(self) -> int:
        """Extra rows per native key over the filtered table, including NULL keys."""
        d = self.conn.dialect
        keys = ", ".join(d.quote_ident(c.name) for c in self.keys)
        where = f" where ({self.where})" if self.where else ""
        sql = (
            f"select coalesce(sum(n - 1), 0) from (select count(*) as n "
            f"from {d.table_sql(self.table)}{where} group by {keys}) grouped"
        )
        return int(run_query(self.conn, sql, f"{self.name} duplicate key rows")[0][0])

    def rows(self, rules: NormalizationRules, segments: Sequence[_Segment]) -> list[Row]:
        d = self.conn.dialect
        by_modulus: dict[int, list[_Segment]] = {}
        for seg in segments:
            by_modulus.setdefault(seg.modulus, []).append(seg)
        rows: list[Row] = []
        for modulus, group in sorted(by_modulus.items()):
            for chunk in _chunks(group, IDS_PER_QUERY):
                ids = [seg.id for seg in chunk]
                expected = sum(
                    seg.source_size if self.name == "source" else seg.target_size for seg in chunk
                )
                sql = d.segment_rows_query(
                    self.table, self.keys, self.values, rules, modulus, ids, self.where
                )
                label = f"{self.name} rows % {modulus}"
                fetched: Sequence[Sequence[Any]]
                if expected == 0:
                    # LIMIT 0 would hide a newly inserted row. Fetch only a count.
                    count_sql = f"select count(*) from ({sql} limit 1) bounded"
                    count = run_query(self.conn, count_sql, label)
                    changed = int(count[0][0]) != 0
                    fetched = []
                else:
                    # Count one extra row in the database without downloading it.
                    sql = (
                        "select bounded.*, count(*) over () "
                        f"from ({sql} limit {expected + 1}) bounded limit {expected}"
                    )
                    fetched = run_query(self.conn, sql, label)
                    changed = len(fetched) != expected or (
                        bool(fetched) and int(fetched[0][-1]) != expected
                    )
                if changed:
                    raise RuntimeError(
                        f"{self.name} row count changed since checksums; "
                        "the table may have changed or the filter may be non-deterministic. "
                        "Use a consistent snapshot (without --no-snapshot) and a stable filter"
                    )
                rows.extend(tuple(None if v is None else str(v) for v in r[:-1]) for r in fetched)
        return rows


@dataclass(frozen=True)
class _Segment:
    """Rows whose ``key_hash % modulus == id``."""

    modulus: int
    id: int
    source_size: int
    target_size: int

    @property
    def size(self) -> int:
        return max(self.source_size, self.target_size)


def _differing(
    modulus: int, a: dict[int, tuple[int, int]], b: dict[int, tuple[int, int]]
) -> list[_Segment]:
    empty = (0, 0)
    return [
        _Segment(modulus, s, a.get(s, empty)[0], b.get(s, empty)[0])
        for s in sorted(a.keys() | b.keys())
        if a.get(s, empty) != b.get(s, empty)
    ]


def _select_segments(segments: Sequence[_Segment], max_rows: int) -> list[_Segment]:
    """Only download complete segments within the budget on each side."""
    selected: list[_Segment] = []
    source_budget = target_budget = 0
    for seg in segments:
        if source_budget + seg.source_size > max_rows or target_budget + seg.target_size > max_rows:
            continue
        selected.append(seg)
        source_budget += seg.source_size
        target_budget += seg.target_size
    return selected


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
    # key columns are always compared, so naming them in ``columns`` is harmless
    wanted = [*key, *columns] if columns else None
    all_pairs, schema = _match_columns(src_cols, tgt_cols, wanted, set(exclude), key=key)
    aliases = [(p.source.name, p.target.name) for p in all_pairs]
    keys: list[_Pair] = []
    for name in key:
        index = _resolve_name(name, aliases)
        assert index is not None  # validated by _match_columns
        keys.append(all_pairs[index])
    key_names = {p.name for p in keys}
    values = [p for p in all_pairs if p.name not in key_names]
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
    sd, td = source.dialect, target.dialect
    n_src, n_tgt = _both(
        parallel,
        lambda: int(run_query(source, sd.count_query(src_ref, where), "source count")[0][0]),
        lambda: int(run_query(target, td.count_query(tgt_ref, tgt_where), "target count")[0][0]),
        conns,
    )
    buckets = max(1, min(MAX_BUCKETS, math.ceil(max(n_src, n_tgt) / bucket_size)))
    log.info("rows: %s in source, %s in target", f"{n_src:,}", f"{n_tgt:,}")

    duplicate_src: int | None = None
    duplicate_tgt: int | None = None
    if count_duplicate_keys:
        duplicate_src, duplicate_tgt = _both(
            parallel, src.duplicate_key_rows, tgt.duplicate_key_rows, conns
        )

    # 3. bucket checksums
    first = _differing(
        buckets,
        *_both(
            parallel,
            lambda: src.checksums(rules, buckets, None),
            lambda: tgt.checksums(rules, buckets, None),
            conns,
        ),
    )
    log.info(
        "pass 1: %s of %s buckets differ (%s rows)",
        f"{len(first):,}",
        f"{buckets:,}",
        f"{sum(seg.size for seg in first):,}",
    )

    # 4. bisection
    leaves: list[_Segment] = []
    current, modulus, levels = first, buckets, 0
    isolating = True  # did the last split leave most children equal?
    while current:
        large = [seg for seg in current if seg.size > leaf_size]
        leaves.extend(seg for seg in current if seg.size <= leaf_size)
        large_rows = sum(seg.size for seg in large)
        stop = (
            "no segment above leaf size"
            if not large
            else f"level limit {max_bisection_levels} reached"
            if levels >= max_bisection_levels
            else "hash space exhausted"
            if modulus * bisection_factor > HASH_SPACE
            else "most children of the last split still differ"
            if not isolating
            else f"{large_rows:,} rows to fetch, not above threshold {bisection_threshold:,}"
            if large_rows <= bisection_threshold
            else None
        )
        if stop:
            leaves.extend(large)
            if large or levels:
                log.info("bisection stops: %s", stop)
            break
        parent = (modulus, [seg.id for seg in large])
        modulus *= bisection_factor
        current = _differing(
            modulus,
            *_both(
                parallel,
                partial(src.checksums, rules, modulus, parent),
                partial(tgt.checksums, rules, modulus, parent),
                conns,
            ),
        )
        levels += 1
        children = len(large) * bisection_factor
        isolating = len(current) <= children * defaults.BISECTION_MAX_DIFFERING_SHARE
        log.info(
            "bisection level %d: %s segments split into %s, %s differ (%s rows)",
            levels,
            f"{len(large):,}",
            f"{len(large) * bisection_factor:,}",
            f"{len(current):,}",
            f"{sum(seg.size for seg in current):,}",
        )

    # 5. download within the row budget, then compare row by row
    selected = _select_segments(leaves, max_rows)
    truncated = len(selected) < len(leaves)
    smallest = min((seg.size for seg in leaves), default=None)
    if truncated:
        log.warning(
            "row budget of %s rows reached: inspecting %s of %s differing segments",
            f"{max_rows:,}",
            f"{len(selected):,}",
            f"{len(leaves):,}",
        )
        if not selected:
            log.warning(
                "no differing segments inspected; increase --max-rows to at least %s",
                smallest,
            )
        else:
            log.warning("counts and diagnoses cover inspected segments only; may be biased")
    rows_src, rows_tgt = _both(
        parallel, lambda: src.rows(rules, selected), lambda: tgt.rows(rules, selected), conns
    )
    if selected:
        log.info(
            "fetched %s rows from %s segments",
            f"{len(rows_src) + len(rows_tgt):,}",
            f"{len(selected):,}",
        )

    result = DiffResult(
        status=Status.IDENTICAL,
        source=f"{sd.name}:{src_ref}",
        target=f"{td.name}:{tgt_ref}",
        key=[p.name for p in keys],
        where=where,
        target_where=target_where,
        rules=rules,
        schema_diff=schema,
        counts=RowCounts(source=n_src, target=n_tgt),
        duplicate_key_rows_source_total=duplicate_src,
        duplicate_key_rows_target_total=duplicate_tgt,
        buckets=BucketStats(
            total=buckets,
            differing=len(first),
            bisection_levels=levels,
            segments=len(leaves),
            inspected=len(selected),
            rows_downloaded=len(rows_src) + len(rows_tgt),
            row_budget=max_rows,
            smallest_differing_segment=smallest,
        ),
        truncated=truncated,
        row_comparison=("partial" if selected else "not_inspected") if truncated else "complete",
    )
    names = [p.name for p in compared]
    if selected:
        families = [_diagnosis_family(p) for p in compared]
        affected = _compare_rows(
            result, rows_src, rows_tgt, len(keys), names, sample_limit, families
        )
        result.diagnoses.extend(diagnose(names, families, len(keys), affected))
    if first or n_src != n_tgt or schema.differs:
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
    if truncated and not selected:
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
        i for i in range(n_keys, len(families)) if families[i] in (*_TIME, TypeFamily.DATE)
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
