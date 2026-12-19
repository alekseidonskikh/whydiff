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

import math
import time
from collections.abc import Sequence
from functools import partial
from logging import INFO, WARNING

from whydiff import defaults
from whydiff._validation import InvalidInput
from whydiff.connectors.base import Connector, comparison_scope, get_columns, resolve_table
from whydiff.constants import MAX_BUCKETS
from whydiff.diagnose import diagnose
from whydiff.dialects.base import check_filter
from whydiff.engine.hash import _hash_diff
from whydiff.engine.parallel import _both
from whydiff.engine.rows import _compare_rows
from whydiff.engine.schema import _diagnosis_family, _prepare_schema
from whydiff.engine.side import _Side
from whydiff.log import get_logger, log_event, redact
from whydiff.log_events import Event
from whydiff.model import TableRef
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import DiffResult, RowCounts, Status
from whydiff.report.redacted import project_diagnosis
from whydiff.security.output import redacting

log = get_logger("engine")


def _table_ref(table: str | TableRef, side: str) -> TableRef:
    if not isinstance(table, str):
        return table
    try:
        return TableRef.parse(table)
    except ValueError as exc:
        raise InvalidInput(
            str(exc), summary=f"invalid {side} table name; expected table or schema.table"
        ) from None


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
    src_ref = _table_ref(source_table, "source")
    tgt_ref = _table_ref(target_table, "target")
    tgt_where = target_where if target_where is not None else where
    for flag, text in (("--where", where), ("--target-where", target_where)):
        if text:
            try:
                check_filter(text)
            except ValueError as exc:
                raise InvalidInput(str(exc), summary=f"invalid SQL filter ({flag})") from None
    if not key:
        raise InvalidInput(
            "At least one key column is required", summary="--key requires at least one column"
        )
    if bisection_factor < 2:
        raise InvalidInput(
            "bisection_factor must be at least 2", summary="bisection factor must be at least 2"
        )
    for name, flag, value, least in (
        ("bucket_size", "--bucket-size", bucket_size, 1),
        ("leaf_size", "--leaf-size", leaf_size, 1),
        ("max_rows", "--max-rows", max_rows, 1),
        ("max_bisection_levels", "bisection level limit", max_bisection_levels, 0),
        ("sample_limit", "--samples", sample_limit, 0),
    ):
        if value < least:
            raise InvalidInput(
                f"{name} must be at least {least}", summary=f"{flag} must be at least {least}"
            )
    parallel = source is not target
    conns = (source, target)
    with comparison_scope(source, target):
        src_ref, tgt_ref = _both(
            parallel,
            partial(resolve_table, source, src_ref, "source table"),
            partial(resolve_table, target, tgt_ref, "target table"),
            conns,
        )
        if not redacting():
            log.info(
                "diff %s:%s -> %s:%s, key %s",
                redact(str(source.dialect.name), public_value=True),
                redact(str(src_ref)),
                redact(str(target.dialect.name), public_value=True),
                redact(str(tgt_ref)),
                redact(", ".join(key)),
                extra={"credentials_redacted": True},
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
        log_event(
            log,
            INFO,
            Event.SCHEMA,
            len(compared),
            len(schema.only_in_source),
            len(schema.only_in_target),
            len(schema.type_mismatches),
        )
        if not redacting():
            for m in schema.type_mismatches:
                log.info(
                    "  %s: %s vs %s, compared as %s",
                    m.column,
                    m.source_type,
                    m.target_type,
                    m.compared_as,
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
        log_event(log, INFO, Event.ROW_COUNTS, n_src, n_tgt)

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
            log_event(log, WARNING, Event.REPEATED_KEYS, n, label)
    for d in result.diagnoses:
        if redacting():
            safe = project_diagnosis(d, schema.compared_columns)
            log_event(
                log,
                INFO,
                Event.DIAGNOSIS,
                safe.kind,
                safe.column or "",
                safe.rows,
                safe.of_rows,
                safe.scope,
            )
        else:
            log.info("diagnosis: %s%s", f"{d.column}: " if d.column else "", d.message)
    if truncated and not stats.inspected:
        log_event(log, INFO, Event.NO_INSPECTION, result.status.value, result.elapsed_seconds)
    else:
        log_event(
            log,
            INFO,
            Event.SUMMARY,
            result.status.value,
            result.removed,
            result.added,
            result.changed,
            result.duplicated,
            " (inspected segments only)" if truncated else "",
            result.elapsed_seconds,
        )
    return result
