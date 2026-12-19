"""Find differing hash segments and download their rows."""

from __future__ import annotations

from functools import partial
from logging import INFO, WARNING

from whydiff import defaults
from whydiff.connectors.base import Connector
from whydiff.constants import HASH_SPACE
from whydiff.engine.parallel import _both
from whydiff.engine.segments import _differing, _Segment, _select_segments
from whydiff.engine.side import _Side
from whydiff.log import get_logger, log_event
from whydiff.log_events import Event
from whydiff.model import Row
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats
from whydiff.security.output import redacting

log = get_logger("engine")


def _hash_diff(
    src: _Side,
    tgt: _Side,
    rules: NormalizationRules,
    *,
    parallel: bool,
    conns: tuple[Connector, Connector],
    buckets: int,
    leaf_size: int,
    bisection_factor: int,
    bisection_threshold: int,
    max_bisection_levels: int,
    max_rows: int,
) -> tuple[list[Row], list[Row], BucketStats]:
    """Return rows from complete selected segments and their coverage statistics."""
    # bucket checksums
    first = _differing(
        buckets,
        *_both(
            parallel,
            lambda: src.checksums(rules, buckets, None),
            lambda: tgt.checksums(rules, buckets, None),
            conns,
        ),
    )
    log_event(log, INFO, Event.PASS, len(first), buckets, sum(seg.size for seg in first))

    # bisection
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
                if redacting():
                    log_event(log, INFO, Event.BISECTION_STOPPED)
                else:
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
        log_event(
            log,
            INFO,
            Event.BISECTION,
            levels,
            len(large),
            children,
            len(current),
            sum(seg.size for seg in current),
        )

    # download within the row budget
    selected = _select_segments(leaves, max_rows)
    truncated = len(selected) < len(leaves)
    smallest = min((seg.size for seg in leaves), default=None)
    if truncated:
        log_event(log, WARNING, Event.BUDGET, max_rows, len(selected), len(leaves))
        if not selected:
            log_event(log, WARNING, Event.NO_SEGMENTS, smallest)
        else:
            log_event(log, WARNING, Event.BIASED)
    rows_src, rows_tgt = _both(
        parallel, lambda: src.rows(rules, selected), lambda: tgt.rows(rules, selected), conns
    )
    if selected:
        log_event(log, INFO, Event.FETCHED, len(rows_src) + len(rows_tgt), len(selected))

    stats = BucketStats(
        total=buckets,
        differing=len(first),
        bisection_levels=levels,
        segments=len(leaves),
        inspected=len(selected),
        rows_downloaded=len(rows_src) + len(rows_tgt),
        row_budget=max_rows,
        smallest_differing_segment=smallest,
    )
    return rows_src, rows_tgt, stats
