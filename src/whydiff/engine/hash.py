"""Find differing hash segments and download their rows."""

from __future__ import annotations

from functools import partial

from whydiff import defaults
from whydiff.connectors.base import Connector
from whydiff.constants import HASH_SPACE
from whydiff.engine.parallel import _both
from whydiff.engine.segments import _differing, _Segment, _select_segments
from whydiff.engine.side import _Side
from whydiff.log import get_logger
from whydiff.model import Row
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats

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
    log.info(
        "pass 1: %s of %s buckets differ (%s rows)",
        f"{len(first):,}",
        f"{buckets:,}",
        f"{sum(seg.size for seg in first):,}",
    )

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

    # download within the row budget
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
