"""Plain-text report for the terminal."""

from __future__ import annotations

from whydiff.log import printable
from whydiff.report.models import DiffResult, RowSample, Status


def _fmt(value: str | None) -> str:
    return "NULL" if value is None else repr(value)


def _rows(n: int) -> str:
    return f"{n:,} row" if n == 1 else f"{n:,} rows"


def _key(sample: RowSample) -> str:
    return ", ".join(f"{k}={_fmt(v)}" for k, v in sample.key.items())


def render_text(result: DiffResult) -> str:
    return _render_text(result)


def _render_text(result: DiffResult, *, redacted: bool = False) -> str:
    lines: list[str] = []
    add = lines.append
    if redacted:
        add("Redacted report (values hidden)")
    add(f"source   {result.source}")
    add(f"target   {result.target}")
    add(f"key      {', '.join(result.key)}")
    if result.where:
        add(f"where    {result.where}")
    if result.target_where is not None:
        add(f"target   where {result.target_where}")
    add("")

    s = result.schema_diff
    add(f"columns  {len(s.compared_columns)} compared")
    if s.only_in_source:
        add(f"         only in source: {', '.join(s.only_in_source)}")
    if s.only_in_target:
        add(f"         only in target: {', '.join(s.only_in_target)}")
    for m in s.type_mismatches:
        add(
            f"         {m.column}: {m.source_type} vs {m.target_type} (compared as {m.compared_as})"
        )

    c = result.counts
    delta = c.target - c.source
    add(f"rows     {c.source:,} vs {c.target:,}" + (f"  ({delta:+,})" if delta else ""))
    b = result.buckets
    add(f"buckets  {b.differing:,} of {b.total:,} differ")
    if b.bisection_levels:
        levels = "level" if b.bisection_levels == 1 else "levels"
        add(f"bisect   {b.bisection_levels} {levels} -> {b.segments:,} differing segments")
    if b.differing:
        add(f"fetched  {_rows(b.rows_downloaded)}")
    if result.truncated:
        add(f"         row budget reached: inspected {b.inspected:,} of {b.segments:,} segments")
        if not b.inspected:
            add("         no differing segments inspected; row differences and diagnosis unknown")
            if b.smallest_differing_segment is not None:
                add(f"         smallest differing segment: {_rows(b.smallest_differing_segment)}")
                if b.row_budget is not None:
                    add(f"         row budget: {_rows(b.row_budget)} per side")
                add(f"         increase --max-rows to at least {b.smallest_differing_segment}")
        else:
            add("         counts and diagnoses cover inspected segments only; may be biased")

    if result.removed or result.added or result.changed or result.duplicated:
        add("")
        add(f"removed  {result.removed:,}   (in source only)")
        add(f"added    {result.added:,}   (in target only)")
        add(f"changed  {result.changed:,}")
        if result.duplicated:
            add(f"duplicated {result.duplicated:,}   (extra copies of matched or paired rows)")
            add(
                f"         source: {result.duplicated_source:,}; "
                f"target: {result.duplicated_target:,}"
            )
        for cc in result.column_changes:
            add(f"         {cc.column}: {_rows(cc.rows_changed)}")
    for label, n in (
        ("source", result.duplicate_keys_source),
        ("target", result.duplicate_keys_target),
    ):
        if n:
            add(f"warning  {n:,} duplicate keys in inspected {label} segments")

    if result.paired_duplicate_rows:
        add("         remaining rows at repeated keys paired in sorted order, not update history")
        add("         value-pattern diagnoses omit ambiguous pairs and residual rows")
    for label, total in (
        ("source", result.duplicate_key_rows_source_total),
        ("target", result.duplicate_key_rows_target_total),
    ):
        if total is not None:
            add(f"         {label}: {total:,} extra rows per native key across the filtered table")

    if result.diagnoses:
        add("")
        add("diagnosis")
        for d in result.diagnoses:
            share = (
                f"{d.rows:,} of {d.of_rows:,} {d.scope}" if d.of_rows else f"{d.rows:,} {d.scope}"
            )
            if redacted:
                # The projected message never contains the column name.
                column = f" ({d.column})" if d.column else ""
                add(f"  {d.kind}{column}: {d.message}  ({share})")
                continue
            # value patterns are about one column; other findings name theirs in the message
            per_column = d.column and d.kind not in ("range", "concentrated", "swapped")
            prefix = f"{d.column}: " if per_column else ""
            add(f"  {prefix}{d.message}  ({share})")

    if result.samples:
        add("")
        add("examples")
        for sm in result.samples:
            if sm.kind == "changed" and sm.source and sm.target:
                diffs = "; ".join(
                    f"{col}: {_fmt(sm.source[col])} -> {_fmt(sm.target[col])}"
                    for col in sm.changed_columns
                )
                add(f"  ~ {_key(sm)}  {diffs}")
            elif sm.kind == "duplicated":
                values = "; ".join(
                    f"{col}: {_fmt(value)}"
                    for col, value in (sm.source or sm.target or {}).items()
                    if col not in sm.key
                )
                surplus = ""
                if sm.extra_copies is not None:
                    detail = f"{sm.extra_copies:,} extra"
                    if sm.source_count is not None and sm.target_count is not None:
                        # Multiplicities count exact rows, including copies paired as changed.
                        paired = abs(sm.source_count - sm.target_count) - sm.extra_copies
                        if paired > 0:
                            detail = f"{paired:,} paired as changed, {detail}"
                    surplus = f" ({detail})"
                add(
                    f"  * {_key(sm)}  {values}  copies: {sm.source_count} -> {sm.target_count}"
                    f"{surplus}"
                )
            else:
                add(f"  {'-' if sm.kind == 'removed' else '+'} {_key(sm)}")

    add("")
    verdict = "IDENTICAL" if result.status is Status.IDENTICAL else "DIFFERENT"
    if result.truncated:
        verdict += " (row comparison incomplete)"
    add(f"{verdict} in {result.elapsed_seconds:.2f}s")
    # names of tables and columns come from the database and are not quoted
    return "\n".join(printable(line) for line in lines)
