"""Explicit value-free projection shared by both CLI report formats."""

from collections.abc import Collection

from whydiff.model import TypeFamily
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import (
    BucketStats,
    ColumnChange,
    Diagnosis,
    DiffResult,
    RowCounts,
    SchemaDiff,
    TypeMismatch,
)
from whydiff.security.output import BACKENDS, DIAGNOSIS_MESSAGES, DIAGNOSIS_SCOPES, HIDDEN, metadata

_TYPES = frozenset(
    {
        "bigint", "smallint", "tinyint", "hugeint", "utinyint", "usmallint", "uinteger",
        "ubigint", "uhugeint", "numeric", "real", "double", "double precision", "varchar",
        "character varying", "character", "char", "bpchar", "bool", "int", "int2", "int4",
        "int8", "float4", "float8", "timestamp without time zone", "timestamp with time zone",
        "timestamp_s", "timestamp_ms", "timestamp_ns", "uuid", "json", "jsonb", "bytea", "blob",
    }
    | {family.value for family in TypeFamily}
)  # fmt: skip
_FAMILIES = frozenset(family.value for family in TypeFamily)
_COMPARED_AS = _FAMILIES | {f"{a} vs {b}" for a in _FAMILIES for b in _FAMILIES}


def table_label(value: str) -> str:
    name, separator, identifier = value.partition(":")
    if not separator or name not in BACKENDS:
        return "unknown"
    if metadata(value) == HIDDEN:
        return f"{name}:{HIDDEN}"
    safe_identifier = metadata(identifier)
    # Mask the whole identifier before splitting, so dots inside credentials stay protected.
    if safe_identifier != HIDDEN and "." in identifier:
        hidden_parts = [metadata(part) == HIDDEN for part in identifier.split(".")]
        if any(hidden_parts):
            safe_parts = safe_identifier.split(".")
            # C1 can remove dots. Hide the identifier if its components no longer align.
            safe_identifier = (
                ".".join(
                    HIDDEN if hide else part
                    for hide, part in zip(hidden_parts, safe_parts, strict=True)
                )
                if len(hidden_parts) == len(safe_parts)
                else HIDDEN
            )
    return f"{name}:{safe_identifier}"


def _safe_type(value: str) -> str:
    label = value.lower()
    return label if label in _TYPES else HIDDEN


def project_diagnosis(finding: Diagnosis, column_names: Collection[str]) -> Diagnosis:
    column = finding.column
    if column is not None:
        safe_column = metadata(column)
        # A swapped finding joins two identifiers that can themselves contain commas.
        if finding.kind == "swapped" and any(
            (column.startswith(f"{name}, ") or column.endswith(f", {name}"))
            and metadata(name) == HIDDEN
            for name in column_names
        ):
            safe_column = HIDDEN
        column = safe_column
    return Diagnosis(
        kind=finding.kind if finding.kind in DIAGNOSIS_MESSAGES else "unknown",
        scope=finding.scope if finding.scope in DIAGNOSIS_SCOPES else "unknown",
        column=column,
        rows=finding.rows,
        of_rows=finding.of_rows,
        message=DIAGNOSIS_MESSAGES.get(finding.kind, "Value details hidden"),
    )


def project_report(result: DiffResult) -> DiffResult:
    schema = result.schema_diff
    return DiffResult(
        status=result.status,
        source=table_label(result.source),
        target=table_label(result.target),
        key=[metadata(name) for name in result.key],
        where=HIDDEN if result.where is not None else None,
        target_where=HIDDEN if result.target_where is not None else None,
        rules=NormalizationRules(
            timestamp_precision=result.rules.timestamp_precision,
            decimal_scale=result.rules.decimal_scale,
            float_digits=result.rules.float_digits,
            trim_strings=result.rules.trim_strings,
            case_insensitive=result.rules.case_insensitive,
        ),
        schema_diff=SchemaDiff(
            compared_columns=[metadata(name) for name in schema.compared_columns],
            only_in_source=[metadata(name) for name in schema.only_in_source],
            only_in_target=[metadata(name) for name in schema.only_in_target],
            type_mismatches=[
                TypeMismatch(
                    column=metadata(mismatch.column),
                    source_type=_safe_type(mismatch.source_type),
                    target_type=_safe_type(mismatch.target_type),
                    compared_as=(
                        mismatch.compared_as if mismatch.compared_as in _COMPARED_AS else HIDDEN
                    ),
                )
                for mismatch in schema.type_mismatches
            ],
        ),
        counts=RowCounts(source=result.counts.source, target=result.counts.target),
        buckets=BucketStats(
            total=result.buckets.total,
            differing=result.buckets.differing,
            bisection_levels=result.buckets.bisection_levels,
            segments=result.buckets.segments,
            inspected=result.buckets.inspected,
            rows_downloaded=result.buckets.rows_downloaded,
            row_budget=result.buckets.row_budget,
            smallest_differing_segment=result.buckets.smallest_differing_segment,
        ),
        removed=result.removed,
        added=result.added,
        changed=result.changed,
        duplicated=result.duplicated,
        duplicated_source=result.duplicated_source,
        duplicated_target=result.duplicated_target,
        paired_duplicate_rows=result.paired_duplicate_rows,
        duplicate_keys_source=result.duplicate_keys_source,
        duplicate_keys_target=result.duplicate_keys_target,
        duplicate_key_rows_source_total=result.duplicate_key_rows_source_total,
        duplicate_key_rows_target_total=result.duplicate_key_rows_target_total,
        column_changes=[
            ColumnChange(column=metadata(change.column), rows_changed=change.rows_changed)
            for change in result.column_changes
        ],
        samples=[],
        diagnoses=[
            project_diagnosis(finding, schema.compared_columns) for finding in result.diagnoses
        ],
        truncated=result.truncated,
        row_comparison=result.row_comparison,
        elapsed_seconds=result.elapsed_seconds,
    )
