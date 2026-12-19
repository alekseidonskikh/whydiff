"""Explicit value-free projection shared by both CLI report formats."""

import re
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
_PARAMETERIZED_TYPE = re.compile(
    r"(?:decimal|numeric) *\((?P<precision>[1-9][0-9]{0,3})(?: *, *(?P<scale>[0-9]{1,4}))?\)"
    r"|(?:char|character|char varying|character varying|varchar) *\([1-9][0-9]{0,8}\)"
    r"|timestamp *\([0-9]\)(?: (?:with|without) time zone)?"
    r"|timestamptz *\([0-9]\)"
)
_FAMILIES = frozenset(family.value for family in TypeFamily)
_COMPARED_AS = _FAMILIES | {f"{a} vs {b}" for a in _FAMILIES for b in _FAMILIES}


def table_label(value: str) -> str:
    name, separator, identifier = value.partition(":")
    if not separator or name not in BACKENDS:
        return "unknown"
    prefix = f"{name}:"
    safe_label = metadata(value)
    safe_identifier = metadata(identifier)
    if safe_label.startswith(prefix):
        # A URI formed by the full label can mask more than the identifier alone.
        from_label = safe_label[len(prefix) :]
        if from_label != identifier and safe_identifier not in (identifier, from_label):
            return f"{prefix}{HIDDEN}"
        if from_label != identifier:
            safe_identifier = from_label
    else:
        # Restore a masked backend only if it still lines up with the original separator.
        safe_prefix = metadata(prefix)
        if not safe_prefix.endswith(":") or safe_label not in (
            safe_prefix + identifier,
            safe_prefix + safe_identifier,
        ):
            return f"{prefix}{HIDDEN}"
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
    return f"{prefix}{safe_identifier}"


def _safe_type(value: str) -> str:
    label = value.lower()
    if label in _TYPES:
        return label
    match = _PARAMETERIZED_TYPE.fullmatch(label)
    if match is None or metadata(value) != value or metadata(label) != label:
        return HIDDEN
    precision, scale = match.group("precision", "scale")
    if scale is not None and int(scale) > int(precision):
        return HIDDEN
    return label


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
