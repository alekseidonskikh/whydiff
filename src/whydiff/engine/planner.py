"""Plan comparisons from catalog metadata and explicit capability evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from whydiff.constants import FLOAT32_PRECISION, FLOAT64_PRECISION
from whydiff.engine.schema import _name_matches, _pair_columns
from whydiff.model import (
    TIMESTAMP_FAMILIES,
    CatalogColumn,
    DecimalParams,
    EnumParams,
    FloatParams,
    IntegerParams,
    TemporalParams,
    TextParams,
    TypeFamily,
    TypeSpec,
)
from whydiff.normalize.rules import PlanNormalizationRules


class ColumnRole(StrEnum):
    KEY = "key"
    VALUE = "value"


class ComparisonMode(StrEnum):
    STRICT = "strict"
    NORMALIZED = "normalized"
    UNVERIFIED = "unverified"


class CanonicalForm(StrEnum):
    """Versioned representation shared by the independent L1 and L2 paths."""

    EXACT_DECIMAL = "exact_decimal_v1"
    FLOAT64_BITS = "float64_bits_v1"
    FLOAT64_ROUNDED = "float64_rounded_v1"
    UTF8_TEXT = "utf8_text_v1"
    BOOLEAN = "boolean_v1"
    DATE = "date_v1"
    TIMESTAMP = "timestamp_v1"
    UTC_INSTANT = "utc_instant_v1"
    UUID = "uuid_v1"
    BINARY = "binary_v1"
    ENUM_LABEL = "enum_label_v1"


class Capability(StrEnum):
    """A verified operation in the current dialect and session.

    A confirmation covers the native range of the applicable catalog types
    and the L1 and L2 projections. Normalization claims cover the applicable
    options, including the requested parameters and rounding carry.
    """

    EXACT_INTEGER = "exact_integer"
    EXACT_DECIMAL = "exact_decimal"
    EXACT_FLOAT64 = "exact_float64"
    WIDEN_FLOAT32 = "widen_float32"
    UTF8_TEXT = "utf8_text"
    FIXED_WIDTH_PADDING = "fixed_width_padding"
    BOOLEAN = "boolean"
    EXTENDED_DATE = "extended_date"
    EXTENDED_TIMESTAMP = "extended_timestamp"
    NANOSECOND_TIMESTAMP = "nanosecond_timestamp"
    UTC_INSTANT = "utc_instant"
    UUID = "uuid"
    BINARY = "binary"
    ENUM_LABEL = "enum_label"
    DECIMAL_ROUNDING = "decimal_rounding"
    FLOAT_ROUNDING = "float_rounding"
    TIMESTAMP_TRUNCATION = "timestamp_truncation"
    ASCII_TRIM = "ascii_trim"
    UNICODE_LOWER = "unicode_lower"


class NativeRule(StrEnum):
    WIDEN_FLOAT32 = "widen_float32"
    STRIP_FIXED_WIDTH_PADDING = "strip_fixed_width_padding"


class PlanReason(StrEnum):
    INCOMPATIBLE_TYPES = "incompatible_types"
    UNSUPPORTED_TYPE = "unsupported_type"
    INCOMPLETE_TYPE_METADATA = "incomplete_type_metadata"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    UNSUPPORTED_KEY = "unsupported_key"
    NORMALIZATION_UNAVAILABLE = "normalization_unavailable"
    NO_KEY = "no_key"
    DUPLICATE_KEY = "duplicate_key"
    KEY_EXCLUDED = "key_excluded"
    KEY_NOT_IN_BOTH_TABLES = "key_not_in_both_tables"
    SELECTED_COLUMN_NOT_IN_BOTH_TABLES = "selected_column_not_in_both_tables"
    SELECTED_COLUMN_EXCLUDED = "selected_column_excluded"
    UNKNOWN_EXCLUSION = "unknown_exclusion"
    AMBIGUOUS_SELECTOR = "ambiguous_selector"
    AMBIGUOUS_PAIR = "ambiguous_pair"
    UNREADABLE_COLUMN = "unreadable_column"


@dataclass(frozen=True, slots=True)
class ColumnSidePlan:
    name: str
    type_spec: TypeSpec
    required_capabilities: frozenset[Capability] = frozenset()
    confirmed_capabilities: frozenset[Capability] = frozenset()
    native_rules: tuple[NativeRule, ...] = ()

    @property
    def missing_capabilities(self) -> frozenset[Capability]:
        return self.required_capabilities - self.confirmed_capabilities


@dataclass(frozen=True, slots=True)
class ColumnPlan:
    source: ColumnSidePlan
    target: ColumnSidePlan
    role: ColumnRole
    compare_as: TypeFamily | None
    mode: ComparisonMode
    l1: CanonicalForm | None = None
    l2: CanonicalForm | None = None
    rules: PlanNormalizationRules = field(default_factory=PlanNormalizationRules)
    reason: PlanReason | None = None

    @property
    def enum_label_set_differs(self) -> bool:
        src, tgt = self.source.type_spec.params, self.target.type_spec.params
        return (
            self.compare_as is TypeFamily.ENUM
            and isinstance(src, EnumParams)
            and isinstance(tgt, EnumParams)
            and set(src.labels) != set(tgt.labels)
        )


@dataclass(frozen=True, slots=True)
class KeyPlan:
    """Effective key components in selector order, including their native rules."""

    components: tuple[ColumnPlan, ...]
    normalization_requested: bool

    @property
    def mode(self) -> ComparisonMode:
        if any(plan.mode is ComparisonMode.NORMALIZED for plan in self.components):
            return ComparisonMode.NORMALIZED
        return ComparisonMode.STRICT


@dataclass(frozen=True, slots=True)
class UnreadableColumns:
    source: tuple[str, ...] = ()
    target: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ComparisonPlan:
    column_plans: tuple[ColumnPlan, ...]
    key: KeyPlan
    only_in_source: tuple[str, ...]
    only_in_target: tuple[str, ...]
    excluded_unreadable: UnreadableColumns

    @property
    def unverified_columns(self) -> tuple[ColumnPlan, ...]:
        return tuple(plan for plan in self.column_plans if plan.mode is ComparisonMode.UNVERIFIED)


class PlanError(ValueError):
    """A plan rejection with structured details for callers and reports."""

    def __init__(
        self,
        reason: PlanReason,
        *,
        role: ColumnRole | None = None,
        catalog_columns: tuple[str, ...] = (),
        unreadable: UnreadableColumns = UnreadableColumns(),
        column_plan: ColumnPlan | None = None,
    ) -> None:
        super().__init__(reason.value)
        self.reason = reason
        self.role = role
        self.catalog_columns = catalog_columns
        self.unreadable = unreadable
        self.column_plan = column_plan


# Each supported family has a strict representation and a base requirement
# for its native values. INTEGER and DECIMAL share the same exact encoding.
_STRICT: dict[TypeFamily, tuple[CanonicalForm, Capability]] = {
    TypeFamily.INTEGER: (CanonicalForm.EXACT_DECIMAL, Capability.EXACT_INTEGER),
    TypeFamily.DECIMAL: (CanonicalForm.EXACT_DECIMAL, Capability.EXACT_DECIMAL),
    TypeFamily.FLOAT: (CanonicalForm.FLOAT64_BITS, Capability.EXACT_FLOAT64),
    TypeFamily.TEXT: (CanonicalForm.UTF8_TEXT, Capability.UTF8_TEXT),
    TypeFamily.BOOLEAN: (CanonicalForm.BOOLEAN, Capability.BOOLEAN),
    TypeFamily.DATE: (CanonicalForm.DATE, Capability.EXTENDED_DATE),
    TypeFamily.TIMESTAMP: (CanonicalForm.TIMESTAMP, Capability.EXTENDED_TIMESTAMP),
    TypeFamily.TIMESTAMPTZ: (CanonicalForm.UTC_INSTANT, Capability.UTC_INSTANT),
    TypeFamily.UUID: (CanonicalForm.UUID, Capability.UUID),
    TypeFamily.BINARY: (CanonicalForm.BINARY, Capability.BINARY),
    TypeFamily.ENUM: (CanonicalForm.ENUM_LABEL, Capability.ENUM_LABEL),
}
_PARAMETER_TYPES: dict[TypeFamily, type[object]] = {
    TypeFamily.INTEGER: IntegerParams,
    TypeFamily.DECIMAL: DecimalParams,
    TypeFamily.FLOAT: FloatParams,
    TypeFamily.TEXT: TextParams,
    TypeFamily.TIMESTAMP: TemporalParams,
    TypeFamily.TIMESTAMPTZ: TemporalParams,
    TypeFamily.ENUM: EnumParams,
}


def _incomplete_type(spec: TypeSpec) -> bool:
    params = spec.params
    return (
        not isinstance(params, _PARAMETER_TYPES.get(spec.family, type(None)))
        or (
            isinstance(params, FloatParams)
            and params.precision not in (FLOAT32_PRECISION, FLOAT64_PRECISION)
        )
        or (isinstance(params, TemporalParams) and not 0 <= params.fractional_digits <= 9)
    )


def _compatibility(src: TypeSpec, tgt: TypeSpec) -> tuple[TypeFamily | None, PlanReason | None]:
    if src.issue is not None or tgt.issue is not None:
        return None, PlanReason.INCOMPLETE_TYPE_METADATA
    if src.family not in _STRICT or tgt.family not in _STRICT:
        return None, PlanReason.UNSUPPORTED_TYPE
    if _incomplete_type(src) or _incomplete_type(tgt):
        return None, PlanReason.INCOMPLETE_TYPE_METADATA
    if src.family is tgt.family:
        return src.family, None
    if {src.family, tgt.family} == {TypeFamily.INTEGER, TypeFamily.DECIMAL}:
        return TypeFamily.DECIMAL, None
    return None, PlanReason.INCOMPATIBLE_TYPES


def _applicable_rules(
    rules: PlanNormalizationRules, family: TypeFamily
) -> tuple[PlanNormalizationRules, frozenset[Capability]]:
    if family is TypeFamily.DECIMAL and rules.decimal_scale is not None:
        return (
            PlanNormalizationRules(decimal_scale=rules.decimal_scale),
            frozenset({Capability.DECIMAL_ROUNDING}),
        )
    if family is TypeFamily.FLOAT and rules.float_digits is not None:
        return (
            PlanNormalizationRules(float_digits=rules.float_digits),
            frozenset({Capability.FLOAT_ROUNDING}),
        )
    if family in TIMESTAMP_FAMILIES and rules.timestamp_precision is not None:
        return (
            PlanNormalizationRules(timestamp_precision=rules.timestamp_precision),
            frozenset({Capability.TIMESTAMP_TRUNCATION}),
        )
    if family is TypeFamily.TEXT:
        required = set()
        if rules.trim_strings:
            required.add(Capability.ASCII_TRIM)
        if rules.case_insensitive:
            required.add(Capability.UNICODE_LOWER)
        return (
            PlanNormalizationRules(
                trim_strings=rules.trim_strings, case_insensitive=rules.case_insensitive
            ),
            frozenset(required),
        )
    return PlanNormalizationRules(), frozenset()


def _side_plan(
    name: str,
    spec: TypeSpec,
    confirmed: frozenset[Capability],
    normalization: frozenset[Capability],
) -> ColumnSidePlan:
    required = {_STRICT[spec.family][1], *normalization}
    native_rules: tuple[NativeRule, ...] = ()
    if isinstance(spec.params, FloatParams) and spec.params.precision == FLOAT32_PRECISION:
        required.add(Capability.WIDEN_FLOAT32)
        native_rules = (NativeRule.WIDEN_FLOAT32,)
    if isinstance(spec.params, TextParams) and spec.params.fixed_width:
        required.add(Capability.FIXED_WIDTH_PADDING)
        native_rules = (NativeRule.STRIP_FIXED_WIDTH_PADDING,)
    if isinstance(spec.params, TemporalParams) and spec.params.fractional_digits > 6:
        required.add(Capability.NANOSECOND_TIMESTAMP)
    return ColumnSidePlan(
        name, spec, frozenset(required), confirmed.intersection(required), native_rules
    )


def _unverified(plan: ColumnPlan, *, normalization_requested: bool = False) -> ColumnPlan:
    if normalization_requested:
        raise PlanError(PlanReason.NORMALIZATION_UNAVAILABLE, role=plan.role, column_plan=plan)
    if plan.role is ColumnRole.KEY:
        raise PlanError(PlanReason.UNSUPPORTED_KEY, role=plan.role, column_plan=plan)
    return plan


def _unreadable_name(column: CatalogColumn | None) -> tuple[str, ...]:
    return (column.name,) if column is not None and not column.readable else ()


def _check_readable(
    source: CatalogColumn | None, target: CatalogColumn | None, role: ColumnRole
) -> None:
    unreadable = UnreadableColumns(_unreadable_name(source), _unreadable_name(target))
    if unreadable.source or unreadable.target:
        raise PlanError(PlanReason.UNREADABLE_COLUMN, role=role, unreadable=unreadable)


def _resolve(
    name: str,
    aliases: Sequence[tuple[str, ...]],
    missing: PlanReason,
    role: ColumnRole | None = None,
) -> int:
    matches = _name_matches(name, aliases)
    if not matches:
        raise PlanError(missing, role=role)
    if len(matches) > 1:
        names = {
            alias for index in matches for alias in aliases[index] if alias.lower() == name.lower()
        }
        raise PlanError(
            PlanReason.AMBIGUOUS_SELECTOR, role=role, catalog_columns=tuple(sorted(names))
        )
    return matches[0]


@dataclass(frozen=True, slots=True)
class Planner:
    """Build immutable plans using full catalogs and caller-confirmed capabilities."""

    source_capabilities: frozenset[Capability] = frozenset()
    target_capabilities: frozenset[Capability] = frozenset()
    rules: PlanNormalizationRules = field(default_factory=PlanNormalizationRules)
    key_normalize: bool = False

    def plan_column(
        self, source: CatalogColumn, target: CatalogColumn, role: ColumnRole
    ) -> ColumnPlan:
        """Plan a pair whose names have already been matched."""
        _check_readable(source, target, role)
        src, tgt = source.type_spec, target.type_spec
        if src is None or tgt is None:
            raise PlanError(PlanReason.INCOMPLETE_TYPE_METADATA, role=role)
        family, reason = _compatibility(src, tgt)
        if family is None:
            return _unverified(
                ColumnPlan(
                    ColumnSidePlan(source.name, src),
                    ColumnSidePlan(target.name, tgt),
                    role,
                    None,
                    ComparisonMode.UNVERIFIED,
                    reason=reason,
                )
            )

        options = (
            self.rules
            if role is ColumnRole.VALUE or self.key_normalize
            else PlanNormalizationRules()
        )
        rules, normalization = _applicable_rules(options, family)
        left = _side_plan(source.name, src, self.source_capabilities, normalization)
        right = _side_plan(target.name, tgt, self.target_capabilities, normalization)
        form = (
            CanonicalForm.FLOAT64_ROUNDED if rules.float_digits is not None else _STRICT[family][0]
        )
        if left.missing_capabilities or right.missing_capabilities:
            return _unverified(
                ColumnPlan(
                    left,
                    right,
                    role,
                    family,
                    ComparisonMode.UNVERIFIED,
                    form,
                    form,
                    reason=PlanReason.CAPABILITY_UNAVAILABLE,
                ),
                normalization_requested=bool(normalization),
            )

        mode = ComparisonMode.NORMALIZED if normalization else ComparisonMode.STRICT
        return ColumnPlan(left, right, role, family, mode, form, form, rules)

    def plan(
        self,
        source: Sequence[CatalogColumn],
        target: Sequence[CatalogColumn],
        key: Sequence[str],
        *,
        columns: Sequence[str] | None = None,
        exclude: Sequence[str] = (),
    ) -> ComparisonPlan:
        """Match names, resolve selection, then check the selected scope and types."""
        if not key:
            raise PlanError(PlanReason.NO_KEY, role=ColumnRole.KEY)
        entries, ambiguous = _pair_columns(source, target)
        aliases = [
            tuple(column.name for column in entry if column is not None) for entry in entries
        ]
        excluded = {
            _resolve(name, aliases, PlanReason.UNKNOWN_EXCLUSION) for name in sorted(set(exclude))
        }
        key_order = tuple(
            _resolve(name, aliases, PlanReason.KEY_NOT_IN_BOTH_TABLES, ColumnRole.KEY)
            for name in key
        )
        keys = set(key_order)
        if keys & excluded:
            raise PlanError(PlanReason.KEY_EXCLUDED, role=ColumnRole.KEY)
        if len(keys) != len(key_order):
            raise PlanError(PlanReason.DUPLICATE_KEY, role=ColumnRole.KEY)
        wanted = {
            _resolve(name, aliases, PlanReason.SELECTED_COLUMN_NOT_IN_BOTH_TABLES, ColumnRole.VALUE)
            for name in columns or ()
        }
        if wanted & excluded:
            raise PlanError(PlanReason.SELECTED_COLUMN_EXCLUDED, role=ColumnRole.VALUE)
        selected = ((wanted | keys) if columns else set(range(len(entries)))) - excluded

        plans = {}
        only_in_source = []
        only_in_target = []
        excluded_source: list[str] = []
        excluded_target: list[str] = []
        for index, (src, tgt) in enumerate(entries):
            if index not in selected:
                excluded_source.extend(_unreadable_name(src))
                excluded_target.extend(_unreadable_name(tgt))
                continue

            role = ColumnRole.KEY if index in keys else ColumnRole.VALUE
            if ambiguous.intersection(aliases[index]):
                name = aliases[index][0].lower()
                names = tuple(sorted(alias for alias in ambiguous if alias.lower() == name))
                raise PlanError(PlanReason.AMBIGUOUS_PAIR, role=role, catalog_columns=names)

            if src is not None and tgt is not None:
                plans[index] = self.plan_column(src, tgt, role)
                continue

            _check_readable(src, tgt, role)
            if role is ColumnRole.KEY:
                raise PlanError(PlanReason.KEY_NOT_IN_BOTH_TABLES, role=role)
            if index in wanted:
                raise PlanError(PlanReason.SELECTED_COLUMN_NOT_IN_BOTH_TABLES, role=role)
            if src is not None:
                only_in_source.append(src.name)
            if tgt is not None:
                only_in_target.append(tgt.name)

        return ComparisonPlan(
            column_plans=tuple(plans.values()),
            key=KeyPlan(tuple(plans[index] for index in key_order), self.key_normalize),
            only_in_source=tuple(only_in_source),
            only_in_target=tuple(only_in_target),
            excluded_unreadable=UnreadableColumns(tuple(excluded_source), tuple(excluded_target)),
        )
