from __future__ import annotations

from collections.abc import Sequence
from dataclasses import FrozenInstanceError, replace
from itertools import product
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from whydiff.dialects.duckdb import DuckDBDialect
from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.postgres import PostgresDialect
from whydiff.engine.planner import (
    CanonicalForm,
    Capability,
    CapabilityConfirmation,
    ColumnRole,
    ComparisonMode,
    KeyPlan,
    NativeRule,
    PlanError,
    Planner,
    PlanReason,
    UnreadableColumns,
)
from whydiff.engine.schema import _prepare_schema
from whydiff.model import (
    CatalogColumn,
    Column,
    DecimalParams,
    EnumParams,
    FloatParams,
    IntegerParams,
    NativeFamily,
    NativeType,
    TemporalParams,
    TextParams,
    TypeFamily,
    TypeSpec,
)
from whydiff.normalize.rules import NormalizationRules, PlanNormalizationRules

_ALL = frozenset(Capability)
_NO_RULES = PlanNormalizationRules()
_DESCRIPTORS = {
    TypeFamily.INTEGER: "BIGINT",
    TypeFamily.DECIMAL: "DECIMAL(20,3)",
    TypeFamily.FLOAT: "DOUBLE",
    TypeFamily.TEXT: "VARCHAR",
    TypeFamily.BOOLEAN: "BOOLEAN",
    TypeFamily.DATE: "DATE",
    TypeFamily.TIMESTAMP: "TIMESTAMP",
    TypeFamily.TIMESTAMPTZ: "TIMESTAMP WITH TIME ZONE",
    TypeFamily.UUID: "UUID",
    TypeFamily.BINARY: "BLOB",
    TypeFamily.ENUM: "ENUM('x', 'y')",
    TypeFamily.ARRAY: "INTEGER[]",
    TypeFamily.MAP: "MAP(VARCHAR, INTEGER)",
    TypeFamily.STRUCT: "STRUCT(a INTEGER)",
    TypeFamily.OTHER: "JSON",
}
_EXPECTED_FORMS = {
    TypeFamily.INTEGER: CanonicalForm.EXACT_DECIMAL,
    TypeFamily.DECIMAL: CanonicalForm.EXACT_DECIMAL,
    TypeFamily.FLOAT: CanonicalForm.FLOAT64_BITS,
    TypeFamily.TEXT: CanonicalForm.UTF8_TEXT,
    TypeFamily.BOOLEAN: CanonicalForm.BOOLEAN,
    TypeFamily.DATE: CanonicalForm.DATE,
    TypeFamily.TIMESTAMP: CanonicalForm.TIMESTAMP,
    TypeFamily.TIMESTAMPTZ: CanonicalForm.UTC_INSTANT,
    TypeFamily.UUID: CanonicalForm.UUID,
    TypeFamily.BINARY: CanonicalForm.BINARY,
    TypeFamily.ENUM: CanonicalForm.ENUM_LABEL,
}
_RULES = PlanNormalizationRules(
    decimal_scale=0,
    float_digits=8,
    timestamp_precision=6,
    trim_strings=True,
    case_insensitive=True,
)


def _col(name: str, descriptor: str = "INTEGER") -> CatalogColumn:
    return CatalogColumn(name, parse_type(descriptor))


def _hidden(name: str) -> CatalogColumn:
    return CatalogColumn(name, None, readable=False)


def _confirm(
    columns: Sequence[CatalogColumn],
    rules: PlanNormalizationRules = _NO_RULES,
    capabilities: frozenset[Capability] = _ALL,
) -> frozenset[CapabilityConfirmation]:
    confirmations: set[CapabilityConfirmation] = set()
    for column in columns:
        spec = column.type_spec
        if spec is None or spec.family not in _EXPECTED_FORMS:
            continue
        form = _EXPECTED_FORMS[spec.family]
        if spec.family is TypeFamily.FLOAT and rules.float_digits is not None:
            form = CanonicalForm.FLOAT64_ROUNDED
        confirmations.update(CapabilityConfirmation(cap, spec, form, rules) for cap in capabilities)
    return frozenset(confirmations)


def _planner_for(
    *columns: CatalogColumn,
    rules: PlanNormalizationRules = _NO_RULES,
    effective_rules: Sequence[PlanNormalizationRules] = (),
) -> Planner:
    confirmations = _confirm(columns)
    for effective in effective_rules:
        confirmations |= _confirm(columns, effective)
    return Planner(confirmations, confirmations, rules=rules)


_PLANNER = _planner_for(
    *(
        _col("v", descriptor)
        for descriptor in (
            *_DESCRIPTORS.values(),
            "INTEGER",
            "REAL",
        )
    )
)


@pytest.mark.parametrize(("left", "right"), list(product(TypeFamily, repeat=2)))
def test_compatibility_and_symmetry(left: TypeFamily, right: TypeFamily) -> None:
    src, tgt = _col("left", _DESCRIPTORS[left]), _col("right", _DESCRIPTORS[right])
    assert src.type_spec is not None and src.type_spec.family is left
    assert tgt.type_spec is not None and tgt.type_spec.family is right
    plan = _PLANNER.plan_column(src, tgt, ColumnRole.VALUE)
    reversed_plan = _PLANNER.plan_column(tgt, src, ColumnRole.VALUE)
    assert reversed_plan == replace(plan, source=plan.target, target=plan.source)
    assert plan.source.type_spec is src.type_spec
    assert plan.target.type_spec is tgt.type_spec
    if left is right and left in _EXPECTED_FORMS:
        expected = left
    elif (left, right) in (
        (TypeFamily.INTEGER, TypeFamily.DECIMAL),
        (TypeFamily.DECIMAL, TypeFamily.INTEGER),
    ):
        expected = TypeFamily.DECIMAL
    else:
        expected = None
    assert plan.compare_as is expected
    if expected is not None:
        assert plan.mode is ComparisonMode.STRICT
        assert plan.l1 is plan.l2 is _EXPECTED_FORMS[expected]
        assert plan.reason is None
        assert _PLANNER.plan_column(src, tgt, ColumnRole.KEY) == replace(plan, role=ColumnRole.KEY)
    else:
        assert plan.mode is ComparisonMode.UNVERIFIED
        assert plan.l1 is plan.l2 is None
        assert plan.candidate_form is None
        reason = (
            PlanReason.INCOMPATIBLE_TYPES
            if left in _EXPECTED_FORMS and right in _EXPECTED_FORMS
            else PlanReason.UNSUPPORTED_TYPE
        )
        assert plan.reason is reason
        with pytest.raises(PlanError) as exc:
            _PLANNER.plan_column(src, tgt, ColumnRole.KEY)
        assert exc.value.reason is PlanReason.UNSUPPORTED_KEY
        assert exc.value.column_plan == replace(plan, role=ColumnRole.KEY)


@pytest.mark.parametrize(
    ("legacy_type", "catalog_type", "family"),
    [
        ("uuid", "UUID", TypeFamily.UUID),
        ("bytea", "BLOB", TypeFamily.BINARY),
        ("USER-DEFINED", "ENUM('x')", TypeFamily.ENUM),
        ("ARRAY", "INTEGER[]", TypeFamily.ARRAY),
        ("USER-DEFINED", "STRUCT(x INTEGER)", TypeFamily.STRUCT),
        ("USER-DEFINED", "MAP(VARCHAR, INTEGER)", TypeFamily.MAP),
        ("json", "JSON", TypeFamily.OTHER),
    ],
)
def test_recognized_catalog_families_keep_legacy_classification(
    legacy_type: str, catalog_type: str, family: TypeFamily
) -> None:
    assert NativeFamily is TypeFamily
    assert parse_type(catalog_type).family is family
    assert PostgresDialect().classify(legacy_type) is TypeFamily.OTHER
    assert DuckDBDialect().classify(catalog_type) is TypeFamily.OTHER


def test_native_types_and_plan_are_immutable() -> None:
    pg_base = NativeType("postgres", "numeric(50,-2)", ("pg_catalog", "numeric"))
    domain = NativeType("postgres", "amount", ("public", "amount"))
    src_spec = replace(
        parse_type("DECIMAL(32,2)"), native=pg_base, params=DecimalParams(50, -2), domains=(domain,)
    )
    src = CatalogColumn("v", src_spec)
    tgt = _col("V", "UHUGEINT")
    tgt_spec = tgt.type_spec
    planner = _planner_for(_col("id"), src, tgt)
    plan = planner.plan([_col("id"), src], [_col("id"), tgt], ["id"])
    value = plan.column_plans[1]
    assert value.source.type_spec is src_spec
    assert value.target.type_spec is tgt_spec
    assert value.compare_as is TypeFamily.DECIMAL
    assert value.l1 is CanonicalForm.EXACT_DECIMAL
    assert src_spec.params == DecimalParams(50, -2) and src_spec.domains == (domain,)
    assert src_spec.native == pg_base
    assert value.source.required_capabilities == {Capability.EXACT_DECIMAL}
    assert value.target.required_capabilities == {Capability.EXACT_INTEGER}
    for model, attribute, replacement in (
        (value, "mode", ComparisonMode.UNVERIFIED),
        (value.source.type_spec, "params", None),
        (plan.key, "components", ()),
        (planner, "key_normalize", True),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(model, attribute, replacement)


@pytest.mark.parametrize("reverse", [False, True])
def test_native_float_widening_and_fixed_width_padding(reverse: bool) -> None:
    real = _col("score", "REAL")
    double = _col("SCORE", "DOUBLE")
    text = _col("label", "CHAR(12)")
    padding = CatalogColumn(
        "label",
        replace(parse_type("VARCHAR"), params=TextParams(12, fixed_width=True)),
    )
    source, target = [real, padding], [double, text]
    if reverse:
        source, target = target, source
    planner = _planner_for(*source, *target, rules=_RULES)
    plan = planner.plan(source, target, ["label", "score"])
    label, score = plan.key.components
    assert plan.key.mode is ComparisonMode.STRICT
    assert score.l1 is CanonicalForm.FLOAT64_BITS
    native_real, native_double = (
        (score.target, score.source) if reverse else (score.source, score.target)
    )
    assert native_real.type_spec.params == FloatParams(24)
    assert native_real.native_rules == (NativeRule.WIDEN_FLOAT32,)
    assert native_double.type_spec.params == FloatParams(53)
    assert native_double.native_rules == ()
    fixed, varying = (label.target, label.source) if reverse else (label.source, label.target)
    assert fixed.native_rules == (NativeRule.STRIP_FIXED_WIDTH_PADDING,)
    assert varying.native_rules == ()
    assert score.rules == label.rules == PlanNormalizationRules()


@pytest.mark.parametrize(
    ("src", "tgt", "rules", "requirements"),
    [
        (
            "BIGINT",
            "DECIMAL(20,3)",
            PlanNormalizationRules(decimal_scale=0),
            {Capability.DECIMAL_ROUNDING},
        ),
        (
            "DECIMAL(20,1)",
            "DECIMAL(20,3)",
            PlanNormalizationRules(decimal_scale=0),
            {Capability.DECIMAL_ROUNDING},
        ),
        ("REAL", "DOUBLE", PlanNormalizationRules(float_digits=8), {Capability.FLOAT_ROUNDING}),
        (
            "VARCHAR",
            "CHAR(3)",
            PlanNormalizationRules(trim_strings=True, case_insensitive=True),
            {Capability.ASCII_TRIM, Capability.UNICODE_LOWER},
        ),
        (
            "TIMESTAMP_NS",
            "TIMESTAMP",
            PlanNormalizationRules(timestamp_precision=6),
            {Capability.TIMESTAMP_TRUNCATION},
        ),
        (
            "TIMESTAMP WITH TIME ZONE",
            "TIMESTAMP WITH TIME ZONE",
            PlanNormalizationRules(timestamp_precision=6),
            {Capability.TIMESTAMP_TRUNCATION},
        ),
    ],
)
def test_applicable_normalizations(
    src: str, tgt: str, rules: PlanNormalizationRules, requirements: set[Capability]
) -> None:
    left, right = _col("v", src), _col("V", tgt)
    planner = _planner_for(left, right, rules=_RULES, effective_rules=(rules,))
    plan = planner.plan_column(left, right, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.NORMALIZED and plan.rules == rules
    assert requirements <= plan.source.confirmed_capabilities
    assert requirements <= plan.target.confirmed_capabilities
    assert planner.plan_column(right, left, ColumnRole.VALUE) == replace(
        plan, source=plan.target, target=plan.source
    )
    if rules.float_digits is not None:
        assert plan.l1 is plan.l2 is CanonicalForm.FLOAT64_ROUNDED


@pytest.mark.parametrize(
    "family",
    [
        TypeFamily.INTEGER,
        TypeFamily.BOOLEAN,
        TypeFamily.DATE,
        TypeFamily.UUID,
        TypeFamily.BINARY,
        TypeFamily.ENUM,
    ],
)
def test_inapplicable_normalizations_leave_pair_strict(family: TypeFamily) -> None:
    column = _col("v", _DESCRIPTORS[family])
    plan = replace(_PLANNER, rules=_RULES).plan_column(column, column, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.STRICT
    assert plan.rules == PlanNormalizationRules()


def test_explicit_options_do_not_create_cross_family_comparisons() -> None:
    planner = replace(_PLANNER, rules=_RULES, key_normalize=True)
    wall, instant = _col("v", "TIMESTAMP"), _col("v", "TIMESTAMP WITH TIME ZONE")
    value = planner.plan_column(wall, instant, ColumnRole.VALUE)
    assert value.mode is ComparisonMode.UNVERIFIED and value.reason is PlanReason.INCOMPATIBLE_TYPES
    with pytest.raises(PlanError) as exc:
        planner.plan_column(wall, instant, ColumnRole.KEY)
    assert exc.value.reason is PlanReason.UNSUPPORTED_KEY


def test_composite_key_opt_in_only_applies_matching_options() -> None:
    src = [_col("id"), _col("area", "TEXT"), _col("score", "DOUBLE"), _col("value", "DECIMAL(7,3)")]
    tgt = [replace(column, name=column.name.upper()) for column in reversed(src)]
    key = ["aReA", "SCORE", "ID"]
    planner = _planner_for(
        *src,
        *tgt,
        rules=_RULES,
        effective_rules=(
            PlanNormalizationRules(decimal_scale=0),
            PlanNormalizationRules(float_digits=8),
            PlanNormalizationRules(trim_strings=True, case_insensitive=True),
        ),
    )
    strict = planner.plan(src, tgt, key, columns=["value"])
    normalized = replace(planner, key_normalize=True).plan(src, tgt, key, columns=["value"])
    assert [plan.source.name for plan in strict.key.components] == ["area", "score", "id"]
    assert [plan.target.name for plan in normalized.key.components] == ["AREA", "SCORE", "ID"]
    assert strict.key.mode is ComparisonMode.STRICT
    assert not strict.key.normalization_requested
    assert all(plan.rules == PlanNormalizationRules() for plan in strict.key.components)
    assert normalized.key.mode is ComparisonMode.NORMALIZED
    assert normalized.key.normalization_requested
    text, floating, integer = normalized.key.components
    assert text.rules == PlanNormalizationRules(trim_strings=True, case_insensitive=True)
    assert floating.rules == PlanNormalizationRules(float_digits=8)
    assert integer.mode is ComparisonMode.STRICT
    assert normalized.column_plans[-1] == strict.column_plans[-1]
    assert normalized.column_plans[-1].rules == PlanNormalizationRules(decimal_scale=0)


@pytest.mark.parametrize(
    "rules", [PlanNormalizationRules(), PlanNormalizationRules(trim_strings=True)]
)
def test_opt_in_with_no_applicable_rules_keeps_effective_key_strict(
    rules: PlanNormalizationRules,
) -> None:
    cols = [_col("id"), _col("label", "VARCHAR")]
    planner = _planner_for(*cols, rules=rules, effective_rules=(rules,))
    plan = replace(planner, key_normalize=True).plan(cols, cols, ["id"])
    assert plan.key.normalization_requested
    assert plan.key.mode is ComparisonMode.STRICT


@pytest.mark.parametrize(
    ("payload", "explicit"),
    [("{}", None), ('{"timestamp_precision":null}', None), ('{"timestamp_precision":6}', 6)],
)
def test_timestamp_rule_json_round_trip(payload: str, explicit: int | None) -> None:
    before = PlanNormalizationRules.model_validate_json(payload)
    after = PlanNormalizationRules.model_validate_json(before.model_dump_json(exclude_unset=True))
    assert before.model_fields_set == after.model_fields_set
    assert before == after
    assert PlanNormalizationRules.model_validate_json(before.model_dump_json()) == after
    assert after.timestamp_precision == explicit
    nanos, micros = _col("date", "TIMESTAMP_NS"), _col("date", "TIMESTAMP")
    planner = _planner_for(nanos, micros, rules=after, effective_rules=(after,))
    plan = planner.plan_column(nanos, micros, ColumnRole.VALUE)
    assert plan.rules.timestamp_precision == explicit
    assert plan.source.type_spec.params == TemporalParams(9)
    assert plan.target.type_spec.params == TemporalParams(6)
    assert plan.mode is (ComparisonMode.STRICT if explicit is None else ComparisonMode.NORMALIZED)
    assert NormalizationRules.model_validate_json("{}").timestamp_precision == 6


@pytest.mark.parametrize(
    ("name", "lower", "upper"),
    [("timestamp_precision", 0, 9), ("decimal_scale", 0, 18), ("float_digits", 1, 17)],
)
def test_planner_normalization_rule_bounds(name: str, lower: int, upper: int) -> None:
    for value in (None, lower, upper):
        assert PlanNormalizationRules.model_validate({name: value}).model_dump()[name] == value
    for value in (lower - 1, upper + 1):
        with pytest.raises(ValidationError):
            PlanNormalizationRules.model_validate({name: value})


@pytest.mark.parametrize("name", ["timestamp_precision", "decimal_scale", "float_digits"])
@pytest.mark.parametrize("value", ["1", 1.0, True])
def test_plan_rules_require_integer_inputs_legacy_coerces(name: str, value: object) -> None:
    with pytest.raises(ValidationError):
        PlanNormalizationRules.model_validate({name: value})
    assert NormalizationRules.model_validate({name: value}).model_dump()[name] == 1


@pytest.mark.parametrize("name", ["timestamp_precision", "decimal_scale", "float_digits"])
def test_plan_rules_and_legacy_reject_fractional_integer_settings(name: str) -> None:
    with pytest.raises(ValidationError):
        PlanNormalizationRules.model_validate({name: 1.5})
    with pytest.raises(ValidationError):
        NormalizationRules.model_validate({name: 1.5})


@pytest.mark.parametrize("name", ["trim_strings", "case_insensitive"])
@pytest.mark.parametrize("value", [1, "true"])
def test_plan_rules_require_boolean_flags_legacy_coerces(name: str, value: object) -> None:
    for flag in (True, False):
        assert PlanNormalizationRules.model_validate({name: flag}).model_dump()[name] is flag
    with pytest.raises(ValidationError):
        PlanNormalizationRules.model_validate({name: value})
    assert NormalizationRules.model_validate({name: value}).model_dump()[name] is True


@pytest.mark.parametrize("precision", [None, 7, 8, 9])
def test_plan_timestamp_precision_accepts_native_precision_and_nanoseconds(
    precision: int | None,
) -> None:
    assert PlanNormalizationRules(timestamp_precision=precision).timestamp_precision == precision
    with pytest.raises(ValidationError):
        NormalizationRules.model_validate({"timestamp_precision": precision})


@pytest.mark.parametrize("unknown", ["timestamp_precison", "float_precision"])
def test_planner_rules_reject_unknown_fields(unknown: str) -> None:
    payload = f'{{"{unknown}": 3}}'
    with pytest.raises(ValidationError) as exc:
        PlanNormalizationRules.model_validate_json(payload)
    assert exc.value.errors()[0]["type"] == "extra_forbidden"
    assert exc.value.errors()[0]["loc"] == (unknown,)
    assert NormalizationRules.model_validate_json(payload) == NormalizationRules()


@pytest.mark.parametrize("precision", [0, 9])
def test_timestamp_precision_endpoints_are_explicit_rules(precision: int) -> None:
    column = _col("v", "TIMESTAMP_NS")
    rules = PlanNormalizationRules(timestamp_precision=precision)
    planner = _planner_for(column, rules=rules, effective_rules=(rules,))
    plan = planner.plan_column(column, column, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.NORMALIZED and plan.rules.timestamp_precision == precision


def test_enum_label_set_difference_is_separate_from_equality_mode() -> None:
    left = _col("v", "ENUM('one', 'two')")
    reordered = _col("v", "ENUM('two', 'one')")
    different = _col("v", "ENUM('one', 'three')")
    planner = _planner_for(left, reordered, different)
    reordered_plan = planner.plan_column(left, reordered, ColumnRole.KEY)
    different_plan = planner.plan_column(left, different, ColumnRole.VALUE)
    assert reordered_plan.mode is different_plan.mode is ComparisonMode.STRICT
    assert not reordered_plan.enum_label_set_differs
    assert different_plan.enum_label_set_differs


def test_recognition_alone_does_not_confirm_capabilities() -> None:
    column = _col("id")
    plan = Planner().plan_column(column, column, ColumnRole.VALUE)
    assert plan.compare_as is TypeFamily.INTEGER
    assert plan.mode is ComparisonMode.UNVERIFIED
    assert plan.reason is PlanReason.CAPABILITY_UNAVAILABLE
    assert plan.l1 is plan.l2 is None
    assert plan.candidate_form is CanonicalForm.EXACT_DECIMAL
    assert (
        plan.source.required_capabilities
        == plan.target.required_capabilities
        == {Capability.EXACT_INTEGER}
    )
    assert plan.source.confirmed_capabilities == plan.target.confirmed_capabilities == frozenset()
    with pytest.raises(PlanError) as exc:
        Planner().plan_column(column, column, ColumnRole.KEY)
    assert exc.value.reason is PlanReason.UNSUPPORTED_KEY
    assert exc.value.column_plan == replace(plan, role=ColumnRole.KEY)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize(
    ("src", "tgt", "missing"),
    [
        ("TIMESTAMP_NS", "TIMESTAMP", Capability.NANOSECOND_TIMESTAMP),
        ("REAL", "DOUBLE", Capability.WIDEN_FLOAT32),
        ("TIMESTAMP WITH TIME ZONE", "TIMESTAMP WITH TIME ZONE", Capability.UTC_INSTANT),
        ("VARCHAR", "VARCHAR", Capability.UTF8_TEXT),
        ("DECIMAL(38,1)", "BIGINT", Capability.EXACT_DECIMAL),
    ],
)
def test_strict_capability_failure_is_side_specific(
    src: str, tgt: str, missing: Capability, swap: bool
) -> None:
    left, right = _col("v", src), _col("v", tgt)
    left_caps, right_caps = _confirm([left], capabilities=_ALL - {missing}), _confirm([right])
    if swap:
        left, right, left_caps, right_caps = right, left, right_caps, left_caps
    plan = Planner(left_caps, right_caps).plan_column(left, right, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.UNVERIFIED and plan.rules == PlanNormalizationRules()
    assert plan.l1 is plan.l2 is None
    assert plan.reason is PlanReason.CAPABILITY_UNAVAILABLE
    incomplete, complete = (plan.target, plan.source) if swap else (plan.source, plan.target)
    assert incomplete.missing_capabilities == {missing}
    assert missing not in incomplete.confirmed_capabilities
    assert not complete.missing_capabilities


@pytest.mark.parametrize("role", list(ColumnRole))
@pytest.mark.parametrize(
    ("descriptor", "rule", "missing"),
    [
        ("VARCHAR", PlanNormalizationRules(case_insensitive=True), Capability.UNICODE_LOWER),
        ("VARCHAR", PlanNormalizationRules(trim_strings=True), Capability.ASCII_TRIM),
        ("DECIMAL(38,1)", PlanNormalizationRules(decimal_scale=0), Capability.DECIMAL_ROUNDING),
        ("REAL", PlanNormalizationRules(float_digits=8), Capability.FLOAT_ROUNDING),
        (
            "TIMESTAMP_NS",
            PlanNormalizationRules(timestamp_precision=6),
            Capability.TIMESTAMP_TRUNCATION,
        ),
        ("VARCHAR", PlanNormalizationRules(case_insensitive=True), Capability.UTF8_TEXT),
    ],
)
def test_applicable_unavailable_normalization_is_an_error(
    role: ColumnRole, descriptor: str, rule: PlanNormalizationRules, missing: Capability
) -> None:
    column = _col("v", descriptor)
    planner = Planner(
        _confirm([column], rule),
        _confirm([column], rule, _ALL - {missing}),
        rules=rule,
        key_normalize=True,
    )
    with pytest.raises(PlanError) as exc:
        planner.plan_column(column, column, role)
    assert exc.value.reason is PlanReason.NORMALIZATION_UNAVAILABLE
    assert exc.value.requested_rules == rule
    plan = exc.value.column_plan
    assert plan is not None
    assert plan.mode is ComparisonMode.UNVERIFIED
    assert plan.reason is PlanReason.CAPABILITY_UNAVAILABLE
    assert plan.l1 is plan.l2 is None
    assert plan.candidate_form is not None
    assert plan.rules == PlanNormalizationRules()
    assert plan.target.missing_capabilities == {missing}
    assert not plan.source.missing_capabilities


def test_strict_key_ignores_unavailable_user_normalization() -> None:
    column = _col("key", "VARCHAR")
    planner = _planner_for(column, rules=_RULES)
    plan = planner.plan([column], [column], ["key"])
    assert plan.key.mode is ComparisonMode.STRICT
    assert Capability.UNICODE_LOWER not in plan.key.components[0].target.required_capabilities


@pytest.mark.parametrize(
    ("confirmed", "unconfirmed", "operation"),
    [
        ("SMALLINT", "BIGINT", Capability.EXACT_INTEGER),
        ("DECIMAL(12,2)", "DECIMAL(38,2)", Capability.EXACT_DECIMAL),
        ("DOUBLE", "REAL", Capability.EXACT_FLOAT64),
        ("TIMESTAMP_MS", "TIMESTAMP_NS", Capability.EXTENDED_TIMESTAMP),
        ("VARCHAR", "CHAR(12)", Capability.UTF8_TEXT),
    ],
)
def test_confirmations_cover_only_the_exact_native_type(
    confirmed: str, unconfirmed: str, operation: Capability
) -> None:
    supported, other = _col("left", confirmed), _col("right", unconfirmed)
    evidence = _confirm([supported])
    planner = Planner(evidence, evidence)
    assert planner.plan_column(supported, supported, ColumnRole.VALUE).mode is ComparisonMode.STRICT
    plan = planner.plan_column(supported, other, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.UNVERIFIED
    assert not plan.source.missing_capabilities
    assert operation in plan.target.missing_capabilities
    assert not plan.target.confirmed_capabilities


@pytest.mark.parametrize(
    ("descriptor", "confirmed", "requested", "operation"),
    [
        ("DECIMAL(38,2)", {"decimal_scale": 0}, {"decimal_scale": 1}, Capability.DECIMAL_ROUNDING),
        ("DOUBLE", {"float_digits": 8}, {"float_digits": 9}, Capability.FLOAT_ROUNDING),
        (
            "TIMESTAMP_NS",
            {"timestamp_precision": 6},
            {"timestamp_precision": 8},
            Capability.TIMESTAMP_TRUNCATION,
        ),
        (
            "VARCHAR",
            {"case_insensitive": True},
            {"trim_strings": True, "case_insensitive": True},
            Capability.UNICODE_LOWER,
        ),
    ],
)
def test_confirmation_is_scoped_to_the_complete_rule_set(
    descriptor: str,
    confirmed: dict[str, object],
    requested: dict[str, object],
    operation: Capability,
) -> None:
    column = _col("v", descriptor)
    proved = PlanNormalizationRules.model_validate(confirmed)
    wanted = PlanNormalizationRules.model_validate(requested)
    planner = Planner(_confirm([column], proved), _confirm([column], proved), rules=proved)
    assert planner.plan_column(column, column, ColumnRole.VALUE).mode is ComparisonMode.NORMALIZED
    planner = replace(planner, rules=wanted, source_capabilities=_confirm([column], wanted))
    with pytest.raises(PlanError) as exc:
        planner.plan_column(column, column, ColumnRole.VALUE)
    assert exc.value.reason is PlanReason.NORMALIZATION_UNAVAILABLE
    assert exc.value.requested_rules == wanted
    plan = exc.value.column_plan
    assert plan is not None
    assert not plan.source.missing_capabilities
    assert operation in plan.target.missing_capabilities


def test_confirmation_for_a_different_form_cannot_enable_execution() -> None:
    column = _col("v", "DOUBLE")
    rules = PlanNormalizationRules(float_digits=8)
    matching = _confirm([column], rules)
    different = frozenset(replace(item, form=CanonicalForm.FLOAT64_BITS) for item in matching)
    with pytest.raises(PlanError) as exc:
        Planner(matching, different, rules).plan_column(column, column, ColumnRole.VALUE)
    assert exc.value.reason is PlanReason.NORMALIZATION_UNAVAILABLE
    plan = exc.value.column_plan
    assert plan is not None and not plan.target.confirmed_capabilities


@pytest.mark.parametrize("l1", [True, False])
def test_column_model_requires_both_forms_only_for_executable_plans(l1: bool) -> None:
    strict = _PLANNER.plan_column(_col("v"), _col("v"), ColumnRole.VALUE)
    unverified = Planner().plan_column(_col("v"), _col("v"), ColumnRole.VALUE)
    with pytest.raises(ValueError, match="requires both L1 and L2"):
        replace(strict, l1=None if l1 else strict.l1, l2=strict.l2 if l1 else None)
    with pytest.raises(ValueError, match="cannot have executable L1 or L2"):
        form = CanonicalForm.EXACT_DECIMAL
        replace(unverified, l1=form if l1 else None, l2=None if l1 else form)


def test_column_model_reports_distinct_invariant_failures() -> None:
    column = _col("v")
    strict = _PLANNER.plan_column(column, column, ColumnRole.VALUE)
    unverified = Planner().plan_column(column, column, ColumnRole.VALUE)
    with pytest.raises(ValueError, match="requires confirmed capabilities"):
        replace(strict, source=unverified.source)
    with pytest.raises(ValueError, match="requires a comparison family"):
        replace(strict, compare_as=None)
    with pytest.raises(ValueError, match="cannot have a refusal reason"):
        replace(strict, reason=PlanReason.INCOMPATIBLE_TYPES)
    with pytest.raises(ValueError, match="cannot have a candidate form"):
        replace(strict, candidate_form=CanonicalForm.EXACT_DECIMAL)
    with pytest.raises(ValueError, match="requires a refusal reason"):
        replace(unverified, reason=None)
    with pytest.raises(ValueError, match="mode must agree with the applied rules"):
        replace(strict, mode=ComparisonMode.NORMALIZED)
    with pytest.raises(ValueError, match="mode must agree with the applied rules"):
        replace(strict, rules=PlanNormalizationRules(decimal_scale=2))


@pytest.mark.parametrize(
    "column",
    [
        CatalogColumn("v", parse_type("STRUCT(")),
        CatalogColumn("v", replace(parse_type("INTEGER"), params=IntegerParams(0))),
        CatalogColumn("v", replace(parse_type("INTEGER"), params=IntegerParams(-1))),
        CatalogColumn("v", replace(parse_type("INTEGER"), params=IntegerParams(True))),
        CatalogColumn(
            "v", replace(parse_type("INTEGER"), params=IntegerParams(32, signed=cast(bool, 1)))
        ),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=None)),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=DecimalParams(0, 0))),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=DecimalParams(-1, 0))),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=DecimalParams(True, 0))),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=DecimalParams(5, True))),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=DecimalParams(5, None))),
        CatalogColumn("v", replace(parse_type("DECIMAL(5,2)"), params=DecimalParams(None, 2))),
        CatalogColumn("v", replace(parse_type("REAL"), params=FloatParams(16))),
        CatalogColumn("v", replace(parse_type("TIMESTAMP"), params=None)),
        CatalogColumn("v", replace(parse_type("TIMESTAMP"), params=TemporalParams(True))),
        CatalogColumn("v", replace(parse_type("TIMESTAMP"), params=TemporalParams(-1))),
        CatalogColumn("v", replace(parse_type("TIMESTAMP"), params=TemporalParams(10))),
        CatalogColumn("v", replace(parse_type("VARCHAR"), params=TextParams(-1))),
        CatalogColumn("v", replace(parse_type("ENUM('x')"), params=EnumParams(("x", "x")))),
    ],
)
def test_incomplete_type_metadata_never_falls_back_to_text(column: CatalogColumn) -> None:
    plan = _PLANNER.plan_column(column, column, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.UNVERIFIED
    assert plan.reason is PlanReason.INCOMPLETE_TYPE_METADATA
    assert plan.compare_as is None


@pytest.mark.parametrize("params", [DecimalParams(), DecimalParams(100, -2), DecimalParams(3, 5)])
def test_valid_postgres_decimal_metadata_is_comparable(params: DecimalParams) -> None:
    pg_numeric = NativeType("postgres", "numeric", ("pg_catalog", "numeric"))
    spec = TypeSpec(TypeFamily.DECIMAL, pg_numeric, params)
    column = CatalogColumn("v", spec)
    plan = _planner_for(column).plan_column(column, column, ColumnRole.VALUE)
    assert plan.mode is ComparisonMode.STRICT
    assert plan.source.type_spec.params == params


def test_verified_values_exclude_key_components_and_unverified_columns() -> None:
    columns = [_col("value"), _col("id"), _col("unsupported", "JSON"), _col("partition")]
    plan = _PLANNER.plan(columns, columns, ["partition", "id"])
    assert [item.source.name for item in plan.column_plans] == [
        "value",
        "id",
        "unsupported",
        "partition",
    ]
    assert [item.source.name for item in plan.key.components] == ["partition", "id"]
    assert [item.source.name for item in plan.verified_values] == ["value"]
    assert [item.source.name for item in plan.unverified_columns] == ["unsupported"]
    with pytest.raises(ValueError, match="requires executable key components"):
        KeyPlan(plan.unverified_columns, normalization_requested=False)
    with pytest.raises(ValueError, match="requires executable key components"):
        KeyPlan(plan.verified_values, normalization_requested=False)
    with pytest.raises(ValueError, match="components must be distinct"):
        KeyPlan(plan.key.components * 2, normalization_requested=False)


@pytest.mark.parametrize("role", list(ColumnRole))
@pytest.mark.parametrize("swap", [False, True])
def test_unreadable_selected_pair_on_either_side(role: ColumnRole, swap: bool) -> None:
    src, tgt = [_col("id"), _hidden("secret")], [_col("id"), _col("SECRET")]
    if swap:
        src, tgt = tgt, src
    keys = ["secret"] if role is ColumnRole.KEY else ["id"]
    columns = ["id"] if role is ColumnRole.KEY else ["secret"]
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(src, tgt, keys, columns=columns)
    error = exc.value
    assert error.reason is PlanReason.UNREADABLE_COLUMN and error.role is role
    assert error.unreadable == (
        UnreadableColumns(target=("secret",)) if swap else UnreadableColumns(source=("secret",))
    )
    assert error.column_plan is None


def test_unreadable_key_cannot_be_excluded() -> None:
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan([_hidden("id")], [_col("ID")], ["id"], exclude=["ID"])
    assert exc.value.reason is PlanReason.KEY_EXCLUDED
    assert exc.value.role is ColumnRole.KEY


@pytest.mark.parametrize("swap", [False, True])
def test_default_scope_records_unreadable_unmatched_column_as_schema_difference(swap: bool) -> None:
    src, tgt = [_col("id"), _col("v"), _hidden("secret")], [_col("ID"), _col("V")]
    if swap:
        src, tgt = tgt, src
    plan = _PLANNER.plan(src, tgt, ["id"])
    assert plan.only_in_source == (() if swap else ("secret",))
    assert plan.only_in_target == (("secret",) if swap else ())
    assert plan.unmatched_unreadable == UnreadableColumns(plan.only_in_source, plan.only_in_target)
    assert plan.excluded_unreadable == UnreadableColumns()
    assert plan.unverified_columns == ()
    assert [item.source.name for item in plan.verified_values] == (["V"] if swap else ["v"])
    assert [item.source.name for item in plan.column_plans] == (
        ["ID", "V"] if swap else ["id", "v"]
    )


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("role", list(ColumnRole))
def test_explicit_unreadable_unmatched_column_is_rejected(swap: bool, role: ColumnRole) -> None:
    src, tgt = [_col("id"), _hidden("secret")], [_col("ID")]
    if swap:
        src, tgt = tgt, src
    keys, columns = (["secret"], []) if role is ColumnRole.KEY else (["id"], ["secret"])
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(src, tgt, keys, columns=columns)
    assert exc.value.reason is PlanReason.UNREADABLE_COLUMN
    assert exc.value.role is role
    assert exc.value.unreadable == (
        UnreadableColumns(target=("secret",)) if swap else UnreadableColumns(source=("secret",))
    )


@pytest.mark.parametrize("swap", [False, True])
def test_excluded_unreadable_unmatched_column_is_outside_scope(swap: bool) -> None:
    src, tgt = [_col("id"), _hidden("secret")], [_col("ID")]
    if swap:
        src, tgt = tgt, src
    plan = _PLANNER.plan(src, tgt, ["id"], exclude=["SECRET"])
    assert plan.only_in_source == plan.only_in_target == ()
    assert plan.unmatched_unreadable == UnreadableColumns()
    assert plan.excluded_unreadable == (
        UnreadableColumns(target=("secret",)) if swap else UnreadableColumns(source=("secret",))
    )
    assert plan.unverified_columns == plan.verified_values == ()


@pytest.mark.parametrize("swap", [False, True])
def test_default_scope_includes_unreadable_matched_value(swap: bool) -> None:
    src, tgt = [_col("id"), _col("secret")], [_col("id"), _hidden("secret")]
    if swap:
        src, tgt = tgt, src
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(src, tgt, ["id"])
    assert exc.value.reason is PlanReason.UNREADABLE_COLUMN
    assert exc.value.role is ColumnRole.VALUE


@pytest.mark.parametrize("select", [False, True])
@pytest.mark.parametrize("unsupported", [False, True])
def test_out_of_scope_unreadable_values_are_information_only(
    select: bool, unsupported: bool
) -> None:
    descriptor = "INTEGER[]" if unsupported else "VARCHAR"
    source = [_col("id"), _hidden("private"), _col("v", descriptor)]
    target = [_col("ID"), _col("PRIVATE"), _col("v", descriptor), _hidden("target_private")]
    plan = _PLANNER.plan(
        source,
        target,
        ["id"],
        columns=["v"] if select else None,
        exclude=() if select else ["PRIVATE", "target_private"],
    )
    assert [plan.source.name for plan in plan.column_plans] == ["id", "v"]
    assert plan.excluded_unreadable == UnreadableColumns(("private",), ("target_private",))
    assert plan.unmatched_unreadable == UnreadableColumns()
    assert plan.only_in_source == plan.only_in_target == ()
    assert [plan.source.name for plan in plan.unverified_columns] == (["v"] if unsupported else [])


@pytest.mark.parametrize("swap", [False, True])
def test_unreadable_exact_match_wins_over_readable_case_variant(swap: bool) -> None:
    source = [_col("id"), _col("Amount"), _col("amount")]
    target = [_col("id"), _hidden("Amount"), _col("amount")]
    if swap:
        source, target = target, source
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(source, target, ["id"], columns=["Amount"])
    assert exc.value.reason is PlanReason.UNREADABLE_COLUMN
    good = _PLANNER.plan(source, target, ["id"], columns=["amount"])
    assert [(plan.source.name, plan.target.name) for plan in good.column_plans] == [
        ("id", "id"),
        ("amount", "amount"),
    ]


def test_unreadable_exact_alias_is_kept_even_if_unmatched() -> None:
    source = [_col("id"), _hidden("Amount"), _col("amount")]
    target = [_col("id"), _col("amount")]
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(source, target, ["id"], columns=["Amount"])
    assert exc.value.reason is PlanReason.UNREADABLE_COLUMN
    default = _PLANNER.plan(source, target, ["id"])
    assert default.only_in_source == ("Amount",)
    assert default.unmatched_unreadable == UnreadableColumns(source=("Amount",))
    assert [item.source.name for item in default.verified_values] == ["amount"]


@pytest.mark.parametrize("swap", [False, True])
def test_hidden_case_variants_participate_in_pair_and_selector_ambiguity(swap: bool) -> None:
    source = [_col("id"), _hidden("Amount"), _col("amount")]
    target = [_col("id"), _col("AMOUNT")]
    if swap:
        source, target = target, source
    for columns in (None, ["amount"]):
        with pytest.raises(PlanError) as exc:
            _PLANNER.plan(source, target, ["id"], columns=columns)
        assert exc.value.reason is PlanReason.AMBIGUOUS_PAIR
        assert exc.value.catalog_columns == ("AMOUNT", "Amount", "amount")
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(source, target, ["id"], exclude=["aMoUnT"])
    assert exc.value.reason is PlanReason.AMBIGUOUS_SELECTOR
    plan = _PLANNER.plan(source, target, ["id"], columns=["id"])
    assert len(plan.column_plans) == 1
    assert plan.excluded_unreadable == (
        UnreadableColumns(target=("Amount",)) if swap else UnreadableColumns(source=("Amount",))
    )


@pytest.mark.parametrize("swap", [False, True])
def test_unique_unreadable_case_variant_is_resolved_then_rejected(swap: bool) -> None:
    source, target = [_col("id"), _hidden("Amount")], [_col("id"), _col("amount")]
    if swap:
        source, target = target, source
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(source, target, ["id"], columns=["AMOUNT"])
    assert exc.value.reason is PlanReason.UNREADABLE_COLUMN


@pytest.mark.parametrize(
    ("key", "columns", "exclude", "reason"),
    [
        ([], None, [], PlanReason.NO_KEY),
        (["missing"], None, [], PlanReason.KEY_NOT_IN_BOTH_TABLES),
        (["solo"], None, [], PlanReason.KEY_NOT_IN_BOTH_TABLES),
        (["id", "ID"], None, [], PlanReason.DUPLICATE_KEY),
        (["id"], ["missing"], [], PlanReason.SELECTED_COLUMN_NOT_IN_BOTH_TABLES),
        (["id"], ["solo"], [], PlanReason.SELECTED_COLUMN_NOT_IN_BOTH_TABLES),
        (["id"], None, ["missing"], PlanReason.UNKNOWN_EXCLUSION),
        (["id"], ["v"], ["V"], PlanReason.SELECTED_COLUMN_EXCLUDED),
    ],
)
def test_invalid_selections(
    key: list[str], columns: list[str] | None, exclude: list[str], reason: PlanReason
) -> None:
    with pytest.raises(PlanError) as exc:
        _PLANNER.plan(
            [_col("id"), _col("v"), _col("solo")],
            [_col("ID"), _col("V")],
            key,
            columns=columns,
            exclude=exclude,
        )
    assert exc.value.reason is reason


@given(
    st.permutations((_col("id"), _col("Code"), _col("code"), _hidden("private"))),
    st.permutations((_col("ID"), _col("CODE"), _col("code"), _col("PRIVATE"))),
)
def test_selection_and_exact_first_matching_across_catalog_orders(
    source: list[CatalogColumn], target: list[CatalogColumn]
) -> None:
    plan = _PLANNER.plan(source, target, ["ID"], columns=["CODE", "code"])
    assert [(item.source.name, item.target.name) for item in plan.key.components] == [("id", "ID")]
    assert {item.source.name: item.target.name for item in plan.column_plans} == {
        "id": "ID",
        "Code": "CODE",
        "code": "code",
    }
    assert [item.source.name for item in plan.column_plans] == [
        item.name for item in source if item.readable
    ]
    assert plan.excluded_unreadable == UnreadableColumns(source=("private",))
    assert not plan.unverified_columns


@pytest.mark.parametrize("selection", [None, ["value", "code"]])
def test_preserved_schema_behavior_matches_legacy(selection: list[str] | None) -> None:
    source = [_col("value"), _col("id"), _col("Code"), _col("old"), _col("ignored"), _col("region")]
    target = [_col("REGION"), _col("ID"), _col("value"), _col("code"), _col("extra")]
    key = ["REGION", "id"]

    def legacy(columns: list[CatalogColumn]) -> list[Column]:
        return [Column(column.name, "INTEGER", TypeFamily.INTEGER) for column in columns]

    old_keys, old_values, old_schema = _prepare_schema(
        legacy(source), legacy(target), key, selection, ["ignored"]
    )
    plan = _PLANNER.plan(source, target, key, columns=selection, exclude=["ignored"])
    assert [item.source.name for item in plan.column_plans] == old_schema.compared_columns
    assert list(plan.only_in_source) == old_schema.only_in_source
    assert list(plan.only_in_target) == old_schema.only_in_target
    assert [(item.source.name, item.target.name) for item in plan.key.components] == [
        (pair.source.name, pair.target.name) for pair in old_keys
    ]
    assert [item.source.name for item in plan.column_plans if item.role is ColumnRole.VALUE] == [
        pair.name for pair in old_values
    ]


@pytest.mark.parametrize(
    ("selection", "expected_values", "only_in_source"),
    [(None, ["v", "other"], ("old",)), ([], [], ()), (["V"], ["v"], ())],
)
def test_planner_selection_distinguishes_none_empty_and_explicit(
    selection: list[str] | None, expected_values: list[str], only_in_source: tuple[str, ...]
) -> None:
    source = [_col("v"), _col("id"), _col("other"), _col("old"), _col("skip"), _col("part")]
    target = [_col("PART"), _col("ID"), _col("V"), _col("other"), _col("skip")]
    plan = _PLANNER.plan(source, target, ["PART", "id"], columns=selection, exclude=["skip"])
    assert [item.source.name for item in plan.key.components] == ["part", "id"]
    assert [item.source.name for item in plan.verified_values] == expected_values
    assert plan.only_in_source == only_in_source


def test_empty_selection_skips_unreadable_values_and_preserves_legacy_empty_selection() -> None:
    source = [_col("id"), _hidden("hidden"), _hidden("solo")]
    target = [_col("ID"), _col("hidden")]
    plan = _PLANNER.plan(source, target, ["id"], columns=[])
    assert [item.source.name for item in plan.column_plans] == ["id"]
    assert plan.verified_values == ()
    assert plan.only_in_source == plan.only_in_target == ()
    assert plan.excluded_unreadable == UnreadableColumns(source=("hidden", "solo"))
    assert plan.unmatched_unreadable == UnreadableColumns()
    legacy = [
        Column("id", "INTEGER", TypeFamily.INTEGER),
        Column("v", "INTEGER", TypeFamily.INTEGER),
    ]
    _, legacy_values, _ = _prepare_schema(legacy, legacy, ["id"], [], ())
    assert [pair.name for pair in legacy_values] == ["v"]


@pytest.mark.parametrize(
    ("src_type", "tgt_type", "comparison_family", "reason"),
    [
        ("INTEGER", "DECIMAL(20,3)", TypeFamily.DECIMAL, None),
        ("REAL", "DOUBLE", TypeFamily.FLOAT, None),
        ("BIGINT", "DOUBLE", None, PlanReason.INCOMPATIBLE_TYPES),
        ("DECIMAL(20,3)", "DOUBLE", None, PlanReason.INCOMPATIBLE_TYPES),
        ("TIMESTAMP", "TIMESTAMP WITH TIME ZONE", None, PlanReason.INCOMPATIBLE_TYPES),
        ("INTEGER", "VARCHAR", None, PlanReason.INCOMPATIBLE_TYPES),
        ("JSON", "JSON", None, PlanReason.UNSUPPORTED_TYPE),
    ],
)
def test_d0_scenarios_distinguish_legacy_plans_from_intended_changes(
    src_type: str, tgt_type: str, comparison_family: TypeFamily | None, reason: PlanReason | None
) -> None:
    dialect = DuckDBDialect()
    old_id = Column("id", "INTEGER", TypeFamily.INTEGER)
    _, old_values, old_schema = _prepare_schema(
        [old_id, dialect.column_from_row("v", src_type, None)],
        [old_id, dialect.column_from_row("v", tgt_type, None)],
        ["id"],
        None,
        (),
    )
    plan = _PLANNER.plan(
        [_col("id"), _col("v", src_type)], [_col("id"), _col("v", tgt_type)], ["id"]
    )
    assert old_schema.compared_columns == ["id", "v"]
    value = plan.column_plans[1]
    assert value.compare_as is comparison_family and value.reason is reason
    if reason is not None:
        assert plan.unverified_columns == (value,)
    elif comparison_family is TypeFamily.FLOAT:
        assert old_values[0].source.precision == old_values[0].target.precision == 24
        assert value.l1 is CanonicalForm.FLOAT64_BITS
        assert value.target.type_spec.params == FloatParams(53)
    else:
        assert old_values[0].source.family is old_values[0].target.family is TypeFamily.DECIMAL
        assert value.l1 is CanonicalForm.EXACT_DECIMAL
        assert value.source.type_spec.family is TypeFamily.INTEGER
