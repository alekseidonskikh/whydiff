from __future__ import annotations

import math
import struct
from dataclasses import replace
from decimal import Decimal, localcontext

import pytest
from hypothesis import given
from hypothesis import strategies as st

from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.numeric import (
    NumericEngine,
    NumericEvidenceIssue,
    NumericSession,
    NumericSupport,
    numeric_evidence,
)
from whydiff.engine.planner import CanonicalForm, Capability, ComparisonMode, PlanError, Planner
from whydiff.model import CatalogColumn, FloatParams, NativeType, TypeFamily, TypeSpec
from whydiff.normalize.reference_v2.numeric import canonical_decimal, canonical_float
from whydiff.normalize.rules import PlanNormalizationRules


@pytest.mark.parametrize(
    ("text", "scale", "expected"),
    [
        ("1.50000", None, "1.5"),
        ("-1.225", 2, "-1.23"),
        ("1.2249", 2, "1.22"),
        ("999.995", 2, "1000"),
        ("-0.049", 1, "0"),
        ("-0.005", 2, "-0.01"),
        ("1E+100", 18, "1" + "0" * 100),
        ("1E-100", 18, "0"),
        ("sNaN", 1, "NaN"),
        ("-Infinity", 0, "-Infinity"),
    ],
)
def test_decimal_tokens(text: str, scale: int | None, expected: str) -> None:
    with localcontext() as context:
        context.prec = 2
        assert canonical_decimal(Decimal(text), scale) == expected


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [
        (2.675, 3, "268e-2"),
        (2.674999952316284, 3, "267e-2"),
        (-2.675, 3, "-268e-2"),
        (9.95, 2, "1e1"),
        (math.ulp(0), 17, "5e-324"),
        (float.fromhex("0x1.fffffffffffffp+1023"), 1, "2e308"),
        (-0.0, None, "0"),
        (math.nan, None, "NaN"),
        (-math.inf, 4, "-Infinity"),
    ],
)
def test_float_tokens(value: float, digits: int | None, expected: str) -> None:
    assert canonical_float(value, digits) == expected


@given(st.floats(allow_nan=False, allow_infinity=False, width=64))
def test_strict_bits_preserve_finite_nonzero_values(value: float) -> None:
    token = canonical_float(value)
    if value:
        assert struct.unpack(">d", bytes.fromhex(token))[0] == value
    else:
        assert token == "0"


@given(
    st.integers(-(10**60), 10**60),
    st.integers(0, 60),
    st.integers(0, 18),
)
def test_decimal_rounding_against_integer_arithmetic(coefficient: int, n: int, scale: int) -> None:
    magnitude = abs(coefficient)
    if n > scale:
        divisor = 10 ** (n - scale)
        units, remainder = divmod(magnitude, divisor)
        units += 2 * remainder >= divisor
        expected = Decimal(f"{'-' if coefficient < 0 else ''}{units}e-{scale}")
    else:
        expected = Decimal(f"{coefficient}e-{n}")
    assert Decimal(canonical_decimal(Decimal(f"{coefficient}e-{n}"), scale)) == expected


_PG_BUILD = (
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit"
)


@pytest.mark.parametrize("engine", list(NumericEngine))
def test_shortest_confirmation_is_independent_of_strict_float(engine: NumericEngine) -> None:
    if engine is NumericEngine.POSTGRES:
        spec = TypeSpec(
            TypeFamily.FLOAT,
            NativeType("postgres", "real", ("pg_catalog", "float4"), -1),
            FloatParams(24),
        )
        narrow = NumericSession(
            engine,
            "160016",
            _PG_BUILD,
            0,
            reviewed_transport=True,
            reviewed_build=True,
            reviewed_postgres_catalog=True,
        )
        full = replace(narrow, extra_float_digits=3)
        issue = NumericEvidenceIssue.POSTGRES_FLOAT_OUTPUT
        without_catalog = replace(full, reviewed_postgres_catalog=False)
        for form, rules in (
            (CanonicalForm.FLOAT64_BITS, PlanNormalizationRules()),
            (CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=3)),
        ):
            denied = numeric_evidence(without_catalog, spec, form, rules)
            assert denied.support is NumericSupport.NOT_VERIFIED
            assert denied.issue is NumericEvidenceIssue.POSTGRES_CATALOG
            assert not denied.confirmations
    else:
        spec = parse_type("FLOAT")
        narrow = NumericSession(
            engine,
            "v2.0.1",
            "8d78114e90",
            reviewed_transport=True,
            reviewed_build=True,
            reviewed_duckdb_catalog=True,
            duckdb_default_collation="",
            duckdb_old_implicit_casting=False,
        )
        full = replace(narrow, reviewed_duckdb_int128=True)
        issue = NumericEvidenceIssue.DUCKDB_FORMATTER

    rules = PlanNormalizationRules(float_digits=3)
    short_form, bit_form = CanonicalForm.FLOAT64_ROUNDED, CanonicalForm.FLOAT64_BITS
    unverified = numeric_evidence(narrow, spec, short_form, rules)
    assert unverified.support is NumericSupport.NOT_VERIFIED
    assert unverified.issue is issue
    assert not unverified.confirmations
    strict = numeric_evidence(narrow, spec, bit_form, PlanNormalizationRules())
    assert strict.support is NumericSupport.VERIFIED and strict.issue is None
    bits = strict.confirmations
    assert {item.capability for item in bits} == {
        Capability.EXACT_FLOAT64,
        Capability.WIDEN_FLOAT32,
    }
    normalized = numeric_evidence(full, spec, short_form, rules)
    assert normalized.support is NumericSupport.VERIFIED and normalized.issue is None
    rounded = normalized.confirmations
    assert {item.capability for item in rounded} == {
        Capability.EXACT_FLOAT64,
        Capability.WIDEN_FLOAT32,
        Capability.FLOAT_ROUNDING,
    }
    column = CatalogColumn("x", spec)
    assert Planner(bits, bits).plan([column], [column], ["x"]).key.mode is ComparisonMode.STRICT
    with pytest.raises(PlanError, match="normalization_unavailable"):
        Planner(bits, rounded, rules=rules, key_normalize=True).plan([column], [column], ["x"])
    plan = Planner(rounded, rounded, rules=rules, key_normalize=True).plan(
        [column], [column], ["x"]
    )
    assert plan.key.mode is ComparisonMode.NORMALIZED
    for session, issue in (
        (replace(full, build="unknown"), NumericEvidenceIssue.BUILD),
        (replace(full, reviewed_build=False), NumericEvidenceIssue.BUILD),
        (replace(full, reviewed_transport=False), NumericEvidenceIssue.TRANSPORT),
    ):
        denied = numeric_evidence(session, spec, short_form, rules)
        assert denied.support is NumericSupport.NOT_VERIFIED
        assert denied.issue is issue and not denied.confirmations


@pytest.mark.parametrize(
    ("descriptor", "support"),
    [
        ("SMALLINT", NumericSupport.VERIFIED),
        ("INT", NumericSupport.VERIFIED),
        ("BIGINT", NumericSupport.VERIFIED),
        ("DECIMAL(38,38)", NumericSupport.VERIFIED),
        ("TINYINT", NumericSupport.UNSUPPORTED),
        ("UBIGINT", NumericSupport.UNSUPPORTED),
        ("HUGEINT", NumericSupport.UNSUPPORTED),
        ("DECIMAL(39,1)", NumericSupport.UNSUPPORTED),
        ("DECIMAL(18,3)[]", NumericSupport.UNSUPPORTED),
        ("DECIMAL(18,3)[4]", NumericSupport.UNSUPPORTED),
        ("DECIMAL(18,3)[][]", NumericSupport.UNSUPPORTED),
        ("JSON", NumericSupport.UNSUPPORTED),
    ],
)
@pytest.mark.parametrize("scale", [None, 2])
def test_duckdb_native_type_scope(
    descriptor: str, support: NumericSupport, scale: int | None
) -> None:
    gate = NumericSession(
        NumericEngine.DUCKDB,
        "v2.0.1",
        "8d78114e90",
        reviewed_transport=True,
        reviewed_build=True,
        reviewed_duckdb_catalog=True,
        duckdb_default_collation="",
        duckdb_old_implicit_casting=False,
    )
    spec = parse_type(descriptor)
    evidence = numeric_evidence(
        gate, spec, CanonicalForm.EXACT_DECIMAL, PlanNormalizationRules(decimal_scale=scale)
    )
    assert evidence.support is support
    assert bool(evidence.confirmations) is (support is NumericSupport.VERIFIED)
    if support is NumericSupport.UNSUPPORTED:
        assert evidence.issue is NumericEvidenceIssue.NATIVE_TYPE


def test_duckdb_confirmation_requires_catalog_and_observed_settings() -> None:
    session = NumericSession(
        NumericEngine.DUCKDB,
        "v2.0.1",
        "8d78114e90",
        reviewed_transport=True,
        reviewed_build=True,
        reviewed_duckdb_catalog=True,
        duckdb_default_collation="",
        duckdb_old_implicit_casting=False,
    )
    for candidate, issue in (
        (replace(session, reviewed_duckdb_catalog=False), NumericEvidenceIssue.DUCKDB_CATALOG),
        (replace(session, duckdb_default_collation=None), NumericEvidenceIssue.DUCKDB_SETTINGS),
        (replace(session, duckdb_default_collation="nocase"), NumericEvidenceIssue.DUCKDB_SETTINGS),
        (replace(session, duckdb_old_implicit_casting=None), NumericEvidenceIssue.DUCKDB_SETTINGS),
        (replace(session, duckdb_old_implicit_casting=True), NumericEvidenceIssue.DUCKDB_SETTINGS),
    ):
        for descriptor, form, rules in (
            ("BIGINT", CanonicalForm.EXACT_DECIMAL, PlanNormalizationRules()),
            ("DECIMAL(18,3)", CanonicalForm.EXACT_DECIMAL, PlanNormalizationRules(decimal_scale=2)),
            ("FLOAT", CanonicalForm.FLOAT64_BITS, PlanNormalizationRules()),
            ("DOUBLE", CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=6)),
        ):
            actual = numeric_evidence(candidate, parse_type(descriptor), form, rules)
            assert actual.support is NumericSupport.NOT_VERIFIED
            assert actual.issue is issue
            assert not actual.confirmations
