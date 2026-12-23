"""Conformance of the isolated numeric path on real database engines."""

from __future__ import annotations

import math
import random
import struct
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from tests.backends import unique_name
from whydiff.constants import CHECKSUM_MODULUS, LENGTH_SEPARATOR, NULL_TOKEN
from whydiff.dialects import PostgresDialect
from whydiff.dialects.numeric import (
    NumericEngine,
    NumericEvidenceIssue,
    NumericSession,
    NumericSupport,
    decode_numeric_transport,
    float_shortest_sql,
    numeric_evidence,
    numeric_session_sql,
    numeric_sql,
    numeric_transport_sql,
)
from whydiff.engine.planner import CanonicalForm
from whydiff.model import TypeFamily
from whydiff.normalize.reference import encode_token, hash_normalized
from whydiff.normalize.reference_v2.numeric import canonical_numeric
from whydiff.normalize.rules import PlanNormalizationRules


def engine_for(backend: Any) -> NumericEngine:
    return (
        NumericEngine.POSTGRES
        if isinstance(backend.dialect, PostgresDialect)
        else NumericEngine.DUCKDB
    )


def observed_session(backend: Any) -> NumericSession:
    engine = engine_for(backend)
    first, second, third = backend.execute(numeric_session_sql(engine))[0]
    return NumericSession(
        engine,
        str(first),
        str(second),
        int(third) if engine is NumericEngine.POSTGRES else None,
    )


def test_numeric_parity_and_checksum(backend: Any) -> None:
    engine = engine_for(backend)
    table = unique_name("d3a_decimal")
    numeric = "numeric" if engine is NumericEngine.POSTGRES else "decimal(38, 4)"
    backend.execute(f"create temporary table {table}(id bigint, n {numeric})")
    backend.execute(f"""insert into {table} values
        (9007199254740993, '1.0000'), (-9223372036854775808, '-0.0050'),
        (9223372036854775807, '9999999999999999999999999999999999.9950'),
        (1, null), (2, '0.0040'), (3, '9.9950')""")
    if engine is NumericEngine.POSTGRES:
        backend.execute(f"insert into {table} values (4, 'NaN'), (5, 'Infinity'), (6, '-Infinity')")
    raw_id = numeric_transport_sql("id", engine, TypeFamily.INTEGER)
    raw_value = numeric_transport_sql("n", engine, TypeFamily.DECIMAL)
    values = [
        (
            decode_numeric_transport(i, engine, TypeFamily.INTEGER),
            decode_numeric_transport(n, engine, TypeFamily.DECIMAL),
        )
        for i, n in backend.execute(f"select {raw_id}, {raw_value} from {table} order by id")
    ]
    assert values[:4] == [
        (-9223372036854775808, Decimal("-0.0050")),
        (1, None),
        (2, Decimal("0.0040")),
        (3, Decimal("9.9950")),
    ]
    assert values[-2:] == [
        (9007199254740993, Decimal("1.0000")),
        (9223372036854775807, Decimal("9999999999999999999999999999999999.9950")),
    ]
    dialect = backend.dialect
    separator = dialect.literal(LENGTH_SEPARATOR)
    null = dialect.literal(NULL_TOKEN)
    for scale in (None, 0, 2, 18):
        rules = PlanNormalizationRules(decimal_scale=scale)
        form = CanonicalForm.EXACT_DECIMAL
        left = numeric_sql("id", engine, form, rules)
        right = numeric_sql("n", engine, form, rules)

        def token(expr: str) -> str:
            return (
                f"coalesce({dialect.byte_length_text_sql(expr)} || {separator} || {expr}, {null})"
            )

        ls, rs = token("a"), token("b")
        canonical = f"select id, {left} as a, {right} as b from {table}"
        hashed = dialect.hash60_sql("ta || tb")
        per_row = (
            f"select id, a, b, ta, tb, {hashed} as h from ("
            f"select *, {ls} as ta, {rs} as tb from ({canonical}) c) t"
        )
        rows = backend.execute(f"{per_row} order by id")
        expected = [tuple(canonical_numeric(v, form, rules) for v in group) for group in values]
        for (_, a, b, ta, tb, row_hash), tokens in zip(rows, expected, strict=True):
            assert (a, b) == tokens
            assert (ta, tb) == tuple(encode_token(t) for t in tokens)
            assert int(row_hash) == hash_normalized(tokens)
        ((count, checksum),) = backend.execute(f"select count(*), sum(h) from ({per_row}) r")
        assert int(count) == len(expected)
        assert (
            int(checksum) % CHECKSUM_MODULUS
            == sum(map(hash_normalized, expected)) % CHECKSUM_MODULUS
        )


def test_postgres_numeric_full_width_carry_and_typmods(postgres: Any) -> None:
    engine = NumericEngine.POSTGRES
    form = CanonicalForm.EXACT_DECIMAL
    rules = PlanNormalizationRules(decimal_scale=0)
    full_carry = numeric_sql("(repeat('9', 131072) || '.5')::numeric", engine, form, rules)
    ((length, first, last),) = postgres.execute(
        f"select length(v), left(v, 3), right(v, 3) from (select {full_carry} as v) s"
    )
    assert (int(length), first, last) == (131073, "100", "000")
    for expression, expected in (
        ("1499::numeric(4,-2)", "1500"),
        ("0.00123::numeric(3,5)", "0.00123"),
    ):
        normalized = numeric_sql(expression, engine, form, PlanNormalizationRules())
        ((raw, token),) = postgres.execute(f"select {expression}, {normalized}")
        assert isinstance(raw, Decimal)
        assert token == canonical_numeric(raw, form, PlanNormalizationRules()) == expected


def test_postgres_float_output_settings(postgres: Any) -> None:
    engine = NumericEngine.POSTGRES
    boundary = float.fromhex("0x1.2790b28c3ebb6p+58")
    values = (boundary, float.fromhex("0x0.0000000000001p-1022"), 2.675)
    bits_rules = PlanNormalizationRules()
    round_rules = PlanNormalizationRules(float_digits=17)
    bits_form, round_form = CanonicalForm.FLOAT64_BITS, CanonicalForm.FLOAT64_ROUNDED
    bits = numeric_sql("x", engine, bits_form, bits_rules)
    rounded = numeric_sql("x", engine, round_form, round_rules)
    transport = numeric_transport_sql("x", engine, TypeFamily.FLOAT)
    for mode in (0, 1, 2, 3):
        postgres.execute(f"set extra_float_digits = {mode}")
        values_sql = ", ".join(f"('{v!r}'::double precision)" for v in values)
        projections = f"{transport}, {bits}" + (f", {rounded}" if mode else "")
        rows = postgres.execute(f"select {projections} from (values {values_sql}) a(x)")
        for (raw, token, *other), v in zip(rows, values, strict=True):
            assert decode_numeric_transport(raw, engine, TypeFamily.FLOAT) == v
            assert token == canonical_numeric(v, bits_form, bits_rules)
            if mode:
                assert other == [canonical_numeric(v, round_form, round_rules)]


def _float_from_bits(bits: int, width: int) -> float:
    return float(struct.unpack(">f" if width == 32 else ">d", bits.to_bytes(width // 8, "big"))[0])


def _finite_text(value: float | None) -> str:
    if value is None:
        return "null"
    if math.isnan(value):
        return "'NaN'"
    if value == math.inf:
        return "'Infinity'"
    if value == -math.inf:
        return "'-Infinity'"
    return f"'{value!r}'"


@pytest.mark.parametrize("width", [32, 64])
def test_float_sql_parity_bits_and_all_significant_digits(backend: Any, width: int) -> None:
    engine = engine_for(backend)
    if engine is NumericEngine.POSTGRES:
        backend.execute("set extra_float_digits = 3")
    else:
        backend.execute("set default_collation = nocase")
    native = "real" if width == 32 else "double precision"
    floats = [
        2.675,
        -2.675,
        1.125,
        9.95,
        1e17,
        float.fromhex("0x1.2790b28c3ebb6p+58"),
        float.fromhex("0x1.da56a4b0835c0p+88"),
        0.0,
        -0.0,
        math.nan,
        math.inf,
        -math.inf,
    ]
    if width == 32:
        floats = [float(struct.unpack(">f", struct.pack(">f", value))[0]) for value in floats]
        bits_cases = [1, (1 << 23) - 1, 1 << 23, 0x7F7FFFFF]
    else:
        bits_cases = [
            1,
            (1 << 52) - 1,
            1 << 52,
            (1 << 52) + 1,
            0x7FEFFFFFFFFFFFFF,
            0x433FFFFFFFFFFFFF,
            0x4340000000000000,
            0x4340000000000001,
        ]
        floats.extend([float(5**23 * 2**k) for k in (75, 76, 77)])
    rng = random.Random(31 + width)
    floats.extend(_float_from_bits(b, width) for b in bits_cases)
    floats.extend(_float_from_bits(rng.getrandbits(width), width) for _ in range(80))
    all_values = [*floats, None]
    table = unique_name("d3a_float")
    backend.execute(
        f"create temporary table {table}(id integer, x {native}, widened double precision)"
    )
    rows = ", ".join(
        f"({i}, {_finite_text(value)}::{native}, {_finite_text(value)}::double precision)"
        for i, value in enumerate(all_values)
    )
    backend.execute(f"insert into {table} values {rows}")
    for digits in [None, *range(1, 18)]:
        rules = PlanNormalizationRules(float_digits=digits)
        form = CanonicalForm.FLOAT64_BITS if digits is None else CanonicalForm.FLOAT64_ROUNDED
        canon = numeric_sql("s.x", engine, form, rules)
        wide = numeric_sql("s.widened", engine, form, rules)
        transport = numeric_transport_sql("s.x", engine, TypeFamily.FLOAT)
        observed = backend.execute(
            f"select {transport}, {canon}, {wide} from {table} s order by id"
        )
        for (raw, a, b), expected in zip(observed, all_values, strict=True):
            fetched = decode_numeric_transport(raw, engine, TypeFamily.FLOAT)
            assert fetched is None or isinstance(fetched, float)
            if expected is not None and not math.isnan(expected):
                assert fetched is not None
                assert struct.pack(">d", fetched) == struct.pack(">d", expected)
            elif expected is None:
                assert fetched is None
            else:
                assert fetched is not None and math.isnan(fetched)
            assert a == b == canonical_numeric(expected, form, rules), (
                engine,
                width,
                digits,
                expected,
            )


@pytest.mark.postgres
@pytest.mark.duckdb
@pytest.mark.parametrize("postgres_real", [False, True])
def test_real_double_orientations(postgres: Any, duckdb_backend: Any, postgres_real: bool) -> None:
    postgres.execute("set extra_float_digits = 3")
    expected = ("267e-2", "268e-2") if postgres_real else ("268e-2", "267e-2")
    for backend, real, want in zip(
        (postgres, duckdb_backend), (postgres_real, not postgres_real), expected, strict=True
    ):
        engine = engine_for(backend)
        cast_type = "real" if real else "double precision"
        # A plain identifier exercises DuckDB's correlated binding as well.
        statement = numeric_sql(
            "x", engine, CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=3)
        )
        ((token,),) = backend.execute(f"select {statement} from (values (2.675::{cast_type})) s(x)")
        assert token == want


def test_native_catalog_and_session_gate(backend: Any) -> None:
    engine = engine_for(backend)
    table = unique_name("d3a_catalog")
    # Use the same catalog projection an eventual caller will use.
    dialect = backend.dialect
    from whydiff.model import TableRef

    session = observed_session(backend)
    if engine is NumericEngine.POSTGRES:
        # The catalog hook resolves a persistent schema, so read a synthetic
        # table in the current transaction and roll back its creation.
        backend.execute("begin")
        ref = TableRef("public", table)
    else:
        ref = TableRef("main", table)
    try:
        temporary = "" if engine is NumericEngine.POSTGRES else "temporary "
        schema = "public." if engine is NumericEngine.POSTGRES else ""
        backend.execute(
            f"create {temporary}table {schema}{table}(i bigint, f real, d decimal(18,3))"
        )
        columns = dialect.catalog_columns_from_rows(
            backend.execute(dialect.catalog_columns_query(ref))
        )
        assert [c.name for c in columns] == ["i", "f", "d"]
        for col in columns:
            assert col.type_spec is not None
            form = CanonicalForm.FLOAT64_BITS if col.name == "f" else CanonicalForm.EXACT_DECIMAL
            evidence = numeric_evidence(session, col.type_spec, form, PlanNormalizationRules())
            assert evidence.support is NumericSupport.NOT_VERIFIED
            assert evidence.issue is NumericEvidenceIssue.BUILD
            assert not evidence.confirmations
    finally:
        if engine is NumericEngine.POSTGRES:
            backend.execute("rollback")


def test_duckdb_decimal_array_catalog_rejects_scalar_confirmations(duckdb_backend: Any) -> None:
    from whydiff.model import TableRef

    table = unique_name("d3a_decimal_array")
    duckdb_backend.execute(
        f"create temporary table {table}(scalar decimal(18,3), "
        "variable decimal(18,3)[], fixed decimal(18,3)[4], nested decimal(18,3)[][])"
    )
    dialect = duckdb_backend.dialect
    columns = dialect.catalog_columns_from_rows(
        duckdb_backend.execute(dialect.catalog_columns_query(TableRef("main", table)))
    )
    gate = replace(observed_session(duckdb_backend), reviewed_build=True, reviewed_transport=True)
    assert [col.name for col in columns] == ["scalar", "variable", "fixed", "nested"]
    for col in columns:
        assert col.type_spec is not None
        for scale in (None, 2):
            evidence = numeric_evidence(
                gate,
                col.type_spec,
                CanonicalForm.EXACT_DECIMAL,
                PlanNormalizationRules(decimal_scale=scale),
            )
            if col.name == "scalar":
                assert col.type_spec.family is TypeFamily.DECIMAL
                assert evidence.support is not NumericSupport.UNSUPPORTED
            else:
                assert col.type_spec.family is TypeFamily.ARRAY
                assert evidence.support is NumericSupport.UNSUPPORTED
                assert evidence.issue is NumericEvidenceIssue.NATIVE_TYPE
                assert not evidence.confirmations


def test_shortest_sql_before_half_up(backend: Any) -> None:
    engine = engine_for(backend)
    if engine is NumericEngine.POSTGRES:
        backend.execute("set search_path = pg_catalog, pg_temp")
        backend.execute("set extra_float_digits = 3")
    cases = (
        (float.fromhex("0x1.2790b28c3ebb6p+58"), "3.327768586445736e17"),
        (float.fromhex("0x1.da56a4b0835c0p+88"), "57344e22"),
        (float.fromhex("0x1.e353f7ced9168p-4"), "0.118"),
        (-0.00125, "-0.00125"),
    )
    shortest = float_shortest_sql("x", engine)
    rounded = numeric_sql(
        "x", engine, CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=2)
    )
    values = ", ".join(
        f"({i}, '{value!r}'::double precision)" for i, (value, _) in enumerate(cases)
    )
    rows = backend.execute(
        f"select {shortest}, {rounded} from (values {values}) s(id,x) order by id"
    )
    for (text, _), (_, expected) in zip(rows, cases, strict=True):
        assert Decimal(text) == Decimal(expected)
    assert rows[-1][1] == "-13e-4"
    if engine is NumericEngine.DUCKDB:
        assert rows[-1][0] == "-0.00125"
