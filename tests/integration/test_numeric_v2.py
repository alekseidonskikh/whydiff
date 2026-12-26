"""Conformance of the isolated numeric path on real database engines."""

from __future__ import annotations

import math
import random
import struct
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from tests.backends import unique_name
from tests.float_oracle import bits64, decimal_token, float32, float64, half_up, shortest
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

_DECIMAL_WIDTHS = (4, 9, 18, 38)


def engine_for(backend: Any) -> NumericEngine:
    return (
        NumericEngine.POSTGRES
        if isinstance(backend.dialect, PostgresDialect)
        else NumericEngine.DUCKDB
    )


def observed_session(backend: Any) -> NumericSession:
    engine = engine_for(backend)
    first, second, *settings = backend.execute(numeric_session_sql(engine))[0]
    if engine is NumericEngine.POSTGRES:
        return NumericSession(engine, str(first), str(second), int(settings[0]))
    collation, old_implicit_casting = settings
    assert isinstance(collation, str) and isinstance(old_implicit_casting, bool)
    return NumericSession(
        engine,
        str(first),
        str(second),
        duckdb_default_collation=collation,
        duckdb_old_implicit_casting=old_implicit_casting,
    )


def encoded_token_sql(backend: Any, expr: str) -> str:
    dialect = backend.dialect
    separator = dialect.literal(LENGTH_SEPARATOR)
    null = dialect.literal(NULL_TOKEN)
    return f"coalesce({dialect.byte_length_text_sql(expr)} || {separator} || {expr}, {null})"


def _assert_numeric_resolution(backend: Any, engine: NumericEngine, table: str) -> None:
    columns = (
        ("s", TypeFamily.INTEGER, -32768),
        ("i", TypeFamily.INTEGER, 2147483647),
        ("b", TypeFamily.INTEGER, 9007199254740993),
        ("n", TypeFamily.DECIMAL, Decimal("-9.9950")),
        ("r", TypeFamily.FLOAT, float32(0x402B3333)),
        ("d", TypeFamily.FLOAT, float64(0x4392790B28C3EBB6)),
    )
    for column, family, original in columns:
        settings = (
            (
                (CanonicalForm.FLOAT64_BITS, PlanNormalizationRules()),
                (CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=3)),
                (CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=17)),
            )
            if family is TypeFamily.FLOAT
            else (
                (CanonicalForm.EXACT_DECIMAL, PlanNormalizationRules()),
                (CanonicalForm.EXACT_DECIMAL, PlanNormalizationRules(decimal_scale=2)),
            )
        )
        transport = numeric_transport_sql(column, engine, family)
        statements = [numeric_sql(column, engine, form, rules) for form, rules in settings]
        first, second = backend.execute(
            f"select {transport}, {', '.join(statements)} from {table} order by row_id"
        )
        raw, *canonical = first
        native = decode_numeric_transport(raw, engine, family)
        if isinstance(original, float):
            assert isinstance(native, float) and bits64(native) == bits64(original)
        else:
            assert type(native) is type(original) and native == original
        assert canonical == [canonical_numeric(original, form, rules) for form, rules in settings]
        assert second == (None,) * (len(statements) + 1)


def test_numeric_resolution_with_same_named_catalog_objects(backend: Any) -> None:
    engine = engine_for(backend)
    table = unique_name("d3a1_numbers")
    schema = unique_name("d3a1_names")
    backend.execute("begin")
    try:
        backend.execute(
            f"create temporary table {table}(row_id integer, s smallint, i integer, "
            "b bigint, n decimal(12, 4), r real, d double precision)"
        )
        backend.execute(
            f"insert into {table} values "
            "(1, -32768, 2147483647, 9007199254740993, -9.9950, 2.675, 3.327768586445736e17), "
            "(2, null, null, null, null, null, null)"
        )
        _assert_numeric_resolution(backend, engine, table)
        backend.execute(f"create schema {schema}")
        if engine is NumericEngine.POSTGRES:
            backend.execute(f"create type {schema}.float8 as enum ('fixture')")
            backend.execute(
                f"create function {schema}.ascii(text) returns integer "
                "language sql immutable strict as 'select 1'"
            )
            backend.execute(
                f"create function {schema}.float8send(double precision) returns bytea "
                "language sql immutable strict as 'select pg_catalog.decode('''', ''hex'')'"
            )
            backend.execute(
                f"create function {schema}.other_subtract(integer, integer) returns integer "
                "language sql immutable strict as 'select 1'"
            )
            backend.execute(
                f"create operator {schema}.- (leftarg = integer, rightarg = integer, "
                f"function = {schema}.other_subtract)"
            )
            backend.execute(f"set local search_path to {schema}, pg_catalog, pg_temp")
            assert backend.execute("select ascii('A'), 8 - 2") == [(1, 1)]
        else:
            backend.execute(f"create type {schema}.\"double\" as enum ('fixture')")
            backend.execute(f"create macro {schema}.printf(a, b) as 'fixture'")
            backend.execute(f'create macro {schema}."-"(a, b) as 1')
            backend.execute(f"create macro {schema}.\"||\"(a, b) as 'fixture'")
            backend.execute(f"set search_path = '{schema},main'")
            assert backend.execute("select printf('%d', 2), 8 - 2, 'x' || 'y'") == [
                ("fixture", 1, "fixture")
            ]
        _assert_numeric_resolution(backend, engine, table)
    finally:
        backend.execute("rollback")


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
    for scale in (None, 0, 2, 18):
        rules = PlanNormalizationRules(decimal_scale=scale)
        form = CanonicalForm.EXACT_DECIMAL
        left = numeric_sql("id", engine, form, rules)
        right = numeric_sql("n", engine, form, rules)

        ls, rs = encoded_token_sql(backend, "a"), encoded_token_sql(backend, "b")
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


@pytest.mark.postgres
@pytest.mark.duckdb
@pytest.mark.parametrize("precision", _DECIMAL_WIDTHS)
def test_decimal_equal_precision_and_scale(
    postgres: Any, duckdb_backend: Any, precision: int
) -> None:
    # The four precisions reach DuckDB's INT16, INT32, INT64 and INT128 storage.
    cases = (
        (None, None, None, None),
        ("0", "0", "0", "0"),
        ("0.001", "0.001", "0", "0"),
        ("-0.001", "-0.001", "0", "0"),
        ("0.125", "0.125", "0", "0.13"),
        ("-0.125", "-0.125", "0", "-0.13"),
        ("0.995", "0.995", "1", "1"),
        ("-0.995", "-0.995", "-1", "-1"),
        ("0.9999", "0.9999", "1", "1"),
        ("-0.9999", "-0.9999", "-1", "-1"),
    )
    cross_backend: dict[int | None, list[tuple[int, int]]] = {}
    for backend in (duckdb_backend, postgres):
        engine = engine_for(backend)
        hash_sql = backend.dialect.hash60_sql("token")
        for native in (f"decimal({precision},{precision})", "decimal(38,4)"):
            values = ", ".join(
                f"({i}, {('null' if raw is None else repr(raw))}::{native})"
                for i, (raw, *_expected) in enumerate(cases)
            )
            for index, scale in enumerate((None, 0, 2), 1):
                rules = PlanNormalizationRules(decimal_scale=scale)
                rendered = numeric_sql("x", engine, CanonicalForm.EXACT_DECIMAL, rules)
                transport = numeric_transport_sql("x", engine, TypeFamily.DECIMAL)
                token = encoded_token_sql(backend, "canonical")
                query = (
                    f"select *, {hash_sql} as h from ("
                    f"select *, {token} as token from ("
                    f"select id, {transport} as original, {rendered} as canonical "
                    f"from (values {values}) s(id,x)) canonicalized) encoded"
                )
                rows = backend.execute(
                    f"select *, count(*) over (), sum(h) over () from ({query}) hashed order by id"
                )
                expected_hashes = []
                for (_, raw, text, tok, h, _, _), case in zip(rows, cases, strict=True):
                    source = None if case[0] is None else Decimal(case[0])
                    expected = case[index]
                    assert decode_numeric_transport(raw, engine, TypeFamily.DECIMAL) == source
                    assert text == expected
                    assert tok == encode_token(expected)
                    expected_hashes.append(hash_normalized((expected,)))
                    assert int(h) == expected_hashes[-1]
                count, checksum = rows[0][-2:]
                assert int(count) == len(cases)
                assert int(checksum) % CHECKSUM_MODULUS == sum(expected_hashes) % CHECKSUM_MODULUS
                cross_backend.setdefault(scale, []).append((int(count), int(checksum)))
    assert all(len(set(results)) == 1 for results in cross_backend.values())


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
    gate = replace(
        observed_session(duckdb_backend),
        reviewed_build=True,
        reviewed_transport=True,
        reviewed_duckdb_catalog=True,
    )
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


# Every example executes stateless SELECTs on the same connection.
_SQL_PROPERTY = settings(
    max_examples=24,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
_DECIMAL_SCALES = st.one_of(st.none(), st.integers(0, 18))


@st.composite
def integer_cases(draw: st.DrawFn) -> tuple[str, int | None]:
    native, width = draw(st.sampled_from((("smallint", 16), ("integer", 32), ("bigint", 64))))
    limit = 1 << (width - 1)
    value = draw(
        st.one_of(
            st.sampled_from((None, -limit, -1, 0, 1, limit - 1)),
            st.integers(-limit, limit - 1),
        )
    )
    return native, value


@st.composite
def decimal_cases(draw: st.DrawFn) -> tuple[str, Decimal | None]:
    precision = draw(st.one_of(st.sampled_from(_DECIMAL_WIDTHS), st.integers(1, 38)))
    scale = draw(st.one_of(st.just(precision), st.integers(0, precision)))
    limit = 10**precision - 1
    coefficient = draw(
        st.one_of(
            st.sampled_from((None, -limit, -5, -1, 0, 1, 5, limit)),
            st.integers(-limit, limit),
        )
    )
    value = None if coefficient is None else Decimal(f"{coefficient}e-{scale}")
    return f"decimal({precision},{scale})", value


def assert_exact_numeric_sql(
    backend: Any,
    family: TypeFamily,
    native: str,
    original: int | Decimal | None,
    scale: int | None,
) -> None:
    engine = engine_for(backend)
    form = CanonicalForm.EXACT_DECIMAL
    rules = PlanNormalizationRules(decimal_scale=scale)
    transport = numeric_transport_sql("x", engine, family)
    canonical = numeric_sql("x", engine, form, rules)
    if isinstance(original, Decimal):
        # DuckDB's DECIMAL(p,p) text parser requires fixed notation for some inputs.
        number = f"'{original:f}'"
    else:
        number = "null" if original is None else f"'{original}'"
    ((raw, token),) = backend.execute(
        f"select {transport}, {canonical} from (values ({number}::{native})) s(x)"
    )
    assert decode_numeric_transport(raw, engine, family) == original
    assert token == canonical_numeric(original, form, rules)


@_SQL_PROPERTY
@given(case=integer_cases(), scale=_DECIMAL_SCALES)
def test_integer_sql_property(
    backend: Any, case: tuple[str, int | None], scale: int | None
) -> None:
    native, original = case
    assert_exact_numeric_sql(backend, TypeFamily.INTEGER, native, original, scale)


@_SQL_PROPERTY
@given(case=decimal_cases(), scale=_DECIMAL_SCALES)
@example(case=("decimal(9,9)", Decimal("-5e-9")), scale=None)
def test_decimal_sql_property(
    backend: Any, case: tuple[str, Decimal | None], scale: int | None
) -> None:
    native, original = case
    assert_exact_numeric_sql(backend, TypeFamily.DECIMAL, native, original, scale)


@st.composite
def midpoint_cases(draw: st.DrawFn) -> tuple[str, float]:
    factor = 5**17
    odd_multiple = 2 * draw(st.integers((1 << 52) // factor + 1, ((1 << 53) - 1) // factor - 1)) + 1
    odd = odd_multiple * factor
    # Pick the even mantissa whose rounding interval contains this endpoint.
    mantissa = (odd + (1 if odd % 4 == 3 else -1)) // 2
    shift = draw(st.integers(1, 76))
    value = math.ldexp(float(mantissa), shift + 1)
    return "double precision", -value if draw(st.booleans()) else value


_FLOAT_CASES = st.one_of(
    st.integers(0, 0xFFFFFFFF).map(lambda b: ("real", float32(b))),
    st.integers(0, 0xFFFFFFFFFFFFFFFF).map(lambda b: ("double precision", float64(b))),
    st.sampled_from([1, 0x007FFFFF, 0x00800000, 0x7F7FFFFF]).map(lambda b: ("real", float32(b))),
    st.sampled_from([1, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x7FEFFFFFFFFFFFFF]).map(
        lambda b: ("double precision", float64(b))
    ),
    midpoint_cases(),
)


@_SQL_PROPERTY
@given(case=_FLOAT_CASES, digits=st.integers(1, 17))
def test_float_sql_property(backend: Any, case: tuple[str, float], digits: int) -> None:
    engine = engine_for(backend)
    if engine is NumericEngine.POSTGRES:
        backend.execute("set extra_float_digits = 3")
    native, original = case
    transport = numeric_transport_sql("x", engine, TypeFamily.FLOAT)
    strict = numeric_sql("x", engine, CanonicalForm.FLOAT64_BITS, PlanNormalizationRules())
    corrected = float_shortest_sql("x::double precision", engine)
    rounded = numeric_sql(
        "x", engine, CanonicalForm.FLOAT64_ROUNDED, PlanNormalizationRules(float_digits=digits)
    )
    ((raw, b, text, rounded_text),) = backend.execute(
        f"select {transport}, {strict}, {corrected}, {rounded} "
        f"from (values ({_finite_text(original)}::{native})) s(x)"
    )
    fetched = decode_numeric_transport(raw, engine, TypeFamily.FLOAT)
    assert isinstance(fetched, float)
    if math.isnan(original):
        assert math.isnan(fetched)
    else:
        assert bits64(fetched) == bits64(original)
    expected = shortest(original)
    assert decimal_token(Decimal(repr(original))) == expected
    assert decimal_token(Decimal(text)) == expected
    assert b == canonical_numeric(original, CanonicalForm.FLOAT64_BITS, PlanNormalizationRules())
    assert rounded_text == half_up(expected, digits)
