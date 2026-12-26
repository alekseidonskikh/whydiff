from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.backends import NULL_MARK, PsycopgBackend, unique_name
from whydiff.dialects.duckdb import DuckDBDialect
from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.text_boolean import (
    PhaseIssue,
    PhaseStatus,
    TextBooleanEngine,
    TextBooleanSession,
    decode_text_boolean_transport,
    text_boolean_evidence,
    text_boolean_projection_sql,
    text_boolean_session_sql,
    text_boolean_sql,
    text_boolean_transport_sql,
)
from whydiff.engine.planner import CanonicalForm, Capability, ComparisonMode, Planner
from whydiff.model import CatalogColumn, NativeType, TableRef, TextParams, TypeFamily, TypeSpec
from whydiff.normalize.reference_v2.boolean import canonical_boolean
from whydiff.normalize.reference_v2.text import canonical_text
from whydiff.normalize.rules import PlanNormalizationRules

_PG = TextBooleanEngine.POSTGRES
_DUCK = TextBooleanEngine.DUCKDB
_TEXT = CanonicalForm.UTF8_TEXT
_PG_BOOL = TypeSpec(
    TypeFamily.BOOLEAN, NativeType("postgres", "boolean", ("pg_catalog", "bool"), -1)
)
_MODES = [
    PlanNormalizationRules(trim_strings=trim, ascii_case_insensitive=lower)
    for trim in (False, True)
    for lower in (False, True)
]
_CORPUS = [
    None, "", NULL_MARK, "   ", "  A  ", "\tA\r\n", "\u00a0A\u2003", "ÉCOLE", "e\u0301",
    "é", "😀", "ΟΣ", "ΟΣ\u0301\u0391", "ΟΣ\u0301", "İSTANBUL", "ßẞ", " '\\\x02 ",
    "\U0010ffff", "\x7f\x80\u07ff\u0800\uffff\U00010000",
]  # fmt: skip


def _engine(backend: Any) -> TextBooleanEngine:
    return _DUCK if isinstance(backend.dialect, DuckDBDialect) else _PG


def _pg_text(name: str, length: int) -> TypeSpec:
    return TypeSpec(
        TypeFamily.TEXT,
        NativeType("postgres", f"{name}({length})", ("pg_catalog", name), length + 4),
        TextParams(length, name == "bpchar"),
    )


def _source(value: str | None, engine: TextBooleanEngine) -> str:
    if value is None:
        return "NULL"
    payload = value.encode().hex()
    if engine is _PG:
        return f"pg_catalog.convert_from(pg_catalog.decode('{payload}', 'hex'), 'UTF8')"
    return f"decode(from_hex('{payload}'))"


def _check_text(
    backend: Any,
    engine: TextBooleanEngine,
    spec: TypeSpec,
    expr: str,
    original: str | None,
    rules: PlanNormalizationRules,
    *,
    stored: str | None,
) -> bytes | None:
    canonical = text_boolean_sql("t.val", engine, spec, _TEXT, rules)
    transport = text_boolean_transport_sql("t.val", engine, spec)
    ((actual, length, raw),) = backend.execute(
        f"select l1, octet_length(l1), l2 from "
        f"(select {canonical} as l1, {transport} as l2 from (select {expr} as val) as t) as v"
    )
    value = decode_text_boolean_transport(raw, engine, spec)
    assert value == stored
    assert value is None or isinstance(value, str)
    fixed_width = isinstance(spec.params, TextParams) and spec.params.fixed_width
    expected = canonical_text(
        original,
        fixed_width=fixed_width,
        trim=rules.trim_strings,
        ascii_lower=rules.ascii_case_insensitive,
    )
    assert actual == expected
    assert length == (len(expected) if expected is not None else None)
    assert (
        canonical_text(
            value,
            fixed_width=fixed_width,
            trim=rules.trim_strings,
            ascii_lower=rules.ascii_case_insensitive,
        )
        == expected
    )
    return expected


@pytest.mark.parametrize("rules", _MODES)
def test_text_corpus(backend: Any, rules: PlanNormalizationRules) -> None:
    engine = _engine(backend)
    if engine is _PG:
        spec = _pg_text("varchar", 32)
        cast = "varchar(32)"
        corpus = _CORPUS
    else:
        spec = parse_type("VARCHAR")
        cast = "char(1)"
        corpus = [*_CORPUS, "\x00", " A\x00 B "]
    canonical = [
        _check_text(
            backend, engine, spec, f"({_source(value, engine)})::{cast}", value, rules, stored=value
        )
        for value in corpus
    ]
    assert canonical[:3] == [
        None,
        b"",
        canonical_text(NULL_MARK, ascii_lower=rules.ascii_case_insensitive),
    ]
    assert len(set(canonical[:3])) == 3


@pytest.mark.parametrize("rules", _MODES)
@pytest.mark.postgres
def test_bpchar_padding_and_raw_transport(postgres: Any, rules: PlanNormalizationRules) -> None:
    for width in (1, 24):
        spec = _pg_text("bpchar", width)
        for value in _CORPUS:
            if value is not None and len(value) > width:
                continue
            stored = None if value is None else value.ljust(width, " ")
            _check_text(
                postgres,
                _PG,
                spec,
                f"({_source(value, _PG)})::char({width})",
                value,
                rules,
                stored=stored,
            )


@pytest.mark.postgres
@pytest.mark.parametrize("name", ["text", "varchar", "bpchar"])
def test_unbounded_postgres_native_projection(postgres: Any, name: str) -> None:
    spec = TypeSpec(
        TypeFamily.TEXT,
        NativeType("postgres", name, ("pg_catalog", name), -1),
        TextParams(fixed_width=name == "bpchar"),
    )
    value = " é😀 "
    _check_text(
        postgres, _PG, spec, f"({_source(value, _PG)})::{name}", value, _MODES[0], stored=value
    )
    evidence = text_boolean_evidence(_observed_session(postgres, _PG), spec, _TEXT, _MODES[0])
    assert not evidence.confirmations


@pytest.mark.postgres
def test_maximum_pg_typmod_supports_four_byte_characters(postgres: Any) -> None:
    width = 10_485_760
    spec = _pg_text("bpchar", width)
    rules = _MODES[-1]
    canonical = text_boolean_sql("v", _PG, spec, _TEXT, rules)
    transport = text_boolean_transport_sql("v", _PG, spec)
    assert postgres.execute(
        f"select octet_length({canonical}), octet_length({transport}) "
        f"from (select repeat(chr(128512), {width})::char({width}) as v) as t"
    ) == [(4 * width, 4 * width)]


@settings(
    max_examples=45, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    st.one_of(st.none(), st.text(alphabet=st.characters(codec="utf-8"), max_size=48)),
    st.integers(min_value=0, max_value=12),
    st.sampled_from(_MODES),
    st.booleans(),
)
def test_text_sql_python_properties(
    backend: Any, value: str | None, extra_width: int, rules: PlanNormalizationRules, fixed: bool
) -> None:
    engine = _engine(backend)
    if engine is _PG:
        # PostgreSQL UTF8 text has no native U+0000; DuckDB exercises it unchanged.
        value = value.replace("\x00", "\x01") if value is not None else None
        width = max(1, (len(value) if value is not None else 0) + extra_width)
        spec = _pg_text("bpchar" if fixed else "varchar", width)
        cast = f"char({width})" if fixed else f"varchar({width})"
        stored = value.ljust(width, " ") if fixed and value is not None else value
    else:
        spec = parse_type("VARCHAR")
        cast = "char(1)" if fixed else "varchar"
        stored = value
    _check_text(
        backend, engine, spec, f"({_source(value, engine)})::{cast}", value, rules, stored=stored
    )


def test_boolean_sql_and_independent_driver_values(backend: Any) -> None:
    engine = _engine(backend)
    spec = _PG_BOOL if engine is _PG else parse_type("BOOLEAN")
    canonical = text_boolean_sql("v", engine, spec, CanonicalForm.BOOLEAN, _MODES[0])
    transport = text_boolean_transport_sql("v", engine, spec)
    rows = backend.execute(
        f"select {canonical}, {transport} from (values (null::boolean), (false), (true)) as t(v)"
    )
    assert rows == [(None, None), (b"0", False), (b"1", True)]
    for (actual, raw), expected in zip(rows, (None, False, True), strict=True):
        value = decode_text_boolean_transport(raw, engine, spec)
        assert value is expected
        assert actual == canonical_boolean(expected)


@pytest.mark.postgres
def test_postgres_boolean_uses_native_truth_values_with_custom_equality(postgres: Any) -> None:
    schema = unique_name("d3b_bool_equality")
    postgres.execute("begin")
    try:
        postgres.execute(f"create schema {schema}")
        postgres.execute(
            f"create function {schema}.other_equality(boolean, boolean) returns boolean "
            "language sql immutable strict as 'select not ($1 operator(pg_catalog.=) $2)'"
        )
        postgres.execute(
            f"create operator {schema}.= (leftarg = boolean, rightarg = boolean, "
            f"function = {schema}.other_equality)"
        )
        postgres.execute(f"set local search_path to {schema}, pg_catalog")
        assert postgres.execute("select true = true, false = false, null::boolean = true") == [
            (False, False, None)
        ]
        canonical = text_boolean_sql("v", _PG, _PG_BOOL, CanonicalForm.BOOLEAN, _MODES[0])
        transport = text_boolean_transport_sql("v", _PG, _PG_BOOL)
        rows = postgres.execute(
            f"select {canonical}, {transport} "
            "from (values (1, true), (2, false), (3, null::boolean)) as t(n, v) order by n"
        )
        assert rows == [(b"1", True), (b"0", False), (None, None)]
        for (actual, raw), original in zip(rows, (True, False, None), strict=True):
            assert decode_text_boolean_transport(raw, _PG, _PG_BOOL) is original
            assert actual == canonical_boolean(original)
    finally:
        postgres.execute("rollback")


@pytest.mark.postgres
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("output", ["hex", "escape"])
def test_postgres_bytea_text_transport_with_real_cursor(
    postgres: PsycopgBackend, binary: bool, output: str
) -> None:
    width = 4096
    spec = _pg_text("bpchar", width)
    original = " é😀\tA "
    stored = original.ljust(width, " ")
    source = _source(original, _PG)
    canonical = text_boolean_sql("v", _PG, spec, _TEXT, _MODES[-1])
    transport = text_boolean_transport_sql("v", _PG, spec)
    postgres.execute("begin")
    try:
        postgres.execute(f"set local bytea_output = '{output}'")
        rows = postgres.execute(
            f"select {canonical}, {transport} from "
            f"(values (1, ({source})::char({width})), (2, null::char({width}))) as t(n, v) "
            "order by n",
            binary=binary,
        )
        assert rows == [("é😀\ta".encode(), stored.encode()), (None, None)]
        for (actual, raw), expected in zip(rows, (stored, None), strict=True):
            value = decode_text_boolean_transport(raw, _PG, spec)
            assert value == expected
            assert actual == canonical_text(expected, fixed_width=True, trim=True, ascii_lower=True)
    finally:
        postgres.execute("rollback")


@pytest.mark.postgres
def test_postgres_collations_and_unicode_lower(postgres: Any) -> None:
    spec = _pg_text("varchar", 32)
    for collation in ('"C"', '"und-x-icu"', '"tr-x-icu"'):
        value = " İSTANBUL ΟΣ ßẞ e\u0301 "
        expr = f"({_source(value, _PG)})::varchar(32) collate {collation}"
        for rules in _MODES:
            _check_text(postgres, _PG, spec, expr, value, rules, stored=value)
    assert postgres.execute(
        "select lower('İSTANBUL' collate \"C\"), lower('İSTANBUL' collate \"und-x-icu\"), "
        "lower('İSTANBUL' collate \"tr-x-icu\"), lower('ΟΣ' collate \"und-x-icu\")"
    ) == [("İstanbul", "i\u0307stanbul", "istanbul", "ος")]


@pytest.mark.duckdb
def test_duckdb_collations_do_not_change_ascii_or_characterwise_lower(duckdb_backend: Any) -> None:
    spec = parse_type("VARCHAR")
    for collation in ("nocase", "noaccent"):
        value = " İSTANBUL ΟΣ ßẞ e\u0301 "
        expr = f"({_source(value, _DUCK)}) collate {collation}"
        for rules in _MODES:
            _check_text(duckdb_backend, _DUCK, spec, expr, value, rules, stored=value)
    rows = duckdb_backend.execute(
        "select lower('ΟΣ'), lower('İSTANBUL' collate nocase), lower('ßẞ')"
    )
    assert rows == [("\u03bf\u03c3", "istanbul", "ßß")]
    assert canonical_text("ΟΣ", unicode_lower=True) == "ος".encode()
    assert canonical_text("İSTANBUL", unicode_lower=True) == "i\u0307stanbul".encode()


@pytest.mark.duckdb
@pytest.mark.parametrize("signature", ["trim(a, b)", "translate(a, b, c)", "encode(a)"])
def test_duckdb_user_macros_do_not_shadow_canonicalization(
    duckdb_backend: Any, signature: str
) -> None:
    duckdb_backend.execute(f"create macro {signature} as 'X'")
    spec = parse_type("VARCHAR")
    expr = text_boolean_sql("' Ab '", _DUCK, spec, _TEXT, _MODES[-1])
    assert duckdb_backend.execute(f"select {expr}") == [(b"ab",)]


def test_normalized_keys_preserve_colliding_rows(backend: Any) -> None:
    engine = _engine(backend)
    spec = _pg_text("varchar", 8) if engine is _PG else parse_type("VARCHAR")
    canonical = text_boolean_sql("raw", engine, spec, _TEXT, _MODES[-1])
    strict = text_boolean_sql("raw", engine, spec, _TEXT, _MODES[0])
    raw = "(values ('A'::varchar(8)), ('a '::varchar(8))) as t(raw)"
    assert backend.execute(f"select {strict}, count(*) from {raw} group by 1 order by 1") == [
        (b"A", 1),
        (b"a ", 1),
    ]
    assert backend.execute(f"select {canonical}, count(*) from {raw} group by 1") == [(b"a", 2)]


@pytest.mark.postgres
@pytest.mark.duckdb
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fixed_width", [False, True])
@pytest.mark.parametrize("rules", _MODES)
def test_cross_db_text_sql_parity(
    postgres: Any,
    duckdb_backend: Any,
    reverse: bool,
    fixed_width: bool,
    rules: PlanNormalizationRules,
) -> None:
    pg_spec = _pg_text("bpchar" if fixed_width else "varchar", 16)
    pg_cast = "char(16)" if fixed_width else "varchar(16)"
    duck_spec = parse_type("VARCHAR")
    for left, right, strict_equal, trim_equal, ascii_equal in (
        ("é😀", "é😀", True, True, True),
        ("A   ", "A   ", not fixed_width, True, False),
        ("A", "a", False, False, True),
        ("É", "é", False, False, False),
        ("é", "e\u0301", False, False, False),
        (None, NULL_MARK, False, False, False),
    ):
        projected = [
            _check_text(
                postgres,
                _PG,
                pg_spec,
                f"({_source(left, _PG)})::{pg_cast}",
                left,
                rules,
                stored=left.ljust(16, " ") if fixed_width and left is not None else left,
            ),
            _check_text(
                duckdb_backend,
                _DUCK,
                duck_spec,
                f"({_source(right, _DUCK)})::char(16)",
                right,
                rules,
                stored=right,
            ),
        ]
        first, second = reversed(projected) if reverse else projected
        assert (first == second) == (
            strict_equal
            or (trim_equal and rules.trim_strings)
            or (ascii_equal and rules.ascii_case_insensitive)
        )


@pytest.mark.postgres
@pytest.mark.duckdb
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fixed_width", [False, True])
def test_cross_db_text_key_plan(
    postgres: Any, duckdb_backend: Any, reverse: bool, fixed_width: bool
) -> None:
    rules = _MODES[-1]
    pg_spec = _pg_text("bpchar" if fixed_width else "varchar", 16)
    pg_side = (_observed_session(postgres, _PG), pg_spec)
    duck_side = (_observed_session(duckdb_backend, _DUCK), parse_type("VARCHAR"))
    (source, src), (target, tgt) = (duck_side, pg_side) if reverse else (pg_side, duck_side)
    source_evidence, target_evidence = [
        [text_boolean_evidence(session, spec, _TEXT, rule) for rule in (_MODES[0], rules)]
        for session, spec in ((source, src), (target, tgt))
    ]
    if any(evidence.l1.issue is PhaseIssue.BUILD for evidence in source_evidence + target_evidence):
        reason = "Positive text key plan requires a reviewed backend build"
        if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
    for evidence in source_evidence + target_evidence:
        assert evidence.l1.status is evidence.l2.status is PhaseStatus.VERIFIED
        assert evidence.confirmations
    source_caps = source_evidence[0].confirmations | source_evidence[1].confirmations
    target_caps = target_evidence[0].confirmations | target_evidence[1].confirmations
    columns = ([CatalogColumn("v", src)], [CatalogColumn("v", tgt)])
    strict = Planner(source_caps, target_caps, rules=rules).plan(*columns, ["v"]).key.components[0]
    assert strict.mode is ComparisonMode.STRICT and strict.rules == _MODES[0]
    normalized = (
        Planner(source_caps, target_caps, rules=rules, key_normalize=True)
        .plan(*columns, ["v"])
        .key.components[0]
    )
    assert normalized.mode is ComparisonMode.NORMALIZED and normalized.rules == rules
    assert normalized.l1 is normalized.l2 is _TEXT

    pg_type = "char(16)" if fixed_width else "varchar(16)"
    for backend, session, spec, cast in (
        (postgres, pg_side[0], pg_spec, pg_type),
        (duckdb_backend, duck_side[0], duck_side[1], "varchar"),
    ):
        projection = [("v", spec, _TEXT, normalized.rules)]
        (l1,) = text_boolean_projection_sql(projection, session)
        (l2,) = text_boolean_projection_sql(projection, session, transport=True)
        row = f"(select ' Ab '::{cast} as v) as t"
        ((canonical,),) = backend.execute(f"select {l1} from {row}")
        ((raw,),) = backend.execute(f"select {l2} from {row}")
        assert canonical == b"ab"
        native = decode_text_boolean_transport(raw, session.engine, spec)
        assert native == (" Ab ".ljust(16) if session.engine is _PG and fixed_width else " Ab ")


def _catalog(backend: Any, ref: TableRef) -> Sequence[TypeSpec]:
    dialect = backend.dialect
    columns = dialect.catalog_columns_from_rows(backend.execute(dialect.catalog_columns_query(ref)))
    return [column.type_spec for column in columns if column.type_spec is not None]


def _observed_session(backend: Any, engine: TextBooleanEngine) -> TextBooleanSession:
    ((version, build, *settings),) = backend.execute(text_boolean_session_sql(engine))
    if engine is _PG:
        import psycopg
        from psycopg import pq

        server_encoding, client_encoding, bytea_output = settings
        transport = f"psycopg {psycopg.__version__}/{pq.__impl__}/{pq.version()}"
    else:
        import duckdb

        server_encoding = client_encoding = bytea_output = None
        transport = f"duckdb {duckdb.__version__}"
    return TextBooleanSession(
        engine,
        version,
        build,
        server_encoding=server_encoding,
        client_encoding=client_encoding,
        transport_build=transport,
        reviewed_build=True,
        reviewed_sql_primitives=True,
        reviewed_transport=True,
        bytea_output=bytea_output,
    )


def test_capability_uses_observed_catalog_and_session(backend: Any) -> None:
    engine = _engine(backend)
    session = _observed_session(backend, engine)
    name = unique_name("d3b_text_boolean")
    ref = TableRef("public" if engine is _PG else "main", name)
    backend.execute(f"create table {ref.schema}.{name}(b boolean, s char(3))")
    try:
        boolean, text = _catalog(backend, ref)
        assert text.params == (TextParams(3, True) if engine is _PG else TextParams())
        for spec, form, rules, operation in (
            (boolean, CanonicalForm.BOOLEAN, _MODES[0], Capability.BOOLEAN),
            (text, _TEXT, _MODES[-1], Capability.ASCII_LOWER),
        ):
            evidence = text_boolean_evidence(session, spec, form, rules)
            reviewed = engine is _DUCK or session.build in {
                "PostgreSQL 16.16 (Ubuntu 16.16-0ubuntu0.24.04.1) on x86_64-pc-linux-gnu, "
                "compiled by gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, 64-bit",
                "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
                "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit",
            }
            assert (evidence.l1.status is PhaseStatus.VERIFIED) == reviewed
            assert (evidence.l2.status is PhaseStatus.VERIFIED) == reviewed
            assert (operation in {item.capability for item in evidence.confirmations}) == reviewed
            if not reviewed:
                assert evidence.l1.issue is evidence.l2.issue is PhaseIssue.BUILD
    finally:
        backend.execute(f"drop table {ref.schema}.{name}")
