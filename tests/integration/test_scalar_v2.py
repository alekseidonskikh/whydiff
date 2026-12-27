from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.backends import DuckDBBackend, PsycopgBackend, unique_name
from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.scalar import (
    ScalarEngine,
    ScalarSession,
    decode_scalar_transport,
    scalar_evidence,
    scalar_session_sql,
    scalar_sql,
    scalar_transport_sql,
)
from whydiff.dialects.text_boolean import PhaseIssue, PhaseStatus
from whydiff.engine.planner import (
    CanonicalForm,
    ColumnRole,
    ComparisonMode,
    PlanError,
    Planner,
    PlanReason,
)
from whydiff.model import CatalogColumn, EnumParams, NativeType, TableRef, TypeFamily, TypeSpec
from whydiff.normalize.reference_v2.scalar import (
    canonical_binary,
    canonical_enum_label,
    canonical_uuid,
)
from whydiff.normalize.rules import PlanNormalizationRules

_PG = ScalarEngine.POSTGRES
_DUCK = ScalarEngine.DUCKDB
_RULES = PlanNormalizationRules()
_FORMS = {
    TypeFamily.UUID: CanonicalForm.UUID,
    TypeFamily.BINARY: CanonicalForm.BINARY,
    TypeFamily.ENUM: CanonicalForm.ENUM_LABEL,
}
_CASES = settings(max_examples=35, suppress_health_check=[HealthCheck.function_scoped_fixture])
_UUIDS = [
    UUID(int=0), UUID(int=1), UUID(int=2**127 - 1), UUID(int=2**127), UUID(int=2**128 - 1),
    UUID("00112233-4455-6677-8899-aabbccddeeff"),
]  # fmt: skip
_HIGH_BYTE = bytes([255])
_LABELS = ("", "A", "a", " é ", "é", "e\u0301", "x'\\y", "😀", "😀" * 15 + "abc", "\x02NULL\x02")


def _engine(backend: Any) -> ScalarEngine:
    return _DUCK if isinstance(backend, DuckDBBackend) else _PG


def _spec(engine: ScalarEngine, family: TypeFamily) -> TypeSpec:
    if engine is _PG:
        name = "uuid" if family is TypeFamily.UUID else "bytea"
        return TypeSpec(family, NativeType("postgres", name, ("pg_catalog", name), -1))
    return parse_type("UUID" if family is TypeFamily.UUID else "BLOB")


def _uuid_input(engine: ScalarEngine, value: UUID | None) -> str:
    payload = "null" if value is None else f"'{str(value).upper()}'"
    qualified = "pg_catalog.uuid" if engine is _PG else "system.main.uuid"
    return f"cast({payload} as {qualified})"


def _bytes_input(engine: ScalarEngine, value: bytes | None) -> str:
    if value is None:
        return "null::pg_catalog.bytea" if engine is _PG else "null::system.main.blob"
    if engine is _PG:
        return f"pg_catalog.decode('{value.hex()}'::pg_catalog.text, 'hex'::pg_catalog.text)"
    return f"system.main.from_hex('{value.hex()}')"


def _select(
    backend: Any, source: str, spec: TypeSpec
) -> tuple[bytes | None, object, UUID | bytes | str | None]:
    engine = _engine(backend)
    l1 = scalar_sql("v", engine, spec, _FORMS[spec.family], _RULES)
    l2 = scalar_transport_sql("v", engine, spec)
    ((actual, raw),) = backend.execute(f"select {l1}, {l2} from ({source}) as t(v)")
    return actual, raw, decode_scalar_transport(raw, spec.family)


def _check_value(
    backend: Any, source: str, spec: TypeSpec, original: UUID | bytes | str | None
) -> bytes | None:
    token, raw, decoded = _select(backend, source, spec)
    assert type(decoded) is type(original)
    assert decoded == original
    if spec.family is TypeFamily.UUID:
        assert original is None or isinstance(original, UUID)
        assert decoded is None or isinstance(decoded, UUID)
        assert raw == (original.bytes if original is not None else None)
        assert token == canonical_uuid(original) == canonical_uuid(decoded)
    elif spec.family is TypeFamily.BINARY:
        assert original is None or isinstance(original, bytes)
        assert decoded is None or isinstance(decoded, bytes)
        assert raw == original
        assert token == canonical_binary(original) == canonical_binary(decoded)
    else:
        assert original is None or isinstance(original, str)
        assert decoded is None or isinstance(decoded, str)
        assert raw == original
        assert token == canonical_enum_label(original) == canonical_enum_label(decoded)
    return token


def test_uuid_and_binary_boundary_corpus(backend: Any) -> None:
    engine = _engine(backend)
    uuid_spec = _spec(engine, TypeFamily.UUID)
    tokens = [
        _check_value(backend, f"select {_uuid_input(engine, value)}", uuid_spec, value)
        for value in (None, *_UUIDS)
    ]
    assert len(set(tokens)) == len(tokens)
    assert tokens[0] is None
    assert tokens[-1] == b"00112233-4455-6677-8899-aabbccddeeff"
    binary_spec = _spec(engine, TypeFamily.BINARY)
    tokens = [
        _check_value(backend, f"select {_bytes_input(engine, value)}", binary_spec, value)
        for value in (None, b"", b"\0", b"\0\xff", bytes(range(256)), b"a" * 65_537)
    ]
    assert tokens[:4] == [None, b"", b"00", b"00ff"]


@_CASES
@given(st.uuids(), st.uuids())
def test_uuid_sql_python_parity(backend: Any, left: UUID, right: UUID) -> None:
    engine = _engine(backend)
    spec = _spec(engine, TypeFamily.UUID)
    left_token, right_token = [
        _check_value(backend, f"select {_uuid_input(engine, value)}", spec, value)
        for value in (left, right)
    ]
    assert (left_token == right_token) is (left == right)


@_CASES
@given(st.binary(max_size=256), st.binary(max_size=256))
def test_binary_sql_python_parity(backend: Any, left: bytes, right: bytes) -> None:
    engine = _engine(backend)
    spec = _spec(engine, TypeFamily.BINARY)
    left_token, right_token = [
        _check_value(backend, f"select {_bytes_input(engine, value)}", spec, value)
        for value in (left, right)
    ]
    assert (left_token == right_token) is (left == right)


def _literal(label: str) -> str:
    return "'" + label.replace("'", "''") + "'"


@contextmanager
def _enum(backend: Any, labels: tuple[str, ...]) -> Generator[tuple[str, TypeSpec], None, None]:
    engine = _engine(backend)
    literals = ", ".join(map(_literal, labels))
    backend.execute("begin")
    try:
        if engine is _PG:
            backend.execute("set local standard_conforming_strings = on")
            # A reused query could retain a prepared plan for a rolled-back type OID.
            name = f"pg_temp.{unique_name('d3c_labels')}"
            backend.execute(f"create type {name} as enum ({literals})")
        else:
            name = f"enum({literals})"
        backend.execute(f"create temp table d3c_labels_table (v {name})")
        dialect = backend.dialect
        schema = None
        if engine is _PG:
            ((schema,),) = backend.execute(
                "select nspname from pg_catalog.pg_namespace "
                "where oid = pg_catalog.pg_my_temp_schema()"
            )
        rows = backend.execute(dialect.catalog_columns_query(TableRef(schema, "d3c_labels_table")))
        (column,) = dialect.catalog_columns_from_rows(rows)
        spec = column.type_spec
        assert spec is not None and spec.family is TypeFamily.ENUM
        assert spec.params == EnumParams(labels)
        yield name, spec
    finally:
        backend.execute("rollback")


def _enum_value(name: str, label: str | None) -> str:
    literal = "null" if label is None else _literal(label)
    return f"select cast({literal} as {name})"


def test_enum_label_corpus_and_catalog(backend: Any) -> None:
    labels = _LABELS if _engine(backend) is _PG else (*_LABELS, "A\0B", "A\0", "\0")
    for order in (labels, labels[::-1]):
        with _enum(backend, order) as (name, spec):
            tokens = [
                _check_value(backend, _enum_value(name, value), spec, value)
                for value in (None, *labels)
            ]
            assert tokens[:4] == [None, b"", b"A", b"a"]
            assert len(set(tokens)) == len(tokens)


@_CASES
@given(
    st.lists(
        st.text(alphabet=st.characters(codec="utf-8", exclude_characters="\0"), max_size=15),
        min_size=1,
        max_size=8,
        unique=True,
    ),
    st.data(),
)
def test_enum_sql_python_parity(backend: Any, labels: list[str], data: st.DataObject) -> None:
    other = data.draw(st.sampled_from(labels))
    tokens = []
    for order in (tuple(labels), tuple(reversed(labels))):
        with _enum(backend, order) as (name, spec):
            first = _check_value(backend, _enum_value(name, labels[0]), spec, labels[0])
            second = _check_value(backend, _enum_value(name, other), spec, other)
            assert (first == second) is (labels[0] == other)
            tokens.append((first, second))
    assert tokens[0] == tokens[1]


@pytest.mark.duckdb
@pytest.mark.parametrize("count", [256, 65_536])
def test_duckdb_enum_code_widths(duckdb_backend: DuckDBBackend, count: int) -> None:
    # Let the engine build the dictionary, including the first label and the
    # last code beyond the previous storage width.
    duckdb_backend.execute(
        f"create type d3c_many as enum (select i::varchar from range({count}) t(i))"
    )
    duckdb_backend.execute("create temp table d3c_many_values (v d3c_many)")
    dialect = duckdb_backend.dialect
    rows = duckdb_backend.execute(dialect.catalog_columns_query(TableRef(None, "d3c_many_values")))
    (column,) = dialect.catalog_columns_from_rows(rows)
    spec = column.type_spec
    assert spec is not None and isinstance(spec.params, EnumParams)
    assert len(spec.params.labels) == count
    for label in ("0", str(count - 1)):
        _check_value(duckdb_backend, _enum_value("d3c_many", label), spec, label)


def _session(backend: Any, *, probe_build: bool = False) -> ScalarSession:
    engine = _engine(backend)
    # Older DuckDB releases can report a build through the PRAGMA statement.
    sql = "pragma version" if probe_build and engine is _DUCK else scalar_session_sql(engine)
    ((version, build, *encodings),) = backend.execute(sql)
    if engine is _PG:
        import psycopg
        from psycopg import pq

        transport = f"psycopg {psycopg.__version__}/{pq.__impl__}/{pq.version()}"
    else:
        import duckdb

        transport = f"duckdb {duckdb.__version__}"
    return ScalarSession(
        engine, version, build,
        server_encoding=encodings[0] if engine is _PG else None,
        client_encoding=encodings[1] if engine is _PG else None,
        transport_build=transport, reviewed_build=True, reviewed_l1_primitives=True,
        reviewed_l2_primitives=True, reviewed_transport=True,
    )  # fmt: skip


def _require_reviewed_session(backend: Any) -> None:
    session = _session(backend, probe_build=True)
    uuid = _spec(session.engine, TypeFamily.UUID)
    evidence = scalar_evidence(session, uuid, CanonicalForm.UUID, _RULES)
    if evidence.l1.issue is PhaseIssue.BUILD:
        reason = f"Scalar conformance requires a reviewed {session.engine} build"
    elif evidence.l2.issue is PhaseIssue.TRANSPORT:
        reason = f"Scalar conformance requires a reviewed {session.engine} transport"
    else:
        return
    if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") == "1":
        pytest.fail(reason, pytrace=False)
    pytest.skip(reason)


@pytest.mark.postgres
@pytest.mark.duckdb
def test_scalar_planner_and_cross_backend_parity(
    postgres: PsycopgBackend, duckdb_backend: DuckDBBackend
) -> None:
    _require_reviewed_session(postgres)
    _require_reviewed_session(duckdb_backend)
    left = (_PG, postgres)
    right = (_DUCK, duckdb_backend)
    for (a, a_db), (b, b_db) in ((left, right), (right, left)):
        for family in (TypeFamily.UUID, TypeFamily.BINARY):
            a_spec, b_spec = _spec(a, family), _spec(b, family)
            a_col, b_col = CatalogColumn("v", a_spec), CatalogColumn("v", b_spec)
            planner = Planner(
                scalar_evidence(_session(a_db), a_spec, _FORMS[family], _RULES).confirmations,
                scalar_evidence(_session(b_db), b_spec, _FORMS[family], _RULES).confirmations,
            )
            if family is TypeFamily.BINARY:
                plan = planner.plan_column(a_col, b_col, ColumnRole.VALUE)
                assert plan.reason is PlanReason.CAPABILITY_UNAVAILABLE
                with pytest.raises(PlanError) as error:
                    planner.plan_column(a_col, b_col, ColumnRole.KEY)
                assert error.value.reason is PlanReason.UNSUPPORTED_KEY
            else:
                plan = planner.plan_column(a_col, b_col, ColumnRole.KEY)
                assert plan.l1 is plan.l2 is CanonicalForm.UUID
                original = _UUIDS[-1]
                assert _select(a_db, f"select {_uuid_input(a, original)}", a_spec) == _select(
                    b_db, f"select {_uuid_input(b, original)}", b_spec
                )

        with (
            _enum(a_db, ("A", "é", "left only")) as (a_name, a_spec),
            _enum(b_db, ("é", "A")) as (b_name, b_spec),
        ):
            form = CanonicalForm.ENUM_LABEL
            a_col, b_col = CatalogColumn("v", a_spec), CatalogColumn("v", b_spec)
            planner = Planner(
                scalar_evidence(_session(a_db), a_spec, form, _RULES).confirmations,
                scalar_evidence(_session(b_db), b_spec, form, _RULES).confirmations,
                rules=PlanNormalizationRules(trim_strings=True, ascii_case_insensitive=True),
            )
            plan = planner.plan_column(a_col, b_col, ColumnRole.VALUE)
            assert plan.mode is ComparisonMode.STRICT and plan.rules == _RULES
            assert plan.l1 is plan.l2 is form and plan.enum_label_set_differs
            assert _select(a_db, _enum_value(a_name, "é"), a_spec) == _select(
                b_db, _enum_value(b_name, "é"), b_spec
            )
            text = parse_type("VARCHAR")
            incompatible = planner.plan_column(a_col, CatalogColumn("v", text), ColumnRole.VALUE)
            assert incompatible.reason is PlanReason.INCOMPATIBLE_TYPES


@pytest.mark.duckdb
def test_duckdb_exact_primitives_and_shadowed_macros(duckdb_backend: DuckDBBackend) -> None:
    _require_reviewed_session(duckdb_backend)
    execute = duckdb_backend.execute
    rows = execute("""
        select function_name, parameter_types, return_type, function_type,
               internal, macro_definition
        from system.main.duckdb_functions()
        where database_name = 'system' and schema_name = 'main'
          and (function_name in ('encode', 'lower', 'pragma_version')
               or (function_name = 'hex' and parameter_types = ['BLOB']))
        order by function_name
    """)
    assert rows == [
        ("encode", ["VARCHAR"], "BLOB", "scalar", True, None),
        ("hex", ["BLOB"], "VARCHAR", "scalar", True, None),
        ("lower", ["VARCHAR"], "VARCHAR", "scalar", True, None),
        ("pragma_version", [], None, "table", True, None),
    ]
    execute("create schema d3c_shadow")
    execute("create macro d3c_shadow.encode(v) as '\\x00'::system.main.blob")
    execute("create macro d3c_shadow.hex(v) as 'BAD'")
    execute("create macro d3c_shadow.lower(v) as 'wrong'")
    execute("create macro d3c_shadow.pragma_version() as table select 'wrong' as source_id")
    execute("create type d3c_shadow.varchar as integer")
    execute("create type d3c_shadow.blob as integer")
    execute("set search_path = 'd3c_shadow,main'")
    execute("set default_collation = 'nocase'")
    assert execute("select encode('A'), lower('A'), hex(system.main.from_hex('ff'))") == [
        (b"\x00", "wrong", "BAD")
    ]
    assert execute("select source_id from pragma_version()") == [("wrong",)]
    assert _session(duckdb_backend).build == "8d78114e90"
    _check_value(
        duckdb_backend,
        f"select {_uuid_input(_DUCK, _UUIDS[-1])}",
        _spec(_DUCK, TypeFamily.UUID),
        _UUIDS[-1],
    )
    _check_value(
        duckdb_backend,
        f"select {_bytes_input(_DUCK, _HIGH_BYTE)}",
        _spec(_DUCK, TypeFamily.BINARY),
        b"\xff",
    )
    with _enum(duckdb_backend, ("é", "É")) as (name, spec):
        _check_value(duckdb_backend, _enum_value(name, "É"), spec, "É")


@pytest.mark.postgres
def test_postgres_exact_primitives_and_enum_cast(postgres: PsycopgBackend) -> None:
    _require_reviewed_session(postgres)
    execute = postgres.execute
    rows = execute("""
        select p.proname, pg_catalog.oidvectortypes(p.proargtypes),
               t.typname, p.proisstrict, p.prosrc
        from pg_catalog.pg_proc p
        join pg_catalog.pg_namespace n on n.oid = p.pronamespace
        join pg_catalog.pg_type t on t.oid = p.prorettype
        where n.nspname = 'pg_catalog' and p.proname in
            ('enum_out', 'uuid_out', 'uuid_send', 'textin', 'encode', 'convert_to')
        order by p.proname
    """)
    assert rows == [
        ("convert_to", "text, name", "bytea", True, "pg_convert_to"),
        ("encode", "bytea, text", "text", True, "binary_encode"),
        ("enum_out", "anyenum", "cstring", True, "enum_out"),
        ("textin", "cstring", "text", True, "textin"),
        ("uuid_out", "uuid", "cstring", True, "uuid_out"),
        ("uuid_send", "uuid", "bytea", True, "uuid_send"),
    ]
    with _enum(postgres, ("", "é", "€", "😀")) as (name, spec):
        execute("create schema d3c_shadow")
        for signature, result_type, constant in (
            (f"enum_out({name})", "text", "'wrong'"),
            ("textin(text)", "text", "'wrong'"),
            ("uuid_send(uuid)", "bytea", "'wrong'::bytea"),
            ("convert_to(text, name)", "bytea", "'wrong'::bytea"),
            ("encode(bytea, text)", "text", "'wrong'"),
            ("current_setting(text)", "text", "'wrong'"),
            ("version()", "text", "'wrong'"),
            (f"label({name})", "text", "'wrong'"),
        ):
            execute(
                f"create function d3c_shadow.{signature} returns {result_type} "
                f"language sql immutable strict as $$select {constant}$$"
            )
        execute(f"create cast ({name} as pg_catalog.text) with function d3c_shadow.label({name})")
        execute("create domain d3c_shadow.uuid as pg_catalog.int4")
        execute("create type d3c_shadow.name as enum ('UTF8')")
        execute("set local search_path to d3c_shadow, pg_catalog")
        execute("set local bytea_output = 'escape'")
        assert execute(
            f"select enum_out('é'::{name}), ('é'::{name})::pg_catalog.text, "
            "textin('fixture'::pg_catalog.text), "
            "convert_to('fixture'::pg_catalog.text, 'UTF8'::pg_catalog.name)"
        ) == [("wrong", "wrong", "wrong", b"wrong")]
        assert execute("select current_setting('server_encoding'), version()") == [
            ("wrong", "wrong")
        ]
        assert _session(postgres).server_encoding == "UTF8"
        _check_value(postgres, _enum_value(name, "é"), spec, "é")
        _check_value(
            postgres,
            f"select {_uuid_input(_PG, _UUIDS[-1])}",
            _spec(_PG, TypeFamily.UUID),
            _UUIDS[-1],
        )
        _check_value(
            postgres,
            f"select {_bytes_input(_PG, _HIGH_BYTE)}",
            _spec(_PG, TypeFamily.BINARY),
            b"\xff",
        )
        _check_postgres_enum_encoding_changes(postgres, name, spec)


def _check_postgres_enum_encoding_changes(
    postgres: PsycopgBackend, name: str, spec: TypeSpec
) -> None:
    from psycopg.errors import UntranslatableCharacter

    execute = postgres.execute
    form = CanonicalForm.ENUM_LABEL
    execute("set local client_encoding = 'UTF8'")
    initial = scalar_evidence(_session(postgres), spec, form, _RULES)
    assert initial.confirmations
    l1 = scalar_sql("v", _PG, spec, form, _RULES)
    l2 = scalar_transport_sql("v", _PG, spec)
    labels = (None, "", "é", "€", "😀")
    execute(f"create temp table d3c_encoding_values (n pg_catalog.int4, v {name})")
    values = ", ".join(
        f"({index}, {_literal(label) if label is not None else 'null'})"
        for index, label in enumerate(labels)
    )
    execute(f"insert into d3c_encoding_values values {values}")
    expected = [(canonical_enum_label(label),) for label in labels]

    for encoding, unrepresentable in (("LATIN1", (3, 4)), ("WIN1252", (4,)), ("UTF8", ())):
        execute(f"set local client_encoding = '{encoding}'")
        observed = _session(postgres)
        assert observed.client_encoding == encoding
        current = scalar_evidence(observed, spec, form, _RULES)
        assert current.l1.status is PhaseStatus.VERIFIED
        assert execute(f"select {l1} from d3c_encoding_values order by n") == expected

        if encoding == "UTF8":
            assert current == initial
            assert execute(f"select {l2} from d3c_encoding_values order by n") == [
                (label,) for label in labels
            ]
        else:
            assert current.l2.issue is PhaseIssue.CLIENT_ENCODING
            assert not current.confirmations
            for index in unrepresentable:
                execute("savepoint d3c_untranslatable")
                try:
                    with pytest.raises(UntranslatableCharacter):
                        execute(f"select {l2} from d3c_encoding_values where n = {index}")
                finally:
                    execute("rollback to savepoint d3c_untranslatable")
                    execute("release savepoint d3c_untranslatable")
