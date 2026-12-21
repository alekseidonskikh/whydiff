from __future__ import annotations

import os
from collections.abc import Generator

import pytest

from tests.backends import DuckDBBackend, PsycopgBackend, unique_name
from whydiff.connectors.base import get_catalog_columns, get_columns
from whydiff.model import (
    ArrayParams,
    Column,
    DecimalParams,
    EnumParams,
    FloatParams,
    IntegerParams,
    MapParams,
    NativeFamily,
    StructParams,
    TableRef,
    TemporalParams,
    TextParams,
    TypeFamily,
)

_PG_URI = os.environ.get("WHYDIFF_TEST_PG_URI")


@pytest.fixture
def postgres_catalog() -> Generator[PsycopgBackend, None, None]:
    if not _PG_URI:
        pytest.skip("set WHYDIFF_TEST_PG_URI to run PostgreSQL catalog tests")
    backend = PsycopgBackend(_PG_URI)
    try:
        yield backend
    finally:
        backend.close()


@pytest.mark.postgres
def test_postgres_catalog_reads_native_types(postgres_catalog: PsycopgBackend) -> None:
    db = postgres_catalog
    schema = unique_name("NativeTypes")
    db.execute("begin")
    db.execute(f'create schema "{schema}"')
    db.execute(f'create domain "{schema}".amount as numeric(12,4)')
    db.execute(f'create domain "{schema}".nested_amount as "{schema}".amount')
    db.execute(f"""create type "{schema}"."Mood" as enum ('z', 'a,b', 'it''s')""")
    db.execute(f'create type "{schema}"."numeric" as (item integer)')
    db.execute(f"""
        create table "{schema}"."Items" (
            gone integer, id bigint, amount "{schema}".nested_amount, raw numeric,
            price real, moment timestamp(0), instant timestamptz(3), tags varchar(9)[],
            currency character(3), mood "{schema}"."Mood", notes "{schema}"."numeric",
            identifier uuid, payload bytea
        )
    """)
    db.execute(f'alter table "{schema}"."Items" drop column gone')
    db.execute(
        f'create materialized view "{schema}"."MatItems" as select * from "{schema}"."Items"'
    )
    resolved, columns = get_catalog_columns(db, TableRef(schema.lower(), "matitems"))
    assert resolved == TableRef(schema, "MatItems")
    assert [c.name for c in columns] == [
        "id",
        "amount",
        "raw",
        "price",
        "moment",
        "instant",
        "tags",
        "currency",
        "mood",
        "notes",
        "identifier",
        "payload",
    ]
    types = {c.name: c.type_spec for c in columns}
    assert types["id"].params == IntegerParams(64)
    assert types["amount"].params == DecimalParams(12, 4)
    assert types["amount"].native.identity == ("pg_catalog", "numeric")
    assert tuple(t.identity for t in types["amount"].domains) == (
        (schema, "nested_amount"),
        (schema, "amount"),
    )
    assert types["raw"].params == DecimalParams()
    assert types["price"].params == FloatParams(24)
    assert types["moment"].params == TemporalParams(0)
    assert types["instant"].params == TemporalParams(3)
    assert types["instant"].family is TypeFamily.TIMESTAMPTZ
    tags = types["tags"].params
    assert isinstance(tags, ArrayParams)
    assert tags.element.params == TextParams(9)
    assert types["currency"].params == TextParams(3, fixed_width=True)
    assert types["mood"].params == EnumParams(("z", "a,b", "it's"))
    assert types["mood"].native.identity == (schema, "Mood")
    assert types["notes"].family is NativeFamily.STRUCT
    assert types["identifier"].family is NativeFamily.UUID
    assert types["payload"].family is NativeFamily.BINARY
    assert get_columns(db, TableRef(schema, "Items"))[3] == Column(
        "price", "real", TypeFamily.FLOAT, precision=24
    )
    db.execute(f'create table "{schema}"."ITEMS" (other integer)')
    with pytest.raises(LookupError, match="differ only in case"):
        get_catalog_columns(db, TableRef(schema, "items"))
    exact, _ = get_catalog_columns(db, TableRef(schema, "Items"))
    assert exact == TableRef(schema, "Items")


@pytest.mark.postgres
def test_postgres_catalog_checks_schema_and_column_privileges(
    postgres_catalog: PsycopgBackend,
) -> None:
    db = postgres_catalog
    schema, role = unique_name("catalog"), unique_name("catalog_role")
    db.execute("begin")
    db.execute(f"create role {role}")
    db.execute(f"create schema {schema}")
    db.execute(f"create table {schema}.items (visible integer, private text)")
    db.execute(f'create table {schema}."ITEMS" (other integer)')
    db.execute(f'grant select on {schema}."ITEMS" to {role}')
    db.execute(f"set local role {role}")
    with pytest.raises(LookupError, match="has no readable columns"):
        get_catalog_columns(db, TableRef(schema, "ITEMS"))
    db.execute("reset role")
    db.execute(f"grant usage on schema {schema} to {role}")
    db.execute(f"set local role {role}")
    with pytest.raises(LookupError, match="has no readable columns"):
        get_catalog_columns(db, TableRef(schema, "items"))
    _, allowed = get_catalog_columns(db, TableRef(schema, "ITEMS"))
    assert [c.name for c in allowed] == ["other"]
    db.execute("reset role")
    db.execute(f"grant select (visible) on {schema}.items to {role}")
    db.execute(f"set local role {role}")
    with pytest.raises(LookupError, match="private"):
        get_catalog_columns(db, TableRef(schema, "items"))
    db.execute("reset role")
    db.execute(f"grant select on {schema}.items to {role}")
    db.execute(f"set local role {role}")
    _, columns = get_catalog_columns(db, TableRef(schema, "items"))
    assert [c.name for c in columns] == ["visible", "private"]


@pytest.mark.duckdb
def test_duckdb_catalog_reads_parameterized_native_types(duckdb_backend: DuckDBBackend) -> None:
    db = duckdb_backend
    db.execute("create schema NativeTypes")
    db.execute("create type NativeTypes.mood as enum ('z', 'a,b', 'it''s')")
    db.execute("""
        create table NativeTypes."Items" (
            id uhugeint, price double, amount decimal(18,3), moment timestamp_ns,
            instant timestamptz, mood NativeTypes.mood,
            details struct("a,b" integer, other map(varchar, decimal(9,2)[4])),
            identifier uuid, payload blob
        )
    """)
    name, columns = get_catalog_columns(db, TableRef("nativetypes", "items"))
    assert name == TableRef("NativeTypes", "Items")
    types = {column.name: column.type_spec for column in columns}
    assert types["id"].params == IntegerParams(128, signed=False)
    assert types["price"].params == FloatParams(53)
    assert types["amount"].params == DecimalParams(18, 3)
    assert types["moment"].params == TemporalParams(9)
    assert types["instant"].family is TypeFamily.TIMESTAMPTZ
    assert types["mood"].params == EnumParams(("z", "a,b", "it's"))
    assert types["identifier"].family is NativeFamily.UUID
    assert types["payload"].family is NativeFamily.BINARY
    struct = types["details"].params
    assert isinstance(struct, StructParams)
    assert tuple(field for field, _ in struct.fields) == ("a,b", "other")
    mapping = struct.fields[1][1].params
    assert isinstance(mapping, MapParams)
    array = mapping.value.params
    assert isinstance(array, ArrayParams)
    assert array.length == 4 and array.element.params == DecimalParams(9, 2)


@pytest.mark.duckdb
def test_duckdb_catalog_honors_temporary_table_resolution(duckdb_backend: DuckDBBackend) -> None:
    db = duckdb_backend
    db.execute('create table "Items" (permanent integer)')
    db.execute("create temp table items (temporary bigint)")
    db.execute("attach ':memory:' as other")
    db.execute("create table other.main.orphan (other integer)")
    assert db.execute('describe main."Items"')[0][0] == "temporary"
    resolved, columns = get_catalog_columns(db, TableRef(None, "Items"))
    assert resolved == TableRef(None, "items")
    assert [c.name for c in columns] == ["temporary"]
    with pytest.raises(LookupError, match="has no readable columns"):
        get_catalog_columns(db, TableRef(None, "orphan"))
