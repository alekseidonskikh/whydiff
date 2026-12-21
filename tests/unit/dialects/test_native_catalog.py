from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from whydiff.dialects.duckdb_catalog import _MAX_NESTING, parse_type
from whydiff.dialects.postgres_catalog import columns_from_rows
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
    TemporalParams,
    TextParams,
    TypeFamily,
    TypeSpec,
)


@pytest.mark.parametrize(
    ("descriptor", "family", "params"),
    [
        ("UINTEGER", TypeFamily.INTEGER, IntegerParams(32, signed=False)),
        ("HUGEINT", TypeFamily.INTEGER, IntegerParams(128)),
        ("DECIMAL(38, 38)", TypeFamily.DECIMAL, DecimalParams(38, 38)),
        ("FLOAT", TypeFamily.FLOAT, FloatParams(24)),
        ("DOUBLE PRECISION", TypeFamily.FLOAT, FloatParams(53)),
        ("VARCHAR(9)", TypeFamily.TEXT, TextParams(9)),
        ("DATE", TypeFamily.DATE, None),
        ("TIMESTAMP_S", TypeFamily.TIMESTAMP, TemporalParams(0)),
        ("TIMESTAMP_MS", TypeFamily.TIMESTAMP, TemporalParams(3)),
        ("TIMESTAMP", TypeFamily.TIMESTAMP, TemporalParams(6)),
        ("TIMESTAMP_NS", TypeFamily.TIMESTAMP, TemporalParams(9)),
        ("TIMESTAMP WITH TIME ZONE", TypeFamily.TIMESTAMPTZ, TemporalParams(6)),
        ("UUID", NativeFamily.UUID, None),
        ("BLOB", NativeFamily.BINARY, None),
        ("ENUM('a,b', 'it''s', '')", NativeFamily.ENUM, EnumParams(("a,b", "it's", ""))),
        ("BIGNUM", TypeFamily.OTHER, None),
    ],
)
def test_duckdb_scalar_types(
    descriptor: str, family: TypeFamily | NativeFamily, params: object
) -> None:
    spec = parse_type(descriptor)
    assert (spec.family, spec.params, spec.native.descriptor, spec.issue) == (
        family,
        params,
        descriptor,
        None,
    )


def test_duckdb_nested_quoted_types() -> None:
    spec = parse_type('STRUCT("a,b" INTEGER, "q""x" MAP(VARCHAR, DECIMAL(18,3)[4][]))')
    assert spec.family is NativeFamily.STRUCT
    assert isinstance(spec.params, StructParams)
    first, second = spec.params.fields
    assert first[0] == "a,b"
    assert first[1].params == IntegerParams(32)
    assert second[0] == 'q"x'
    assert isinstance(second[1].params, MapParams)
    assert second[1].params.key.params == TextParams()
    dynamic = second[1].params.value.params
    assert isinstance(dynamic, ArrayParams) and dynamic.length is None
    fixed = dynamic.element.params
    assert isinstance(fixed, ArrayParams) and fixed.length == 4
    assert fixed.element.params == DecimalParams(18, 3)


@pytest.mark.parametrize(
    "descriptor",
    [
        "",
        "DECIMAL(0,0)",
        "DECIMAL(39,1)",
        "DECIMAL(18,-1)",
        "DECIMAL(1,2)",
        "DECIMAL(18,3) junk",
        "INTEGER[0]",
        "INTEGER[100001]",
        "MAP(VARCHAR)",
        "STRUCT(a INTEGER,)",
        "ENUM('unterminated)",
        "VARCHAR(",
        "MAP(INTEGER," * 40 + "INTEGER" + ")" * 40,
        "INTEGER" + "[]" * 40,
    ],
)
def test_duckdb_rejects_malformed_descriptors(descriptor: str) -> None:
    spec = parse_type(descriptor)
    assert spec.family is TypeFamily.OTHER
    assert spec.native.descriptor == descriptor
    assert spec.issue == "invalid_type_descriptor"


def test_duckdb_decimal_catalog_fields_must_agree() -> None:
    assert parse_type("DECIMAL(10,2)", 10, 2).params == DecimalParams(10, 2)
    assert parse_type("DECIMAL(10,2)", 12, 2).issue == "catalog_type_mismatch"
    assert parse_type("DECIMAL(10,2)", 10, 3).issue == "catalog_type_mismatch"
    array = parse_type("DECIMAL(10,2)[4]", 12, 3).params
    assert isinstance(array, ArrayParams)
    assert array.element.params == DecimalParams(10, 2)


@pytest.mark.parametrize(
    "descriptor_at_limit",
    [
        "INTEGER" + "[]" * (_MAX_NESTING - 1),
        "MAP(INTEGER, STRUCT(x INTEGER" + "[]" * (_MAX_NESTING - 3) + "))",
        "MAP(INTEGER, STRUCT(x INTEGER)" + "[]" * (_MAX_NESTING - 3) + ")",
        "STRUCT(x MAP(INTEGER, INTEGER))" + "[]" * (_MAX_NESTING - 3),
    ],
)
def test_duckdb_type_tree_depth_limit(descriptor_at_limit: str) -> None:
    def depth(spec: TypeSpec) -> int:
        params = spec.params
        if isinstance(params, ArrayParams):
            return 1 + depth(params.element)
        if isinstance(params, MapParams):
            return 1 + max(depth(params.key), depth(params.value))
        if isinstance(params, StructParams):
            return 1 + max(depth(child) for _, child in params.fields)
        return 1

    spec = parse_type(descriptor_at_limit)
    assert spec.issue is None
    assert depth(spec) == _MAX_NESTING

    too_deep = descriptor_at_limit + "[4]"
    rejected = parse_type(too_deep)
    assert rejected.family is TypeFamily.OTHER
    assert rejected.native.descriptor == too_deep
    assert rejected.issue == "invalid_type_descriptor"


@pytest.mark.parametrize(
    ("schema", "name", "typmod", "family", "params"),
    [
        ("pg_catalog", "int2", -1, TypeFamily.INTEGER, IntegerParams(16)),
        ("pg_catalog", "float4", -1, TypeFamily.FLOAT, FloatParams(24)),
        ("pg_catalog", "numeric", -1, TypeFamily.DECIMAL, DecimalParams()),
        ("pg_catalog", "numeric", (6 << 16) + 2046 + 4, TypeFamily.DECIMAL, DecimalParams(6, -2)),
        ("pg_catalog", "numeric", (3 << 16) + 5 + 4, TypeFamily.DECIMAL, DecimalParams(3, 5)),
        ("pg_catalog", "bpchar", 13, TypeFamily.TEXT, TextParams(9, fixed_width=True)),
        ("pg_catalog", "varchar", 13, TypeFamily.TEXT, TextParams(9)),
        ("pg_catalog", "timestamp", -1, TypeFamily.TIMESTAMP, TemporalParams(6)),
        ("pg_catalog", "timestamptz", 0, TypeFamily.TIMESTAMPTZ, TemporalParams(0)),
        ("custom", "numeric", -1, TypeFamily.OTHER, None),
    ],
)
def test_postgres_typmod_and_builtin_identity(
    schema: str,
    name: str,
    typmod: int,
    family: TypeFamily,
    params: object,
) -> None:
    [column] = columns_from_rows([("value", True, name, schema, name, "b", typmod, [])])
    spec = column.type_spec
    assert column.readable and spec is not None
    assert (spec.family, spec.params) == (family, params)
    assert (spec.native.identity, spec.native.typmod) == ((schema, name), typmod)


def test_native_types_and_legacy_columns_are_immutable() -> None:
    spec = parse_type("DECIMAL(10,2)")
    assert isinstance(spec.params, DecimalParams)
    for obj, attr in [(spec, "family"), (spec.params, "scale"), (spec.native, "descriptor")]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, None)

    column = Column("value", "real", TypeFamily.FLOAT, None, 24)
    assert asdict(column) == {
        "name": "value",
        "native_type": "real",
        "family": TypeFamily.FLOAT,
        "scale": None,
        "precision": 24,
    }
    assert replace(column, precision=53) == Column("value", "real", TypeFamily.FLOAT, None, 53)
    assert column.precision == 24
