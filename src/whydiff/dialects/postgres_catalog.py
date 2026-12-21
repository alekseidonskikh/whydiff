"""Read PostgreSQL native types from catalog identities and type modifiers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import groupby
from typing import cast

from whydiff.constants import FLOAT32_PRECISION, FLOAT64_PRECISION
from whydiff.model import (
    ArrayParams,
    CatalogColumn,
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

_RELATIONS = """
    from pg_catalog.pg_class as c
    join pg_catalog.pg_namespace as n on n.oid = c.relnamespace
"""
_RELKINDS = "c.relkind in ('r', 'p', 'v', 'm', 'f')"
_INTEGERS = {"int2": 16, "int4": 32, "int8": 64}
_FLOATS = {"float4": FLOAT32_PRECISION, "float8": FLOAT64_PRECISION}
_SIMPLE: dict[str, TypeFamily | NativeFamily] = {
    "bool": TypeFamily.BOOLEAN,
    "date": TypeFamily.DATE,
    "uuid": NativeFamily.UUID,
    "bytea": NativeFamily.BINARY,
}


def tables_query(schema: str, table: str) -> str:
    """Find readable relations, including materialized views."""
    # An unreadable exact name must not resolve to a different readable table.
    return f"""
        with matches as (
            select n.nspname, c.relname, c.oid, n.oid as schema_oid,
                   (n.nspname = {schema} and c.relname = {table}) as exact
            {_RELATIONS}
            where {_RELKINDS}
              and pg_catalog.lower(n.nspname) = pg_catalog.lower({schema})
              and pg_catalog.lower(c.relname) = pg_catalog.lower({table})
        )
        select nspname, relname from matches
        where pg_catalog.has_schema_privilege(schema_oid, 'USAGE')
          and pg_catalog.has_any_column_privilege(oid, 'SELECT')
          and (exact or not exists (select 1 from matches where exact))
    """


def columns_query(schema: str, table: str) -> str:
    """Walk domain bases and array elements, carrying effective typmod."""
    return f"""
        with recursive attrs as (
            select a.attrelid, a.attnum, a.attname,
                   pg_catalog.has_column_privilege(c.oid, a.attnum, 'SELECT') as readable
            {_RELATIONS}
            join pg_catalog.pg_attribute as a on a.attrelid = c.oid
            where {_RELKINDS} and n.nspname = {schema} and c.relname = {table}
              and pg_catalog.has_schema_privilege(n.oid, 'USAGE')
              and pg_catalog.has_any_column_privilege(c.oid, 'SELECT')
              and a.attnum > 0 and not a.attisdropped
        ),
        types(attnum, oid, typmod, depth) as (
            select a.attnum, a.atttypid, a.atttypmod, 0
            from attrs as visible
            join pg_catalog.pg_attribute as a using (attrelid, attnum)
            where visible.readable
            union all
            select p.attnum,
                   case when t.typtype = 'd' then t.typbasetype else t.typelem end,
                   case when t.typtype = 'd' and p.typmod = -1 then t.typtypmod else p.typmod end,
                   p.depth + 1
            from types as p
            join pg_catalog.pg_type as t on t.oid = p.oid
            where t.typtype = 'd' or (t.typcategory = 'A' and t.typlen = -1 and t.typelem <> 0)
        )
        select a.attname, a.readable, pg_catalog.format_type(t.oid, p.typmod),
               n.nspname, t.typname, t.typtype, p.typmod,
               case when t.typtype = 'e' then
                   array(select e.enumlabel::pg_catalog.text from pg_catalog.pg_enum as e
                         where e.enumtypid = t.oid order by e.enumsortorder)
               end
        from attrs as a
        left join types as p on p.attnum = a.attnum
        left join pg_catalog.pg_type as t on t.oid = p.oid
        left join pg_catalog.pg_namespace as n on n.oid = t.typnamespace
        order by a.attnum, p.depth
    """


def _scalar(native: NativeType, identity: tuple[str, str], typmod: int) -> TypeSpec:
    schema, name = identity
    if schema != "pg_catalog":
        return TypeSpec(TypeFamily.OTHER, native)
    if name in _INTEGERS:
        return TypeSpec(TypeFamily.INTEGER, native, IntegerParams(_INTEGERS[name]))
    if name in _FLOATS:
        return TypeSpec(TypeFamily.FLOAT, native, FloatParams(_FLOATS[name]))
    if name == "numeric":
        if typmod < 0:
            return TypeSpec(TypeFamily.DECIMAL, native, DecimalParams())
        # PostgreSQL adds the four-byte varlena header to the packed typmod.
        # Precision occupies the upper 16 bits and scale is a signed 11-bit value.
        packed = typmod - 4
        precision = (packed >> 16) & 0xFFFF
        scale = (packed & 0x7FF) ^ 0x400
        return TypeSpec(TypeFamily.DECIMAL, native, DecimalParams(precision, scale - 0x400))
    if name in {"text", "varchar", "bpchar", "name"}:
        length = typmod - 4 if typmod >= 4 and name in {"varchar", "bpchar"} else None
        return TypeSpec(TypeFamily.TEXT, native, TextParams(length, name == "bpchar"))
    if name in {"timestamp", "timestamptz"}:
        family = TypeFamily.TIMESTAMP if name == "timestamp" else TypeFamily.TIMESTAMPTZ
        return TypeSpec(family, native, TemporalParams(6 if typmod < 0 else typmod))
    return TypeSpec(_SIMPLE.get(name, TypeFamily.OTHER), native)


def columns_from_rows(rows: Sequence[Sequence[object]]) -> list[CatalogColumn]:
    columns = []
    for name, group in groupby(rows, key=lambda row: str(row[0])):
        attributes = list(group)
        if not attributes[0][1]:
            columns.append(CatalogColumn(name, None, readable=False))
            continue
        spec: TypeSpec | None = None
        for row in reversed(attributes):
            identity = (str(row[3]), str(row[4]))
            typmod = cast(int, row[6])
            native = NativeType("postgres", str(row[2]), identity, typmod)
            kind = row[5]
            if kind == "d" and spec is not None:
                spec = replace(spec, domains=(native, *spec.domains))
            elif spec is not None:
                spec = TypeSpec(NativeFamily.ARRAY, native, ArrayParams(spec))
            elif kind == "e":
                spec = TypeSpec(
                    NativeFamily.ENUM, native, EnumParams(tuple(cast(list[str], row[7])))
                )
            elif kind == "c":
                spec = TypeSpec(NativeFamily.STRUCT, native)
            else:
                spec = _scalar(native, identity, typmod)
        if spec is not None:
            columns.append(CatalogColumn(name, spec))
    return columns
