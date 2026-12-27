"""Inert same-name objects for numeric SQL binding tests in disposable schemas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from whydiff.dialects.numeric import NumericEngine

Query = Callable[[str], Sequence[Sequence[Any]]]

# Each entry lists the arities used by the projection and a typed constant body.
# In particular a list body must avoid the list-literal parser shortcut.
DUCK_MACROS: dict[str, tuple[tuple[int, ...], str]] = {
    "ascii": ((1,), "1"),
    "abs": ((1,), "0"),
    "strpos": ((2,), "0"),
    "left": ((2,), "'fixture'"),
    "right": ((2,), "'fixture'"),
    "substr": ((2, 3), "'fixture'"),
    "length": ((1,), "0"),
    "repeat": ((2,), "'fixture'"),
    "ltrim": ((2,), "'fixture'"),
    "rtrim": ((2,), "'fixture'"),
    "replace": ((3,), "'fixture'"),
    "split_part": ((3,), "'fixture'"),
    "string_split": ((2,), "'[fixture]'::system.main.varchar[]"),
    "array_extract": ((2,), "'fixture'"),
    "list_extract": ((2,), "1"),
    "list_value": ((24,), "'[1]'::system.main.bigint[]"),
    "least": ((2,), "1"),
    "mod": ((2,), "1"),
    "printf": ((2,), "'fixture'"),
    "current_setting": ((1,), "'fixture'"),
    "+": ((2,), "1"),
    "-": ((2,), "1"),
    "*": ((2,), "1"),
    "//": ((2,), "1"),
    "&": ((2,), "1"),
    "|": ((2,), "1"),
    "<<": ((2,), "1"),
    ">>": ((2,), "1"),
    "||": ((2,), "'fixture'"),
    "=": ((2,), "false"),
    "!=": ((2,), "false"),
    ">": ((2,), "false"),
    ">=": ((2,), "false"),
    "<": ((2,), "false"),
    "<=": ((2,), "false"),
}

PG_FUNCTIONS = (
    ("ascii", ("text",), "int4"),
    ("abs", ("float8",), "float8"),
    ("strpos", ("text", "text"), "int4"),
    ("left", ("text", "int4"), "text"),
    ("right", ("text", "int4"), "text"),
    ("substr", ("text", "int4", "int4"), "text"),
    ("length", ("text",), "int4"),
    ("repeat", ("text", "int4"), "text"),
    ("ltrim", ("text", "text"), "text"),
    ("rtrim", ("text", "text"), "text"),
    ("replace", ("text", "text", "text"), "text"),
    ("split_part", ("text", "text", "int4"), "text"),
    ("mod", ("int8", "int8"), "int8"),
    ("float8send", ("float8",), "bytea"),
    ("encode", ("bytea", "text"), "text"),
    ("current_setting", ("text",), "text"),
    ("version", (), "text"),
)

_PG_OPERATOR_SYMBOLS = frozenset(
    {"+", "-", "*", "/", "&", "|", "<<", ">>", "||", "=", "<>", ">", ">=", "<", "<="}
)
_PG_OPERAND_TYPES = frozenset({"int4", "int8", "float8", "text"})
_PG_CONSTANTS = {
    "int4": "1",
    "int8": "1",
    "float8": "0",
    "text": "'fixture'",
    "bytea": "''",
    "bool": "false",
}


def install_duck_macros(execute: Query, schema: str, names: Sequence[str]) -> None:
    """Install the requested fixtures in a newly created schema."""
    execute(f"create schema {schema}")
    for name in names:
        arities, body = DUCK_MACROS[name]
        definitions = ", ".join(
            f"({', '.join(f'arg{i}' for i in range(arity))}) as {body}" for arity in arities
        )
        execute(f'create macro {schema}."{name}"{definitions}')
    execute(f"set search_path = '{schema},main'")


def postgres_operator_signatures(execute: Query) -> frozenset[tuple[str, str, str, str]]:
    """Read exact built-in candidate signatures for the projection's operand types."""
    operators = ", ".join(f"'{symbol}'" for symbol in sorted(_PG_OPERATOR_SYMBOLS))
    types = ", ".join(f"'{name}'" for name in sorted(_PG_OPERAND_TYPES))
    rows = execute(f"""
        select o.oprname, l.typname, r.typname, result.typname
        from pg_catalog.pg_operator o
        join pg_catalog.pg_type l on l.oid = o.oprleft
        join pg_catalog.pg_type r on r.oid = o.oprright
        join pg_catalog.pg_type result on result.oid = o.oprresult
        join pg_catalog.pg_namespace n on n.oid = o.oprnamespace
        where n.nspname = 'pg_catalog' and o.oprname in ({operators})
          and l.typname in ({types}) and r.typname in ({types})
          and (o.oprname <> '||' or (l.typname = 'text' and r.typname = 'text'))
    """)
    signatures = set()
    for symbol, left, right, result in rows:
        assert symbol in _PG_OPERATOR_SYMBOLS and {left, right} <= _PG_OPERAND_TYPES
        assert result in _PG_CONSTANTS
        signatures.add((str(symbol), str(left), str(right), str(result)))
    return frozenset(signatures)


def _pg_function(
    execute: Query, schema: str, name: str, args: tuple[str, ...], result: str
) -> None:
    arguments = ", ".join(f"pg_catalog.{arg}" for arg in args)
    execute(
        f'create function {schema}."{name}"({arguments}) returns pg_catalog.{result} '
        "language sql immutable strict as "
        f"$$ select {_PG_CONSTANTS[result]}::pg_catalog.{result} $$"
    )


def install_same_named_objects(execute: Query, engine: NumericEngine, schema: str) -> None:
    """Set up only local test objects. The caller owns their transaction or connection."""
    if engine is NumericEngine.DUCKDB:
        install_duck_macros(execute, schema, tuple(DUCK_MACROS))
        for typ in ("double", "varchar", "bigint", "integer", "bit", "ubigint"):
            execute(f"create type {schema}.\"{typ}\" as enum ('fixture')")
        execute(
            f"create macro {schema}.pragma_version() as table select 'fixture' as library_version"
        )
        return

    signatures = postgres_operator_signatures(execute)
    assert {signature[0] for signature in signatures} == _PG_OPERATOR_SYMBOLS
    execute(f"create schema {schema}")
    for typ in ("float8", "text", "int8", "int4", "bit"):
        execute(f"create type {schema}.\"{typ}\" as enum ('fixture')")
    # This same-name collation differs from the built-in C collation for plain text.
    execute(
        f'create collation {schema}."C" '
        "(provider = icu, locale = 'und-u-ks-level1', deterministic = false)"
    )
    for name, args, result in PG_FUNCTIONS:
        _pg_function(execute, schema, name, args, result)
    for index, (symbol, left, right, result) in enumerate(sorted(signatures)):
        name = f"fixture_operator_{index}"
        _pg_function(execute, schema, name, (left, right), result)
        execute(
            f"create operator {schema}.{symbol} (leftarg = pg_catalog.{left}, "
            f"rightarg = pg_catalog.{right}, function = {schema}.{name})"
        )
    execute(f"set search_path to {schema}, pg_catalog, pg_temp")
