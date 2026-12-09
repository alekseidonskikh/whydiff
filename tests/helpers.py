"""Shared table builders and data for engine and SQL parity tests."""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.backends import unique_name
from whydiff.report.models import DiffResult

Row = tuple[int, str | None, Decimal | None, dt.datetime | None, bool | None]
DDL = "(id integer, name text, amount numeric(12,2), created_at timestamp, active boolean)"


def literal(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, Decimal)):
        return str(value)
    if isinstance(value, dt.datetime):
        return f"'{value.isoformat()}'"
    return "'" + str(value).replace("'", "''") + "'"


def make_table(conn: Any, rows: Sequence[tuple[Any, ...]], ddl: str = DDL) -> str:
    name = unique_name("t")
    conn.execute(f"create table {name} {ddl}")
    for i in range(0, len(rows), 1000):
        chunk = rows[i : i + 1000]
        values = ", ".join("(" + ", ".join(literal(v) for v in r) + ")" for r in chunk)
        conn.execute(f"insert into {name} values {values}")
    return name


def random_rows(rng: random.Random, n: int) -> list[Row]:
    base = dt.datetime(2026, 1, 1)
    return [
        (
            i,
            rng.choice([None, "", f"name {i}", "Ж" * rng.randint(1, 3)]),
            None if rng.random() < 0.1 else Decimal(rng.randint(-(10**6), 10**6)) / 100,
            base + dt.timedelta(seconds=rng.randint(0, 10**7), microseconds=rng.randint(0, 999999)),
            rng.choice([True, False, None]),
        )
        for i in range(n)
    ]


INFINITE_DDL = "(id integer, d date, ts timestamp, tz timestamptz)"
INFINITE = "(1, 'infinity', '-infinity', 'infinity'), (2, '2026-01-01', '2026-01-01 10:00', null)"

MSK = dt.timezone(dt.timedelta(hours=3))
UTC = dt.UTC

INF = float("inf")

# The last column is a single-precision float.
ROWS: list[tuple[Any, ...]] = [
    (1, Decimal("1.50"), 0.1, "hello", True, dt.date(2026, 1, 2),
     dt.datetime(2026, 1, 2, 3, 4, 5, 123456), dt.datetime(2026, 1, 2, 3, 4, 5, 999999, MSK), 0.1),
    (2, Decimal("0.00"), -2.675, "", False, dt.date(1999, 12, 31),
     dt.datetime(2026, 1, 2, 3, 4, 5), dt.datetime(2026, 6, 30, 23, 0, tzinfo=UTC), 16777217.0),
    (3, None, None, None, None, None, None, None, None),
    (4, Decimal("123456789012.35"), 1e-7, "  пробел ' кавычка | разделитель  ", True,
     dt.date(2028, 2, 29), dt.datetime(2000, 1, 1), dt.datetime(2026, 3, 31, 1, 30, tzinfo=MSK),
     3.4028235e38),
    (5, Decimal("-7.01"), 3.0, "N", False, dt.date(2026, 1, 1),
     dt.datetime(2026, 12, 31, 23, 59, 59, 1), dt.datetime(2026, 12, 31, 23, 59, 59, 1, UTC),
     -2.5),
    # floats that rounding to a fixed number of decimal places got wrong: tiny values
    # that all became 0.000000, and huge ones that overflowed DECIMAL(38, 6)
    (6, Decimal("10"), 1.2e-7, None, None, None, None, None, 1.2e-7),
    (7, Decimal("0.05"), 3.4e-7, None, None, None, None, None, 3.4e-7),
    (8, None, 1e33, None, None, None, None, None, 1e30),
    (9, None, 123456789012345678.0, None, None, None, None, None, 1 / 3),
    (10, None, 1 / 3, None, None, None, None, None, 9.999999),
    (11, None, 5e-324, None, None, None, None, None, None),
    (12, None, 0.99999999999, None, None, None, None, None, None),
    (13, None, -0.0, None, None, None, None, None, -0.0),
    (14, None, float("nan"), None, None, None, None, None, float("nan")),
    (15, None, INF, None, None, None, None, None, INF),
    (16, None, -INF, None, None, None, None, None, -INF),
]  # fmt: skip


def _typed_literal(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:
            return "'NaN'"
        if value in (INF, -INF):
            return "'Infinity'" if value > 0 else "'-Infinity'"
        return repr(value)
    if isinstance(value, (int, Decimal)):
        return str(value)
    if isinstance(value, (dt.date, dt.datetime)):
        return f"'{value.isoformat()}'"
    return "'" + str(value).replace("'", "''") + "'"


def create_typed_table(conn: Any) -> str:
    name = unique_name("parity")
    double = "double" if conn.dialect.name == "duckdb" else "double precision"
    conn.execute(
        f"create table {name} (id integer, n numeric(20,2), f {double}, s text, b boolean, "
        "d date, ts timestamp, tz timestamp with time zone, r real)"
    )
    values = ", ".join("(" + ", ".join(_typed_literal(v) for v in r) + ")" for r in ROWS)
    conn.execute(f"insert into {name} values {values}")
    return name


def duckdb_file(tmp_path: Path, sql: str) -> str:
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "test.duckdb"
    conn = duckdb.connect(str(path))
    conn.execute(sql)
    conn.close()
    return str(path)


def _totals(result: DiffResult) -> tuple[int, int, int, int, int]:
    return (
        result.removed,
        result.added,
        result.changed,
        result.duplicated_source,
        result.duplicated_target,
    )
