from __future__ import annotations

import sqlite3
from typing import Any

import pytest

from whydiff.engine.segments import _Segment
from whydiff.engine.side import _Side
from whydiff.model import TableRef
from whydiff.normalize.rules import NormalizationRules


class _RowDialect:
    def segment_rows_query(self, *args: Any) -> str:
        return "select id, payload from sample"


class _RowConnector:
    dialect: Any = _RowDialect()

    def __init__(self, actual: int) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("create table sample (id integer, payload text)")
        self.connection.executemany(
            "insert into sample values (?, ?)", [(i, "x") for i in range(actual)]
        )
        self.fetched = 0
        self.count_queries = 0

    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        rows = self.connection.execute(sql).fetchall()
        if sql.startswith("select count(*)"):
            self.count_queries += 1
        else:
            self.fetched += len(rows)
        return rows

    def close(self) -> None:
        self.connection.close()


@pytest.mark.parametrize(
    ("expected", "other", "actual"),
    [(3, 2, 3), (3, 2, 4), (3, 2, 2), (2, 3, 3), (0, 3, 0), (0, 3, 1)],
)
@pytest.mark.parametrize("side", ["source", "target"])
def test_rows_are_bounded_and_count_is_checked(
    expected: int, other: int, actual: int, side: str
) -> None:
    conn = _RowConnector(actual)
    try:
        sizes = (expected, other) if side == "source" else (other, expected)
        seg = _Segment(1, 0, *sizes)
        table = _Side(side, conn, TableRef(None, "sample"), [], [], [], None)
        if actual == expected:
            assert table.rows(NormalizationRules(), [seg]) == [(str(i), "x") for i in range(actual)]
        else:
            with pytest.raises(RuntimeError, match="row count changed since checksums") as exc:
                table.rows(NormalizationRules(), [seg])
            assert "--no-snapshot" in str(exc.value) and "stable filter" in str(exc.value)
        assert conn.fetched <= expected
        assert conn.count_queries == (1 if expected == 0 else 0)
    finally:
        conn.close()
