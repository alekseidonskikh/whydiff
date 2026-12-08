from __future__ import annotations

import sqlite3
import threading
from typing import Any

import pytest

from whydiff.engine.diff import (
    _both,
    _match_columns,
    _Segment,
    _select_segments,
    _Side,
    diff_tables,
)
from whydiff.log import redact
from whydiff.model import Column, TableRef, TypeFamily
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import Status


@pytest.mark.parametrize("failing_side", ["source", "target"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_first_failure_cancels_the_other_side(
    failing_side: str, error: type[BaseException]
) -> None:
    started = threading.Event()
    cancelled = threading.Event()

    class Blocking:
        def cancel(self) -> None:
            cancelled.set()

        def run(self) -> None:
            started.set()
            assert cancelled.wait(timeout=3), "query not cancelled"

    def fail() -> None:
        assert started.wait(timeout=3)
        raise error("query failed")

    blocked = Blocking()
    left, right = (fail, blocked.run) if failing_side == "source" else (blocked.run, fail)
    with pytest.raises(error, match="query failed"):
        _both(True, left, right, [blocked])
    assert cancelled.is_set()


def _columns(*names: str) -> list[Column]:
    return [Column(name, "integer", TypeFamily.INTEGER) for name in names]


def test_exact_column_names_win() -> None:
    source = _columns("id", "Amount", "amount")
    target = _columns("id", "amount", "Amount")
    pairs, schema = _match_columns(source, target, None, set(), key=["Amount"])
    assert [(p.source.name, p.target.name) for p in pairs] == [
        ("id", "id"),
        ("Amount", "Amount"),
        ("amount", "amount"),
    ]
    assert not schema.differs
    pairs, _ = _match_columns(source, target, ["id", "Amount"], set(), key=["id"])
    assert [p.name for p in pairs] == ["id", "Amount"]
    pairs, _ = _match_columns(source, target, None, {"Amount"}, key=["id"])
    assert [p.name for p in pairs] == ["id", "amount"]


def test_exact_match_is_reserved_before_fallback() -> None:
    source = _columns("Amount", "amount")
    target = _columns("AMOUNT", "amount")
    pairs, schema = _match_columns(source, target, None, set())
    assert [(p.source.name, p.target.name) for p in pairs] == [
        ("Amount", "AMOUNT"),
        ("amount", "amount"),
    ]
    assert not schema.differs


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_column_pairing_is_rejected(reverse: bool) -> None:
    source, target = _columns("id", "Amount", "amount"), _columns("id", "AMOUNT")
    if reverse:
        source, target = target, source
    with pytest.raises(LookupError, match="cannot be paired unambiguously"):
        _match_columns(source, target, None, set())
    pairs, schema = _match_columns(source, target, ["id"], set(), key=["id"])
    assert [p.name for p in pairs] == ["id"]
    assert not schema.differs


def test_ambiguous_selector_is_rejected() -> None:
    columns = _columns("Amount", "amount")
    with pytest.raises(LookupError, match="differ only in case"):
        _match_columns(columns, columns, None, set(), key=["AMOUNT"])
    with pytest.raises(ValueError, match="Key columns must be distinct"):
        _match_columns(columns, columns, None, set(), key=["Amount", "Amount"])


def test_unmatched_exact_key_does_not_use_another_column() -> None:
    with pytest.raises(LookupError, match="Key columns not found"):
        _match_columns(
            _columns("Amount", "amount"), _columns("amount"), None, set(), key=["Amount"]
        )


def test_budget_skips_oversized_segments_including_the_first() -> None:
    segments = [_Segment(1, 0, 100, 100), _Segment(2, 1, 2, 1), _Segment(3, 2, 1, 2)]
    assert _select_segments(segments, 1) == []
    assert _select_segments(segments, 3) == [segments[1]]
    assert _select_segments(segments, 4) == segments[1:]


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

    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        rows = self.connection.execute(sql).fetchall()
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
            with pytest.raises(RuntimeError, match="row count changed since checksums"):
                table.rows(NormalizationRules(), [seg])
        assert conn.fetched <= seg.size
    finally:
        conn.close()


def test_oversized_segment_is_not_downloaded(backend: Any) -> None:
    from test_engine import make_table

    ddl = "(id integer, payload text)"
    source = make_table(backend, [(1, "x")] * 12, ddl)
    target = make_table(backend, [(1, "y")] * 12, ddl)
    result = diff_tables(backend, source, backend, target, ["id"], max_rows=3)
    assert result.status is Status.DIFFERENT
    assert result.truncated
    assert result.buckets.inspected == 0
    assert result.buckets.rows_downloaded == 0


def test_exact_row_budget_is_allowed(backend: Any) -> None:
    from test_engine import make_table

    ddl = "(id integer, payload text)"
    source = make_table(backend, [(i, "x") for i in range(3)], ddl)
    target = make_table(backend, [(i, "y") for i in range(3)], ddl)
    result = diff_tables(backend, source, backend, target, ["id"], max_rows=3)
    assert not result.truncated
    assert result.changed == 3
    assert result.buckets.rows_downloaded == 6


def test_exact_key_names_end_to_end(postgres: Any) -> None:
    from test_engine import make_table

    ddl = '("Id" integer, id integer, payload text)'
    source = make_table(postgres, [(1, 2, "x")], ddl)
    target = make_table(postgres, [(1, 3, "x")], ddl)
    result = diff_tables(postgres, source, postgres, target, ["Id"])
    assert result.key == ["Id"]
    assert result.changed == 1
    assert result.samples[0].changed_columns == ["id"]
    with pytest.raises(LookupError, match="differ only in case"):
        diff_tables(postgres, source, postgres, target, ["ID"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"host=db password='a\' b' user=bob", "host=db password=*** user=bob"),
        (r"host=db sslpassword='a\\ b' user=bob", "host=db sslpassword=*** user=bob"),
        (r"host=db password=a\ b user=bob", "host=db password=*** user=bob"),
        ("host=db password='unclosed secret", "host=db password=***"),
        ("host=db password='unclosed\\", "host=db password=***"),
        (
            "postgresql://db/x?user=bob&pass%77ord=a%20b&sslmode=require",
            "postgresql://db/x?user=bob&pass%77ord=***&sslmode=require",
        ),
        (
            "postgresql://db/x?%73sl%70assword=secret&%50assword=other",
            "postgresql://db/x?%73sl%70assword=***&%50assword=***",
        ),
    ],
)
def test_redact_escaped_and_encoded_passwords(text: str, expected: str) -> None:
    assert redact(text) == expected
