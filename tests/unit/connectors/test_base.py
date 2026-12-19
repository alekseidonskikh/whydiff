from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from whydiff.connectors.base import (
    Connector,
    comparison_scope,
    get_columns,
    resolve_table,
    run_query,
)
from whydiff.dialects.postgres import PostgresDialect
from whydiff.model import Column, TableRef, TypeFamily


def test_comparison_scope_uses_only_explicit_hooks() -> None:
    source = Mock()
    events: list[object] = []

    class ScopedConnector(Mock):
        @contextmanager
        def comparison(self, peer: Connector) -> Generator[None, None, None]:
            events.append(peer)
            yield
            events.append("closed")

    with comparison_scope(source, ScopedConnector()):
        assert events == [source]
    assert events == [source, "closed"]
    assert source.mock_calls == []


def test_query_failure_is_logged_and_reraised(caplog: pytest.LogCaptureFixture) -> None:
    error = RuntimeError("query failed")
    conn = Mock()
    conn.execute.side_effect = error
    with caplog.at_level(logging.DEBUG, logger="whydiff.sql"), pytest.raises(RuntimeError) as exc:
        run_query(conn, "select 1", "source count")
    assert exc.value is error
    conn.execute.assert_called_once_with("select 1")
    assert "source count failed after" in caplog.text


def test_query_success_logs_row_count(caplog: pytest.LogCaptureFixture) -> None:
    conn = Mock()
    conn.execute.return_value = [(1,), (2,)]
    with caplog.at_level(logging.DEBUG, logger="whydiff.sql"):
        assert run_query(conn, "select id from orders", "source rows") == [(1,), (2,)]
    conn.execute.assert_called_once_with("select id from orders")
    assert "source rows: 2 rows in" in caplog.text


@pytest.mark.parametrize(
    ("table", "rows", "expected"),
    [
        (TableRef(None, "orders"), [], TableRef(None, "orders")),
        (
            TableRef(None, "orders"),
            [("public", "Orders"), ("public", "orders")],
            TableRef(None, "orders"),
        ),
        (TableRef(None, "orders"), [("public", "Orders")], TableRef(None, "Orders")),
        (
            TableRef("Sales", "orders"),
            [("Sales", "Orders")],
            TableRef("Sales", "Orders"),
        ),
    ],
)
def test_resolve_table(table: TableRef, rows: list[tuple[str, str]], expected: TableRef) -> None:
    conn = Mock(dialect=PostgresDialect())
    conn.execute.return_value = rows
    assert resolve_table(conn, table) == expected
    conn.execute.assert_called_once_with(conn.dialect.tables_query(table))


def test_resolve_table_rejects_ambiguous_names() -> None:
    conn = Mock(dialect=PostgresDialect())
    conn.execute.return_value = [("public", "Orders"), ("public", "ORDERS")]
    with pytest.raises(LookupError, match="differ only in case"):
        resolve_table(conn, TableRef(None, "orders"))


def test_get_columns_rejects_missing_table() -> None:
    conn = Mock(dialect=PostgresDialect())
    conn.execute.return_value = []
    with pytest.raises(LookupError, match="not found or has no columns"):
        get_columns(conn, TableRef(None, "orders"))


def test_get_columns_uses_dialect_metadata() -> None:
    conn = Mock(dialect=PostgresDialect())
    conn.execute.return_value = [("id", "integer", None), ("amount", "numeric", 2)]
    assert get_columns(conn, TableRef(None, "orders")) == [
        Column("id", "integer", TypeFamily.INTEGER),
        Column("amount", "numeric", TypeFamily.DECIMAL, scale=2),
    ]
