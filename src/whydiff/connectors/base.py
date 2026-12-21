from __future__ import annotations

import logging
import time
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from inspect import getattr_static
from typing import Any, Protocol, runtime_checkable

from whydiff._validation import InvalidSchema
from whydiff.dialects.base import Dialect
from whydiff.log import get_logger, log_event, shorten_sql
from whydiff.log_events import Event
from whydiff.model import CatalogColumn, Column, TableRef
from whydiff.security.output import redacting

log = get_logger("sql")


class Connector(Protocol):
    """A read-only connection to one database."""

    @property
    def dialect(self) -> Dialect: ...

    def execute(self, sql: str) -> Sequence[Sequence[Any]]: ...

    def close(self) -> None: ...


@runtime_checkable
class _ComparisonConnector(Protocol):
    def comparison(self, peer: Connector) -> AbstractContextManager[None]: ...


@contextmanager
def comparison_scope(source: Connector, target: Connector) -> Generator[None, None, None]:
    """Enter the optional comparison scope once for each connector."""
    pairs = [(source, target)]
    if source is not target:
        pairs.append((target, source))
    with ExitStack() as stack:
        for connector, peer in pairs:
            # Dynamic attributes, including those on mocks, do not opt in.
            if getattr_static(connector, "comparison", None) is not None and isinstance(
                connector, _ComparisonConnector
            ):
                stack.enter_context(connector.comparison(peer))
        yield


def run_query(conn: Connector, sql: str, label: str) -> Sequence[Sequence[Any]]:
    """Execute ``sql``, logging it at DEBUG with its duration and row count.

    ``label`` names the query in logs, e.g. ``"source checksums"``.
    """
    if not log.isEnabledFor(logging.DEBUG):
        return conn.execute(sql)
    value_free = redacting()
    stage = label.partition(" % ")[0]
    if value_free:
        log_event(log, logging.DEBUG, Event.SQL_STARTED, stage)
    else:
        log.debug("%s: %s", label, shorten_sql(sql))
    started = time.perf_counter()
    try:
        rows = conn.execute(sql)
    except Exception:
        elapsed = time.perf_counter() - started
        if value_free:
            log_event(log, logging.DEBUG, Event.SQL_FAILED, stage, elapsed)
        else:
            log.debug("%s failed after %.3fs", label, elapsed)
        raise
    if value_free:
        log_event(
            log, logging.DEBUG, Event.SQL_FINISHED, stage, len(rows), time.perf_counter() - started
        )
    else:
        log.debug("%s: %s rows in %.3fs", label, f"{len(rows):,}", time.perf_counter() - started)
    return rows


def resolve_table(conn: Connector, table: TableRef, label: str = "table") -> TableRef:
    """The table as the catalog spells it.

    Names are given unquoted on the command line, so ``orders`` should find a
    table created as ``"Orders"``. An exact match wins; otherwise the name must
    match exactly one table ignoring case.
    """
    resolved = _resolve_table(conn, table, conn.dialect.tables_query(table), label)
    if table.schema is None and resolved.schema is not None:
        return TableRef(None, resolved.name)
    return resolved


def _resolve_table(conn: Connector, table: TableRef, sql: str, label: str) -> TableRef:
    rows = run_query(conn, sql, label)
    found = sorted({(str(r[0]), str(r[1])) for r in rows})
    schema = table.schema or conn.dialect.default_schema
    if not found or (schema, table.name) in found:
        return table  # not found is reported by get_columns
    if len(found) > 1:
        names = ", ".join(f"{s}.{n}" for s, n in found)
        raise InvalidSchema(
            f"Table {table} matches several tables that differ only in case: {names}; "
            "write the name with the exact case",
            summary="table name is ambiguous; use the exact case",
        )
    actual_schema, actual_name = found[0]
    # Keep a differently spelled default schema for the catalog lookup.
    return TableRef(actual_schema if table.schema or actual_schema != schema else None, actual_name)


def get_columns(conn: Connector, table: TableRef, label: str = "columns") -> list[Column]:
    rows = run_query(conn, conn.dialect.columns_query(table), label)
    if not rows:
        raise InvalidSchema(
            f"Table {table} not found or has no columns",
            summary="table not found or has no columns",
        )
    return [conn.dialect.column_from_row(str(r[0]), str(r[1]), r[2]) for r in rows]


def get_catalog_columns(conn: Connector, table: TableRef) -> tuple[TableRef, list[CatalogColumn]]:
    """Resolve and read native metadata without changing the legacy diff path."""
    dialect = conn.dialect
    resolved = _resolve_table(conn, table, dialect.catalog_tables_query(table), "catalog table")
    rows = run_query(conn, dialect.catalog_columns_query(resolved), "catalog columns")
    if not rows:
        raise InvalidSchema(
            f"Table {table} not found or has no readable columns",
            summary="table not found or has no readable columns",
        )
    return resolved, dialect.catalog_columns_from_rows(rows)
