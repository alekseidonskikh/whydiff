from __future__ import annotations

import os
from pathlib import Path

import pytest

from backends import PsycopgBackend, unique_name
from helpers import duckdb_file
from whydiff.connectors import connect, get_columns
from whydiff.model import TableRef, TypeFamily

PG_URI = os.environ.get("WHYDIFF_TEST_PG_URI")


@pytest.mark.postgres
@pytest.mark.skipif(not PG_URI, reason="set WHYDIFF_TEST_PG_URI to run Postgres connector tests")
def test_postgres_connector_round_trip() -> None:
    assert PG_URI
    conn = connect(PG_URI)
    try:
        assert [tuple(r) for r in conn.execute("select 1, 'жук'")] == [(1, "жук")]
        columns = get_columns(conn, TableRef("pg_catalog", "pg_am"))
        assert columns[0].name == "oid"
        assert {c.family for c in columns} >= {TypeFamily.OTHER}
    finally:
        conn.close()


@pytest.mark.postgres
@pytest.mark.skipif(not PG_URI, reason="set WHYDIFF_TEST_PG_URI to run Postgres connector tests")
def test_postgres_connector_is_read_only() -> None:
    assert PG_URI
    table = unique_name("must_not_exist")
    conn = connect(PG_URI)
    try:
        with pytest.raises(Exception, match="read-only transaction"):
            conn.execute(f"create table {table} (x int)")
    finally:
        conn.close()
    # if the write had gone through, clean up so the next run is not misled
    writer = PsycopgBackend(PG_URI)
    try:
        exists = writer.execute(f"select count(*) from pg_tables where tablename = '{table}'")
        writer.execute(f"drop table if exists {table}")
    finally:
        writer.close()
    assert exists[0][0] == 0


@pytest.mark.postgres
@pytest.mark.skipif(not PG_URI, reason="set WHYDIFF_TEST_PG_URI to run Postgres connector tests")
@pytest.mark.parametrize("snapshot", [True, False], ids=["snapshot", "no-snapshot"])
def test_a_filter_cannot_make_later_queries_writable(snapshot: bool) -> None:
    assert PG_URI
    conn = connect(PG_URI, snapshot=snapshot)
    try:
        # set_config() is an expression, so it fits in a --where filter
        conn.execute("select set_config('default_transaction_read_only', 'off', false)")
        with pytest.raises(Exception, match="read-only transaction"):
            conn.execute("select lo_from_bytea(0, 'x')")
        if not snapshot:  # the failed transaction was rolled back, the next one works
            assert conn.execute("select 1")[0][0] == 1
    finally:
        conn.close()


def test_unknown_scheme() -> None:
    with pytest.raises(ValueError, match=r"Unsupported.*duckdb://"):
        connect("oracle://x")
    with pytest.raises(ValueError, match="URI"):
        connect("not a uri")


needs_pg = pytest.mark.skipif(not PG_URI, reason="set WHYDIFF_TEST_PG_URI")


def _with_options(uri: str, options: str) -> str:
    """Add libpq ``options`` (``-c name=value``) to a connection URI."""
    from urllib.parse import quote

    return f"{uri}{'&' if '?' in uri else '?'}options={quote(options)}"


@pytest.mark.postgres
@needs_pg
def test_session_settings_override_the_users() -> None:
    assert PG_URI
    uri = _with_options(PG_URI, "-c TimeZone=Europe/Moscow -c IntervalStyle=iso_8601")
    conn = connect(uri)
    try:
        assert conn.execute("show TimeZone")[0][0] == "UTC"
        assert conn.execute("show IntervalStyle")[0][0] == "postgres"
        assert conn.execute("show application_name")[0][0] == "whydiff"
    finally:
        conn.close()


@pytest.mark.postgres
@needs_pg
def test_backslash_cannot_end_a_string_literal() -> None:
    assert PG_URI
    # with standard_conforming_strings off, \\' would end the literal early
    conn = connect(_with_options(PG_URI, "-c standard_conforming_strings=off"))
    try:
        assert conn.execute("show standard_conforming_strings")[0][0] == "on"
        with pytest.raises(LookupError, match="not found"):
            get_columns(conn, TableRef("pg_catalog", "x\\' or true --"))
    finally:
        conn.close()


@pytest.mark.postgres
@needs_pg
def test_one_snapshot_for_the_whole_diff() -> None:
    assert PG_URI
    table = unique_name("snap")
    writer = PsycopgBackend(PG_URI)
    writer.execute(f"create table {table} (x int)")
    writer.execute(f"insert into {table} values (1)")
    # the snapshot is taken while connecting, so the data must exist by then
    reader = connect(PG_URI)
    live = connect(PG_URI, snapshot=False)
    try:
        assert reader.execute(f"select count(*) from {table}")[0][0] == 1
        writer.execute(f"insert into {table} values (2)")
        # the reader keeps the data as of its first query; without a snapshot
        # each query sees the latest data
        assert reader.execute(f"select count(*) from {table}")[0][0] == 1
        assert live.execute(f"select count(*) from {table}")[0][0] == 2
    finally:
        reader.close()
        live.close()
        writer.execute(f"drop table if exists {table}")
        writer.close()


@pytest.mark.postgres
@needs_pg
def test_statement_timeout() -> None:
    assert PG_URI
    conn = connect(PG_URI, statement_timeout=0.05)
    try:
        with pytest.raises(Exception, match="statement timeout"):
            conn.execute("select pg_sleep(2)")
    finally:
        conn.close()


def test_ignore_case_needs_unicode_lower() -> None:
    from whydiff.dialects.postgres import PostgresDialect
    from whydiff.model import Column
    from whydiff.normalize import NormalizationRules

    dialect = PostgresDialect()
    column = Column("name", "text", TypeFamily.TEXT)
    rules = NormalizationRules(case_insensitive=True)
    assert "lower(" in dialect.normalized_sql(column, rules)
    dialect.lower_template = None  # what the connector sets under the C locale without ICU
    with pytest.raises(ValueError, match="Unicode-aware lower"):
        dialect.normalized_sql(column, rules)


def test_time_zones_need_icu_in_duckdb() -> None:
    from whydiff.dialects.duckdb import DuckDBDialect
    from whydiff.model import Column
    from whydiff.normalize import NormalizationRules

    dialect = DuckDBDialect()
    column = Column("paid_at", "timestamp with time zone", TypeFamily.TIMESTAMPTZ)
    assert "timezone(" in dialect.normalized_sql(column, NormalizationRules())
    dialect.icu_error = "no network"  # what the connector sets when icu does not load
    with pytest.raises(ValueError, match=r"paid_at has a time zone.*no network"):
        dialect.normalized_sql(column, NormalizationRules())


@pytest.mark.duckdb
def test_duckdb_connector_opens_files_read_only(tmp_path: Path) -> None:
    path = duckdb_file(tmp_path, "create table t (id integer); insert into t values (1)")
    conn = connect(f"duckdb://{path}")
    try:
        assert conn.execute("select count(*) from t")[0][0] == 1
        with pytest.raises(Exception, match="read-only"):
            conn.execute("insert into t values (2)")
    finally:
        conn.close()


@pytest.mark.duckdb
def test_duckdb_connector_has_no_external_access(tmp_path: Path) -> None:
    path = duckdb_file(tmp_path, "create table t (id integer)")
    # not the database file itself: DuckDB still allows the files of attached databases
    other = tmp_path / "other.txt"
    other.write_text("secret")
    conn = connect(f"duckdb://{path}")
    try:
        assert conn.execute("select current_setting('enable_external_access')")[0][0] is False
        with pytest.raises(Exception, match=r"(?i)disabled"):
            conn.execute(f"select * from read_text('{other}')")
        with pytest.raises(Exception, match=r"(?i)locked"):
            conn.execute("set enable_external_access = true")
    finally:
        conn.close()


@pytest.mark.duckdb
def test_duckdb_connector_works_in_utc(tmp_path: Path) -> None:
    path = duckdb_file(tmp_path, "create table t (id integer)")
    conn = connect(f"duckdb://{path}")
    try:
        # needs ICU, which must still load with external access turned off
        shown = conn.execute("select cast(timestamptz '2026-01-04 11:20:00+03' as varchar)")
        assert shown[0][0] == "2026-01-04 08:20:00+00"
    finally:
        conn.close()
