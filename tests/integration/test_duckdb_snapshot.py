from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from time import monotonic
from typing import Any

import pytest

from whydiff import connect, diff_tables
from whydiff.connectors.base import comparison_scope
from whydiff.connectors.duckdb import DuckDBConnector
from whydiff.engine.side import _Side
from whydiff.report.models import Status

pytestmark = pytest.mark.duckdb


@pytest.mark.parametrize("snapshot", [True, False])
def test_duckdb_snapshot_covers_counts_checksums_and_rows(
    snapshot: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    count = _Side.count
    updated = False
    with (
        closing(DuckDBConnector(snapshot=snapshot)) as conn,
        closing(conn._conn.cursor()) as writer,
    ):
        writer.execute(
            "create table lhs(id integer, value varchar); insert into lhs values (1, 'old')"
        )
        writer.execute("create table rhs as select * from lhs")

        def count_then_write(side: _Side) -> int:
            nonlocal updated
            size = count(side)
            if side.name == "target" and not updated:
                writer.execute(
                    "begin; update lhs set value = 'new'; "
                    "insert into lhs values (2, 'extra'), (2, 'extra'); commit"
                )
                updated = True
            return size

        monkeypatch.setattr(_Side, "count", count_then_write)
        first = diff_tables(conn, "lhs", conn, "rhs", ["id"], count_duplicate_keys=True)
        assert updated
        assert (first.counts.source, first.counts.target) == (1, 1)
        assert first.duplicate_key_rows_source_total == (0 if snapshot else 1)
        assert (first.status, first.changed, first.removed) == (
            (Status.IDENTICAL, 0, 0) if snapshot else (Status.DIFFERENT, 1, 2)
        )
        second = diff_tables(conn, "lhs", conn, "rhs", ["id"], count_duplicate_keys=True)
        assert (second.counts.source, second.counts.target) == (3, 1)
        assert second.duplicate_key_rows_source_total == 1
        assert (second.status, second.changed, second.removed) == (Status.DIFFERENT, 1, 2)


def test_duckdb_borrowed_keeps_caller_settings_and_transaction() -> None:
    duckdb = pytest.importorskip("duckdb")
    with closing(duckdb.connect()) as raw, closing(raw.cursor()) as observer:
        raw.execute("create table lhs as select 1 as id; create table rhs as select * from lhs")
        raw.execute("set TimeZone = 'Asia/Tokyo'")
        settings = (
            "select current_setting('TimeZone'), current_setting('enable_external_access'), "
            "current_setting('lock_configuration')"
        )
        before = raw.execute(settings).fetchall()
        raw.execute("begin; insert into lhs values (2)")
        with closing(DuckDBConnector(connection=raw, trusted_connection=True)) as conn:
            result = diff_tables(conn, "lhs", conn, "rhs", ["id"])
            assert (result.status, result.removed) == (Status.DIFFERENT, 1)
        assert raw.execute(settings).fetchall() == before
        assert raw.execute("select count(*) from lhs").fetchall() == [(2,)]
        assert observer.execute("select count(*) from lhs").fetchall() == [(1,)]
        raw.execute("rollback")
        assert raw.execute("select count(*) from lhs").fetchall() == [(1,)]


def test_duckdb_borrowed_keeps_transaction_open_after_query_error() -> None:
    duckdb = pytest.importorskip("duckdb")
    with closing(duckdb.connect()) as raw:
        raw.execute("create table t as select 1 as id, 'bad' as value; begin")
        with (
            closing(DuckDBConnector(connection=raw, trusted_connection=True)) as conn,
            pytest.raises(duckdb.ConversionException),
        ):
            diff_tables(conn, "t", conn, "t", ["id"], where="cast(value as integer) > 0")
        # A SQL error can abort the transaction. Only its owner ends it.
        raw.execute("rollback")
        assert raw.execute("select count(*) from t").fetchall() == [(1,)]


def test_duckdb_managed_can_retry_after_query_error() -> None:
    duckdb = pytest.importorskip("duckdb")
    with closing(DuckDBConnector()) as conn:
        conn.execute("create table t as select 1 as id, 'bad' as value")
        with pytest.raises(duckdb.ConversionException):
            diff_tables(conn, "t", conn, "t", ["id"], where="cast(value as integer) > 0")
        assert diff_tables(conn, "t", conn, "t", ["id"]).status is Status.IDENTICAL


def test_duckdb_refuses_to_begin_over_a_manually_opened_transaction() -> None:
    with closing(DuckDBConnector()) as conn:
        conn.execute("create table t as select 1 as id")
        conn.execute("begin")
        with pytest.raises(RuntimeError, match="Finish any existing transaction"):
            diff_tables(conn, "t", conn, "t", ["id"])
        conn.execute("rollback")
        assert diff_tables(conn, "t", conn, "t", ["id"]).status is Status.IDENTICAL


def test_duckdb_interrupt_releases_managed_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    duckdb = pytest.importorskip("duckdb")
    open_raw = duckdb.connect
    ready = Event()

    def track_progress(path: str, *, read_only: bool, config: dict[str, str]) -> Any:
        raw = open_raw(path, read_only=read_only, config={**config, "threads": "1"})
        raw.execute("set enable_progress_bar=true; set progress_bar_time=100000")
        return raw

    monkeypatch.setattr(duckdb, "connect", track_progress)

    with closing(DuckDBConnector()) as conn, ThreadPoolExecutor(max_workers=1) as pool:
        conn.execute("create table t as select 1 as id")

        def scan() -> None:
            with comparison_scope(conn, conn):
                ready.set()
                conn.execute("select sum(length(md5(i::varchar))) from range(50000000) as r(i)")

        future = pool.submit(scan)
        try:
            assert ready.wait(5)
            deadline = monotonic() + 5
            while conn._conn.query_progress() < 0 and not future.done():
                assert monotonic() < deadline, "DuckDB did not start the bounded scan"
                Event().wait(0.01)
            assert not future.done(), "Expected an active DuckDB query"
        finally:
            conn.cancel()
        with pytest.raises(duckdb.InterruptException):
            future.result(timeout=5)
        assert diff_tables(conn, "t", conn, "t", ["id"]).status is Status.IDENTICAL


def test_two_managed_duckdb_instances_have_independent_snapshots() -> None:
    with closing(DuckDBConnector()) as lhs, closing(DuckDBConnector()) as rhs:
        lhs.execute("create table t as select 1 as id")
        rhs.execute("create table t as select 2 as id")
        result = diff_tables(lhs, "t", rhs, "t", ["id"])
        assert (result.status, result.removed, result.added) == (Status.DIFFERENT, 1, 1)


@pytest.mark.postgres
def test_mixed_postgres_and_managed_duckdb() -> None:
    uri = os.environ.get("WHYDIFF_TEST_PG_URI")
    if not uri:
        pytest.skip("set WHYDIFF_TEST_PG_URI")
    with (
        closing(connect(uri, allow_insecure_transport=True)) as pg,
        closing(connect("duckdb://")) as duck,
    ):
        duck.execute("create table t as select 'pg_catalog' as schemaname, 'pg_class' as tablename")
        result = diff_tables(
            pg,
            "pg_catalog.pg_tables",
            duck,
            "t",
            ["tablename"],
            columns=["schemaname", "tablename"],
            where="schemaname = 'pg_catalog' and tablename = 'pg_class'",
        )
        assert (result.status, result.counts.source, result.counts.target) == (
            Status.IDENTICAL,
            1,
            1,
        )
