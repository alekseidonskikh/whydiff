from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import duckdb_file
from whydiff.connectors import connect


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
