from __future__ import annotations

import gc
import os
import stat
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from weakref import ref

import pytest

from tests.helpers import duckdb_file
from whydiff.connectors import connect
from whydiff.connectors.duckdb import DuckDBConnector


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
        with pytest.raises(Exception, match=r"(?i)disabled"):
            conn.execute("select * from read_text('http://127.0.0.1:1/external.txt')")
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


@pytest.mark.duckdb
def test_duckdb_stays_locked_after_icu_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    duckdb = pytest.importorskip("duckdb")
    open_raw = duckdb.connect
    absent = str(tmp_path / "absent.duckdb_extension").replace("'", "''")

    def connect_without_icu(path: str, *, read_only: bool, config: dict[str, str]) -> Any:
        raw = open_raw(path, read_only=read_only, config=config)

        def execute(sql: str, *args: Any) -> Any:
            if sql == "load icu":
                # Exercise a driver IO error without changing the installed ICU.
                sql = f"load '{absent}'"
            if sql == "install icu":
                raise duckdb.IOException("synthetic offline ICU installation")
            return raw.execute(sql, *args)

        return Mock(wraps=raw, execute=Mock(side_effect=execute))

    monkeypatch.setattr(duckdb, "connect", connect_without_icu)
    with closing(DuckDBConnector()) as conn:
        assert conn.dialect.icu_error is not None
        assert "absent.duckdb_extension" in conn.dialect.icu_error
        assert "synthetic offline ICU installation" in conn.dialect.icu_error
        assert conn.execute("select 1") == [(1,)]
        assert conn.execute(
            "select current_setting('enable_external_access'), "
            "current_setting('lock_configuration')"
        ) == [(False, True)]
        with pytest.raises(duckdb.Error, match="locked"):
            conn.execute("set enable_external_access = true")


@pytest.mark.duckdb
def test_duckdb_releases_spill_when_a_managed_connector_is_discarded() -> None:
    pytest.importorskip("duckdb")
    conn = DuckDBConnector()
    spill = Path(conn.execute("select current_setting('temp_directory')")[0][0])
    assert spill.is_dir()
    connector_ref = ref(conn)
    del conn
    gc.collect()
    assert connector_ref() is None
    assert not spill.exists()


@pytest.mark.duckdb
def test_duckdb_managed_paths_are_existing_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for path in (
        "absent.duckdb",
        ":default:",
        ":memory:shared",
        "md:remote",
        "https://example.test/a",
    ):
        with pytest.raises(ValueError, match="existing local database file"):
            DuckDBConnector(path)
    assert not (tmp_path / "absent.duckdb").exists()
    database = Path(duckdb_file(tmp_path, "create table t as select 1 as id"))
    local = tmp_path / "data with spaces.duckdb"
    database.rename(local)
    with closing(DuckDBConnector(local.name)) as conn:
        assert conn.execute("select * from t") == [(1,)]


@pytest.mark.duckdb
def test_duckdb_refuses_to_change_an_existing_read_only_instance(tmp_path: Path) -> None:
    duckdb = pytest.importorskip("duckdb")
    path = duckdb_file(tmp_path, "create table t as select 1 as id")
    with closing(duckdb.connect(path, read_only=True)) as raw:
        sql = (
            "select current_setting('enable_external_access'), "
            "current_setting('lock_configuration')"
        )
        assert raw.execute(sql).fetchall() == [(True, False)]
        with pytest.raises(
            ValueError, match="Reuse one connector or close the existing connections"
        ):
            DuckDBConnector(path)
        assert raw.execute(sql).fetchall() == [(True, False)]
        assert raw.execute("select * from t").fetchall() == [(1,)]


@pytest.mark.duckdb
def test_duckdb_two_managed_handles_do_not_share_a_spill_directory(tmp_path: Path) -> None:
    path = duckdb_file(tmp_path, "create table t as select 1 as id")
    with closing(DuckDBConnector(path)) as first:
        spill = Path(first.execute("select current_setting('temp_directory')")[0][0])
        with pytest.raises(
            ValueError, match="Reuse one connector or close the existing connections"
        ):
            DuckDBConnector(path)
        assert spill.is_dir()
        assert first.execute("select * from t") == [(1,)]
    assert not spill.exists()
    with closing(DuckDBConnector(path)) as reopened:
        assert reopened.execute("select * from t") == [(1,)]
        assert Path(reopened.execute("select current_setting('temp_directory')")[0][0]) != spill


@pytest.mark.duckdb
def test_duckdb_spills_to_a_private_directory_and_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    duckdb = pytest.importorskip("duckdb")
    open_raw = duckdb.connect

    def constrained(path: str, *, read_only: bool, config: dict[str, str]) -> Any:
        return open_raw(
            path, read_only=read_only, config={**config, "memory_limit": "16MB", "threads": "1"}
        )

    monkeypatch.setattr(duckdb, "connect", constrained)
    external = tmp_path / "unrelated.txt"
    external.write_text("synthetic", encoding="utf-8")
    with closing(DuckDBConnector()) as conn:
        spill = Path(conn.execute("select current_setting('temp_directory')")[0][0])
        assert spill.is_dir()
        if os.name == "posix":
            assert stat.S_IMODE(spill.stat().st_mode) == 0o700
        assert conn.execute(
            "select current_setting('enable_external_access'), "
            "current_setting('lock_configuration')"
        ) == [(False, True)]
        with pytest.raises(duckdb.Error, match="locked"):
            conn.execute(f"set temp_directory = {conn.dialect.literal(str(tmp_path))}")
        with pytest.raises(duckdb.Error, match="disabled"):
            conn.execute(f"select * from read_text({conn.dialect.literal(str(external))})")
        conn.execute(
            "create table spill_data as "
            "select i, sha256(i::varchar) as payload from range(500000) r(i)"
        )
        assert any(path.is_file() for path in spill.iterdir())
        assert conn.execute("select count(*), sum(i) from spill_data") == [(500000, 124999750000)]
        assert conn.execute("select current_setting('temp_directory')") == [(str(spill),)]
        if conn.execute("select name from duckdb_settings() where name = 'allowed_directories'"):
            permitted = spill / "marker.txt"
            permitted.write_text("private", encoding="utf-8")
            assert conn.execute(
                f"select content from read_text({conn.dialect.literal(str(permitted))})"
            ) == [("private",)]
    assert not spill.exists()
    assert external.read_text(encoding="utf-8") == "synthetic"
