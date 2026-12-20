from __future__ import annotations

import logging
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from gc import collect
from io import StringIO
from pathlib import Path
from shutil import rmtree
from threading import Event
from types import ModuleType
from unittest.mock import Mock, call

import pytest

from whydiff.connectors.base import comparison_scope
from whydiff.connectors.duckdb import DuckDBConnector
from whydiff.engine import diff
from whydiff.model import TableRef


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> Mock:
    raw_driver = Mock()
    module = ModuleType("duckdb")
    module.__dict__.update(connect=raw_driver, Error=RuntimeError)
    monkeypatch.setitem(sys.modules, "duckdb", module)
    return raw_driver


def test_duckdb_rejects_an_implicit_borrowed_connection() -> None:
    raw = Mock()
    with pytest.raises(ValueError, match="trusted_connection=True"):
        DuckDBConnector(connection=raw)
    assert raw.mock_calls == []
    with pytest.raises(ValueError, match="requires an existing DuckDB connection"):
        DuckDBConnector(trusted_connection=True)


def test_duckdb_rejects_a_foreign_database_before_driver_can_load_extensions(
    tmp_path: Path, driver: Mock
) -> None:
    database = tmp_path / "foreign.duckdb"
    with closing(sqlite3.connect(database)) as raw:
        raw.execute("create table t (id integer)")
    with pytest.raises(ValueError, match="requires a native DuckDB database file"):
        DuckDBConnector(str(database))
    driver.assert_not_called()


def test_borrowed_connection_only_executes_queries_and_cancellation() -> None:
    raw = Mock()
    raw.execute.return_value.fetchall.return_value = [(1,)]
    conn = DuckDBConnector(connection=raw, trusted_connection=True)
    with comparison_scope(conn, conn):
        assert conn.execute("select 1") == [(1,)]
        conn.cancel()
    conn.close()
    assert raw.mock_calls == [call.execute("select 1"), call.execute().fetchall(), call.interrupt()]


def test_duckdb_rejects_distinct_wrappers_of_one_raw_handle() -> None:
    raw = Mock()
    source = DuckDBConnector(connection=raw, trusted_connection=True)
    target = DuckDBConnector(connection=raw, trusted_connection=True)
    with pytest.raises(ValueError, match="Use one DuckDBConnector"):
        diff.diff_tables(source, "t", target, "t", ["id"])
    assert raw.mock_calls == []


@pytest.mark.parametrize(
    "problem", ["icu", "locked", "external", "allow-list", "missing-setting", "none"]
)
def test_managed_setup_fails_closed_and_keeps_icu_optional(
    problem: str, driver: Mock, caplog: pytest.LogCaptureFixture
) -> None:
    raw = Mock()
    settings: dict[str, object] = {
        "lock_configuration": problem == "locked",
        "enable_external_access": True,
        "allow_unsigned_extensions": False,
        "allowed_directories": ["unexpected"] if problem == "allow-list" else [],
    }

    def open_raw(database: str, *, read_only: bool, config: dict[str, str]) -> Mock:
        assert database == ":memory:" and not read_only
        spill = Path(config["temp_directory"])
        assert spill.is_dir()
        settings["temp_directory"] = str(spill)
        return raw

    def execute(query: str, params: list[str] | None = None) -> Mock:
        if params:
            row = None if problem == "missing-setting" else (settings[params[0]],)
            return Mock(fetchone=Mock(return_value=row))
        if query == "load icu" and problem == "icu":
            raise RuntimeError("synthetic ICU failure")
        if query == "set enable_external_access = false" and problem != "external":
            settings["enable_external_access"] = False
        if query == "set lock_configuration = true":
            settings["lock_configuration"] = True
        if query.startswith("select name from duckdb_settings()"):
            return Mock(fetchall=Mock(return_value=[("allowed_directories",)]))
        return Mock(fetchall=Mock(return_value=[(1,)]))

    driver.side_effect = open_raw
    raw.execute.side_effect = execute
    if problem in {"locked", "external", "allow-list"}:
        with pytest.raises((ValueError, RuntimeError), match=r"private|security|external access"):
            DuckDBConnector()
    elif problem == "missing-setting":
        with pytest.raises(RuntimeError, match="Could not read the managed DuckDB setting"):
            DuckDBConnector()
    else:
        with closing(DuckDBConnector()) as conn:
            assert conn.execute("select 1") == [(1,)]
            assert settings["enable_external_access"] is False
            assert settings["lock_configuration"] is True
            assert ("could not load the DuckDB icu extension" in caplog.text) == (problem == "icu")
            if problem == "icu":
                assert conn.dialect.icu_error == (
                    "Initial ICU load failed (synthetic ICU failure). "
                    "ICU load after installation failed (synthetic ICU failure)."
                )
            else:
                assert conn.dialect.icu_error is None
    statements = [args[0] for args, _ in raw.execute.call_args_list]
    if problem in {"locked", "missing-setting"}:
        assert all(sql.startswith("select current_setting") for sql in statements)
    else:
        icu = [sql for sql in statements if sql in ("load icu", "install icu")]
        expected_icu = ["load icu", "install icu", "load icu"] if problem == "icu" else ["load icu"]
        assert icu == expected_icu
        assert max(i for i, sql in enumerate(statements) if sql in icu) < statements.index(
            "set enable_external_access = false"
        )
        assert statements.index("set enable_external_access = false") < statements.index(
            "set lock_configuration = true"
        )
    raw.close.assert_called_once_with()
    open_call = driver.call_args
    assert open_call is not None
    spill = Path(open_call.kwargs["config"]["temp_directory"])
    assert not spill.exists()


@pytest.fixture
def managed_driver(driver: Mock, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(DuckDBConnector, "_set_up", Mock())
    return driver


def test_duckdb_context_manager_warns_and_can_retry_spill_removal(
    managed_driver: Mock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = managed_driver.return_value
    with closing(DuckDBConnector()) as conn:
        spill = Path(managed_driver.call_args.kwargs["config"]["temp_directory"])
        with monkeypatch.context() as patch:
            patch.setattr(
                "whydiff.connectors.duckdb.rmtree", Mock(side_effect=PermissionError("synthetic"))
            )
            with conn as entered:
                assert entered is conn
            assert "Could not remove the private DuckDB spill directory" in caplog.text
            assert spill.is_dir()
            raw.close.assert_called_once_with()
    assert not spill.exists()
    raw.close.assert_called_once_with()


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
def test_duckdb_context_manager_preserves_body_error_on_close_failure(
    error_type: type[BaseException], managed_driver: Mock
) -> None:
    raw = managed_driver.return_value
    raw.close.side_effect = [OSError("synthetic close error"), None]
    body_error = error_type("synthetic body error")
    with closing(DuckDBConnector()) as conn:
        with pytest.raises(error_type) as caught, conn:
            raise body_error
        assert caught.value is body_error
        assert body_error.__notes__ == [
            "Closing the DuckDB connection also failed (OSError: synthetic close error)."
        ]
        raw.close.assert_called_once_with()


def test_duckdb_context_manager_raises_close_error_after_success(managed_driver: Mock) -> None:
    raw = managed_driver.return_value
    close_error = OSError("synthetic close error")
    raw.close.side_effect = [close_error, None]
    with closing(DuckDBConnector()) as conn:
        with pytest.raises(OSError) as caught, conn:
            pass
        assert caught.value is close_error
        raw.close.assert_called_once_with()


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
def test_duckdb_snapshot_begins_before_catalog_and_rolls_back_on_failure(
    error_type: type[BaseException], managed_driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = managed_driver.return_value

    def resolve(conn: DuckDBConnector, table: TableRef, label: str) -> TableRef:
        del conn, table, label
        raw.execute("read catalog")
        raise error_type("synthetic failure")

    monkeypatch.setattr(diff, "resolve_table", resolve)
    with closing(DuckDBConnector()) as conn:
        with pytest.raises(error_type, match="synthetic failure"):
            diff.diff_tables(conn, "t", conn, "t", ["id"])
        assert raw.execute.call_args_list == [
            call("BEGIN TRANSACTION"),
            call("read catalog"),
            call("ROLLBACK"),
        ]
        raw.close.assert_not_called()


def test_duckdb_comparison_scope_finishes_once_per_handle_on_success(managed_driver: Mock) -> None:
    left, right = Mock(), Mock()
    managed_driver.side_effect = [left, right]
    with closing(DuckDBConnector()) as source, closing(DuckDBConnector()) as target:
        with comparison_scope(source, source):
            left.execute.assert_called_once_with("BEGIN TRANSACTION")
            right.execute.assert_not_called()
        assert left.execute.call_args_list == [call("BEGIN TRANSACTION"), call("ROLLBACK")]
        left.reset_mock()
        with comparison_scope(source, target):
            left.execute.assert_called_once_with("BEGIN TRANSACTION")
            right.execute.assert_called_once_with("BEGIN TRANSACTION")
        assert (
            left.execute.call_args_list
            == right.execute.call_args_list
            == [call("BEGIN TRANSACTION"), call("ROLLBACK")]
        )
        left.close.assert_not_called()
        right.close.assert_not_called()


def test_duckdb_failed_second_begin_releases_only_the_opened_scope(managed_driver: Mock) -> None:
    left, right = Mock(), Mock()
    right.execute.side_effect = RuntimeError("synthetic begin failure")
    managed_driver.side_effect = [left, right]
    with closing(DuckDBConnector()) as source, closing(DuckDBConnector()) as target:
        with pytest.raises(RuntimeError, match="Could not begin the managed DuckDB snapshot"):
            diff.diff_tables(source, "t", target, "t", ["id"])
        assert left.execute.call_args_list == [call("BEGIN TRANSACTION"), call("ROLLBACK")]
        right.execute.assert_called_once_with("BEGIN TRANSACTION")


@pytest.mark.parametrize("primary_error", [False, True])
def test_duckdb_roll_back_failure_disposes_handle_and_surfaces_failure(
    primary_error: bool, managed_driver: Mock
) -> None:
    raw = managed_driver.return_value
    raw.execute.side_effect = [None, RuntimeError("synthetic rollback error")]
    primary = ValueError("synthetic query error")
    with closing(DuckDBConnector()) as conn:
        with (
            pytest.raises(ValueError if primary_error else RuntimeError) as caught,
            comparison_scope(conn, conn),
        ):
            if primary_error:
                raise primary
        if primary_error:
            assert caught.value is primary
            assert any("rollback failed" in note for note in primary.__notes__)
        else:
            assert str(caught.value) == "synthetic rollback error"
        with pytest.raises(RuntimeError, match="connection is unusable"):
            conn.execute("select 1")
        raw.close.assert_called_once_with()


def test_duckdb_parallel_failure_joins_queries_before_rollback(
    managed_driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    left, right = Mock(), Mock()
    managed_driver.side_effect = [left, right]
    started, cancelled, finished = Event(), Event(), Event()

    def execute(sql: str) -> None:
        if sql == "ROLLBACK":
            assert finished.is_set()

    left.execute.side_effect = right.execute.side_effect = execute
    right.interrupt.side_effect = cancelled.set

    with closing(DuckDBConnector()) as source, closing(DuckDBConnector()) as target:

        def resolve(conn: DuckDBConnector, table: TableRef, label: str) -> TableRef:
            del table, label
            if conn is source:
                assert started.wait(5)
                raise ValueError("synthetic source failure")
            started.set()
            assert cancelled.wait(5)
            finished.set()
            raise RuntimeError("synthetic interruption")

        monkeypatch.setattr(diff, "resolve_table", resolve)
        with pytest.raises(ValueError, match="synthetic source failure"):
            diff.diff_tables(source, "t", target, "t", ["id"])
        assert (
            left.execute.call_args_list
            == right.execute.call_args_list
            == [call("BEGIN TRANSACTION"), call("ROLLBACK")]
        )
        right.interrupt.assert_called_once_with()


def test_concurrent_diff_cannot_open_another_managed_snapshot(managed_driver: Mock) -> None:
    with closing(DuckDBConnector()) as conn, ThreadPoolExecutor(max_workers=1) as pool:

        def compete() -> None:
            with pytest.raises(RuntimeError, match="already in use"), comparison_scope(conn, conn):
                pytest.fail("Unexpected second scope")
            with pytest.raises(RuntimeError, match="during a diff"):
                conn.close()

        with comparison_scope(conn, conn):
            pool.submit(compete).result(timeout=5)
    assert managed_driver.return_value.execute.call_args_list == [
        call("BEGIN TRANSACTION"),
        call("ROLLBACK"),
    ]


def test_redacted_duckdb_cleanup_events_do_not_expose_details(
    managed_driver: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from whydiff.cli import main

    raw = managed_driver.return_value
    raw.execute.side_effect = [None, RuntimeError("c4_private_query"), RuntimeError("c4_rollback")]
    raw.close.side_effect = [OSError("c4_raw_close"), None, None]
    remove_side_effects = [OSError("c4_private_spill")]
    from whydiff.connectors import duckdb as managed

    def remove(path: Path) -> None:
        if remove_side_effects:
            raise remove_side_effects.pop()
        rmtree(path)

    monkeypatch.setattr(managed, "rmtree", remove)
    assert (
        main(["diff", "duckdb://", "lhs", "duckdb://", "rhs", "-k", "id", "--redact", "-vv"]) == 2
    )
    captured = capsys.readouterr()
    assert captured.out == "" and "comparison failed" in captured.err
    assert "snapshot rollback failed" in captured.err
    assert "Could not close the managed DuckDB connection." in captured.err
    assert "Could not remove the private DuckDB spill directory." in captured.err
    assert "c4_" not in captured.err and "Traceback" not in captured.err


def test_deferred_duckdb_finalizer_keeps_redaction(
    managed_driver: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    from whydiff.log import configure_logging
    from whydiff.security.output import value_free_output

    with value_free_output():
        conn = DuckDBConnector()
    spill = Path(managed_driver.call_args.kwargs["config"]["temp_directory"])
    raw = managed_driver.return_value
    # Invoke the registered finalizer outside the invocation that created it.
    raw.close.side_effect = OSError("c4_deferred_cleanup_secret")
    configure_logging()
    try:
        conn._finalizer()
        captured = capsys.readouterr()
        assert "WARNING Could not close the managed DuckDB connection." in captured.err
        assert "c4_deferred_cleanup_secret" not in captured.err
    finally:
        raw.close.side_effect = None
        raw.close()
        rmtree(spill)


@pytest.mark.parametrize("redacted", [False, True])
@pytest.mark.parametrize(
    ("stage", "error", "warning"),
    [
        ("close", OSError, "Could not close the managed DuckDB connection."),
        ("close", KeyboardInterrupt, "Could not close the managed DuckDB connection."),
        ("close", SystemExit, "Could not close the managed DuckDB connection."),
        ("spill", OSError, "Could not remove the private DuckDB spill directory."),
        ("spill", RuntimeError, "Could not remove the private DuckDB spill directory."),
        ("spill", SystemExit, "Could not remove the private DuckDB spill directory."),
        ("warning", KeyboardInterrupt, ""),
    ],
)
def test_deferred_finalizer_does_not_report_unraisable_errors(
    redacted: bool,
    stage: str,
    error: type[BaseException],
    warning: str,
    managed_driver: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from whydiff.connectors import duckdb as managed
    from whydiff.log import configure_logging
    from whydiff.security.output import value_free_output
    from whydiff.security.redact import credential_scope

    secret = "c5_finalizer_synthetic_secret"
    mode = value_free_output() if redacted else nullcontext()
    with credential_scope([], password=secret), mode:
        conn = DuckDBConnector()
    spill = Path(managed_driver.call_args.kwargs["config"]["temp_directory"])
    raw = managed_driver.return_value
    cleanup = Mock()
    remove = Mock()
    cleanup.attach_mock(raw.close, "close")
    cleanup.attach_mock(remove, "rmtree")
    monkeypatch.setattr(managed, "rmtree", remove)
    unraisable = Mock()
    monkeypatch.setattr(sys, "unraisablehook", unraisable)
    diagnostic = f"{secret}: {spill}"
    handle = Mock(side_effect=error(diagnostic))
    if stage == "spill":
        remove.side_effect = error(diagnostic)
    elif stage == "warning":
        raw.close.side_effect = OSError(diagnostic)
        monkeypatch.setattr(managed.log, "handle", handle)
    else:
        raw.close.side_effect = error(diagnostic)
    configure_logging()
    try:
        del conn
        collect()
        assert cleanup.mock_calls == (
            [call.close(), call.rmtree(spill)] if stage == "spill" else [call.close()]
        )
        unraisable.assert_not_called()
        assert spill.is_dir()
        captured = capsys.readouterr()
        assert captured.out == ""
        if warning:
            assert captured.err.endswith(f"WARNING {warning}\n")
        else:
            handle.assert_called_once()
            assert captured.err == ""
        assert secret not in captured.err and str(spill) not in captured.err
        assert "Traceback" not in captured.err
    finally:
        raw.close.side_effect = None
        raw.close()
        rmtree(spill)


def test_redacted_explicit_close_still_propagates_interrupt(managed_driver: Mock) -> None:
    from whydiff.security.output import value_free_output

    raw = managed_driver.return_value
    with value_free_output(), closing(DuckDBConnector()) as conn:
        interrupt = KeyboardInterrupt("synthetic interrupt")
        raw.close.side_effect = [interrupt, None]
        with pytest.raises(KeyboardInterrupt) as caught:
            conn.close()
        assert caught.value is interrupt


class _FailOnceStream(StringIO):
    def __init__(self, operation: str) -> None:
        super().__init__()
        self.operation = operation
        self.writes = 0
        self.flushes = 0

    def write(self, text: str) -> int:
        self.writes += 1
        if self.operation == "write" and self.writes == 1:
            raise OSError("synthetic log write failure")
        return super().write(text)

    def flush(self) -> None:
        self.flushes += 1
        if self.operation == "flush" and self.flushes == 1:
            raise OSError("synthetic log flush failure")
        super().flush()


@pytest.mark.parametrize("mode", ["normal", "redacted", "restored"])
@pytest.mark.parametrize("stage", ["close", "spill"])
@pytest.mark.parametrize("operation", ["write", "flush"])
def test_deferred_finalizer_keeps_failed_log_writes_private(
    mode: str, stage: str, operation: str, managed_driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from whydiff.connectors import duckdb as managed
    from whydiff.log import configure_logging, log_event, scoped_redacted_logging
    from whydiff.log_events import Event as LogEvent
    from whydiff.security.output import value_free_output
    from whydiff.security.redact import credential_scope

    secret = "c5_logging_failure_synthetic_password"
    stream = _FailOnceStream(operation)
    unraisable = Mock()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(sys, "unraisablehook", unraisable)
    assert logging.raiseExceptions
    configure_logging()

    with ExitStack() as logging_scope:
        if mode != "normal":
            logging_scope.enter_context(value_free_output())
            logging_scope.enter_context(scoped_redacted_logging())
        with credential_scope([], password=secret):
            conn = DuckDBConnector()
        if mode == "restored":
            logging_scope.close()

        spill = Path(managed_driver.call_args.kwargs["config"]["temp_directory"])
        raw = managed_driver.return_value
        diagnostic = OSError(f"{secret}: {spill}")
        remove = Mock()
        cleanup = Mock()
        cleanup.attach_mock(raw.close, "close")
        cleanup.attach_mock(remove, "rmtree")
        monkeypatch.setattr(managed, "rmtree", remove)
        if stage == "spill":
            remove.side_effect = diagnostic
            warning = "Could not remove the private DuckDB spill directory."
        else:
            raw.close.side_effect = diagnostic
            warning = "Could not close the managed DuckDB connection."

        try:
            del conn
            collect()
            emitted = stream.getvalue()
            assert secret not in emitted and str(spill) not in emitted
            assert "Traceback" not in emitted and "--- Logging error ---" not in emitted
            assert cleanup.mock_calls == (
                [call.close(), call.rmtree(spill)] if stage == "spill" else [call.close()]
            )
            assert stream.writes == 1
            assert stream.flushes == (1 if operation == "flush" else 0)
            if operation == "flush":
                assert emitted.endswith(f"WARNING {warning}\n")
            else:
                assert emitted == ""
            unraisable.assert_not_called()

            log_event(managed.log, logging.WARNING, LogEvent.DUCKDB_ROLLBACK_FAILED)
            assert stream.writes == 2
            assert (
                stream.getvalue()
                .removeprefix(emitted)
                .endswith(
                    "WARNING DuckDB snapshot rollback failed. The managed connection is unusable.\n"
                )
            )
            assert logging.raiseExceptions
        finally:
            raw.close.side_effect = None
            raw.close()
            rmtree(spill)
