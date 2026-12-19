from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from logging import ERROR, WARNING
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from threading import Lock
from types import TracebackType
from typing import Any, Self
from weakref import finalize

from whydiff.connectors.base import Connector
from whydiff.dialects.duckdb import DuckDBDialect
from whydiff.log import get_logger, log_event
from whydiff.log_events import Event
from whydiff.security.output import redacting
from whydiff.security.redact import redact_error

log = get_logger("connect")


def _remove_spill(spill: Path, *, value_free: bool = False) -> bool:
    try:
        rmtree(spill)
    except OSError as error:
        if isinstance(error, FileNotFoundError) and error.filename == str(spill):
            return True
        if value_free or redacting():
            log_event(log, WARNING, Event.SPILL_FAILED)
        else:
            log.warning(
                "Could not remove the private DuckDB spill directory (%s).",
                redact_error(str(error)),
            )
        return False
    return True


def _finalize_connection(connection: Any, spill: Path, *, value_free: bool) -> None:
    failure = Event.DUCKDB_CLOSE_FAILED
    try:
        value_free = value_free or redacting()
        connection.close()
        failure = Event.SPILL_FAILED
        _remove_spill(spill, value_free=value_free)
    except BaseException as error:
        # A weakref callback cannot propagate a cleanup failure, even if logging also fails.
        with suppress(BaseException):
            if (
                not value_free
                and failure is Event.DUCKDB_CLOSE_FAILED
                and isinstance(error, Exception)
            ):
                log.warning(
                    "Could not close the managed DuckDB connection (%s).", redact_error(str(error))
                )
            else:
                log_event(log, WARNING, failure)


class DuckDBConnector:
    """Open a local DuckDB database or borrow an explicitly trusted connection."""

    def __init__(
        self,
        path: str = ":memory:",
        *,
        connection: Any = None,
        trusted_connection: bool = False,
        snapshot: bool = True,
    ) -> None:
        if connection is not None and not trusted_connection:
            raise ValueError("An existing DuckDB connection requires trusted_connection=True.")
        if trusted_connection and connection is None:
            raise ValueError("trusted_connection=True requires an existing DuckDB connection.")
        self.dialect = DuckDBDialect()
        self._managed = connection is None
        self._snapshot = snapshot
        self._comparison_lock = Lock()
        self._unusable = False
        self._closed = False
        self._temp_directory: Path | None = None
        if connection is not None:
            self._conn = connection
            return
        read_only = path != ":memory:"
        if read_only:
            # Use an absolute filesystem path so DuckDB cannot interpret a local
            # filename as a special connection or an extension's database URI.
            local = Path(path).resolve()
            if not local.is_file():
                raise ValueError("Managed DuckDB requires an existing local database file.")
            # DuckDB also detects foreign formats by their header and can load
            # a storage extension before we get a chance to lock the instance.
            with local.open("rb") as file:
                if file.read(12)[8:] != b"DUCK":
                    raise ValueError("Managed DuckDB requires a native DuckDB database file.")
            path = str(local)
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("DuckDB support needs duckdb: pip install 'whydiff[duckdb]'") from exc
        spill = Path(mkdtemp(prefix="whydiff-duckdb-")).resolve()
        try:
            self._conn = duckdb.connect(
                path, read_only=read_only, config={"temp_directory": str(spill)}
            )
        except BaseException as error:
            try:
                rmtree(spill)
            except OSError:
                if redacting():
                    log_event(log, WARNING, Event.SPILL_FAILED)
                error.add_note("Removing the private DuckDB spill directory also failed.")
            if isinstance(error, duckdb.Error) and "different configuration" in str(error):
                raise ValueError(
                    "Managed DuckDB could not open a private database instance. "
                    "Reuse one connector or close the existing connections to this file."
                ) from error
            raise
        self._temp_directory = spill
        # Hold the raw handle, not the wrapper, so GC can close it before removing its spill.
        # Finalization can run after the CLI has restored its output policy.
        self._finalizer = finalize(
            self, _finalize_connection, self._conn, spill, value_free=redacting()
        )
        try:
            self._set_up(duckdb.Error, spill, Path(path) if read_only else None)
        except BaseException as error:
            self._close_after_failure(error)
            raise

    def _setting(self, name: str) -> Any:
        row = self._conn.execute("select current_setting(?)", [name]).fetchone()
        if row is None:
            raise RuntimeError(f"Could not read the managed DuckDB setting {name!r}.")
        return row[0]

    def _set_up(self, duckdb_error: type[Exception], spill: Path, database: Path | None) -> None:
        # Older DuckDB versions may silently reuse an instance and ignore the
        # new configuration. Check before changing any instance-wide settings.
        if (
            Path(self._setting("temp_directory")) != spill
            or self._setting("lock_configuration") is not False
            or self._setting("enable_external_access") is not True
            or self._setting("allow_unsigned_extensions") is not False
        ):
            raise ValueError(
                "Managed DuckDB could not open a private database instance. "
                "Reuse one connector or close the existing connections to this file."
            )
        icu_error = self._load_icu(duckdb_error)
        if icu_error is not None:
            self.dialect.icu_error = icu_error
            if redacting():
                log_event(log, WARNING, Event.ICU_FAILED)
            else:
                log.warning(
                    "could not load the DuckDB icu extension (%s); columns with a time zone "
                    "cannot be compared",
                    redact_error(icu_error),
                )
        else:
            # timestamptz is converted to UTC explicitly, but a type compared as
            # plain text (timetz, say) would print in the local zone
            self._conn.execute("set TimeZone = 'UTC'")
        self._conn.execute("set enable_external_access = false")
        self._conn.execute("set lock_configuration = true")
        if (
            self._setting("enable_external_access") is not False
            or self._setting("lock_configuration") is not True
            or Path(self._setting("temp_directory")) != spill
        ):
            raise RuntimeError("Could not verify the managed DuckDB security settings.")
        # DuckDB versions with allow-lists can grant access to the attached
        # database, its WAL files and the instance's temporary directory.
        internal_files = (
            set()
            if database is None
            else {
                Path(str(database) + suffix)
                for suffix in ("", ".wal", ".wal.recovery", ".wal.checkpoint")
            }
        )
        allowed = {
            "allowed_configs": set(),
            "allowed_paths": internal_files,
            "allowed_directories": {spill},
        }
        for (name,) in self._conn.execute(
            "select name from duckdb_settings() "
            "where name in ('allowed_configs', 'allowed_paths', 'allowed_directories')"
        ).fetchall():
            if {Path(value) for value in self._setting(name)} - allowed[name]:
                raise RuntimeError("Managed DuckDB has unexpected external access exceptions.")

    def _load_icu(self, duckdb_error: type[Exception]) -> str | None:
        # Some DuckDB versions try to write to the extension directory on INSTALL with bundled ICU.
        try:
            self._conn.execute("load icu")
        except duckdb_error as initial_error:
            stage = "installation"
            try:
                self._conn.execute("install icu")
                stage = "load after installation"
                self._conn.execute("load icu")
            except duckdb_error as retry_error:
                return (
                    f"Initial ICU load failed ({initial_error}). "
                    f"ICU {stage} failed ({retry_error})."
                )
        return None

    @contextmanager
    def comparison(self, peer: Connector) -> Generator[None, None, None]:
        if self is not peer and isinstance(peer, DuckDBConnector) and self._conn is peer._conn:
            raise ValueError(
                "Use one DuckDBConnector for both sides of the same DuckDB connection."
            )
        if not self._managed:
            yield
            return
        if not self._comparison_lock.acquire(blocking=False):
            raise RuntimeError("The managed DuckDB connection is already in use for a diff.")
        try:
            if self._closed or self._unusable:
                raise RuntimeError("The managed DuckDB connection is unusable.")
            if not self._snapshot:
                yield
                return
            try:
                self._conn.execute("BEGIN TRANSACTION")
            except Exception as error:
                raise RuntimeError(
                    "Could not begin the managed DuckDB snapshot. "
                    "Finish any existing transaction on the connection before comparing."
                ) from error
            try:
                yield
            except BaseException as error:
                try:
                    self._rollback_snapshot()
                except BaseException as cleanup:
                    error.add_note(
                        f"DuckDB snapshot rollback failed ({type(cleanup).__name__}). "
                        "The managed connection is unusable."
                    )
                raise
            else:
                self._rollback_snapshot()
        finally:
            self._comparison_lock.release()

    def _rollback_snapshot(self) -> None:
        try:
            self._conn.execute("ROLLBACK")
        except BaseException as error:
            log_event(log, ERROR, Event.DUCKDB_ROLLBACK_FAILED)
            self._close_after_failure(error)
            raise

    def _close_after_failure(self, error: BaseException) -> None:
        self._unusable = True
        try:
            self._close_owned()
        except BaseException:
            if redacting():
                log_event(log, WARNING, Event.DUCKDB_CLOSE_FAILED)
            error.add_note("Closing the managed DuckDB connection also failed.")

    def execute(self, sql: str) -> Sequence[Sequence[Any]]:
        if self._closed or self._unusable:
            raise RuntimeError("The managed DuckDB connection is unusable.")
        result: Sequence[Sequence[Any]] = self._conn.execute(sql).fetchall()
        return result

    def cancel(self) -> None:
        """Stop the query running on this connection, from another thread."""
        self._conn.interrupt()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.close()
        except BaseException as close_error:
            if exc is None:
                raise
            exc.add_note(
                f"Closing the DuckDB connection also failed "
                f"({type(close_error).__name__}: {close_error})."
            )

    def close(self) -> None:
        if not self._managed:
            return
        if not self._comparison_lock.acquire(blocking=False):
            raise RuntimeError("Cannot close a managed DuckDB connection during a diff.")
        try:
            self._close_owned()
        finally:
            self._comparison_lock.release()

    def _close_owned(self) -> None:
        if not self._closed:
            self._conn.close()
            self._closed = True
        if self._temp_directory is not None and _remove_spill(self._temp_directory):
            self._temp_directory = None
            self._finalizer.detach()
