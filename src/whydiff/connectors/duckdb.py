from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from whydiff.dialects.duckdb import DuckDBDialect
from whydiff.log import get_logger

log = get_logger("connect")


class DuckDBConnector:
    """A DuckDB database file, opened read-only (or an in-memory database)."""

    def __init__(self, path: str = ":memory:", *, connection: Any = None) -> None:
        self.dialect = DuckDBDialect()
        if connection is not None:
            self._conn = connection
            return
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("DuckDB support needs duckdb: pip install 'whydiff[duckdb]'") from exc
        read_only = path != ":memory:"
        self._conn = duckdb.connect(path, read_only=read_only)
        try:
            self._set_up(duckdb.Error)
        except BaseException:
            self._conn.close()
            raise

    def _set_up(self, duckdb_error: type[Exception]) -> None:
        # Time zone functions live in the icu extension, which DuckDB normally
        # loads on first use. Turning off external access below also stops that,
        # so icu is loaded first. Install is a no-op once the extension is there.
        try:
            self._conn.execute("install icu")
            self._conn.execute("load icu")
        except duckdb_error as exc:
            # a timestamptz column then fails with this reason instead of a missing function
            self.dialect.icu_error = str(exc)
            log.warning(
                "could not load the DuckDB icu extension (%s); columns with a time zone "
                "cannot be compared",
                exc,
            )
        else:
            # timestamptz is converted to UTC explicitly, but a type compared as
            # plain text (timetz, say) would print in the local zone
            self._conn.execute("set TimeZone = 'UTC'")
        # A filter is an expression, and DuckDB expressions can read any file or
        # URL (read_text('/etc/passwd'), read_csv('https://...')). Diffs read
        # only the database itself, so that is turned off, and the configuration
        # is locked so a query cannot turn it back on. Parquet and CSV sources
        # will need a narrower rule.
        self._conn.execute("set enable_external_access = false")
        self._conn.execute("set lock_configuration = true")

    def execute(self, sql: str) -> Sequence[Sequence[Any]]:
        result: Sequence[Sequence[Any]] = self._conn.execute(sql).fetchall()
        return result

    def cancel(self) -> None:
        """Stop the query running on this connection, from another thread."""
        self._conn.interrupt()

    def close(self) -> None:
        self._conn.close()
