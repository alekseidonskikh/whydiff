"""Connect to a database from a URI.

* ``postgresql://user@host:5432/db`` (also ``postgres://``, ``greenplum://``)
* ``duckdb:///path/to/file.duckdb`` or ``duckdb://`` for an in-memory database
"""

from __future__ import annotations

from logging import INFO

from whydiff.connectors.base import Connector, get_columns, resolve_table, run_query
from whydiff.log import get_logger, log_event, redact
from whydiff.log_events import Event
from whydiff.security.output import redacting
from whydiff.security.redact import redact_connection_uri

log = get_logger("connect")

SUPPORTED_SCHEMES = ("postgresql", "postgres", "greenplum", "duckdb")


def connect(
    uri: str,
    *,
    statement_timeout: float | None = None,
    snapshot: bool = True,
    allow_insecure_transport: bool = False,
) -> Connector:
    """Open a managed connection to a database URI.

    Managed connections are read-only except for private in-memory DuckDB.
    ``snapshot`` controls the snapshot for connections opened here. To borrow
    an existing DuckDB connection with a caller-owned transaction, use
    ``DuckDBConnector(connection=..., trusted_connection=True)``.
    ``statement_timeout`` (seconds) and ``allow_insecure_transport`` apply to
    Postgres and Greenplum.
    """
    scheme, sep, rest = uri.partition("://")
    if not sep:
        raise ValueError(
            f"Expected a URI like postgresql://... or duckdb:///file, got {redact(uri)!r}"
        )
    scheme = scheme.lower()
    conn: Connector
    if scheme in ("postgresql", "postgres", "greenplum"):
        from whydiff.connectors.postgres import PostgresConnector

        conn = PostgresConnector(
            "postgresql://" + rest,
            statement_timeout=statement_timeout,
            snapshot=snapshot,
            allow_insecure_transport=allow_insecure_transport,
        )
    elif scheme == "duckdb":
        from whydiff.connectors.duckdb import DuckDBConnector

        conn = DuckDBConnector(rest or ":memory:", snapshot=snapshot)
    else:
        supported = ", ".join(f"{s}://" for s in SUPPORTED_SCHEMES)
        raise ValueError(f"Unsupported database scheme {scheme!r}; supported: {supported}")
    if redacting():
        log_event(log, INFO, Event.CONNECTED, str(conn.dialect.name))
    else:
        log.info(
            "connected to %s (%s)",
            redact_connection_uri(uri),
            redact(str(conn.dialect.name), public_value=True),
            extra={"credentials_redacted": True},
        )
    return conn


__all__ = [
    "SUPPORTED_SCHEMES",
    "Connector",
    "connect",
    "get_columns",
    "resolve_table",
    "run_query",
]
