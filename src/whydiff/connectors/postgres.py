from __future__ import annotations

from collections.abc import Sequence
from logging import INFO, WARNING
from typing import TYPE_CHECKING, Any

from whydiff.dialects.postgres import ICU_LOWER, PostgresDialect
from whydiff.log import get_logger, log_event
from whydiff.log_events import Event
from whydiff.security.output import redacting
from whydiff.security.redact import redaction_active, remember_credentials
from whydiff.security.transport import PostgresDriverUnavailableError, postgres_conninfo

if TYPE_CHECKING:
    from psycopg.pq.abc import PGconn

log = get_logger("connect")


def _remember_libpq_credentials(pgconn: PGconn | None) -> None:
    if pgconn is None or not redaction_active():
        return
    # libpq has already resolved service files and passfiles. Use only what
    # it reports, including the saved handle of a failed attempt if available.
    values = [pgconn.password]
    values.extend(
        option.val for option in pgconn.info if option.keyword == b"sslpassword" and option.val
    )
    remember_credentials(*(value.decode(errors="replace") for value in values))


def _log_transport_opt_in(pgconn: PGconn, host: str) -> None:
    if pgconn.ssl_in_use:
        # libpq resolves sslmode from explicit options, service files and the environment.
        sslmode = next((opt.val for opt in pgconn.info if opt.keyword == b"sslmode"), None)
        if redacting():
            if sslmode == b"verify-full":
                log_event(log, INFO, Event.TLS_VERIFIED)
            else:
                log_event(log, WARNING, Event.TLS_UNVERIFIED)
        elif sslmode == b"verify-full":
            log.info(
                "PostgreSQL transport opt-in for %r. TLS is in use with sslmode=verify-full.", host
            )
        else:
            log.warning(
                "PostgreSQL transport opt-in for %r. TLS is in use with sslmode=%s. "
                "Full server identity verification requires sslmode=verify-full.",
                host,
                sslmode.decode("ascii", errors="replace") if sslmode else "unknown",
            )
        return
    gss_mode = next((opt.val for opt in pgconn.info if opt.keyword == b"gssencmode"), None)
    # psycopg exposes TLS status, but it does not report whether GSSAPI
    # transport encryption actually negotiated a session.
    status = (
        "the connection is not encrypted"
        if gss_mode in (None, b"disable")
        else "TLS is not in use and the connection may be unencrypted"
    )
    if redacting():
        event = (
            Event.TRANSPORT_UNENCRYPTED
            if gss_mode in (None, b"disable")
            else Event.TRANSPORT_UNCERTAIN
        )
        log_event(log, WARNING, event)
    else:
        log.warning("PostgreSQL transport opt-in for %r. %s.", host, status)


# Settings that change how Postgres prints values. The canonical forms avoid
# relying on them, but OTHER columns are compared as plain ::text, so a user's
# TimeZone or IntervalStyle must not leak into the hashes.
#
# standard_conforming_strings is about reading, not printing: with it off (the
# default before 9.1, so in Greenplum 5) a backslash escapes a quote inside
# '...'. Dialect.literal only doubles quotes, so a table name like x\' would end
# the string early, and the regex patterns in decimal_sql would change meaning.
SESSION_SETTINGS = (
    ("standard_conforming_strings", "on"),
    ("TimeZone", "UTC"),
    ("DateStyle", "ISO, YMD"),
    ("IntervalStyle", "postgres"),
    ("bytea_output", "hex"),
    ("lc_numeric", "C"),
)

# From Postgres 12 any positive value prints the shortest text that reads back
# as the same float. Older servers (Greenplum 6 is 9.4) print 17 digits at 3.
SHORTEST_FLOAT_VERSION = 120000


class PostgresConnector:
    """Postgres and Greenplum through psycopg 3, read-only.

    With ``snapshot`` (the default) every query of the diff runs in one
    REPEATABLE READ READ ONLY transaction, so counts, checksums and the rows
    fetched later all see the same data even if the table changes meanwhile.
    The transaction stays open until ``close``; on a busy primary that holds
    back vacuum for the duration of the diff, which is what ``snapshot=False``
    is for. Without the snapshot each query runs in its own READ ONLY
    transaction, committed right after it.

    TCP connections require verified TLS by default. Set
    ``allow_insecure_transport=True`` to use the transport options resolved
    by libpq.
    """

    def __init__(
        self,
        dsn: str,
        *,
        statement_timeout: float | None = None,
        snapshot: bool = True,
        allow_insecure_transport: bool = False,
    ) -> None:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise PostgresDriverUnavailableError(
                "Postgres support needs psycopg: pip install 'whydiff[postgres]'"
            ) from exc
        self.dialect = PostgresDialect()
        dsn = postgres_conninfo(dsn, allow_insecure_transport=allow_insecure_transport)
        # Never autocommit: READ ONLY is then a property of every transaction,
        # which a filter cannot undo. A session default could be, since
        # set_config() is an expression; a later query would then be writable.
        try:
            self._conn = psycopg.connect(dsn, autocommit=False)
        except psycopg.Error as exc:
            _remember_libpq_credentials(exc.pgconn)
            raise
        self._snapshot = snapshot
        try:
            _remember_libpq_credentials(self._conn.pgconn)
            if allow_insecure_transport:
                _log_transport_opt_in(self._conn.pgconn, self._conn.info.host)
            self._conn.read_only = True
            if snapshot:
                self._conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            self._set_up(statement_timeout)
        except BaseException:
            try:
                self._conn.close()
            except BaseException:
                if redacting():
                    log_event(log, WARNING, Event.POSTGRES_SETUP_CLOSE_FAILED)
                raise
            raise

    def _run(self, sql: str) -> Sequence[Sequence[Any]]:
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql.encode(self._conn.info.encoding))
                rows: Sequence[Sequence[Any]] = cur.fetchall() if cur.description else []
        except BaseException:
            if not self._snapshot:
                try:
                    self._conn.rollback()
                except BaseException:
                    if redacting():
                        log_event(log, WARNING, Event.POSTGRES_ROLLBACK_FAILED)
                    raise
            raise
        if not self._snapshot:
            self._conn.commit()
        return rows

    def _set_up(self, statement_timeout: float | None) -> None:
        # Every transaction is READ ONLY already; the session default also covers
        # anything run on this connection outside whydiff. Neither stops a filter
        # from reading other tables, so for untrusted input connect with a role
        # that can read only the tables being compared.
        self._run("set default_transaction_read_only = on")
        for name, value in SESSION_SETTINGS:
            self._run(f"set {name} = '{value}'")
        version = self._conn.info.server_version
        if version >= SHORTEST_FLOAT_VERSION:
            self._run("set extra_float_digits = 1")
        else:
            self._run("set extra_float_digits = 3")
            log_event(log, WARNING, Event.LEGACY_FLOATS, version)
        if statement_timeout is not None:
            self._run(f"set statement_timeout = {max(1, round(statement_timeout * 1000))}")

        encoding = str(self._run("show server_encoding")[0][0])
        if encoding.upper() == "SQL_ASCII":
            log_event(log, WARNING, Event.SQL_ASCII)

        # Under the C locale lower() changes ASCII letters only. Python and DuckDB
        # lowercase all of Unicode, so --ignore-case would disagree on 'Я'. The
        # check spells the letters with chr() to keep the query itself ASCII, and
        # only makes sense in UTF8 databases.
        cyrillic = "lower(chr(1046) || chr(1071)) = chr(1078) || chr(1103)"
        if encoding.upper() == "UTF8" and not self._run(f"select {cyrillic}")[0][0]:
            icu = self._run("select count(*) from pg_collation where collname = 'und-x-icu'")
            self.dialect.lower_template = ICU_LOWER if icu[0][0] else None

    def execute(self, sql: str) -> Sequence[Sequence[Any]]:
        # psycopg only takes literal strings, bytes or psycopg.sql objects as queries,
        # to steer code away from SQL built with f-strings. Our queries are built
        # by the dialect, with identifiers quoted and literals escaped, so they
        # are passed as bytes in the connection's encoding.
        return self._run(sql)

    def cancel(self) -> None:
        """Stop the query running on this connection, from another thread."""
        self._conn.cancel()

    def close(self) -> None:
        # an open snapshot transaction is rolled back: nothing was written anyway
        self._conn.close()
