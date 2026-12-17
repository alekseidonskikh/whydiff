"""Prepare PostgreSQL connection options before libpq opens a connection."""

from __future__ import annotations

from whydiff.log import get_logger
from whydiff.security.redact import remember_credentials

log = get_logger("connect")


class PostgresConnectionInputError(ValueError):
    """A PostgreSQL input error whose message is safe to show in the CLI."""


class PostgresDriverUnavailableError(ImportError):
    """The optional PostgreSQL driver could not be imported."""


def postgres_conninfo(dsn: str, *, allow_insecure_transport: bool) -> str:
    from psycopg import ProgrammingError, pq
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    try:
        options = conninfo_to_dict(dsn)
        if dsn.startswith(("postgresql://", "postgres://")):
            # libpq can parse a fragment of an unescaped URI password as a port.
            for port in str(options.get("port", "")).split(","):
                digits = port.strip().removeprefix("+")
                if port and not (
                    digits.isascii() and digits.isdecimal() and 0 < int(digits) <= 65535
                ):
                    raise ValueError("invalid PostgreSQL port")
    except Exception:
        # Parser errors can quote the URI or a fragment of it.
        raise PostgresConnectionInputError("Check the connection URI or DSN.") from None

    remember_credentials(str(options.get("password", "")), str(options.get("sslpassword", "")))
    # Keep the existing session name unless the input supplies its own.
    options.setdefault("application_name", "whydiff")
    if allow_insecure_transport:
        log.warning("PostgreSQL strict transport policy bypassed by explicit opt-in")
        return make_conninfo("", **options)

    if options.get("sslmode", "verify-full") != "verify-full":
        raise PostgresConnectionInputError(
            "Strict PostgreSQL transport requires sslmode=verify-full. Remove the conflicting "
            "setting or explicitly allow insecure transport."
        )
    if options.get("gssencmode", "disable") != "disable":
        raise PostgresConnectionInputError(
            "Strict PostgreSQL transport requires gssencmode=disable. Remove the conflicting "
            "setting or explicitly allow insecure transport."
        )
    if pq.version() < 120000:
        raise PostgresConnectionInputError(
            "Strict PostgreSQL transport requires libpq 12 or later."
        )

    # libpq parses legacy SSL aliases into sslmode. Rebuilding with one explicit
    # value for each mode also takes precedence over service and environment defaults.
    # libpq ignores these modes for Unix sockets and applies them to every TCP attempt.
    options.update(sslmode="verify-full", gssencmode="disable")
    try:
        return make_conninfo("", **options)
    except ProgrammingError:
        raise PostgresConnectionInputError(
            "The loaded libpq cannot set the required PostgreSQL transport options."
        ) from None
