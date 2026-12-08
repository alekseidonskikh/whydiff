"""Logging for whydiff.

The library only creates loggers under ``whydiff`` and never configures
handlers: an application that uses whydiff decides where logs go. The CLI
calls :func:`configure_logging`.

Levels:

* INFO  - one line per stage: connections, schema, counts, each pass, result.
* DEBUG - every SQL query with its side, duration and number of rows.

Logs go to stderr, so stdout stays clean for the report and ``--json``.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import TextIO
from urllib.parse import unquote

from whydiff.constants import LOGGER_NAME, SQL_LOG_LIMIT

# The password runs to the last @ of the URI: an unescaped @ in the password is
# an error, but the message that reports it should not show the rest of it.
_URI_PASSWORD = re.compile(
    r"(?P<head>[a-z][a-z0-9+.-]*://[^:/@\s]*:)\S*(?P<tail>@)(?=[^@\s]*(?:\s|$))", re.I
)
# libpq allows escaped quotes, backslashes and spaces in DSN values. An
# unterminated quoted value is hidden to the end of the message.
_DSN_PASSWORD = re.compile(
    r"(?P<head>\b(?:ssl)?password\s*=\s*)"
    r"(?:'(?:\\[\s\S]|[^'\\])*(?:'|\\?\Z)|(?:\\[\s\S]|[^\s\\])+\\?)",
    re.I,
)
_URI_PARAMETER = re.compile(r"(?P<head>[?&](?P<key>[^?&=\s]+)=)[^&\s]*")


def _redact_uri_parameter(match: re.Match[str]) -> str:
    if unquote(match["key"]).lower() in ("password", "sslpassword"):
        return match["head"] + "***"
    return match[0]


def get_logger(name: str | None = None) -> logging.Logger:
    """The package logger, or a child of it (``whydiff.<name>``)."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def redact(text: str) -> str:
    """Hide passwords in connection URIs and ``password=...`` DSN parts."""
    text = _URI_PASSWORD.sub(r"\g<head>***\g<tail>", text)
    text = _DSN_PASSWORD.sub(r"\g<head>***", text)
    return _URI_PARAMETER.sub(_redact_uri_parameter, text)


def printable(text: str) -> str:
    """Escape characters that a terminal would act on instead of showing.

    Names and messages can come from the database, and an escape sequence in a
    column name should not recolor or rewrite the terminal. Values in reports
    are already quoted with repr(), which escapes the same characters.
    """
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text)


class _SafeFormatter(logging.Formatter):
    """Hides passwords and escapes control characters in the whole record, traceback included."""

    def format(self, record: logging.LogRecord) -> str:
        return printable(redact(super().format(record)))


def shorten_sql(sql: str, limit: int = SQL_LOG_LIMIT) -> str:
    sql = " ".join(sql.split())
    if len(sql) <= limit:
        return sql
    return f"{sql[:limit]} ... [{len(sql) - limit:,} more characters]"


def configure_logging(verbosity: int = 0, *, stream: TextIO | None = None) -> None:
    """Send whydiff logs to stderr: -1 = errors only, 0 = warnings, 1 = INFO, 2+ = DEBUG."""
    level = (
        logging.ERROR
        if verbosity < 0
        else logging.WARNING
        if verbosity == 0
        else logging.INFO
        if verbosity == 1
        else logging.DEBUG
    )
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(
        _SafeFormatter("%(asctime)s.%(msecs)03d %(levelname)-5s %(message)s", "%H:%M:%S")
    )
    logger = get_logger()
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
