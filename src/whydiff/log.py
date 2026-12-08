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
# unterminated quoted value is hidden to the end of the message. Also accept
# double quotes used in shell assignments of PGPASSWORD.
_DSN_PASSWORD = re.compile(
    r"(?P<head>\b(?:ssl|pg)?password\s*=\s*)"
    r"(?:'(?:\\[\s\S]|[^'\\])*(?:'(?:\\[\s\S]|[^\s\\])*\\?|\\?\Z)|"
    r'"(?:\\[\s\S]|[^"\\])*(?:"(?:\\[\s\S]|[^\s\\])*\\?|\\?\Z)|'
    r"(?:\\[\s\S]|[^\s\\])+\\?)",
    re.I,
)
_URI = re.compile(r"[a-z][a-z0-9+.-]*://\S+", re.I)
_URI_PARAMETER = re.compile(r"(?P<head>[?&](?P<key>[^?&=\s]+)=)[^&\s]*")
_PASSWORD_KEYS = {"password", "sslpassword", "pgpassword"}


def _password_parameter(match: re.Match[str]) -> bool:
    return unquote(match["key"]).lower() in _PASSWORD_KEYS


def get_logger(name: str | None = None) -> logging.Logger:
    """The package logger, or a child of it (``whydiff.<name>``)."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def redact(text: str) -> str:
    """Hide passwords in connection URIs, DSN parts and PGPASSWORD assignments."""
    # Work on the original text so an overlapping URI/userinfo match cannot
    # expose part of a password already matched by another rule.
    spans = [(m.end("head"), m.start("tail")) for m in _URI_PASSWORD.finditer(text)]
    uri_parameters: dict[int, int] = {}
    for uri in _URI.finditer(text):
        for param in _URI_PARAMETER.finditer(uri[0]):
            if _password_parameter(param):
                offset = uri.start()
                uri_parameters[offset + param.start("key")] = uri.end()
                spans.append((offset + param.end("head"), offset + param.end()))
    # A URI parameter ends at &, but a libpq DSN value does not. Do not apply
    # the DSN rule to a URI parameter unless it extends outside the URI token.
    for match in _DSN_PASSWORD.finditer(text):
        if match.end() > uri_parameters.get(match.start(), -1):
            spans.append((match.end("head"), match.end()))
    # An error message may contain just the query string, not the whole URI.
    for param in _URI_PARAMETER.finditer(text):
        if _password_parameter(param):
            spans.append((param.end("head"), param.end()))

    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    for start, end in reversed(merged):
        text = text[:start] + "***" + text[end:]
    return text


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
