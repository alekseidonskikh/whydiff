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
import sys
from copy import copy
from typing import TextIO

from whydiff.constants import LOGGER_NAME, SQL_LOG_LIMIT
from whydiff.security.redact import redact as redact
from whydiff.security.redact import redact_error, redact_report_filter


def get_logger(name: str | None = None) -> logging.Logger:
    """The package logger, or a child of it (``whydiff.<name>``)."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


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
        # Leave other handlers' records alone and mask text before adding the
        # formatter's metadata or assembling the traceback with the message.
        record = copy(record)
        message = record.getMessage()
        # Callers that set credentials_redacted must redact every argument and
        # any dynamic text in the message template before logging progress.
        if record.levelno >= logging.ERROR or record.exc_info or record.exc_text:
            record.msg = redact_error(message)
        elif not getattr(record, "credentials_redacted", False):
            record.msg = redact(message)
        else:
            record.msg = message
        record.args = ()
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_error(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_error(record.stack_info)
        return printable(super().format(record))


def shorten_sql(sql: str, limit: int = SQL_LOG_LIMIT) -> str:
    sql = " ".join((redact_report_filter(redact(sql)) or "").split())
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
