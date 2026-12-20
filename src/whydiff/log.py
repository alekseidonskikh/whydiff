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
from collections.abc import Generator
from contextlib import contextmanager
from copy import copy
from typing import ClassVar, TextIO

from whydiff.constants import LOGGER_NAME, SQL_LOG_LIMIT
from whydiff.log_events import Event
from whydiff.security.output import metadata, redacting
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


def log_event(logger: logging.Logger, level: int, event: Event, *fields: object) -> None:
    if not logger.isEnabledFor(level):
        return
    if redacting():
        logger.log(level, "", extra={"whydiff_event": (event, fields)})
    else:
        logger.log(level, event.value[0].format(*fields))


class _SafeStreamHandler(logging.StreamHandler[TextIO]):
    def handleError(self, record: logging.LogRecord) -> None:
        # The default diagnostic can expose the record and active exception chain on stderr.
        pass


class _RedactedHandler(_SafeStreamHandler):
    _LEVELS: ClassVar[dict[int, str]] = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        logging.WARNING: "WARNING",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRITICAL",
    }

    def emit(self, record: logging.LogRecord) -> None:
        payload = getattr(record, "whydiff_event", None)
        if type(payload) is not tuple or len(payload) != 2:
            return
        event, fields = payload
        if not isinstance(event, Event) or type(fields) is not tuple:
            return
        template, *schema = event.value
        if len(schema) != len(fields):
            return
        safe: list[object] = []
        for field, rule in zip(fields, schema, strict=True):
            if isinstance(rule, frozenset):
                if type(field) is not str or field not in rule:
                    return
            elif type(field) is not rule:
                return
            elif type(field) is str:
                field = metadata(field)
            safe.append(field)
        clean = copy(record)
        clean.levelname = self._LEVELS.get(clean.levelno, "LOG")
        clean.msg = template.format(*safe)
        clean.args = ()
        clean.exc_info = clean.exc_text = clean.stack_info = None
        super().emit(clean)


@contextmanager
def scoped_redacted_logging() -> Generator[None]:
    logger = get_logger()
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    try:
        configure_logging()
        yield
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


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
    value_free = redacting()
    handler = (
        _RedactedHandler(stream or sys.stderr)
        if value_free
        else _SafeStreamHandler(stream or sys.stderr)
    )
    formatter = logging.Formatter if value_free else _SafeFormatter
    handler.setFormatter(
        formatter("%(asctime)s.%(msecs)03d %(levelname)-5s %(message)s", "%H:%M:%S")
    )
    logger = get_logger()
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
