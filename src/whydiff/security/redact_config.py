"""Patterns and invocation context for credential redaction."""

import re
from contextvars import ContextVar
from typing import NamedTuple

MASK = "***"
PASSWORD_KEYS = {"password", "sslpassword", "pgpassword"}
POSTGRES_SCHEMES = {"postgresql", "postgres", "greenplum"}
MIN_UNLABELLED_SECRET_LENGTH = 8
URI = re.compile(r"[a-z][a-z0-9+.-]*://\S*", re.I)
USERINFO = re.compile(r"(?P<scheme>[a-z][a-z0-9+.-]*)://[^:/?@\s]*:", re.I)
QUERY_FIELD = re.compile(r"[?&](?P<key>[^?&=\s]+)=")
DSN_FIELD = re.compile(r"\b(?:ssl|pg)?password\s*=\s*", re.I)
DSN_ESCAPE = re.compile(r"\\([\s\S])")
SQL_FILTER_QUOTED = re.compile(
    r"(?<![\w$])[Ee]'(?:\\.|''|[^'\\])*'"
    r"|'(?:''|[^'])*'"
    r'|"(?:[^"]|"")*"',
    re.DOTALL,
)


class KnownCredentials(NamedTuple):
    values: frozenset[str] = frozenset()
    unlabelled_values: frozenset[str] = frozenset()


KNOWN: ContextVar[KnownCredentials | None] = ContextVar("whydiff_credentials", default=None)
