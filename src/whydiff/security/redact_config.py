"""Patterns and invocation context for credential redaction."""

import re
from contextvars import ContextVar

MASK = "***"
PASSWORD_KEYS = {"password", "sslpassword", "pgpassword"}
URI = re.compile(r"[a-z][a-z0-9+.-]*://\S*", re.I)
USERINFO = re.compile(r"(?P<scheme>[a-z][a-z0-9+.-]*)://[^:/?@\s]*:", re.I)
QUERY_FIELD = re.compile(r"[?&](?P<key>[^?&=\s]+)=")
DSN_FIELD = re.compile(r"\b(?:ssl|pg)?password\s*=\s*", re.I)
DSN_ESCAPE = re.compile(r"\\([\s\S])")
KNOWN: ContextVar[frozenset[str] | None] = ContextVar("whydiff_credentials", default=None)
