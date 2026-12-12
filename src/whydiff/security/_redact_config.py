"""Patterns and invocation context for credential redaction."""

import re
from contextvars import ContextVar

_MASK = "***"
_PASSWORD_KEYS = {"password", "sslpassword", "pgpassword"}
_URI = re.compile(r"[a-z][a-z0-9+.-]*://\S*", re.I)
_USERINFO = re.compile(r"[a-z][a-z0-9+.-]*://[^:/?@\s]*:", re.I)
_QUERY_FIELD = re.compile(r"[?&](?P<key>[^?&=\s]+)=")
_DSN_FIELD = re.compile(r"\b(?:ssl|pg)?password\s*=\s*", re.I)
_DSN_ESCAPE = re.compile(r"\\([\s\S])")
_KNOWN: ContextVar[frozenset[str] | None] = ContextVar("whydiff_credentials", default=None)
