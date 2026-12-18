"""Mask connection credentials in text without resolving a connection."""

from __future__ import annotations

import re
from collections.abc import Collection, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import Context
from typing import NamedTuple
from urllib.parse import quote, unquote

from whydiff.security.redact_config import (
    DSN_ESCAPE,
    DSN_FIELD,
    KNOWN,
    MASK,
    MIN_UNLABELLED_SECRET_LENGTH,
    PASSWORD_KEYS,
    POSTGRES_SCHEMES,
    QUERY_FIELD,
    SQL_FILTER_QUOTED,
    URI,
    USERINFO,
    KnownCredentials,
)


class _Credential(NamedTuple):
    start: int
    end: int
    value: str


def _query_fields(text: str, start: int, end: int) -> Iterator[tuple[int, _Credential]]:
    for field in QUERY_FIELD.finditer(text, start, end):
        if unquote(field["key"]).lower() in PASSWORD_KEYS:
            separator = text.find("&", field.end(), end)
            stop = end if separator < 0 else separator
            yield (
                field.start("key"),
                _Credential(field.end(), stop, unquote(text[field.end() : stop])),
            )


def _uri_password(text: str, start: int, end: int) -> _Credential | None:
    scheme_end = text.index("://", start, end)
    authority = scheme_end + 3
    path = text.find("/", authority, end)
    if path >= 0:
        end = path
    if text[start:scheme_end].lower() in POSTGRES_SCHEMES:
        # libpq looks for @ before the path, allowing ? and, on older versions,
        # spaces in userinfo. The first colon before @ starts the password.
        first_at = text.find("@", authority, end)
        if first_at < 0:
            return None
        colon = text.find(":", authority, first_at)
        if colon < 0:
            return None
        password_start = colon + 1
        query_start = first_at + 1
    else:
        userinfo = USERINFO.match(text, start, end)
        if userinfo is None:
            return None
        password_start = query_start = userinfo.end()
    query = text.find("?", query_start, end)
    # A malformed password with an unescaped @ must not be masked in pieces.
    stop = text.rfind("@", password_start, end if query < 0 else query)
    if stop < 0:
        return None
    return _Credential(password_start, stop, unquote(text[password_start:stop]))


def _dsn_value(text: str, start: int) -> _Credential:
    end = start
    delimiter = text[start : start + 1]
    quoted = delimiter in ("'", '"')
    stop_quote = None
    if quoted:
        end += 1
    while end < len(text):
        char = text[end]
        if char == "\\":
            end = min(end + 2, len(text))
            continue
        if quoted and char == delimiter:
            quoted = False
            stop_quote = end
        elif not quoted and char.isspace():
            break
        end += 1
    # Keep both the original and the decoded form. A trailing fragment after
    # the closing quote is also masked because shell assignments allow it.
    value = text[start:end]
    if delimiter in ("'", '"'):
        value = (
            value[1:]
            if stop_quote is None
            else text[start + 1 : stop_quote] + text[stop_quote + 1 : end]
        )
    return _Credential(start, end, DSN_ESCAPE.sub(r"\1", value))


def _credentials(text: str) -> Iterator[_Credential]:
    query_ends: dict[int, int] = {}
    for uri in URI.finditer(text):
        end = uri.end()
        password = _uri_password(text, uri.start(), end)
        # A standalone PostgreSQL URI can contain whitespace in userinfo.
        # Keep the whitespace boundary for URI tokens in surrounding text.
        if password is None and uri.start() == 0 and end < len(text):
            candidate = _uri_password(text, 0, len(text))
            if (
                candidate is not None
                and candidate.end >= end
                and not any(char.isspace() for char in text[candidate.end :])
            ):
                password, end = candidate, len(text)
        if password is not None:
            yield password
        fragment = text.find("?", uri.start(), end)
        if fragment >= 0:
            for key, field in _query_fields(text, fragment, end):
                query_ends[key] = end
                yield field

    # Some driver errors quote only the URI's query parameters.
    for token in re.finditer(r"\S+", text):
        for key, field in _query_fields(text, token.start(), token.end()):
            if key not in query_ends:
                yield field

    scanned_until = 0
    for assignment in DSN_FIELD.finditer(text):
        if assignment.start() >= scanned_until:
            field = _dsn_value(text, assignment.end())
            # Ampersands delimit URI options but can belong to a DSN value.
            if field.end > query_ends.get(assignment.start(), -1):
                yield field
                scanned_until = field.end


def _argument_secrets(argument: str) -> Iterator[tuple[str, str]]:
    for field in _credentials(argument):
        yield field.value, argument[field.start : field.end]
    uri = URI.search(argument)
    if uri is None:
        return
    # An argv item has a known end even when an invalid URI contains spaces.
    if uri.end() != len(argument):
        password = _uri_password(argument, uri.start(), len(argument))
        if password is not None:
            yield password.value, argument[password.start : password.end]
        query = argument.find("?", uri.start())
        if query >= 0:
            for _, field in _query_fields(argument, query, len(argument)):
                yield field.value, argument[field.start : field.end]


def remember_credentials(*values: str) -> None:
    """Include values in the active scope, including common echoed forms."""
    _remember_credentials((value, value) for value in values)


def _remember_credentials(credentials: Iterable[tuple[str, str]]) -> None:
    known = KNOWN.get()
    if known is None:
        return
    values = set(known.values)
    unlabelled_values = set(known.unlabelled_values)
    for decoded, raw in credentials:
        variants: set[str] = set()
        for value in (decoded, raw):
            if not value or value == MASK:
                continue
            variants.update(
                (
                    value,
                    quote(value, safe="", errors="surrogatepass"),
                    repr(value)[1:-1],
                    value.replace("\\", "\\\\").replace("'", "\\'"),
                    value.replace("'", "''"),
                )
            )
        values.update(variants)
        if len(decoded) >= MIN_UNLABELLED_SECRET_LENGTH:
            unlabelled_values.update(variants)
    KNOWN.set(KnownCredentials(frozenset(values), frozenset(unlabelled_values)))


def redaction_active() -> bool:
    return KNOWN.get() is not None


def credential_context() -> Context:
    """Carry the invocation's credentials into one worker thread."""
    context = Context()
    context.run(KNOWN.set, KNOWN.get())
    return context


@contextmanager
def credential_scope(
    connections: Sequence[str], *, password: str = ""
) -> Generator[None, None, None]:
    """Keep known credentials for one invocation and discard them on exit."""
    token = KNOWN.set(KnownCredentials())
    try:
        _remember_credentials(
            (
                (password, password),
                *(secret for connection in connections for secret in _argument_secrets(connection)),
            )
        )
        yield
    finally:
        KNOWN.reset(token)


def redact(text: str, *, public_value: bool = False) -> str:
    """Mask explicit passwords and whole, sufficiently long credential tokens."""
    known = KNOWN.get()
    return _redact(
        text,
        known.unlabelled_values if known is not None else (),
        public=((0, len(text)),) if public_value else (),
    )


def redact_error(text: str) -> str:
    """Mask known credentials anywhere in an error or traceback."""
    known = KNOWN.get()
    return _redact(text, known.values if known is not None else (), whole_tokens=False)


def redact_connection_uri(uri: str) -> str:
    """Mask a successful connection URI while keeping its public fields readable."""
    known = KNOWN.get()
    if known is None:
        return _redact(uri, ())
    scheme, separator, rest = uri.partition("://")
    authority_start = len(scheme) + len(separator)
    public = {(0, len(scheme))}
    if scheme.lower() in POSTGRES_SCHEMES:
        authority = rest.partition("/")[0]
        userinfo, at, _ = authority.partition("@")
        host_start = 0
        if at:
            user = userinfo.partition(":")[0]
            public.add((authority_start, authority_start + len(user)))
            host_start = len(userinfo) + 1
        location = rest[host_start:].partition("?")[0]
        host, slash, database = location.partition("/")
        if slash:
            start = authority_start + host_start + len(host) + 1
            public.add((start, start + len(database)))
    return _redact(uri, known.unlabelled_values, public=public)


def redact_report_value(value: str | None) -> str | None:
    """Mask credentials in CLI report values while preserving ordinary data."""
    known = KNOWN.get()
    return value if value is None or known is None else _redact(value, known.unlabelled_values)


def redact_report_filter(value: str | None) -> str | None:
    """Mask known credentials in SQL string literals for CLI display."""
    known = KNOWN.get()
    if value is None or known is None or not known.values:
        return value

    def replace_literal(match: re.Match[str]) -> str:
        literal = match[0]
        if literal.startswith('"'):
            return literal  # Quoted identifiers can contain single quotes.
        start = 1 if literal.startswith("'") else 2
        body = _redact(literal[start:-1], known.values, structural=False)
        return f"{literal[:start]}{body}'"

    return SQL_FILTER_QUOTED.sub(replace_literal, value)


def _redact(
    text: str,
    values: Iterable[str],
    *,
    whole_tokens: bool = True,
    structural: bool = True,
    public: Collection[tuple[int, int]] = (),
) -> str:
    spans = [(field.start, field.end) for field in _credentials(text)] if structural else []
    for value in values:
        if not whole_tokens:
            start = text.find(value)
            while start >= 0:
                spans.append((start, start + len(value)))
                start = text.find(value, start + 1)
            continue
        spans.extend(
            match.span()
            for match in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text)
            if match.span() not in public
        )

    # Merge on the original text so partial matches cannot uncover a suffix.
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    parts: list[str] = []
    offset = 0
    for start, end in merged:
        parts.extend((text[offset:start], MASK))
        offset = end
    parts.append(text[offset:])
    return "".join(parts)
