"""Invocation-scoped output policy for the value-free CLI."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from whydiff.security.redact import redact, redact_error
from whydiff.security.redact_config import KNOWN

_OUTPUT_REDACTED = ContextVar("whydiff_output_redacted", default=False)
HIDDEN = "[redacted]"
BACKENDS = frozenset({"postgres", "duckdb"})
DIAGNOSIS_MESSAGES = {
    "empty_vs_null": "Empty string and NULL differ",
    "set_to_null": "Values replaced with NULL",
    "filled_from_null": "NULL replaced with values",
    "timezone": "Likely time zone mismatch",
    "time_shift": "Consistent time shift",
    "time_precision": "Time precision differs",
    "date_shift": "Consistent date shift",
    "rounding": "Likely rounding or truncation",
    "scale": "Likely scale change",
    "sign": "Sign flipped",
    "offset": "Consistent numeric offset",
    "float_noise": "Small floating-point differences",
    "whitespace": "Whitespace differs",
    "case": "Letter case differs",
    "truncation": "Likely text truncation",
    "inverted": "Boolean values inverted",
    "swapped": "Likely swapped columns",
    "range": "Differences cover a contiguous range",
    "concentrated": "Differences concentrate on a value",
    "duplicate_keys": "Repeated keys",
    "duplicate_rows": "Extra copies of matched or paired rows",
}
DIAGNOSIS_SCOPES = frozenset(
    {
        "changed", "removed", "added", "source duplicate keys", "target duplicate keys",
        "source extra copies", "target extra copies",
    }
)  # fmt: skip


@contextmanager
def value_free_output() -> Generator[None]:
    token = _OUTPUT_REDACTED.set(True)
    try:
        yield
    finally:
        _OUTPUT_REDACTED.reset(token)


def redacting() -> bool:
    return _OUTPUT_REDACTED.get()


def metadata(text: str, *, strict: bool = False) -> str:
    """Apply C1 masking and hide exact credential matches of any length."""
    known = KNOWN.get()
    if known is not None and text in known.values:
        return HIDDEN
    safe = redact_error(text) if strict else redact(text)
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in safe)
