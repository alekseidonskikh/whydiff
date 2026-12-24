"""Independent Python canonicalization for text."""

from __future__ import annotations

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def canonical_text(
    value: str | None,
    *,
    fixed_width: bool = False,
    trim: bool = False,
    ascii_lower: bool = False,
    unicode_lower: bool = False,
) -> bytes | None:
    """Return UTF-8 bytes after the native rule and explicitly requested rules."""
    if ascii_lower and unicode_lower:
        raise ValueError("ASCII and Unicode lowercase modes are mutually exclusive")
    if value is None:
        return None
    if fixed_width:
        value = value.rstrip(" ")
    if trim:
        value = value.strip(" ")
    if ascii_lower:
        value = value.translate(_ASCII_LOWER)
    if unicode_lower:
        value = value.lower()
    return value.encode("utf-8", errors="strict")
