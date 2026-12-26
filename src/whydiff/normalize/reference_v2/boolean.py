"""Independent Python canonicalization for booleans."""

from __future__ import annotations


def canonical_boolean(value: bool | None) -> bytes | None:
    """Return one ASCII digit for a native boolean and preserve SQL NULL."""
    if value is None:
        return None
    if type(value) is not bool:
        raise TypeError("Expected a native boolean")
    return b"1" if value else b"0"
