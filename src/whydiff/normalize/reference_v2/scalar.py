"""Independent Python canonicalization for native UUIDs, bytes and enum labels."""

from __future__ import annotations

from uuid import UUID


def canonical_uuid(value: UUID | None) -> bytes | None:
    """Format all 128 bits as lowercase hexadecimal in 8-4-4-4-12 groups."""
    if value is None:
        return None
    if type(value) is not UUID:
        raise TypeError("Expected a native UUID")
    return str(value).encode("ascii")


def canonical_binary(value: bytes | None) -> bytes | None:
    """Encode each byte as two lowercase hexadecimal digits."""
    if value is None:
        return None
    if type(value) is not bytes:
        raise TypeError("Expected native bytes")
    return value.hex().encode("ascii")


def canonical_enum_label(value: str | None) -> bytes | None:
    """Preserve the exact label, including whitespace, case and empty strings."""
    if value is None:
        return None
    if type(value) is not str:
        raise TypeError("Expected a native enum label")
    return value.encode("utf-8", errors="strict")
