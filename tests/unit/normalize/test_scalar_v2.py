from uuid import UUID

import pytest

from whydiff.normalize.reference_v2.scalar import (
    canonical_binary,
    canonical_enum_label,
    canonical_uuid,
)


def test_scalar_tokens() -> None:
    assert canonical_uuid(UUID("00112233445566778899AABBCCDDEEFF")) == (
        b"00112233-4455-6677-8899-aabbccddeeff"
    )
    assert canonical_binary(b"\x00\xff\x0f") == b"00ff0f"
    assert canonical_binary(b"") == b""
    assert canonical_enum_label("") == b""
    assert canonical_enum_label(" É\0 ") == b" \xc3\x89\0 "
    assert canonical_uuid(None) is canonical_binary(None) is canonical_enum_label(None) is None


def test_invalid_enum_unicode_is_rejected() -> None:
    with pytest.raises(UnicodeEncodeError):
        canonical_enum_label("\ud800")
