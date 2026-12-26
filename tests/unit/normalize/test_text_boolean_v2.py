from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from whydiff.normalize.reference_v2.boolean import canonical_boolean
from whydiff.normalize.reference_v2.text import canonical_text

_SCALARS = st.characters(codec="utf-8")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("", b""), ("\x02NULL\x02", b"\x02NULL\x02"), ("\x00", b"\x00")],
)
def test_text_keeps_null_empty_literal_marker_and_nul_distinct(
    value: str | None, expected: bytes | None
) -> None:
    assert canonical_text(value) == expected


def test_text_uses_utf8_without_unicode_normalization() -> None:
    assert canonical_text("é😀") == b"\xc3\xa9\xf0\x9f\x98\x80"
    assert canonical_text("e\u0301") == b"e\xcc\x81"
    with pytest.raises(UnicodeEncodeError):
        canonical_text("\ud800")


def test_text_rule_order_and_space_set() -> None:
    assert canonical_text(" a  ", fixed_width=True) == b" a"
    assert canonical_text(" a  ") == b" a  "
    assert canonical_text("   ", fixed_width=True) == b""
    value = " \tÉCOLE ΟΣ İSTANBUL ßẞ\u00a0\n "
    assert canonical_text(value, trim=True, ascii_lower=True) == (
        "\tÉcole ΟΣ İstanbul ßẞ\u00a0\n".encode()
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ΟΣ", "ος"),
        ("ΟΣ\u0301\u0391", "\u03bf\u03c3\u0301\u03b1"),
        ("ΟΣ\u0301", "ος\u0301"),
        ("Σ", "\u03c3"),
        ("İ", "i\u0307"),
        ("ßẞ", "ßß"),
    ],
)
def test_unicode_lower_reference(value: str, expected: str) -> None:
    assert canonical_text(f" {value} ", trim=True, unicode_lower=True) == expected.encode()


def test_case_modes_are_exclusive_even_for_null() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        canonical_text(None, ascii_lower=True, unicode_lower=True)


@given(st.text(alphabet=_SCALARS), st.text(alphabet=_SCALARS))
def test_strict_text_is_injective(left: str, right: str) -> None:
    left_bytes = canonical_text(left)
    assert left_bytes is not None and left_bytes.decode("utf-8") == left
    assert (left_bytes == canonical_text(right)) == (left == right)


@given(st.text(alphabet=_SCALARS), st.booleans(), st.booleans())
def test_ascii_text_matches_codepoint_oracle_and_is_idempotent(
    text: str, trim: bool, fixed_width: bool
) -> None:
    start = len(text) - len(text.lstrip(" ")) if trim else 0
    end = len(text.rstrip(" ")) if trim or fixed_width else len(text)
    expected = "".join(
        chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in text[start:end]
    )
    data = canonical_text(text, trim=trim, fixed_width=fixed_width, ascii_lower=True)
    assert data == expected.encode()
    assert canonical_text(expected, trim=trim, fixed_width=fixed_width, ascii_lower=True) == data


@pytest.mark.parametrize(("value", "expected"), [(None, None), (False, b"0"), (True, b"1")])
def test_boolean(value: bool | None, expected: bytes | None) -> None:
    assert canonical_boolean(value) == expected
