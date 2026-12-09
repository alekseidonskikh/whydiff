import pytest

from whydiff.model import TableRef


def test_table_ref() -> None:
    assert TableRef.parse("s.t") == TableRef("s", "t")
    assert TableRef.parse("t") == TableRef(None, "t")
    assert TableRef.parse(" s . t ") == TableRef("s", "t")
    for bad in ("a.b.c", "", "s.", ".t", " . "):
        with pytest.raises(ValueError):
            TableRef.parse(bad)
