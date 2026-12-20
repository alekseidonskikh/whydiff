import pytest

from tests.unit.diagnose.helpers import table
from whydiff.diagnose import Affected, diagnose
from whydiff.model import TypeFamily as F


def test_contiguous_key_range() -> None:
    rows = table(300)
    removed = [r for r in rows if 100 <= int(r[0] or 0) < 120]
    unchanged = [r for r in rows if r not in removed]
    found = diagnose(
        ["id", "ts", "status"],
        [F.INTEGER, F.TIMESTAMP, F.TEXT],
        1,
        Affected(changed=[], removed=removed, added=[], unchanged=unchanged),
    )
    assert [(d.kind, d.scope, d.column) for d in found] == [("range", "removed", "id")]
    assert "100 .. 119" in found[0].message


def test_concentrated_in_one_value() -> None:
    rows = table(300)
    removed = [r for r in rows if r[2] == "b"][::3]
    unchanged = [r for r in rows if r not in removed]
    found = diagnose(
        ["id", "ts", "status"],
        [F.INTEGER, F.TIMESTAMP, F.TEXT],
        1,
        Affected(changed=[], removed=removed, added=[], unchanged=unchanged),
    )
    concentrated = [d for d in found if d.kind == "concentrated"]
    assert [d.column for d in concentrated] == ["status"]
    assert "'b'" in concentrated[0].message


@pytest.mark.parametrize("n", [0, 1, 4])
def test_too_few_rows_for_concentration(n: int) -> None:
    rows = table(100)
    rows_affected = rows[:n]
    found = diagnose(
        ["id", "ts", "status"],
        [F.INTEGER, F.TIMESTAMP, F.TEXT],
        1,
        Affected(changed=[], removed=rows_affected, added=[], unchanged=rows[n:]),
    )
    assert found == []
