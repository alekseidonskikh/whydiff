from __future__ import annotations

import logging
import random
from unittest.mock import Mock

import pytest

from tests.unit.diagnose.helpers import NAMES, kinds, run, ts
from whydiff.diagnose import Affected, diagnose
from whydiff.model import TypeFamily as F


def test_unreadable_values_never_fail_the_diff() -> None:
    assert run(F.FLOAT, [("Infinity", "1.000000"), ("Infinity", "2.000000")]) == []
    assert run(F.DECIMAL, [("NaN", "1.00"), ("2.00", "NaN"), ("Infinity", "-Infinity")]) == []
    bad = [(f"{i}", "not a time", "s") for i in range(10)]
    rows = Affected(changed=[], removed=bad[::2], added=[], unchanged=bad[1::2])
    assert diagnose(NAMES, [F.INTEGER, F.TIMESTAMP, F.TEXT], 1, rows) == []


def test_null_patterns() -> None:
    assert kinds(run(F.TEXT, [("", None), (None, "")])) == ["empty_vs_null"]
    assert kinds(run(F.INTEGER, [("1", None), ("2", None)])) == ["set_to_null"]
    assert kinds(run(F.INTEGER, [(None, "1"), (None, "2")])) == ["filled_from_null"]


def test_inverted_boolean() -> None:
    assert kinds(run(F.BOOLEAN, [("1", "0"), ("0", "1"), ("1", "0")])) == ["inverted"]


def test_no_pattern_no_diagnosis() -> None:
    rng = random.Random(1)
    pairs = [(str(rng.randint(0, 999)), str(rng.randint(0, 999))) for _ in range(50)]
    assert run(F.INTEGER, [(x, y) for x, y in pairs if x != y]) == []


def test_one_row_is_not_a_pattern() -> None:
    assert run(F.TIMESTAMP, [(ts(1), ts(4))]) == []


def test_mixed_causes_below_threshold() -> None:
    pairs = [(ts(h), ts(h + 3)) for h in range(6)] + [(ts(h), ts(h, 5)) for h in range(6)]
    assert run(F.TIMESTAMP, pairs) == []


def test_swapped_columns() -> None:
    names = ["id", "first", "last"]
    changed = [((str(i), f"f{i}", f"l{i}"), (str(i), f"l{i}", f"f{i}")) for i in range(5)]
    rows = Affected(changed=changed, removed=[], added=[], unchanged=[])
    found = diagnose(names, [F.INTEGER, F.TEXT, F.TEXT], 1, rows)
    assert "swapped" in kinds(found)


def test_bad_timestamp_does_not_hide_other_findings(caplog: pytest.LogCaptureFixture) -> None:
    rows = Affected(
        changed=[
            (("1", "infinity", "a"), ("1", "-infinity", "A")),
            (("2", "bad timestamp", "b"), ("2", "another bad timestamp", "B")),
        ],
        removed=[],
        added=[],
        unchanged=[],
    )
    with caplog.at_level(logging.DEBUG, logger="whydiff.diagnose"):
        found = diagnose(NAMES, [F.INTEGER, F.TIMESTAMP, F.TEXT], 1, rows)
    assert [(d.kind, d.column) for d in found] == [("case", "status")]
    assert "diagnosis skipped: _time_shift" in caplog.text


def test_failed_structural_check_does_not_hide_value_findings(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "whydiff.diagnose.core._swapped", Mock(side_effect=RuntimeError("check failed"))
    )
    with caplog.at_level(logging.DEBUG, logger="whydiff.diagnose"):
        found = run(F.TEXT, [("a", "A"), ("b", "B")])
    assert kinds(found) == ["case"]
    assert "diagnosis skipped: swapped columns" in caplog.text
