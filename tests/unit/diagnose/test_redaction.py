from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from tests.unit.diagnose.helpers import NAMES, run, table, ts
from whydiff.diagnose import Affected, Row, diagnose
from whydiff.diagnose.duplicates import _duplicate_key_diagnosis, _duplicate_row_diagnoses
from whydiff.model import TypeFamily as F
from whydiff.report.redacted import project_diagnosis
from whydiff.security.output import DIAGNOSIS_MESSAGES, DIAGNOSIS_SCOPES


def test_redaction_supports_all_builtin_diagnoses() -> None:
    patterns: list[tuple[F, Sequence[tuple[str | None, str | None]]]] = [
        (F.TEXT, [("", None), (None, "")]),
        (F.INTEGER, [("1", None), ("2", None)]),
        (F.INTEGER, [(None, "1"), (None, "2")]),
        (F.TIMESTAMP, [(ts(h), ts(h + 3)) for h in range(5)]),
        (F.TIMESTAMP, [(ts(h), ts(h, 7)) for h in range(5)]),
        (F.TIMESTAMP, [(ts(h, micro="123456"), ts(h, micro="123000")) for h in range(4)]),
        (F.DATE, [(f"2026-01-0{d}", f"2026-01-0{d + 1}") for d in range(1, 6)]),
        (F.DECIMAL, [("2.345", "2.350"), ("1.111", "1.110"), ("7.999", "8.000")]),
        (F.DECIMAL, [("12.50", "1250.00"), ("3.00", "300.00"), ("0.07", "7.00")]),
        (F.INTEGER, [("10", "-10"), ("3", "-3")]),
        (F.INTEGER, [("10", "11"), ("20", "21"), ("5", "6")]),
        (F.FLOAT, [("0.300000", "0.300001"), ("1.000000", "1.000001")]),
        (F.TEXT, [("abc ", "abc"), (" x", "x")]),
        (F.TEXT, [("Paris", "PARIS"), ("Rome", "rome")]),
        (F.TEXT, [("abcdefgh", "abcde"), ("1234567", "12345")]),
        (F.BOOLEAN, [("1", "0"), ("0", "1")]),
    ]
    findings = [finding for family, pairs in patterns for finding in run(family, pairs)]
    families = [F.INTEGER, F.TEXT, F.TEXT]
    changed = [((str(i), f"f{i}", f"l{i}"), (str(i), f"l{i}", f"f{i}")) for i in range(5)]
    findings.extend(diagnose(NAMES, families, 1, Affected(changed, [], [], [])))

    baseline = table(300)
    removed = baseline[100:120]
    added = [r for r in baseline[120:] if r[2] == "b"][::3]
    unchanged = [r for r in baseline if r not in removed and r not in added]
    findings.extend(
        diagnose(
            NAMES, [F.INTEGER, F.TIMESTAMP, F.TEXT], 1, Affected([], removed, added, unchanged)
        )
    )

    for side in ("source", "target"):
        rows: Counter[Row] = Counter({("1", "first", "a"): 1, ("1", "second", "b"): 1})
        duplicate_key = _duplicate_key_diagnosis({("1",): rows}, NAMES, families, 1, side, 1)
        assert duplicate_key is not None
        findings.append(duplicate_key)
        extra: Counter[Row] = Counter({("1", "first", "a"): 10})
        common = [(str(i), f"other{i}", "z") for i in range(10)]
        duplicates = _duplicate_row_diagnoses(extra, common, NAMES, 1, side)
        assert any(
            d.kind == "concentrated" and d.scope == f"{side} extra copies" for d in duplicates
        )
        findings.extend(duplicates)

    assert {d.kind for d in findings} == DIAGNOSIS_MESSAGES.keys()
    assert {d.scope for d in findings} == DIAGNOSIS_SCOPES
    for finding in findings:
        projected = project_diagnosis(finding, NAMES)
        assert (projected.kind, projected.scope) == (finding.kind, finding.scope)
        assert (projected.rows, projected.of_rows) == (finding.rows, finding.of_rows)
