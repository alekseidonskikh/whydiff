from __future__ import annotations

from collections.abc import Sequence

from whydiff.diagnose import Affected, Row, diagnose
from whydiff.model import TypeFamily as F
from whydiff.report.models import Diagnosis

NAMES = ["id", "value", "status"]


def run(
    family: F,
    pairs: Sequence[tuple[str | None, str | None]],
    unchanged: list[Row] | None = None,
) -> list[Diagnosis]:
    changed = [((str(i), x, "s"), (str(i), y, "s")) for i, (x, y) in enumerate(pairs)]
    rows = Affected(changed=changed, removed=[], added=[], unchanged=unchanged or [])
    return diagnose(NAMES, [F.INTEGER, family, F.TEXT], 1, rows)


def kinds(found: list[Diagnosis]) -> list[str]:
    return [d.kind for d in found]


def ts(hour: int, minute: int = 0, micro: str = "000000") -> str:
    return f"2026-03-01T{hour:02d}:{minute:02d}:00.{micro}"


def table(n: int) -> list[Row]:
    return [
        (str(i), f"2026-01-01T{i % 24:02d}:00:00.000000", ["a", "b", "c"][i % 3]) for i in range(n)
    ]
