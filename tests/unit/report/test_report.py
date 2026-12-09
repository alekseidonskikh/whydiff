"""Coverage and completeness in text and JSON reports."""

from __future__ import annotations

import json

import pytest

from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats, DiffResult, RowCounts, SchemaDiff, Status
from whydiff.report.text import render_text


@pytest.mark.parametrize("inspected", [0, 1])
def test_report_marks_incomplete_row_comparison(inspected: int) -> None:
    result = DiffResult(
        status=Status.DIFFERENT,
        source="source",
        target="target",
        key=["id"],
        rules=NormalizationRules(),
        schema_diff=SchemaDiff(compared_columns=["id"]),
        counts=RowCounts(source=5000 + inspected, target=10 + inspected),
        buckets=BucketStats(
            total=2,
            differing=1 + inspected,
            segments=1 + inspected,
            inspected=inspected,
            rows_downloaded=2 * inspected,
            row_budget=1000,
            smallest_differing_segment=5000 if not inspected else 1,
        ),
        truncated=True,
        row_comparison="partial" if inspected else "not_inspected",
        changed=inspected,
    )
    report = render_text(result)
    assert "row comparison incomplete" in report
    if inspected:
        assert "counts and diagnoses cover inspected segments only" in report
        assert "may be biased" in report
    else:
        assert "no differing segments inspected" in report
        assert "row budget: 1,000 rows per side" in report
        assert "increase --max-rows to at least 5000" in report
        assert "diagnosis unknown" in report
        assert "changed  " not in report
    data = json.loads(result.model_dump_json())
    assert data["truncated"]
    assert data["row_comparison"] == ("partial" if inspected else "not_inspected")
    assert data["buckets"]["row_budget"] == 1000
