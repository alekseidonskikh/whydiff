sfrom __future__ import annotations

from typing import Any

import pytest

from tests.helpers import make_table
from whydiff.engine.diff import diff_tables
from whydiff.report.models import Status
from whydiff.report.text import render_text


def test_oversized_segment_is_not_downloaded(backend: Any) -> None:
    ddl = "(id integer, payload text)"
    source = make_table(backend, [(1, "x")] * 12, ddl)
    target = make_table(backend, [(1, "y")] * 12, ddl)
    result = diff_tables(backend, source, backend, target, ["id"], max_rows=3)
    assert result.status is Status.DIFFERENT
    assert result.truncated
    assert result.buckets.inspected == 0
    assert result.buckets.rows_downloaded == 0
    assert result.row_comparison == "not_inspected"
    assert result.buckets.smallest_differing_segment == 12
    assert result.buckets.row_budget == 3
    assert "increase --max-rows to at least 12" in render_text(result)
    assert result.diagnoses == []


def test_exact_row_budget_is_allowed(backend: Any) -> None:
    ddl = "(id integer, payload text)"
    source = make_table(backend, [(i, "x") for i in range(3)], ddl)
    target = make_table(backend, [(i, "y") for i in range(3)], ddl)
    result = diff_tables(backend, source, backend, target, ["id"], max_rows=3)
    assert not result.truncated
    assert result.changed == 3
    assert result.buckets.rows_downloaded == 6
    assert result.row_comparison == "complete"


@pytest.mark.parametrize("max_rows", [9, 10])
def test_asymmetric_segment_budgets_end_to_end(backend: Any, max_rows: int) -> None:
    ddl = "(id integer, payload text)"
    # Keys 1 and 2 land in different buckets with modulus 2.
    source = make_table(backend, [(1, "x")] * 9 + [(2, "x")], ddl)
    target = make_table(backend, [(1, "y")] + [(2, "y")] * 9, ddl)
    result = diff_tables(
        backend,
        source,
        backend,
        target,
        ["id"],
        bucket_size=5,
        max_rows=max_rows,
        max_bisection_levels=0,
    )
    assert result.buckets.segments == 2
    assert result.buckets.inspected == (2 if max_rows == 10 else 1)
    assert result.buckets.rows_downloaded == (20 if max_rows == 10 else 10)
    assert result.truncated == (max_rows == 9)
    assert result.row_comparison == ("complete" if max_rows == 10 else "partial")
