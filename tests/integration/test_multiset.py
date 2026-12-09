from __future__ import annotations

from typing import Any

import pytest

from tests.helpers import _totals, make_table
from whydiff import diff_tables
from whydiff.report.models import Status


def test_duplicate_keys_with_nulls_in_database(backend: Any) -> None:
    ddl = "(id integer, region text, value text)"
    source = [(None, "x", "a"), (None, "x", "a"), (1, None, "b"), (1, None, "c")]
    target = [(None, "x", "a"), (1, None, "b"), (1, None, "d"), (1, None, "d")]
    a, b = make_table(backend, source, ddl), make_table(backend, target, ddl)
    result = diff_tables(backend, a, backend, b, ["id", "region"], count_duplicate_keys=True)
    assert result.status is Status.DIFFERENT
    assert _totals(result) == (0, 0, 1, 1, 1)
    assert result.duplicate_keys_source == 2
    assert result.duplicate_keys_target == 1
    assert result.duplicate_key_rows_source_total == result.duplicate_key_rows_target_total == 2


def test_case_diagnosis_after_matching_shared_version(backend: Any) -> None:
    ddl = "(id integer, value text)"
    source = [(i, value) for i in range(50) for value in ("common", "y")]
    target = [(i, value) for i in range(50) for value in ("common", "Y")]
    a, b = make_table(backend, source, ddl), make_table(backend, target, ddl)
    result = diff_tables(backend, a, backend, b, ["id"])
    assert _totals(result) == (0, 0, 50, 0, 0)
    assert result.paired_duplicate_rows == 0
    finding = next(d for d in result.diagnoses if d.kind == "case")
    assert finding.rows == finding.of_rows == 50


def test_full_duplicate_count_in_equal_tables(backend: Any) -> None:
    ddl = "(id integer, region text, value text)"
    rows = [(None, None, "a"), (None, None, "b"), (1, "x", "a"), (1, "x", "a")]
    a, b = make_table(backend, rows, ddl), make_table(backend, rows[::-1], ddl)
    plain = diff_tables(backend, a, backend, b, ["id", "region"])
    assert plain.duplicate_key_rows_source_total is None
    result = diff_tables(
        backend, a, backend, b, ["id", "region"], count_duplicate_keys=True, where="id is null"
    )
    assert result.status is Status.IDENTICAL
    assert result.buckets.rows_downloaded == 0
    assert result.duplicate_keys_source == result.duplicate_keys_target == 0
    assert result.duplicate_key_rows_source_total == result.duplicate_key_rows_target_total == 1


def test_duplicate_count_does_not_override_row_budget(backend: Any) -> None:
    ddl = "(id integer, value text)"
    a = make_table(backend, [(0, "x")] * 100, ddl)
    b = make_table(backend, [(0, "x")], ddl)
    result = diff_tables(backend, a, backend, b, ["id"], max_rows=10, count_duplicate_keys=True)
    assert result.status is Status.DIFFERENT and result.truncated
    assert result.row_comparison == "not_inspected" and result.buckets.rows_downloaded == 0
    assert result.duplicated == 0
    assert result.duplicate_key_rows_source_total == 99
    assert result.duplicate_key_rows_target_total == 0


@pytest.mark.postgres
@pytest.mark.duckdb
def test_multiset_across_databases(postgres: Any, duckdb_backend: Any) -> None:
    ddl = "(id integer, region text, value text)"
    source = [(None, "x", "Ж"), (None, "x", "Ж"), (1, None, "a"), (1, None, "b")]
    target = [(1, None, "c"), (None, "x", "Ж"), (1, None, "a"), (1, None, "c")]
    a = make_table(postgres, source, ddl)
    b = make_table(duckdb_backend, target, ddl)
    for left, s, right, t, expected in (
        (postgres, a, duckdb_backend, b, (0, 0, 1, 1, 1)),
        (duckdb_backend, b, postgres, a, (0, 0, 1, 1, 1)),
    ):
        result = diff_tables(
            left,
            s,
            right,
            t,
            ["id", "region"],
            bucket_size=1,
            count_duplicate_keys=True,
        )
        assert result.status is Status.DIFFERENT
        assert _totals(result) == expected
        assert result.duplicate_key_rows_source_total == result.duplicate_key_rows_target_total == 2
