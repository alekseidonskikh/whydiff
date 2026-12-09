from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import pytest

from helpers import make_table
from whydiff import diff_tables, render_text
from whydiff.engine.rows import _compare_rows
from whydiff.model import Row, TypeFamily
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats, DiffResult, RowCounts, SchemaDiff, Status

_NAMES = ["id", "value"]
_FAMILIES = [TypeFamily.INTEGER, TypeFamily.TEXT]


def _compare(
    source: list[Row],
    target: list[Row],
    *,
    n_keys: int = 1,
    names: list[str] | None = None,
    families: Sequence[TypeFamily] = _FAMILIES,
    sample_limit: int = 100,
) -> DiffResult:
    names = _NAMES if names is None else names
    result = DiffResult(
        status=Status.DIFFERENT,
        source="source",
        target="target",
        key=names[:n_keys],
        rules=NormalizationRules(),
        schema_diff=SchemaDiff(compared_columns=names),
        counts=RowCounts(source=len(source), target=len(target)),
        buckets=BucketStats(total=1, differing=1, segments=1, inspected=1),
    )
    _compare_rows(result, source, target, n_keys, names, sample_limit, families)
    return result


def _totals(result: DiffResult) -> tuple[int, int, int, int, int]:
    return (
        result.removed,
        result.added,
        result.changed,
        result.duplicated_source,
        result.duplicated_target,
    )


def _oracle(source: list[Row], target: list[Row], n_keys: int) -> tuple[int, int, int, int, int]:
    """List-based oracle: remove matches, pair rows, then count leftover copies."""
    left, right = source.copy(), target.copy()
    common = set(source) & set(target)
    for row in source:
        if row in right:
            left.remove(row)
            right.remove(row)
    copies_left = sum(row in common for row in left)
    copies_right = sum(row in common for row in right)
    left = [row for row in left if row not in common]
    right = [row for row in right if row not in common]
    # Pairing order is part of the contract. Use list deletion rather than
    # counters or the engine's grouping and pairing implementation.
    left.sort(key=lambda row: tuple((v is not None, v or "") for v in row))
    right.sort(key=lambda row: tuple((v is not None, v or "") for v in row))
    changed = 0
    paired_left: set[Row] = set()
    paired_right: set[Row] = set()
    for row in left.copy():
        for candidate in right:
            if row[:n_keys] == candidate[:n_keys]:
                left.remove(row)
                right.remove(candidate)
                paired_left.add(row)
                paired_right.add(candidate)
                changed += 1
                break
    surplus_left = sum(row in paired_left for row in left)
    surplus_right = sum(row in paired_right for row in right)
    return (
        len(left) - surplus_left,
        len(right) - surplus_right,
        changed,
        copies_left + surplus_left,
        copies_right + surplus_right,
    )


def test_extra_copies_are_not_removed_or_added() -> None:
    a = ("1", "a")
    b = ("1", "b")
    result = _compare([a, a, b], [a, b, b, b])
    assert _totals(result) == (0, 0, 0, 1, 2)
    assert result.duplicated == 3
    assert result.duplicate_keys_source == result.duplicate_keys_target == 1
    assert [(s.source_count, s.target_count) for s in result.samples] == [(2, 1), (1, 3)]
    assert all(s.kind == "duplicated" for s in result.samples)
    assert {d.kind for d in result.diagnoses} == {"duplicate_keys", "duplicate_rows"}
    assert "copies: 2 -> 1 (1 extra)" in render_text(result)
    assert "paired as changed" not in render_text(result)
    assert result.model_dump()["duplicated"] == 3


def test_pairing_is_deterministic_after_exact_matches() -> None:
    common = ("1", "common")
    source: list[Row] = [("1", "b"), common, ("1", "a"), ("2", "x"), ("2", "x")]
    target: list[Row] = [("1", "z"), ("1", "y"), common, ("3", "x"), ("3", "x")]
    result = _compare(source, target)
    assert _totals(result) == (2, 2, 2, 0, 0)
    assert result.paired_duplicate_rows == 2
    changed = [s for s in result.samples if s.kind == "changed"]
    assert [(s.source, s.target) for s in changed] == [
        ({"id": "1", "value": "a"}, {"id": "1", "value": "y"}),
        ({"id": "1", "value": "b"}, {"id": "1", "value": "z"}),
    ]
    assert result.model_dump() == _compare(source[::-1], target[::-1]).model_dump()
    assert "not update history" in render_text(result)


def test_extra_copies_are_classified_before_pairing_other_rows() -> None:
    a = ("1", "a")
    b = ("1", "b")
    c = ("1", "c")
    result = _compare([a, a, b, b], [a, c])
    assert _totals(result) == (0, 0, 1, 2, 0)
    assert result.duplicated == 2
    assert result.column_changes[0].rows_changed == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_double_load_with_changed_values(reverse: bool) -> None:
    source: list[Row] = [(str(i), "a") for i in range(50)]
    source *= 2
    target: list[Row] = [(str(i), "b") for i in range(50)]
    if reverse:
        source, target = target, source
    result = _compare(source, target)
    assert _totals(result) == ((0, 0, 50, 0, 50) if reverse else (0, 0, 50, 50, 0))
    assert result.paired_duplicate_rows == 0
    finding = next(d for d in result.diagnoses if d.kind == "duplicate_rows")
    assert finding.rows == finding.of_rows == 50
    assert "possible repeated load" in finding.message
    sample = next(s for s in result.samples if s.kind == "duplicated")
    assert (sample.source_count, sample.target_count) == ((0, 2) if reverse else (2, 0))
    assert sample.extra_copies == 1
    if reverse:
        assert sample.source is None
        assert sample.target is not None
    else:
        assert sample.source is not None
        assert sample.target is None
    assert "value: 'a'" in render_text(result)
    counts = "0 -> 2" if reverse else "2 -> 0"
    assert f"copies: {counts} (1 paired as changed, 1 extra)" in render_text(result)


def test_extra_copy_after_multiple_changed_pairs() -> None:
    result = _compare([("1", "a"), ("1", "a")], [("1", "b"), ("1", "b"), ("1", "b")])
    assert _totals(result) == (0, 0, 2, 0, 1)
    assert "copies: 0 -> 3 (2 paired as changed, 1 extra)" in render_text(result)


def test_unpaired_distinct_rows_still_count_as_removed() -> None:
    result = _compare([("1", "a"), ("1", "a"), ("1", "z"), ("1", "z")], [("1", "b")])
    assert _totals(result) == (2, 0, 1, 1, 0)
    assert result.paired_duplicate_rows == 1


def test_repeated_rows_at_missing_key_are_removed() -> None:
    result = _compare([("1", "a"), ("1", "a")], [])
    assert _totals(result) == (2, 0, 0, 0, 0)


def test_shared_version_leaves_unambiguous_pair() -> None:
    source: list[Row] = [(str(i), value) for i in range(50) for value in ("common", "y")]
    target: list[Row] = [(str(i), value) for i in range(50) for value in ("common", "Y")]
    result = _compare([], [])
    affected = _compare_rows(result, source, target, 1, _NAMES, 0, _FAMILIES)
    assert _totals(result) == (0, 0, 50, 0, 0)
    assert result.paired_duplicate_rows == 0
    assert len(affected.changed) == 50
    assert all(a[1] == "y" and b[1] == "Y" for a, b in affected.changed)
    assert "not update history" not in render_text(result)


def test_one_extra_copy_is_fact_not_pattern() -> None:
    result = _compare([("1", "a"), ("1", "a")], [("1", "a")])
    finding = next(d for d in result.diagnoses if d.kind == "duplicate_rows")
    assert finding.rows == 1
    assert "repeated load" not in finding.message


@pytest.mark.parametrize("dominant,expected", [(18, False), (19, True)])
def test_duplicate_concentration_threshold(dominant: int, expected: bool) -> None:
    common: list[Row] = [(str(i), "other") for i in range(50)]
    a, b = ("100", "batch-7"), ("101", "batch-8")
    result = _compare(
        [*common, a, b, *([a] * dominant), *([b] * (20 - dominant))],
        [*common, a, b],
    )
    assert any(d.kind == "concentrated" for d in result.diagnoses) is expected


def test_duplicate_row_concentration() -> None:
    common = [(str(i), "other") for i in range(10)]
    a = ("100", "batch-7")
    result = _compare([*common, a, *([a] * 5)], [*common, a])
    diagnosis = next(d for d in result.diagnoses if d.kind == "concentrated")
    assert diagnosis.column == "value" and diagnosis.rows == diagnosis.of_rows == 5
    assert "batch-7" in diagnosis.message


@pytest.mark.parametrize("end", [None, "9999-12-31", "infinity"])
def test_version_history_hint(end: str | None) -> None:
    names = ["id", "valid_from", "valid_to"]
    families = [TypeFamily.INTEGER, TypeFamily.DATE, TypeFamily.DATE]
    a = ("1", "2026-01-01", "2026-02-01")
    b = ("1", "2026-02-01", end)
    result = _compare([a, b], [a], names=names, families=families)
    diagnosis = next(d for d in result.diagnoses if d.kind == "duplicate_keys")
    assert "valid_from" in diagnosis.message and "valid_to" in diagnosis.message
    assert "--scd2 is planned" in diagnosis.message


def test_overlapping_open_intervals_do_not_suggest_scd2() -> None:
    names = ["id", "valid_from", "valid_to"]
    families = [TypeFamily.INTEGER, TypeFamily.DATE, TypeFamily.DATE]
    a = ("1", "2026-01-01", "infinity")
    b = ("1", "2026-02-01", "2026-03-01")
    result = _compare([a, b], [a], names=names, families=families)
    finding = next(d for d in result.diagnoses if d.kind == "duplicate_keys")
    assert "--scd2" not in finding.message


def test_key_only_rows() -> None:
    result = _compare([(None,), (None,)], [(None,)], names=["id"], families=[TypeFamily.INTEGER])
    assert _totals(result) == (0, 0, 0, 1, 0)
    assert result.samples[0].key == {"id": None}


@pytest.mark.parametrize("seed", range(20))
def test_multiset_matches_independent_oracle(seed: int) -> None:
    rng = random.Random(seed)
    population: list[Row] = [
        (key, region, value)
        for key in (None, "0", "1")
        for region in (None, "", "x")
        for value in (None, "", "a", "Ж")
    ]
    names = ["id", "region", "value"]
    families = [TypeFamily.INTEGER, TypeFamily.TEXT, TypeFamily.TEXT]
    for _ in range(15):
        source = rng.choices(population, k=rng.randrange(50))
        target = rng.choices(population, k=rng.randrange(50))
        result = _compare(source, target, n_keys=2, names=names, families=families)
        assert _totals(result) == _oracle(source, target, 2)
        assert result.duplicated == result.duplicated_source + result.duplicated_target
        assert len(source) + result.added + result.duplicated_target == (
            len(target) + result.removed + result.duplicated_source
        )
        rng.shuffle(source)
        rng.shuffle(target)
        shuffled = _compare(source, target, n_keys=2, names=names, families=families)
        assert result.model_dump() == shuffled.model_dump()
        reverse = _compare(target, source, n_keys=2, names=names, families=families)
        assert _totals(reverse) == (
            result.added,
            result.removed,
            result.changed,
            result.duplicated_target,
            result.duplicated_source,
        )


def test_sample_budget_does_not_change_counts() -> None:
    result = _compare([("1", "x")] * 100, [("1", "x")], sample_limit=0)
    assert result.duplicated == 99 and result.samples == []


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


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (["a", "a"], ["b"], (0, 0, 1, 1, 0)),
        (["a"], ["b", "b"], (0, 0, 1, 0, 1)),
        (["a", "a"], ["b", "b", "b"], (0, 0, 2, 0, 1)),
        (["a", "a", "b"], ["a", "b", "b", "b"], (0, 0, 0, 1, 2)),
        (["a", "a"], [], (2, 0, 0, 0, 0)),
        ([], ["a", "a"], (0, 2, 0, 0, 0)),
        (["common", "y"], ["common", "Y"], (0, 0, 1, 0, 0)),
    ],
    ids=[
        "source-extra-after-change",
        "target-extra-after-change",
        "multiple-pairs",
        "shared-rows",
        "missing-target-key",
        "missing-source-key",
        "shared-version",
    ],
)
def test_multiset_contract_examples(
    source: list[str], target: list[str], expected: tuple[int, int, int, int, int]
) -> None:
    result = _compare([("1", v) for v in source], [("1", v) for v in target])
    assert _totals(result) == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguity_on_either_side(reverse: bool) -> None:
    source: list[Row] = [("1", "a")]
    target: list[Row] = [("1", "b"), ("1", "c")]
    if reverse:
        source, target = target, source
    result = _compare([], [])
    affected = _compare_rows(result, source, target, 1, _NAMES, 10, _FAMILIES)
    assert _totals(result) == ((1, 0, 1, 0, 0) if reverse else (0, 1, 1, 0, 0))
    assert result.paired_duplicate_rows == 1
    assert not affected.changed and not affected.added and not affected.removed
    assert "not update history" in render_text(result)


def test_mixed_naive_and_aware_intervals_do_not_suggest_scd2() -> None:
    names = ["id", "valid_from", "valid_to"]
    families = [TypeFamily.INTEGER, TypeFamily.TIMESTAMP, TypeFamily.TIMESTAMP]
    a = ("1", "2026-01-01T00:00:00", "2026-02-01T00:00:00")
    b = ("1", "2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00")
    result = _compare([a, b], [a], names=names, families=families)
    finding = next(d for d in result.diagnoses if d.kind == "duplicate_keys")
    assert "--scd2" not in finding.message
