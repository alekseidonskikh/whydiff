"""Generated changes with known counts, independent of the pairing algorithm."""

from __future__ import annotations

from hypothesis import example, given
from hypothesis import strategies as st

from whydiff.diagnose import Affected
from whydiff.engine.rows import _compare_rows
from whydiff.model import Row, TypeFamily
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats, DiffResult, RowCounts, SchemaDiff, Status

_CASES = st.sampled_from(
    [
        "same",
        "removed",
        "added",
        "changed",
        "extra_source",
        "extra_target",
        "changed_extra_source",
        "changed_extra_target",
    ]
)


def _compare(source: list[Row], target: list[Row]) -> tuple[DiffResult, Affected]:
    names = ["region", "id", "value"]
    result = DiffResult(
        status=Status.DIFFERENT,
        source="source",
        target="target",
        key=names[:2],
        rules=NormalizationRules(),
        schema_diff=SchemaDiff(compared_columns=names),
        counts=RowCounts(source=len(source), target=len(target)),
        buckets=BucketStats(total=1, differing=1, segments=1, inspected=1),
    )
    affected = _compare_rows(result, source, target, 2, names, 5, [TypeFamily.TEXT] * 3)
    return result, affected


@given(cases=st.lists(_CASES, max_size=40), reverse=st.booleans())
def test_known_multiset_mutations(cases: list[str], reverse: bool) -> None:
    source: list[Row] = []
    target: list[Row] = []
    for i, case in enumerate(cases):
        key = (None if i % 2 == 0 else "Ж", str(i))
        old = (*key, "old")
        new = (*key, "new")
        if case != "added":
            source.append(old)
        if case != "removed":
            target.append(new if case.startswith("changed") else old)
        if case in ("extra_source", "changed_extra_source"):
            source.append(old)
        if case == "extra_target":
            target.append(old)
        if case == "changed_extra_target":
            target.append(new)

    removed = cases.count("removed")
    added = cases.count("added")
    changed = sum(case.startswith("changed") for case in cases)
    extra_source = cases.count("extra_source") + cases.count("changed_extra_source")
    extra_target = cases.count("extra_target") + cases.count("changed_extra_target")
    if reverse:
        source, target = target[::-1], source[::-1]
        removed, added = added, removed
        extra_source, extra_target = extra_target, extra_source

    result, _ = _compare(source, target)
    assert (result.removed, result.added, result.changed) == (removed, added, changed)
    assert (result.duplicated_source, result.duplicated_target) == (extra_source, extra_target)
    assert result.duplicated == extra_source + extra_target
    assert result.paired_duplicate_rows == 0
    assert len(source) + added + extra_target == len(target) + removed + extra_source


@given(
    groups=st.lists(
        st.tuples(st.integers(0, 5), st.integers(0, 5), st.integers(0, 3)), max_size=30
    ),
    reverse=st.booleans(),
)
@example(groups=[(1, 2, 1)], reverse=False)
@example(groups=[(2, 1, 1)], reverse=False)
@example(groups=[(2, 3, 2), (1, 1, 2), (3, 0, 1), (0, 3, 1)], reverse=False)
def test_distinct_versions_at_repeated_keys(
    groups: list[tuple[int, int, int]], reverse: bool
) -> None:
    source: list[Row] = []
    target: list[Row] = []
    expected_changed: set[tuple[Row, Row]] = set()
    expected_removed: set[Row] = set()
    expected_added: set[Row] = set()
    removed = added = changed = unchanged = 0
    for i, (n_old, n_new, n_common) in enumerate(groups):
        key = (None if i % 2 == 0 else "Ж", str(i))
        old = [(*key, f"old-{j}") for j in range(n_old)]
        new = [(*key, f"new-{j}") for j in range(n_new)]
        common = [(*key, "common")] * n_common
        source.extend([*old, *common])
        target.extend([*new, *common])
        # The generated versions are distinct, apart from identical shared copies.
        changed += min(n_old, n_new)
        removed += max(0, n_old - n_new)
        added += max(0, n_new - n_old)
        unchanged += n_common
        # Only a single unmatched version on each side establishes a unique pair.
        if n_old == n_new == 1:
            expected_changed.add((old[0], new[0]))
        if not n_new:
            expected_removed.update(old)
        if not n_old:
            expected_added.update(new)

    if reverse:
        source, target = target[::-1], source[::-1]
        removed, added = added, removed
        expected_removed, expected_added = expected_added, expected_removed
        expected_changed = {(b, a) for a, b in expected_changed}

    result, affected = _compare(source, target)
    assert (result.removed, result.added, result.changed) == (removed, added, changed)
    assert result.duplicated == result.duplicated_source == result.duplicated_target == 0
    assert result.paired_duplicate_rows == changed - len(expected_changed)
    assert len(affected.changed) == len(expected_changed)
    assert set(affected.changed) == expected_changed
    assert len(affected.removed) == len(expected_removed)
    assert set(affected.removed) == expected_removed
    assert len(affected.added) == len(expected_added)
    assert set(affected.added) == expected_added
    assert len(affected.unchanged) == unchanged
    assert len(source) + added == len(target) + removed
