"""Generated changes with known counts, independent of the pairing algorithm."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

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
    _compare_rows(result, source, target, 2, names, 5, [TypeFamily.TEXT] * 3)
    assert (result.removed, result.added, result.changed) == (removed, added, changed)
    assert (result.duplicated_source, result.duplicated_target) == (extra_source, extra_target)
    assert result.duplicated == extra_source + extra_target
    assert result.paired_duplicate_rows == 0
    assert len(source) + added + extra_target == len(target) + removed + extra_source
