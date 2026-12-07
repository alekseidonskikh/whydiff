from __future__ import annotations

import datetime as dt
import random
import threading
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import pytest

from backends import unique_name
from whydiff import NormalizationRules, Status, diff_tables, render_text
from whydiff.engine.diff import _both, _diagnosis_family, _match_columns, _Pair
from whydiff.model import Column, TypeFamily

Row = tuple[int, str | None, Decimal | None, dt.datetime | None, bool | None]
DDL = "(id integer, name text, amount numeric(12,2), created_at timestamp, active boolean)"


def literal(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, Decimal)):
        return str(value)
    if isinstance(value, dt.datetime):
        return f"'{value.isoformat()}'"
    return "'" + str(value).replace("'", "''") + "'"


def make_table(conn: Any, rows: Sequence[tuple[Any, ...]], ddl: str = DDL) -> str:
    name = unique_name("t")
    conn.execute(f"create table {name} {ddl}")
    for i in range(0, len(rows), 1000):
        chunk = rows[i : i + 1000]
        values = ", ".join("(" + ", ".join(literal(v) for v in r) + ")" for r in chunk)
        conn.execute(f"insert into {name} values {values}")
    return name


def random_rows(rng: random.Random, n: int) -> list[Row]:
    base = dt.datetime(2026, 1, 1)
    return [
        (
            i,
            rng.choice([None, "", f"name {i}", "Ж" * rng.randint(1, 3)]),
            None if rng.random() < 0.1 else Decimal(rng.randint(-(10**6), 10**6)) / 100,
            base + dt.timedelta(seconds=rng.randint(0, 10**7), microseconds=rng.randint(0, 999999)),
            rng.choice([True, False, None]),
        )
        for i in range(n)
    ]


class _Stuck:
    """A connector whose query runs until cancel() is called."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()

    def cancel(self) -> None:
        self.cancelled.set()

    def wait(self) -> None:
        assert self.cancelled.wait(timeout=10), "never cancelled"


def test_a_failing_side_cancels_the_other() -> None:
    stuck = _Stuck()

    def fail() -> None:
        raise RuntimeError("source query failed")

    with pytest.raises(RuntimeError, match="source query failed"):
        _both(True, fail, stuck.wait, [stuck])
    assert stuck.cancelled.is_set()


def test_identical_tables(backend: Any) -> None:
    rows = random_rows(random.Random(1), 500)
    a, b = make_table(backend, rows), make_table(backend, list(reversed(rows)))
    result = diff_tables(backend, a, backend, b, ["id"], bucket_size=50)
    assert result.status is Status.IDENTICAL
    assert result.buckets.total == 10
    assert result.buckets.differing == 0
    assert (result.removed, result.added, result.changed) == (0, 0, 0)


def test_finds_each_kind_of_difference(backend: Any) -> None:
    rows = random_rows(random.Random(2), 300)
    target = [r for r in rows if r[0] != 10]  # removed
    target.append((1000, "new", Decimal("1.00"), None, True))  # added
    target = [
        (r[0], r[1], Decimal("999.99"), r[3], r[4]) if r[0] == 20 else r for r in target
    ]  # changed amount
    a, b = make_table(backend, rows), make_table(backend, target)
    result = diff_tables(backend, a, backend, b, ["id"], bucket_size=25)
    assert result.status is Status.DIFFERENT
    assert (result.removed, result.added, result.changed) == (1, 1, 1)
    assert [c.column for c in result.column_changes] == ["amount"]
    changed = next(s for s in result.samples if s.kind == "changed")
    assert changed.key == {"id": "20"}
    assert changed.target and changed.target["amount"] == "999.99"
    assert "amount" in render_text(result)


def test_text_report_escapes_names_from_the_database(backend: Any) -> None:
    rows = random_rows(random.Random(7), 5)
    odd = DDL.replace("name text", '"na\x1b[31mme" text')
    a, b = make_table(backend, rows, odd), make_table(backend, rows)
    report = render_text(diff_tables(backend, a, backend, b, ["id"]))
    assert "only in source: na\\x1b[31mme" in report
    assert "\x1b" not in report


def test_null_vs_empty_string_is_a_change(backend: Any) -> None:
    a = make_table(backend, [(1, None, None, None, None)])
    b = make_table(backend, [(1, "", None, None, None)])
    result = diff_tables(backend, a, backend, b, ["id"])
    assert result.changed == 1
    assert result.column_changes[0].column == "name"


def test_table_name_case_is_resolved(backend: Any) -> None:
    rows = random_rows(random.Random(6), 20)
    plain = make_table(backend, rows)
    mixed = unique_name("Mixed")
    backend.execute(f'create table "{mixed}" as select * from {plain}')
    result = diff_tables(backend, mixed.lower(), backend, plain.upper(), ["id"])
    assert result.status is Status.IDENTICAL
    assert result.source.endswith(f":{mixed}")


def test_table_name_that_matches_several_tables(postgres: Any) -> None:
    name = unique_name("Twin")
    postgres.execute(f'create table "{name}" (id integer)')
    postgres.execute(f'create table "{name.upper()}" (id integer)')
    with pytest.raises(LookupError, match="differ only in case"):
        diff_tables(postgres, name.lower(), postgres, name.lower(), ["id"])
    exact = diff_tables(postgres, name, postgres, name.upper(), ["id"])
    assert exact.status is Status.IDENTICAL


INFINITE_DDL = "(id integer, d date, ts timestamp, tz timestamptz)"
INFINITE = "(1, 'infinity', '-infinity', 'infinity'), (2, '2026-01-01', '2026-01-01 10:00', null)"


def test_infinite_dates_are_not_null(backend: Any) -> None:
    a, b, c = (make_table(backend, [], INFINITE_DDL) for _ in range(3))
    backend.execute(f"insert into {a} values {INFINITE}")
    backend.execute(f"insert into {b} values {INFINITE}")
    nulls = "(1, null, null, null), (2, '2026-01-01', '2026-01-01 10:00', null)"
    backend.execute(f"insert into {c} values {nulls}")
    assert diff_tables(backend, a, backend, b, ["id"]).status is Status.IDENTICAL
    result = diff_tables(backend, a, backend, c, ["id"])
    assert result.changed == 1
    sample = result.samples[0]
    assert sample.source == {"id": "1", "d": "infinity", "ts": "-infinity", "tz": "infinity"}
    assert sample.changed_columns == ["d", "ts", "tz"]


def test_timestamp_precision_rule(backend: Any) -> None:
    ts = dt.datetime(2026, 5, 1, 12, 0, 0, 123456)
    a = make_table(backend, [(1, "x", None, ts, True)])
    b = make_table(backend, [(1, "x", None, ts.replace(microsecond=123000), True)])
    assert diff_tables(backend, a, backend, b, ["id"]).changed == 1
    loose = NormalizationRules(timestamp_precision=3)
    assert diff_tables(backend, a, backend, b, ["id"], rules=loose).status is Status.IDENTICAL


def test_exclude_where_and_schema(backend: Any) -> None:
    rows = random_rows(random.Random(3), 100)
    a = make_table(backend, rows)
    b = make_table(
        backend,
        [(r[0], "renamed", r[2], r[3], r[4], 1) for r in rows],
        DDL[:-1] + ", extra integer)",
    )
    result = diff_tables(backend, a, backend, b, ["id"], exclude=["name"], where="id < 50")
    assert result.counts.source == 50
    assert result.schema_diff.only_in_target == ["extra"]
    assert result.changed == 0
    assert result.status is Status.DIFFERENT  # because of the schema difference


def test_filter_is_checked_before_any_query(backend: Any) -> None:
    rows = random_rows(random.Random(5), 10)
    a, b = make_table(backend, rows), make_table(backend, rows)
    with pytest.raises(ValueError, match="one expression"):
        diff_tables(backend, a, backend, b, ["id"], where="true; select 1")
    with pytest.raises(ValueError, match="unbalanced"):
        diff_tables(backend, a, backend, b, ["id"], target_where="true) or (true")


def test_excluded_and_unselected_columns_are_not_a_schema_difference(backend: Any) -> None:
    rows = random_rows(random.Random(3), 100)
    a = make_table(backend, rows)
    b = make_table(backend, [(*r, 1) for r in rows], DDL[:-1] + ", extra integer)")
    assert diff_tables(backend, a, backend, b, ["id"]).status is Status.DIFFERENT
    result = diff_tables(backend, a, backend, b, ["id"], exclude=["extra"])
    assert result.status is Status.IDENTICAL and result.schema_diff.only_in_target == []
    # the key may be named in columns too
    result = diff_tables(backend, a, backend, b, ["id"], columns=["id", "amount"])
    assert result.status is Status.IDENTICAL
    assert result.schema_diff.compared_columns == ["id", "amount"]
    with pytest.raises(LookupError, match="Excluded columns not found"):
        diff_tables(backend, a, backend, b, ["id"], exclude=["extar"])


def _col(name: str, family: TypeFamily) -> Column:
    return Column(name, family.value, family)


def test_match_columns_ignores_left_out_columns() -> None:
    src = [_col("id", TypeFamily.INTEGER), _col("v", TypeFamily.TEXT), _col("old", TypeFamily.TEXT)]
    tgt = [
        _col("ID", TypeFamily.INTEGER),
        _col("v", TypeFamily.INTEGER),
        _col("etl", TypeFamily.DATE),
    ]
    pairs, schema = _match_columns(src, tgt, None, {"etl"})
    assert [p.name for p in pairs] == ["id", "v"]
    assert schema.only_in_source == ["old"] and schema.only_in_target == []
    pairs, schema = _match_columns(src, tgt, ["id"], set())
    assert [p.name for p in pairs] == ["id"]
    assert not schema.differs and schema.type_mismatches == []


def test_timestamp_and_timestamptz_are_diagnosed_as_time() -> None:
    naive, aware = _col("t", TypeFamily.TIMESTAMP), _col("t", TypeFamily.TIMESTAMPTZ)
    assert _diagnosis_family(_Pair("t", naive, aware)) is TypeFamily.TIMESTAMP
    text = _col("t", TypeFamily.TEXT)
    assert _diagnosis_family(_Pair("t", naive, text)) is TypeFamily.OTHER


def test_composite_key_and_type_harmonization(backend: Any) -> None:
    a = make_table(backend, [(1, "a", Decimal("5"), None, True)], "(id integer, name text, "
                   "amount integer, created_at timestamp, active boolean)")  # fmt: skip
    b = make_table(backend, [(1, "a", Decimal("5.00"), None, True)])
    result = diff_tables(backend, a, backend, b, ["id", "name"])
    assert result.status is Status.IDENTICAL
    assert result.schema_diff.type_mismatches[0].column == "amount"


def test_row_budget_truncates(backend: Any) -> None:
    rows = random_rows(random.Random(4), 400)
    changed = [(r[0], "changed", r[2], r[3], r[4]) for r in rows]
    a, b = make_table(backend, rows), make_table(backend, changed)
    result = diff_tables(backend, a, backend, b, ["id"], bucket_size=40, max_rows=100)
    assert result.truncated
    assert result.buckets.inspected < result.buckets.segments
    assert 0 < result.changed < 400


def test_bisection_downloads_far_fewer_rows(backend: Any) -> None:
    rng = random.Random(5)
    rows = random_rows(rng, 20_000)
    edited = set(rng.sample(range(20_000), 20))
    target = [(r[0], "edited", r[2], r[3], r[4]) if r[0] in edited else r for r in rows]
    a, b = make_table(backend, rows), make_table(backend, target)

    plain = diff_tables(backend, a, backend, b, ["id"], max_bisection_levels=0)
    bisected = diff_tables(backend, a, backend, b, ["id"])

    assert plain.changed == bisected.changed == 20
    assert plain.buckets.bisection_levels == 0
    assert bisected.buckets.bisection_levels >= 1
    assert 0 < bisected.buckets.segments <= 20  # two edits may share a segment
    assert bisected.buckets.rows_downloaded * 10 < plain.buckets.rows_downloaded
    assert "bisect" in render_text(bisected)


def test_bisection_skipped_when_download_is_cheap(backend: Any) -> None:
    rows = random_rows(random.Random(6), 300)
    target = [(r[0], "x", r[2], r[3], r[4]) if r[0] == 5 else r for r in rows]
    a, b = make_table(backend, rows), make_table(backend, target)
    result = diff_tables(backend, a, backend, b, ["id"])
    assert result.buckets.bisection_levels == 0
    assert result.changed == 1


def test_bisection_stops_when_splits_do_not_isolate(backend: Any) -> None:
    rows = random_rows(random.Random(8), 2000)
    changed = [(r[0], "changed", *r[2:]) for r in rows]
    a, b = make_table(backend, rows), make_table(backend, changed)
    options: dict[str, Any] = {"bucket_size": 1000, "leaf_size": 4, "bisection_threshold": 0}
    result = diff_tables(backend, a, backend, b, ["id"], **options)
    assert result.changed == 2000
    # every child of the first split differs, so a second scan would not help
    assert result.buckets.bisection_levels == 1


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("bisect", [False, True], ids=["plain", "bisect"])
def test_random_mutations_are_found_exactly(backend: Any, seed: int, bisect: bool) -> None:
    """Apply random removals, additions and edits; the diff must report exactly them."""
    rng = random.Random(seed)
    rows = random_rows(rng, rng.randint(50, 800))
    by_id = {r[0]: r for r in rows}
    ids = list(by_id)
    removed = set(rng.sample(ids, rng.randint(0, 10)))
    edited = set(rng.sample([i for i in ids if i not in removed], rng.randint(0, 20)))
    added = {10_000 + i for i in range(rng.randint(0, 10))}

    target: list[Row] = []
    real_edits = 0
    for i, r in by_id.items():
        if i in removed:
            continue
        if i in edited:
            new = (i, f"edited {rng.random()}", r[2], r[3], r[4])
            real_edits += new != r
            target.append(new)
        else:
            target.append(r)
    target += [(i, "added", None, None, None) for i in added]
    rng.shuffle(target)

    a, b = make_table(backend, rows), make_table(backend, target)
    options: dict[str, Any] = {"bucket_size": rng.choice([1, 7, 64, 5000])}
    if bisect:  # force deep bisection even on small tables
        options.update(
            bisection_threshold=0,
            leaf_size=rng.choice([1, 4, 16]),
            bisection_factor=rng.choice([2, 3, 32]),
        )
    else:
        options["max_bisection_levels"] = 0
    result = diff_tables(backend, a, backend, b, ["id"], **options)
    assert (result.removed, result.added, result.changed) == (len(removed), len(added), real_edits)
    expected = Status.IDENTICAL if not (removed or added or real_edits) else Status.DIFFERENT
    assert result.status is expected


def test_diagnosis_end_to_end(backend: Any) -> None:
    """A +3 hour shift in a block of keys is diagnosed as a time zone mismatch in that range."""
    rows = random_rows(random.Random(12), 5000)
    shifted = {r[0] for r in rows if 2000 <= r[0] < 2050 and r[3] is not None}
    target = [
        (r[0], r[1], r[2], r[3] + dt.timedelta(hours=3), r[4]) if r[0] in shifted and r[3] else r
        for r in rows
    ]
    a, b = make_table(backend, rows), make_table(backend, target)
    result = diff_tables(backend, a, backend, b, ["id"])
    found = {(d.kind, d.column) for d in result.diagnoses}
    assert ("timezone", "created_at") in found
    assert ("range", "id") in found
    assert "time zone" in render_text(result)
