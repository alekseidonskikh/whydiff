from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any

import pytest

from whydiff.engine.diff import (
    _both,
    _match_columns,
    _Segment,
    _select_segments,
    _Side,
    diff_tables,
)
from whydiff.log import redact
from whydiff.model import Column, TableRef, TypeFamily
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats, DiffResult, RowCounts, SchemaDiff, Status
from whydiff.report.text import render_text


@pytest.mark.parametrize("failing_side", ["source", "target"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_first_failure_cancels_the_other_side(
    failing_side: str, error: type[BaseException]
) -> None:
    started = threading.Event()
    cancelled = threading.Event()

    class Blocking:
        def cancel(self) -> None:
            cancelled.set()

        def run(self) -> None:
            started.set()
            assert cancelled.wait(timeout=3), "query not cancelled"

    def fail() -> None:
        assert started.wait(timeout=3)
        raise error("query failed")

    blocked = Blocking()
    left, right = (fail, blocked.run) if failing_side == "source" else (blocked.run, fail)
    with pytest.raises(error, match="query failed"):
        _both(True, left, right, [blocked])
    assert cancelled.is_set()


def _columns(*names: str) -> list[Column]:
    return [Column(name, "integer", TypeFamily.INTEGER) for name in names]


def test_exact_column_names_win() -> None:
    source = _columns("id", "Amount", "amount")
    target = _columns("id", "amount", "Amount")
    pairs, schema = _match_columns(source, target, None, set(), key=["Amount"])
    assert [(p.source.name, p.target.name) for p in pairs] == [
        ("id", "id"),
        ("Amount", "Amount"),
        ("amount", "amount"),
    ]
    assert not schema.differs
    pairs, _ = _match_columns(source, target, ["id", "Amount"], set(), key=["id"])
    assert [p.name for p in pairs] == ["id", "Amount"]
    pairs, _ = _match_columns(source, target, None, {"Amount"}, key=["id"])
    assert [p.name for p in pairs] == ["id", "amount"]


def test_exact_match_is_reserved_before_fallback() -> None:
    source = _columns("Amount", "amount")
    target = _columns("AMOUNT", "amount")
    pairs, schema = _match_columns(source, target, None, set())
    assert [(p.source.name, p.target.name) for p in pairs] == [
        ("Amount", "AMOUNT"),
        ("amount", "amount"),
    ]
    assert not schema.differs


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_column_pairing_is_rejected(reverse: bool) -> None:
    source, target = _columns("id", "Amount", "amount"), _columns("id", "AMOUNT")
    if reverse:
        source, target = target, source
    with pytest.raises(LookupError, match="cannot be paired unambiguously") as exc:
        _match_columns(source, target, None, set())
    assert all(name in str(exc.value) for name in ("Amount", "amount", "AMOUNT"))
    assert "--exclude" in str(exc.value) and "--columns" in str(exc.value)
    pairs, schema = _match_columns(source, target, ["id"], set(), key=["id"])
    assert [p.name for p in pairs] == ["id"]
    assert not schema.differs


def test_ambiguous_selector_is_rejected() -> None:
    columns = _columns("Amount", "amount")
    with pytest.raises(LookupError, match="differ only in case"):
        _match_columns(columns, columns, None, set(), key=["AMOUNT"])
    with pytest.raises(ValueError, match="Key columns must be distinct"):
        _match_columns(columns, columns, None, set(), key=["Amount", "Amount"])


def test_unmatched_exact_key_does_not_use_another_column() -> None:
    with pytest.raises(LookupError, match="Key columns not found"):
        _match_columns(
            _columns("Amount", "amount"), _columns("amount"), None, set(), key=["Amount"]
        )


def test_budget_skips_oversized_segments_including_the_first() -> None:
    segments = [_Segment(1, 0, 100, 100), _Segment(2, 1, 2, 1), _Segment(3, 2, 1, 2)]
    assert _select_segments(segments, 1) == []
    assert _select_segments(segments, 2) == [segments[1]]
    assert _select_segments(segments, 3) == segments[1:]
    assert _select_segments(segments, 4) == segments[1:]


def test_row_budget_is_independent_on_each_side() -> None:
    segments = [_Segment(2, 0, 900, 100), _Segment(2, 1, 100, 900)]
    assert _select_segments(segments, 1000) == segments
    assert _select_segments(segments, 999) == segments[:1]


class _RowDialect:
    def segment_rows_query(self, *args: Any) -> str:
        return "select id, payload from sample"


class _RowConnector:
    dialect: Any = _RowDialect()

    def __init__(self, actual: int) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("create table sample (id integer, payload text)")
        self.connection.executemany(
            "insert into sample values (?, ?)", [(i, "x") for i in range(actual)]
        )
        self.fetched = 0
        self.count_queries = 0

    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        rows = self.connection.execute(sql).fetchall()
        if sql.startswith("select count(*)"):
            self.count_queries += 1
        else:
            self.fetched += len(rows)
        return rows

    def close(self) -> None:
        self.connection.close()


@pytest.mark.parametrize(
    ("expected", "other", "actual"),
    [(3, 2, 3), (3, 2, 4), (3, 2, 2), (2, 3, 3), (0, 3, 0), (0, 3, 1)],
)
@pytest.mark.parametrize("side", ["source", "target"])
def test_rows_are_bounded_and_count_is_checked(
    expected: int, other: int, actual: int, side: str
) -> None:
    conn = _RowConnector(actual)
    try:
        sizes = (expected, other) if side == "source" else (other, expected)
        seg = _Segment(1, 0, *sizes)
        table = _Side(side, conn, TableRef(None, "sample"), [], [], [], None)
        if actual == expected:
            assert table.rows(NormalizationRules(), [seg]) == [(str(i), "x") for i in range(actual)]
        else:
            with pytest.raises(RuntimeError, match="row count changed since checksums") as exc:
                table.rows(NormalizationRules(), [seg])
            assert "--no-snapshot" in str(exc.value) and "stable filter" in str(exc.value)
        assert conn.fetched <= expected
        assert conn.count_queries == (1 if expected == 0 else 0)
    finally:
        conn.close()


def test_oversized_segment_is_not_downloaded(backend: Any) -> None:
    from test_engine import make_table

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
    from test_engine import make_table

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
    from test_engine import make_table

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


def test_exact_key_names_end_to_end(postgres: Any) -> None:
    from test_engine import make_table

    ddl = '("Id" integer, id integer, payload text)'
    source = make_table(postgres, [(1, 2, "x")], ddl)
    target = make_table(postgres, [(1, 3, "x")], ddl)
    result = diff_tables(postgres, source, postgres, target, ["Id"])
    assert result.key == ["Id"]
    assert result.changed == 1
    assert result.samples[0].changed_columns == ["id"]
    with pytest.raises(LookupError, match="differ only in case"):
        diff_tables(postgres, source, postgres, target, ["ID"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"host=db password='a\' b' user=bob", "host=db password=*** user=bob"),
        (r"host=db sslpassword='a\\ b' user=bob", "host=db sslpassword=*** user=bob"),
        (r"host=db password=a\ b user=bob", "host=db password=*** user=bob"),
        ("host=db password='unclosed secret", "host=db password=***"),
        ("host=db password='unclosed\\", "host=db password=***"),
        (
            "postgresql://db/x?user=bob&pass%77ord=a%20b&sslmode=require",
            "postgresql://db/x?user=bob&pass%77ord=***&sslmode=require",
        ),
        (
            "postgresql://db/x?%73sl%70assword=secret&%50assword=other",
            "postgresql://db/x?%73sl%70assword=***&%50assword=***",
        ),
    ],
)
def test_redact_escaped_and_encoded_passwords(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "postgresql://h/db?sslmode=require&password=s3cr%26t&user=u",
            "postgresql://h/db?sslmode=require&password=***&user=u",
        ),
        (
            "postgresql://bob:secret@h/db?password=other&sslpassword=key&user=u",
            "postgresql://bob:***@h/db?password=***&sslpassword=***&user=u",
        ),
        ("host=db password=abc&def user=bob", "host=db password=*** user=bob"),
        ("host=db password=abc&user=u user=bob", "host=db password=*** user=bob"),
        ("host=db password='abc&def' user=bob", "host=db password=*** user=bob"),
        (
            "password=postgresql://h/db?user=u&password=secret host=db",
            "password=*** host=db",
        ),
        ("PGPASSWORD=abc&def psql", "PGPASSWORD=*** psql"),
        ('PGPASSWORD="abc def" psql', "PGPASSWORD=*** psql"),
        ('PGPASSWORD="abc"def psql', "PGPASSWORD=*** psql"),
        ("PGPASSWORD='abc'def psql", "PGPASSWORD=*** psql"),
        ('host=db password="abc"def user=u', "host=db password=*** user=u"),
        ("?pass%77ord=secret&user=u", "?pass%77ord=***&user=u"),
        (
            "postgresql://h/db?password=secret&user=u host=db password=abc&def",
            "postgresql://h/db?password=***&user=u host=db password=***",
        ),
    ],
)
def test_redact_distinguishes_uri_and_dsn(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "postgresql://h:5432/db?password=secret@hidden&user=u",
        "postgresql://bob:secret?password=hidden@h/db",
    ],
)
def test_redact_overlapping_password_matches(text: str) -> None:
    masked = redact(text)
    assert "secret" not in masked and "hidden" not in masked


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
