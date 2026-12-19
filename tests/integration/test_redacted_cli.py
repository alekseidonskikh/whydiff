from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import duckdb_file, make_table
from whydiff.cli import main


@pytest.mark.duckdb
def test_redacted_cli_hides_values_that_samples_zero_leaves_visible(tmp_path: Path) -> None:
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "c4_private_db.duckdb"
    with closing(duckdb.connect(str(path))) as conn:
        for table, tag in (("lhs", "c4_source_filter"), ("rhs", "c4_target_filter")):
            conn.execute(f"create table {table}(id int, cohort text, payload text, tag text)")
            rows = [(i, f"base_{i}", f"value_{i}", tag) for i in range(1, 11)]
            rows.extend(
                (i, "c4_concentration", f"c4_{table}_sample_{i}", tag)
                for i in range(784123551, 784123557)
            )
            rows.append((99, "excluded", "excluded", "exclude"))
            conn.executemany(f"insert into {table} values (?, ?, ?, ?)", rows)

    uri = f"duckdb://{path}"
    args = [
        sys.executable, "-m", "whydiff", "diff", uri, "lhs", uri, "rhs", "--key", "id",
        "--columns", "cohort,payload", "--where", "tag = 'c4_source_filter'",
        "--target-where", "tag = 'c4_target_filter'", "-vv", "--json",
    ]  # fmt: skip

    full = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    no_samples = subprocess.run(
        [*args, "--samples", "0"], capture_output=True, text=True, timeout=30, check=False
    )
    assert full.returncode == no_samples.returncode == 1
    original = json.loads(full.stdout)
    assert original["changed"] == 6 and original["counts"] == {"source": 16, "target": 16}
    assert "c4_lhs_sample" in full.stdout and "c4_rhs_sample" in full.stdout
    assert json.loads(no_samples.stdout)["samples"] == []
    for marker in ("784123551", "c4_concentration", "c4_source_filter", "c4_target_filter"):
        assert marker in no_samples.stdout and marker in no_samples.stderr

    redacted = subprocess.run(
        [*args, "--redact"], capture_output=True, text=True, timeout=30, check=False
    )
    assert redacted.returncode == 1
    safe = json.loads(redacted.stdout)
    assert safe["redacted"] is True and safe["samples"] == []
    assert safe["where"] == safe["target_where"] == "[redacted]"
    for field in ("status", "counts", "buckets", "row_comparison", "column_changes", "changed"):
        assert original[field] == safe[field]
    assert [
        (d["kind"], d["column"], d["scope"], d["rows"], d["of_rows"]) for d in original["diagnoses"]
    ] == [(d["kind"], d["column"], d["scope"], d["rows"], d["of_rows"]) for d in safe["diagnoses"]]
    output = redacted.stdout + redacted.stderr
    for marker in (
        "784123551", "c4_concentration", "c4_source_filter", "c4_target_filter",
        "c4_lhs_sample", "c4_rhs_sample", str(path), "select ", "Traceback",
    ):  # fmt: skip
        assert marker not in output
    assert "target checksums" in redacted.stderr and "concentrated" in redacted.stderr

    text_report = subprocess.run(
        [*args[:-1], "--redact", "--samples", "0"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert text_report.returncode == 1
    assert "Redacted report" in text_report.stdout and "duckdb:lhs" in text_report.stdout
    assert "range (id)" in text_report.stdout and "concentrated (cohort)" in text_report.stdout
    assert "784123551" not in text_report.stdout + text_report.stderr
    assert "c4_concentration" not in text_report.stdout + text_report.stderr


@pytest.mark.duckdb
def test_redacted_duckdb_sql_failure_and_enum_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = duckdb_file(
        tmp_path,
        "create table lhs(id int, payload enum('c4_native_enum_literal')); "
        "insert into lhs values (1, 'c4_native_enum_literal'); "
        "create table rhs(id int, payload text); "
        "insert into rhs values (1, 'c4_native_enum_literal')",
    )
    uri = f"duckdb://{path}"
    args = ["diff", uri, "lhs", uri, "rhs", "-k", "id", "--json", "-vv"]
    assert main(args) == 0
    normal = capsys.readouterr()
    assert "c4_native_enum_literal" in normal.out and "c4_native_enum_literal" in normal.err
    assert main([*args, "--redact"]) == 0
    captured = capsys.readouterr()
    [mismatch] = json.loads(captured.out)["schema_diff"]["type_mismatches"]
    assert mismatch["column"] == "payload" and mismatch["source_type"] == "[redacted]"
    assert "c4_native_enum_literal" not in captured.out + captured.err

    args += ["--where", "cast('c4_duckdb_driver_literal' as integer) > 0"]
    assert main(args) == 2
    assert "c4_duckdb_driver_literal" in capsys.readouterr().err
    assert main([*args, "--redact"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "comparison failed" in captured.err
    assert "source count failed after" in captured.err
    assert "c4_duckdb_driver_literal" not in captured.err and "Traceback" not in captured.err


@pytest.mark.duckdb
def test_redacted_duckdb_preserves_decimal_precision_and_hides_struct_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = duckdb_file(
        tmp_path,
        "create table lhs(id int, amount decimal(12,2), fee numeric(10,4), "
        "entry struct(c4_nested_descriptor_secret varchar)); "
        "create table rhs(id int, amount numeric(14,3), fee decimal(11,2), entry varchar)",
    )
    uri = f"duckdb://{path}"
    args = ["diff", uri, "lhs", uri, "rhs", "-k", "id", "--json"]
    assert main(args) == 0
    unredacted = capsys.readouterr()
    assert "c4_nested_descriptor_secret" in unredacted.out
    assert main([*args, "--redact"]) == 0
    captured = capsys.readouterr()
    mismatches = json.loads(captured.out)["schema_diff"]["type_mismatches"]
    assert {m["column"]: (m["source_type"], m["target_type"]) for m in mismatches} == {
        "amount": ("decimal(12,2)", "decimal(14,3)"),
        "fee": ("decimal(10,4)", "decimal(11,2)"),
        "entry": ("[redacted]", "varchar"),
    }
    assert "c4_nested_descriptor_secret" not in captured.out + captured.err


@pytest.fixture
def pg_redaction_data(postgres: Any) -> Generator[tuple[str, str, str]]:
    pg_uri = os.environ.get("WHYDIFF_TEST_PG_URI")
    if pg_uri is None:
        pytest.skip("set WHYDIFF_TEST_PG_URI for PostgreSQL CLI tests")
    ddl = "(id int, payload text, tag text)"
    rows_src, rows_tgt = _budget_rows()
    source = make_table(postgres, rows_src, ddl)
    target = make_table(postgres, rows_tgt, ddl)
    try:
        yield pg_uri, source, target
    finally:
        postgres.execute(f"drop table {source}, {target}")


def _budget_rows() -> tuple[list[tuple[int, str, str]], list[tuple[int, str, str]]]:
    # Keys 1 and 2 land in different buckets with modulus 2.
    source = [(1, "c4_pg_source_value", "c4_pg_source_filter")] * 9
    source += [(2, "c4_pg_source_value", "c4_pg_source_filter")]
    target = [(1, "c4_pg_target_value", "c4_pg_target_filter")] * 2
    target += [(2, "c4_pg_target_value", "c4_pg_target_filter")] * 9
    # Without the filters the compared totals and bucket count would change.
    source += [(3, "excluded", "exclude")] * 6
    target += [(3, "excluded", "exclude")] * 6
    return source, target


def _pg_args(source_uri: str, source: str, target_uri: str, target: str) -> list[str]:
    return [
        "diff", source_uri, source, target_uri, target, "-k", "id",
        "--allow-insecure-source", "--allow-insecure-target", "--json", "-vv",
        "--where", "tag = 'c4_pg_source_filter'",
        "--target-where", "tag = 'c4_pg_target_filter'",
        "--columns", "payload", "--bucket-size", "6", "--no-bisect",
        "--count-duplicate-keys",
    ]  # fmt: skip


def _assert_parity(original: dict[str, Any], safe: dict[str, Any]) -> None:
    assert safe.keys() == original.keys() | {"redacted"}
    assert safe["redacted"] is True and safe["samples"] == []
    assert safe["where"] == safe["target_where"] == "[redacted]"
    assert [d.keys() for d in original["diagnoses"]] == [d.keys() for d in safe["diagnoses"]]
    for raw, redacted in zip(original["diagnoses"], safe["diagnoses"], strict=True):
        assert {k: v for k, v in raw.items() if k != "message"} == {
            k: v for k, v in redacted.items() if k != "message"
        }
    for field in original.keys() - {
        "elapsed_seconds",
        "where",
        "target_where",
        "samples",
        "diagnoses",
    }:
        assert original[field] == safe[field], field


@pytest.mark.postgres
def test_redacted_postgres_subprocess_and_budgets(
    pg_redaction_data: tuple[str, str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    uri, source, target = pg_redaction_data
    args = _pg_args(uri, source, uri, target)
    normal = subprocess.run(
        [sys.executable, "-m", "whydiff", *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    protected = subprocess.run(
        [sys.executable, "-m", "whydiff", *args, "--redact"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert normal.returncode == protected.returncode == 1
    original = json.loads(normal.stdout)
    assert original["row_comparison"] == "complete"
    assert original["counts"] == {"source": 10, "target": 11}
    assert original["changed"] == 3
    assert original["duplicated_source"] == 7 and original["duplicated_target"] == 8
    assert original["duplicate_key_rows_source_total"] == 8
    assert original["duplicate_key_rows_target_total"] == 9
    assert any(sample["kind"] == "duplicated" for sample in original["samples"])
    _assert_parity(original, json.loads(protected.stdout))
    assert "WARNING PostgreSQL transport opt-in" in protected.stderr
    assert "c4_pg_" not in protected.stdout + protected.stderr and uri not in protected.stderr

    for budget, coverage, inspected in ((9, "partial", 1), (8, "not_inspected", 0)):
        capped = [*args, "--max-rows", str(budget)]
        assert main(capped) == 1
        original = json.loads(capsys.readouterr().out)
        assert main([*capped, "--redact"]) == 1
        captured = capsys.readouterr()
        safe = json.loads(captured.out)
        assert safe["row_comparison"] == coverage
        assert safe["buckets"]["inspected"] == inspected
        assert safe["buckets"]["row_budget"] == budget and safe["truncated"]
        assert "row budget" in captured.err
        assert "c4_pg_" not in captured.out + captured.err
        _assert_parity(original, safe)

    cast = "cast('c4_postgres_driver_literal' as integer) > 0"
    assert main([*args, "--target-where", cast]) == 2
    assert "c4_postgres_driver_literal" in capsys.readouterr().err
    assert main([*args, "--target-where", cast, "--redact"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "target count failed after" in captured.err
    assert "c4_postgres_driver_literal" not in captured.err and "Traceback" not in captured.err


@pytest.mark.postgres
@pytest.mark.duckdb
def test_redacted_mixed_backend_parity(
    pg_redaction_data: tuple[str, str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    uri, source, _ = pg_redaction_data
    values = ", ".join(f"({key}, '{value}', '{tag}')" for key, value, tag in _budget_rows()[1])
    path = duckdb_file(
        tmp_path,
        f"create table rhs(id int, payload text, tag text); insert into rhs values {values}",
    )
    args = _pg_args(uri, source, f"duckdb://{path}", "rhs")
    assert main(args) == 1
    original = json.loads(capsys.readouterr().out)
    assert main([*args, "--redact"]) == 1
    captured = capsys.readouterr()
    safe = json.loads(captured.out)
    _assert_parity(original, safe)
    assert safe["source"] == f"postgres:{source}" and safe["target"] == "duckdb:rhs"
    assert safe["counts"] == {"source": 10, "target": 11}
    assert "source checksums" in captured.err and "target checksums" in captured.err
    assert "c4_pg_" not in captured.out + captured.err and path not in captured.err
