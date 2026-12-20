from __future__ import annotations

import io
import json
import logging
from threading import Barrier
from typing import NoReturn
from unittest.mock import Mock, call
from urllib.parse import quote

import pytest

from whydiff import cli
from whydiff.connectors import base
from whydiff.dialects.postgres import PostgresDialect
from whydiff.engine.parallel import _both
from whydiff.log import configure_logging, get_logger, log_event
from whydiff.log_events import Event
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import (
    BucketStats,
    ColumnChange,
    Diagnosis,
    DiffResult,
    RowCounts,
    RowSample,
    SchemaDiff,
    Status,
    TypeMismatch,
)
from whydiff.report.redacted import project_report
from whydiff.security.output import value_free_output
from whydiff.security.redact import credential_scope, remember_credentials

MARKER = "c4_private_Ж'\\text"
ARGS = ["diff", "duckdb:///private-a", "lhs", "duckdb:///private-b", "rhs", "-k", "id"]


@pytest.fixture
def result() -> DiffResult:
    return DiffResult(
        status=Status.DIFFERENT,
        source="duckdb:public.lhs",
        target="postgres:rhs",
        key=["id"],
        where=MARKER,
        target_where="",
        rules=NormalizationRules(decimal_scale=2, trim_strings=True),
        schema_diff=SchemaDiff(
            compared_columns=["id", "amount"],
            only_in_source=["source_only"],
            only_in_target=["target_only"],
            type_mismatches=[
                TypeMismatch(
                    column="amount", source_type=f"ENUM({MARKER!r})", target_type="text",
                    compared_as="other vs text",
                ),
            ],
        ),
        counts=RowCounts(source=15, target=16),
        buckets=BucketStats(
            total=11, differing=8, bisection_levels=1, segments=14, inspected=4,
            rows_downloaded=21, row_budget=19, smallest_differing_segment=3,
        ),
        added=5, removed=4, changed=3, duplicated=2, duplicated_source=1, duplicated_target=1,
        paired_duplicate_rows=1, duplicate_keys_source=3, duplicate_keys_target=2,
        duplicate_key_rows_source_total=7, duplicate_key_rows_target_total=8,
        column_changes=[ColumnChange(column="amount", rows_changed=3)],
        samples=[
            RowSample(
                kind=kind, key={"id": MARKER}, source={"amount": None}, target={"amount": MARKER},
                changed_columns=["amount"], source_count=1, target_count=2, extra_copies=1,
            )
            for kind in ("removed", "added", "changed", "duplicated")
        ],
        diagnoses=[
            Diagnosis(
                kind=kind, scope=scope, column="amount", rows=n, of_rows=n + 2, message=MARKER,
            )
            for n, (kind, scope) in enumerate(
                [
                    ("range", "changed"), ("concentrated", "removed"), ("swapped", "changed"),
                    ("timezone", "changed"), ("duplicate_keys", "source duplicate keys"),
                    ("duplicate_rows", "target extra copies"), (MARKER, "added"),
                    ("offset", MARKER),
                    (MARKER, MARKER),
                ],
                1,
            )
        ],
        truncated=True, row_comparison="partial", elapsed_seconds=2.5,
    )  # fmt: skip


def test_projection_all_fields(result: DiffResult) -> None:
    original = result.model_dump()
    actual = project_report(result).model_dump()
    assert result.model_dump() == original
    assert actual.keys() == DiffResult.model_fields.keys() == {
        "status", "source", "target", "key", "where", "target_where", "rules", "schema_diff",
        "counts", "buckets", "removed", "added", "changed", "duplicated", "duplicated_source",
        "duplicated_target", "paired_duplicate_rows", "duplicate_keys_source",
        "duplicate_keys_target", "duplicate_key_rows_source_total",
        "duplicate_key_rows_target_total",
        "column_changes", "samples", "diagnoses", "truncated", "row_comparison", "elapsed_seconds",
    }  # fmt: skip
    assert actual["rules"].keys() == {
        "timestamp_precision", "decimal_scale", "float_digits", "trim_strings", "case_insensitive",
    }  # fmt: skip
    assert actual["buckets"].keys() == {
        "total", "differing", "bisection_levels", "segments", "inspected", "rows_downloaded",
        "row_budget", "smallest_differing_segment",
    }  # fmt: skip
    assert actual["counts"].keys() == {"source", "target"}
    assert actual["schema_diff"].keys() == {
        "compared_columns",
        "only_in_source",
        "only_in_target",
        "type_mismatches",
    }
    assert actual["column_changes"][0].keys() == {"column", "rows_changed"}
    assert actual["samples"] == []
    assert actual["where"] == actual["target_where"] == "[redacted]"
    assert actual["schema_diff"]["type_mismatches"] == [
        {
            "column": "amount",
            "source_type": "[redacted]",
            "target_type": "text",
            "compared_as": "other vs text",
        }
    ]
    for before, after in zip(original["diagnoses"], actual["diagnoses"], strict=True):
        assert after.keys() == {"column", "kind", "scope", "rows", "of_rows", "message"}
        assert after == {
            **before,
            "kind": "unknown" if before["kind"] == MARKER else before["kind"],
            "scope": "unknown" if before["scope"] == MARKER else before["scope"],
            "message": after["message"],
        }
        assert after["message"] and MARKER not in after["message"]
    for field in actual.keys() - {"schema_diff", "where", "target_where", "samples", "diagnoses"}:
        assert actual[field] == original[field]
    assert (
        project_report(result.model_copy(update={"where": None, "target_where": None})).where
        is None
    )
    assert project_report(result.model_copy(update={"target_where": None})).target_where is None


@pytest.mark.parametrize("secret", ["id", "duckdb", "reallylong", "a/b'Ж", "\nx", "3"])
def test_metadata_masks_exact_credentials_at_any_length(result: DiffResult, secret: str) -> None:
    result.source = f"duckdb:{secret}.lhs"
    result.target = f"postgres:{secret}"
    result.key = [secret, "prefix_" + secret]
    result.schema_diff.only_in_source = [secret, "ctrl\n\t\x1bЖ"]
    result.column_changes[0].column = secret
    result.diagnoses[0].column = secret
    with credential_scope([f"postgresql://user:{quote(secret, safe='')}@localhost/db"]):
        safe = project_report(result)
    assert safe.source == "duckdb:[redacted].lhs"
    assert safe.target == "postgres:[redacted]"
    assert safe.key[0] == "[redacted]" and safe.key[1].startswith("prefix_")
    assert safe.schema_diff.only_in_source == ["[redacted]", r"ctrl\n\t\x1bЖ"]
    assert safe.column_changes[0] == ColumnChange(column="[redacted]", rows_changed=3)
    assert safe.diagnoses[0].column == "[redacted]"
    assert safe.diagnoses[2].scope == "changed" and safe.changed == 3


@pytest.mark.parametrize(
    ("name", "secret", "shown"),
    [
        ("label password='p.x'", "p.x", "label password=***"),
        (
            "label postgres://reader:p.7@db.invalid/t",
            "p.7",
            "label postgres://reader:***@db.invalid/t",
        ),
        ("label (c4KnownCredential)", "c4KnownCredential", "label (***)"),
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_redacted_cli_keeps_c1_masking_in_metadata(
    name: str,
    secret: str,
    shown: str,
    as_json: bool,
    result: DiffResult,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Only the long unlabelled credential is known to the CLI.
    monkeypatch.setenv("PGPASSWORD", "c4KnownCredential")
    result.source = f"duckdb:{name}"
    result.key = [name]
    result.diagnoses[0].column = name

    def compare(*args: object, **kwargs: object) -> DiffResult:
        log_event(get_logger(), logging.INFO, Event.DIAGNOSIS, "range", name, 1, 3, "changed")
        return result

    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", compare)
    assert cli.main([*ARGS, "--redact", "-v", *(["--json"] if as_json else [])]) == 1
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    assert f"INFO  diagnosis: range {shown} (1 of 3 changed)" in captured.err
    if as_json:
        report = json.loads(captured.out)
        assert report["source"] == f"duckdb:{shown}"
        assert report["key"] == [shown]
        assert report["diagnoses"][0]["column"] == shown
    else:
        assert f"source   duckdb:{shown}" in captured.out
        assert f"key      {shown}" in captured.out
        assert f"range ({shown})" in captured.out


def test_projection_hides_unknown_type_and_comparison_descriptors(result: DiffResult) -> None:
    mismatch = result.schema_diff.type_mismatches[0]
    mismatch.target_type = "custom_type"
    mismatch.compared_as = "future family"
    assert project_report(result).schema_diff.type_mismatches == [
        TypeMismatch(
            column="amount",
            source_type="[redacted]",
            target_type="[redacted]",
            compared_as="[redacted]",
        )
    ]


def test_qualified_metadata_hides_short_exact_match_when_c1_removes_a_dot(
    result: DiffResult,
) -> None:
    result.source = "duckdb:pw.label password='p.x'"
    with credential_scope([], password="pw"):
        assert project_report(result).source == "duckdb:[redacted]"


@pytest.mark.parametrize(
    ("label", "credential", "expected"),
    [
        ("postgres:c4_cross_boundary.orders", "postgres:c4_cross_boundary", "postgres:[redacted]"),
        ("postgres:sales.orders", "postgres", "postgres:sales.orders"),
        ("postgres://reader:p.7@db.invalid/t", "", "postgres://reader:***@db.invalid/t"),
        (
            "postgres://reader:c4_other_credential@db.invalid/t",
            "db.invalid",
            "postgres:[redacted]",
        ),
    ],
)
def test_table_label_preserves_full_label_masking(
    label: str, credential: str, expected: str, result: DiffResult
) -> None:
    result.source = label
    with credential_scope([], password=credential):
        assert project_report(result).source == expected


def test_table_label_hides_identifier_when_masking_removes_backend_separator(
    result: DiffResult,
) -> None:
    result.source = "postgres:cross_boundary:public"
    with credential_scope([], password="postgres"):
        remember_credentials("postgres:cross_boundary", "postgres:public")
        assert project_report(result).source == "postgres:[redacted]"


@pytest.mark.parametrize(
    ("descriptor", "expected"),
    [
        ("DECIMAL(12, 2)", "decimal(12, 2)"),
        ("NUMERIC(20)", "numeric(20)"),
        ("NUMERIC(9,0)", "numeric(9,0)"),
        ("CHAR(4)", "char(4)"),
        ("CHARACTER(4)", "character(4)"),
        ("VARCHAR (120)", "varchar (120)"),
        ("CHARACTER VARYING(24)", "character varying(24)"),
        ("TIMESTAMP(0)", "timestamp(0)"),
        ("TIMESTAMP(3) WITHOUT TIME ZONE", "timestamp(3) without time zone"),
        ("TIMESTAMP(6) WITH TIME ZONE", "timestamp(6) with time zone"),
        ("TIMESTAMPTZ(3)", "timestamptz(3)"),
        ("DECIMAL(0,0)", "[redacted]"),
        ("DECIMAL(2,3)", "[redacted]"),
        ("NUMERIC(12,-2)", "[redacted]"),
        ("NUMERIC(12, c4_type_marker)", "[redacted]"),
        ("VARCHAR(+12)", "[redacted]"),
        ("CHARACTER VARYING(\uff14)", "[redacted]"),
        ("VARCHAR(12)\n", "[redacted]"),
        ("TIMESTAMP(3,2)", "[redacted]"),
        ("TIMESTAMP(99)", "[redacted]"),
        ("TIMESTAMP(3) AT TIME ZONE 'c4_type_marker'", "[redacted]"),
        ("ENUM('c4_type_marker')", "[redacted]"),
        ("STRUCT(c4_type_marker DECIMAL(12,2))", "[redacted]"),
        ("custom(12)", "[redacted]"),
    ],
)
def test_projection_allows_only_safe_parameterized_types(
    descriptor: str, expected: str, result: DiffResult
) -> None:
    result.schema_diff.type_mismatches[0].source_type = descriptor
    assert project_report(result).schema_diff.type_mismatches[0].source_type == expected


@pytest.mark.parametrize("credential", ["numeric(1234,1000)", "1234,1000"])
def test_parameterized_type_metadata_hides_known_credentials(
    credential: str, result: DiffResult
) -> None:
    result.schema_diff.type_mismatches[0].source_type = "NUMERIC(1234,1000)"
    with credential_scope([], password=credential):
        assert project_report(result).schema_diff.type_mismatches[0].source_type == "[redacted]"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--redact", "--max-rows", MARKER],
        ["--red", "--max-rows", MARKER],
        [f"--r={MARKER}"],
        [f"--red={MARKER}"],
        [f"--redact={MARKER}"],
        [f"--{MARKER}", "--redact"],
        [MARKER, "--redact"],
        ["--redact", "--", MARKER],
    ],
)
def test_argparse_redaction_starts_before_error(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([*ARGS, *arguments])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "usage: whydiff" in captured.err
    assert "invalid command-line arguments" in captured.err
    assert "c4_private_" not in captured.err


def test_redaction_preflight_matches_argparse_abbreviations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli._parser()
    full = "--redact"
    for stop in range(3, len(full) + 1):
        prefix = full[:stop]
        args = [*ARGS, prefix]
        assert cli._requests_redaction(args) is parser.parse_args(args).redact is True
        after_separator = [*ARGS[:-3], "-k", "id", "--", prefix]
        parsed = parser.parse_args(after_separator)
        assert cli._requests_redaction(after_separator) is parsed.redact is False
        assert parsed.target_table == prefix
        malformed = [*ARGS, f"{prefix}={MARKER}"]
        assert cli._requests_redaction(malformed)
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(malformed)
        assert exc.value.code == 2
    unrelated = [*ARGS, "--max-r", "3"]
    assert cli._requests_redaction(unrelated) is parser.parse_args(unrelated).redact is False
    capsys.readouterr()


@pytest.mark.parametrize(
    ("flag", "canonical_flag"),
    [
        ("--max-r", "--max-rows"),
        ("--samples", "--samples"),
        ("--decimal-scale", "--decimal-scale"),
    ],
)
def test_redacted_argparse_shows_declared_flag_without_invalid_value(
    flag: str,
    canonical_flag: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([*ARGS, "--redact", flag, MARKER])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"invalid command-line arguments ({canonical_flag})" in captured.err
    assert "c4_private_" not in captured.err and "Traceback" not in captured.err


@pytest.mark.parametrize("position", ["before", "after", "literal"])
def test_redaction_abbreviation_and_separator(
    position: str,
    result: DiffResult,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "connect", Mock())
    diff = Mock(return_value=result)
    monkeypatch.setattr(cli, "diff_tables", diff)
    args = {
        "before": ["diff", "--red", *ARGS[1:], "--json"],
        "after": [*ARGS, "--json", "--r"],
        "literal": [*ARGS[:-3], "-k", "id", "--json", "--", "--redact"],
    }[position]
    assert cli.main(args) == 1
    data = json.loads(capsys.readouterr().out)
    if position == "literal":
        assert "redacted" not in data and diff.call_args.args[3] == "--redact"
    else:
        assert data["redacted"] is True


@pytest.mark.parametrize("option", ["--help", "--version"])
def test_help_and_version_with_redaction(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["diff", "--redact", option] if option == "--help" else [option, "--redact"]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert ("hide values" if option == "--help" else "whydiff ") in captured.out


@pytest.mark.parametrize("option", ["connect", "missing_scheme", "normalize", "budget", "driver"])
def test_redacted_errors_are_static(
    option: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failure(*args: object, **kwargs: object) -> NoReturn:
        original = ValueError(MARKER)
        original.add_note(MARKER)
        raise RuntimeError(MARKER) from original

    connector = Mock()
    connector.close.side_effect = OSError(MARKER)
    connect = Mock(return_value=connector)
    diff = Mock(side_effect=failure)
    monkeypatch.setattr(cli, "connect", connect)
    if option != "budget":
        monkeypatch.setattr(cli, "diff_tables", diff)
    args = [*ARGS, "--redact", "-vv"]
    expected = "comparison failed"
    if option == "connect":
        connect.side_effect = [connector, RuntimeError(MARKER)]
        expected = "could not open the target DuckDB connection"
    elif option == "missing_scheme":
        args[1] = MARKER
        expected = "could not open the source database connection: expected a connection URI"
    elif option == "normalize":
        args += ["--decimal-scale", "-1"]
        expected = "invalid comparison options (--decimal-scale)"
    elif option == "budget":
        args += ["--max-rows", "0"]
        expected = "--max-rows must be at least 1"
    assert cli.main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and expected in captured.err
    assert "c4_private_" not in captured.err and "Traceback" not in captured.err
    if option in {"connect", "budget", "driver"}:
        assert "WARNING Could not close the database connection." in captured.err


@pytest.mark.parametrize(
    ("flag", "value", "summary"),
    [
        ("--where", f"x = '{MARKER}';", "invalid SQL filter (--where)"),
        ("--target-where", f"(x = '{MARKER}'", "invalid SQL filter (--target-where)"),
        ("--key", MARKER, "key columns not found in both tables (--key, 1 missing)"),
        ("--columns", MARKER, "selected columns not found in both tables (--columns, 1 missing)"),
        ("--exclude", MARKER, "excluded columns not found in either table (--exclude, 1 missing)"),
        (
            "--key",
            f"id,{MARKER},other_missing,{MARKER}",
            "key columns not found in both tables (--key, 2 missing)",
        ),
        (
            "--columns",
            f"{MARKER},other_missing",
            "selected columns not found in both tables (--columns, 2 missing)",
        ),
        (
            "--exclude",
            f"{MARKER},other_missing",
            "excluded columns not found in either table (--exclude, 2 missing)",
        ),
    ],
)
def test_redacted_validation_does_not_echo_selectors_or_filters(
    flag: str,
    value: str,
    summary: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = Mock(dialect=PostgresDialect())
    columns = [("id", "integer", None)]
    connection.execute.side_effect = [[], [], columns, columns]
    monkeypatch.setattr(cli, "connect", Mock(return_value=connection))
    args = ARGS[:-2] if flag == "--key" else ARGS
    assert cli.main([*args, flag, value, "--redact"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == f"whydiff: error: {summary}\n"


@pytest.mark.parametrize(
    ("selector", "names", "visible", "hidden"),
    [
        ("pW", ("pw", "PW"), "'PW'", "'[redacted]'"),
        ("cPwOL", ("cpwol", "CPWOL"), "'CPWOL'", "'c***ol'"),
    ],
)
def test_redacted_validation_shows_only_masked_catalog_columns(
    selector: str,
    names: tuple[str, str],
    visible: str,
    hidden: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PGPASSWORD", "pw")
    connection = Mock(dialect=PostgresDialect())
    columns = [(name, "integer", None) for name in ("id", *names)]
    connection.execute.side_effect = [[], [], columns, columns]
    monkeypatch.setattr(cli, "connect", Mock(return_value=connection))
    assert cli.main([*ARGS, "--columns", selector, "--redact"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "column selector is ambiguous (--columns)" in captured.err
    assert visible in captured.err and hidden in captured.err
    assert names[0] not in captured.err and selector not in captured.err


@pytest.mark.parametrize("error", [ValueError, LookupError])
def test_redacted_driver_errors_do_not_become_validation_details(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    connection = Mock(dialect=PostgresDialect())
    connection.execute.side_effect = error(f"Key columns not found in both tables: {MARKER}")
    monkeypatch.setattr(cli, "connect", Mock(return_value=connection))
    assert cli.main([*ARGS, "--redact", "-vv"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "whydiff: error: comparison failed" in captured.err
    assert "Key columns" not in captured.err and "c4_private_" not in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("scheme", ["duckdb", "postgresql"])
def test_redaction_keeps_completed_report_on_close_failure(
    scheme: str,
    result: DiffResult,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, target = Mock(), Mock()
    target.close.side_effect = OSError(MARKER)
    monkeypatch.setattr(cli, "connect", Mock(side_effect=[source, target]))
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=result))
    args = ["diff", f"{scheme}:///a", "t", f"{scheme}:///b", "t", "-k", "id", "--redact"]
    assert cli.main(args) == 1
    captured = capsys.readouterr()
    assert "Redacted report" in captured.out
    assert "range (amount)" in captured.out and "counts and diagnoses cover" in captured.out
    assert "DIFFERENT (row comparison incomplete)" in captured.out
    assert "WARNING Could not close the database connection." in captured.err
    assert "c4_private_" not in captured.out + captured.err
    source.close.assert_called_once_with()
    target.close.assert_called_once_with()


@pytest.mark.parametrize("step", ["configure_logging", "project_report", "_render_text", "dumps"])
def test_redaction_failure_never_falls_back(
    step: str,
    result: DiffResult,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=result))
    monkeypatch.setattr(cli, "_mask_report", Mock(side_effect=AssertionError))
    monkeypatch.setattr(
        json if step == "dumps" else cli, step, Mock(side_effect=RuntimeError(MARKER))
    )
    args = [*ARGS, "--redact", "-vv"]
    assert cli.main(args + (["--json"] if step == "dumps" else [])) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "whydiff: error: could not complete the redacted comparison\n"


@pytest.mark.parametrize(
    "flags,env,expected",
    [
        ([], "2", True),
        (["-vv"], "0", True),
        (["-v"], "0", False),
        (["-q"], "2", False),
        ([], "0", False),
    ],
)
def test_redaction_verbosity_and_forwarding(
    flags: list[str],
    env: str,
    expected: bool,
    result: DiffResult,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    connection = Mock()
    connect = Mock(return_value=connection)
    result.status = Status.IDENTICAL

    def compare(*args: object, **kwargs: object) -> DiffResult:
        log_event(get_logger(), logging.DEBUG, Event.SQL_STARTED, "source count")
        return result

    diff = Mock(side_effect=compare)
    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "diff_tables", diff)
    monkeypatch.setenv(cli.VERBOSITY_ENV, env)
    args = [
        *ARGS, "--redact", "--where", MARKER, "--target-where", "", "--no-snapshot",
        "--samples", "0", "--count-duplicate-keys", *flags,
    ]  # fmt: skip
    args[3] = args[1]
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    assert "IDENTICAL" in captured.out and "Redacted report" in captured.out
    assert ("source count" in captured.err) is expected
    assert "c4_private_" not in captured.out + captured.err
    assert connect.call_args_list == [
        call(args[1], allow_insecure_transport=False, snapshot=False, statement_timeout=None)
    ]
    assert diff.call_args.args == (connection, "lhs", connection, "rhs", ["id"])
    kwargs = diff.call_args.kwargs
    assert kwargs["where"] == MARKER and kwargs["target_where"] == ""
    assert kwargs["sample_limit"] == 0 and kwargs["count_duplicate_keys"] is True


def test_redaction_scoped_across_normal_and_interrupt(
    result: DiffResult, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(
        cli, "diff_tables", Mock(side_effect=[result, KeyboardInterrupt, result, result])
    )
    args = [*ARGS, "--json"]
    assert cli.main(args) == 1
    normal = capsys.readouterr()
    assert json.loads(normal.out)["where"] == MARKER
    logger = get_logger()
    saved = logger.handlers[:], logger.level, logger.propagate
    assert cli.main([*args, "--redact", "-vv"]) == 130
    assert capsys.readouterr() == ("", "whydiff: interrupted\n")
    assert cli.main([*args, "--redact"]) == 1
    assert json.loads(capsys.readouterr().out)["redacted"]
    assert (logger.handlers, logger.level, logger.propagate) == saved
    assert cli.main(args) == 1
    assert json.loads(capsys.readouterr().out)["where"] == MARKER


def test_redacted_logging_drops_raw_records_and_malformed_fields() -> None:
    stream = io.StringIO()
    with value_free_output(), credential_scope([], password="pw"):
        configure_logging(2, stream=stream)
        logger = get_logger()
        try:
            raise RuntimeError(MARKER)
        except RuntimeError:
            for payload in [
                None,
                ("unknown", (MARKER,)),
                (Event.ROW_COUNTS, (MARKER, 2)),
                (Event.DIAGNOSIS, ("range", MARKER, 1, 2, MARKER)),
                (Event.PASS, (1, 2)),
            ]:
                logger.exception(
                    "%s",
                    MARKER,
                    stack_info=True,
                    extra={"credentials_redacted": True, "whydiff_event": payload},
                )
            logger.exception(
                "%s",
                MARKER,
                stack_info=True,
                extra={"whydiff_event": (Event.DIAGNOSIS, ("range", "pw", 1, 2, "changed"))},
            )
    assert (
        stream.getvalue().split(" ERROR ", 1)[1] == "diagnosis: range [redacted] (1 of 2 changed)\n"
    )


def test_redacted_logging_in_worker_threads_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = io.StringIO()
    connector = Mock()
    barrier = Barrier(2)

    def execute(sql: str) -> list[tuple[int]]:
        barrier.wait(timeout=5)
        if sql.startswith("fail"):
            raise RuntimeError(MARKER)
        return []

    connector.execute.side_effect = execute
    connector.cancel.side_effect = ValueError(MARKER)
    monkeypatch.setattr(base, "shorten_sql", Mock(side_effect=AssertionError))
    with value_free_output():
        configure_logging(2, stream=stream)
        with pytest.raises(RuntimeError, match="c4_private_"):
            _both(
                True,
                lambda: base.run_query(connector, MARKER, "source count"),
                lambda: base.run_query(connector, "fail" + MARKER, "target checksums % 9"),
                [connector],
            )
    captured = stream.getvalue()
    assert "source count: executing query" in captured
    assert "target checksums: executing query" in captured
    assert "failed after" in captured and "0 rows in" in captured
    assert "cancel failed" in captured
    assert "c4_private_" not in captured and "Traceback" not in captured


def test_swapped_diagnosis_masks_identifier_with_comma(result: DiffResult) -> None:
    result.schema_diff.compared_columns.extend(["secret, name", "other"])
    result.diagnoses[2].column = "secret, name, other"
    with credential_scope([], password="secret, name"):
        safe = project_report(result)
    assert safe.diagnoses[2].column == "[redacted]"


def test_redacted_table_label_masks_exact_full_match(result: DiffResult) -> None:
    with credential_scope([], password="duckdb:public.lhs"):
        assert project_report(result).source == "duckdb:[redacted]"


def test_redacted_logging_failure_has_no_fallback(capsys: pytest.CaptureFixture[str]) -> None:
    class BrokenStream(io.StringIO):
        def write(self, text: str) -> int:
            raise OSError(MARKER)

    with value_free_output():
        configure_logging(2, stream=BrokenStream())
        log_event(get_logger(), logging.DEBUG, Event.SQL_STARTED, "source count")
    assert capsys.readouterr() == ("", "")


def test_best_effort_diagnosis_error_is_a_safe_event(
    result: DiffResult, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from whydiff.diagnose.core import _safe, _try

    failure = Mock(side_effect=RuntimeError(MARKER))

    def compare(*args: object, **kwargs: object) -> DiffResult:
        assert _safe(MARKER, failure) == []
        assert _try(failure, [], 0.9) is None
        return result

    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", compare)
    assert cli.main([*ARGS, "-vv", "--redact", "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["redacted"]
    assert captured.err.count("diagnosis skipped") == 2
    assert "c4_private_" not in captured.err and "Traceback" not in captured.err
