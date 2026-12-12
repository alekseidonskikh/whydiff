from __future__ import annotations

import json
import runpy
import sys
from unittest.mock import Mock, call

import pytest

from whydiff import cli
from whydiff.cli import main
from whydiff.normalize.rules import NormalizationRules
from whydiff.report.models import BucketStats, DiffResult, RowCounts, RowSample, SchemaDiff, Status


def _result() -> DiffResult:
    return DiffResult(
        status=Status.IDENTICAL,
        source="source",
        target="target",
        key=["id", "region"],
        rules=NormalizationRules(),
        schema_diff=SchemaDiff(compared_columns=["id", "region", "value"]),
        counts=RowCounts(source=0, target=0),
        buckets=BucketStats(total=1, differing=0),
    )


@pytest.mark.parametrize("same_uri", [False, True])
def test_cli_forwards_options_and_reuses_connection(
    same_uri: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_uri = "duckdb:///source.duckdb"
    target_uri = source_uri if same_uri else "duckdb:///target.duckdb"
    source, target = Mock(), Mock()
    connect = Mock(side_effect=[source, target])
    diff = Mock(return_value=_result())
    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "diff_tables", diff)
    args = [
        "diff", source_uri, "src", target_uri, "tgt", "-k", "id, region", "-c", "value",
        "-x", "loaded_at", "--where", "id > 0", "--target-where", "id > 1",
        "--timestamp-precision", "3", "--decimal-scale", "2", "--float-digits", "7",
        "--trim", "--ignore-case", "--bucket-size", "17", "--leaf-size", "4",
        "--bisection-threshold", "9", "--no-bisect", "--max-rows", "31", "--samples", "2",
        "--statement-timeout", "2.5", "--no-snapshot", "--count-duplicate-keys",
    ]  # fmt: skip
    assert main(args) == 0
    expected_calls = [call(source_uri, statement_timeout=2.5, snapshot=False)]
    if not same_uri:
        expected_calls.append(call(target_uri, statement_timeout=2.5, snapshot=False))
    assert connect.call_args_list == expected_calls
    diff.assert_called_once_with(
        source,
        "src",
        source if same_uri else target,
        "tgt",
        ["id", "region"],
        columns=["value"],
        exclude=["loaded_at"],
        rules=NormalizationRules(
            timestamp_precision=3,
            decimal_scale=2,
            float_digits=7,
            trim_strings=True,
            case_insensitive=True,
        ),
        where="id > 0",
        target_where="id > 1",
        bucket_size=17,
        leaf_size=4,
        bisection_threshold=9,
        max_bisection_levels=0,
        max_rows=31,
        sample_limit=2,
        count_duplicate_keys=True,
    )
    source.close.assert_called_once_with()
    if same_uri:
        target.close.assert_not_called()
    else:
        target.close.assert_called_once_with()


@pytest.mark.parametrize("during_connect", [False, True])
def test_cli_interrupt_closes_connections(
    during_connect: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source, target = Mock(), Mock()
    connect = Mock(side_effect=[source, KeyboardInterrupt() if during_connect else target])
    diff = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "diff_tables", diff)
    args = ["diff", "duckdb:///a", "t", "duckdb:///b", "t", "-k", "id"]
    assert main(args) == 130
    source.close.assert_called_once_with()
    if during_connect:
        target.close.assert_not_called()
        diff.assert_not_called()
    else:
        target.close.assert_called_once_with()
        diff.assert_called_once()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "whydiff: interrupted\n"


def test_module_entry_point(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["whydiff", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("whydiff", run_name="__main__")
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("whydiff ")


def test_cli_errors_hide_passwords(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["diff", "oracle://bob:s3cr3t@db/x", "t", "duckdb://", "t", "-k", "id"])
    err = capsys.readouterr().err
    assert code == 2
    assert "s3cr3t" not in err and "Unsupported" in err


@pytest.mark.parametrize("extra", [[], ["--max-rows"]])
def test_argparse_errors_hide_credentials(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["diff", "duckdb://", "t", "duckdb://", "t", "-k", "id"]
    uri = "postgresql://test:parser-secret%40test@localhost/test?sslpassword=key-secret"
    with pytest.raises(SystemExit) as exc:
        main([*args, *extra, uri])

    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.out == ""
    assert "usage: whydiff" in captured.err
    assert "parser-secret" not in captured.err and "key-secret" not in captured.err


@pytest.mark.parametrize("failing_side", ["source", "target"])
def test_connection_error_masks_both_uris_credentials(
    failing_side: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source, target = Mock(), Mock()
    error = RuntimeError("connect failed for synth-source@home and synth-target&key")
    connections = [error, target] if failing_side == "source" else [source, error]
    monkeypatch.setattr(cli, "connect", Mock(side_effect=connections))
    args = [
        "diff",
        "postgresql://u:synth-source%40home@localhost/db",
        "t",
        "postgresql://localhost/db?sslpassword=synth-target%26key",
        "t",
        "-k",
        "id",
        "-vv",
    ]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "connect failed for *** and ***" in captured.err
    assert "Traceback" in captured.err
    assert "synth-source" not in captured.err and "synth-target" not in captured.err
    assert source.close.call_count == (failing_side == "target")


@pytest.mark.parametrize("output_format", ["text", "json"])
def test_report_masks_credentials_without_changing_result(
    output_format: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "synth-credential'\\value"
    monkeypatch.setenv("PGPASSWORD", secret)
    result = _result()
    result.where = f"note <> {secret!r}"
    result.target_where = f"tag = '{secret}'"
    result.samples.append(RowSample(kind="removed", key={secret: "1", "***": "2"}))
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=result))
    args = ["diff", "duckdb://", "src", "duckdb://", "tgt", "-k", "id"]
    if output_format == "json":
        args.append("--json")

    assert main(args) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "synth-credential" not in captured.out
    assert result.target_where == f"tag = '{secret}'"
    if output_format == "json":
        data = json.loads(captured.out)
        assert data["status"] == "identical"
        assert data["target_where"] == "tag = '***'"
        assert data["samples"][0]["key"] == {"***": "1", "****": "2"}
    else:
        assert "IDENTICAL" in captured.out and "tag = '***'" in captured.out


def test_cli_names_the_flag_of_a_bad_value(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["diff", "duckdb://", "t", "duckdb://", "t", "-k", "id", "--timestamp-precision", "9"]
    code = main(args)
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("whydiff: error: --timestamp-precision: ")
    assert "pydantic" not in err


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 0), ("", 0), ("invalid", 0), ("0", 0), ("1", 1), ("2", 2)]
)
def test_verbosity_from_environment(
    value: str | None, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is None:
        monkeypatch.delenv("WHYDIFF_VERBOSITY", raising=False)
    else:
        monkeypatch.setenv("WHYDIFF_VERBOSITY", value)
    args = cli._parser().parse_args(["diff", "duckdb://", "a", "duckdb://", "b", "-k", "id"])
    assert cli._verbosity(args) == expected


@pytest.mark.parametrize(("flag", "expected"), [("-q", -1), ("-v", 1), ("-vv", 2)])
def test_verbosity_flags_override_environment(
    flag: str, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WHYDIFF_VERBOSITY", "3")
    args = cli._parser().parse_args(["diff", "duckdb://", "a", "duckdb://", "b", "-k", "id", flag])
    assert cli._verbosity(args) == expected
