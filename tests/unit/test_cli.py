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


@pytest.mark.parametrize("scheme", ["duckdb", "postgresql"])
@pytest.mark.parametrize("error_type", [OSError, RuntimeError])
def test_cli_keeps_report_when_connection_close_fails(
    scheme: str,
    error_type: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, target = Mock(), Mock()
    target.close.side_effect = error_type("synthetic cleanup error")
    result = _result()
    result.status = Status.DIFFERENT
    monkeypatch.setattr(cli, "connect", Mock(side_effect=[source, target]))
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=result))

    args = ["diff", f"{scheme}:///a", "t", f"{scheme}:///b", "t", "-k", "id"]
    assert main([*args, "--json"]) == 1
    captured = capsys.readouterr()
    assert DiffResult.model_validate_json(captured.out).status is Status.DIFFERENT
    assert "WARNING" in captured.err and "synthetic cleanup error" in captured.err
    source.close.assert_called_once_with()
    target.close.assert_called_once_with()


@pytest.mark.parametrize("same_uri", [False, True])
@pytest.mark.parametrize(
    ("scheme", "flags", "source_insecure", "target_insecure"),
    [
        ("postgresql", [], False, False),
        ("postgres", ["--allow-insecure-source"], True, False),
        ("greenplum", ["--allow-insecure-target"], False, True),
        ("postgresql", ["--allow-insecure-source", "--allow-insecure-target"], True, True),
        ("duckdb", ["--allow-insecure-target"], False, False),
    ],
)
def test_cli_forwards_options_and_reuses_connection(
    same_uri: bool,
    scheme: str,
    flags: list[str],
    source_insecure: bool,
    target_insecure: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_uri = f"{scheme}:///source"
    target_uri = source_uri if same_uri else f"{scheme}:///target"
    reuse = same_uri and source_insecure == target_insecure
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
        *flags,
    ]  # fmt: skip
    assert main(args) == 0
    expected_calls = [
        call(
            source_uri,
            statement_timeout=2.5,
            snapshot=False,
            allow_insecure_transport=source_insecure,
        )
    ]
    if not reuse:
        expected_calls.append(
            call(
                target_uri,
                statement_timeout=2.5,
                snapshot=False,
                allow_insecure_transport=target_insecure,
            )
        )
    assert connect.call_args_list == expected_calls
    diff.assert_called_once_with(
        source,
        "src",
        source if reuse else target,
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
    if reuse:
        target.close.assert_not_called()
    else:
        target.close.assert_called_once_with()


def test_cli_closes_source_when_same_uri_target_policy_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = Mock()
    connect = Mock(side_effect=[source, RuntimeError("target connection failed")])
    diff = Mock()
    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "diff_tables", diff)
    uri = "postgresql://localhost/db"
    assert main(["diff", uri, "t", uri, "t", "-k", "id", "--allow-insecure-source"]) == 2
    assert "target connection failed" in capsys.readouterr().err
    assert [item.kwargs["allow_insecure_transport"] for item in connect.call_args_list] == [
        True,
        False,
    ]
    source.close.assert_called_once_with()
    diff.assert_not_called()


def test_cli_names_side_and_hides_secrets_for_transport_input_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    psycopg = pytest.importorskip("psycopg")
    driver_connect = Mock()
    monkeypatch.setattr(psycopg, "connect", driver_connect)
    uri = "greenplum://u:synth-password@localhost/db?sslmode=require&sslpassword=synth-key"
    assert main(["diff", uri, "t", uri, "t", "-k", "id", "--allow-insecure-target", "-vv"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "source PostgreSQL database" in captured.err
    assert "requires sslmode=verify-full" in captured.err
    assert "synth-" not in captured.err and "Traceback" not in captured.err
    driver_connect.assert_not_called()


@pytest.mark.parametrize("side", ["source", "target"])
def test_cli_suggests_only_the_failing_strict_connection_flag(
    side: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    psycopg = pytest.importorskip("psycopg")
    opened = Mock()
    error = psycopg.OperationalError("root certificate file does not exist")
    connect = Mock(side_effect=[error] if side == "source" else [opened, error])
    monkeypatch.setattr(cli, "connect", connect)
    uri = "postgresql://localhost/db"
    other_side = "target" if side == "source" else "source"
    assert main(["diff", uri, "t", uri, "t", "-k", "id", f"--allow-insecure-{other_side}"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    error_line, hint = captured.err.splitlines()
    assert "root certificate file does not exist" in error_line
    assert "whydiff requires verified TLS by default" in hint
    assert f"--allow-insecure-{side} " in hint and f"--allow-insecure-{other_side}" not in hint
    assert opened.close.call_count == (side == "target")


@pytest.mark.parametrize("suffix", ["", " (TLS connections are disabled for this role)"])
def test_cli_suggests_checking_hba_rules_for_a_tls_rejection(
    suffix: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    psycopg = pytest.importorskip("psycopg")
    message = (
        'connection to server at "127.0.0.1", port 5432 failed: '
        'FATAL: no pg_hba.conf entry for host "127.0.0.1", user "reader", '
        f'database "example", SSL encryption{suffix}'
    )
    monkeypatch.setattr(cli, "connect", Mock(side_effect=psycopg.OperationalError(message)))
    uri = "postgresql://localhost/example"
    assert main(["diff", uri, "t", uri, "t", "-k", "id"]) == 2
    error, hint = capsys.readouterr().err.splitlines()
    assert error == f"whydiff: error: {message}"
    assert "Check pg_hba.conf for a rule that allows this TLS connection" in hint
    assert "--allow-insecure-source" in hint
    assert "sslrootcert" not in hint


@pytest.mark.parametrize(
    "message",
    [
        'connection to server at "ssl.example.test", port 5432 failed: Connection refused',
        "failed to resolve host 'sslmode-certificate.invalid'",
        'connection to server at "localhost", port 5432 failed: '
        'FATAL: password authentication failed for user "certificate"',
        'connection to server at "localhost", port 5432 failed: '
        'FATAL: no pg_hba.conf entry for host "127.0.0.1", user "reader", '
        'database "example", no encryption',
        'connection to server at "localhost", port 5432 failed: '
        'FATAL: no pg_hba.conf entry for host "127.0.0.1", user "reader", '
        'database "example", SSL encryption", no encryption',
    ],
)
def test_cli_omits_transport_hint_for_unrelated_failures(
    message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setattr(cli, "connect", Mock(side_effect=psycopg.OperationalError(message)))
    uri = "postgresql://localhost/db"
    assert main(["diff", uri, "t", uri, "t", "-k", "id"]) == 2
    assert capsys.readouterr().err == f"whydiff: error: {message}\n"


def test_cli_warns_when_transport_flags_are_used_for_duckdb(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    connect = Mock()
    monkeypatch.setattr(cli, "connect", connect)
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=_result()))
    assert (
        main(
            [
                "diff",
                "duckdb://",
                "t",
                "duckdb://",
                "t",
                "-k",
                "id",
                "--allow-insecure-source",
                "--allow-insecure-target",
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "--allow-insecure-source is ignored for DuckDB" in err
    assert "--allow-insecure-target is ignored for DuckDB" in err
    connect.assert_called_once_with(
        "duckdb://", statement_timeout=None, snapshot=True, allow_insecure_transport=False
    )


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


@pytest.mark.parametrize("password", ["q7", "synthetic-password"])
def test_argparse_masks_credentials_embedded_in_invalid_option_values(
    password: str, capsys: pytest.CaptureFixture[str]
) -> None:
    uri = f"postgresql://reader:{password}@localhost/db"
    args = ["diff", uri, "t", uri, "t", "-k", "id", "--max-rows", f"pre{password}post"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "invalid int value: 'pre***post'" in error
    assert password not in error


@pytest.mark.parametrize("extra", [[], ["--max-rows"]])
@pytest.mark.parametrize(
    "uri",
    [
        "postgresql://test:parser-secret%40test@localhost/test?sslpassword=key-secret",
        "postgresql://test:parser-secret/with-slash@localhost/test",
        "postgresql://user?tag:parser-secret@localhost/db",
        "postgresql://user name:parser-secret@localhost/db",
        "postgresql://u:parser-secret:part/with-slash@localhost/db",
        "postgresql://u:parser-secret?part/with-slash@localhost/db",
        "postgresql://u:parser-secret,part/with-slash@localhost/db",
    ],
)
def test_argparse_errors_hide_credentials(
    extra: list[str], uri: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["diff", "duckdb://", "t", "duckdb://", "t", "-k", "id"]
    with pytest.raises(SystemExit) as exc:
        main([*args, *extra, uri])

    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.out == ""
    assert "usage: whydiff" in captured.err
    assert "postgresql://" not in captured.err
    assert "parser-secret" not in captured.err and "key-secret" not in captured.err


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        (
            "postgresql://user?tag:connection-secret@localhost/db",
            "postgresql://user?tag:***@localhost/db",
        ),
        ("postgresql://localhost:5432/db@archive", "postgresql://localhost:5432/db@archive"),
        ("postgresql://[::1]:5432/db@archive", "postgresql://[::1]:5432/db@archive"),
        (
            "postgresql://localhost:5432,[::1]:5433/db@archive",
            "postgresql://localhost:5432,[::1]:5433/db@archive",
        ),
        (
            "postgresql://localhost:%35%34%33%32/db@archive",
            "postgresql://localhost:%35%34%33%32/db@archive",
        ),
    ],
)
def test_connection_error_keeps_details_for_valid_uri(
    uri: str, expected: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.delenv("PGPASSWORD", raising=False)
    monkeypatch.setattr(
        psycopg, "connect", Mock(side_effect=RuntimeError(f"cannot connect to {uri}"))
    )

    assert main(["diff", uri, "t", "duckdb://", "t", "-k", "id", "-vv"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"cannot connect to {expected}" in captured.err
    assert "connection/secret" not in captured.err
    assert "connection:secret" not in captured.err and "connection-secret" not in captured.err


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize(
    "uri",
    [
        "postgresql://u:synthetic-secret/part@localhost/db",
        "postgresql://u:synthetic:secret/part@localhost/db",
        "postgresql://u:synthetic?secret/part@localhost/db",
        "postgresql://u:synthetic,secret/part@localhost/db",
    ],
)
def test_ambiguous_uri_connection_failure_hides_driver_details(
    side: str, uri: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    psycopg = pytest.importorskip("psycopg")
    source = Mock()
    error = RuntimeError(f"driver-secret-fragment in {uri}")
    driver_connect = Mock(side_effect=error)
    monkeypatch.setattr(psycopg, "connect", driver_connect)
    monkeypatch.setattr("whydiff.connectors.duckdb.DuckDBConnector", Mock(return_value=source))
    uris = [uri, "duckdb://"] if side == "source" else ["duckdb://", uri]

    assert main(["diff", uris[0], "t", uris[1], "t", "-k", "id", "-vv"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"connect to the {side} PostgreSQL database" in captured.err
    assert "connection URI" in captured.err
    assert "synthetic" not in captured.err and "driver-secret-fragment" not in captured.err
    assert "Traceback" not in captured.err
    driver_connect.assert_not_called()
    assert source.close.call_count == (side == "target")


def test_connection_error_masks_raw_space_username(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uri = "postgresql://user name:connection-secret@localhost/db"
    monkeypatch.setattr(cli, "connect", Mock(side_effect=RuntimeError(f"cannot connect to {uri}")))

    assert main(["diff", uri, "t", "duckdb://", "t", "-k", "id", "-vv"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "connection-secret" not in captured.err


@pytest.mark.parametrize("password", ["q7", "synthetic-password", "SSL"])
@pytest.mark.parametrize("diagnostic", ["connection refused", "SSL error"])
def test_connection_error_and_traceback_mask_embedded_credentials(
    password: str,
    diagnostic: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    psycopg = pytest.importorskip("psycopg")
    error = psycopg.OperationalError(f"{diagnostic}: pre{password}post")
    monkeypatch.setattr(psycopg, "connect", Mock(side_effect=error))
    uri = f"postgresql://reader:{password}@localhost/db"

    assert main(["diff", uri, "t", uri, "t", "-k", "id", "-vv"]) == 2
    stderr = capsys.readouterr().err
    message, traceback = stderr.split("Traceback (most recent call last):", 1)
    shown_diagnostic = diagnostic.replace(password, "***")
    assert f"whydiff: error: {shown_diagnostic}: pre***post" in message
    assert f"OperationalError: {shown_diagnostic}: pre***post" in traceback
    assert password not in stderr
    assert ("whydiff requires verified TLS" in message) == (diagnostic == "SSL error")


@pytest.mark.parametrize("failing_side", ["source", "target"])
@pytest.mark.parametrize("user", ["u", "u?tag", "user%20name"])
def test_connection_error_masks_both_uris_credentials(
    failing_side: str,
    user: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source, target = Mock(), Mock()
    error = RuntimeError("connect failed for synth-source@home and synth-target&key")
    connections = [error, target] if failing_side == "source" else [source, error]
    monkeypatch.setattr(cli, "connect", Mock(side_effect=connections))
    args = [
        "diff",
        f"postgresql://{user}:synth-source%40home@localhost/db",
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
@pytest.mark.parametrize("secret_origin", ["filter", "environment", "uri"])
def test_report_preserves_counts_names_and_filters(
    secret_origin: str,
    output_format: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("PGPASSWORD", raising=False)
    source_uri = "postgresql://localhost/db"
    if secret_origin == "environment":
        monkeypatch.setenv("PGPASSWORD", "postgres")
    elif secret_origin == "uri":
        source_uri = "postgresql://user:1@localhost/db"
    result = _result()
    result.source = "postgres:orders"
    result.status = Status.DIFFERENT
    result.counts = RowCounts(source=1200, target=1198)
    result.removed = 12
    result.changed = 101
    result.where = "password = 1"
    result.samples.append(
        RowSample(kind="removed", key={"id": "12", "postgres": "postgresql", "qty": "10"})
    )
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=result))
    args = ["diff", source_uri, "orders", "duckdb://", "tgt", "-k", "id", "--where", result.where]
    if output_format == "json":
        args.append("--json")

    assert main(args) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    if output_format == "json":
        data = json.loads(captured.out)
        assert data["source"] == "postgres:orders"
        assert data["counts"] == {"source": 1200, "target": 1198}
        assert (data["removed"], data["changed"]) == (12, 101)
        assert data["where"] == "password = 1"
        assert data["samples"][0]["key"] == {"id": "12", "postgres": "postgresql", "qty": "10"}
    else:
        assert "source   postgres:orders" in captured.out
        assert "rows     1,200 vs 1,198  (-2)" in captured.out
        assert "removed  12   " in captured.out and "changed  101" in captured.out
        assert "where    password = 1" in captured.out
        assert "id='12', postgres='postgresql', qty='10'" in captured.out


@pytest.mark.parametrize("flag", ["--where", "--target-where"])
@pytest.mark.parametrize(
    "expression", ["password = 1", "password = 1 and label = 'https://example.test/a'"]
)
def test_sql_filter_does_not_register_a_credential(
    flag: str, expression: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PGPASSWORD", raising=False)
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(
        cli, "diff_tables", Mock(side_effect=RuntimeError("query failed at row 101"))
    )
    args = ["diff", "duckdb://", "src", "duckdb://", "tgt", "-k", "id", flag, expression]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "query failed at row 101" in captured.err


@pytest.mark.parametrize("output_format", ["text", "json"])
def test_report_masks_credentials_without_changing_result(
    output_format: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "synth-credential'\\value"
    monkeypatch.setenv("PGPASSWORD", secret)
    result = _result()
    result.status = Status.DIFFERENT
    result.changed = 1
    example = RowSample(
        kind="changed",
        key={"id": f"key-{secret}"},
        source={"value": f"old {secret}", "nullable": None},
        target={"value": f"new {secret}", "nullable": None},
        changed_columns=["value"],
    )
    result.samples.append(example)
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", Mock(return_value=result))
    args = ["diff", "duckdb://", "src", "duckdb://", "tgt", "-k", "id"]
    if output_format == "json":
        args.append("--json")

    assert main(args) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "synth-credential" not in captured.out
    assert example.key == {"id": f"key-{secret}"}
    assert example.source == {"value": f"old {secret}", "nullable": None}
    if output_format == "json":
        data = json.loads(captured.out)
        assert data["status"] == "different"
        assert data["samples"][0]["key"] == {"id": "key-***"}
        assert data["samples"][0]["source"] == {"value": "old ***", "nullable": None}
        assert data["samples"][0]["target"] == {"value": "new ***", "nullable": None}
    else:
        assert "DIFFERENT" in captured.out
        assert "id='key-***'  value: 'old ***' -> 'new ***'" in captured.out


@pytest.mark.parametrize("output_format", ["text", "json"])
def test_report_masks_filter_credentials_without_changing_sql(
    output_format: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PGPASSWORD", "2")
    uri = "postgresql://u:synthetic%27secret@localhost/db"
    where = "note = 'before synthetic''secret' AND password = 2"
    target_where = r"""note = E'synthetic\'secret' AND "2" = '2'"""
    result = _result()
    result.where = where
    result.target_where = target_where
    diff = Mock(return_value=result)
    monkeypatch.setattr(cli, "connect", Mock())
    monkeypatch.setattr(cli, "diff_tables", diff)
    args = [
        "diff",
        uri,
        "src",
        uri,
        "tgt",
        "-k",
        "id",
        "--where",
        where,
        "--target-where",
        target_where,
    ]
    if output_format == "json":
        args.append("--json")

    assert main(args) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "synthetic" not in captured.out
    assert diff.call_args.kwargs["where"] == result.where == where
    assert diff.call_args.kwargs["target_where"] == result.target_where == target_where
    display_where = "note = 'before ***' AND password = 2"
    display_target = """note = E'***' AND "2" = '***'"""
    if output_format == "json":
        data = json.loads(captured.out)
        assert (data["where"], data["target_where"]) == (display_where, display_target)
    else:
        assert f"where    {display_where}" in captured.out
        assert f"target   where {display_target}" in captured.out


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
