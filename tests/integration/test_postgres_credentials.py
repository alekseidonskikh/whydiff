from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote, urlencode

import pytest

from tests.backends import unique_name
from whydiff.cli import main
from whydiff.report.models import DiffResult, Status

PG_URI = os.environ.get("WHYDIFF_TEST_PG_URI")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not PG_URI, reason="set WHYDIFF_TEST_PG_URI"),
]


@pytest.fixture
def pg_login(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], str]:
    import psycopg

    assert PG_URI
    with psycopg.connect(PG_URI) as conn:
        if not conn.pgconn.used_password:
            reason = "credential file tests need a password-authenticated PostgreSQL login"
            if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") == "1":
                pytest.fail(reason, pytrace=False)
            pytest.skip(reason)
        # Use the same test account regardless of how libpq obtained its password.
        params = dict(conn.info.get_parameters())
        params.update(host=conn.info.host, port=str(conn.info.port), dbname=conn.info.dbname)
        password = conn.info.password
    params.pop("service", None)
    params.pop("passfile", None)
    monkeypatch.delenv("PGPASSWORD", raising=False)
    monkeypatch.delenv("PGPASSFILE", raising=False)
    monkeypatch.delenv("PGSERVICE", raising=False)
    return params, password


def _uri(params: dict[str, str]) -> str:
    return "postgresql:///?" + urlencode(params, quote_via=quote)


def _diff_args(source: str, target: str) -> list[str]:
    table = "pg_catalog.pg_am"
    return [
        "diff", source, table, target, table, "-k", "oid", "-vv", "--json",
        "--allow-insecure-source", "--allow-insecure-target",
    ]  # fmt: skip


def _passfile(path: Path, params: dict[str, str], password: str) -> None:
    fields = [params[name] for name in ("host", "port", "dbname", "user")]
    escaped = [value.replace("\\", "\\\\").replace(":", "\\:") for value in [*fields, password]]
    path.touch(mode=0o600)
    path.write_text(":".join(escaped) + "\n", encoding="utf-8")


@pytest.mark.parametrize("method", ["passfile", "PGPASSFILE", "service"])
def test_postgres_cli_uses_libpq_credential_files(
    method: str,
    pg_login: tuple[dict[str, str], str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    params, password = pg_login
    passfile = tmp_path / ".pgpass"
    _passfile(passfile, params, password)

    if method == "passfile":
        params["passfile"] = str(passfile)
    elif method == "PGPASSFILE":
        monkeypatch.setenv("PGPASSFILE", str(passfile))
    else:
        servicefile = tmp_path / "pg_service.conf"
        servicefile.touch(mode=0o600)
        servicefile.write_text(
            "[whydiff_test]\n"
            + "".join(f"{key}={value}\n" for key, value in params.items())
            + f"password={password}\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("PGSERVICEFILE", str(servicefile))
        params = {"service": "whydiff_test"}

    uri = _uri(params)
    assert main(_diff_args(uri, uri)) == 0
    captured = capsys.readouterr()
    assert DiffResult.model_validate_json(captured.out).status is Status.IDENTICAL
    assert "connected to" in captured.err


@pytest.mark.parametrize("failing_side", ["source", "target"])
def test_postgres_cli_masks_credentials_on_connection_failure(
    failing_side: str, pg_login: tuple[dict[str, str], str], capsys: pytest.CaptureFixture[str]
) -> None:
    params, password = pg_login
    working = _uri(dict(params, password=password))
    marker = "synth-c1-connect&key"
    failing = _uri(
        dict(params, password=password, dbname=unique_name("missing_db"), sslpassword=marker)
    )
    source, target = (failing, working) if failing_side == "source" else (working, failing)

    assert main(_diff_args(source, target)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "does not exist" in captured.err and "Traceback" in captured.err
    assert "synth-c1-connect" not in captured.err


def test_postgres_cli_masks_service_credentials_in_parallel_sql_and_errors(
    pg_login: tuple[dict[str, str], str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    params, password = pg_login
    marker = "synth-c1-service&key"
    passfile = tmp_path / ".pgpass"
    _passfile(passfile, params, password)
    servicefile = tmp_path / "pg_service.conf"
    servicefile.write_text(
        "[whydiff_test]\n"
        + "".join(f"{key}={value}\n" for key, value in params.items())
        + f"passfile={passfile}\nsslpassword={marker}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PGSERVICEFILE", str(servicefile))
    source = _uri({"service": "whydiff_test", "application_name": "c1-source"})
    target = _uri({"service": "whydiff_test", "application_name": "c1-target"})
    args = [*_diff_args(source, target), "--where", f"cast('{marker}' as integer) > 0"]

    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cast('***' as integer)" in captured.err
    assert 'invalid input syntax for type integer: "***"' in captured.err
    assert "Traceback" in captured.err
    assert marker not in captured.err
