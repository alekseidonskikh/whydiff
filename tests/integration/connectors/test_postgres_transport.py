from __future__ import annotations

import logging
import os
import shlex
import shutil
import socket
import subprocess
from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlencode

import pytest

from whydiff.cli import main
from whydiff.connectors.base import Connector
from whydiff.connectors.postgres import PostgresConnector

psycopg = pytest.importorskip("psycopg")
make_conninfo = pytest.importorskip("psycopg.conninfo").make_conninfo

pytestmark = pytest.mark.postgres

USER = "transport_test"
PASSWORD = "synthetic-transport-password"
CERT_NAME = "transport.whydiff.test"


def _run(*command: str | Path) -> None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    if result.returncode:
        pytest.fail(
            f"{Path(command[0]).name} failed: {result.stdout}\n{result.stderr}", pytrace=False
        )


def _make_certificates(root: Path) -> None:
    for ca in ("trusted", "untrusted"):
        _run(
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "2",
            "-subj",
            f"/CN=whydiff {ca} test CA",
            "-keyout",
            root / f"{ca}.key",
            "-out",
            root / f"{ca}.crt",
        )
    _run(
        "openssl",
        "req",
        "-new",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-subj",
        f"/CN={CERT_NAME}",
        "-keyout",
        root / "server.key",
        "-out",
        root / "server.csr",
    )
    extensions = root / "server.ext"
    extensions.write_text(
        f"subjectAltName=DNS:localhost,DNS:{CERT_NAME}\nextendedKeyUsage=serverAuth\n",
        encoding="utf-8",
    )
    _run(
        "openssl",
        "x509",
        "-req",
        "-days",
        "2",
        "-in",
        root / "server.csr",
        "-CA",
        root / "trusted.crt",
        "-CAkey",
        root / "trusted.key",
        "-CAcreateserial",
        "-extfile",
        extensions,
        "-out",
        root / "server.crt",
    )


@contextmanager
def _postgres_server(
    pg_bin: Path, root: Path, *, ssl: bool
) -> Generator[tuple[int, Path], None, None]:
    root.mkdir()
    password_file = root / "password"
    password_file.touch(mode=0o600)
    password_file.write_text(PASSWORD + "\n", encoding="utf-8")
    data = root / "data"
    socket_dir = root / "socket"
    socket_dir.mkdir()
    _run(
        pg_bin / "initdb",
        "-D",
        data,
        "--username",
        USER,
        "--pwfile",
        password_file,
        "--auth=scram-sha-256",
        "--no-locale",
        "--encoding=UTF8",
    )
    if ssl:
        shutil.copyfile(root.parent / "server.crt", data / "server.crt")
        key = data / "server.key"
        shutil.copyfile(root.parent / "server.key", key)
        key.chmod(0o600)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    options = shlex.join(
        [
            "-h",
            "127.0.0.1",
            "-k",
            str(socket_dir),
            "-p",
            str(port),
            "-c",
            f"ssl={'on' if ssl else 'off'}",
        ]
    )
    log = root / "postgres.log"
    try:
        _run(pg_bin / "pg_ctl", "-D", data, "-l", log, "-o", options, "-w", "start")
        yield port, socket_dir
    finally:
        if (data / "postmaster.pid").exists():
            _run(pg_bin / "pg_ctl", "-D", data, "-m", "fast", "-w", "stop")


@pytest.fixture(scope="module")
def servers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, int, int, Path]]:
    pg_bin_path = os.environ.get("WHYDIFF_TEST_PG_BIN")
    if not pg_bin_path and (pg_config := shutil.which("pg_config")):
        pg_bin_path = subprocess.check_output([pg_config, "--bindir"], text=True).strip()
    pg_bin = Path(pg_bin_path or "/")
    if not all((pg_bin / name).is_file() for name in ("postgres", "initdb", "pg_ctl")) or (
        not shutil.which("openssl")
    ):
        reason = "TLS tests need PostgreSQL server binaries (WHYDIFF_TEST_PG_BIN) and openssl"
        if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)

    root = tmp_path_factory.mktemp("pg-transport")
    _make_certificates(root)
    with (
        _postgres_server(pg_bin, root / "tls", ssl=True) as (tls_port, socket_dir),
        _postgres_server(pg_bin, root / "plain", ssl=False) as (plain_port, _),
    ):
        yield root, tls_port, plain_port, socket_dir


@pytest.fixture(autouse=True)
def isolated_libpq_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ.copy():
        if name.startswith("PG"):
            monkeypatch.delenv(name)


def _dsn(**options: str | int) -> str:
    dsn: str = make_conninfo(
        "", **{"dbname": "postgres", "user": USER, "password": PASSWORD} | options
    )
    return dsn


def _assert_transport(conn: Connector, *, tls: bool, tcp: bool = True) -> None:
    assert conn.execute(
        "select ssl, inet_client_addr() is not null from pg_stat_ssl where pid = pg_backend_pid()"
    ) == [(tls, tcp)]


def test_trusted_ca_and_hostname(servers: tuple[Path, int, int, Path]) -> None:
    root, tls_port, _, _ = servers
    with closing(
        PostgresConnector(
            _dsn(
                host="localhost",
                port=tls_port,
                sslrootcert=str(root / "trusted.crt"),
            )
        )
    ) as conn:
        _assert_transport(conn, tls=True)


@pytest.mark.parametrize(
    ("name", "ca", "error"),
    [
        (CERT_NAME, "untrusted.crt", "certificate verify failed"),
        ("wrong.whydiff.test", "trusted.crt", "does not match host name"),
        (CERT_NAME, "missing.crt", "root certificate file .* does not exist"),
    ],
)
def test_rejects_unverified_server(
    name: str, ca: str, error: str, servers: tuple[Path, int, int, Path]
) -> None:
    root, tls_port, _, _ = servers
    dsn = _dsn(host=name, hostaddr="127.0.0.1", port=tls_port, sslrootcert=str(root / ca))
    with pytest.raises(psycopg.OperationalError, match=error):
        PostgresConnector(dsn)


def test_cli_masks_credentials_in_ca_path_and_adds_transport_hint(
    servers: tuple[Path, int, int, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, tls_port, _, _ = servers
    missing_ca = root / ".postgresql" / "root.crt"
    monkeypatch.setenv("PGPASSWORD", "postgres")
    # Give libpq two attempts regardless of how localhost resolves.
    uri = "postgresql://localhost,localhost/?" + urlencode(
        {
            "hostaddr": "127.0.0.1,127.0.0.1",
            "port": tls_port,
            "sslrootcert": str(missing_ca),
            "sslpassword": PASSWORD,
        }
    )
    args = ["diff", uri, "t", uri, "t", "-k", "id", "-vv"]

    assert main(args) == 2
    err = capsys.readouterr().err
    safe_ca = str(missing_ca).replace("postgres", "***")
    assert f'root certificate file "{safe_ca}" does not exist' in err
    assert str(missing_ca) not in err
    assert err.count("whydiff requires verified TLS by default") == 1
    assert "--allow-insecure-source for a trusted local database" in err
    assert "--allow-insecure-target" not in err
    advice = "change sslmode to disable server certificate verification"
    annotated_advice = f"{advice} (requires an explicit whydiff transport opt-in)"
    diagnostic, traceback = err.split("Traceback (most recent call last):", 1)
    for section in (diagnostic, traceback):
        assert section.count(advice) == section.count(annotated_advice) > 0
    assert PASSWORD not in err


@pytest.mark.parametrize(("sslmode", "level"), [("prefer", "WARNING"), ("verify-full", "INFO")])
def test_cli_logs_tls_and_preserves_connection_labels(
    sslmode: str,
    level: str,
    servers: tuple[Path, int, int, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, tls_port, _, _ = servers
    monkeypatch.setenv("PGPASSWORD", "postgres")
    monkeypatch.setenv("PGSSLMODE", sslmode)
    query = urlencode({"sslrootcert": str(root / "trusted.crt")})
    uri = f"postgres://{USER}:{PASSWORD}@localhost:{tls_port}/postgres?{query}"
    table = "pg_catalog.pg_am"
    args = [
        "diff", uri, table, uri, table, "-k", "oid",
        "--allow-insecure-source", "--allow-insecure-target",
    ]  # fmt: skip

    assert main(args) == 0
    default_logs = capsys.readouterr().err
    tls_status = (
        f"PostgreSQL transport opt-in for 'localhost'. TLS is in use with sslmode={sslmode}."
    )
    if level == "WARNING":
        assert f"WARNING {tls_status}" in default_logs
    else:
        assert default_logs == ""
    assert main([*args, "-v"]) == 0
    err = capsys.readouterr().err
    assert f"{level:<5} {tls_status}" in err
    logged_uri = f"postgres://{USER}:***@localhost:{tls_port}/postgres?{query}"
    assert f"connected to {logged_uri} (postgres)" in err
    assert f"diff postgres:{table} -> postgres:{table}, key oid" in err
    assert PASSWORD not in err


def test_tcp_without_tls_requires_explicit_opt_in(
    servers: tuple[Path, int, int, Path], caplog: pytest.LogCaptureFixture
) -> None:
    _, _, plain_port, _ = servers
    dsn = _dsn(host="localhost", hostaddr="127.0.0.1", port=plain_port, gssencmode="disable")
    with pytest.raises(psycopg.OperationalError, match="server does not support SSL"):
        PostgresConnector(dsn)
    with (
        caplog.at_level(logging.WARNING, logger="whydiff.connect"),
        closing(PostgresConnector(dsn, allow_insecure_transport=True)) as conn,
    ):
        _assert_transport(conn, tls=False)
    assert "transport opt-in for 'localhost'" in caplog.text
    assert "connection is not encrypted" in caplog.text


def test_hostaddr_with_socket_host_still_uses_tcp(
    servers: tuple[Path, int, int, Path],
) -> None:
    _, _, plain_port, socket_dir = servers
    dsn = _dsn(host=str(socket_dir), hostaddr="127.0.0.1", port=plain_port)
    with pytest.raises(psycopg.OperationalError, match="server does not support SSL"):
        PostgresConnector(dsn)
    with closing(PostgresConnector(dsn, allow_insecure_transport=True)) as conn:
        _assert_transport(conn, tls=False)


def test_opt_in_retains_verify_full(servers: tuple[Path, int, int, Path]) -> None:
    root, tls_port, _, _ = servers
    dsn = _dsn(
        host=CERT_NAME,
        hostaddr="127.0.0.1",
        port=tls_port,
        sslmode="verify-full",
        sslrootcert=str(root / "trusted.crt"),
    )
    with closing(PostgresConnector(dsn, allow_insecure_transport=True)) as conn:
        _assert_transport(conn, tls=True)
    with pytest.raises(psycopg.OperationalError, match="does not match host name"):
        PostgresConnector(
            make_conninfo(dsn, host="wrong.whydiff.test"), allow_insecure_transport=True
        )


def test_unix_socket_does_not_use_tls(servers: tuple[Path, int, int, Path]) -> None:
    root, tls_port, _, socket_dir = servers
    dsn = _dsn(host=str(socket_dir), port=tls_port, sslrootcert=str(root / "missing.crt"))
    with closing(PostgresConnector(dsn)) as conn:
        _assert_transport(conn, tls=False, tcp=False)


def test_hostaddr_with_certificate_name_in_host(servers: tuple[Path, int, int, Path]) -> None:
    root, tls_port, _, _ = servers
    dsn = _dsn(
        host=CERT_NAME,
        hostaddr="127.0.0.1",
        port=tls_port,
        sslrootcert=str(root / "trusted.crt"),
    )
    with closing(PostgresConnector(dsn)) as conn:
        _assert_transport(conn, tls=True)


def test_environment_cannot_weaken_tcp(
    servers: tuple[Path, int, int, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, tls_port, plain_port, _ = servers
    monkeypatch.setenv("PGHOST", CERT_NAME)
    monkeypatch.setenv("PGHOSTADDR", "127.0.0.1")
    monkeypatch.setenv("PGPORT", str(plain_port))
    monkeypatch.setenv("PGSSLMODE", "disable")
    monkeypatch.setenv("PGGSSENCMODE", "require")
    monkeypatch.setenv("PGREQUIRESSL", "1")
    monkeypatch.setenv("PGSSLROOTCERT", str(root / "trusted.crt"))
    with pytest.raises(psycopg.OperationalError, match="server does not support SSL"):
        PostgresConnector(_dsn())
    with closing(PostgresConnector(_dsn(port=tls_port))) as conn:
        _assert_transport(conn, tls=True)


@pytest.mark.parametrize("explicit_service", [False, True])
def test_service_defaults_and_passfile(
    explicit_service: bool,
    servers: tuple[Path, int, int, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, tls_port, plain_port, _ = servers
    password_file = tmp_path / ".pgpass"
    password_file.touch(mode=0o600)
    password_file.write_text(f"{CERT_NAME}:*:postgres:{USER}:{PASSWORD}\n", encoding="utf-8")
    services = tmp_path / "services"
    services.write_text(
        f"[local]\nhost={CERT_NAME}\nhostaddr=127.0.0.1\nport={tls_port}\nuser={USER}\n"
        "dbname=postgres\nsslmode=disable\ngssencmode=prefer\n"
        f"sslrootcert={root / 'trusted.crt'}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PGSERVICEFILE", str(services))
    monkeypatch.setenv("PGPASSFILE", str(password_file))
    monkeypatch.setenv("PGSSLROOTCERT", str(root / "untrusted.crt"))
    monkeypatch.setenv("PGSSLMODE", "allow")
    monkeypatch.setenv("PGGSSENCMODE", "require")
    dsn = "service=local" if explicit_service else ""
    if not explicit_service:
        monkeypatch.setenv("PGSERVICE", "local")
    with closing(PostgresConnector(dsn)) as conn:
        _assert_transport(conn, tls=True)
    with pytest.raises(psycopg.OperationalError, match="certificate verify failed"):
        PostgresConnector(make_conninfo(dsn, sslrootcert=str(root / "untrusted.crt")))
    with pytest.raises(psycopg.OperationalError, match="server does not support SSL"):
        PostgresConnector(make_conninfo(dsn, port=plain_port))
    with closing(PostgresConnector(dsn, allow_insecure_transport=True)) as conn:
        _assert_transport(conn, tls=False)


def test_multiple_tcp_hosts_keep_strict_tls(servers: tuple[Path, int, int, Path]) -> None:
    root, tls_port, plain_port, _ = servers
    dsn = _dsn(
        host=f"{CERT_NAME},wrong.whydiff.test",
        hostaddr="127.0.0.1,127.0.0.1",
        port=f"{plain_port},{tls_port}",
        sslrootcert=str(root / "trusted.crt"),
    )
    with pytest.raises(psycopg.OperationalError, match="does not match host name"):
        PostgresConnector(dsn)
    with closing(PostgresConnector(make_conninfo(dsn, host=f"{CERT_NAME},{CERT_NAME}"))) as conn:
        _assert_transport(conn, tls=True)


@pytest.mark.parametrize("side", ["source", "target"])
def test_redacted_cli_prints_only_static_tls_hint(
    side: str, servers: tuple[Path, int, int, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    root, tls_port, _, _ = servers
    missing_ca = root / "c4_private_missing_ca.crt"
    login = f"postgresql://{USER}:{PASSWORD}@localhost:{tls_port}/postgres?"
    broken = login + urlencode({"sslrootcert": str(missing_ca)})
    valid = login + urlencode({"sslrootcert": str(root / "trusted.crt")})
    source, target = (broken, valid) if side == "source" else (valid, broken)
    table = "pg_catalog.pg_am"
    args = ["diff", source, table, target, table, "-k", "oid", "-vv"]
    assert main(args) == 2
    assert "c4_private_missing_ca.crt" in capsys.readouterr().err
    assert main([*args, "--redact"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"could not open the {side} PostgreSQL connection" in captured.err
    assert "whydiff requires verified TLS by default" in captured.err
    assert f"sslrootcert=... or pass --allow-insecure-{side}" in captured.err
    for marker in (str(root), "c4_private_missing_ca", "localhost", USER, PASSWORD, "Traceback"):
        assert marker not in captured.err


@pytest.mark.parametrize(("sslmode", "level"), [("prefer", "WARNING"), ("verify-full", "INFO")])
def test_redacted_cli_keeps_transport_warning_level(
    sslmode: str,
    level: str,
    servers: tuple[Path, int, int, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, tls_port, _, _ = servers
    query = urlencode({"sslrootcert": str(root / "trusted.crt"), "sslmode": sslmode})
    uri = f"postgresql://{USER}:{PASSWORD}@localhost:{tls_port}/postgres?{query}"
    table = "pg_catalog.pg_am"
    args = [
        "diff", uri, table, uri, table, "-k", "oid", "--redact", "-vv",
        "--allow-insecure-source", "--allow-insecure-target",
    ]  # fmt: skip
    assert main(args) == 0
    captured = capsys.readouterr()
    assert f"{level:<5} PostgreSQL transport opt-in. TLS is in use" in captured.err
    assert "IDENTICAL" in captured.out
    for marker in (str(root), "localhost", USER, PASSWORD):
        assert marker not in captured.out + captured.err
