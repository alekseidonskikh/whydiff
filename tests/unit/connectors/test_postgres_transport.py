from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from whydiff import connect
from whydiff.connectors.postgres import PostgresConnector

psycopg = pytest.importorskip("psycopg")
conninfo = pytest.importorskip("psycopg.conninfo")
conninfo_to_dict = conninfo.conninfo_to_dict
make_conninfo = conninfo.make_conninfo


@pytest.fixture
def driver_connect(monkeypatch: pytest.MonkeyPatch) -> Mock:
    driver_connect = Mock()
    driver_connect.return_value.pgconn.ssl_in_use = False
    driver_connect.return_value.pgconn.info = []
    monkeypatch.setattr(psycopg, "connect", driver_connect)
    monkeypatch.setattr(PostgresConnector, "_set_up", Mock())
    return driver_connect


@pytest.mark.parametrize("mode", ["disable", "allow", "prefer", "require", "verify-ca", "bad", ""])
@pytest.mark.parametrize("dsn", ["host=localhost sslmode={}", "postgresql:///?sslmode={}"])
def test_strict_rejects_explicit_weak_sslmode_before_connecting(
    mode: str, dsn: str, driver_connect: Mock
) -> None:
    value = "''" if not mode and dsn.startswith("host=") else mode
    with pytest.raises(ValueError, match="requires sslmode=verify-full"):
        PostgresConnector(dsn.format(value))
    driver_connect.assert_not_called()


@pytest.mark.parametrize(
    ("dsn", "setting"),
    [
        ("host=/tmp sslmode=prefer", "sslmode"),
        ("postgresql:///?host=%2Ftmp&sslmode=require", "sslmode"),
        ("host=localhost requiressl=1", "sslmode"),
        ("host=localhost sslmode=verify-full requiressl=0", "sslmode"),
        ("postgresql://localhost/?ssl=true", "sslmode"),
        ("host=localhost gssencmode=prefer", "gssencmode"),
        ("host=localhost gssencmode=require", "gssencmode"),
        ("host=localhost gssencmode=bad", "gssencmode"),
        ("host=localhost gssencmode=''", "gssencmode"),
    ],
)
def test_strict_rejects_conflicting_options(dsn: str, setting: str, driver_connect: Mock) -> None:
    with pytest.raises(ValueError, match=f"requires {setting}=") as exc_info:
        PostgresConnector(dsn + " password=synth-secret" if "://" not in dsn else dsn)
    assert "synth-secret" not in str(exc_info.value)
    driver_connect.assert_not_called()


@pytest.mark.parametrize(
    ("dsn", "expected"),
    [
        ("", {}),
        ("host=/tmp", {"host": "/tmp"}),
        ("host=localhost", {"host": "localhost"}),
        ("host=127.0.0.1", {"host": "127.0.0.1"}),
        ("postgresql://[::1]:5432/db", {"host": "::1", "port": "5432", "dbname": "db"}),
        ("hostaddr=127.0.0.1", {"hostaddr": "127.0.0.1"}),
        (
            "postgresql://first:5432,[::1]:5433/db?hostaddr=127.0.0.1,::1",
            {"host": "first,::1", "hostaddr": "127.0.0.1,::1", "port": "5432,5433", "dbname": "db"},
        ),
        (
            "service=local sslrootcert=root.pem sslcert=client.pem sslkey=client.key",
            {
                "service": "local",
                "sslrootcert": "root.pem",
                "sslcert": "client.pem",
                "sslkey": "client.key",
            },
        ),
        (
            "sslmode=verify-full gssencmode=disable krbsrvname=custom application_name=custom",
            {"krbsrvname": "custom", "application_name": "custom"},
        ),
        ("requiressl=0 sslmode=verify-full", {}),
    ],
)  # fmt: skip
def test_strict_passes_libpq_options(
    dsn: str, expected: dict[str, str], driver_connect: Mock
) -> None:
    PostgresConnector(dsn).close()
    driver_connect.assert_called_once()
    assert driver_connect.call_args.kwargs == {"autocommit": False}
    assert conninfo_to_dict(driver_connect.call_args.args[0]) == {
        "application_name": "whydiff",
        "sslmode": "verify-full",
        "gssencmode": "disable",
        **expected,
    }


@pytest.mark.parametrize("scheme", ["postgresql", "postgres", "greenplum"])
@pytest.mark.parametrize("insecure", [False, True])
def test_connect_forwards_postgres_transport_policy(
    scheme: str, insecure: bool, driver_connect: Mock
) -> None:
    connect(f"{scheme}://localhost/db", allow_insecure_transport=insecure).close()
    options = conninfo_to_dict(driver_connect.call_args.args[0])
    assert options.get("sslmode") == (None if insecure else "verify-full")
    assert options.get("gssencmode") == (None if insecure else "disable")


@pytest.mark.parametrize(
    ("mode", "effective_mode", "level"),
    [
        (None, None, logging.WARNING),
        (None, "prefer", logging.WARNING),
        (None, "verify-full", logging.INFO),
        ("allow", "allow", logging.WARNING),
        ("prefer", "prefer", logging.WARNING),
        ("require", "require", logging.WARNING),
        ("verify-ca", "verify-ca", logging.WARNING),
        ("verify-full", "verify-full", logging.INFO),
    ],
)
def test_opt_in_preserves_libpq_transport_options(
    mode: str | None,
    effective_mode: str | None,
    level: int,
    driver_connect: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dsn = make_conninfo(
        host="synth-host",
        password="synth-password",
        sslpassword="synth-key",
        sslmode=mode,
        gssencmode="prefer",
    )
    pgconn = driver_connect.return_value.pgconn
    pgconn.ssl_in_use = True
    if effective_mode is not None:
        pgconn.info = [Mock(keyword=b"sslmode", val=effective_mode.encode("ascii"))]
    driver_connect.return_value.info.host = "db.example.test"
    with caplog.at_level(logging.INFO, logger="whydiff.connect"):
        PostgresConnector(dsn, allow_insecure_transport=True).close()
    assert conninfo_to_dict(driver_connect.call_args.args[0]) == {
        **conninfo_to_dict(dsn),
        "application_name": "whydiff",
    }
    (record,) = caplog.records
    assert record.levelno == level
    expected = (
        "PostgreSQL transport opt-in for 'db.example.test'. "
        f"TLS is in use with sslmode={effective_mode or 'unknown'}."
    )
    if level == logging.WARNING:
        expected += " Full server identity verification requires sslmode=verify-full."
    assert record.getMessage() == expected


def test_opt_in_does_not_confuse_gssapi_encryption_with_plaintext(
    driver_connect: Mock, caplog: pytest.LogCaptureFixture
) -> None:
    connection = driver_connect.return_value
    connection.pgconn.ssl_in_use = False
    connection.pgconn.info = [Mock(keyword=b"gssencmode", val=b"prefer")]
    connection.info.host = "db.example.test"
    with caplog.at_level(logging.WARNING, logger="whydiff.connect"):
        PostgresConnector("host=db.example.test", allow_insecure_transport=True).close()
    assert "TLS is not in use and the connection may be unencrypted" in caplog.text
    assert "is not encrypted" not in caplog.text


def test_python_connection_input_error_preserves_parser_cause(driver_connect: Mock) -> None:
    with pytest.raises(ValueError, match="Check the connection URI or DSN") as exc:
        PostgresConnector("host=localhost password='unterminated")
    assert isinstance(exc.value.__cause__, psycopg.ProgrammingError)
    assert "unterminated quoted string" in str(exc.value.__cause__)
    driver_connect.assert_not_called()


@pytest.mark.parametrize("insecure", [False, True])
def test_service_and_environment_are_left_to_libpq(
    insecure: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver_connect: Mock
) -> None:
    servicefile = tmp_path / "services"
    servicefile.write_text("[test]\nsslmode=prefer\ngssencmode=prefer\n", encoding="utf-8")
    monkeypatch.setenv("PGSERVICE", "test")
    monkeypatch.setenv("PGSERVICEFILE", str(servicefile))
    monkeypatch.setenv("PGSSLMODE", "disable")
    monkeypatch.setenv("PGGSSENCMODE", "require")
    monkeypatch.setenv("PGREQUIRESSL", "1")
    before = dict(os.environ)
    PostgresConnector("service=test", allow_insecure_transport=insecure).close()
    assert dict(os.environ) == before
    options = conninfo_to_dict(driver_connect.call_args.args[0])
    assert options["service"] == "test"
    assert options.get("sslmode") == (None if insecure else "verify-full")
    assert options.get("gssencmode") == (None if insecure else "disable")


def test_old_libpq_rejected_in_strict_mode(
    monkeypatch: pytest.MonkeyPatch, driver_connect: Mock
) -> None:
    monkeypatch.setattr(psycopg.pq, "version", lambda: 110000)
    with pytest.raises(ValueError, match="requires libpq 12"):
        PostgresConnector("host=localhost")
    driver_connect.assert_not_called()
    PostgresConnector("host=localhost", allow_insecure_transport=True).close()
    driver_connect.assert_called_once()


def test_connect_does_not_retry_with_weaker_transport(driver_connect: Mock) -> None:
    driver_connect.side_effect = psycopg.OperationalError("certificate verify failed")
    with pytest.raises(psycopg.OperationalError, match="certificate verify failed"):
        connect("postgresql://localhost/db")
    driver_connect.assert_called_once()
