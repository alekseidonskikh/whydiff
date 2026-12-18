from __future__ import annotations

import io

import pytest

from whydiff.log import configure_logging, get_logger, printable, redact, shorten_sql
from whydiff.security.redact import credential_scope


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("postgresql://bob:s3cr3t@db:5432/x", "postgresql://bob:***@db:5432/x"),
        ("postgresql://bob@db/x", "postgresql://bob@db/x"),
        ("greenplum://u:p%40ss@h/x?sslmode=require", "greenplum://u:***@h/x?sslmode=require"),
        ("host=db password=s3cr3t user=bob", "host=db password=*** user=bob"),
        ("host=db password='a b c' user=bob", "host=db password=*** user=bob"),
        (
            "postgresql://db/x?sslpassword=k3y&sslmode=require",
            "postgresql://db/x?sslpassword=***&sslmode=require",
        ),
        ("postgresql://bob:p@ss@db/x failed", "postgresql://bob:***@db/x failed"),
        ("duckdb:///tmp/x.duckdb", "duckdb:///tmp/x.duckdb"),
    ],
)
def test_redact(text: str, expected: str) -> None:
    assert redact(text) == expected


def test_shorten_sql() -> None:
    assert shorten_sql("select\n   1") == "select 1"
    long = shorten_sql("x" * 50, limit=10)
    assert long.startswith("x" * 10) and "40 more characters" in long


def test_shorten_sql_masks_credentials_before_truncation_and_whitespace_changes() -> None:
    expected = "select 'password=** ... [1 more characters]"
    assert shorten_sql("select 'password=secret'", limit=19) == expected
    with credential_scope([], password="synth   value"):
        assert shorten_sql("select 'synth   value'", limit=14) == "select '***'"
    with credential_scope([], password="short"):
        assert shorten_sql("select 'short', short") == "select '***', short"


def test_library_is_silent_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    get_logger("engine").warning("not shown")
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""


def test_configure_logging_levels() -> None:
    stream = io.StringIO()
    configure_logging(1, stream=stream)
    get_logger("x").info("hello")
    get_logger("x").debug("hidden")
    configure_logging(0, stream=stream)
    get_logger("x").info("hidden too")
    out = stream.getvalue()
    assert "INFO  hello" in out and "hidden" not in out


def test_quiet_logs_errors_only() -> None:
    stream = io.StringIO()
    configure_logging(-1, stream=stream)
    get_logger("x").warning("hidden")
    get_logger("x").error("shown")
    out = stream.getvalue()
    assert "shown" in out and "hidden" not in out


def test_printable_escapes_terminal_controls() -> None:
    assert printable("plain Жук") == "plain Жук"
    assert printable("a\x1b[31mb") == "a\\x1b[31mb"
    assert printable("evil\u202ename") == "evil\\u202ename"
    assert printable("two\nlines") == "two\nlines"


def test_log_records_hide_passwords_in_tracebacks() -> None:
    stream = io.StringIO()
    configure_logging(2, stream=stream)
    try:
        raise RuntimeError("could not connect to postgresql://bob:s3cr3t@db/x")
    except RuntimeError:
        get_logger("cli").debug("traceback\x1b[2J", exc_info=True)
    out = stream.getvalue()
    assert "s3cr3t" not in out and "bob:***@db" in out
    assert "\x1b" not in out


@pytest.mark.parametrize("password", ["q7", "synth-credential"])
def test_log_records_mask_known_credentials_in_chained_exceptions(password: str) -> None:
    stream = io.StringIO()
    configure_logging(2, stream=stream)
    with credential_scope([], password=password):
        try:
            try:
                raise ValueError(f"driver said pre{password}post")
            except ValueError as exc:
                raise RuntimeError(f"setup failed for pre{password}post") from exc
        except RuntimeError:
            get_logger("cli").debug("context pre%spost", password, exc_info=True)
    out = stream.getvalue()
    assert password not in out
    assert "context pre***post" in out
    assert "ValueError: driver said pre***post" in out
    assert "RuntimeError: setup failed for pre***post" in out
