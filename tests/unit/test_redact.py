from __future__ import annotations

import pytest

from whydiff.log import redact
from whydiff.security.redact import (
    credential_scope,
    redact_connection_uri,
    redact_report_value,
    remember_credentials,
)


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


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        (
            "postgresql://localhost:5432/db?application_name=a@b",
            "postgresql://localhost:5432/db?application_name=a@b",
        ),
        (
            "postgresql://user:secret@localhost:5432/db?application_name=a@b",
            "postgresql://user:***@localhost:5432/db?application_name=a@b",
        ),
        (
            "postgresql://localhost:5432/db?password=secret@x&application_name=a@b",
            "postgresql://localhost:5432/db?password=***&application_name=a@b",
        ),
    ],
)
def test_at_sign_in_uri_query_is_outside_userinfo(uri: str, expected: str) -> None:
    assert redact(f"could not connect: {uri} failed") == f"could not connect: {expected} failed"


@pytest.mark.parametrize("user", ["user?tag", "user name"])
def test_redact_postgres_userinfo_with_question_mark_or_space(user: str) -> None:
    assert redact(f"postgresql://{user}:synthetic-secret@localhost/db") == (
        f"postgresql://{user}:***@localhost/db"
    )


@pytest.mark.parametrize(
    ("argument", "echoed"),
    [
        ("postgresql://u:synth%3Avalue%40x@h/db", "synth:value@x"),
        ("postgresql://h/db?%73slpassword=synth%26value&user=me", "synth&value"),
        ("postgresql://h/db?password=synth+value", "synth+value"),
        (r"host=h password='synth\' value\\test' user=u", "synth' value\\test"),
        (r"host=h sslpassword=synth\ value user=u", "synth value"),
        ("postgresql://u:synth value@h/db", "synth value"),
    ],
)
def test_credential_scope_masks_echoed_decoded_values(argument: str, echoed: str) -> None:
    with credential_scope([argument]):
        assert redact(f"driver said {echoed}") == "driver said ***"


def test_known_credentials_are_discarded_after_errors_and_nested_runs() -> None:
    with pytest.raises(RuntimeError, match="failed"), credential_scope([], password="outer-secret"):
        remember_credentials("extra-secret")
        with credential_scope([], password="inner-secret"):
            assert redact("inner-secret outer-secret") == "*** outer-secret"
        assert redact("inner-secret outer-secret extra-secret") == "inner-secret *** ***"
        raise RuntimeError("failed")

    text = "outer-secret extra-secret inner-secret"
    assert redact(text) == text


def test_known_credentials_mask_overlapping_values() -> None:
    with credential_scope([]):
        remember_credentials("first-secret common", "common second-secret")
        assert redact("first-secret common second-secret") == "***"


def test_successful_uri_keeps_public_fields_when_they_match_a_password() -> None:
    uri = "postgres://postgres:postgres@postgres/postgres?sslpassword=postgres&other=postgres"
    with credential_scope([uri]):
        assert redact_connection_uri(uri) == (
            "postgres://postgres:***@***/postgres?sslpassword=***&other=***"
        )
        assert redact_connection_uri("postgres://localhost?other=/postgres") == (
            "postgres://localhost?other=/***"
        )
        assert redact("driver echoed postgres") == "driver echoed ***"


def test_report_password_length_uses_the_decoded_value() -> None:
    with credential_scope(["postgresql://u:%25%25%25@h/db"]):
        assert redact("echo %25%25%25") == "echo %25%25%25"
        assert redact("postgresql://u:%25%25%25@h/db") == "postgresql://u:***@h/db"
        assert redact_report_value("echo %25%25%25") == "echo %25%25%25"


def test_known_credentials_preserve_unrelated_paths_and_words() -> None:
    with credential_scope([], password="postgres"):
        assert redact("postgres could not open /root/.postgresql/root.crt") == (
            "*** could not open /root/.postgresql/root.crt"
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("postgresql://u:2@h/db", "postgresql://u:***@h/db"),
        ("host=db sslpassword=2", "host=db sslpassword=***"),
        ("postgresql", "postgresql"),
        ("using postgres today", "using *** today"),
    ],
)
def test_report_masks_explicit_credentials_and_long_tokens(text: str, expected: str) -> None:
    with credential_scope([], password="postgres"):
        assert redact_report_value(text) == expected
