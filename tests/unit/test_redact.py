from __future__ import annotations

import pytest

from whydiff.log import redact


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
