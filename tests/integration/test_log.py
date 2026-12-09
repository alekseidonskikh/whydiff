from __future__ import annotations

import logging
import random
from typing import Any

import pytest

from tests.helpers import make_table, random_rows
from whydiff import diff_tables


def test_diff_logs_each_stage(backend: Any, caplog: pytest.LogCaptureFixture) -> None:
    rows = random_rows(random.Random(7), 20_000)
    target = [(r[0], "edited", r[2], r[3], r[4]) if r[0] % 997 == 0 else r for r in rows]
    a, b = make_table(backend, rows), make_table(backend, target)
    with caplog.at_level(logging.DEBUG, logger="whydiff"):
        diff_tables(backend, a, backend, b, ["id"])
    messages = [r.getMessage() for r in caplog.records]
    text = "\n".join(messages)
    for expected in (
        "diff ",
        "schema:",
        "rows:",
        "pass 1:",
        "bisection level 1",
        "fetched",
        "different:",
    ):
        assert expected in text, expected
    sql = [m for m in messages if m.startswith("source checksums")]
    assert any("select" in m for m in sql) and any(" rows in " in m for m in sql)
