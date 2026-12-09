from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest

from whydiff import diff_tables
from whydiff.connectors.base import Connector


@pytest.mark.parametrize(
    ("name", "minimum"),
    [
        ("bisection_factor", 2),
        ("bucket_size", 1),
        ("leaf_size", 1),
        ("max_rows", 1),
        ("max_bisection_levels", 0),
        ("sample_limit", 0),
    ],
)
def test_invalid_options_fail_before_queries(name: str, minimum: int) -> None:
    conn: Any = Mock(spec=Connector)
    options: dict[str, Any] = {name: minimum - 1}
    with pytest.raises(ValueError, match=rf"^{name} must be at least {minimum}$"):
        diff_tables(conn, "a", conn, "b", ["id"], **options)
    assert not conn.mock_calls


def test_empty_key_fails_before_queries() -> None:
    conn: Any = Mock(spec=Connector)
    with pytest.raises(ValueError, match="At least one key column is required"):
        diff_tables(conn, "a", conn, "b", [])
    assert not conn.mock_calls
