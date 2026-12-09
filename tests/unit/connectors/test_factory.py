from __future__ import annotations

import pytest

from whydiff.connectors import connect


def test_unknown_scheme() -> None:
    with pytest.raises(ValueError, match=r"Unsupported.*duckdb://"):
        connect("oracle://x")
    with pytest.raises(ValueError, match="URI"):
        connect("not a uri")
