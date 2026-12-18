from __future__ import annotations

from unittest.mock import Mock

import pytest

from whydiff.connectors import connect


def test_unknown_scheme() -> None:
    with pytest.raises(ValueError, match=r"Unsupported.*duckdb://"):
        connect("oracle://x")
    with pytest.raises(ValueError, match="URI"):
        connect("not a uri")


@pytest.mark.parametrize("snapshot", [True, False])
def test_duckdb_factory_forwards_snapshot(snapshot: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    connector = Mock()
    monkeypatch.setattr("whydiff.connectors.duckdb.DuckDBConnector", connector)
    assert connect("duckdb:///tmp/local.duckdb", snapshot=snapshot) is connector.return_value
    connector.assert_called_once_with("/tmp/local.duckdb", snapshot=snapshot)
