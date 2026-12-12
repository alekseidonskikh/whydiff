from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import duckdb_file
from whydiff.cli import main
from whydiff.report.models import DiffResult, Status


@pytest.fixture
def duckdb_uri(tmp_path: Path) -> str:
    path = duckdb_file(
        tmp_path,
        "create table src (id integer, value text); "
        "insert into src values (1, 'a'), (2, 'b'); "
        "create table same as select * from src; "
        "create table changed as select * from src; "
        "update changed set value = 'c' where id = 2",
    )
    return f"duckdb://{path}"


@pytest.mark.duckdb
@pytest.mark.parametrize(
    ("table", "code", "status"), [("same", 0, "IDENTICAL"), ("changed", 1, "DIFFERENT")]
)
def test_cli_text_result(
    duckdb_uri: str, table: str, code: int, status: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["diff", duckdb_uri, "src", duckdb_uri, table, "-k", "id", "-q"]) == code
    captured = capsys.readouterr()
    assert f"{status} in " in captured.out
    assert captured.err == ""


@pytest.mark.duckdb
def test_cli_json_result(duckdb_uri: str, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["diff", duckdb_uri, "src", duckdb_uri, "changed", "-k", "id", "--json", "-q"]
    assert main(args) == 1
    captured = capsys.readouterr()
    result = DiffResult.model_validate_json(captured.out)
    assert result.status is Status.DIFFERENT
    assert (result.removed, result.added, result.changed, result.duplicated) == (0, 0, 1, 0)
    assert result.key == ["id"] and not result.truncated
    assert result.samples[0].source == {"id": "2", "value": "b"}
    assert result.samples[0].target == {"id": "2", "value": "c"}
    assert captured.err == ""


@pytest.mark.duckdb
@pytest.mark.parametrize(("secret", "shown"), [("2", "2"), ("synthetic-secret", "***")])
def test_cli_masks_only_credentials_in_diagnosis_values(
    secret: str,
    shown: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PGPASSWORD", secret)
    path = duckdb_file(
        tmp_path,
        "create table src as select id, "
        f"case when id < 15 then '{secret}' else 'other' end as label "
        "from range(10, 30) t(id); "
        "create table tgt as select id, case when id < 15 then 'changed' else label end as label "
        "from src",
    )
    uri = f"duckdb://{path}"
    args = ["diff", uri, "src", uri, "tgt", "-k", "id", "--samples", "0", "--json", "-q"]

    assert main(args) == 1
    captured = capsys.readouterr()
    result = DiffResult.model_validate_json(captured.out)
    [diagnosis] = [item for item in result.diagnoses if item.kind == "concentrated"]
    assert diagnosis.message == (
        f"100% of rows with a changed label have label = '{shown}' (vs 0% of unchanged rows)"
    )
    assert (result.changed, diagnosis.rows, diagnosis.of_rows) == (5, 5, 5)
    assert captured.err == ""
