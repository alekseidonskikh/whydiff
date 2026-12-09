from __future__ import annotations

import importlib.util
import logging
import os
from collections.abc import Iterator
from typing import Any

import pytest

from tests.backends import DuckDBBackend, postgres_backend

HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None


def pytest_sessionstart() -> None:
    if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") != "1":
        return
    missing = []
    if not HAS_DUCKDB:
        missing.append("duckdb package")
    if importlib.util.find_spec("psycopg") is None:
        missing.append("psycopg package")
    if not os.environ.get("WHYDIFF_TEST_PG_URI"):
        missing.append("WHYDIFF_TEST_PG_URI")
    if missing:
        pytest.exit(
            "Required test backends unavailable: " + ", ".join(missing),
            returncode=pytest.ExitCode.TESTS_FAILED,
        )


@pytest.fixture(
    params=[
        pytest.param("duckdb", marks=pytest.mark.duckdb),
        pytest.param("postgres", marks=pytest.mark.postgres),
    ]
)
def backend(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Every engine test runs once per available database."""
    conn: Any
    if request.param == "duckdb":
        if not HAS_DUCKDB:
            pytest.skip("duckdb is not installed")
        conn = DuckDBBackend()
    else:
        conn = postgres_backend()
        if conn is None:
            pytest.skip("set WHYDIFF_TEST_PG_URI or WHYDIFF_TEST_PG_PSQL to run Postgres tests")
    yield conn
    conn.close()


@pytest.fixture
def duckdb_backend() -> Iterator[Any]:
    if not HAS_DUCKDB:
        pytest.skip("duckdb is not installed")
    conn = DuckDBBackend()
    yield conn
    conn.close()


@pytest.fixture
def postgres() -> Iterator[Any]:
    conn = postgres_backend()
    if conn is None:
        pytest.skip("set WHYDIFF_TEST_PG_URI or WHYDIFF_TEST_PG_PSQL to run Postgres tests")
    yield conn
    conn.close()


@pytest.fixture(autouse=True)
def _restore_whydiff_logger() -> Iterator[None]:
    """The CLI configures the package logger; undo that after each test."""
    logger = logging.getLogger("whydiff")
    saved = (logger.handlers[:], logger.level, logger.propagate)
    yield
    logger.handlers[:], logger.level, logger.propagate = saved
