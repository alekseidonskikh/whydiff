from __future__ import annotations

import pytest

from whydiff.model import TypeFamily


def test_ignore_case_needs_unicode_lower() -> None:
    from whydiff.dialects.postgres import PostgresDialect
    from whydiff.model import Column
    from whydiff.normalize import NormalizationRules

    dialect = PostgresDialect()
    column = Column("name", "text", TypeFamily.TEXT)
    rules = NormalizationRules(case_insensitive=True)
    assert "lower(" in dialect.normalized_sql(column, rules)
    dialect.lower_template = None  # what the connector sets under the C locale without ICU
    with pytest.raises(ValueError, match="Unicode-aware lower"):
        dialect.normalized_sql(column, rules)


def test_time_zones_need_icu_in_duckdb() -> None:
    from whydiff.dialects.duckdb import DuckDBDialect
    from whydiff.model import Column
    from whydiff.normalize import NormalizationRules

    dialect = DuckDBDialect()
    column = Column("paid_at", "timestamp with time zone", TypeFamily.TIMESTAMPTZ)
    assert "timezone(" in dialect.normalized_sql(column, NormalizationRules())
    dialect.icu_error = "no network"  # what the connector sets when icu does not load
    with pytest.raises(ValueError, match=r"paid_at has a time zone.*no network"):
        dialect.normalized_sql(column, NormalizationRules())
