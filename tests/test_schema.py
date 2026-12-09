from __future__ import annotations

import pytest

from whydiff.engine.schema import (
    _diagnosis_family,
    _harmonize,
    _match_columns,
    _Pair,
    _prepare_schema,
)
from whydiff.model import Column, TypeFamily


def _col(name: str, family: TypeFamily) -> Column:
    return Column(name, family.value, family)


def test_match_columns_ignores_left_out_columns() -> None:
    src = [_col("id", TypeFamily.INTEGER), _col("v", TypeFamily.TEXT), _col("old", TypeFamily.TEXT)]
    tgt = [
        _col("ID", TypeFamily.INTEGER),
        _col("v", TypeFamily.INTEGER),
        _col("etl", TypeFamily.DATE),
    ]
    pairs, schema = _match_columns(src, tgt, None, {"etl"})
    assert [p.name for p in pairs] == ["id", "v"]
    assert schema.only_in_source == ["old"] and schema.only_in_target == []
    pairs, schema = _match_columns(src, tgt, ["id"], set())
    assert [p.name for p in pairs] == ["id"]
    assert not schema.differs and schema.type_mismatches == []


def test_timestamp_and_timestamptz_are_diagnosed_as_time() -> None:
    naive, aware = _col("t", TypeFamily.TIMESTAMP), _col("t", TypeFamily.TIMESTAMPTZ)
    assert _diagnosis_family(_Pair("t", naive, aware)) is TypeFamily.TIMESTAMP
    text = _col("t", TypeFamily.TEXT)
    assert _diagnosis_family(_Pair("t", naive, text)) is TypeFamily.OTHER


def _columns(*names: str) -> list[Column]:
    return [Column(name, "integer", TypeFamily.INTEGER) for name in names]


def test_exact_column_names_win() -> None:
    source = _columns("id", "Amount", "amount")
    target = _columns("id", "amount", "Amount")
    pairs, schema = _match_columns(source, target, None, set(), key=["Amount"])
    assert [(p.source.name, p.target.name) for p in pairs] == [
        ("id", "id"),
        ("Amount", "Amount"),
        ("amount", "amount"),
    ]
    assert not schema.differs
    pairs, _ = _match_columns(source, target, ["id", "Amount"], set(), key=["id"])
    assert [p.name for p in pairs] == ["id", "Amount"]
    pairs, _ = _match_columns(source, target, None, {"Amount"}, key=["id"])
    assert [p.name for p in pairs] == ["id", "amount"]


def test_exact_match_is_reserved_before_fallback() -> None:
    source = _columns("Amount", "amount")
    target = _columns("AMOUNT", "amount")
    pairs, schema = _match_columns(source, target, None, set())
    assert [(p.source.name, p.target.name) for p in pairs] == [
        ("Amount", "AMOUNT"),
        ("amount", "amount"),
    ]
    assert not schema.differs


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_column_pairing_is_rejected(reverse: bool) -> None:
    source, target = _columns("id", "Amount", "amount"), _columns("id", "AMOUNT")
    if reverse:
        source, target = target, source
    with pytest.raises(LookupError, match="cannot be paired unambiguously") as exc:
        _match_columns(source, target, None, set())
    assert all(name in str(exc.value) for name in ("Amount", "amount", "AMOUNT"))
    assert "--exclude" in str(exc.value) and "--columns" in str(exc.value)
    pairs, schema = _match_columns(source, target, ["id"], set(), key=["id"])
    assert [p.name for p in pairs] == ["id"]
    assert not schema.differs


def test_ambiguous_selector_is_rejected() -> None:
    columns = _columns("Amount", "amount")
    with pytest.raises(LookupError, match="differ only in case"):
        _match_columns(columns, columns, None, set(), key=["AMOUNT"])
    with pytest.raises(ValueError, match="Key columns must be distinct"):
        _match_columns(columns, columns, None, set(), key=["Amount", "Amount"])


def test_unmatched_exact_key_does_not_use_another_column() -> None:
    with pytest.raises(LookupError, match="Key columns not found"):
        _match_columns(
            _columns("Amount", "amount"), _columns("amount"), None, set(), key=["Amount"]
        )


def test_prepare_schema_preserves_key_order_and_column_selection() -> None:
    source = _columns("value", "id", "region", "ignored")
    target = _columns("REGION", "ID", "value", "extra")
    keys, values, schema = _prepare_schema(source, target, ["REGION", "id"], ["value"], ())
    assert [(p.source.name, p.target.name) for p in keys] == [("region", "REGION"), ("id", "ID")]
    assert [p.name for p in values] == ["value"]
    assert schema.compared_columns == ["value", "id", "region"]
    assert not schema.differs


@pytest.mark.parametrize("reverse", [False, True])
def test_float_precision_harmonization(reverse: bool) -> None:
    single = Column("v", "real", TypeFamily.FLOAT, precision=24)
    double = Column("v", "double precision", TypeFamily.FLOAT, precision=53)
    source, target = (double, single) if reverse else (single, double)
    left, right, differed = _harmonize(source, target)
    assert differed
    assert left.precision == right.precision == 24
    assert (left.native_type, right.native_type) == (source.native_type, target.native_type)
    assert (source.precision, target.precision) == ((53, 24) if reverse else (24, 53))


def test_decimal_scale_difference_is_reported_without_rounding() -> None:
    source = Column("v", "numeric(10,2)", TypeFamily.DECIMAL, scale=2)
    target = Column("v", "numeric(10,4)", TypeFamily.DECIMAL, scale=4)
    assert _harmonize(source, target) == (source, target, True)
    pairs, schema = _match_columns([source], [target], None, set())
    assert (pairs[0].source, pairs[0].target) == (source, target)
    assert len(schema.type_mismatches) == 1
    mismatch = schema.type_mismatches[0]
    assert (mismatch.column, mismatch.compared_as) == ("v", "decimal")
    assert (mismatch.source_type, mismatch.target_type) == (source.native_type, target.native_type)
