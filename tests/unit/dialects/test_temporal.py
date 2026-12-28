from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from pydantic import ValidationError

from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.temporal import (
    TemporalEngine,
    TemporalSession,
    decode_temporal_transport,
    temporal_evidence,
    temporal_sql,
    temporal_transport_sql,
)
from whydiff.dialects.text_boolean import PhaseEvidence, PhaseIssue, PhaseStatus
from whydiff.engine.planner import CanonicalForm, Capability, CapabilityConfirmation
from whydiff.model import NativeType, TemporalParams, TypeFamily, TypeSpec
from whydiff.normalize.reference_v2.temporal import TemporalInfinity
from whydiff.normalize.rules import PlanNormalizationRules

_DUCK = TemporalEngine.DUCKDB
_PG = TemporalEngine.POSTGRES
_RULES = PlanNormalizationRules()
_TS = CanonicalForm.TIMESTAMP
_END = 9_223_371_331_200_000_000


def _timestamp(typmod: int) -> TypeSpec:
    declared = f"({typmod})" if typmod >= 0 else ""
    return TypeSpec(
        TypeFamily.TIMESTAMP,
        NativeType(
            "postgres",
            f"timestamp{declared} without time zone",
            ("pg_catalog", "timestamp"),
            typmod,
        ),
        TemporalParams(6 if typmod == -1 else typmod),
    )


def _packet(value: int, width: int = 8) -> bytes:
    return value.to_bytes(width, "big", signed=True)


def test_postgres_end_timestamp_and_sentinels_for_each_typmod() -> None:
    for typmod in (-1, *range(7)):
        spec = _timestamp(typmod)
        assert decode_temporal_transport(_packet(_END), _PG, spec) == _END
        assert decode_temporal_transport(_packet(-(2**63)), _PG, spec) is TemporalInfinity.NEGATIVE
        assert decode_temporal_transport(_packet(2**63 - 1), _PG, spec) is TemporalInfinity.POSITIVE
        with pytest.raises(ValueError, match="stored range"):
            decode_temporal_transport(_packet(_END + 1), _PG, spec)
        with pytest.raises(ValueError, match="stored range"):
            decode_temporal_transport(_packet(-211_813_488_000_000_001), _PG, spec)
    with pytest.raises(ValueError, match="quantum"):
        decode_temporal_transport(_packet(-1), _PG, _timestamp(4))


@pytest.mark.parametrize("value", [b"", b"1234", bytes(9)])
def test_postgres_rejects_wrong_width(value: bytes) -> None:
    with pytest.raises(ValueError, match="width"):
        decode_temporal_transport(value, _PG, _timestamp(6))


def test_postgres_rejects_wrong_loader_and_invalid_days() -> None:
    date = TypeSpec(TypeFamily.DATE, NativeType("postgres", "date", ("pg_catalog", "date"), -1))
    with pytest.raises(TypeError, match="bytea"):
        decode_temporal_transport(memoryview(_packet(0, 4)), _PG, date)
    for raw in (-2_451_546, 2_145_031_949):
        with pytest.raises(ValueError, match="range"):
            decode_temporal_transport(_packet(raw, 4), _PG, date)


@pytest.mark.parametrize(("descriptor", "bits"), [("DATE", 32), ("TIMESTAMP_NS", 64)])
def test_duckdb_native_extremes_and_invalid_transport(descriptor: str, bits: int) -> None:
    spec = parse_type(descriptor)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    assert decode_temporal_transport(None, _DUCK, spec) is None
    assert decode_temporal_transport(lo, _DUCK, spec) == lo
    assert decode_temporal_transport(lo + 1, _DUCK, spec) is TemporalInfinity.NEGATIVE
    assert decode_temporal_transport(lo + 2, _DUCK, spec) == lo + 2
    assert decode_temporal_transport(hi, _DUCK, spec) is TemporalInfinity.POSITIVE
    for value in (True, 1.0, "0"):
        with pytest.raises(TypeError, match="integer"):
            decode_temporal_transport(value, _DUCK, spec)
    for raw in (lo - 1, hi + 1):
        with pytest.raises(ValueError, match="width"):
            decode_temporal_transport(raw, _DUCK, spec)


_SESSION = TemporalSession(
    _DUCK,
    "v2.0.1",
    "8d78114e90",
    old_implicit_casting=False,
    icu_loaded=True,
    transport_build="duckdb 2.0.1",
    reviewed_build=True,
    reviewed_l1_primitives=True,
    reviewed_l2_primitives=True,
    reviewed_transport=True,
)
_PG_SESSION = TemporalSession(
    _PG,
    "160016",
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit",
    server_encoding="UTF8",
    client_encoding="UTF8",
    transport_build="psycopg 3.3.9/binary/180006",
    reviewed_build=True,
    reviewed_l1_primitives=True,
    reviewed_l2_primitives=True,
    reviewed_transport=True,
)


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(_timestamp(-2), id="typmod-too-low"),
        pytest.param(_timestamp(7), id="typmod-too-high"),
        pytest.param(
            replace(_timestamp(-1), native=replace(_timestamp(-1).native, typmod=None)),
            id="typmod-missing",
        ),
        pytest.param(
            replace(_timestamp(3), params=TemporalParams(6)), id="declared-precision-mismatch"
        ),
        pytest.param(
            replace(_timestamp(-1), params=TemporalParams(0)), id="default-precision-mismatch"
        ),
        pytest.param(
            replace(
                _timestamp(3), native=replace(_timestamp(3).native, identity=("pg_catalog", "date"))
            ),
            id="incorrect-type-name",
        ),
        pytest.param(
            replace(
                _timestamp(3),
                native=replace(_timestamp(3).native, identity=("public", "timestamp")),
            ),
            id="incorrect-type-schema",
        ),
    ],
)
def test_postgres_rejects_invalid_temporal_metadata(spec: TypeSpec) -> None:
    observed = temporal_evidence(_PG_SESSION, spec, _TS, _RULES)
    refused = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.NATIVE_TYPE)
    assert observed.l1 == observed.l2 == refused
    assert not observed.confirmations


@pytest.mark.parametrize(
    ("options", "l1_issue", "l2_issue"),
    [
        ({"server_encoding": None}, PhaseIssue.SERVER_ENCODING, PhaseIssue.SERVER_ENCODING),
        ({"server_encoding": "LATIN1"}, PhaseIssue.SERVER_ENCODING, PhaseIssue.SERVER_ENCODING),
        ({"client_encoding": None}, None, PhaseIssue.CLIENT_ENCODING),
        ({"client_encoding": "SQL_ASCII"}, None, PhaseIssue.CLIENT_ENCODING),
        ({"reviewed_l1_primitives": False}, PhaseIssue.SQL_PRIMITIVES, None),
        ({"reviewed_l2_primitives": False}, None, PhaseIssue.SQL_PRIMITIVES),
        ({"reviewed_transport": False}, None, PhaseIssue.TRANSPORT),
        ({"transport_build": "psycopg 3.3.9/python/180006"}, None, PhaseIssue.TRANSPORT),
        ({"reviewed_build": False}, PhaseIssue.BUILD, PhaseIssue.BUILD),
        ({"version": "160015"}, PhaseIssue.BUILD, PhaseIssue.BUILD),
        ({"build": "other build"}, PhaseIssue.BUILD, PhaseIssue.BUILD),
    ],
)
def test_postgres_requires_evidence_for_both_phases(
    options: dict[str, Any], l1_issue: PhaseIssue | None, l2_issue: PhaseIssue | None
) -> None:
    observed = temporal_evidence(replace(_PG_SESSION, **options), _timestamp(3), _TS, _RULES)
    for phase, issue in ((observed.l1, l1_issue), (observed.l2, l2_issue)):
        status = PhaseStatus.VERIFIED if issue is None else PhaseStatus.NOT_VERIFIED
        assert phase == PhaseEvidence(status, issue)
    assert not observed.confirmations


@pytest.mark.parametrize(
    ("options", "l1", "l2"),
    [
        ({"build": "other"}, PhaseIssue.BUILD, PhaseIssue.BUILD),
        ({"reviewed_build": False}, PhaseIssue.BUILD, PhaseIssue.BUILD),
        ({"reviewed_l1_primitives": False}, PhaseIssue.SQL_PRIMITIVES, None),
        ({"reviewed_l2_primitives": False}, None, PhaseIssue.SQL_PRIMITIVES),
        ({"reviewed_transport": False}, None, PhaseIssue.TRANSPORT),
        ({"transport_build": "other"}, None, PhaseIssue.TRANSPORT),
        ({"old_implicit_casting": True}, PhaseIssue.SESSION_SETTINGS, PhaseIssue.SESSION_SETTINGS),
        ({"icu_loaded": None}, PhaseIssue.SESSION_SETTINGS, PhaseIssue.SESSION_SETTINGS),
        ({"icu_loaded": False}, None, PhaseIssue.TRANSPORT),
    ],
)
def test_separate_operational_assumptions(
    options: dict[str, Any], l1: PhaseIssue | None, l2: PhaseIssue | None
) -> None:
    spec = parse_type("TIMESTAMP")
    observed = temporal_evidence(replace(_SESSION, **options), spec, _TS, _RULES)
    assert (observed.l1.issue, observed.l2.issue) == (l1, l2)
    assert not observed.confirmations


@pytest.mark.parametrize("descriptor", ["TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMPTZ_NS"])
def test_refused_duckdb_types(descriptor: str) -> None:
    spec = parse_type(descriptor)
    form = CanonicalForm.UTC_INSTANT if descriptor == "TIMESTAMPTZ_NS" else _TS
    for p in (None, *range(10)):
        rules = PlanNormalizationRules(timestamp_precision=p)
        evidence = temporal_evidence(_SESSION, spec, form, rules)
        assert evidence.l1.status is PhaseStatus.UNSUPPORTED
        assert not evidence.confirmations
        if descriptor != "TIMESTAMPTZ_NS":
            assert evidence.l1.issue is PhaseIssue.SQL_VALUE_RANGE
            assert evidence.l2.issue is PhaseIssue.TRANSPORT_VALUE_RANGE
        else:
            assert evidence.l2.issue is PhaseIssue.NATIVE_TYPE
        with pytest.raises(ValueError, match="Unsupported temporal type"):
            temporal_sql("v", _DUCK, spec, form, rules)
    with pytest.raises(ValueError, match="Unsupported temporal type"):
        temporal_transport_sql("v", _DUCK, spec)


def test_exact_type_form_and_rule_scope() -> None:
    spec = parse_type("TIMESTAMP_NS")
    rules = PlanNormalizationRules(timestamp_precision=9)
    evidence = temporal_evidence(_SESSION, spec, _TS, rules)
    assert evidence.confirmations == {
        CapabilityConfirmation(cap, spec, _TS, rules)
        for cap in (
            Capability.EXTENDED_TIMESTAMP,
            Capability.NANOSECOND_TIMESTAMP,
            Capability.TIMESTAMP_TRUNCATION,
        )
    }
    for bad_spec in (
        replace(spec, params=TemporalParams(6)),
        replace(spec, issue="catalog-reported issue"),
        replace(spec, domains=(NativeType("duckdb", "alias"),)),
        replace(spec, native=replace(spec.native, identity=("main", "TIMESTAMP_NS"))),
        replace(spec, native=replace(spec.native, typmod=-1)),
        replace(spec, native=replace(spec.native, dialect="greenplum")),
        replace(spec, native=replace(spec.native, descriptor="DATETIME")),
    ):
        assert temporal_evidence(_SESSION, bad_spec, _TS, rules).l1.issue is PhaseIssue.NATIVE_TYPE
    assert temporal_evidence(_SESSION, spec, CanonicalForm.UTC_INSTANT, rules).l1.issue is (
        PhaseIssue.FORM_OR_RULES
    )
    extra = PlanNormalizationRules(timestamp_precision=9, trim_strings=True)
    assert temporal_evidence(_SESSION, spec, _TS, extra).l1.issue is PhaseIssue.FORM_OR_RULES


def test_plan_precision_json_contract() -> None:
    for payload, precision in [
        ("{}", None),
        ('{"timestamp_precision":null}', None),
        ('{"timestamp_precision":0}', 0),
        ('{"timestamp_precision":6}', 6),
        ('{"timestamp_precision":9}', 9),
    ]:
        rules = PlanNormalizationRules.model_validate_json(payload)
        assert rules.timestamp_precision == precision
        assert PlanNormalizationRules.model_validate_json(rules.model_dump_json()) == rules
    for invalid in ("-1", "10", "false", "0.5", '"6"'):
        with pytest.raises(ValidationError):
            PlanNormalizationRules.model_validate_json(f'{{"timestamp_precision":{invalid}}}')
