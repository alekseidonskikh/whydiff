from dataclasses import replace
from uuid import UUID

import pytest

from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.scalar import (
    ScalarEngine,
    ScalarSession,
    decode_scalar_transport,
    scalar_evidence,
    scalar_sql,
    scalar_transport_sql,
)
from whydiff.dialects.text_boolean import PhaseIssue, PhaseStatus
from whydiff.engine.planner import CanonicalForm, Capability, CapabilityConfirmation
from whydiff.model import EnumParams, NativeType, TypeFamily, TypeSpec
from whydiff.normalize.rules import PlanNormalizationRules

_DUCK = ScalarEngine.DUCKDB
_PG = ScalarEngine.POSTGRES
_RULES = PlanNormalizationRules()
_DUCK_SESSION = ScalarSession(
    _DUCK, "v2.0.1", "8d78114e90",
    transport_build="duckdb 2.0.1", reviewed_build=True, reviewed_l1_primitives=True,
    reviewed_l2_primitives=True, reviewed_transport=True,
)  # fmt: skip
_PG_SESSION = ScalarSession(
    _PG, "160016",
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit",
    "UTF8", "UTF8", "psycopg 3.3.9/binary/180006",
    reviewed_build=True, reviewed_l1_primitives=True, reviewed_l2_primitives=True,
    reviewed_transport=True,
)  # fmt: skip
_PG_UUID = TypeSpec(TypeFamily.UUID, NativeType("postgres", "uuid", ("pg_catalog", "uuid"), -1))
_PG_ENUM = TypeSpec(
    TypeFamily.ENUM, NativeType("postgres", "other", ("demo", "other"), -1), EnumParams(("", "é"))
)
_PG_BYTES = TypeSpec(
    TypeFamily.BINARY, NativeType("postgres", "bytea", ("pg_catalog", "bytea"), -1)
)


@pytest.mark.parametrize(
    ("session", "spec", "form", "capability"),
    [
        (_PG_SESSION, _PG_UUID, CanonicalForm.UUID, Capability.UUID),
        (_DUCK_SESSION, parse_type("UUID"), CanonicalForm.UUID, Capability.UUID),
        (_PG_SESSION, _PG_ENUM, CanonicalForm.ENUM_LABEL, Capability.ENUM_LABEL),
        (
            _DUCK_SESSION,
            parse_type("ENUM('', 'é')"),
            CanonicalForm.ENUM_LABEL,
            Capability.ENUM_LABEL,
        ),
    ],
)
def test_confirmation_requires_independent_evidence(
    session: ScalarSession, spec: TypeSpec, form: CanonicalForm, capability: Capability
) -> None:
    result = scalar_evidence(session, spec, form, _RULES)
    assert result.confirmations == {CapabilityConfirmation(capability, spec, form, _RULES)}
    no_l1 = scalar_evidence(replace(session, reviewed_l1_primitives=False), spec, form, _RULES)
    assert (no_l1.l1.issue, no_l1.l2.status) == (PhaseIssue.SQL_PRIMITIVES, PhaseStatus.VERIFIED)
    no_l2 = scalar_evidence(replace(session, reviewed_l2_primitives=False), spec, form, _RULES)
    assert (no_l2.l1.status, no_l2.l2.issue) == (PhaseStatus.VERIFIED, PhaseIssue.SQL_PRIMITIVES)
    no_transport = scalar_evidence(replace(session, transport_build="unknown"), spec, form, _RULES)
    assert no_transport.l2.issue is PhaseIssue.TRANSPORT
    assert not (no_l1.confirmations or no_l2.confirmations or no_transport.confirmations)
    for unknown in (replace(session, reviewed_build=False), replace(session, build="unknown")):
        result = scalar_evidence(unknown, spec, form, _RULES)
        assert result.l1.issue is result.l2.issue is PhaseIssue.BUILD
        assert not result.confirmations


@pytest.mark.parametrize(
    ("session", "spec", "l2_issue"),
    [
        (_PG_SESSION, _PG_BYTES, PhaseIssue.TRANSPORT_VALUE_RANGE),
        (_DUCK_SESSION, parse_type("BLOB"), None),
    ],
)
def test_unbounded_binary_does_not_confirm(
    session: ScalarSession, spec: TypeSpec, l2_issue: PhaseIssue | None
) -> None:
    result = scalar_evidence(session, spec, CanonicalForm.BINARY, _RULES)
    assert result.l1.issue is PhaseIssue.SQL_VALUE_RANGE
    assert result.l2.issue is l2_issue
    assert not result.confirmations


def test_postgres_enum_requires_utf8_server_for_both_phases() -> None:
    session = replace(_PG_SESSION, server_encoding="LATIN1")
    result = scalar_evidence(session, _PG_ENUM, CanonicalForm.ENUM_LABEL, _RULES)
    assert result.l1.issue is result.l2.issue is PhaseIssue.SERVER_ENCODING
    assert not result.confirmations


@pytest.mark.parametrize("client_encoding", ["UTF8", "LATIN1", "WIN1252", None])
def test_postgres_enum_requires_utf8_client_for_l2_only(client_encoding: str | None) -> None:
    session = replace(_PG_SESSION, client_encoding=client_encoding)
    result = scalar_evidence(session, _PG_ENUM, CanonicalForm.ENUM_LABEL, _RULES)
    assert result.l1.status is PhaseStatus.VERIFIED
    if client_encoding == "UTF8":
        assert result.l2.status is PhaseStatus.VERIFIED
        assert result.confirmations
    else:
        assert result.l2.issue is PhaseIssue.CLIENT_ENCODING
        assert not result.confirmations


@pytest.mark.parametrize(
    ("session", "spec", "form"),
    [
        (_PG_SESSION, replace(_PG_UUID, domains=(_PG_UUID.native,)), CanonicalForm.UUID),
        (
            _PG_SESSION,
            replace(_PG_UUID, native=NativeType("postgres", "uuid", ("other", "uuid"), -1)),
            CanonicalForm.UUID,
        ),
        (
            _PG_SESSION,
            replace(_PG_UUID, native=replace(_PG_UUID.native, typmod=4)),
            CanonicalForm.UUID,
        ),
        (
            _DUCK_SESSION,
            replace(parse_type("ENUM('a')"), params=EnumParams(("b",))),
            CanonicalForm.ENUM_LABEL,
        ),
        (
            _DUCK_SESSION,
            replace(parse_type("UUID"), native=NativeType("duckdb", "other")),
            CanonicalForm.UUID,
        ),
        (_DUCK_SESSION, parse_type("UUID[]"), CanonicalForm.UUID),
        (_DUCK_SESSION, parse_type("VARCHAR"), CanonicalForm.ENUM_LABEL),
    ],
)
def test_native_type_must_match(
    session: ScalarSession, spec: TypeSpec, form: CanonicalForm
) -> None:
    result = scalar_evidence(session, spec, form, _RULES)
    assert result.l1.issue is result.l2.issue is PhaseIssue.NATIVE_TYPE
    assert not result.confirmations
    with pytest.raises(ValueError, match="Unsupported scalar"):
        scalar_sql("v", session.engine, spec, form, _RULES)
    with pytest.raises(ValueError, match="Unsupported scalar"):
        scalar_transport_sql("v", session.engine, spec)


def test_wrong_form_and_rules_are_rejected() -> None:
    for form, rules in (
        (CanonicalForm.UTF8_TEXT, _RULES),
        (CanonicalForm.ENUM_LABEL, PlanNormalizationRules(trim_strings=True)),
    ):
        evidence = scalar_evidence(_PG_SESSION, _PG_ENUM, form, rules)
        assert evidence.l1.issue is evidence.l2.issue is PhaseIssue.FORM_OR_RULES
        with pytest.raises(ValueError, match="Unsupported scalar"):
            scalar_sql("v", _PG, _PG_ENUM, form, rules)


def test_transport_rejects_coercion() -> None:
    uuid = UUID("00112233-4455-6677-8899-aabbccddeeff")
    assert decode_scalar_transport(uuid.bytes, TypeFamily.UUID) == uuid
    for value, spec in (
        (str(uuid), _PG_UUID),
        (uuid, _PG_UUID),
        ("00", _PG_BYTES),
        (b"a", _PG_ENUM),
    ):
        with pytest.raises(TypeError, match="Unexpected driver value"):
            decode_scalar_transport(value, spec.family)
    with pytest.raises(ValueError, match="16 UUID bytes"):
        decode_scalar_transport(b"\0" * 17, TypeFamily.UUID)
