from __future__ import annotations

import unicodedata
from dataclasses import replace

import pytest
from pydantic import ValidationError

from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.text_boolean import (
    PhaseIssue,
    PhaseStatus,
    TextBooleanEngine,
    TextBooleanSession,
    decode_text_boolean_transport,
    text_boolean_evidence,
    text_boolean_projection_sql,
    text_boolean_sql,
)
from whydiff.engine.planner import (
    CanonicalForm,
    Capability,
    CapabilityConfirmation,
    ComparisonMode,
    NativeRule,
    PlanError,
    Planner,
    PlanReason,
)
from whydiff.model import CatalogColumn, NativeType, TextParams, TypeFamily, TypeSpec
from whydiff.normalize.rules import PlanNormalizationRules

_PG = TextBooleanEngine.POSTGRES
_DUCK = TextBooleanEngine.DUCKDB
_TEXT = CanonicalForm.UTF8_TEXT
_STRICT = PlanNormalizationRules()
_ASCII = PlanNormalizationRules(trim_strings=True, ascii_case_insensitive=True)
_UNICODE = PlanNormalizationRules(case_insensitive=True)
_PG_SESSION = TextBooleanSession(
    _PG,
    "160016",
    "PostgreSQL 16.16 (Ubuntu 16.16-0ubuntu0.24.04.1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, 64-bit",
    "UTF8",
    "UTF8",
    transport_build="psycopg 3.3.9/binary/180006",
    reviewed_build=True,
    reviewed_sql_primitives=True,
    reviewed_transport=True,
)
_PG_DEBIAN_SESSION = replace(
    _PG_SESSION,
    build=(
        "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
        "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit"
    ),
)
_DUCK_SESSION = TextBooleanSession(
    _DUCK,
    "v2.0.1",
    "8d78114e90",
    transport_build="duckdb 2.0.1",
    reviewed_build=True,
    reviewed_sql_primitives=True,
    reviewed_transport=True,
)
_VARCHAR = parse_type("VARCHAR")
_PG_BOOLEAN = TypeSpec(
    TypeFamily.BOOLEAN, NativeType("postgres", "boolean", ("pg_catalog", "bool"), -1)
)
_PG_VARCHAR = TypeSpec(
    TypeFamily.TEXT,
    NativeType("postgres", "character varying(4)", ("pg_catalog", "varchar"), 8),
    TextParams(4),
)
_BPCHAR = TypeSpec(
    TypeFamily.TEXT,
    NativeType("postgres", "character(4)", ("pg_catalog", "bpchar"), 8),
    TextParams(4, fixed_width=True),
)


def test_internal_ascii_option_is_strict_and_exclusive() -> None:
    assert not PlanNormalizationRules.model_validate_json("{}").ascii_case_insensitive
    assert PlanNormalizationRules.model_validate_json(_ASCII.model_dump_json()) == _ASCII
    with pytest.raises(ValidationError, match="mutually exclusive"):
        PlanNormalizationRules.model_validate(
            {"case_insensitive": True, "ascii_case_insensitive": True}
        )
    with pytest.raises(ValidationError):
        PlanNormalizationRules.model_validate({"ascii_case_insensitive": "true"})


@pytest.mark.parametrize("session", [_PG_SESSION, _PG_DEBIAN_SESSION], ids=["ubuntu", "debian"])
@pytest.mark.parametrize(
    ("spec", "form", "rules", "operations"),
    [
        (_PG_BOOLEAN, CanonicalForm.BOOLEAN, _STRICT, {Capability.BOOLEAN}),
        (
            _PG_VARCHAR,
            _TEXT,
            _ASCII,
            {Capability.UTF8_TEXT, Capability.ASCII_TRIM, Capability.ASCII_LOWER},
        ),
        (
            _BPCHAR,
            _TEXT,
            _ASCII,
            {
                Capability.UTF8_TEXT,
                Capability.FIXED_WIDTH_PADDING,
                Capability.ASCII_TRIM,
                Capability.ASCII_LOWER,
            },
        ),
    ],
    ids=["boolean", "varchar", "bpchar"],
)
def test_postgres_reviewed_builds_confirm_exact_requests(
    session: TextBooleanSession,
    spec: TypeSpec,
    form: CanonicalForm,
    rules: PlanNormalizationRules,
    operations: set[Capability],
) -> None:
    result = text_boolean_evidence(session, spec, form, rules)
    assert result.l1.status is result.l2.status is PhaseStatus.VERIFIED
    assert result.l1.issue is result.l2.issue is None
    assert result.confirmations == frozenset(
        CapabilityConfirmation(operation, spec, form, rules) for operation in operations
    )


@pytest.mark.parametrize("session", [_PG_SESSION, _PG_DEBIAN_SESSION], ids=["ubuntu", "debian"])
@pytest.mark.parametrize(
    ("spec", "form", "rules"),
    [(_PG_BOOLEAN, CanonicalForm.BOOLEAN, _STRICT), (_PG_VARCHAR, _TEXT, _ASCII)],
    ids=["boolean", "text"],
)
def test_postgres_gate_requires_exact_build_version_and_attestations(
    session: TextBooleanSession, spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules
) -> None:
    unattested = TextBooleanSession(
        session.engine,
        session.version,
        session.build,
        server_encoding=session.server_encoding,
        client_encoding=session.client_encoding,
        transport_build=session.transport_build,
    )
    for candidate, l1_issue, l2_issue in (
        (replace(session, build=f"{session.build} (custom)"), PhaseIssue.BUILD, PhaseIssue.BUILD),
        (replace(session, version="160017"), PhaseIssue.BUILD, PhaseIssue.BUILD),
        (unattested, PhaseIssue.BUILD, PhaseIssue.BUILD),
        (replace(session, reviewed_build=False), PhaseIssue.BUILD, PhaseIssue.BUILD),
        (replace(session, reviewed_sql_primitives=False), PhaseIssue.SQL_PRIMITIVES, None),
        (replace(session, reviewed_transport=False), None, PhaseIssue.TRANSPORT),
    ):
        result = text_boolean_evidence(candidate, spec, form, rules)
        assert result.l1.issue is l1_issue and result.l2.issue is l2_issue
        assert result.l1.status is (
            PhaseStatus.VERIFIED if l1_issue is None else PhaseStatus.NOT_VERIFIED
        )
        assert result.l2.status is (
            PhaseStatus.VERIFIED if l2_issue is None else PhaseStatus.NOT_VERIFIED
        )
        assert not result.confirmations


@pytest.mark.parametrize("session", [_PG_SESSION, _PG_DEBIAN_SESSION], ids=["ubuntu", "debian"])
def test_l1_and_l2_evidence_are_independent(session: TextBooleanSession) -> None:
    for candidate, l1, l2 in (
        (replace(session, transport_build="unknown"), None, PhaseIssue.TRANSPORT),
        (replace(session, client_encoding="LATIN1"), None, PhaseIssue.CLIENT_ENCODING),
        (
            replace(session, server_encoding="SQL_ASCII"),
            PhaseIssue.SERVER_ENCODING,
            PhaseIssue.SERVER_ENCODING,
        ),
    ):
        result = text_boolean_evidence(candidate, _BPCHAR, _TEXT, _ASCII)
        assert result.l1.issue is l1 and result.l2.issue is l2
        assert (result.l1.status is PhaseStatus.VERIFIED) == (l1 is None)
        assert (result.l2.status is PhaseStatus.VERIFIED) == (l2 is None)
        assert not result.confirmations


@pytest.mark.parametrize("name", ["text", "varchar", "bpchar"])
def test_unbounded_postgres_does_not_inherit_bounded_evidence(name: str) -> None:
    spec = TypeSpec(
        TypeFamily.TEXT,
        NativeType("postgres", name, ("pg_catalog", name), -1),
        TextParams(fixed_width=name == "bpchar"),
    )
    strict = text_boolean_evidence(_PG_SESSION, spec, _TEXT, _STRICT)
    assert strict.l1.issue is (PhaseIssue.SQL_VALUE_RANGE if name == "bpchar" else None)
    assert strict.l2.issue is PhaseIssue.TRANSPORT_VALUE_RANGE
    for rules in (
        _ASCII,
        PlanNormalizationRules(trim_strings=True),
        PlanNormalizationRules(ascii_case_insensitive=True),
    ):
        result = text_boolean_evidence(_PG_SESSION, spec, _TEXT, rules)
        assert result.l1.issue is PhaseIssue.SQL_VALUE_RANGE
        assert result.l2.issue is PhaseIssue.TRANSPORT_VALUE_RANGE
        assert not result.confirmations


@pytest.mark.parametrize(
    "spec",
    [
        replace(_BPCHAR, params=TextParams(4)),
        replace(_BPCHAR, params=TextParams(0, True), native=replace(_BPCHAR.native, typmod=4)),
        replace(_BPCHAR, domains=(NativeType("postgres", "custom"),)),
        replace(_BPCHAR, native=replace(_BPCHAR.native, dialect="greenplum")),
        replace(_BPCHAR, native=replace(_BPCHAR.native, identity=("pg_catalog", "name"))),
        replace(_BPCHAR, native=replace(_BPCHAR.native, identity=("public", "bpchar"))),
    ],
)
def test_catalog_scope_does_not_inherit_family_evidence(spec: TypeSpec) -> None:
    result = text_boolean_evidence(_PG_SESSION, spec, _TEXT, _STRICT)
    assert result.l1.status is result.l2.status is PhaseStatus.UNSUPPORTED
    assert result.l1.issue is result.l2.issue is PhaseIssue.NATIVE_TYPE
    assert not result.confirmations


@pytest.mark.parametrize("trim", [False, True])
def test_unverified_unicode_cannot_inherit_ascii_confirmation(trim: bool) -> None:
    rules = PlanNormalizationRules(trim_strings=trim, case_insensitive=True)
    ascii_evidence = text_boolean_evidence(_DUCK_SESSION, _VARCHAR, _TEXT, _ASCII)
    assert ascii_evidence.l1.status is ascii_evidence.l2.status is PhaseStatus.VERIFIED
    for session, spec in [(_DUCK_SESSION, _VARCHAR), (_PG_SESSION, _BPCHAR)]:
        unicode = text_boolean_evidence(session, spec, _TEXT, rules)
        assert unicode.l1.issue is PhaseIssue.UNICODE_LOWER
        assert not unicode.confirmations
        with pytest.raises(ValueError, match="Unicode lowercase SQL"):
            text_boolean_sql('"value"', session.engine, spec, _TEXT, rules)


@pytest.mark.parametrize("trim", [False, True])
def test_unicode_l2_requires_reviewed_reference_version(
    monkeypatch: pytest.MonkeyPatch, trim: bool
) -> None:
    rules = PlanNormalizationRules(trim_strings=trim, case_insensitive=True)
    monkeypatch.setattr(unicodedata, "unidata_version", "15.0.0")
    reviewed = text_boolean_evidence(_DUCK_SESSION, _VARCHAR, _TEXT, rules)
    assert reviewed.l1.issue is PhaseIssue.UNICODE_LOWER
    assert reviewed.l2.status is PhaseStatus.VERIFIED
    assert not reviewed.confirmations

    monkeypatch.setattr(unicodedata, "unidata_version", "16.0.0")
    unknown = text_boolean_evidence(_DUCK_SESSION, _VARCHAR, _TEXT, rules)
    assert unknown.l1.issue is PhaseIssue.UNICODE_LOWER
    assert unknown.l2.status is PhaseStatus.NOT_VERIFIED
    assert unknown.l2.issue is PhaseIssue.UNICODE_REFERENCE_VERSION
    assert not unknown.confirmations


@pytest.mark.parametrize("transport", [False, True])
@pytest.mark.parametrize(
    ("binary", "bytea_output", "fits"), [(False, "hex", 12), (True, None, 25), (False, "escape", 6)]
)
def test_postgres_projection_checks_full_datarow(
    binary: bool, bytea_output: str | None, fits: int, transport: bool
) -> None:
    spec = TypeSpec(
        TypeFamily.TEXT,
        NativeType(
            "postgres", "character varying(10485760)", ("pg_catalog", "varchar"), 10_485_764
        ),
        TextParams(10_485_760),
    )
    session = replace(_PG_SESSION, bytea_output=bytea_output)
    evidence = text_boolean_evidence(session, spec, _TEXT, _STRICT)
    assert evidence.l1.status is evidence.l2.status is PhaseStatus.VERIFIED
    fields = [(f'"col{i}"', spec, _TEXT, _STRICT) for i in range(fits + 1)]
    assert (
        len(text_boolean_projection_sql(fields[:-1], session, binary=binary, transport=transport))
        == fits
    )
    with pytest.raises(PlanError) as error:
        text_boolean_projection_sql(fields, session, binary=binary, transport=transport)
    assert error.value.reason is PlanReason.PROJECTION_TOO_WIDE


def test_postgres_text_projection_needs_observed_bytea_output() -> None:
    columns = [('"value"', _BPCHAR, _TEXT, _STRICT)]
    with pytest.raises(PlanError) as error:
        text_boolean_projection_sql(columns, _PG_SESSION)
    assert error.value.reason is PlanReason.CAPABILITY_UNAVAILABLE


def test_booleans_have_distinct_form_and_transport() -> None:
    spec = parse_type("BOOLEAN")
    result = text_boolean_evidence(_DUCK_SESSION, spec, CanonicalForm.BOOLEAN, _STRICT)
    assert {item.capability for item in result.confirmations} == {Capability.BOOLEAN}
    invalid = text_boolean_evidence(_DUCK_SESSION, spec, _TEXT, _STRICT)
    assert invalid.l1.issue is invalid.l2.issue is PhaseIssue.FORM_OR_RULES
    with pytest.raises(TypeError):
        decode_text_boolean_transport(1, _DUCK, spec)
    with pytest.raises(UnicodeDecodeError):
        decode_text_boolean_transport(b"\xff", _PG, _BPCHAR)


@pytest.mark.parametrize("reverse", [False, True])
def test_planner_applies_ascii_to_values_and_only_opted_in_keys(reverse: bool) -> None:
    sides = [(_PG_SESSION, _BPCHAR), (_DUCK_SESSION, _VARCHAR)]
    if reverse:
        sides.reverse()
    (source, src), (target, tgt) = sides
    rules = (_STRICT, _ASCII)
    source_caps = frozenset().union(
        *(text_boolean_evidence(source, src, _TEXT, rule).confirmations for rule in rules)
    )
    target_caps = frozenset().union(
        *(text_boolean_evidence(target, tgt, _TEXT, rule).confirmations for rule in rules)
    )
    left = [CatalogColumn("key", src), CatalogColumn("value", src)]
    right = [CatalogColumn("key", tgt), CatalogColumn("value", tgt)]
    planner = Planner(source_caps, target_caps, _ASCII)
    strict = planner.plan(left, right, ["key"]).key.components[0]
    assert strict.mode is ComparisonMode.STRICT
    assert strict.rules == _STRICT
    assert (strict.target if reverse else strict.source).native_rules == (
        NativeRule.STRIP_FIXED_WIDTH_PADDING,
    )
    normalized = replace(planner, key_normalize=True).plan(left, right, ["key"]).key.components[0]
    assert normalized.mode is ComparisonMode.NORMALIZED and normalized.rules == _ASCII
    assert Capability.ASCII_LOWER in normalized.source.confirmed_capabilities
    assert Capability.ASCII_LOWER in normalized.target.confirmed_capabilities
    with pytest.raises(PlanError) as error:
        replace(planner, rules=_UNICODE).plan(left, right, ["key"])
    assert error.value.reason is PlanReason.NORMALIZATION_UNAVAILABLE
