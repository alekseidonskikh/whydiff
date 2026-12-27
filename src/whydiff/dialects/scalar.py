"""Isolated SQL projections and evidence for native UUID, BINARY and ENUM."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.dialects.text_boolean import PhaseEvidence, PhaseIssue, PhaseStatus
from whydiff.engine.planner import CanonicalForm, Capability, CapabilityConfirmation
from whydiff.model import EnumParams, TypeFamily, TypeSpec
from whydiff.normalize.rules import PlanNormalizationRules


class ScalarEngine(StrEnum):
    POSTGRES = "postgres"
    DUCKDB = "duckdb"


_FORMS = {
    TypeFamily.UUID: (CanonicalForm.UUID, Capability.UUID),
    TypeFamily.BINARY: (CanonicalForm.BINARY, Capability.BINARY),
    TypeFamily.ENUM: (CanonicalForm.ENUM_LABEL, Capability.ENUM_LABEL),
}
_PG_BUILD = (
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit"
)
_BUILDS = {
    ScalarEngine.POSTGRES: ("160016", _PG_BUILD),
    ScalarEngine.DUCKDB: ("v2.0.1", "8d78114e90"),
}
_TRANSPORT_BUILDS = {
    ScalarEngine.POSTGRES: "psycopg 3.3.9/binary/180006",
    ScalarEngine.DUCKDB: "duckdb 2.0.1",
}


@dataclass(frozen=True, slots=True)
class ScalarSession:
    """Observed settings and attestations scoped to the current connection.

    The caller attests the build provenance, and separately the L1 and L2
    primitives for the requested native type. This includes the DuckDB cast
    registry, and for L2 the reviewed cursor and driver loaders. PostgreSQL
    native enums require the default text cursor and unregistered enum loaders.
    """

    engine: ScalarEngine
    version: str
    build: str
    server_encoding: str | None = None
    client_encoding: str | None = None
    transport_build: str | None = None
    reviewed_build: bool = False
    reviewed_l1_primitives: bool = False
    reviewed_l2_primitives: bool = False
    reviewed_transport: bool = False


@dataclass(frozen=True, slots=True)
class ScalarEvidence:
    l1: PhaseEvidence
    l2: PhaseEvidence
    confirmations: frozenset[CapabilityConfirmation] = frozenset()


def scalar_session_sql(engine: ScalarEngine) -> str:
    if engine is ScalarEngine.POSTGRES:
        return (
            "select pg_catalog.current_setting('server_version_num'::pg_catalog.text), "
            "pg_catalog.version(), "
            "pg_catalog.current_setting('server_encoding'::pg_catalog.text), "
            "pg_catalog.current_setting('client_encoding'::pg_catalog.text)"
        )
    return "select library_version, source_id from system.main.pragma_version()"


def _supported_type(engine: ScalarEngine, spec: TypeSpec) -> bool:
    native = spec.native
    if (
        spec.family not in _FORMS
        or spec.issue is not None
        or spec.domains
        or native.dialect != engine.value
    ):
        return False
    if engine is ScalarEngine.DUCKDB:
        if spec.family is TypeFamily.ENUM:
            return isinstance(spec.params, EnumParams) and spec == parse_type(native.descriptor)
        descriptor = "UUID" if spec.family is TypeFamily.UUID else "BLOB"
        return (
            native.descriptor == descriptor
            and native.identity is None
            and native.typmod is None
            and spec.params is None
        )

    if native.typmod != -1 or native.identity is None:
        return False
    if spec.family is TypeFamily.ENUM:
        # The catalog assigns this family only to pg_type.typtype = 'e'.
        return isinstance(spec.params, EnumParams)
    name = "uuid" if spec.family is TypeFamily.UUID else "bytea"
    return native.identity == ("pg_catalog", name) and spec.params is None


def _not_verified(issue: PhaseIssue) -> PhaseEvidence:
    return PhaseEvidence(PhaseStatus.NOT_VERIFIED, issue)


def _phase_evidence(session: ScalarSession, spec: TypeSpec, *, transport: bool) -> PhaseEvidence:
    reviewed = session.reviewed_l2_primitives if transport else session.reviewed_l1_primitives
    if not reviewed:
        return _not_verified(PhaseIssue.SQL_PRIMITIVES)
    if transport and (
        not session.reviewed_transport
        or session.transport_build != _TRANSPORT_BUILDS[session.engine]
    ):
        return _not_verified(PhaseIssue.TRANSPORT)
    if spec.family is TypeFamily.BINARY:
        if not transport:
            # Hex expansion exceeds the maximum output length of either backend.
            return _not_verified(PhaseIssue.SQL_VALUE_RANGE)
        if session.engine is ScalarEngine.POSTGRES:
            return _not_verified(PhaseIssue.TRANSPORT_VALUE_RANGE)
    return PhaseEvidence(PhaseStatus.VERIFIED)


def scalar_evidence(
    session: ScalarSession, spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules
) -> ScalarEvidence:
    """Confirm a strict native form only when both phases cover its full range."""
    if not _supported_type(session.engine, spec):
        issue = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.NATIVE_TYPE)
        return ScalarEvidence(issue, issue)
    expected_form, capability = _FORMS[spec.family]
    if form is not expected_form or rules != PlanNormalizationRules():
        issue = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.FORM_OR_RULES)
        return ScalarEvidence(issue, issue)
    if not session.reviewed_build or (session.version, session.build) != _BUILDS[session.engine]:
        issue = _not_verified(PhaseIssue.BUILD)
        return ScalarEvidence(issue, issue)
    if session.engine is ScalarEngine.POSTGRES and spec.family is TypeFamily.ENUM:
        if session.server_encoding != "UTF8":
            issue = _not_verified(PhaseIssue.SERVER_ENCODING)
            return ScalarEvidence(issue, issue)
        if session.client_encoding != "UTF8":
            issue = _not_verified(PhaseIssue.CLIENT_ENCODING)
            return ScalarEvidence(issue, issue)

    l1 = _phase_evidence(session, spec, transport=False)
    l2 = _phase_evidence(session, spec, transport=True)
    if l1.status is not PhaseStatus.VERIFIED or l2.status is not PhaseStatus.VERIFIED:
        return ScalarEvidence(l1, l2)
    return ScalarEvidence(
        l1, l2, frozenset({CapabilityConfirmation(capability, spec, form, rules)})
    )


def scalar_sql(
    expr: str,
    engine: ScalarEngine,
    spec: TypeSpec,
    form: CanonicalForm,
    rules: PlanNormalizationRules,
) -> str:
    """Render L1 for a native column expression. Execution requires evidence."""
    if (
        not _supported_type(engine, spec)
        or form is not _FORMS[spec.family][0]
        or rules != PlanNormalizationRules()
    ):
        raise ValueError("Unsupported scalar canonicalization request")

    if engine is ScalarEngine.POSTGRES:
        if spec.family is TypeFamily.ENUM:
            # A user can define an explicit cast from their enum to text.
            return f"pg_catalog.enum_send(({expr}))"
        if spec.family is TypeFamily.UUID:
            value = f"pg_catalog.textin(pg_catalog.uuid_out(({expr})))"
        else:
            value = f"pg_catalog.encode(({expr}), 'hex'::pg_catalog.text)"
        return f"pg_catalog.convert_to({value}, 'UTF8'::pg_catalog.name)"

    if spec.family is TypeFamily.BINARY:
        value = f"system.main.lower(system.main.hex(({expr})))"
    else:
        value = f"cast(({expr}) as system.main.varchar)"
    return f"system.main.encode({value})"


def scalar_transport_sql(expr: str, engine: ScalarEngine, spec: TypeSpec) -> str:
    """Project exact original values for L2 with the reviewed driver loaders."""
    if not _supported_type(engine, spec):
        raise ValueError("Unsupported scalar transport type")
    if spec.family is TypeFamily.UUID:
        # Transport the 128 bits directly, without the L1 UUID formatter.
        if engine is ScalarEngine.POSTGRES:
            return f"pg_catalog.uuid_send(({expr}))"
        return f"cast(({expr}) as system.main.blob)"
    return f"({expr})"


def decode_scalar_transport(value: object, family: TypeFamily) -> UUID | bytes | str | None:
    """Decode a field from a validated native projection without coercion."""
    if family not in _FORMS:
        raise ValueError("Unsupported scalar transport type")
    if value is None:
        return None
    if family is TypeFamily.UUID and type(value) is bytes:
        if len(value) != 16:
            raise ValueError("Expected exactly 16 UUID bytes")
        return UUID(bytes=value)
    if family is TypeFamily.BINARY and type(value) is bytes:
        return value
    if family is TypeFamily.ENUM and type(value) is str:
        return value
    raise TypeError("Unexpected driver value for exact scalar transport")
