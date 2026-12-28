"""Isolated SQL projections and session evidence for native text and boolean."""

from __future__ import annotations

import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from whydiff.engine.planner import (
    CanonicalForm,
    Capability,
    CapabilityConfirmation,
    PlanError,
    PlanReason,
)
from whydiff.model import TextParams, TypeFamily, TypeSpec
from whydiff.normalize.rules import PlanNormalizationRules

_PG_UBUNTU_BUILD = (
    "PostgreSQL 16.16 (Ubuntu 16.16-0ubuntu0.24.04.1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, 64-bit"
)
_PG_DEBIAN_BUILD = (
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit"
)
_MAX_PG_CHARACTERS = 10_485_760
_PG_MAX_ALLOC_SIZE = (1 << 30) - 1
_BUILDS = {
    "postgres": frozenset({("160016", _PG_UBUNTU_BUILD), ("160016", _PG_DEBIAN_BUILD)}),
    "duckdb": frozenset({("v2.0.1", "8d78114e90")}),
}
_TRANSPORT_BUILDS = {"postgres": "psycopg 3.3.9/binary/180006", "duckdb": "duckdb 2.0.1"}


class TextBooleanEngine(StrEnum):
    POSTGRES = "postgres"
    DUCKDB = "duckdb"


class PhaseStatus(StrEnum):
    VERIFIED = "verified"
    NOT_VERIFIED = "not_verified"
    UNSUPPORTED = "unsupported"


class PhaseIssue(StrEnum):
    NATIVE_TYPE = "native_type"
    FORM_OR_RULES = "form_or_rules"
    BUILD = "build"
    SQL_PRIMITIVES = "sql_primitives"
    SERVER_ENCODING = "server_encoding"
    CLIENT_ENCODING = "client_encoding"
    SESSION_SETTINGS = "session_settings"
    SQL_VALUE_RANGE = "sql_value_range"
    TRANSPORT = "transport"
    TRANSPORT_VALUE_RANGE = "transport_value_range"
    UNICODE_LOWER = "unicode_lower"
    UNICODE_REFERENCE_VERSION = "unicode_reference_version"


@dataclass(frozen=True, slots=True)
class PhaseEvidence:
    status: PhaseStatus
    issue: PhaseIssue | None = None


@dataclass(frozen=True, slots=True)
class TextBooleanEvidence:
    l1: PhaseEvidence
    l2: PhaseEvidence
    confirmations: frozenset[CapabilityConfirmation] = frozenset()


@dataclass(frozen=True, slots=True)
class TextBooleanSession:
    """Observed settings and attestations for the current connection.

    Version strings alone cannot establish build provenance. SQL evidence
    also requires the role to resolve and execute the reviewed built-ins.
    Transport evidence attests the reviewed driver, loaders and projections.
    """

    engine: TextBooleanEngine
    version: str
    build: str
    server_encoding: str | None = None
    client_encoding: str | None = None
    transport_build: str | None = None
    reviewed_build: bool = False
    reviewed_sql_primitives: bool = False
    reviewed_transport: bool = False
    bytea_output: str | None = None


def text_boolean_session_sql(engine: TextBooleanEngine) -> str:
    if engine is TextBooleanEngine.POSTGRES:
        return (
            "select pg_catalog.current_setting('server_version_num'), pg_catalog.version(), "
            "pg_catalog.current_setting('server_encoding'), "
            "pg_catalog.current_setting('client_encoding'), "
            "pg_catalog.current_setting('bytea_output')"
        )
    return "pragma version"


def _supported_type(engine: TextBooleanEngine, spec: TypeSpec) -> bool:
    native = spec.native
    if spec.issue is not None or spec.domains or native.dialect != engine.value:
        return False
    if engine is TextBooleanEngine.DUCKDB:
        if native.identity is not None or native.typmod is not None:
            return False
        if spec.family is TypeFamily.BOOLEAN:
            return native.descriptor == "BOOLEAN" and spec.params is None
        # DuckDB's catalog reports CHAR and the other text aliases as VARCHAR.
        return (
            spec.family is TypeFamily.TEXT
            and native.descriptor == "VARCHAR"
            and spec.params == TextParams()
        )
    if spec.family is TypeFamily.BOOLEAN:
        return (
            native.identity == ("pg_catalog", "bool")
            and native.typmod == -1
            and spec.params is None
        )
    if spec.family is not TypeFamily.TEXT or not isinstance(spec.params, TextParams):
        return False
    if type(spec.params.fixed_width) is not bool or (
        spec.params.length is not None and type(spec.params.length) is not int
    ):
        return False
    if native.identity == ("pg_catalog", "text"):
        return native.typmod == -1 and spec.params == TextParams()
    if native.identity not in {("pg_catalog", "varchar"), ("pg_catalog", "bpchar")}:
        return False
    fixed_width = native.identity == ("pg_catalog", "bpchar")
    if native.typmod == -1:
        return spec.params == TextParams(fixed_width=fixed_width)
    if type(native.typmod) is not int:
        return False
    length = native.typmod - 4  # The catalog typmod includes the varlena header.
    return 1 <= length <= _MAX_PG_CHARACTERS and spec.params == TextParams(length, fixed_width)


def _supported_request(spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules) -> bool:
    if form is CanonicalForm.BOOLEAN:
        return spec.family is TypeFamily.BOOLEAN and rules == PlanNormalizationRules()
    return (
        form is CanonicalForm.UTF8_TEXT
        and spec.family is TypeFamily.TEXT
        and rules
        == PlanNormalizationRules(
            trim_strings=rules.trim_strings,
            case_insensitive=rules.case_insensitive,
            ascii_case_insensitive=rules.ascii_case_insensitive,
        )
    )


def _not_verified(issue: PhaseIssue) -> PhaseEvidence:
    return PhaseEvidence(PhaseStatus.NOT_VERIFIED, issue)


def _l1_evidence(
    session: TextBooleanSession, rules: PlanNormalizationRules, *, postgres_size_limit: bool
) -> PhaseEvidence:
    if not session.reviewed_sql_primitives:
        return _not_verified(PhaseIssue.SQL_PRIMITIVES)
    if rules.case_insensitive:
        return _not_verified(PhaseIssue.UNICODE_LOWER)
    if postgres_size_limit:
        # PostgreSQL 16's multibyte trim (including the bpchar cast) and
        # translate allocate multiples of input size.
        return _not_verified(PhaseIssue.SQL_VALUE_RANGE)
    return PhaseEvidence(PhaseStatus.VERIFIED)


def _l2_evidence(
    session: TextBooleanSession,
    rules: PlanNormalizationRules,
    *,
    postgres_text: bool,
    unbounded_postgres: bool,
) -> PhaseEvidence:
    if postgres_text and session.client_encoding != "UTF8":
        return _not_verified(PhaseIssue.CLIENT_ENCODING)
    if (
        not session.reviewed_transport
        or session.transport_build != _TRANSPORT_BUILDS[session.engine]
    ):
        return _not_verified(PhaseIssue.TRANSPORT)
    if unbounded_postgres:
        # A single DataRow has protocol and allocation overhead beyond the native field.
        return _not_verified(PhaseIssue.TRANSPORT_VALUE_RANGE)
    if rules.case_insensitive and (
        sys.implementation.name != "cpython" or unicodedata.unidata_version != "15.0.0"
    ):
        return _not_verified(PhaseIssue.UNICODE_REFERENCE_VERSION)
    return PhaseEvidence(PhaseStatus.VERIFIED)


def text_boolean_evidence(
    session: TextBooleanSession, spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules
) -> TextBooleanEvidence:
    """Confirm only complete requests with independent evidence for both phases."""
    if not _supported_type(session.engine, spec):
        issue = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.NATIVE_TYPE)
        return TextBooleanEvidence(issue, issue)
    if not _supported_request(spec, form, rules):
        issue = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.FORM_OR_RULES)
        return TextBooleanEvidence(issue, issue)
    if (
        not session.reviewed_build
        or (session.version, session.build) not in _BUILDS[session.engine]
    ):
        issue = _not_verified(PhaseIssue.BUILD)
        return TextBooleanEvidence(issue, issue)

    text_params = spec.params if isinstance(spec.params, TextParams) else None
    postgres_params = text_params if session.engine is TextBooleanEngine.POSTGRES else None
    postgres_text = postgres_params is not None
    if postgres_text and session.server_encoding != "UTF8":
        issue = _not_verified(PhaseIssue.SERVER_ENCODING)
        return TextBooleanEvidence(issue, issue)
    unbounded_postgres = postgres_params is not None and postgres_params.length is None
    strips_padding = text_params is not None and text_params.fixed_width
    postgres_size_limit = unbounded_postgres and (
        strips_padding or rules.trim_strings or rules.ascii_case_insensitive
    )
    l1 = _l1_evidence(session, rules, postgres_size_limit=postgres_size_limit)
    l2 = _l2_evidence(
        session, rules, postgres_text=postgres_text, unbounded_postgres=unbounded_postgres
    )
    if l1.status is not PhaseStatus.VERIFIED or l2.status is not PhaseStatus.VERIFIED:
        return TextBooleanEvidence(l1, l2)

    operations = {Capability.BOOLEAN if form is CanonicalForm.BOOLEAN else Capability.UTF8_TEXT}
    if strips_padding:
        operations.add(Capability.FIXED_WIDTH_PADDING)
    if rules.trim_strings:
        operations.add(Capability.ASCII_TRIM)
    if rules.ascii_case_insensitive:
        operations.add(Capability.ASCII_LOWER)
    return TextBooleanEvidence(
        l1,
        l2,
        frozenset(CapabilityConfirmation(operation, spec, form, rules) for operation in operations),
    )


def text_boolean_sql(
    expr: str,
    engine: TextBooleanEngine,
    spec: TypeSpec,
    form: CanonicalForm,
    rules: PlanNormalizationRules,
) -> str:
    """Compile one canonical field for a checked projection."""
    if not _supported_type(engine, spec) or not _supported_request(spec, form, rules):
        raise ValueError("Unsupported text or boolean canonicalization request")
    if rules.case_insensitive:
        raise ValueError("Unicode lowercase SQL has no verified shared implementation")

    postgres = engine is TextBooleanEngine.POSTGRES
    if form is CanonicalForm.BOOLEAN:
        # A simple CASE would resolve a potentially shadowed equality operator.
        value = f"(case when ({expr}) then '1' when not ({expr}) then '0' end)"
    else:
        # The PostgreSQL bpchar-to-text cast removes native trailing padding.
        value = f"({expr})::pg_catalog.text" if postgres else f"({expr})"
        if rules.trim_strings:
            trim = "pg_catalog.btrim" if postgres else "system.main.trim"
            value = f"{trim}({value}, ' ')"
        if rules.ascii_case_insensitive:
            translate = "pg_catalog.translate" if postgres else "system.main.translate"
            value = (
                f"{translate}({value}, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz')"
            )
    return f"pg_catalog.convert_to({value}, 'UTF8')" if postgres else f"system.main.encode({value})"


def text_boolean_transport_sql(expr: str, engine: TextBooleanEngine, spec: TypeSpec) -> str:
    """Project original native values, including PostgreSQL's stored padding."""
    if not _supported_type(engine, spec):
        raise ValueError("Unsupported text or boolean transport type")
    if engine is TextBooleanEngine.POSTGRES and isinstance(spec.params, TextParams):
        send = "bpcharsend" if spec.params.fixed_width else "textsend"
        return f"pg_catalog.{send}(({expr}))"
    return expr


def _postgres_data_row_size(
    specs: Sequence[TypeSpec], *, binary: bool, bytea_output: str | None, transport: bool
) -> int:
    # DataRow contains an Int16 column count and an Int32 length per field.
    size = 2 + 4 * len(specs)
    for spec in specs:
        params = spec.params
        if isinstance(params, TextParams) and params.length is not None:
            size += _postgres_bytea_size(4 * params.length, binary, bytea_output)
        elif spec.family is TypeFamily.BOOLEAN:
            size += 1 if transport else _postgres_bytea_size(1, binary, bytea_output)
        else:
            raise PlanError(PlanReason.CAPABILITY_UNAVAILABLE)
    return size


def _postgres_bytea_size(size: int, binary: bool, bytea_output: str | None) -> int:
    if binary:
        return size
    if bytea_output == "hex":
        return 2 + 2 * size  # The hex prefix precedes two digits per byte.
    if bytea_output == "escape":
        return 4 * size  # A non-printable byte may occupy a four-byte octal escape.
    raise PlanError(PlanReason.CAPABILITY_UNAVAILABLE)


def text_boolean_projection_sql(
    columns: Sequence[tuple[str, TypeSpec, CanonicalForm, PlanNormalizationRules]],
    session: TextBooleanSession,
    *,
    binary: bool = False,
    transport: bool = False,
) -> tuple[str, ...]:
    """Compile all fields of one result row using the execution cursor's format.

    The caller supplies the complete result projection. The cursor and observed
    bytea_output must match at execution time.
    """
    for _, spec, form, rules in columns:
        if not text_boolean_evidence(session, spec, form, rules).confirmations:
            raise PlanError(PlanReason.CAPABILITY_UNAVAILABLE)
    if session.engine is TextBooleanEngine.POSTGRES:
        size = _postgres_data_row_size(
            [spec for _, spec, _, _ in columns],
            binary=binary,
            bytea_output=session.bytea_output,
            transport=transport,
        )
        # StringInfo also needs one byte for its trailing NUL.
        if size >= _PG_MAX_ALLOC_SIZE:
            raise PlanError(PlanReason.PROJECTION_TOO_WIDE)
    if transport:
        return tuple(
            text_boolean_transport_sql(expr, session.engine, spec) for expr, spec, _, _ in columns
        )
    return tuple(
        text_boolean_sql(expr, session.engine, spec, form, rules)
        for expr, spec, form, rules in columns
    )


def decode_text_boolean_transport(
    value: object, engine: TextBooleanEngine, spec: TypeSpec
) -> str | bool | None:
    if not _supported_type(engine, spec):
        raise ValueError("Unsupported text or boolean transport type")
    if value is None:
        return None
    if spec.family is TypeFamily.BOOLEAN and type(value) is bool:
        return value
    if spec.family is TypeFamily.TEXT:
        if engine is TextBooleanEngine.POSTGRES and isinstance(value, bytes):
            return value.decode("utf-8", errors="strict")
        if engine is TextBooleanEngine.DUCKDB and isinstance(value, str):
            return value
    raise TypeError("Unexpected driver value for exact text or boolean transport")
