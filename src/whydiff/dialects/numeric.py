"""Isolated D3a SQL for native numeric values and session evidence."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from whydiff.dialects.duckdb_catalog import parse_type
from whydiff.engine.planner import CanonicalForm, Capability, CapabilityConfirmation
from whydiff.model import DecimalParams, FloatParams, IntegerParams, TypeFamily, TypeSpec
from whydiff.normalize.rules import PlanNormalizationRules

_PG_BUILD = (
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit"
)
_DUCK_SOURCE_ID = "8d78114e90"
_DECIMAL_LIMIT = 10**16 - 1
_MAX_FACTOR_SHIFT = 53
_MAX_MIDPOINT_SHIFT = 76
_MAX_FIVES = 23


class NumericEngine(StrEnum):
    POSTGRES = "postgres"
    DUCKDB = "duckdb"


class NumericSupport(StrEnum):
    VERIFIED = "verified"
    NOT_VERIFIED = "not_verified"
    UNSUPPORTED = "unsupported"


class NumericEvidenceIssue(StrEnum):
    FORM_OR_RULES = "form_or_rules"
    NATIVE_TYPE = "native_type"
    BUILD = "build"
    TRANSPORT = "transport"
    POSTGRES_CATALOG = "postgres_catalog"
    POSTGRES_FLOAT_OUTPUT = "postgres_float_output"
    DUCKDB_FORMATTER = "duckdb_formatter"


@dataclass(frozen=True, slots=True)
class NumericEvidence:
    support: NumericSupport
    issue: NumericEvidenceIssue | None
    confirmations: frozenset[CapabilityConfirmation] = frozenset()


@dataclass(frozen=True, slots=True)
class NumericSession:
    """Observed session settings and the provenance of the formatter build.

    Reported version metadata is insufficient to identify a build artifact.
    The caller attests the reviewed native build and, for DuckDB, its int128
    formatter path separately. Transport evidence refers to the driver,
    adapters and projections tested together on this connection.
    For PostgreSQL the caller also attests that SQL resolves to the built-in
    types, casts, operators and functions and that the execution role can use them.
    """

    engine: NumericEngine
    version: str
    build: str
    extra_float_digits: int | None = None
    reviewed_transport: bool = False
    reviewed_build: bool = False
    reviewed_duckdb_int128: bool = False
    reviewed_postgres_catalog: bool = False


def numeric_session_sql(engine: NumericEngine) -> str:
    if engine is NumericEngine.POSTGRES:
        return (
            "select pg_catalog.current_setting('server_version_num'), pg_catalog.version(), "
            "pg_catalog.current_setting('extra_float_digits')"
        )
    return "pragma version"


def numeric_transport_sql(expr: str, engine: NumericEngine, family: TypeFamily) -> str:
    """Project exact driver values independently of the L1 canonical text."""
    if family in (TypeFamily.INTEGER, TypeFamily.DECIMAL):
        return expr
    if family is not TypeFamily.FLOAT:
        raise ValueError("Unsupported numeric transport family")
    widened = f"({expr})::double precision"
    return f"float8send({widened})" if engine is NumericEngine.POSTGRES else widened


def decode_numeric_transport(
    value: object, engine: NumericEngine, family: TypeFamily
) -> int | Decimal | float | None:
    if family not in (TypeFamily.INTEGER, TypeFamily.DECIMAL, TypeFamily.FLOAT):
        raise ValueError("Unsupported numeric transport family")
    if value is None:
        return None
    if family is TypeFamily.INTEGER and type(value) is int:
        return value
    if family is TypeFamily.DECIMAL and isinstance(value, Decimal):
        return value
    if family is TypeFamily.FLOAT:
        if engine is NumericEngine.POSTGRES:
            if isinstance(value, bytes) and len(value) == 8:
                return float(struct.unpack(">d", value)[0])
        elif type(value) is float:
            return value
    raise TypeError("Unexpected driver value for exact numeric transport")


def _supported_type(engine: NumericEngine, spec: TypeSpec) -> bool:
    if (
        spec.family not in (TypeFamily.INTEGER, TypeFamily.DECIMAL, TypeFamily.FLOAT)
        or spec.issue is not None
        or spec.domains
        or spec.native.dialect != engine.value
    ):
        return False
    if engine is NumericEngine.DUCKDB:
        descriptor = spec.native.descriptor
        base = descriptor.partition("(")[0].strip().upper()
        return base in {
            "SMALLINT",
            "INTEGER",
            "INT",
            "BIGINT",
            "DECIMAL",
            "NUMERIC",
            "REAL",
            "FLOAT",
            "DOUBLE",
            "DOUBLE PRECISION",
        } and spec == parse_type(descriptor)
    ident = spec.native.identity
    typmod = spec.native.typmod
    if ident is None or ident[0] != "pg_catalog" or typmod is None:
        return False
    name = ident[1]
    if spec.family is TypeFamily.INTEGER:
        return (
            typmod == -1
            and spec.params
            == {
                "int2": IntegerParams(16),
                "int4": IntegerParams(32),
                "int8": IntegerParams(64),
            }.get(name)
            and spec.params is not None
        )
    if spec.family is TypeFamily.FLOAT:
        return (
            typmod == -1
            and spec.params
            == {
                "float4": FloatParams(24),
                "float8": FloatParams(53),
            }.get(name)
            and spec.params is not None
        )
    if name != "numeric" or spec.family is not TypeFamily.DECIMAL:
        return False
    if typmod == -1:
        return spec.params == DecimalParams()
    if typmod < 4:
        return False
    precision, encoded_scale = divmod(typmod - 4, 1 << 16)
    scale = ((encoded_scale & 0x7FF) ^ 0x400) - 0x400
    return (
        1 <= precision <= 1000
        and -1000 <= scale <= 1000
        and encoded_scale < 2048
        and spec.params == DecimalParams(precision, scale)
    )


def _form_supported(form: CanonicalForm, rules: PlanNormalizationRules) -> bool:
    if form is CanonicalForm.EXACT_DECIMAL:
        return rules == PlanNormalizationRules(decimal_scale=rules.decimal_scale)
    if form is CanonicalForm.FLOAT64_BITS:
        return rules == PlanNormalizationRules()
    return (
        form is CanonicalForm.FLOAT64_ROUNDED
        and rules.float_digits is not None
        and rules == PlanNormalizationRules(float_digits=rules.float_digits)
    )


def numeric_evidence(
    session: NumericSession, spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules
) -> NumericEvidence:
    """Return evidence only for a reviewed native type, operation and runtime."""
    if not _supported_type(session.engine, spec):
        return NumericEvidence(NumericSupport.UNSUPPORTED, NumericEvidenceIssue.NATIVE_TYPE)
    if not _form_supported(form, rules) or (
        (form is CanonicalForm.EXACT_DECIMAL) != (spec.family is not TypeFamily.FLOAT)
    ):
        return NumericEvidence(NumericSupport.UNSUPPORTED, NumericEvidenceIssue.FORM_OR_RULES)
    expected_build = (
        ("160016", _PG_BUILD)
        if session.engine is NumericEngine.POSTGRES
        else ("v2.0.1", _DUCK_SOURCE_ID)
    )
    if not session.reviewed_build or (session.version, session.build) != expected_build:
        return NumericEvidence(NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.BUILD)
    if not session.reviewed_transport:
        return NumericEvidence(NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.TRANSPORT)
    if session.engine is NumericEngine.POSTGRES and not session.reviewed_postgres_catalog:
        return NumericEvidence(NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.POSTGRES_CATALOG)
    normalized_float = form is CanonicalForm.FLOAT64_ROUNDED
    if (
        normalized_float
        and session.engine is NumericEngine.POSTGRES
        and session.extra_float_digits not in (1, 2, 3)
    ):
        return NumericEvidence(
            NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.POSTGRES_FLOAT_OUTPUT
        )
    if (
        normalized_float
        and session.engine is NumericEngine.DUCKDB
        and not session.reviewed_duckdb_int128
    ):
        return NumericEvidence(NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.DUCKDB_FORMATTER)

    if spec.family is TypeFamily.FLOAT:
        operations = {Capability.EXACT_FLOAT64}
        if spec.params == FloatParams(24):
            operations.add(Capability.WIDEN_FLOAT32)
        if normalized_float:
            operations.add(Capability.FLOAT_ROUNDING)
    else:
        operations = {
            Capability.EXACT_INTEGER
            if spec.family is TypeFamily.INTEGER
            else Capability.EXACT_DECIMAL
        }
        if rules.decimal_scale is not None:
            operations.add(Capability.DECIMAL_ROUNDING)
    return NumericEvidence(
        NumericSupport.VERIFIED,
        None,
        frozenset(CapabilityConfirmation(operation, spec, form, rules) for operation in operations),
    )


def _decimal_sql(expr: str, scale: int | None, engine: NumericEngine) -> str:
    native = f"(values (({expr})::text)) as native(t)"
    if engine is NumericEngine.DUCKDB:
        # DuckDB can omit the whole-part zero for DECIMAL(p,p).
        native = f"""(
          select case when ascii(left(raw, 1)) = 46 then '0' || raw
                      when ascii(left(raw, 1)) = 45 and ascii(substr(raw, 2, 1)) = 46
                        then '-0' || substr(raw, 2)
                      else raw end as t
          from (values (({expr})::text)) as native_text(raw)
        ) as native"""
    if scale is None:
        return f"""(select case when position('.' in t) > 0 then rtrim(rtrim(t, '0'), '.')
                    else t end from {native})"""
    # Rounding in the native numeric type can overflow even when the token is
    # representable. Work on its exact decimal digits instead.
    return f"""(
      select case when t is null or t in ('NaN', 'Infinity', '-Infinity') then t
        when magnitude = '0' then '0'
        else (case when left(t, 1) = '-' then '-' else '' end) || magnitude end
      from (
        select *,
          case when rtrim(frac, '0') = '' then whole
               else whole || '.' || rtrim(frac, '0') end as magnitude
        from (
          select *,
            case when rounded is null then original_whole
                 else left(rounded, length(rounded) - {scale}) end as whole,
            case when rounded is null then original_frac
                 else right(rounded, {scale}) end as frac
          from (
            select *, case when length(original_frac) > {scale} then
              case when ascii(nullif(substr(original_frac, {scale + 1}, 1), '')) >= 53 then
                (case when stem = '' then '1' else
                   left(stem, length(stem) - 1) || (ascii(right(stem, 1)) - 47)::text end)
                || repeat('0', (length(units) - length(stem))::int)
                else units end
              end as rounded
            from (
              select *, rtrim(units, '9') as stem from (
                select *, original_whole || left(original_frac, {scale}) as units from (
                  select t, split_part(ltrim(t, '-'), '.', 1) as original_whole,
                    split_part(t, '.', 2) as original_frac
                  from {native}
                ) decimal_parts
              ) kept
            ) carry_parts
          ) increments
        ) reconstructed
      ) magnitudes
    )"""


def _bits_sql(value: str, engine: NumericEngine) -> str:
    if engine is NumericEngine.POSTGRES:
        return f"encode(float8send({value}), 'hex')"
    return f"printf('%016x', ({value}::bit)::ubigint)"


def float_shortest_sql(value: str, engine: NumericEngine) -> str:
    """Render shortest-roundtrip text for an already widened DOUBLE expression."""
    native = f"({value})::text"
    postgres = engine is NumericEngine.POSTGRES
    bits = (
        f"(('x'||{_bits_sql(f'abs({value})', engine)})::bit(64)::bigint)"
        if postgres
        else f"try_cast(abs({value})::bit::ubigint as bigint)"
    )
    division = "/" if postgres else "//"
    powers = ", ".join(str(5**i) for i in range(_MAX_FIVES + 1))
    divisor = (
        f"(array[{powers}]::bigint[])[q + 1]"
        if postgres
        else f"list_extract([{powers}]::bigint[], q + 1)"
    )
    valuation = " ".join(
        f"when mod(odd, {5**i}::bigint) <> 0 then {i - 1}" for i in range(2, _MAX_FIVES + 1)
    )
    barrier = "offset 0" if postgres else ""
    # No per-row midpoint subquery is evaluated on PostgreSQL's common path.
    return f"""case when abs({value}) >= {(1 << 54)}::double precision
                 and abs({value}) < {(1 << 130)}::double precision then (
      select case when coefficient is not null and length(coefficient::text) <
          length(rtrim(ltrim(replace(split_part({native}, 'e', 1), '.', ''), '-0'), '0'))
        then (case when {value} < 0 then '-' else '' end) || coefficient::text || 'e' || q::text
        else {native} end
      from (
        select q, case when residual <= {_DECIMAL_LIMIT}::bigint {division} factor
          then residual * factor end as coefficient
        from (
          select q, odd {division} {divisor} as residual,
            case when q > 0 and k - q between 0 and {_MAX_FACTOR_SHIFT}
              then 1::bigint << (k - q)::int end as factor
          from (
            select *, case when odd is not null then
              least(k, case {valuation} else {_MAX_FIVES} end) end as q
            from (
              select k, case when (b & 1) = 0 and k between 1 and {_MAX_MIDPOINT_SHIFT} then
                case when mod(2 * m + 1, 5) = 0 then 2 * m + 1
                     when m <> 4503599627370496 and mod(2 * m - 1, 5) = 0
                       then 2 * m - 1 end end as odd
              from (
                select b, ((b >> 52)::int - 1076) as k,
                  ((b & 4503599627370495::bigint) | 4503599627370496::bigint) as m
                from (select {bits} as b) encoded {barrier}
              ) unpacked {barrier}
            ) midpoint {barrier}
          ) decimal_shift {barrier}
        ) factors {barrier}
      ) bounded {barrier}
    ) else {native} end"""


def _rounded_float_sql(value: str, digits: int, engine: NumericEngine) -> str:
    corrected = float_shortest_sql(value, engine)
    barrier = "offset 0" if engine is NumericEngine.POSTGRES else ""
    return f"""(
      select (case when {value} < 0 then '-' else '' end) || rtrim(head, '0') || 'e'
        || (scale + length(raw) - least(length(coeff), {digits})
            + length(head) - length(rtrim(head, '0')))::text
      from (
        select *, (nullif(left(coeff, {digits}), '')::bigint
          + case when ascii(nullif(substr(coeff, {digits + 1}, 1), '')) >= 53
            then 1 else 0 end)::text as head
        from (
          select *, rtrim(raw, '0') as coeff from (
            select ltrim(replace(mantissa, '.', ''), '-0') as raw,
              exponent - length(split_part(mantissa, '.', 2)) as scale
            from (
              select split_part(shortest, 'e', 1) as mantissa,
                coalesce(nullif(split_part(shortest, 'e', 2), '')::int, 0) as exponent
              from (select case when {value} <> 0 and {value} > '-Infinity'::double precision
                      and {value} < 'Infinity'::double precision then {corrected} end
                    as shortest {barrier}) rendered
            ) parsed
          ) parts
        ) coefficient
      ) rounded
    )"""


def numeric_sql(
    expr: str, engine: NumericEngine, form: CanonicalForm, rules: PlanNormalizationRules
) -> str:
    """Compile internal SQL after the caller has checked plan confirmations."""
    if not _form_supported(form, rules):
        raise ValueError("Unsupported numeric canonicalization request")
    if form is CanonicalForm.EXACT_DECIMAL:
        return _decimal_sql(expr, rules.decimal_scale, engine)
    value = f"({expr})::double precision"
    finite = (
        _bits_sql("x", engine)
        if rules.float_digits is None
        else _rounded_float_sql("x", rules.float_digits, engine)
    )
    return f"""(select case
      when x is null then null when x = 0 then '0'
      when x = 'NaN'::double precision then 'NaN'
      when x = 'Infinity'::double precision then 'Infinity'
      when x = '-Infinity'::double precision then '-Infinity'
      else {finite} end from (values ({value})) as native_double(x))"""
