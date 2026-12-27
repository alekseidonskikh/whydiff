"""Isolated SQL for native numeric values and session evidence."""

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
    DUCKDB_CATALOG = "duckdb_catalog"
    DUCKDB_SETTINGS = "duckdb_settings"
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
    Catalog evidence attests the built-in objects and casts that are available
    to the execution role on this connection.
    """

    engine: NumericEngine
    version: str
    build: str
    extra_float_digits: int | None = None
    reviewed_transport: bool = False
    reviewed_build: bool = False
    reviewed_duckdb_int128: bool = False
    reviewed_postgres_catalog: bool = False
    reviewed_duckdb_catalog: bool = False
    duckdb_default_collation: str | None = None
    duckdb_old_implicit_casting: bool | None = None


def numeric_session_sql(engine: NumericEngine) -> str:
    if engine is NumericEngine.POSTGRES:
        return (
            "select pg_catalog.current_setting('server_version_num'), pg_catalog.version(), "
            "pg_catalog.current_setting('extra_float_digits')"
        )
    return (
        "select library_version, source_id, system.main.current_setting('default_collation'), "
        "system.main.current_setting('old_implicit_casting') from system.main.pragma_version()"
    )


def numeric_transport_sql(expr: str, engine: NumericEngine, family: TypeFamily) -> str:
    """Project exact driver values independently of the L1 canonical text."""
    if family in (TypeFamily.INTEGER, TypeFamily.DECIMAL):
        return expr
    if family is not TypeFamily.FLOAT:
        raise ValueError("Unsupported numeric transport family")
    sql = _NumericSql(engine)
    widened = sql.cast(expr, "float8", "double")
    return sql.call("float8send", widened) if sql.postgres else widened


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
    if session.engine is NumericEngine.POSTGRES:
        if not session.reviewed_postgres_catalog:
            return NumericEvidence(
                NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.POSTGRES_CATALOG
            )
    else:
        if not session.reviewed_duckdb_catalog:
            return NumericEvidence(NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.DUCKDB_CATALOG)
        if (
            session.duckdb_default_collation != ""
            or session.duckdb_old_implicit_casting is not False
        ):
            return NumericEvidence(
                NumericSupport.NOT_VERIFIED, NumericEvidenceIssue.DUCKDB_SETTINGS
            )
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


@dataclass(frozen=True, slots=True)
class _NumericSql:
    """Render fixed primitives with explicitly scoped names and operand grouping."""

    engine: NumericEngine

    @property
    def postgres(self) -> bool:
        return self.engine is NumericEngine.POSTGRES

    @property
    def schema(self) -> str:
        return "pg_catalog" if self.postgres else "system.main"

    def call(self, name: str, *args: str) -> str:
        return f"{self.schema}.{name}({', '.join(args)})"

    def cast(self, value: str, pg_type: str, duck_type: str | None = None) -> str:
        name = pg_type if self.postgres or duck_type is None else duck_type
        return f"(({value})::{self.schema}.{name})"

    def text(self, value: str) -> str:
        cast = self.cast(value, "text", "varchar")
        return f'({cast} collate pg_catalog."C")' if self.postgres else cast

    def op(self, left: str, operator: str, right: str) -> str:
        if self.postgres:
            # OPERATOR(...) has generic precedence, even for arithmetic.
            return f"(({left}) operator(pg_catalog.{operator}) ({right}))"
        name = "!=" if operator == "<>" else operator
        return self.call(f'"{name}"', f"({left})", f"({right})")

    def concat(self, first: str, *rest: str) -> str:
        for value in rest:
            first = self.op(first, "||", value)
        return first

    def least(self, *args: str) -> str:
        # PostgreSQL parses LEAST directly. DuckDB binds it as a scalar function.
        return f"least({', '.join(args)})" if self.postgres else self.call("least", *args)

    def split_part(self, value: str, separator: str, index: str) -> str:
        if self.postgres:
            return self.call("split_part", value, separator, index)
        # DuckDB's default macro binds its split and subscript in the caller's catalog.
        parts = self.call("string_split", value, separator)
        part = self.call("list_extract", parts, index)
        missing = " or ".join(f"({operand}) is null" for operand in (value, separator, index))
        return f"(case when {missing} then null else coalesce({part}, '') end)"


_EMPTY = "''"


def _decimal_sql(expr: str, scale: int | None, sql: _NumericSql) -> str:
    call, op = sql.call, sql.op
    native_text = sql.text(expr)
    native = f"(values ({native_text})) as native(t)"
    if not sql.postgres:
        # DuckDB can omit the whole-part zero for DECIMAL(p,p).
        head = call("ascii", call("left", "raw", "1"))
        tail = call("substr", "raw", "2")
        next_byte = call("ascii", call("left", tail, "1"))
        native = f"""(
          select case when {op(head, "=", "46")} then {sql.concat("'0'", "raw")}
                      when {op(head, "=", "45")} and {op(next_byte, "=", "46")}
                        then {sql.concat("'-0'", tail)}
                      else raw end as t
          from (values ({native_text})) as native_text(raw)
        ) as native"""
    if scale is None:
        fraction = op(call("strpos", "t", "'.'"), ">", "0")
        trimmed = call("rtrim", call("rtrim", "t", "'0'"), "'.'")
        return f"(select case when {fraction} then {trimmed} else t end from {native})"

    # Rounding in the native numeric type can overflow even when the token is
    # representable. Work on its exact decimal digits instead.
    special = " or ".join(op("t", "=", f"'{token}'") for token in ("NaN", "Infinity", "-Infinity"))
    negative = op(call("left", "t", "1"), "=", "'-'")
    sign = f"(case when {negative} then '-' else '' end)"
    trimmed = call("rtrim", "frac", "'0'")
    whole_length = op(call("length", "rounded"), "-", str(scale))
    fractional = call("substr", "original_frac", str(scale + 1), "1")
    increment = op(call("ascii", fractional), ">=", "53")
    stem_length = op(call("length", "stem"), "-", "1")
    stem_digit = sql.text(op(call("ascii", call("right", "stem", "1")), "-", "47"))
    carried = f"""(case when {op("stem", "=", _EMPTY)} then '1' else
                   {sql.concat(call("left", "stem", stem_length), stem_digit)} end)"""
    zeros = sql.cast(op(call("length", "units"), "-", call("length", "stem")), "int4", "integer")
    strip_sign = call("ltrim", "t", "'-'")
    return f"""(
      select case when t is null or {special} then t
        when {op("magnitude", "=", "'0'")} then '0'
        else {sql.concat(sign, "magnitude")} end
      from (
        select *,
          case when {op(trimmed, "=", _EMPTY)} then whole
               else {sql.concat("whole", "'.'", trimmed)} end as magnitude
        from (
          select *,
            case when rounded is null then original_whole
                 else {call("left", "rounded", whole_length)} end as whole,
            case when rounded is null then original_frac
                 else {call("right", "rounded", str(scale))} end as frac
          from (
            select *, case when {op(call("length", "original_frac"), ">", str(scale))} then
              case when {increment} then
                {sql.concat(carried, call("repeat", "'0'", zeros))}
                else units end
              end as rounded
            from (
              select *, {call("rtrim", "units", "'9'")} as stem from (
                select *, {sql.concat("original_whole", call("left", "original_frac", str(scale)))}
                    as units from (
                  select t, {sql.split_part(strip_sign, "'.'", "1")} as original_whole,
                    {sql.split_part("t", "'.'", "2")} as original_frac
                  from {native}
                ) decimal_parts
              ) kept
            ) carry_parts
          ) increments
        ) reconstructed
      ) magnitudes
    )"""


def _bits_sql(value: str, sql: _NumericSql) -> str:
    if sql.postgres:
        return sql.call("encode", sql.call("float8send", value), "'hex'")
    return sql.call("printf", "'%016x'", sql.cast(sql.cast(value, "bit"), "ubigint"))


def float_shortest_sql(value: str, engine: NumericEngine) -> str:
    """Render shortest-roundtrip text for an already widened DOUBLE expression."""
    sql = _NumericSql(engine)
    call, op = sql.call, sql.op
    native = sql.text(value)
    magnitude = call("abs", value)
    if sql.postgres:
        hex_bits = sql.concat("'x'", _bits_sql(magnitude, sql))
        bits = sql.cast(sql.cast(hex_bits, "bit(64)"), "int8")
    else:
        raw_bits = sql.cast(sql.cast(magnitude, "bit"), "ubigint")
        bits = f"try_cast({raw_bits} as system.main.bigint)"

    division = "/" if sql.postgres else "//"
    powers = tuple(str(5**i) for i in range(_MAX_FIVES + 1))
    pg_array = "array[" + ", ".join(powers) + "]"
    index = op("q", "+", "1")
    divisor = (
        f"{sql.cast(pg_array, 'int8[]')}[{index}]"
        if sql.postgres
        else call(
            "list_extract", sql.cast(call("list_value", *powers), "int8[]", "bigint[]"), index
        )
    )
    valuation = " ".join(
        f"when {op(call('mod', 'odd', sql.cast(str(5**i), 'int8', 'bigint')), '<>', '0')}"
        f" then {i - 1}"
        for i in range(2, _MAX_FIVES + 1)
    )
    barrier = "offset 0" if sql.postgres else ""
    minimum = sql.cast(str(1 << 54), "float8", "double")
    maximum = sql.cast(str(1 << 130), "float8", "double")
    mantissa = sql.split_part(native, "'e'", "1")
    digits = call("replace", mantissa, "'.'", _EMPTY)
    trimmed = call("rtrim", call("ltrim", digits, "'-0'"), "'0'")
    coefficient = sql.text("coefficient")
    negative = op(value, "<", "0")
    sign = f"(case when {negative} then '-' else '' end)"
    limit = sql.cast(str(_DECIMAL_LIMIT), "int8", "bigint")
    shift = op("k", "-", "q")
    shift_amount = sql.cast(shift, "int4", "integer")
    twice = op("2", "*", "m")
    above, below = op(twice, "+", "1"), op(twice, "-", "1")
    exponent = sql.cast(op("b", ">>", "52"), "int4", "integer")
    significand = op("b", "&", sql.cast("4503599627370495", "int8", "bigint"))
    leading_bit = sql.cast("4503599627370496", "int8", "bigint")
    # No per-row midpoint subquery is evaluated on PostgreSQL's common path.
    return f"""case when {op(magnitude, ">=", minimum)}
                 and {op(magnitude, "<", maximum)} then (
      select case when coefficient is not null and
          {op(call("length", coefficient), "<", call("length", trimmed))}
        then {sql.concat(sign, coefficient, "'e'", sql.text("q"))}
        else {native} end
      from (
        select q, case when {op("residual", "<=", op(limit, division, "factor"))}
          then {op("residual", "*", "factor")} end as coefficient
        from (
          select q, {op("odd", division, divisor)} as residual,
            case when {op("q", ">", "0")} and {op(shift, ">=", "0")}
                and {op(shift, "<=", str(_MAX_FACTOR_SHIFT))}
              then {op(sql.cast("1", "int8", "bigint"), "<<", shift_amount)} end as factor
          from (
            select *, case when odd is not null then
              {sql.least("k", f"case {valuation} else {_MAX_FIVES} end")} end as q
            from (
              select k, case when {op(op("b", "&", "1"), "=", "0")}
                and {op("k", ">=", "1")} and {op("k", "<=", str(_MAX_MIDPOINT_SHIFT))} then
                case when {op(call("mod", above, "5"), "=", "0")} then {above}
                     when {op("m", "<>", "4503599627370496")}
                       and {op(call("mod", below, "5"), "=", "0")} then {below} end end as odd
              from (
                select b, {op(exponent, "-", "1076")} as k,
                  {op(significand, "|", leading_bit)} as m
                from (select {bits} as b) encoded {barrier}
              ) unpacked {barrier}
            ) midpoint {barrier}
          ) decimal_shift {barrier}
        ) factors {barrier}
      ) bounded {barrier}
    ) else {native} end"""


def _rounded_float_sql(value: str, digits: int, sql: _NumericSql) -> str:
    call, op = sql.call, sql.op
    corrected = float_shortest_sql(value, sql.engine)
    barrier = "offset 0" if sql.postgres else ""
    negative = op(value, "<", "0")
    sign = f"(case when {negative} then '-' else '' end)"
    trimmed_head = call("rtrim", "head", "'0'")
    scale = op("scale", "+", call("length", "raw"))
    scale = op(scale, "-", sql.least(call("length", "coeff"), str(digits)))
    scale = op(op(scale, "+", call("length", "head")), "-", call("length", trimmed_head))
    # A finite nonzero shortest value always has a nonzero coefficient digit.
    head = sql.cast(call("left", "coeff", str(digits)), "int8", "bigint")
    next_digit = call("substr", "coeff", str(digits + 1), "1")
    # ascii('') is zero on both engines, so a missing next digit cannot carry.
    increment = op(call("ascii", next_digit), ">=", "53")
    places = call("length", sql.split_part("mantissa", "'.'", "2"))
    has_exponent = op(call("strpos", "shortest", "'e'"), ">", "0")
    exponent = sql.cast(sql.split_part("shortest", "'e'", "2"), "int4", "integer")
    upper = sql.cast("'Infinity'", "float8", "double")
    lower = sql.cast("'-Infinity'", "float8", "double")
    return f"""(
      select {sql.concat(sign, trimmed_head, "'e'", sql.text(scale))}
      from (
        select *, {sql.text(op(head, "+", f"case when {increment} then 1 else 0 end"))} as head
        from (
          select *, {call("rtrim", "raw", "'0'")} as coeff from (
            select {call("ltrim", call("replace", "mantissa", "'.'", _EMPTY), "'-0'")} as raw,
              {op("exponent", "-", places)} as scale
            from (
              select {sql.split_part("shortest", "'e'", "1")} as mantissa,
                case when {has_exponent} then {exponent} else 0 end as exponent
              from (select case when {op(value, "<>", "0")} and {op(value, ">", lower)}
                      and {op(value, "<", upper)} then {corrected} end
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
    sql = _NumericSql(engine)
    if form is CanonicalForm.EXACT_DECIMAL:
        return _decimal_sql(expr, rules.decimal_scale, sql)
    value = sql.cast(expr, "float8", "double")
    finite = (
        _bits_sql("x", sql)
        if rules.float_digits is None
        else _rounded_float_sql("x", rules.float_digits, sql)
    )
    special = " ".join(
        f"when {sql.op('x', '=', sql.cast(repr(token), 'float8', 'double'))} then '{token}'"
        for token in ("NaN", "Infinity", "-Infinity")
    )
    return f"""(select case
      when x is null then null when {sql.op("x", "=", "0")} then '0'
      {special}
      else {finite} end from (values ({value})) as native_double(x))"""
