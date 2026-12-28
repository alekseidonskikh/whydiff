"""Isolated temporal projections and evidence for the reviewed native types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from whydiff.dialects.text_boolean import PhaseEvidence, PhaseIssue, PhaseStatus
from whydiff.engine.planner import CanonicalForm, Capability, CapabilityConfirmation
from whydiff.model import TemporalParams, TypeFamily, TypeSpec
from whydiff.normalize.reference_v2.temporal import TemporalInfinity, TemporalValue
from whydiff.normalize.rules import PlanNormalizationRules


class TemporalEngine(StrEnum):
    POSTGRES = "postgres"
    DUCKDB = "duckdb"


_FORMS = {
    TypeFamily.DATE: (CanonicalForm.DATE, Capability.EXTENDED_DATE),
    TypeFamily.TIMESTAMP: (CanonicalForm.TIMESTAMP, Capability.EXTENDED_TIMESTAMP),
    TypeFamily.TIMESTAMPTZ: (CanonicalForm.UTC_INSTANT, Capability.UTC_INSTANT),
}
_PG_TYPES = {
    TypeFamily.DATE: ("date", ""),
    TypeFamily.TIMESTAMP: ("timestamp", " without time zone"),
    TypeFamily.TIMESTAMPTZ: ("timestamptz", " with time zone"),
}
_DUCK_TYPES = {
    "DATE": (TypeFamily.DATE, None),
    "TIMESTAMP": (TypeFamily.TIMESTAMP, 6),
    "TIMESTAMP_NS": (TypeFamily.TIMESTAMP, 9),
    "TIMESTAMP WITH TIME ZONE": (TypeFamily.TIMESTAMPTZ, 6),
    "TIMESTAMP_S": (TypeFamily.TIMESTAMP, 0),
    "TIMESTAMP_MS": (TypeFamily.TIMESTAMP, 3),
}
_DUCK_EPOCH = {
    "DATE": "epoch_ms",
    "TIMESTAMP": "epoch_us",
    "TIMESTAMP_NS": "epoch_ns",
    "TIMESTAMP WITH TIME ZONE": "epoch_us",
}
_PG_BUILD = (
    "PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu, "
    "compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit"
)
_BUILDS = {
    TemporalEngine.POSTGRES: ("160016", _PG_BUILD),
    TemporalEngine.DUCKDB: ("v2.0.1", "8d78114e90"),
}
_TRANSPORT_BUILDS = {
    TemporalEngine.POSTGRES: "psycopg 3.3.9/binary/180006",
    TemporalEngine.DUCKDB: "duckdb 2.0.1",
}
_PG_DAY_RANGE = (-2_451_545, 2_145_031_948)
# PostgreSQL checks the exclusive upper bound before applying typmod rounding.
_PG_STORED_TICK_RANGE = (-211_813_488_000_000_000, 9_223_371_331_200_000_000)


@dataclass(frozen=True, slots=True)
class TemporalSession:
    """Observed settings and per-request attestations for the current connection.

    Primitive review covers the native catalog, casts and operators used by
    each projection. Transport review also covers the actual cursor and loaders.
    """

    engine: TemporalEngine
    version: str
    build: str
    server_encoding: str | None = None
    client_encoding: str | None = None
    old_implicit_casting: bool | None = None
    icu_loaded: bool | None = None
    transport_build: str | None = None
    reviewed_build: bool = False
    reviewed_l1_primitives: bool = False
    reviewed_l2_primitives: bool = False
    reviewed_transport: bool = False


@dataclass(frozen=True, slots=True)
class TemporalEvidence:
    l1: PhaseEvidence
    l2: PhaseEvidence
    confirmations: frozenset[CapabilityConfirmation] = frozenset()


def temporal_session_sql(engine: TemporalEngine) -> str:
    if engine is TemporalEngine.POSTGRES:
        return (
            "select pg_catalog.current_setting('server_version_num'::pg_catalog.text), "
            "pg_catalog.version(), "
            "pg_catalog.current_setting('server_encoding'::pg_catalog.text), "
            "pg_catalog.current_setting('client_encoding'::pg_catalog.text)"
        )
    return (
        "select library_version, source_id, "
        "system.main.current_setting('old_implicit_casting'::system.main.varchar), "
        "(select loaded from system.main.duckdb_extensions() "
        "where extension_name = 'icu'::system.main.varchar) "
        "from system.main.pragma_version()"
    )


def _matches_params(spec: TypeSpec, digits: int | None) -> bool:
    if digits is None:
        return spec.params is None
    params = spec.params
    return (
        isinstance(params, TemporalParams)
        and type(params.fractional_digits) is int
        and params.fractional_digits == digits
    )


def _known_type(engine: TemporalEngine, spec: TypeSpec) -> bool:
    native = spec.native
    if (
        spec.family not in _FORMS
        or spec.issue is not None
        or spec.domains
        or native.dialect != engine.value
    ):
        return False

    if engine is TemporalEngine.DUCKDB:
        expected = _DUCK_TYPES.get(native.descriptor)
        return (
            expected is not None
            and expected[0] is spec.family
            and native.identity is None
            and native.typmod is None
            and _matches_params(spec, expected[1])
        )

    name, suffix = _PG_TYPES[spec.family]
    typmod = native.typmod
    if native.identity != ("pg_catalog", name) or type(typmod) is not int:
        return False
    if spec.family is TypeFamily.DATE:
        return typmod == -1 and native.descriptor == "date" and spec.params is None
    precision = f"({typmod})" if typmod >= 0 else ""
    return (
        -1 <= typmod <= 6
        and native.descriptor == f"timestamp{precision}{suffix}"
        and _matches_params(spec, 6 if typmod == -1 else typmod)
    )


def _has_full_range(engine: TemporalEngine, spec: TypeSpec) -> bool:
    return engine is TemporalEngine.POSTGRES or spec.native.descriptor in _DUCK_EPOCH


def _supported_rules(spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules) -> bool:
    if form is not _FORMS[spec.family][0]:
        return False
    p = rules.timestamp_precision
    if p is not None and (type(p) is not int or not 0 <= p <= 9 or form is CanonicalForm.DATE):
        return False
    return rules == PlanNormalizationRules(timestamp_precision=p)


def _phase_issue(session: TemporalSession, *, transport: bool) -> PhaseIssue | None:
    reviewed = session.reviewed_l2_primitives if transport else session.reviewed_l1_primitives
    if not reviewed:
        return PhaseIssue.SQL_PRIMITIVES
    if session.engine is TemporalEngine.POSTGRES:
        if session.server_encoding != "UTF8":
            return PhaseIssue.SERVER_ENCODING
        if transport and session.client_encoding not in {"UTF8", "LATIN1"}:
            return PhaseIssue.CLIENT_ENCODING
    elif session.old_implicit_casting is not False or type(session.icu_loaded) is not bool:
        return PhaseIssue.SESSION_SETTINGS
    elif transport and not session.icu_loaded:
        # The core-only SQL probe does not exercise the Python cursor.
        return PhaseIssue.TRANSPORT
    if transport and (
        not session.reviewed_transport
        or session.transport_build != _TRANSPORT_BUILDS[session.engine]
    ):
        return PhaseIssue.TRANSPORT
    return None


def _phase_evidence(issue: PhaseIssue | None) -> PhaseEvidence:
    if issue is None:
        return PhaseEvidence(PhaseStatus.VERIFIED)
    return PhaseEvidence(PhaseStatus.NOT_VERIFIED, issue)


def temporal_evidence(
    session: TemporalSession, spec: TypeSpec, form: CanonicalForm, rules: PlanNormalizationRules
) -> TemporalEvidence:
    """Confirm an exact TypeSpec, form and effective rules only with both phases reviewed."""
    if not _known_type(session.engine, spec):
        issue = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.NATIVE_TYPE)
        return TemporalEvidence(issue, issue)
    if not _supported_rules(spec, form, rules):
        issue = PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.FORM_OR_RULES)
        return TemporalEvidence(issue, issue)
    if not _has_full_range(session.engine, spec):
        return TemporalEvidence(
            PhaseEvidence(PhaseStatus.UNSUPPORTED, PhaseIssue.SQL_VALUE_RANGE),
            _phase_evidence(PhaseIssue.TRANSPORT_VALUE_RANGE),
        )
    if not session.reviewed_build or (session.version, session.build) != _BUILDS[session.engine]:
        issue = _phase_evidence(PhaseIssue.BUILD)
        return TemporalEvidence(issue, issue)

    l1 = _phase_evidence(_phase_issue(session, transport=False))
    l2 = _phase_evidence(_phase_issue(session, transport=True))
    if l1.status is not PhaseStatus.VERIFIED or l2.status is not PhaseStatus.VERIFIED:
        return TemporalEvidence(l1, l2)
    capabilities = {_FORMS[spec.family][1]}
    if _DUCK_TYPES.get(spec.native.descriptor) == (TypeFamily.TIMESTAMP, 9):
        capabilities.add(Capability.NANOSECOND_TIMESTAMP)
    if rules.timestamp_precision is not None:
        capabilities.add(Capability.TIMESTAMP_TRUNCATION)
    return TemporalEvidence(
        l1, l2, frozenset(CapabilityConfirmation(c, spec, form, rules) for c in capabilities)
    )


def _sentinels(engine: TemporalEngine, width: int) -> tuple[int, int]:
    upper = (1 << (width * 8 - 1)) - 1
    return (-upper - 1 if engine is TemporalEngine.POSTGRES else -upper), upper


def _width(spec: TypeSpec) -> int:
    return 4 if spec.family is TypeFamily.DATE else 8


def _require_type(engine: TemporalEngine, spec: TypeSpec) -> None:
    if not _known_type(engine, spec) or not _has_full_range(engine, spec):
        raise ValueError("Unsupported temporal type")


def decode_temporal_transport(
    value: object, engine: TemporalEngine, spec: TypeSpec
) -> TemporalValue:
    """Read an exact L2 field after checking its type, range and quantization."""
    _require_type(engine, spec)
    if value is None:
        return None
    width = _width(spec)
    if engine is TemporalEngine.POSTGRES:
        if type(value) is not bytes:
            raise TypeError("Expected PostgreSQL temporal bytea")
        if len(value) != width:
            raise ValueError("Invalid PostgreSQL temporal byte width")
        raw = int.from_bytes(value, "big", signed=True)
    else:
        if type(value) is not int:
            raise TypeError("Expected DuckDB integer temporal projection")
        raw = value

    negative, positive = _sentinels(engine, width)
    if raw == negative:
        return TemporalInfinity.NEGATIVE
    if raw == positive:
        return TemporalInfinity.POSITIVE
    if engine is TemporalEngine.DUCKDB:
        if not -positive - 1 <= raw < positive:
            raise ValueError("DuckDB temporal value exceeds native width")
    else:
        is_date = spec.family is TypeFamily.DATE
        low, high = _PG_DAY_RANGE if is_date else _PG_STORED_TICK_RANGE
        typmod = spec.native.typmod
        assert typmod is not None
        quantum = 10 ** (6 - typmod) if 0 <= typmod < 6 else 1
        if not low <= raw <= high or raw % quantum:
            raise ValueError("PostgreSQL temporal value is outside its stored range or quantum")
    return raw


@dataclass(frozen=True, slots=True)
class _Sql:
    engine: TemporalEngine

    @property
    def pg(self) -> bool:
        return self.engine is TemporalEngine.POSTGRES

    @property
    def ns(self) -> str:
        return "pg_catalog" if self.pg else "system.main"

    def integer(self, value: int) -> str:
        kind = "int8" if self.pg else "bigint"
        return f"'{value}'::{self.ns}.{kind}"

    def text(self, value: str) -> str:
        kind = "text" if self.pg else "varchar"
        return f"'{value}'::{self.ns}.{kind}"

    def op(self, op: str, left: str, right: str | int) -> str:
        if isinstance(right, int):
            right = self.integer(right)
        if self.pg:
            return f"(({left}) OPERATOR(pg_catalog.{op}) ({right}))"
        if op in {"=", "<", ">", "<=", ">="}:
            # DuckDB parses comparisons directly and binds these same-type operands.
            return f"(({left}) {op} ({right}))"
        name = "//" if op == "/" else op
        return f'system.main."{name}"(({left}), ({right}))'

    def digits(self, value: str, width: int) -> str:
        if self.pg:
            return (
                f"pg_catalog.lpad(pg_catalog.textin(pg_catalog.int8out({value})), "
                f"'{width}'::pg_catalog.int4, {self.text('0')})"
            )
        return f"system.main.printf({self.text(f'%0{width}lld')}, {value})"

    def join(self, first: str, *parts: str) -> str:
        for part in parts:
            first = self.op("||", first, part)
        return first

    def bytes(self, value: str) -> str:
        if self.pg:
            return f"pg_catalog.convert_to({value}, 'UTF8'::pg_catalog.name)"
        return f"system.main.encode({value})"

    def stage(self, expression: str, previous: str | None = None) -> str:
        source = f" from ({previous}) as stage" if previous is not None else ""
        # PostgreSQL would otherwise duplicate nested arithmetic during pull-up.
        barrier = " offset 0" if self.pg else ""
        return f"select {expression}{source}{barrier}"


def _duck_transport(expr: str, spec: TypeSpec, sql: _Sql) -> str:
    descriptor = spec.native.descriptor
    kind = "timestamptz" if spec.family is TypeFamily.TIMESTAMPTZ else descriptor.lower()
    negative, positive = _sentinels(TemporalEngine.DUCKDB, _width(spec))
    minus = f"cast({sql.text('-infinity')} as system.main.{kind})"
    plus = f"cast({sql.text('infinity')} as system.main.{kind})"
    project = f"system.main.{_DUCK_EPOCH[descriptor]}({expr})"
    if spec.family is TypeFamily.DATE:
        project = sql.op("/", project, 86_400_000)
    return (
        f"case when {expr} is null then null "
        f"when {sql.op('=', expr, minus)} then {sql.integer(negative)} "
        f"when {sql.op('=', expr, plus)} then {sql.integer(positive)} else {project} end"
    )


def _duck_native_sql(expr: str, spec: TypeSpec, sql: _Sql) -> str:
    projection = _duck_transport("input.v", spec, sql)
    return f"select {projection} as raw from (values (({expr}))) as input(v)"


def temporal_transport_sql(expr: str, engine: TemporalEngine, spec: TypeSpec) -> str:
    """Project exact stored native days or ticks through the reviewed SQL transport."""
    _require_type(engine, spec)
    if engine is TemporalEngine.POSTGRES:
        name, _ = _PG_TYPES[spec.family]
        return f"pg_catalog.{name}_send(({expr}))"
    sql = _Sql(engine)
    return f"({_duck_native_sql(expr, spec, sql)})"


def _pg_unpack(width: int, sql: _Sql) -> str:
    def get(index: int) -> str:
        return f"pg_catalog.get_byte(packet, '{index}'::pg_catalog.int4)::pg_catalog.int8"

    high = get(0)
    raw = f"case when {sql.op('>=', high, 128)} then {sql.op('-', high, 256)} else {high} end"
    for index in range(1, width):
        raw = sql.op("+", sql.op("*", raw, 256), get(index))
    return raw


def _calendar_sql(source: str, sql: _Sql) -> str:
    op = sql.op
    era = f"case when {op('<', 'z', 0)} then {op('/', op('-', 'z', 146096), 146097)}"
    source = sql.stage(f"*, {era} else {op('/', 'z', 146097)} end as era", source)
    source = sql.stage(f"*, {op('-', 'z', op('*', 'era', 146097))} as doe", source)
    # Convert the day of a March-based 400-year era to year and month offsets.
    yoe = op(
        "/",
        op(
            "-",
            op("+", op("-", "doe", op("/", "doe", 1460)), op("/", "doe", 36524)),
            op("/", "doe", 146096),
        ),
        365,
    )
    source = sql.stage(f"*, {yoe} as yoe", source)
    prior = op("-", op("+", op("*", "yoe", 365), op("/", "yoe", 4)), op("/", "yoe", 100))
    source = sql.stage(f"*, {op('-', 'doe', prior)} as doy", source)
    source = sql.stage(f"*, {op('/', op('+', op('*', 'doy', 5), 2), 153)} as mp", source)
    year = op("+", "yoe", op("*", "era", 400))
    year = f"case when {op('>=', 'mp', 10)} then {op('+', year, 1)} else {year} end"
    month = f"case when {op('<', 'mp', 10)} then {op('+', 'mp', 3)} else {op('-', 'mp', 9)} end"
    day = op("+", op("-", "doy", op("/", op("+", op("*", "mp", 153), 2), 5)), 1)
    return sql.stage(f"raw, within_day, {year} as y, {month} as m, {day} as d", source)


def temporal_sql(
    expr: str,
    engine: TemporalEngine,
    spec: TypeSpec,
    form: CanonicalForm,
    rules: PlanNormalizationRules,
) -> str:
    """Render a scalar L1 bytes expression. Execution requires reviewed evidence."""
    _require_type(engine, spec)
    if not _supported_rules(spec, form, rules):
        raise ValueError("Unsupported temporal form or rules")
    sql = _Sql(engine)
    op = sql.op
    width = _width(spec)
    negative, positive = _sentinels(engine, width)
    if sql.pg:
        transport = temporal_transport_sql(expr, engine, spec)
        source = sql.stage(f"{_pg_unpack(width, sql)} as raw", sql.stage(f"{transport} as packet"))
    else:
        source = _duck_native_sql(expr, spec, sql)

    finite = (
        f"case when {op('=', 'raw', negative)} or {op('=', 'raw', positive)} then null else raw end"
    )
    source = sql.stage(f"raw, {finite} as n", source)
    scale = 10**9 if spec.native.descriptor == "TIMESTAMP_NS" else 10**6
    shift = 719468 + (10957 if sql.pg else 0)
    if form is CanonicalForm.DATE:
        source = sql.stage(f"raw, {op('+', 'n', shift)} as z, null as within_day", source)
    else:
        per_day = scale * 86400
        source = sql.stage(
            f"raw, {op('/', 'n', per_day)} as q, {op('%', 'n', per_day)} as r", source
        )
        days = f"case when {op('<', 'r', 0)} then {op('-', 'q', 1)} else q end"
        remainder = f"case when {op('<', 'r', 0)} then {op('+', 'r', per_day)} else r end"
        source = sql.stage(f"raw, {op('+', days, shift)} as z, {remainder} as within_day", source)
    source = _calendar_sql(source, sql)

    yneg = op("<", "y", 0)
    sign = f"case when {yneg} then {sql.text('-')} else {sql.text('+')} end"
    abs_y = f"case when {yneg} then {op('-', sql.integer(0), 'y')} else y end"
    extended = sql.join(sign, sql.digits(abs_y, 7))
    year = (
        f"case when {op('>=', 'y', 1)} and {op('<=', 'y', 9999)} "
        f"then {sql.digits('y', 4)} else {extended} end"
    )
    token = sql.join(year, sql.text("-"), sql.digits("m", 2), sql.text("-"), sql.digits("d", 2))
    if form is not CanonicalForm.DATE:
        source = sql.stage(f"*, {op('/', 'within_day', scale)} as seconds", source)
        token = sql.join(
            token,
            sql.text("T"),
            sql.digits(op("/", "seconds", 3600), 2),
            sql.text(":"),
            sql.digits(op("%", op("/", "seconds", 60), 60), 2),
            sql.text(":"),
            sql.digits(op("%", "seconds", 60), 2),
        )
        p = 9 if rules.timestamp_precision is None else rules.timestamp_precision
        if p:
            nanos = op("*", op("%", "within_day", scale), 10**9 // scale)
            token = sql.join(token, sql.text("."), sql.digits(op("/", nanos, 10 ** (9 - p)), p))
        if form is CanonicalForm.UTC_INSTANT:
            token = sql.join(token, sql.text("Z"))
    value = (
        f"case when raw is null then null "
        f"when {op('=', 'raw', negative)} then {sql.text('-infinity')} "
        f"when {op('=', 'raw', positive)} then {sql.text('infinity')} else {token} end"
    )
    return f"(select {sql.bytes(value)} from ({source}) as calendar)"
