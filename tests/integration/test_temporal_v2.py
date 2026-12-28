from __future__ import annotations

import os
import struct
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import pytest
from hypothesis import HealthCheck, given, seed, settings
from hypothesis import strategies as st

from tests.backends import DuckDBBackend, PsycopgBackend, unique_name
from whydiff.dialects.temporal import (
    TemporalEngine,
    TemporalSession,
    decode_temporal_transport,
    temporal_evidence,
    temporal_session_sql,
    temporal_sql,
    temporal_transport_sql,
)
from whydiff.dialects.text_boolean import PhaseIssue, PhaseStatus
from whydiff.engine.planner import (
    CanonicalForm,
    Capability,
    CapabilityConfirmation,
    ColumnRole,
    ComparisonMode,
    PlanError,
    Planner,
    PlanReason,
)
from whydiff.model import CatalogColumn, TableRef, TypeFamily, TypeSpec
from whydiff.normalize.reference_v2.temporal import (
    TemporalEpoch,
    TemporalInfinity,
    TemporalValue,
    canonical_date,
    canonical_timestamp,
)
from whydiff.normalize.rules import PlanNormalizationRules

_PG = TemporalEngine.POSTGRES
_DUCK = TemporalEngine.DUCKDB
_STRICT = PlanNormalizationRules()
_FORM = {
    TypeFamily.DATE: CanonicalForm.DATE,
    TypeFamily.TIMESTAMP: CanonicalForm.TIMESTAMP,
    TypeFamily.TIMESTAMPTZ: CanonicalForm.UTC_INSTANT,
}
_PG_MIN = -211_813_488_000_000_000
_PG_END = 9_223_371_331_200_000_000
_DAYS_2000 = 10_957
_US_DAY = 86_400_000_000
_PROPERTIES = settings(
    max_examples=28, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


@dataclass(frozen=True)
class Case:
    declaration: str
    native_digits: int | None
    low: int
    high: int
    quantum: int = 1

    @property
    def width(self) -> int:
        return 4 if self.native_digits is None else 8


_PG_CASES = (
    Case("date", None, -2_451_545, 2_145_031_948),
    *(
        Case(
            typ if p < 0 else f"{typ}({p})",
            6,
            _PG_MIN,
            _PG_END,
            10 ** (6 - max(p, 0)) if p >= 0 else 1,
        )
        for typ in ("timestamp", "timestamptz")
        for p in (-1, *range(7))
    ),
)
_DUCK_CASES = (
    Case("DATE", None, -(2**31), 2**31 - 2),
    Case("TIMESTAMP", 6, -(2**63), 2**63 - 2),
    Case("TIMESTAMP_NS", 9, -(2**63), 2**63 - 2),
    Case("TIMESTAMPTZ", 6, -(2**63), 2**63 - 2),
)


def _require_psycopg(backend: Any) -> None:
    if isinstance(backend, PsycopgBackend):
        return
    if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") == "1":
        pytest.fail("D4 PostgreSQL evidence requires the Psycopg backend")
    pytest.skip("D4 PostgreSQL evidence requires the Psycopg backend")


def _catalog(backend: Any, declaration: str) -> tuple[str, CatalogColumn, TemporalEngine]:
    table = unique_name("d4")
    # Use a name that also occurs within the SQL expression to catch correlation shadowing.
    backend.execute(f"create temp table {table}(id integer, raw {declaration})")
    if isinstance(backend, DuckDBBackend):
        schema, engine = "main", _DUCK
    else:
        _require_psycopg(backend)
        ((schema,),) = backend.execute(
            "select nspname from pg_catalog.pg_namespace where oid=pg_catalog.pg_my_temp_schema()"
        )
        engine = _PG
    query = backend.dialect.catalog_columns_query(TableRef(schema, table))
    actual = backend.dialect.catalog_columns_from_rows(backend.execute(query))
    return table, actual[1], engine


def _spec(column: CatalogColumn) -> TypeSpec:
    assert column.type_spec is not None
    return column.type_spec


def _send_copy(backend: Any, table: str, offset: int, native: list[int | None], width: int) -> None:
    # Feed exact ticks into the server independently of the send functions and renderer.
    binary = bytearray(b"PGCOPY\n\xff\r\n\0" + struct.pack(">ii", 0, 0))
    for index, value in enumerate(native, offset):
        binary.extend(struct.pack(">hii", 2, 4, index))
        binary.extend(struct.pack(">i", -1 if value is None else width))
        if value is not None:
            binary.extend(value.to_bytes(width, "big", signed=True))
    binary.extend(struct.pack(">h", -1))
    with backend._conn.cursor().copy(f"copy {table} from stdin (format binary)") as copy:
        copy.write(binary)


def _native_rows(case: Case, engine: TemporalEngine) -> list[int | None]:
    hi = 2 ** (case.width * 8 - 1) - 1
    low, q = case.low, case.quantum
    if engine is _PG:
        maximum = case.high - q if case.width == 8 else case.high
        return [None, -hi - 1, hi, low, low + q, -q, 0, q, maximum - q, maximum]
    return [None, -hi, hi, low, low + 2, -1, 0, 1, case.high - 1, case.high]


def _duck_input(case: Case, raw: int | None) -> str:
    hi = 2 ** (case.width * 8 - 1) - 1
    if raw is None:
        return f"null::{case.declaration}"
    if raw in {-hi, hi}:
        literal = "-infinity" if raw < 0 else "infinity"
        return f"'{literal}'::{case.declaration}"
    constructor = {
        "DATE": ("make_date", "integer"),
        "TIMESTAMP": ("make_timestamp", "bigint"),
        "TIMESTAMP_NS": ("make_timestamp_ns", "bigint"),
        "TIMESTAMPTZ": ("make_timestamptz", "bigint"),
    }
    fn, integer = constructor[case.declaration]
    return f"{fn}('{raw}'::{integer})"


def _insert(
    backend: Any,
    table: str,
    case: Case,
    engine: TemporalEngine,
    native: list[int | None],
) -> None:
    if engine is _PG:
        _send_copy(backend, table, 0, native, case.width)
        return
    values = ", ".join(f"({i}, {_duck_input(case, raw)})" for i, raw in enumerate(native))
    backend.execute(f"insert into {table} values {values}")


def _original(raw: int | None, case: Case, engine: TemporalEngine) -> TemporalValue:
    hi = 2 ** (case.width * 8 - 1) - 1
    if raw == hi:
        return TemporalInfinity.POSITIVE
    if raw == -hi - (engine is _PG):
        return TemporalInfinity.NEGATIVE
    return raw


def _reference(
    raw: TemporalValue, case: Case, engine: TemporalEngine, form: CanonicalForm, p: int | None
) -> bytes | None:
    epoch = TemporalEpoch.POSTGRES if engine is _PG else TemporalEpoch.UNIX
    if case.native_digits is None:
        return canonical_date(raw, epoch)
    return canonical_timestamp(
        raw, epoch, case.native_digits, p, utc=form is CanonicalForm.UTC_INSTANT
    )


def _assert_projection(
    backend: Any,
    table: str,
    spec: TypeSpec,
    case: Case,
    engine: TemporalEngine,
    native: list[int | None],
    precisions: tuple[int | None, ...],
) -> None:
    form = _FORM[spec.family]
    transport = temporal_transport_sql("raw", engine, spec)
    exact = [(_original(raw, case, engine), raw) for raw in native]
    sql = f"select {transport} from {table} order by id"
    for binary in (False, True) if engine is _PG else (False,):
        result = backend.execute(sql, binary=binary) if engine is _PG else backend.execute(sql)
        assert len(result) == len(exact)
        for (payload,), (expected, original) in zip(result, exact, strict=True):
            wire: object = original
            if original is not None and engine is _PG:
                wire = original.to_bytes(case.width, "big", signed=True)
            assert type(payload) is type(wire) and payload == wire
            assert decode_temporal_transport(payload, engine, spec) == expected
    for p in precisions:
        rules = PlanNormalizationRules(timestamp_precision=p)
        l1 = temporal_sql("raw", engine, spec, form, rules)
        sql = f"select {l1} from {table} order by id"
        want = [(_reference(value, case, engine, form, p),) for value, _ in exact]
        assert list(backend.execute(sql)) == want


def test_all_catalog_types_and_rules_with_native_boundaries(backend: Any) -> None:
    engine = _DUCK if isinstance(backend, DuckDBBackend) else _PG
    for case in _PG_CASES if engine is _PG else _DUCK_CASES:
        table, col, actual_engine = _catalog(backend, case.declaration)
        assert actual_engine is engine
        native = _native_rows(case, engine)
        _insert(backend, table, case, engine, native)
        if engine is _PG and case.width == 8:
            typ = case.declaration.split("(")[0]
            seed_table = unique_name("end_timestamp")
            suffix = "+00" if typ == "timestamptz" else ""
            backend.execute(f"create temp table {seed_table}(v {typ}(0))")
            backend.execute(
                f"insert into {seed_table} values ('294276-12-31 23:59:59.999999{suffix}')"
            )
            backend.execute(f"insert into {table} select {len(native)},v from {seed_table}")
            native.append(_PG_END)
        p: tuple[int | None, ...] = (None,) if case.width == 4 else (None, *range(10))
        _assert_projection(backend, table, _spec(col), case, engine, native, p)


def test_calendar_golden_columns_and_constants(backend: Any) -> None:
    engine = _DUCK if isinstance(backend, DuckDBBackend) else _PG
    table, col, _ = _catalog(backend, "date")
    spec = _spec(col)
    bc = "BC" if engine is _PG else "(BC)"
    cases = (
        (f"0001-01-01 {bc}", b"+0000000-01-01"),
        (f"0001-02-28 {bc}", b"+0000000-02-28"),
        (f"0001-02-29 {bc}", b"+0000000-02-29"),
        (f"0001-03-01 {bc}", b"+0000000-03-01"),
        (f"0044-03-15 {bc}", b"-0000043-03-15"),
        ("0001-01-01", b"0001-01-01"),
        ("0044-03-15", b"0044-03-15"),
        ("1500-03-01", b"1500-03-01"),
        ("1582-10-04", b"1582-10-04"),
        ("1582-10-05", b"1582-10-05"),
        ("1600-02-29", b"1600-02-29"),
        ("1900-03-01", b"1900-03-01"),
        ("9999-12-31", b"9999-12-31"),
        ("10000-01-01", b"+0010000-01-01"),
    )
    for index, (date, token) in enumerate(cases):
        value = f"cast('{date}' as date)"
        backend.execute(f"insert into {table} values ({index}, {value})")
        l1 = temporal_sql(value, engine, spec, CanonicalForm.DATE, _STRICT)
        assert list(backend.execute(f"select {l1}")) == [(token,)]
    l1 = temporal_sql(f"{table}.raw", engine, spec, CanonicalForm.DATE, _STRICT)
    assert list(backend.execute(f"select {l1} from {table} order by id")) == [
        (t,) for _, t in cases
    ]


def test_utc_offsets_settings_and_scalar_grouping(backend: Any) -> None:
    table, col, engine = _catalog(backend, "timestamptz")
    case = next(
        c
        for c in (_PG_CASES if engine is _PG else _DUCK_CASES)
        if c.declaration.casefold() == "timestamptz"
    )
    # Expected ticks are from a different UTC spelling of each already unambiguous instant.
    inputs = (
        ("1970-01-01 01:59:59.999999+02", "1969-12-31 23:59:59.999999+00"),
        ("1969-12-31 18:59:59.999999-05", "1969-12-31 23:59:59.999999+00"),
        ("2024-11-03 01:30:00.123456-04", "2024-11-03 05:30:00.123456+00"),
        ("2024-11-03 01:30:00.123456-05", "2024-11-03 06:30:00.123456+00"),
        ("2024-03-10 01:59:59.999999-05", "2024-03-10 06:59:59.999999+00"),
        ("2024-03-10 03:00:00-04", "2024-03-10 07:00:00+00"),
        ("1500-03-01 00:00:00.123456+02", "1500-02-28 22:00:00.123456+00"),
        ("10000-01-01 02:00:00.123456+02", "10000-01-01 00:00:00.123456+00"),
    )
    tokens = [
        b"1969-12-31T23:59:59.999999000Z",
        b"1969-12-31T23:59:59.999999000Z",
        b"2024-11-03T05:30:00.123456000Z",
        b"2024-11-03T06:30:00.123456000Z",
        b"2024-03-10T06:59:59.999999000Z",
        b"2024-03-10T07:00:00.000000000Z",
        b"1500-02-28T22:00:00.123456000Z",
        b"+0010000-01-01T00:00:00.123456000Z",
    ]
    for index, (value, _) in enumerate(inputs):
        backend.execute(f"insert into {table} values ({index}, '{value}'::timestamptz)")
    spec = _spec(col)
    l2 = temporal_transport_sql("raw", engine, spec)
    if engine is _PG:
        # COPY OUT receives the server's binary value directly; compare it to L2 separately below.
        expected = []
        for _, utc in inputs:
            with backend._conn.cursor().copy(
                f"copy (select '{utc}'::timestamptz) to stdout (format binary)"
            ) as copy:
                payload = b"".join(bytes(packet) for packet in copy)
            expected.append(int.from_bytes(payload[25:33], "big", signed=True))
    else:
        # Exact native UTC constructors are also checked against constants at the epoch.
        expected = [
            item[0]
            for item in backend.execute(
                "select epoch_us(v) from (values "
                + ", ".join(f"('{utc}'::timestamptz)" for _, utc in inputs)
                + ") as samples(v)"
            )
        ]
    assert expected[:2] == [-1 if engine is _DUCK else -_DAYS_2000 * _US_DAY - 1] * 2
    for zone, mode in (
        ("UTC", "gregorian"),
        ("America/New_York", "persian"),
        ("Pacific/Kiritimati", "japanese"),
    ):
        backend.execute(f"set TimeZone='{zone}'")
        if engine is _DUCK:
            backend.execute(f"set Calendar='{mode}'")
            backend.execute("set default_collation='nocase'")
        else:
            backend.execute("set DateStyle='SQL, DMY'")
            backend.execute("set lc_time='C'")
            backend.execute("set lc_numeric='C'")
            backend.execute("set bytea_output='escape'")
            backend.execute("set client_encoding='LATIN1'")
        assert [
            decode_temporal_transport(wire, engine, spec)
            for (wire,) in backend.execute(f"select {l2} from {table} order by id")
        ] == expected
        l1 = temporal_sql("raw", engine, spec, CanonicalForm.UTC_INSTANT, _STRICT)
        assert [
            row[0] for row in backend.execute(f"select {l1} from {table} order by id")
        ] == tokens
        p0 = PlanNormalizationRules(timestamp_precision=0)
        grouped = temporal_sql("raw", engine, spec, CanonicalForm.UTC_INSTANT, p0)
        assert (b"1969-12-31T23:59:59Z", 2) in backend.execute(
            f"select {grouped}, count(*) from {table} group by 1"
        )
        assert _reference(expected[-1], case, engine, CanonicalForm.UTC_INSTANT, 0) == (
            b"+0010000-01-01T00:00:00Z"
        )


@_PROPERTIES
@seed(41065)
@given(data=st.data())
def test_hypothesis_full_native_ticks(backend: Any, data: st.DataObject) -> None:
    engine = _DUCK if isinstance(backend, DuckDBBackend) else _PG
    case = data.draw(st.sampled_from(_DUCK_CASES if engine is _DUCK else _PG_CASES))
    table, col, _ = _catalog(backend, case.declaration)
    try:
        # Sample the full signed domain as well as native sentinels. The PG END tick
        # can only come from prior typmod rounding and is covered in the table corpus.
        low, high, q = case.low, case.high, case.quantum
        if engine is _PG and case.width == 8:
            high -= q
        wide = st.integers(low // q, high // q).map(lambda value: value * q)
        ticks = st.one_of(wide, st.sampled_from(_native_rows(case, engine)))
        values = data.draw(st.lists(ticks, min_size=3, max_size=12))
        p = data.draw(st.one_of(st.none(), st.integers(0, 9))) if case.width == 8 else None
        _insert(backend, table, case, engine, values)
        _assert_projection(backend, table, _spec(col), case, engine, values, (p,))
    finally:
        backend.execute(f"drop table {table}")


def _session(backend: Any, engine: TemporalEngine) -> TemporalSession:
    ((version, build, first, second),) = backend.execute(temporal_session_sql(engine))
    kwargs: dict[str, Any]
    if engine is _PG:
        import psycopg

        kwargs = dict(
            server_encoding=first,
            client_encoding=second,
            transport_build=(
                f"psycopg {psycopg.__version__}/{psycopg.pq.__impl__}/{psycopg.pq.version()}"
            ),
        )
    else:
        import duckdb

        kwargs = dict(
            old_implicit_casting=first,
            icu_loaded=second,
            transport_build=f"duckdb {duckdb.__version__}",
        )
    return TemporalSession(
        engine,
        version,
        build,
        reviewed_build=True,
        reviewed_l1_primitives=True,
        reviewed_l2_primitives=True,
        reviewed_transport=True,
        **kwargs,
    )


def _reviewed(
    session: TemporalSession, column: CatalogColumn, rules: PlanNormalizationRules
) -> frozenset[CapabilityConfirmation]:
    spec = _spec(column)
    evidence = temporal_evidence(session, spec, _FORM[spec.family], rules)
    if not evidence.confirmations:
        issues = tuple(phase.issue for phase in (evidence.l1, evidence.l2) if phase.issue)
        reason = f"D4 reviewed environment required: {issues}"
        if os.environ.get("WHYDIFF_REQUIRE_BACKENDS") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    assert evidence.l1.status is evidence.l2.status is PhaseStatus.VERIFIED
    return evidence.confirmations


@pytest.mark.postgres
@pytest.mark.duckdb
def test_catalog_confirmations_and_planner_both_orientations(
    postgres: Any, duckdb_backend: Any
) -> None:
    pg, duck = _session(postgres, _PG), _session(duckdb_backend, _DUCK)
    options = PlanNormalizationRules(timestamp_precision=6)
    for pg_type, duck_type in (
        ("date", "date"),
        ("timestamp(6)", "timestamp_ns"),
        ("timestamptz(6)", "timestamptz"),
    ):
        _, pcol, _ = _catalog(postgres, pg_type)
        _, dcol, _ = _catalog(duckdb_backend, duck_type)
        date = pg_type == "date"
        effective = _STRICT if date else options
        strict = _reviewed(pg, pcol, _STRICT), _reviewed(duck, dcol, _STRICT)
        normalized = _reviewed(pg, pcol, effective), _reviewed(duck, dcol, effective)
        for i, (src, tgt) in enumerate(((pcol, dcol), (dcol, pcol))):
            j = 1 - i
            planner = Planner(strict[i] | normalized[i], strict[j] | normalized[j], options)
            key = planner.plan_column(src, tgt, ColumnRole.KEY)
            assert key.mode is ComparisonMode.STRICT and key.rules == _STRICT
            value = planner.plan_column(src, tgt, ColumnRole.VALUE)
            assert value.rules == effective
            assert value.mode is (ComparisonMode.STRICT if date else ComparisonMode.NORMALIZED)
            opt_in = replace(planner, key_normalize=True).plan_column(src, tgt, ColumnRole.KEY)
            assert opt_in.rules == effective and opt_in.mode is value.mode
            if not date:
                strict_only = Planner(strict[i], strict[j], options)
                with pytest.raises(PlanError) as error:
                    strict_only.plan_column(src, tgt, ColumnRole.VALUE)
                assert error.value.reason is PlanReason.NORMALIZATION_UNAVAILABLE

        if duck_type == "timestamp_ns":
            missing_ns = frozenset(
                c for c in normalized[1] if c.capability is not Capability.NANOSECOND_TIMESTAMP
            )
            with pytest.raises(PlanError) as error:
                Planner(normalized[0], missing_ns, options).plan_column(
                    pcol, dcol, ColumnRole.VALUE
                )
            assert error.value.reason is PlanReason.NORMALIZATION_UNAVAILABLE
            _, implicit, _ = _catalog(postgres, "timestamp")
            assert (
                Planner(strict[0], strict[1]).plan_column(implicit, dcol, ColumnRole.VALUE).mode
                is ComparisonMode.UNVERIFIED
            )
            incomplete = temporal_evidence(
                replace(duck, reviewed_l2_primitives=False),
                _spec(dcol),
                CanonicalForm.TIMESTAMP,
                _STRICT,
            )
            assert incomplete.l1.status is PhaseStatus.VERIFIED
            assert incomplete.l2.issue is PhaseIssue.SQL_PRIMITIVES
            with pytest.raises(PlanError) as error:
                Planner(strict[0], incomplete.confirmations).plan_column(pcol, dcol, ColumnRole.KEY)
            assert error.value.reason is PlanReason.UNSUPPORTED_KEY
            _, refused, _ = _catalog(duckdb_backend, "timestamp_s")
            assert (
                Planner(strict[0]).plan_column(pcol, refused, ColumnRole.VALUE).mode
                is ComparisonMode.UNVERIFIED
            )

    _, wall, _ = _catalog(postgres, "timestamp")
    _, utc, _ = _catalog(duckdb_backend, "timestamptz")
    _, date_col, _ = _catalog(duckdb_backend, "date")
    for first, second in ((wall, utc), (utc, wall), (wall, date_col), (utc, date_col)):
        assert Planner().plan_column(first, second, ColumnRole.VALUE).reason is (
            PlanReason.INCOMPATIBLE_TYPES
        )
        with pytest.raises(PlanError) as error:
            Planner().plan_column(first, second, ColumnRole.KEY)
        assert error.value.reason is PlanReason.UNSUPPORTED_KEY
        assert error.value.column_plan is not None
        assert error.value.column_plan.reason is PlanReason.INCOMPATIBLE_TYPES


@pytest.fixture
def temporal_pair(
    postgres: Any, duckdb_backend: Any
) -> Iterator[tuple[Any, Any, TypeSpec, TypeSpec]]:
    _, pg, _ = _catalog(postgres, "timestamp")
    _, duck, _ = _catalog(duckdb_backend, "timestamp_ns")
    yield postgres, duckdb_backend, _spec(pg), _spec(duck)


@pytest.mark.postgres
@pytest.mark.duckdb
@_PROPERTIES
@seed(41066)
@given(
    second=st.integers(-9_223_372_035, 9_223_372_035),
    micro=st.integers(0, 999_999),
    nanos=st.integers(1, 999),
    precision=st.integers(0, 9),
)
def test_cross_database_precision_property(
    temporal_pair: tuple[Any, Any, TypeSpec, TypeSpec],
    second: int,
    micro: int,
    nanos: int,
    precision: int,
) -> None:
    pg, duck, pg_spec, duck_spec = temporal_pair
    epoch_sql = f"timestamp '1970-01-01' + '{second} seconds {micro} microseconds'::interval"
    exact = second * 10**9 + micro * 1000
    for rule in (_STRICT, PlanNormalizationRules(timestamp_precision=precision)):
        p = rule.timestamp_precision
        pg_l1 = temporal_sql(epoch_sql, _PG, pg_spec, CanonicalForm.TIMESTAMP, rule)
        pg_data = pg.execute(f"select {pg_l1}")[0][0]
        for extra in (0, nanos):
            source = f"make_timestamp_ns('{exact + extra}'::bigint)"
            duck_l1 = temporal_sql(source, _DUCK, duck_spec, CanonicalForm.TIMESTAMP, rule)
            duck_data = duck.execute(f"select {duck_l1}")[0][0]
            assert duck_data == canonical_timestamp(exact + extra, TemporalEpoch.UNIX, 9, p)
            assert pg_data == canonical_timestamp(exact, TemporalEpoch.UNIX, 9, p)
            quantum = 10 ** (9 - (9 if p is None else p))
            want = exact // quantum == (exact + extra) // quantum
            assert (pg_data == duck_data) is want
            assert (duck_data == pg_data) is want


def test_reviewed_evidence_for_every_catalog_type_and_rule(backend: Any) -> None:
    engine = _DUCK if isinstance(backend, DuckDBBackend) else _PG
    if engine is _PG:
        _require_psycopg(backend)
    session = _session(backend, engine)
    for case in _PG_CASES if engine is _PG else _DUCK_CASES:
        _, col, _ = _catalog(backend, case.declaration)
        spec = _spec(col)
        form = _FORM[spec.family]
        precisions = (None,) if form is CanonicalForm.DATE else (None, *range(10))
        for p in precisions:
            rules = PlanNormalizationRules(timestamp_precision=p)
            capability = {
                CanonicalForm.DATE: Capability.EXTENDED_DATE,
                CanonicalForm.TIMESTAMP: Capability.EXTENDED_TIMESTAMP,
                CanonicalForm.UTC_INSTANT: Capability.UTC_INSTANT,
            }[form]
            expected = {CapabilityConfirmation(capability, spec, form, rules)}
            if case.native_digits == 9:
                expected.add(
                    CapabilityConfirmation(Capability.NANOSECOND_TIMESTAMP, spec, form, rules)
                )
            if p is not None:
                expected.add(
                    CapabilityConfirmation(Capability.TIMESTAMP_TRUNCATION, spec, form, rules)
                )
            assert _reviewed(session, col, rules) == expected


@pytest.mark.postgres
def test_postgres_qualified_primitives_and_comparisons(postgres: Any) -> None:
    table, col, engine = _catalog(postgres, "timestamp")
    spec = _spec(col)
    postgres.execute(f"insert into {table} values (0, timestamp '1999-12-31 23:59:59.999999')")
    schema = unique_name("d4_shadow")
    with postgres._conn.transaction(force_rollback=True):
        postgres.execute(f"create schema {schema}")
        postgres.execute(f"set local search_path to {schema}, pg_catalog")
        postgres.execute(
            f"create function {schema}.timestamp_send(pg_catalog.timestamp) "
            "returns pg_catalog.bytea "
            "language sql immutable as 'select ''bad send''::pg_catalog.bytea'"
        )
        postgres.execute(
            f"create function {schema}.get_byte(pg_catalog.bytea,pg_catalog.int4) "
            "returns pg_catalog.int4 "
            "language sql immutable as 'select 42'"
        )
        postgres.execute(
            f"create function {schema}.convert_to(pg_catalog.text,pg_catalog.name) "
            "returns pg_catalog.bytea "
            "language sql immutable as 'select ''bad encode''::pg_catalog.bytea'"
        )
        funcs = [
            ("add64", "int8", "42::pg_catalog.int8", "+"),
            ("lt64", "bool", "false", "<"),
            ("eq64", "bool", "true", "="),
        ]
        for fn, ret, value, op in funcs:
            postgres.execute(
                f"create function {schema}.{fn}(pg_catalog.int8, pg_catalog.int8) "
                f"returns pg_catalog.{ret} language sql immutable as 'select {value}'"
            )
            postgres.execute(
                f"create operator {schema}.{op} (leftarg=pg_catalog.int8, "
                "rightarg=pg_catalog.int8, "
                f"function={schema}.{fn})"
            )
        negative = postgres.execute(
            f"select timestamp_send(raw),get_byte('X'::pg_catalog.bytea,0),"
            f"convert_to('x'::pg_catalog.text,'UTF8'::pg_catalog.name),"
            f"3::pg_catalog.int8 + 2::pg_catalog.int8,"
            f"0::pg_catalog.int8 < 1::pg_catalog.int8,"
            f"0::pg_catalog.int8 = 1::pg_catalog.int8 from {table}"
        )
        assert list(negative) == [(b"bad send", 42, b"bad encode", 42, False, True)]
        l1 = temporal_sql("raw", engine, spec, CanonicalForm.TIMESTAMP, _STRICT)
        l2 = temporal_transport_sql("raw", engine, spec)
        assert list(postgres.execute(f"select {l1}, {l2} from {table}")) == [
            (b"1999-12-31T23:59:59.999999000", b"\xff" * 8)
        ]


@pytest.mark.duckdb
def test_duckdb_qualified_functions_and_exact_temporal_comparisons(duckdb_backend: Any) -> None:
    table, col, engine = _catalog(duckdb_backend, "timestamp_ns")
    spec = _spec(col)
    execute = duckdb_backend.execute
    execute(f"insert into {table} values (0, make_timestamp_ns('-1'::bigint)), (1, '-infinity')")
    execute("create temp macro epoch_ns(v) as 42::bigint")
    execute("create temp macro encode(v) as 'bad'::blob")
    execute('create temp macro "//"(a,b) as 42::bigint')
    execute('create temp macro "="(a,b) as true')
    execute("create schema d4_shadow")
    execute("create type d4_shadow.timestamp_ns as enum ('fake')")
    controls = execute(
        f"""select epoch_ns(raw), encode('x'), 3::bigint // 2::bigint,
                   "="(1,2), 1=2, typeof('fake'::d4_shadow.timestamp_ns)
            from {table} where id=0"""
    )
    assert list(controls) == [(42, b"bad", 42, True, False, "ENUM('fake')")]
    l1 = temporal_sql("raw", engine, spec, CanonicalForm.TIMESTAMP, _STRICT)
    l2 = temporal_transport_sql("raw", engine, spec)
    assert list(execute(f"select {l1},{l2} from {table} order by id")) == [
        (b"1969-12-31T23:59:59.999999999", -1),
        (b"-infinity", -(2**63 - 1)),
    ]
