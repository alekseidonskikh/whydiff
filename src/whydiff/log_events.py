"""Allowlisted CLI log messages and their field types."""

from enum import Enum

from whydiff.security.output import BACKENDS, DIAGNOSIS_MESSAGES, DIAGNOSIS_SCOPES

SIDES = frozenset({"source", "target"})
QUERY_STAGES = frozenset({"table", "columns", "count", "checksums", "rows", "duplicate key rows"})
QUERY_LABELS = QUERY_STAGES | {f"{side} {stage}" for side in SIDES for stage in QUERY_STAGES}
_VERDICTS = frozenset({"identical", "different"})


class Event(Enum):
    CONNECTED = ("connected to {}", BACKENDS)
    SQL_STARTED = ("{}: executing query", QUERY_LABELS)
    SQL_FINISHED = ("{}: {:,} rows in {:.3f}s", QUERY_LABELS, int, float)
    SQL_FAILED = ("{} failed after {:.3f}s", QUERY_LABELS, float)
    SCHEMA = (
        "schema: {} columns compared, {} only in source, {} only in target, {} type mismatches",
        int,
        int,
        int,
        int,
    )
    ROW_COUNTS = ("rows: {:,} in source, {:,} in target", int, int)
    PASS = ("pass 1: {:,} of {:,} buckets differ ({:,} rows)", int, int, int)
    BISECTION_STOPPED = ("bisection stopped",)
    BISECTION = (
        "bisection level {}: {:,} segments split into {:,}, {:,} differ ({:,} rows)",
        int,
        int,
        int,
        int,
        int,
    )
    BUDGET = (
        "row budget of {:,} rows reached: inspecting {:,} of {:,} differing segments",
        int,
        int,
        int,
    )
    NO_SEGMENTS = ("no differing segments inspected; increase --max-rows to at least {}", int)
    BIASED = ("counts and diagnoses cover inspected segments only; may be biased",)
    FETCHED = ("fetched {:,} rows from {:,} segments", int, int)
    REPEATED_KEYS = ("{:,} duplicate keys in inspected {} segments", int, SIDES)
    DIAGNOSIS = (
        "diagnosis: {} {} ({} of {} {})",
        frozenset(DIAGNOSIS_MESSAGES) | {"unknown"},
        str,
        int,
        int,
        DIAGNOSIS_SCOPES | {"unknown"},
    )
    NO_INSPECTION = ("{}: no rows inspected in {:.2f}s", _VERDICTS, float)
    SUMMARY = (
        "{}: {:,} removed, {:,} added, {:,} changed, {:,} duplicated{} in {:.2f}s",
        _VERDICTS,
        int,
        int,
        int,
        int,
        frozenset({"", " (inspected segments only)"}),
        float,
    )
    DIAGNOSIS_SKIPPED = ("diagnosis skipped",)
    CANCEL_FAILED = ("cancel failed",)
    IGNORE_TRANSPORT_OPT_IN = ("--allow-insecure-{} is ignored for DuckDB", SIDES)
    TLS_VERIFIED = ("PostgreSQL transport opt-in. TLS is in use with sslmode=verify-full.",)
    TLS_UNVERIFIED = (
        "PostgreSQL transport opt-in. TLS is in use. "
        "Full server identity verification requires sslmode=verify-full.",
    )
    TRANSPORT_UNENCRYPTED = ("PostgreSQL transport opt-in. The connection is not encrypted.",)
    TRANSPORT_UNCERTAIN = (
        "PostgreSQL transport opt-in. TLS is not in use and the connection may be unencrypted.",
    )
    LEGACY_FLOATS = (
        "server version {} prints floats with 17 digits, not the shortest form; "
        "floats may differ from other databases that print the shortest form",
        int,
    )
    SQL_ASCII = (
        "server encoding is SQL_ASCII: text is hashed as stored bytes, so non-ASCII "
        "text matches only a database that stores the same bytes",
    )
    ICU_FAILED = (
        "Could not load the DuckDB ICU extension. Columns with a time zone cannot be compared.",
    )
    SPILL_FAILED = ("Could not remove the private DuckDB spill directory.",)
    DUCKDB_CLOSE_FAILED = ("Could not close the managed DuckDB connection.",)
    DUCKDB_ROLLBACK_FAILED = (
        "DuckDB snapshot rollback failed. The managed connection is unusable.",
    )
    POSTGRES_ROLLBACK_FAILED = ("PostgreSQL rollback failed.",)
    POSTGRES_SETUP_CLOSE_FAILED = ("Could not close the PostgreSQL connection after setup failed.",)
    CONNECTION_CLOSE_FAILED = ("Could not close the database connection.",)
