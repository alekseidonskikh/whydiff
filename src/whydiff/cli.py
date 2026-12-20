"""Command line: ``whydiff diff SOURCE TABLE TARGET TABLE --key id``.

Exit codes: 0 identical, 1 different, 2 error, 130 interrupted with Ctrl+C.
The report goes to stdout; logs (``-v``, ``-vv``) and errors go to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from logging import DEBUG, WARNING
from typing import NoReturn, TypeVar, overload

from pydantic import ValidationError

from whydiff import __version__, defaults
from whydiff._validation import InvalidInput, ValidationIssue
from whydiff.connectors import SUPPORTED_SCHEMES, Connector, connect
from whydiff.engine import diff_tables
from whydiff.log import configure_logging, get_logger, log_event, printable, scoped_redacted_logging
from whydiff.log_events import Event
from whydiff.normalize import NormalizationRules
from whydiff.report import DiffResult, Status, render_text
from whydiff.report.redacted import project_report
from whydiff.report.text import _render_text
from whydiff.security.output import metadata, redacting, value_free_output
from whydiff.security.redact import (
    credential_scope,
    redact_error,
    redact_report_filter,
    redact_report_value,
    remember_credentials,
)
from whydiff.security.redact_config import POSTGRES_SCHEMES, URI
from whydiff.security.transport import PostgresConnectionInputError, PostgresDriverUnavailableError


def _split(values: Sequence[str] | None) -> list[str]:
    return [v.strip() for item in values or () for v in item.split(",") if v.strip()]


log = get_logger("cli")

#: Log verbosity without -v/-q: 0 warnings, 1 info, 2 debug.
VERBOSITY_ENV = "WHYDIFF_VERBOSITY"

# Match the start of a libpq diagnostic so quoted host and role names do not
# turn unrelated connection failures into TLS errors.
_TLS_DIAGNOSTIC = re.compile(
    r"(?:^|, port \d+ failed: |^connection failed: )[ \t]*"
    r"(?:SSL\b|TLS\b|server does not support SSL\b|"
    r"(?:(?:root|server|client) )?certificate\b|"
    r"could not (?:open|read|load|create|initialize|establish|get) "
    r"(?:\w+ )*(?:SSL|TLS|certificate|root\.crt)\b|"
    r"(?:invalid )?ssl(?:mode|rootcert)\b|"
    r'(?P<hba>FATAL:[ \t]+no pg_hba\.conf entry for host [^\r\n]+", SSL encryption\b'
    # A quoted database name can itself include an apparent encryption field.
    r'(?![^\r\n]*", (?:no|GSS) encryption\b)))',
    re.IGNORECASE | re.MULTILINE,
)
_LIBPQ_DOWNGRADE_ADVICE = "change sslmode to disable server certificate verification"
_Namespace = TypeVar("_Namespace")


def _clarify_libpq_advice(message: str) -> str:
    return message.replace(
        _LIBPQ_DOWNGRADE_ADVICE,
        f"{_LIBPQ_DOWNGRADE_ADVICE} (requires an explicit whydiff transport opt-in)",
    )


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        if redacting():
            super().error("invalid command-line arguments")
        super().error(printable(redact_error(message)))

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: None = None
    ) -> tuple[argparse.Namespace, list[str]]: ...

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None, namespace: _Namespace
    ) -> tuple[_Namespace, list[str]]: ...

    @overload
    def parse_known_args(self, *, namespace: _Namespace) -> tuple[_Namespace, list[str]]: ...

    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: _Namespace | None = None
    ) -> tuple[argparse.Namespace | _Namespace, list[str]]:
        try:
            if namespace is None:
                return super().parse_known_args(args)
            return super().parse_known_args(args, namespace)
        except argparse.ArgumentError as exc:
            if not redacting():
                raise
            # Use only labels declared by this parser. ArgumentError can quote the input value.
            for action in self._actions:
                options = action.option_strings
                if options and exc.argument_name == "/".join(options):
                    super().error(f"invalid command-line arguments ({options[-1]})")
            self.error("")


class _ConnectionInputError(InvalidInput):
    """A connection rejected before reaching the database."""


class _ParserExit(SystemExit):
    """Exit after argparse has printed a controlled message."""


def _parser() -> argparse.ArgumentParser:
    # Keep top-level error() handling for stray arguments, even in redacted mode.
    parser = _ArgumentParser(
        prog="whydiff",
        description="Diff tables across databases and explain why they differ.",
    )
    parser.add_argument("--version", action="version", version=f"whydiff {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("diff", help="compare two tables", exit_on_error=not redacting())
    d.add_argument("source", help="source database URI, e.g. postgresql://user@host/db")
    d.add_argument("source_table", help="table or schema.table")
    d.add_argument("target", help="target database URI, e.g. duckdb:///dev.duckdb")
    d.add_argument("target_table", help="table or schema.table")
    noise = d.add_mutually_exclusive_group()
    noise.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=None,
        help="log progress to stderr; -vv also logs every SQL query",
    )
    noise.add_argument("-q", "--quiet", action="store_true", help="log errors only")
    d.add_argument(
        "-k",
        "--key",
        action="append",
        required=True,
        help="key column(s), repeatable or comma-separated",
    )
    d.add_argument("-c", "--columns", action="append", help="compare only these columns")
    d.add_argument("-x", "--exclude", action="append", help="skip these columns")
    d.add_argument(
        "-w",
        "--where",
        help="SQL filter for both tables, one expression; it can read other tables, "
        "so only pass text you trust",
    )
    d.add_argument("--target-where", help="separate SQL filter for the target table")
    d.add_argument(
        "--timestamp-precision",
        type=int,
        default=defaults.TIMESTAMP_PRECISION,
        help="fractional second digits kept (default: %(default)s)",
    )
    d.add_argument(
        "--decimal-scale",
        type=int,
        help="round decimals to this many digits after the point (default: compare exactly)",
    )
    d.add_argument(
        "--float-digits",
        type=int,
        default=defaults.FLOAT_DIGITS,
        help="round floats to this many significant digits (default: compare exactly)",
    )
    d.add_argument("--trim", action="store_true", help="ignore leading and trailing spaces")
    d.add_argument("--ignore-case", action="store_true", help="compare strings case-insensitively")
    d.add_argument(
        "--bucket-size",
        type=int,
        default=defaults.BUCKET_SIZE,
        help="target rows per bucket (default: %(default)s)",
    )
    d.add_argument(
        "--leaf-size",
        type=int,
        default=defaults.LEAF_SIZE,
        help="stop bisecting segments at this many rows (default: %(default)s)",
    )
    d.add_argument(
        "--bisection-threshold",
        type=int,
        default=defaults.BISECTION_THRESHOLD,
        help="bisect only when it saves downloading more rows than this (default: %(default)s)",
    )
    d.add_argument("--no-bisect", action="store_true", help="download whole differing buckets")
    d.add_argument(
        "--max-rows",
        type=int,
        default=defaults.MAX_ROWS,
        help="rows downloaded per side at most (default: %(default)s)",
    )
    d.add_argument(
        "--samples",
        type=int,
        default=defaults.SAMPLE_LIMIT,
        help="examples shown per kind of difference (default: %(default)s)",
    )
    d.add_argument(
        "--statement-timeout",
        type=float,
        metavar="SECONDS",
        help="cancel any single query that runs longer than this (Postgres, Greenplum)",
    )
    d.add_argument(
        "--no-snapshot",
        action="store_true",
        help="allow data to change between diff queries (PostgreSQL, Greenplum, DuckDB)",
    )
    d.add_argument(
        "--allow-insecure-source",
        action="store_true",
        help="use libpq transport settings for the PostgreSQL or Greenplum source",
    )
    d.add_argument(
        "--allow-insecure-target",
        action="store_true",
        help="use libpq transport settings for the PostgreSQL or Greenplum target",
    )
    d.add_argument(
        "--count-duplicate-keys",
        action="store_true",
        help="count extra rows per native key over each filtered table (extra scan)",
    )
    d.add_argument("--json", action="store_true", help="print the result as JSON")
    d.add_argument(
        "--redact", action="store_true", help="hide values in the report, logs and errors"
    )
    return parser


def _verbosity(args: argparse.Namespace) -> int:
    if args.quiet:
        return -1
    if args.verbose is not None:
        return int(args.verbose)
    try:
        return int(os.environ.get(VERBOSITY_ENV, "0"))
    except ValueError:
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not _requests_redaction(argv):
        return _main(argv)
    try:
        with value_free_output(), scoped_redacted_logging():
            return _main(argv)
    except KeyboardInterrupt:
        return _interrupted()
    except _ParserExit:
        raise
    except (Exception, SystemExit):
        return _fail("could not complete the redacted comparison")


def _requests_redaction(argv: Sequence[str]) -> bool:
    for token in argv:
        if token == "--":
            break
        flag = token.partition("=")[0]
        # Match argparse's option prefixes, even when the flag has an invalid value.
        if flag.startswith("--") and len(flag) > 2 and "--redact".startswith(flag):
            return True
    return False


def _main(argv: Sequence[str]) -> int:
    password = os.environ.get("PGPASSWORD", "")
    # Argparse can echo a full URI or an option's value before validation.
    uris = [arg[uri.start() :] for arg in argv if (uri := URI.search(arg))]
    with credential_scope(uris, password=password):
        remember_credentials(*uris)
        try:
            args = _parser().parse_args(argv)
        except SystemExit as exc:
            if redacting() and type(exc.code) is int and exc.code in (0, 2):
                raise _ParserExit(exc.code) from None
            raise
    if args.redact and not redacting():
        return _fail("could not enable redacted output")
    with credential_scope([args.source, args.target], password=password):
        return _run(args)


def _mask_report(result: DiffResult) -> DiffResult:
    samples = []
    for sample in result.samples:
        # Mask values before rendering so column names and counts stay usable.
        fields = {
            field: {name: redact_report_value(value) for name, value in values.items()}
            for field, values in (
                ("key", sample.key),
                ("source", sample.source),
                ("target", sample.target),
            )
            if values is not None
        }
        samples.append(sample.model_copy(update=fields))
    return result.model_copy(
        update={
            "samples": samples,
            "where": redact_report_filter(result.where),
            "target_where": redact_report_filter(result.target_where),
        }
    )


def _open_connection(
    uri: str,
    side: str,
    *,
    statement_timeout: float | None,
    snapshot: bool,
    allow_insecure_transport: bool,
) -> Connector:
    scheme, separator, _ = uri.partition("://")
    scheme = scheme.lower()
    if not separator:
        raise _ConnectionInputError(
            f"Expected a connection URI for the {side} database.",
            summary="expected a connection URI",
        )
    if scheme not in SUPPORTED_SCHEMES:
        supported = ", ".join(f"{name}://" for name in SUPPORTED_SCHEMES)
        raise _ConnectionInputError(
            f"Unsupported database scheme. Use one of {supported}.",
            summary=f"unsupported database scheme; use one of {supported}",
        )
    try:
        return connect(
            uri,
            statement_timeout=statement_timeout,
            snapshot=snapshot,
            allow_insecure_transport=allow_insecure_transport,
        )
    except PostgresConnectionInputError as exc:
        raise _ConnectionInputError(
            f"Could not connect to the {side} PostgreSQL database. {exc}",
            summary="check the connection URI or DSN and PostgreSQL transport options",
        ) from None
    except PostgresDriverUnavailableError:
        raise _ConnectionInputError(
            "Postgres support needs psycopg. Install 'whydiff[postgres]'.",
            summary="PostgreSQL support needs psycopg; install 'whydiff[postgres]'",
        ) from None


def _close_connection(connection: Connector) -> None:
    try:
        connection.close()
    except Exception as exc:
        if redacting():
            log_event(log, WARNING, Event.CONNECTION_CLOSE_FAILED)
        else:
            log.warning("Could not close the database connection (%s).", redact_error(str(exc)))


def _fail(message: str) -> int:
    print(f"whydiff: error: {message}", file=sys.stderr)
    return 2


def _validation_failure(error: ValidationIssue) -> int:
    columns = ", ".join(repr(metadata(name, strict=True)) for name in error.catalog_columns)
    return _fail(f"{error.summary}: {columns}" if columns else error.summary)


def _interrupted() -> int:
    print("whydiff: interrupted", file=sys.stderr)
    return 130


def _tls_hint(side: str, *, hba: bool) -> None:
    flag = f"--allow-insecure-{side}"
    if hba:
        advice = (
            "Check pg_hba.conf for a rule that allows this TLS connection. "
            f"For a trusted local database configured to accept plaintext, use {flag}."
        )
    else:
        advice = f"Use sslrootcert=... or pass {flag} for a trusted local database."
    print(f"whydiff requires verified TLS by default. {advice}", file=sys.stderr)


def _connection_error(side: str, scheme: str) -> str:
    name = {
        "postgres": "PostgreSQL",
        "postgresql": "PostgreSQL",
        "greenplum": "Greenplum",
        "duckdb": "DuckDB",
    }.get(scheme, "database")
    return f"could not open the {side} {name} connection"


def _run(args: argparse.Namespace) -> int:
    configure_logging(_verbosity(args))
    try:
        rules = NormalizationRules(
            timestamp_precision=args.timestamp_precision,
            decimal_scale=args.decimal_scale,
            float_digits=args.float_digits,
            trim_strings=args.trim,
            case_insensitive=args.ignore_case,
        )
    except ValidationError as exc:
        if redacting():
            labels: dict[tuple[int | str, ...], str] = {
                ("timestamp_precision",): "--timestamp-precision",
                ("decimal_scale",): "--decimal-scale",
                ("float_digits",): "--float-digits",
            }
            flags = [
                labels[entry["loc"]]
                for entry in exc.errors(include_input=False, include_context=False)
                if entry["loc"] in labels
            ]
            return _fail(
                f"invalid comparison options ({', '.join(flags)})"
                if flags
                else "invalid comparison options"
            )
        # the fields that can fail are named like their options, so the message names the flag
        for err in exc.errors():
            flag = "--" + str(err["loc"][0]).replace("_", "-")
            print(f"whydiff: error: {flag}: {printable(redact_error(err['msg']))}", file=sys.stderr)
        return 2
    source_scheme = args.source.partition("://")[0].lower()
    target_scheme = args.target.partition("://")[0].lower()
    source_insecure = args.allow_insecure_source and source_scheme in POSTGRES_SCHEMES
    target_insecure = args.allow_insecure_target and target_scheme in POSTGRES_SCHEMES
    for side, scheme, opt_in in (
        ("source", source_scheme, args.allow_insecure_source),
        ("target", target_scheme, args.allow_insecure_target),
    ):
        if opt_in and scheme == "duckdb":
            log_event(log, WARNING, Event.IGNORE_TRANSPORT_OPT_IN, side)

    strict_connection_side = None
    connection_side: str | None = "source"
    options = {"statement_timeout": args.statement_timeout, "snapshot": not args.no_snapshot}
    try:
        with ExitStack() as stack:
            if source_scheme in POSTGRES_SCHEMES and not source_insecure:
                strict_connection_side = "source"
            source = _open_connection(
                args.source, "source", allow_insecure_transport=source_insecure, **options
            )
            stack.callback(_close_connection, source)
            target = source
            if (args.target, target_insecure) != (args.source, source_insecure):
                connection_side = "target"
                strict_connection_side = (
                    "target" if target_scheme in POSTGRES_SCHEMES and not target_insecure else None
                )
                target = _open_connection(
                    args.target, "target", allow_insecure_transport=target_insecure, **options
                )
                stack.callback(_close_connection, target)
            connection_side = strict_connection_side = None
            result = diff_tables(
                source,
                args.source_table,
                target,
                args.target_table,
                _split(args.key),
                columns=_split(args.columns) or None,
                exclude=_split(args.exclude),
                rules=rules,
                where=args.where,
                target_where=args.target_where,
                bucket_size=args.bucket_size,
                leaf_size=args.leaf_size,
                bisection_threshold=args.bisection_threshold,
                max_bisection_levels=0 if args.no_bisect else defaults.MAX_BISECTION_LEVELS,
                max_rows=args.max_rows,
                sample_limit=args.samples,
                count_duplicate_keys=args.count_duplicate_keys,
            )
    except KeyboardInterrupt:
        # running queries were cancelled and the connections closed on the way out
        return _interrupted()
    except _ConnectionInputError as exc:
        if not redacting():
            return _fail(str(exc))
        if connection_side is None:
            return _fail("comparison failed")
        scheme = source_scheme if connection_side == "source" else target_scheme
        return _fail(f"{_connection_error(connection_side, scheme)}: {exc.summary}")
    except Exception as exc:
        if redacting():
            if connection_side is None:
                if isinstance(exc, ValidationIssue):
                    return _validation_failure(exc)
                return _fail("comparison failed")
            scheme = source_scheme if connection_side == "source" else target_scheme
            code = _fail(_connection_error(connection_side, scheme))
            if strict_connection_side is not None and (match := _TLS_DIAGNOSTIC.search(str(exc))):
                _tls_hint(strict_connection_side, hba=bool(match["hba"]))
            return code
        message = str(exc)
        tls_match = _TLS_DIAGNOSTIC.search(message) if strict_connection_side is not None else None
        # Classify the original diagnostic, then mask it before rewriting advice.
        message = redact_error(message)
        if tls_match:
            message = _clarify_libpq_advice(message)
        print(f"whydiff: error: {printable(message)}", file=sys.stderr)
        if tls_match and strict_connection_side is not None:
            _tls_hint(strict_connection_side, hba=bool(tls_match["hba"]))
        if tls_match and log.isEnabledFor(DEBUG):
            trace = redact_error(traceback.format_exc()).rstrip()
            log.debug("traceback\n%s", _clarify_libpq_advice(trace))
        else:
            log.debug("traceback", exc_info=True)
        return 2
    code = 0 if result.status is Status.IDENTICAL else 1
    if redacting():
        report = project_report(result)
        output = (
            json.dumps(
                {**report.model_dump(mode="json"), "redacted": True},
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
            if args.json
            else _render_text(report, redacted=True)
        )
    else:
        report = _mask_report(result)
        output = report.model_dump_json(indent=2) if args.json else render_text(report)
    print(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
