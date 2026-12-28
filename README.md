# whydiff

Diff two tables, even in different databases, and get a guess at why they differ.

> [!WARNING]
> Pre-alpha (0.1.0.dev0). The engine works on PostgreSQL and DuckDB, with a
> PostgreSQL-based Greenplum connector. Greenplum is not covered by the current
> CI matrix. The package on PyPI only holds the name; install from git to try
> the code. The API and report format are not stable. Do not rely on this
> version for production checks.

whydiff compares schemas and data, including repeated keys, and tries to explain
why the results differ. It runs checksums in each database and downloads rows
from differing segments. Here is an illustrative excerpt of an orders diff
(not a benchmark):

```
$ whydiff diff postgresql://localhost/shop orders postgresql://localhost/shop orders_v2 --key id

source   postgres:orders
target   postgres:orders_v2
key      id

rows     200,000 vs 199,999  (-1)
buckets  63 of 100 differ
bisect   1 level -> 101 differing segments
fetched  12,913 rows

removed  2   (in source only)
added    1   (in target only)
changed  101
         created_at: 100 rows
         amount: 1 row

diagnosis
  created_at: shifted by exactly +03:00:00 -> likely a time zone mismatch  (100 of 100 changed)
  rows with a changed created_at all have id in 5000 .. 5099 (a contiguous range with no unchanged rows)  (100 of 100 changed)

examples
  - id='17'
  + id='300001'
  ~ id='42'  amount: '2.94' -> '2.95'
  ~ id='5000'  created_at: '2026-01-04T11:20:00.000000' -> '2026-01-04T14:20:00.000000'

DIFFERENT in 3.40s
```

The diagnosis is the main point of the project. For each changed column
whydiff looks at the pairs of old and new values and checks for common causes:
a constant time shift (a possible time zone mismatch), lost timestamp
precision, rounding, a unit change like x100, a constant offset, float noise,
trimmed, case-changed or truncated text, `''` vs `NULL`, values
set to `NULL` or filled in, flipped booleans, swapped columns. It also checks
whether the affected rows sit in one key range or time window, or share one
value of some column. Value patterns must cover at least 95% of the affected
rows and are not inferred from a single row. Concentration checks use their own
thresholds. A single observed extra copy is reported as a fact, not as evidence
of a repeated load. These findings are hypotheses, not proof of the cause.

## Try it

From a checkout, run `make setup` and `make demo-duckdb` to compare two tables
in a temporary DuckDB file without Docker. Run `make up` and `make demo-cross-db`
to compare the first six orders in the local PostgreSQL demo with DuckDB. Both
show one removed row, one added row, and a three-hour timestamp shift in two
rows. Pass `ARGS=-v` for progress on stderr or `ARGS=--json` for a JSON report.

Requires Python 3.11 or newer. There is no release yet, so install from git:

```bash
pip install "whydiff[postgres,duckdb] @ git+https://github.com/alekseidonskikh/whydiff"

whydiff diff postgresql://user@prod/db public.orders duckdb:///absolute/path/dev.duckdb main.orders --key id
whydiff diff SRC TABLE TGT TABLE -k id --exclude updated_at --where "created_at >= '2026-01-01'"
whydiff diff SRC TABLE TGT TABLE -k id --timestamp-precision 3 --trim --json
whydiff diff SRC TABLE TGT TABLE -k id -v     # progress on stderr
whydiff diff --help
```

`SRC` and `TGT` stand for connection URIs. Table names can be qualified with a
schema. Use `--key id,region` for a composite key; a key need not be unique.
`--columns` selects columns, `--exclude` skips them, and key columns are always
compared. `--where` applies to both sides unless `--target-where` is set.
Names are resolved exactly first, then by unambiguous case-insensitive match.

| Exit code | Meaning |
|-----------|---------|
| 0 | IDENTICAL under the current hash and normalization rules |
| 1 | DIFFERENT, even if the row comparison is incomplete |
| 2 | Error |
| 130 | Interrupted with Ctrl+C |

The report goes to stdout, logs and errors to stderr. `--json` writes a
`DiffResult` as JSON. Use `-v` for progress, `-vv` for SQL and query timings,
`-q` for errors only, or set `WHYDIFF_VERBOSITY` (-1, 0, 1 or 2).
For all connectors, a connection close failure after a completed comparison
produces a warning. The CLI still prints the report and returns the comparison's
exit code.

From Python:

```python
from contextlib import closing

from whydiff import connect, diff_tables, render_text

with closing(connect("postgresql://user@prod/db")) as source:
    with closing(connect("duckdb:///absolute/path/dev.duckdb")) as target:
        result = diff_tables(source, "public.orders", target, "main.orders", ["id"])

print(render_text(result))
print(result.model_dump_json(indent=2))
```

Connections passed to `diff_tables()` remain the caller's responsibility.
The CLI reuses one connection when the URIs and transport policies match. Separate
connections can execute queries in parallel. To read a JSON result in Python,
use `DiffResult.model_validate_json(text)` (import `DiffResult` from `whydiff`).

## Row budget and result coverage

`--max-rows` (default 1,000,000) limits downloaded rows **per side**, not bytes
or database scans. Only complete differing segments that fit both budgets are
inspected. Large segments can be skipped, even if they are the first segment.
`--no-bisect` disables splitting; `--bucket-size`, `--leaf-size` and
`--bisection-threshold` control segmentation.

The JSON field `row_comparison` describes coverage of differing segments:

| Value | Meaning |
|-------|---------|
| `complete` | All differing segments were inspected, or none differed |
| `partial` | Some differing segments were skipped |
| `not_inspected` | Differing segments exist but none fit the budget |

`truncated` is true in the last two cases. Row difference counters describe
only the inspected segments and can be zero even when a difference is known.
Diagnoses may be biased by the selected segments. Check coverage before using
row counts in a CI policy. `buckets` includes the budget, inspected segment
count, downloaded rows and smallest differing segment. The text report marks
an incomplete comparison and suggests a larger budget when nothing fits.

## Connections and sensitive data

- PostgreSQL connections and DuckDB database files opened by whydiff are
  read-only. A private DuckDB in-memory database is writable.
- `--where` and `--target-where` are trusted SQL expressions, not a sandbox.
  The filter check prevents several forms of statement escape but cannot stop
  a subquery from reading other tables. Use least-privilege database roles.
- Keep passwords out of command arguments. For PostgreSQL, use the libpq
  password file (`~/.pgpass` on Unix, with mode `0600`) or point `PGPASSFILE`
  to another password file. Named connections can use
  `postgresql:///?service=source` and `postgresql:///?service=target`.
  Define those names in `~/.pg_service.conf` or a file selected by
  `PGSERVICEFILE`, and let libpq obtain the password from the password file.
  `PGPASSWORD` is supported by libpq, but process environments may be visible
  to other processes.
- Only the CLI collects credentials for the current invocation, including
  credentials that libpq exposes through the driver. It masks passwords in
  recognized URI and DSN fields (including `sslpassword`) of any length.
  In argument parsing errors, driver diagnostics and tracebacks, it masks
  known passwords of any length, including matches inside longer strings.
  This may hide parts of a diagnostic, such as a path that contains a password.
  In progress logs, row samples and diagnoses, it masks known passwords at
  token boundaries if they have at least eight characters before encoding.
  Short unlabelled passwords can appear in those values.
  Progress logs keep dialect labels and URI schemes visible even if they match
  a known password. This also applies to the PostgreSQL username and database
  in the URI's authority and path.
  The CLI also masks known credentials of any length at token boundaries
  in string literals in displayed SQL and sends the original SQL to the
  database. Counts, names and diagnostic statistics keep their original
  values. Encode a slash in a URI password as `%2F`. Process arguments remain
  visible to the operating system.
- Argument parsing errors hide URI-shaped inputs in full. Before opening a
  PostgreSQL or Greenplum connection, whydiff validates the connection string
  with libpq and checks each explicit URI port. The CLI identifies the source
  or target for input errors and omits the URI, parser message and traceback.
  Driver diagnostics for connection failures keep known credentials masked.
  Percent-encode reserved characters in URI passwords so libpq can identify
  the credential fields.
- By default each PostgreSQL connection uses a read-only REPEATABLE READ
  transaction until it is closed. Separate connections do not share one
  snapshot. Long transactions can hold back vacuum; prefer a replica or use
  `--statement-timeout` to limit individual queries. `--no-snapshot` allows
  the data seen by later queries to change.
### Value-free CLI output

The default report can include normalized row values, filters and details about
individual differences. Diagnoses can quote values at INFO, and DEBUG can show
SQL. `--samples 0` removes only examples. Credential masking alone leaves
arbitrary data values visible.

Use `--redact` to hide values throughout whydiff's CLI output. It works with
text and JSON, at every verbosity, including with `--samples 0`.

```bash
whydiff diff duckdb:///source.duckdb main.orders duckdb:///target.duckdb main.orders --key id
whydiff diff duckdb:///source.duckdb main.orders duckdb:///target.duckdb main.orders --key id --redact
whydiff diff duckdb:///source.duckdb main.orders duckdb:///target.duckdb main.orders --key id --redact --json -vv
```

| Output | With `--redact` |
|---|---|
| Report format | Text marks the report as redacted. JSON keeps the usual fields and adds `"redacted": true`. |
| Counts and coverage | Status, row and duplicate counts, bucket statistics, coverage, normalization rules and elapsed time remain visible. |
| Metadata | Backend labels and table, schema, column and key column names remain visible. Dynamic names use the usual masking for URI and DSN passwords and long known credentials at word boundaries. Exact matches to known credentials are hidden at any length. Types use allow-listed labels and numeric parameters. Other descriptors appear as `[redacted]`. |
| Filters and examples | Each supplied filter, including an empty one, appears as `"[redacted]"`. Absent filters stay `null` in JSON. The `samples` array is empty. |
| Diagnoses | Category, scope, column and counts remain visible. Messages use fixed text without values or hypothesis parameters. Unknown categories and scopes appear as `unknown`. |
| Progress and errors | Logs can show query stages, sides, times and counts. Validation errors can name the relevant option and affected columns confirmed by the catalog, with credentials masked. For missing columns, they report the count. Driver failures use fixed descriptions, including a TLS hint when whydiff recognizes the failure. SQL text, connection URIs and paths, driver messages and tracebacks are omitted. |

Safe type labels include standard `DECIMAL` and `NUMERIC` with precision
and optional scale, character types with a positive length, and
`TIMESTAMP` with precision and an optional time zone qualifier. These
parameters use ASCII digits. Descriptors such as `ENUM` and `STRUCT`
remain hidden.

The report still contains exact aggregates and identifiers. Names and counts
for small groups can reveal sensitive information. Review the output before
sharing it.

Redaction controls only whydiff's CLI output. Queries still run with the
original filters, and compared values can still be read and held in memory or
spilled to disk. Process arguments, database files and logs written directly
by servers, drivers or other software are outside this boundary. Filters
remain trusted SQL. Python applications receive the full `DiffResult` and
manage their own logging, error handling and serialization.

In both output modes, a failure to write or flush a log record can drop that
record. whydiff's handlers omit Python logging's fallback traceback.

### DuckDB connections

`connect("duckdb://...")` and `DuckDBConnector(path)` open and own a connection.
Use an existing local DuckDB file, opened read-only, or `:memory:` for a private
writable database. whydiff checks the file format before the driver can load a
storage extension. CSV and Parquet require a separate source mode. Use
`with DuckDBConnector(path) as conn:` or call `close()` when finished. Reuse one
connector to compare tables in the same database. A second managed connection
to the same open file can be rejected because DuckDB shares instance settings.
Keep the managed instance exclusive to whydiff and close any caller-created
cursors before closing its connector.
If the `with` block and closing the connector both raise, the original exception
keeps propagating with the close failure attached as a note.

By default, each `diff_tables()` call starts a transaction on each managed
DuckDB connection before reading the catalog. All reads on that connection use
its snapshot. whydiff rolls back the transaction when it finishes reading,
including after a query failure or interruption. A new comparison takes a new
snapshot. Separate connections have independent snapshots. Use `--no-snapshot`
in the CLI or `snapshot=False` when opening a managed connector to allow data
to change between queries. Leave manual transaction control to the connector
when using managed snapshots.

During setup whydiff loads ICU, installing it if needed, then disables external
access and locks configuration. Installing ICU may need network access.
When ICU loads, the session uses UTC. If ICU is unavailable, comparisons of
time-zone-aware timestamps fail with the load and fallback diagnostics.
DuckDB can spill to a private temporary directory that whydiff creates and
removes after closing the managed connection. If a managed connector is left
open, it also attempts cleanup when Python collects it. Failures during that
cleanup use fixed warnings in both output modes and omit exception details
and paths.
DuckDB can still allow SQL access to the spill directory and the database's own
files. Arbitrary external files and URLs are outside those exceptions. Use
trusted database files and filters. These settings are not a sandbox for
arbitrary SQL, extensions, UDFs or other connections in the process. When
sharing an instance under your application's control, use borrowed mode.

To migrate code that already opens its own DuckDB connection, pass
`trusted_connection=True` explicitly. The caller manages settings, the snapshot
and closing the raw connection. The wrapper's `close()` leaves the raw handle
open, and `snapshot` applies only to managed connectors. The caller also
keeps the borrowed connection exclusive to the comparison while it runs. Query
errors and interrupts can affect a borrowed transaction according to DuckDB's
rules. Use one wrapper when both sides use the same connection.

```python
from contextlib import closing

import duckdb
from whydiff import diff_tables
from whydiff.connectors.duckdb import DuckDBConnector

with closing(duckdb.connect("comparison.duckdb", read_only=True)) as raw:
    raw.execute("BEGIN TRANSACTION")
    try:
        with DuckDBConnector(connection=raw, trusted_connection=True) as conn:
            result = diff_tables(conn, "orders", conn, "orders_v2", ["id"])
    finally:
        raw.execute("ROLLBACK")
```

### PostgreSQL and Greenplum transport

By default, whydiff sets `sslmode=verify-full` and `gssencmode=disable` before
connecting. This applies to every TCP address, including loopback and every
host in a list. A TLS failure never causes a retry with a weaker policy.
Disabling GSSAPI transport encryption still allows GSSAPI authentication.

The CLI adds a hint when it recognizes an English TLS diagnostic from libpq or
the server. With localized diagnostics, the driver message may be the only
detail shown. If PostgreSQL reports that no `pg_hba.conf` rule matches a TLS
connection, check the server's access rules for that connection.

| libpq mode | TLS | Certificate chain | Hostname |
|---|---|---|---|
| `verify-full` | Required | Verified | Verified |
| `verify-ca` | Required | Verified | Unchecked |
| `require` | Required | Verified if a root CA file is present | Unchecked |

Use the DNS name in the server certificate. If you also set `hostaddr`,
libpq connects to that address and verifies the name from `host`. Set
`sslrootcert` to a trusted CA file, set `PGSSLROOTCERT`, or install the CA
as `~/.postgresql/root.crt`. Client certificate options such as `sslcert`
and `sslkey` are handled by libpq. With libpq 16 or later, use
`sslrootcert=system` to trust the system CA store, for example when your
cloud database uses a publicly trusted certificate.

For example, define a service in `~/.pg_service.conf` (or use `PGSERVICEFILE`):

```ini
[warehouse]
host=db.example.com
dbname=warehouse
user=reader
sslrootcert=/path/to/warehouse-ca.pem
```

```bash
whydiff diff 'postgresql:///?service=warehouse' public.orders \
  duckdb:///absolute/path/dev.duckdb main.orders --key id
```

The strict transport settings take precedence over service and environment
defaults. whydiff rejects a conflicting transport setting explicitly present
in a URI or DSN, including when that input selects a Unix-domain socket.
This input rule is conservative. On an actual Unix-domain socket, libpq
ignores the TLS and GSSAPI encryption modes, so the connection has no TLS
guarantee.

For the local Docker demo, opt in on each PostgreSQL side that needs the
exception. Use `--allow-insecure-source` for the source and
`--allow-insecure-target` for the target. In Python, pass
`allow_insecure_transport=True` to `connect()` or `PostgresConnector`.
For the command below, set a password file entry for the demo user `whydiff`.
`make demo` uses the credentials from the local demo configuration.

```bash
whydiff diff postgresql://whydiff@localhost:5433/whydiff public.orders \
  postgresql://whydiff@localhost:5433/whydiff public.orders_v2 --key id \
  --allow-insecure-source --allow-insecure-target
```

The exception uses the transport settings resolved by libpq, including any
configured `verify-full`. It logs TLS use at INFO (`-v`) when the effective
`sslmode` is `verify-full`. It warns when TLS is used with a different or
unknown mode, when the connection is unencrypted, or when encryption cannot
be confirmed.
The CLI warns if one of these flags is passed for a DuckDB connection.
Compared with C1, a PostgreSQL TCP setup that relied on plaintext or a weaker
TLS mode now needs a trusted CA and matching server name or an explicit
exception. Strict mode requires libpq 12 or later and TLS support for TCP.
Greenplum uses the same policy with the client libpq loaded by psycopg.
Check TLS support and certificate configuration on the Greenplum server.
Greenplum is outside the current integration matrix.

## Repeated keys

A key can appear more than once. whydiff first matches identical normalized
rows, counting each copy. If a row occurs on both sides but with different
multiplicities, the extra copies are counted as `duplicated`, with separate
counts for source and target. The remaining rows with the same key are paired
in sorted order (NULL first, then normalized text), and count as `changed`.
Extra copies of a row already paired as changed also count as `duplicated`.
Rows that were never matched or paired count as `removed` or `added`, even
if they repeat. These pairs describe a diff, not the actual history of updates.
After matching identical rows, if either side has several distinct remaining
values for a key, value-pattern diagnoses omit ambiguous pairs and their
unpaired rows. Duplicate samples show the original multiplicities and the
number of extra copies separately.

For one key, with A and B denoting distinct normalized rows:

| Source | Target | Result |
|--------|--------|--------|
| A, A | A | 1 extra source copy |
| A, A | B | 1 changed, 1 extra source copy |
| A, A | B, B, B | 2 changed, 1 extra target copy |
| A, A | no rows | 2 removed |
| Common, A | Common, B | 1 changed |

Duplicate-key diagnoses can suggest SCD2 history when rows resemble disjoint
validity intervals. There is no dedicated SCD2 comparison mode yet.

The `duplicate_keys_source` and `duplicate_keys_target` JSON fields count
keys that repeat in the inspected segments, not the whole table. To check for
extra rows per key across both filtered tables, including equal segments, use
`--count-duplicate-keys` (Python: `count_duplicate_keys=True`). This adds one
aggregate query per side and uses the database's native key grouping, including
NULL keys. The totals (`duplicate_key_rows_source_total` and
`duplicate_key_rows_target_total`) may differ from duplicate counts after
normalization. They are null in JSON unless requested.
Equal tables can have duplicates; the extra scan does not change the verdict.
If the download budget prevents inspection, row counts and diagnoses remain
incomplete even with this flag.

## How it works

1. Match columns and harmonize their type families. Unmatched selected columns
   affect the verdict; type mismatches are reported separately and do not
   by themselves make the result DIFFERENT.
2. Normalize values to canonical strings. For example, `1.50` equals `1.5`
   but `1.2e-7` does not normally equal `3.4e-7`. Encode NULL separately from
   text, and prefix non-NULL values with their byte lengths. Use the first
   60 bits of MD5 as the row hash, and bucket rows by their key hash.
3. Each database returns row counts and sums of row hashes per bucket. Sums
   are compared modulo 2^64 and do not depend on row order.
4. Split large differing buckets into 32 children per level by default.
   Stop when segments are small enough (64 rows), another scan would save
   too little download (10,000 rows), the last split did not isolate the
   differences, or the level limit (4) or hash space is reached.
5. Download normalized rows from complete selected segments and compare
   them by key as multisets. Check fetched row counts against the earlier
   checksums; this can detect count changes, not all concurrent updates.
6. Diagnose differences using those rows. Unchanged rows from the same
   segments are the baseline, which may not represent the whole table.

SQL normalization and hashing are tested against a Python reference. The
current implementation is not an exact cross-database comparison:

- Matching checksums are probabilistic, not proof of equality.
- No rounding is requested by default, but type harmonization can lose
  precision (for example, REAL vs DOUBLE compares at single precision).
  Timestamp normalization currently keeps at most six fractional digits.
  The current normalization can also lose the era of dates before the
  common era and the sub-microsecond precision of nanosecond timestamps.
- On DuckDB 2.0.1, the public comparison can fail for `TIMESTAMP_S` and
  `TIMESTAMP_MS`. Its `strftime` call implicitly converts them to
  `TIMESTAMP_NS`, whose range is narrower. Dates such as `1600-01-01` and
  `9999-12-31` are valid in the source types and exceed that range.
- Comparisons involving DuckDB 2.0.1 can report equal decimal values as
  different when a `DECIMAL(p,p)` column is compared with another decimal
  type or a PostgreSQL column. The database text can differ by a leading
  zero. Without rounding, the current normalization can also produce an
  empty token for zero in a DuckDB `DECIMAL(p,p)` column.
- Equal `DOUBLE` values in PostgreSQL and DuckDB can produce a false
  `DIFFERENT` because the databases can render the same binary64 value
  as different decimal strings.
- `--decimal-scale`, `--float-digits`, `--timestamp-precision`, `--trim` and
  `--ignore-case` change the meaning of equality. Key values are normalized
  too; there is not yet a separate strict key policy.
- Unrecognized type families use database text representations. Their
  semantic equivalence is not guaranteed. Older PostgreSQL-based servers
  and SQL_ASCII databases also have documented normalization limitations.

## Plans

The roadmap below is planned work, not a list of supported features or release
commitments. The current priority is correctness and security of the existing
engine before adding new strategies and sources.

The internal v2 numeric work pins SQL primitive resolution for PostgreSQL and
DuckDB. The public comparison uses the normalization and hash described above.
[PR #64](https://github.com/alekseidonskikh/whydiff/pull/64)

D3c adds internal canonical forms for native UUIDs, binary values, and enum
labels. Reviewed PostgreSQL and DuckDB builds have separate SQL and transport
evidence for UUIDs and enums. PostgreSQL enum canonicalization uses server
UTF-8, and exact enum transport also requires client UTF-8. Binary capability
confirmation depends on the planned size checks.
[PR #65](https://github.com/alekseidonskikh/whydiff/pull/65)

D4 adds internal canonical forms and exact transport for native dates, wall
times, and UTC instants on reviewed PostgreSQL and DuckDB builds. It covers
extended years and keeps all nine digits of DuckDB nanosecond timestamps.
The v2 temporal projections are available for isolated use in the type
planner and are pending integration with the public comparison.

| Version | Focus |
|---------|-------|
| 0.1 | Harden PostgreSQL/Greenplum and DuckDB comparison: strict keys, type planning, hash guarantees, resource limits, connection/report security and release tests |
| 0.2 | ClickHouse and Snowflake, SCD2 and incremental windows, tolerances, streaming/export, batch profiles and CI policies, dbt Core integration, run history and Prometheus/Grafana monitoring |
| 0.3 | More types and diagnoses, keyless comparison, watch/CDC, dbt DAG diagnostics, OpenTelemetry, orchestration integrations and further databases |
| 1.0 | Stable Python API and report contracts, documentation and connector plugins |

A same-database join strategy and Parquet/CSV sources are candidates for 0.1
or 0.2 depending on readiness. Future result materialization is opt-in and
separate from read-only comparisons. User-operated monitoring is optional;
product telemetry sent to the developer is not planned.

## Development

Python runs on your machine through [uv](https://docs.astral.sh/uv/).
PostgreSQL runs in Docker; DuckDB runs in the Python process.

```bash
make setup      # .venv with dev dependencies, .env from .env.example
make up         # Postgres 16 on localhost:5433, with demo data
make test       # all tests, including Postgres
make test-fast  # without PostgreSQL tests
make demo       # diff the demo tables orders and orders_v2
make demo-api   # same diff through the Python API
make demo-duckdb    # small DuckDB-only diff in a temporary file
make demo-cross-db  # small PostgreSQL-to-DuckDB diff (needs make up)
make lint       # Ruff lint and format checks, strict mypy, Pyright
make            # list all targets
```

Run `make lint` locally for the same static checks as CI. Pyright checks
`src`, `tests`, and `examples` in standard mode against Python 3.11. The
`pyright[nodejs]` dev dependency installs Node.js from `uv.lock` on platforms
with a supported wheel.
Make targets that use uv require the committed lockfile to be up to date.

Tests are organized by responsibility:

```text
tests/
  unit/          # components, reference normalization, diagnosis, CLI contract
  integration/   # database connectors, engine, cross-database and SQL parity
  helpers.py     # shared test data and table builders
  backends.py    # writable test connectors
  conftest.py    # fixtures and required backend checks
```

```bash
uv run pytest tests/unit
uv run pytest tests/integration
uv run pytest tests/unit/engine
uv run pytest -m "not postgres"
```

Unit tests include an independent multiset oracle, hand-written regression
cases and Hypothesis-generated mutations. Integration tests use PostgreSQL
and DuckDB. Cross-database cases carry both database markers.

Without make: `uv sync --locked --group dev`, `docker compose up -d --wait`,
then `uv run pytest` with `WHYDIFF_TEST_PG_URI` set as in `.env.example`.
The transport tests also start two temporary loopback PostgreSQL instances
with synthetic credentials and generate a test CA with OpenSSL. Install
`openssl` and PostgreSQL server binaries (`postgres`, `initdb`, `pg_ctl`).
Set `WHYDIFF_TEST_PG_BIN` to their directory if `pg_config --bindir` does not
select it. Run the tests as an unprivileged user.

Missing backends or TLS test tools cause local integration tests to skip,
with reasons shown. CI uses Python 3.11 and 3.14, PostgreSQL 16 and DuckDB,
and sets `WHYDIFF_REQUIRE_BACKENDS=1` to make missing drivers, the ordinary
PostgreSQL URI or TLS tools fail the run. The same setting requires a reviewed
database build for the positive TEXT key planner tests. Compose pins the same
reviewed PostgreSQL image as the CI workflow for local acceptance runs.
`make reset` wipes the database volume and re-runs the init scripts.

## License

MIT
