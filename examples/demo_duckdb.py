"""Compare a small DuckDB fixture with DuckDB or the local PostgreSQL demo."""

from __future__ import annotations

import argparse
import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from whydiff.cli import main as whydiff_main


def prepare_database(path: Path) -> None:
    # Match the first six order timestamps in docker/postgres/init/02-demo.sql.
    with closing(duckdb.connect(str(path))) as conn:
        conn.execute("""
            create table orders as
            select id::integer as id,
                   timestamptz '2026-01-01 00:00:00+00' + id * interval '1 minute' as created_at
            from range(1, 7) as rows(id);

            create table orders_v2 as
            select id,
                   case when id in (2, 3) then created_at + interval '3 hours'
                        else created_at end as created_at
            from orders where id <> 1
            union all
            select 7, timestamptz '2026-01-01 00:07:00+00';
        """)


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("source", choices=["duckdb", "postgres"])
    args, diff_args = parser.parse_known_args()

    with TemporaryDirectory(prefix="whydiff-demo-") as directory:
        path = Path(directory) / "orders.duckdb"
        prepare_database(path)
        duckdb_uri = f"duckdb://{path}"
        source_uri, source_table = duckdb_uri, "main.orders"
        options: list[str] = []
        if args.source == "postgres":
            source_uri = os.environ.get("WHYDIFF_PG_URI", "")
            if not source_uri:
                parser.error("set WHYDIFF_PG_URI to the local PostgreSQL demo database")
            source_table = "public.orders"
            options = [
                "--allow-insecure-source",
                "--where", "id between 1 and 6",
                "--target-where", "id between 1 and 7",
            ]  # fmt: skip

        code = whydiff_main([
            "diff", source_uri, source_table, duckdb_uri, "main.orders_v2",
            "--key", "id", "--columns", "created_at", *options, *diff_args,
        ])  # fmt: skip
    # Differences are expected. Forward connection errors and interrupts to make.
    return 0 if code == 1 else code


if __name__ == "__main__":
    raise SystemExit(main())
