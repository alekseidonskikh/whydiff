"""Read counts, checksums and bounded rows from one table."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from whydiff.connectors.base import Connector, run_query
from whydiff.constants import CHECKSUM_MODULUS, IDS_PER_QUERY
from whydiff.engine.segments import _Segment
from whydiff.model import Column, Row, TableRef
from whydiff.normalize.rules import NormalizationRules

T = TypeVar("T")


def _chunks(items: Sequence[T], size: int) -> Iterable[Sequence[T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


@dataclass(frozen=True)
class _Side:
    """One table to compare, with its columns resolved and harmonized."""

    name: str  # "source" or "target", for logs
    conn: Connector
    table: TableRef
    keys: list[Column]
    columns: list[Column]  # keys + compared values, for checksums
    values: list[Column]  # compared values only, for downloaded rows
    where: str | None

    def count(self) -> int:
        sql = self.conn.dialect.count_query(self.table, self.where)
        return int(run_query(self.conn, sql, f"{self.name} count")[0][0])

    def checksums(
        self, rules: NormalizationRules, modulus: int, parent: tuple[int, Sequence[int]] | None
    ) -> dict[int, tuple[int, int]]:
        d = self.conn.dialect
        result: dict[int, tuple[int, int]] = {}
        parents: Iterable[tuple[int, Sequence[int]] | None] = (
            [None]
            if parent is None
            else [(parent[0], ids) for ids in _chunks(parent[1], IDS_PER_QUERY)]
        )
        for p in parents:
            sql = d.segment_checksums_query(
                self.table, self.keys, self.columns, rules, modulus, self.where, p
            )
            rows = run_query(self.conn, sql, f"{self.name} checksums % {modulus}")
            result.update({int(b): (int(n), int(h) % CHECKSUM_MODULUS) for b, n, h in rows})
        return result

    def duplicate_key_rows(self) -> int:
        """Extra rows per native key over the filtered table, including NULL keys."""
        d = self.conn.dialect
        keys = ", ".join(d.quote_ident(c.name) for c in self.keys)
        where = f" where ({self.where})" if self.where else ""
        sql = (
            f"select coalesce(sum(n - 1), 0) from (select count(*) as n "
            f"from {d.table_sql(self.table)}{where} group by {keys}) grouped"
        )
        return int(run_query(self.conn, sql, f"{self.name} duplicate key rows")[0][0])

    def rows(self, rules: NormalizationRules, segments: Sequence[_Segment]) -> list[Row]:
        d = self.conn.dialect
        by_modulus: dict[int, list[_Segment]] = {}
        for seg in segments:
            by_modulus.setdefault(seg.modulus, []).append(seg)
        rows: list[Row] = []
        for modulus, group in sorted(by_modulus.items()):
            for chunk in _chunks(group, IDS_PER_QUERY):
                ids = [seg.id for seg in chunk]
                expected = sum(
                    seg.source_size if self.name == "source" else seg.target_size for seg in chunk
                )
                sql = d.segment_rows_query(
                    self.table, self.keys, self.values, rules, modulus, ids, self.where
                )
                label = f"{self.name} rows % {modulus}"
                fetched: Sequence[Sequence[Any]]
                if expected == 0:
                    # LIMIT 0 would hide a newly inserted row. Fetch only a count.
                    count_sql = f"select count(*) from ({sql} limit 1) bounded"
                    count = run_query(self.conn, count_sql, label)
                    changed = int(count[0][0]) != 0
                    fetched = []
                else:
                    # Count one extra row in the database without downloading it.
                    sql = (
                        "select bounded.*, count(*) over () "
                        f"from ({sql} limit {expected + 1}) bounded limit {expected}"
                    )
                    fetched = run_query(self.conn, sql, label)
                    changed = len(fetched) != expected or (
                        bool(fetched) and int(fetched[0][-1]) != expected
                    )
                if changed:
                    raise RuntimeError(
                        f"{self.name} row count changed since checksums; "
                        "the table may have changed or the filter may be non-deterministic. "
                        "Use a consistent snapshot (without --no-snapshot) and a stable filter"
                    )
                rows.extend(tuple(None if v is None else str(v) for v in r[:-1]) for r in fetched)
        return rows
