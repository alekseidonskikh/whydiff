"""The diff result. Serializes to JSON for CI and tooling."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from whydiff.normalize.rules import NormalizationRules


class Status(StrEnum):
    IDENTICAL = "identical"
    DIFFERENT = "different"


class TypeMismatch(BaseModel):
    column: str
    source_type: str
    target_type: str
    compared_as: str


class SchemaDiff(BaseModel):
    compared_columns: list[str]
    only_in_source: list[str] = Field(default_factory=list)
    only_in_target: list[str] = Field(default_factory=list)
    type_mismatches: list[TypeMismatch] = Field(default_factory=list)

    @property
    def differs(self) -> bool:
        return bool(self.only_in_source or self.only_in_target)


class RowCounts(BaseModel):
    source: int
    target: int


class BucketStats(BaseModel):
    total: int = Field(description="Buckets in the first pass.")
    differing: int = Field(description="Buckets whose checksums differ in the first pass.")
    bisection_levels: int = Field(default=0, description="Extra passes that split buckets.")
    segments: int = Field(default=0, description="Differing segments after bisection.")
    inspected: int = Field(default=0, description="Segments downloaded and compared.")
    rows_downloaded: int = Field(default=0, description="Rows fetched from both sides.")
    row_budget: int | None = Field(default=None, description="Row budget per side.")
    smallest_differing_segment: int | None = Field(
        default=None, description="Smallest differing segment's larger side, in rows."
    )


class ColumnChange(BaseModel):
    column: str
    rows_changed: int


class RowSample(BaseModel):
    kind: str  # "removed" | "added" | "changed" | "duplicated"
    key: dict[str, str | None]
    source: dict[str, str | None] | None = None
    target: dict[str, str | None] | None = None
    changed_columns: list[str] = Field(default_factory=list)
    source_count: int | None = None  # multiplicity for a duplicated sample
    target_count: int | None = None
    extra_copies: int | None = None  # surplus after matching and pairing


class Diagnosis(BaseModel):
    """A likely reason for some of the differences."""

    kind: str = Field(description="e.g. timezone, rounding, truncation, range, concentrated")
    scope: str = Field(description="changed, removed or added rows")
    column: str | None = None
    rows: int = Field(description="Rows or keys the finding explains, as specified by scope.")
    of_rows: int = Field(default=0, description="Rows or keys it was checked against.")
    message: str


class DiffResult(BaseModel):
    status: Status
    source: str
    target: str
    key: list[str]
    where: str | None = None
    target_where: str | None = Field(
        default=None, description="Filter for the target table, if it differs from where."
    )
    rules: NormalizationRules
    schema_diff: SchemaDiff
    counts: RowCounts
    buckets: BucketStats
    removed: int = 0
    added: int = 0
    changed: int = 0
    duplicated: int = Field(
        default=0, description="Extra copies of matched or paired rows on either side."
    )
    duplicated_source: int = 0
    duplicated_target: int = 0
    paired_duplicate_rows: int = Field(
        default=0, description="Changed pairs with multiple distinct residual rows on either side."
    )
    duplicate_keys_source: int = Field(default=0, description="Repeated keys in inspected rows.")
    duplicate_keys_target: int = Field(default=0, description="Repeated keys in inspected rows.")
    duplicate_key_rows_source_total: int | None = Field(
        default=None, description="Extra rows per native key across the filtered source table."
    )
    duplicate_key_rows_target_total: int | None = Field(
        default=None, description="Extra rows per native key across the filtered target table."
    )
    column_changes: list[ColumnChange] = Field(default_factory=list)
    samples: list[RowSample] = Field(default_factory=list)
    diagnoses: list[Diagnosis] = Field(default_factory=list)
    truncated: bool = Field(
        default=False,
        description="True when not every differing segment was inspected row by row.",
    )
    row_comparison: Literal["complete", "partial", "not_inspected"] | None = Field(
        default=None,
        description="Coverage of differing segments; partial counts cover inspected segments only.",
    )
    elapsed_seconds: float = 0.0
