"""Core value types shared by dialects, connectors and the engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TypeFamily(StrEnum):
    """Database-independent group of column types.

    Normalization rules are defined per family, so a ``bigint`` in Postgres and
    a ``BIGINT`` in DuckDB hash to the same value.
    """

    INTEGER = "integer"
    DECIMAL = "decimal"
    FLOAT = "float"
    TEXT = "text"
    BOOLEAN = "boolean"
    DATE = "date"
    TIMESTAMP = "timestamp"
    TIMESTAMPTZ = "timestamptz"
    OTHER = "other"


TIMESTAMP_FAMILIES = (TypeFamily.TIMESTAMP, TypeFamily.TIMESTAMPTZ)

Row = tuple[str | None, ...]


@dataclass(frozen=True)
class Column:
    """Column projection used by the legacy comparison path."""

    name: str
    native_type: str
    family: TypeFamily
    scale: int | None = None  # declared scale for DECIMAL columns, if known
    # binary precision of FLOAT columns: 24 for single (real), 53 for double
    precision: int | None = None


class NativeFamily(StrEnum):
    """Recognized catalog families outside the legacy comparison model."""

    UUID = "uuid"
    BINARY = "binary"
    ENUM = "enum"
    ARRAY = "array"
    MAP = "map"
    STRUCT = "struct"


@dataclass(frozen=True, slots=True)
class NativeType:
    dialect: str
    descriptor: str
    identity: tuple[str, str] | None = None
    typmod: int | None = None


@dataclass(frozen=True, slots=True)
class IntegerParams:
    bits: int
    signed: bool = True


@dataclass(frozen=True, slots=True)
class DecimalParams:
    precision: int | None = None
    scale: int | None = None


@dataclass(frozen=True, slots=True)
class FloatParams:
    precision: int


@dataclass(frozen=True, slots=True)
class TextParams:
    length: int | None = None
    fixed_width: bool = False


@dataclass(frozen=True, slots=True)
class TemporalParams:
    fractional_digits: int


@dataclass(frozen=True, slots=True)
class EnumParams:
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ArrayParams:
    element: TypeSpec
    length: int | None = None


@dataclass(frozen=True, slots=True)
class MapParams:
    key: TypeSpec
    value: TypeSpec


@dataclass(frozen=True, slots=True)
class StructParams:
    fields: tuple[tuple[str, TypeSpec], ...]


@dataclass(frozen=True, slots=True)
class TypeSpec:
    """Immutable native type metadata, independent of the comparison plan."""

    family: TypeFamily | NativeFamily
    native: NativeType
    params: (
        IntegerParams
        | DecimalParams
        | FloatParams
        | TextParams
        | TemporalParams
        | EnumParams
        | ArrayParams
        | MapParams
        | StructParams
        | None
    ) = None
    domains: tuple[NativeType, ...] = ()
    issue: str | None = None


@dataclass(frozen=True, slots=True)
class CatalogColumn:
    """A discovered column, with native metadata only when it is readable."""

    name: str
    type_spec: TypeSpec | None
    readable: bool = True


@dataclass(frozen=True)
class TableRef:
    schema: str | None
    name: str

    @classmethod
    def parse(cls, value: str) -> TableRef:
        """Parse ``table`` or ``schema.table``; surrounding spaces are ignored."""
        parts = [part.strip() for part in value.split(".")]
        if len(parts) in (1, 2) and all(parts):
            return cls(schema=None, name=parts[0]) if len(parts) == 1 else cls(*parts)
        raise ValueError(f"Expected 'table' or 'schema.table', got {value!r}")

    def __str__(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema else self.name
