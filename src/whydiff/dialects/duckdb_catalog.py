"""DuckDB catalog type descriptors, including nested and quoted parameters."""

from __future__ import annotations

import re
from collections.abc import Sequence

from whydiff.constants import FLOAT32_PRECISION, FLOAT64_PRECISION
from whydiff.model import (
    ArrayParams,
    CatalogColumn,
    DecimalParams,
    EnumParams,
    FloatParams,
    IntegerParams,
    MapParams,
    NativeFamily,
    NativeType,
    StructParams,
    TemporalParams,
    TextParams,
    TypeFamily,
    TypeSpec,
)

_WORD = re.compile(r"[^\W\d]\w*")
_NUMBER = re.compile(r"-?[0-9]+")
_TOKEN = re.compile(r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|[^\W\d]\w*|-?[0-9]+|[^\s]""")
_MAX_NESTING = 32
_SIGNED = {"TINYINT": 8, "SMALLINT": 16, "INTEGER": 32, "BIGINT": 64, "HUGEINT": 128}
_INTEGERS = {
    **{name: IntegerParams(bits) for name, bits in _SIGNED.items()},
    **{"U" + name: IntegerParams(bits, signed=False) for name, bits in _SIGNED.items()},
    "INT": IntegerParams(32),
}
_FLOATS = {
    "FLOAT": FLOAT32_PRECISION,
    "REAL": FLOAT32_PRECISION,
    "DOUBLE": FLOAT64_PRECISION,
    "DOUBLE PRECISION": FLOAT64_PRECISION,
}
_TIMESTAMPS = {
    "TIMESTAMP_S": 0, "TIMESTAMP_MS": 3, "TIMESTAMP": 6, "DATETIME": 6, "TIMESTAMP_NS": 9,
}  # fmt: skip
_SIMPLE: dict[str, TypeFamily | NativeFamily] = {
    "BOOLEAN": TypeFamily.BOOLEAN,
    "DATE": TypeFamily.DATE,
    "UUID": NativeFamily.UUID,
    "BLOB": NativeFamily.BINARY,
    "JSON": TypeFamily.OTHER,
}


class _TypeParser:
    def __init__(self, descriptor: str) -> None:
        self.descriptor = descriptor
        self.tokens = list(_TOKEN.finditer(descriptor))
        self.index = 0

    def _peek(self) -> str:
        return self.tokens[self.index].group() if self.index < len(self.tokens) else ""

    def _eat(self, expected: str) -> bool:
        if self._peek() != expected:
            return False
        self.index += 1
        return True

    def _expect(self, expected: str) -> None:
        if not self._eat(expected):
            raise ValueError(f"Expected {expected}")

    def _word(self) -> str:
        word = self._peek()
        if not _WORD.fullmatch(word):
            raise ValueError("Expected type or field name")
        self.index += 1
        return word

    def _quoted(self, quote: str) -> str:
        token = self._peek()
        if len(token) < 2 or not token.startswith(quote) or not token.endswith(quote):
            raise ValueError("Expected quoted value")
        self.index += 1
        return token[1:-1].replace(quote * 2, quote)

    def _integer(self, minimum: int, maximum: int) -> int:
        token = self._peek()
        if not _NUMBER.fullmatch(token):
            raise ValueError("Expected integer parameter")
        number = int(token)
        if not minimum <= number <= maximum:
            raise ValueError("Integer parameter out of range")
        self.index += 1
        return number

    def _native(self, first: int) -> NativeType:
        start = self.tokens[first].start()
        end = self.tokens[self.index - 1].end()
        return NativeType("duckdb", self.descriptor[start:end])

    def _base(self, first: int, depth: int) -> TypeSpec:
        parts = [self._word()]
        while _WORD.fullmatch(self._peek()):
            parts.append(self._word())
        name = " ".join(parts).upper()

        if name in {"DECIMAL", "NUMERIC"}:
            self._expect("(")
            precision = self._integer(1, 38)
            self._expect(",")
            scale = self._integer(0, precision)
            self._expect(")")
            return TypeSpec(
                TypeFamily.DECIMAL, self._native(first), DecimalParams(precision, scale)
            )
        if name in {"VARCHAR", "TEXT", "STRING", "CHAR", "CHARACTER VARYING"}:
            length = None
            if self._eat("("):
                length = self._integer(1, 2**31 - 1)
                self._expect(")")
            return TypeSpec(TypeFamily.TEXT, self._native(first), TextParams(length))
        if name == "ENUM":
            self._expect("(")
            labels = [self._quoted("'")]
            while self._eat(","):
                labels.append(self._quoted("'"))
            self._expect(")")
            return TypeSpec(NativeFamily.ENUM, self._native(first), EnumParams(tuple(labels)))
        if name == "MAP":
            self._expect("(")
            key = self.parse_type(depth + 1)
            self._expect(",")
            value = self.parse_type(depth + 1)
            self._expect(")")
            return TypeSpec(NativeFamily.MAP, self._native(first), MapParams(key, value))
        if name in {"STRUCT", "UNION"}:
            self._expect("(")
            fields = []
            while True:
                field = self._quoted('"') if self._peek().startswith('"') else self._word()
                fields.append((field, self.parse_type(depth + 1)))
                if not self._eat(","):
                    break
            self._expect(")")
            if name == "STRUCT":
                return TypeSpec(
                    NativeFamily.STRUCT, self._native(first), StructParams(tuple(fields))
                )
            return TypeSpec(TypeFamily.OTHER, self._native(first))

        native = self._native(first)
        if name in _INTEGERS:
            return TypeSpec(TypeFamily.INTEGER, native, _INTEGERS[name])
        if name in _FLOATS:
            return TypeSpec(TypeFamily.FLOAT, native, FloatParams(_FLOATS[name]))
        if name in _TIMESTAMPS:
            return TypeSpec(TypeFamily.TIMESTAMP, native, TemporalParams(_TIMESTAMPS[name]))
        if name in {"TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE"}:
            return TypeSpec(TypeFamily.TIMESTAMPTZ, native, TemporalParams(6))
        return TypeSpec(_SIMPLE.get(name, TypeFamily.OTHER), native)

    def parse_type(self, depth: int = 0) -> TypeSpec:
        if depth >= _MAX_NESTING:
            raise ValueError("Type nesting limit exceeded")
        first = self.index
        spec = self._base(first, depth)
        while self._eat("["):
            depth += 1
            if depth >= _MAX_NESTING:
                raise ValueError("Type nesting limit exceeded")
            length = None if self._peek() == "]" else self._integer(1, 100_000)
            self._expect("]")
            spec = TypeSpec(NativeFamily.ARRAY, self._native(first), ArrayParams(spec, length))
        return spec

    def parse(self) -> TypeSpec:
        spec = self.parse_type()
        if self._peek():
            raise ValueError("Unexpected token after type descriptor")
        return spec


def parse_type(
    descriptor: str, numeric_precision: object = None, numeric_scale: object = None
) -> TypeSpec:
    """Map a complete descriptor. Unrecognized or invalid types remain explicit."""
    native = NativeType("duckdb", descriptor)
    try:
        spec = _TypeParser(descriptor).parse()
    except ValueError:
        return TypeSpec(TypeFamily.OTHER, native, issue="invalid_type_descriptor")
    if isinstance(spec.params, DecimalParams) and (
        (numeric_precision is not None and numeric_precision != spec.params.precision)
        or (numeric_scale is not None and numeric_scale != spec.params.scale)
    ):
        return TypeSpec(TypeFamily.OTHER, native, issue="catalog_type_mismatch")
    return spec


def columns_from_rows(rows: Sequence[Sequence[object]]) -> list[CatalogColumn]:
    return [CatalogColumn(str(row[0]), parse_type(str(row[1]), row[2], row[3])) for row in rows]
