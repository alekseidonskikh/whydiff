"""Canonicalize native Python numeric values independently of SQL."""

from __future__ import annotations

import math
import struct
from decimal import ROUND_HALF_UP, Context, Decimal

from whydiff.engine.planner import CanonicalForm
from whydiff.normalize.rules import PlanNormalizationRules

NativeNumber = int | Decimal | float | None


def canonical_decimal(value: int | Decimal, scale: int | None = None) -> str:
    """Preserve native precision and round without the caller's Decimal context."""
    if type(value) is int:
        return str(value)
    if not isinstance(value, Decimal):
        raise TypeError("Expected a native integer or Decimal")
    if not value.is_finite():
        return "NaN" if value.is_nan() else str(value)
    exponent = value.as_tuple().exponent
    assert isinstance(exponent, int)
    if scale is not None and exponent < -scale:
        # A carry can add one integral digit, even at the native type's limit.
        context = Context(prec=max(value.adjusted() + scale + 2, 1), rounding=ROUND_HALF_UP)
        value = context.quantize(value, Decimal((0, (1,), -scale)))
    if value.is_zero():
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def canonical_float(value: float, digits: int | None = None) -> str:
    """Use binary64 bits or round its independent shortest decimal."""
    if type(value) is not float:
        raise TypeError("Expected a binary float widened exactly to binary64")
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "-Infinity" if value < 0 else "Infinity"
    if value == 0:
        return "0"
    if digits is None:
        return struct.pack(">d", value).hex()
    rounded = Context(prec=digits, rounding=ROUND_HALF_UP).create_decimal(repr(value))
    sign, coefficient, exponent = rounded.as_tuple()
    assert isinstance(exponent, int)
    raw = "".join(map(str, coefficient))
    stripped = raw.rstrip("0")
    prefix = "-" if sign else ""
    return f"{prefix}{stripped}e{exponent + len(raw) - len(stripped)}"


def canonical_numeric(
    value: NativeNumber, form: CanonicalForm, rules: PlanNormalizationRules
) -> str | None:
    if form is CanonicalForm.EXACT_DECIMAL:
        if value is None:
            return None
        if isinstance(value, (int, Decimal)):
            return canonical_decimal(value, rules.decimal_scale)
        raise TypeError("Expected an exact native numeric value")
    if form in (CanonicalForm.FLOAT64_BITS, CanonicalForm.FLOAT64_ROUNDED):
        if (form is CanonicalForm.FLOAT64_ROUNDED) != (rules.float_digits is not None):
            raise ValueError("FLOAT form and rounding options disagree")
        if value is None:
            return None
        if isinstance(value, float):
            return canonical_float(value, rules.float_digits)
        raise TypeError("Expected a native float")
    raise ValueError("Unsupported numeric canonical form")
