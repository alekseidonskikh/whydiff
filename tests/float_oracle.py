"""Independent exact-interval oracle for binary64 round-trip decimal rendering."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal
from fractions import Fraction

_MAX_FINITE_BITS = 0x7FEF_FFFF_FFFF_FFFF
_POW10 = tuple(10**n for n in range(350))
_CONTEXTS = {digits: Context(prec=digits, rounding=ROUND_HALF_UP) for digits in range(1, 18)}


def float64(bits: int) -> float:
    return float(struct.unpack(">d", bits.to_bytes(8, "big"))[0])


def float32(bits: int) -> float:
    return float(struct.unpack(">f", bits.to_bytes(4, "big"))[0])


def bits64(value: float) -> int:
    return int.from_bytes(struct.pack(">d", value), "big")


@dataclass(frozen=True)
class Interval:
    lower: int
    center: int
    upper: int
    denominator: int
    closed: bool


def rounding_interval(value: float) -> Interval:
    """Get exact dyadic bounds using the adjacent floats, independently of SQL."""
    value = abs(value)
    bits = bits64(value)
    assert 0 < bits <= _MAX_FINITE_BITS
    prev = math.nextafter(value, 0).as_integer_ratio()
    center = value.as_integer_ratio()
    # IEEE overflow for nearest-even starts half an ULP past the last finite value.
    nxt = (
        (1 << 1024, 1)
        if bits == _MAX_FINITE_BITS
        else math.nextafter(value, math.inf).as_integer_ratio()
    )
    den = max(prev[1], center[1], nxt[1])
    center_n = center[0] * (den // center[1])
    return Interval(
        center_n + prev[0] * (den // prev[1]),
        2 * center_n,
        center_n + nxt[0] * (den // nxt[1]),
        2 * den,
        not bits & 1,
    )


def decimal_order(numerator: int, denominator: int) -> int:
    estimate = len(str(numerator)) - len(str(denominator))
    if estimate >= 0:
        below = numerator < denominator * _POW10[estimate]
    else:
        below = numerator * _POW10[-estimate] < denominator
    return estimate - int(below)


def coefficient_at_scale(interval: Interval, digits: int, exponent: int) -> int | None:
    den = interval.denominator * (_POW10[exponent] if exponent >= 0 else 1)
    mul = _POW10[-exponent] if exponent < 0 else 1
    lower, lower_rem = divmod(interval.lower * mul, den)
    upper, upper_rem = divmod(interval.upper * mul, den)
    lower += bool(lower_rem) or not interval.closed
    upper -= not upper_rem and not interval.closed
    lower = max(lower, _POW10[digits - 1])
    upper = min(upper, _POW10[digits] - 1)
    if lower > upper:
        return None
    nearest, rem = divmod(interval.center * mul, den)
    nearest += 2 * rem > den or (2 * rem == den and nearest % 2 != 0)
    return min(max(nearest, lower), upper)


def shortest(value: float) -> str:
    """Search decimal lattices over the exact interval, without a native formatter."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "-Infinity" if value < 0 else "Infinity"
    if value == 0:
        return "0"
    interval = rounding_interval(value)
    first = decimal_order(interval.lower, interval.denominator)
    last = decimal_order(interval.upper, interval.denominator)
    for digits in range(1, 18):
        candidates = []
        for order in range(first, last + 1):
            exponent = order - digits + 1
            coefficient = coefficient_at_scale(interval, digits, exponent)
            if coefficient is not None:
                candidates.append((coefficient, exponent))
        if not candidates:
            continue
        if len(candidates) == 1:
            coefficient, exponent = candidates[0]
        else:
            center = Fraction(interval.center, interval.denominator)

            def distance(pair: tuple[int, int], center: Fraction = center) -> tuple[Fraction, int]:
                coeff, exp = pair
                decimal = (
                    Fraction(coeff * _POW10[exp]) if exp >= 0 else Fraction(coeff, _POW10[-exp])
                )
                return abs(decimal - center), coeff % 2

            coefficient, exponent = min(candidates, key=distance)
        return ("-" if value < 0 else "") + f"{coefficient}e{exponent}"
    raise AssertionError(f"No decimal round-trips for {value.hex()}")


def decimal_token(value: Decimal) -> str:
    if not value.is_finite():
        return "NaN" if value.is_nan() else str(value)
    if value.is_zero():
        return "0"
    parts = value.as_tuple()
    exponent = parts.exponent
    assert isinstance(exponent, int)
    raw = "".join(map(str, parts.digits))
    digits = raw.rstrip("0")
    return ("-" if parts.sign else "") + f"{digits}e{exponent + len(raw) - len(digits)}"


def half_up(shortest_text: str, digits: int) -> str:
    return decimal_token(_CONTEXTS[digits].create_decimal(shortest_text))


def shortest_location(value: float, expected: str) -> str:
    interval = rounding_interval(value)
    scaled = abs(Fraction(Decimal(expected))) * interval.denominator
    if scaled == interval.lower:
        return "lower_midpoint_miss"
    if scaled == interval.upper:
        return "upper_midpoint_miss"
    return "interior_miss"
