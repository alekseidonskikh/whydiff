from __future__ import annotations

from contextlib import suppress
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from whydiff.diagnose.common import Check, Pair, _count, _most_common
from whydiff.normalize.reference import round_sig, sci_digits


def _rounding(pairs: list[Pair]) -> tuple[int, str, str] | None:
    most = 0
    for x, _ in pairs:
        if x is not None:
            with suppress(ArithmeticError, ValueError):
                most = max(most, _places(x))
    best: tuple[int, str, str] | None = None
    for digits in range(0, most):
        q = Decimal(1).scaleb(-digits)
        for mode, word in ((ROUND_HALF_UP, "rounded"), (ROUND_DOWN, "truncated")):

            def same(x: str, y: str, q: Decimal = q, mode: str = mode) -> bool:
                return Decimal(x).quantize(q, rounding=mode) == Decimal(y)

            n = _count(pairs, same)
            if n and (best is None or n > best[0]):
                best = (n, "rounding", f"target is source {word} to {digits} decimal places")
    return best


def _finite(pairs: list[Pair]) -> list[tuple[Decimal, Decimal]]:
    """Pairs where both sides are ordinary numbers: no NULL, NaN or Infinity."""
    result = []
    for x, y in pairs:
        if x is None or y is None:
            continue
        with suppress(ArithmeticError, ValueError):
            dx, dy = Decimal(x), Decimal(y)
            if dx.is_finite() and dy.is_finite():
                result.append((dx, dy))
    return result


def _scale(pairs: list[Pair]) -> tuple[int, str, str] | None:
    ratios: list[object] = [(y / x).normalize() for x, y in _finite(pairs) if x != 0]
    top = _most_common(ratios)
    if top is None:
        return None
    ratio, n = top
    assert isinstance(ratio, Decimal)
    for k in range(1, 7):
        if ratio == Decimal(10) ** k:
            return n, "scale", f"target is source multiplied by {10**k:,} -> likely a unit change"
        if ratio == Decimal(10) ** -k:
            return n, "scale", f"target is source divided by {10**k:,} -> likely a unit change"
    return None


def _sign(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = _count(pairs, lambda x, y: Decimal(x) == -Decimal(y) != 0)
    return (n, "sign", "sign flipped") if n else None


def _offset(pairs: list[Pair]) -> tuple[int, str, str] | None:
    deltas: list[object] = [(y - x).normalize() for x, y in _finite(pairs)]
    top = _most_common(deltas)
    if top is None:
        return None
    delta, n = top
    assert isinstance(delta, Decimal)
    return n, "offset", f"target = source {'+' if delta > 0 else '-'} {abs(delta):f}"


def _places(x: str) -> int:
    exponent = Decimal(x).normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _equalizing_digits(pairs: list[tuple[str, str]]) -> int | None:
    """The most digits after the point at which every pair rounds to the same value."""
    most = max(max(_places(x), _places(y)) for x, y in pairs)
    for digits in range(most - 1, -1, -1):
        q = Decimal(1).scaleb(-digits)
        if all(
            Decimal(x).quantize(q, rounding=ROUND_HALF_UP)
            == Decimal(y).quantize(q, rounding=ROUND_HALF_UP)
            for x, y in pairs
        ):
            return digits
    return None


def _significant(value: str, digits: int) -> tuple[bool, str, int]:
    """A float's canonical text rounded to ``digits`` significant digits, as SQL does."""
    negative = value.startswith("-")
    mantissa, exponent = round_sig(*sci_digits(value.lstrip("-")), digits)
    return negative, mantissa, exponent


def _equalizing_significant(pairs: list[tuple[str, str]]) -> int | None:
    """The most significant digits at which every pair rounds to the same value."""
    for digits in range(16, 0, -1):
        if all(_significant(x, digits) == _significant(y, digits) for x, y in pairs):
            return digits
    return None


def _noise(flag: str | None) -> Check:
    """Tiny relative differences; ``flag`` is the option that rounds them away."""

    def noise(pairs: list[Pair]) -> tuple[int, str, str] | None:
        close: list[tuple[str, str]] = []
        worst = Decimal(0)
        for x, y in pairs:
            if x is None or y is None:
                continue
            with suppress(ArithmeticError, ValueError):
                diff = abs(Decimal(y) - Decimal(x))
                if diff / max(abs(Decimal(x)), Decimal(1)) <= Decimal("1e-4"):
                    close.append((x, y))
                    worst = max(worst, diff)
        if not close:
            return None
        text = f"tiny differences (at most {worst:f})"
        if flag == "--float-digits":
            digits = _equalizing_significant(close)
        else:
            digits = _equalizing_digits(close) if flag else None
        if digits is not None:
            text += f" -> {flag} {digits} would make them equal"
        return len(close), "float_noise", text

    return noise
