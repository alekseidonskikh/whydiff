from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from decimal import InvalidOperation

Pair = tuple[str | None, str | None]
Check = Callable[[list[Pair]], tuple[int, str, str] | None]
"""Returns (rows explained, kind, message) for the dominant pattern, or None."""


def _count(pairs: list[Pair], test: Callable[[str, str], bool]) -> int:
    n = 0
    for x, y in pairs:
        if x is None or y is None:
            continue
        with suppress(ValueError, InvalidOperation, ZeroDivisionError):
            n += bool(test(x, y))
    return n


def _most_common(values: list[object]) -> tuple[object, int] | None:
    if not values:
        return None
    return Counter(values).most_common(1)[0]


def _empty_vs_null(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = sum(1 for x, y in pairs if {x, y} == {None, ""})
    return (n, "empty_vs_null", "'' on one side, NULL on the other") if n else None


def _set_to_null(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = sum(1 for x, y in pairs if x not in (None, "") and y is None)
    return (n, "set_to_null", "NULL in target where source has a value") if n else None


def _filled_from_null(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = sum(1 for x, y in pairs if x is None and y not in (None, ""))
    return (n, "filled_from_null", "a value in target where source has NULL") if n else None


def _inverted(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = sum(1 for x, y in pairs if {x, y} == {"0", "1"})
    return (n, "inverted", "true and false swapped") if n else None
