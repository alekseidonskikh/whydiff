from __future__ import annotations

from collections import Counter

from whydiff.diagnose.common import Pair, _count


def _whitespace(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = _count(pairs, lambda x, y: x.strip() == y.strip())
    if not n:
        return None
    # --trim strips spaces only, like btrim() and trim() in the databases
    if _count(pairs, lambda x, y: x.strip(" ") == y.strip(" ")) == n:
        return n, "whitespace", "differs only in surrounding spaces -> --trim"
    return (
        n,
        "whitespace",
        "differs only in surrounding whitespace (tabs, line breaks); --trim strips spaces only",
    )


def _case(pairs: list[Pair]) -> tuple[int, str, str] | None:
    n = _count(pairs, lambda x, y: x.lower() == y.lower())
    return (n, "case", "differs only in letter case -> --ignore-case") if n else None


def _truncation(pairs: list[Pair]) -> tuple[int, str, str] | None:
    cuts: Counter[tuple[int, str]] = Counter()
    for x, y in pairs:
        if x is None or y is None or len(x) == len(y):
            continue
        short, long, side = (y, x, "target") if len(y) < len(x) else (x, y, "source")
        if long.startswith(short):
            cuts[(len(short), side)] += 1
    if not cuts:
        return None
    (length, side), n = cuts.most_common(1)[0]
    return n, "truncation", f"{side} is cut to {length} characters -> likely a column too short"
