"""Compare segment checksums and select complete segments within the row budget."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class _Segment:
    """Rows whose ``key_hash % modulus == id``."""

    modulus: int
    id: int
    source_size: int
    target_size: int

    @property
    def size(self) -> int:
        return max(self.source_size, self.target_size)


def _differing(
    modulus: int, a: dict[int, tuple[int, int]], b: dict[int, tuple[int, int]]
) -> list[_Segment]:
    empty = (0, 0)
    return [
        _Segment(modulus, s, a.get(s, empty)[0], b.get(s, empty)[0])
        for s in sorted(a.keys() | b.keys())
        if a.get(s, empty) != b.get(s, empty)
    ]


def _select_segments(segments: Sequence[_Segment], max_rows: int) -> list[_Segment]:
    """Only download complete segments within the budget on each side."""
    selected: list[_Segment] = []
    source_budget = target_budget = 0
    for seg in segments:
        if source_budget + seg.source_size > max_rows or target_budget + seg.target_size > max_rows:
            continue
        selected.append(seg)
        source_budget += seg.source_size
        target_budget += seg.target_size
    return selected
