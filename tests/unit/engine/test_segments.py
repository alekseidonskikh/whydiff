from __future__ import annotations

from whydiff.engine.segments import _differing, _Segment, _select_segments


def test_budget_skips_oversized_segments_including_the_first() -> None:
    segments = [_Segment(1, 0, 100, 100), _Segment(2, 1, 2, 1), _Segment(3, 2, 1, 2)]
    assert _select_segments(segments, 1) == []
    assert _select_segments(segments, 2) == [segments[1]]
    assert _select_segments(segments, 3) == segments[1:]
    assert _select_segments(segments, 4) == segments[1:]


def test_row_budget_is_independent_on_each_side() -> None:
    segments = [_Segment(2, 0, 900, 100), _Segment(2, 1, 100, 900)]
    assert _select_segments(segments, 1000) == segments
    assert _select_segments(segments, 999) == segments[:1]


def test_differing_segments_include_missing_buckets() -> None:
    source = {0: (2, 10), 1: (1, 5), 3: (3, 10)}
    target = {0: (2, 10), 2: (1, 6), 3: (3, 11)}
    assert _differing(4, source, target) == [
        _Segment(4, 1, 1, 0),
        _Segment(4, 2, 0, 1),
        _Segment(4, 3, 3, 3),
    ]
