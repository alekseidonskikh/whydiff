from tests.unit.diagnose.helpers import kinds, run, ts
from whydiff.diagnose.temporal import _ts
from whydiff.model import TypeFamily as F


def test_timezone_shift() -> None:
    found = run(F.TIMESTAMP, [(ts(h), ts(h + 3)) for h in range(5)])
    assert kinds(found) == ["timezone"]
    assert "+03:00:00" in found[0].message and found[0].rows == found[0].of_rows == 5


def test_non_timezone_time_shift() -> None:
    found = run(F.TIMESTAMP, [(ts(h, 0), ts(h, 7)) for h in range(5)])
    assert kinds(found) == ["time_shift"] and "+00:07:00" in found[0].message


def test_day_shift_of_timestamps() -> None:
    found = run(F.TIMESTAMP, [(ts(h), ts(h).replace("03-01", "03-02")) for h in range(5)])
    assert kinds(found) == ["time_shift"] and "+1 day" in found[0].message


def test_lost_timestamp_precision() -> None:
    found = run(F.TIMESTAMP, [(ts(h, micro="123456"), ts(h, micro="123000")) for h in range(4)])
    assert kinds(found) == ["time_precision"]
    assert "--timestamp-precision 3" in found[0].message


def test_timestamps_with_any_fraction_digits() -> None:
    # --timestamp-precision 1..5 leaves 1 to 5 fractional digits
    assert _ts("2026-03-01T10:00:00.12").microsecond == 120000
    assert _ts("2026-03-01T10:00:00").microsecond == 0
    found = run(F.TIMESTAMP, [(ts(h)[:22], ts(h + 3)[:22]) for h in range(5)])
    assert kinds(found) == ["timezone"]


def test_date_shift() -> None:
    found = run(F.DATE, [(f"2026-01-0{d}", f"2026-01-0{d + 1}") for d in range(1, 6)])
    assert kinds(found) == ["date_shift"] and "+1 day" in found[0].message


def test_subsecond_time_shift() -> None:
    found = run(F.TIMESTAMP, [(ts(h, micro="123456"), ts(h, micro="123457")) for h in range(5)])
    assert kinds(found) == ["time_shift"]
    assert "+00:00:00.000001" in found[0].message


def test_v2_timestamp_tokens_do_not_create_legacy_hypotheses() -> None:
    for source, target in (
        ("1969-12-31T23:59:59.999999998", "1969-12-31T23:59:59.999999999"),
        ("+0010000-01-01T00:00:00.123456000", "+0010000-01-01T00:00:00.123000000"),
        ("2000-01-01T00:00:00Z", "2000-01-01T01:00:00Z"),
    ):
        assert source != target
        assert run(F.TIMESTAMP, [(source, target)] * 5) == []
