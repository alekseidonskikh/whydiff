from __future__ import annotations

import pytest

from whydiff.normalize.reference_v2.temporal import (
    TemporalEpoch,
    TemporalInfinity,
    canonical_date,
    canonical_timestamp,
)

_UNIX = TemporalEpoch.UNIX
_PG = TemporalEpoch.POSTGRES


@pytest.mark.parametrize(
    ("epoch", "days", "token"),
    [
        (_UNIX, 0, b"1970-01-01"),
        (_UNIX, -719528, b"+0000000-01-01"),
        (_UNIX, -719469, b"+0000000-02-29"),
        (_UNIX, -719162, b"0001-01-01"),
        (_UNIX, -735160, b"-0000043-03-15"),
        (_UNIX, 2932896, b"9999-12-31"),
        (_UNIX, 2932897, b"+0010000-01-01"),
        (_UNIX, -(2**31), b"-5877641-06-23"),
        (_UNIX, 2**31 - 2, b"+5881580-07-10"),
        (_PG, -2451545, b"-0004713-11-24"),
        (_PG, 2145031948, b"+5874897-12-31"),
    ],
)
def test_dates(epoch: TemporalEpoch, days: int, token: bytes) -> None:
    assert canonical_date(days, epoch) == token


@pytest.mark.parametrize(
    ("epoch", "raw", "digits", "rule", "utc", "token"),
    [
        (_UNIX, -1, 9, None, False, b"1969-12-31T23:59:59.999999999"),
        (_UNIX, -1, 9, 6, False, b"1969-12-31T23:59:59.999999"),
        (_UNIX, -1, 9, 0, True, b"1969-12-31T23:59:59Z"),
        (_UNIX, 1, 9, 9, True, b"1970-01-01T00:00:00.000000001Z"),
        (_UNIX, -1, 6, None, True, b"1969-12-31T23:59:59.999999000Z"),
        (_UNIX, -(2**63), 9, None, False, b"1677-09-21T00:12:43.145224192"),
        (_UNIX, 2**63 - 2, 9, None, False, b"2262-04-11T23:47:16.854775806"),
        (_UNIX, -(2**63), 6, None, True, b"-0290308-12-21T19:59:05.224192000Z"),
        (_PG, -1, 6, 8, False, b"1999-12-31T23:59:59.99999900"),
        (_PG, 9223371331200000000, 6, None, True, b"+0294277-01-01T00:00:00.000000000Z"),
    ],
)
def test_timestamps(
    epoch: TemporalEpoch, raw: int, digits: int, rule: int | None, utc: bool, token: bytes
) -> None:
    assert canonical_timestamp(raw, epoch, digits, rule, utc=utc) == token


@pytest.mark.parametrize(
    ("value", "token"),
    [
        (None, None),
        (TemporalInfinity.NEGATIVE, b"-infinity"),
        (TemporalInfinity.POSITIVE, b"infinity"),
    ],
)
def test_special_states(value: TemporalInfinity | None, token: bytes | None) -> None:
    assert canonical_date(value, _UNIX) == token
    for p in (None, *range(10)):
        assert canonical_timestamp(value, _PG, 6, p, utc=True) == token


def test_rejects_nonrepresentable_year() -> None:
    with pytest.raises(ValueError, match="Year exceeds"):
        canonical_timestamp(2**63 - 2, _UNIX, 0)
