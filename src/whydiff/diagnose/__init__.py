"""Guess why two tables differ.

The engine downloads whole differing segments, so along with the changed,
removed and added rows it also gets the unchanged rows of those segments.
Segments are picked by key hash, which makes these rows a random sample of the
table, good enough as a baseline.

There are two kinds of findings. Value patterns look at the (source, target)
pairs of one changed column: a constant time shift (a time zone if it is whole
hours), lost timestamp precision, rounding, a scale factor such as cents vs
units, a constant offset, trimmed, case-changed or truncated text, ``''`` vs
NULL, values set to or filled from NULL, inverted booleans, swapped columns.
Concentration checks whether the affected rows sit in one key range or a narrow
time window, or share a value of a column that is spread out in the unchanged
rows.

A finding is reported only when it explains nearly all affected rows (see
:mod:`whydiff.defaults`), so one odd row never turns into a diagnosis.

All of this is best effort. If a check can't read a value (``Infinity``, a year
after 9999, anything else unexpected), it is skipped with a DEBUG log line and
the diff goes on.

The ``core`` module runs the checks, and ``common`` holds shared checks and
helpers. ``numeric``, ``temporal``, and ``text`` look for patterns in changed
values. ``concentration`` checks where differences cluster, and ``duplicates``
diagnoses repeated keys and rows.
"""

from whydiff.diagnose.core import Affected, diagnose
from whydiff.model import Row

__all__ = ["Affected", "Row", "diagnose"]
