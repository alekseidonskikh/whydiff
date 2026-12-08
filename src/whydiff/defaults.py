"""Default settings. The Python API and the CLI both take their defaults from here.

Unlike :mod:`whydiff.constants`, these only tune speed and output; changing
them never changes what counts as a difference.
"""

from __future__ import annotations

# -- normalization --------------------------------------------------------------

#: Fractional second digits kept in timestamps (6 = microseconds).
TIMESTAMP_PRECISION = 6

#: Significant digits floats are rounded to. None compares them exactly.
FLOAT_DIGITS: int | None = None

# -- segmentation ---------------------------------------------------------------

#: Target rows per bucket in the first pass.
BUCKET_SIZE = 2_000

#: Differing segments with at most this many rows are downloaded, not split.
LEAF_SIZE = 64

#: Children per differing segment at each bisection level.
BISECTION_FACTOR = 32

#: Bisect only when the rows it would avoid downloading exceed this.
BISECTION_THRESHOLD = 10_000

#: Bisection levels at most; each level is one more scan per side.
MAX_BISECTION_LEVELS = 4

#: Stop bisecting when more than this share of the new children still differ:
#: differences are spread over most rows, so another scan would not cut the
#: download much.
BISECTION_MAX_DIFFERING_SHARE = 0.5

# -- output ---------------------------------------------------------------------

#: Rows downloaded per side at most; beyond this the result is ``truncated``.
MAX_ROWS = 1_000_000

#: Examples kept per kind of difference (removed, added, changed).
SAMPLE_LIMIT = 10

# -- diagnosis ------------------------------------------------------------------

#: A pattern is reported only when it explains at least this share of the rows.
DIAGNOSIS_MIN_SHARE = 0.95

#: ... and at least this many rows. One row is a coincidence, not a pattern.
DIAGNOSIS_MIN_ROWS = 2

#: Concentration (a key range, one value of a column) needs at least this many
#: affected rows and as many unchanged rows to compare against.
CONCENTRATION_MIN_ROWS = 5

#: Maximum share of matching rows with the dominant value in a duplicate finding.
CONCENTRATION_MAX_BASE_SHARE = 0.5
