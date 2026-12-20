from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from logging import DEBUG

from whydiff import defaults
from whydiff.diagnose.common import (
    Check,
    Pair,
    _empty_vs_null,
    _filled_from_null,
    _inverted,
    _set_to_null,
)
from whydiff.diagnose.concentration import _concentration
from whydiff.diagnose.numeric import _noise, _offset, _rounding, _scale, _sign
from whydiff.diagnose.temporal import _date_shift, _time_precision, _time_shift
from whydiff.diagnose.text import _case, _truncation, _whitespace
from whydiff.log import get_logger, log_event
from whydiff.log_events import Event
from whydiff.model import TIMESTAMP_FAMILIES, Row, TypeFamily
from whydiff.report.models import Diagnosis
from whydiff.security.output import redacting

log = get_logger("diagnose")


@dataclass(frozen=True)
class Affected:
    """Rows of one kind of difference, as the engine found them."""

    changed: Sequence[tuple[Row, Row]]  # (source row, target row)
    removed: Sequence[Row]  # source rows
    added: Sequence[Row]  # target rows
    unchanged: Sequence[Row]  # rows equal on both sides, from the same segments


def diagnose(
    names: Sequence[str],
    families: Sequence[TypeFamily],
    n_keys: int,
    rows: Affected,
    *,
    min_share: float = defaults.DIAGNOSIS_MIN_SHARE,
    min_rows: int = defaults.DIAGNOSIS_MIN_ROWS,
) -> list[Diagnosis]:
    found: list[Diagnosis] = []
    columns = list(range(n_keys, len(names)))

    # value patterns, per changed column
    changed_by_col: dict[int, list[Pair]] = {}
    for a, b in rows.changed:
        for i in columns:
            if a[i] != b[i]:
                changed_by_col.setdefault(i, []).append((a[i], b[i]))
    for i, pairs in changed_by_col.items():
        if len(pairs) < min_rows:
            continue
        for check in _checks_for(families[i]):
            d = _try(check, pairs, min_share)
            if d is not None:
                found.append(d.model_copy(update={"column": names[i], "of_rows": len(pairs)}))
                break
    found += _safe(
        "swapped columns",
        lambda: _swapped(names, families, rows.changed, changed_by_col, min_share, min_rows),
    )

    # concentration: per changed column (one cause per column is the common case),
    # then for removed and added rows
    groups: list[tuple[str, str, list[Row]]] = [
        ("changed", f"rows with a changed {names[i]}", [a for a, b in rows.changed if a[i] != b[i]])
        for i in changed_by_col
    ]
    groups += [("removed", "removed rows", list(rows.removed))]
    groups += [("added", "added rows", list(rows.added))]
    for scope, noun, affected in groups:
        if len(affected) >= max(min_rows, defaults.CONCENTRATION_MIN_ROWS):
            found += _safe(
                f"concentration of {noun}",
                partial(
                    _concentration, scope, noun, names, families, n_keys, affected, rows.unchanged
                ),
            )
    return found


def _safe(what: str, find: Callable[[], list[Diagnosis]]) -> list[Diagnosis]:
    try:
        return find()
    except Exception:
        if redacting():
            log_event(log, DEBUG, Event.DIAGNOSIS_SKIPPED)
        else:
            log.debug("diagnosis skipped: %s", what, exc_info=True)
        return []


def _try(check: Check, pairs: list[Pair], min_share: float) -> Diagnosis | None:
    try:
        outcome = check(pairs)
    except Exception:
        if redacting():
            log_event(log, DEBUG, Event.DIAGNOSIS_SKIPPED)
        else:
            log.debug("diagnosis skipped: %s", getattr(check, "__name__", check), exc_info=True)
        return None
    if outcome is None:
        return None
    explained, kind, message = outcome
    if explained < len(pairs) * min_share:
        return None
    return Diagnosis(
        kind=kind, scope="changed", rows=explained, of_rows=len(pairs), message=message
    )


def _checks_for(family: TypeFamily) -> list[Check]:
    common: list[Check] = [_empty_vs_null, _set_to_null, _filled_from_null]
    if family in TIMESTAMP_FAMILIES:
        return [*common, _time_precision, _time_shift]
    if family is TypeFamily.DATE:
        return [*common, _date_shift]
    if family is TypeFamily.FLOAT:  # tiny differences are the usual story for floats
        return [*common, _noise("--float-digits"), _rounding, _scale, _sign, _offset]
    if family is TypeFamily.DECIMAL:
        return [*common, _rounding, _scale, _sign, _offset, _noise("--decimal-scale")]
    if family is TypeFamily.INTEGER:
        return [*common, _rounding, _scale, _sign, _offset, _noise(None)]
    if family is TypeFamily.TEXT:
        return [*common, _whitespace, _case, _truncation]
    if family is TypeFamily.BOOLEAN:
        return [*common, _inverted]
    return common


def _swapped(
    names: Sequence[str],
    families: Sequence[TypeFamily],
    changed: Sequence[tuple[Row, Row]],
    by_col: dict[int, list[Pair]],
    min_share: float,
    min_rows: int,
) -> list[Diagnosis]:
    found = []
    cols = sorted(by_col)
    for pos, i in enumerate(cols):
        for j in cols[pos + 1 :]:
            if families[i] is not families[j]:
                continue
            both = [(a, b) for a, b in changed if a[i] != b[i] and a[j] != b[j]]
            n = sum(1 for a, b in both if a[i] == b[j] and a[j] == b[i])
            if n >= min_rows and n >= max(len(by_col[i]), len(by_col[j])) * min_share:
                found.append(
                    Diagnosis(
                        kind="swapped",
                        scope="changed",
                        column=f"{names[i]}, {names[j]}",
                        rows=n,
                        of_rows=len(by_col[i]),
                        message=f"values of {names[i]} and {names[j]} are swapped",
                    )
                )
    return found
