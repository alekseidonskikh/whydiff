"""Match columns and prepare the keys and values for comparison."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol, TypeVar

from whydiff._validation import InvalidInput, InvalidSchema
from whydiff.model import TIMESTAMP_FAMILIES, Column, TypeFamily
from whydiff.report.models import SchemaDiff, TypeMismatch

_NUMERIC_RANK = {TypeFamily.INTEGER: 0, TypeFamily.DECIMAL: 1, TypeFamily.FLOAT: 2}


@dataclass(frozen=True)
class _Pair:
    """The same logical column on both sides, with harmonized types."""

    name: str
    source: Column
    target: Column


def _harmonize(src: Column, tgt: Column) -> tuple[Column, Column, bool]:
    """Return columns normalized the same way, and whether the types differed."""
    if src.family is tgt.family:
        if src.family is TypeFamily.DECIMAL and src.scale != tgt.scale:
            # decimals are compared without trailing zeros, so the scale is only reported
            return src, tgt, True
        if src.family is TypeFamily.FLOAT and src.precision != tgt.precision:
            # a single and a double compare as singles; as doubles nearly every row
            # would differ by the rounding of the single side
            narrow = min(p for p in (src.precision, tgt.precision) if p is not None)
            return replace(src, precision=narrow), replace(tgt, precision=narrow), True
        return src, tgt, False
    if src.family in _NUMERIC_RANK and tgt.family in _NUMERIC_RANK:
        wide = max(src.family, tgt.family, key=lambda f: _NUMERIC_RANK[f])
        precisions = [c.precision for c in (src, tgt) if c.precision is not None]
        precision = min(precisions) if wide is TypeFamily.FLOAT and precisions else None
        return (
            replace(src, family=wide, precision=precision),
            replace(tgt, family=wide, precision=precision),
            True,
        )
    return src, tgt, True


def _diagnosis_family(pair: _Pair) -> TypeFamily:
    """Family to diagnose a column pair as, or OTHER if the sides can't be compared."""
    src, tgt = pair.source.family, pair.target.family
    if src is tgt:
        return src
    # Both normalize to the same text, with timestamptz in UTC.
    if src in TIMESTAMP_FAMILIES and tgt in TIMESTAMP_FAMILIES:
        return TypeFamily.TIMESTAMP
    return TypeFamily.OTHER


class _NamedColumn(Protocol):
    @property
    def name(self) -> str: ...


_ColumnT = TypeVar("_ColumnT", bound=_NamedColumn)


def _pair_columns(
    source: Sequence[_ColumnT], target: Sequence[_ColumnT]
) -> tuple[list[tuple[_ColumnT | None, _ColumnT | None]], set[str]]:
    """Match names in the full catalogs and retain ambiguous and unmatched entries."""
    target_by_name = {c.name: c for c in target}
    matches = {c.name: target_by_name[c.name] for c in source if c.name in target_by_name}
    exact_targets = {c.name for c in matches.values()}
    source_groups: dict[str, list[_ColumnT]] = {}
    target_groups: dict[str, list[_ColumnT]] = {}
    for c in source:
        if c.name not in matches:
            source_groups.setdefault(c.name.lower(), []).append(c)
    for c in target:
        if c.name not in exact_targets:
            target_groups.setdefault(c.name.lower(), []).append(c)
    ambiguous: set[str] = set()
    for lname, group in source_groups.items():
        candidates = target_groups.get(lname, [])
        if not candidates:
            continue
        if len(group) == len(candidates) == 1:
            matches[group[0].name] = candidates[0]
        else:
            ambiguous.update(c.name for c in (*group, *candidates))

    # Keep unmatched columns in the name lookup so an exact name cannot
    # accidentally select a different, paired column with the same lowercase name.
    matched_targets = {c.name for c in matches.values()}
    entries: list[tuple[_ColumnT | None, _ColumnT | None]] = [
        (c, matches.get(c.name)) for c in source
    ]
    entries.extend((None, c) for c in target if c.name not in matched_targets)
    return entries, ambiguous


def _name_matches(name: str, aliases: Sequence[tuple[str, ...]]) -> list[int]:
    """Find exact matches before considering case-insensitive aliases."""
    matches = [i for i, names in enumerate(aliases) if name in names]
    if not matches:
        lname = name.lower()
        matches = [i for i, names in enumerate(aliases) if any(n.lower() == lname for n in names)]
    return matches


def _resolve_name(name: str, aliases: Sequence[tuple[str, ...]], *, flag: str) -> int | None:
    """Resolve an exact name first, then an unambiguous case-insensitive alias."""
    matches = _name_matches(name, aliases)
    if len(matches) > 1:
        candidates = sorted({n for i in matches for n in aliases[i] if n.lower() == name.lower()})
        raise InvalidSchema(
            f"Column {name!r} matches several columns that differ only in case; "
            "write the name with the exact case",
            summary=f"column selector is ambiguous ({flag}); use the exact case",
            catalog_columns=candidates,
        )
    return matches[0] if matches else None


def _match_columns(
    source: list[Column],
    target: list[Column],
    wanted: Sequence[str] | None,
    exclude: set[str],
    *,
    key: Sequence[str] = (),
) -> tuple[list[_Pair], SchemaDiff]:
    """Pair columns by exact name, then by a unique case-insensitive match.

    A selection or exclusion can name either side of a pair. Ignored columns
    do not count as a schema difference even if only one side has them.
    """
    entries, ambiguous = _pair_columns(source, target)
    aliases = [tuple(c.name for c in entry if c is not None) for entry in entries]
    excluded_ids: set[int] = set()
    unknown: list[str] = []
    for name in sorted(exclude):
        index = _resolve_name(name, aliases, flag="--exclude")
        if index is None:
            unknown.append(name)
        else:
            excluded_ids.add(index)
    if unknown:
        raise InvalidSchema(
            f"Excluded columns not found in either table: {unknown}",
            summary=(
                f"excluded columns not found in either table (--exclude, {len(unknown)} missing)"
            ),
        )
    key_ids = [_resolve_name(name, aliases, flag="--key") for name in key]
    if excluded_ids.intersection(key_ids):
        raise InvalidInput(
            "Key columns cannot be excluded",
            summary="key columns cannot be excluded (--key, --exclude)",
        )
    wanted_by_name = {name: _resolve_name(name, aliases, flag="--columns") for name in wanted or ()}
    wanted_ids = set(wanted_by_name.values())

    pairs: list[_Pair] = []
    mismatches: list[TypeMismatch] = []
    only_in_source: list[str] = []
    only_in_target: list[str] = []
    paired_ids: set[int] = set()
    for i, (src, tgt) in enumerate(entries):
        if i in excluded_ids or (wanted is not None and i not in wanted_ids):
            continue
        if ambiguous.intersection(aliases[i]):
            names = sorted(name for name in ambiguous if name.lower() == aliases[i][0].lower())
            raise InvalidSchema(
                f"Columns {names} cannot be paired unambiguously; "
                "exclude them with --exclude or select other columns with --columns",
                summary="columns cannot be paired unambiguously (--exclude, --columns)",
                catalog_columns=names,
            )
        if src is None:
            assert tgt is not None
            only_in_target.append(tgt.name)
            continue
        if tgt is None:
            only_in_source.append(src.name)
            continue
        paired_ids.add(i)
        s, t, differed = _harmonize(src, tgt)
        if differed:
            mismatches.append(
                TypeMismatch(
                    column=src.name,
                    source_type=src.native_type,
                    target_type=tgt.native_type,
                    compared_as=(
                        s.family.value
                        if s.family is t.family
                        else f"{s.family.value} vs {t.family.value}"
                    ),
                )
            )
        pairs.append(_Pair(src.name, s, t))
    missing_keys = [name for name, i in zip(key, key_ids, strict=True) if i not in paired_ids]
    if missing_keys:
        raise InvalidSchema(
            f"Key columns not found in both tables: {missing_keys}",
            summary=(
                f"key columns not found in both tables (--key, {len(set(missing_keys))} missing)"
            ),
        )
    if len(set(key_ids)) != len(key_ids):
        raise InvalidInput(
            "Key columns must be distinct", summary="key columns must be distinct (--key)"
        )
    missing = sorted(name for name, i in wanted_by_name.items() if i not in paired_ids)
    if missing:
        raise InvalidSchema(
            f"Columns not found in both tables: {missing}",
            summary=(
                f"selected columns not found in both tables (--columns, {len(missing)} missing)"
            ),
        )
    schema = SchemaDiff(
        compared_columns=[p.name for p in pairs],
        only_in_source=only_in_source,
        only_in_target=only_in_target,
        type_mismatches=mismatches,
    )
    return pairs, schema


def _prepare_schema(
    source: list[Column],
    target: list[Column],
    key: Sequence[str],
    columns: Sequence[str] | None,
    exclude: Sequence[str],
) -> tuple[list[_Pair], list[_Pair], SchemaDiff]:
    """Return key pairs in key order, value pairs and the schema diff."""
    # key columns are always compared, so naming them in ``columns`` is harmless
    wanted = [*key, *columns] if columns else None
    all_pairs, schema = _match_columns(source, target, wanted, set(exclude), key=key)
    aliases = [(p.source.name, p.target.name) for p in all_pairs]
    keys: list[_Pair] = []
    for name in key:
        index = _resolve_name(name, aliases, flag="--key")
        assert index is not None  # validated by _match_columns
        keys.append(all_pairs[index])
    key_names = {p.name for p in keys}
    values = [p for p in all_pairs if p.name not in key_names]
    return keys, values, schema
