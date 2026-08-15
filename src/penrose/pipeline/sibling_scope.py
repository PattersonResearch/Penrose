"""Strict structured-identity scope classifier for undeclared OHLCV reads.

This module is deliberately authorization-only: it can identify reads that are
eligible for later spec-generation reconsideration, but it never changes a spec,
data declaration, bundle, or orchestration state.
"""
from __future__ import annotations

from collections.abc import Iterable

from . import spec_gen


IDENTITY_CANONICALIZER_VERSION = spec_gen.IDENTITY_CANONICALIZER_VERSION
_IDENTITY_DIMENSIONS = spec_gen._IDENTITY_DIMENSIONS
_REQUIRED_SIBLING_DIMENSIONS = ("entity", "instrument", "frequency")
_OHLCV_FIELDS = frozenset({"open", "high", "low", "close", "volume"})


def undeclared_resolved_reads(
    observed_keys: Iterable[str], declared_keys: Iterable[str]
) -> list[str]:
    """Return the stable declared-subset honesty delta shared by live P7 and replay."""
    return sorted(
        {str(value) for value in observed_keys if str(value)}
        - {str(value) for value in declared_keys if str(value)}
    )


def _empty_row(key: str, reason: str) -> dict:
    return {
        "undeclared_key": key,
        "matched_declared_key": None,
        "undeclared_identity": None,
        "declared_identity": None,
        "field_transition": None,
        "eligible": False,
        "reason": reason,
    }


def _failure_rows(keys: list[str], reason: str) -> list[dict]:
    return [_empty_row(key, reason) for key in keys]


def _normalize_keys(raw: object) -> tuple[list[str], str | None]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Iterable):
        return [], "keys_not_an_iterable_of_resolved_catalog_keys"
    keys: set[str] = set()
    try:
        for value in raw:
            if not isinstance(value, str) or not value.strip():
                return [], "resolved_catalog_key_is_not_a_nonempty_string"
            keys.add(value)
    except (TypeError, ValueError, RuntimeError):
        return [], "keys_could_not_be_read"
    return sorted(keys), None


def _catalog_index(snapshot: object) -> tuple[dict[str, dict], str | None]:
    if not isinstance(snapshot, dict):
        return {}, "catalog_snapshot_not_a_mapping"
    entries = snapshot.get("entries")
    if not isinstance(entries, list):
        return {}, "catalog_snapshot_entries_not_a_list"

    index: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            return {}, "catalog_snapshot_entry_not_a_mapping"
        key = entry.get("key")
        if not isinstance(key, str) or not key.strip():
            return {}, "catalog_snapshot_entry_key_invalid"
        if key in index:
            return {}, "catalog_snapshot_has_ambiguous_duplicate_key"
        identity = entry.get("identity")
        if identity is not None and not isinstance(identity, dict):
            return {}, "catalog_snapshot_identity_not_a_mapping"
        if isinstance(identity, dict):
            for dimension, value in identity.items():
                if dimension not in _IDENTITY_DIMENSIONS:
                    continue
                if not isinstance(value, (str, int, float, bool)):
                    return {}, "catalog_snapshot_identity_value_invalid"
        index[key] = entry
    return index, None


def _canonical_identity(entry: dict) -> dict[str, str] | None:
    raw = entry.get("identity")
    if not isinstance(raw, dict) or not raw:
        return None
    identity = spec_gen._entry_identity(entry)
    return identity or None


def _without_field(identity: dict[str, str]) -> dict[str, str]:
    return {
        dimension: value
        for dimension, value in identity.items()
        if dimension != "field"
    }


def _classify_key(
    undeclared_key: str,
    *,
    declared_keys: list[str],
    catalog: dict[str, dict],
) -> dict:
    entry = catalog.get(undeclared_key)
    if entry is None:
        return _empty_row(undeclared_key, "undeclared_key_not_in_catalog_snapshot")

    undeclared_identity = _canonical_identity(entry)
    if undeclared_identity is None:
        return _empty_row(undeclared_key, "undeclared_catalog_identity_missing")

    row = _empty_row(undeclared_key, "")
    row["undeclared_identity"] = undeclared_identity
    missing = [
        dimension
        for dimension in _REQUIRED_SIBLING_DIMENSIONS
        if not undeclared_identity.get(dimension)
    ]
    if missing:
        row["reason"] = "undeclared_identity_missing_required_dimensions"
        return row

    undeclared_field = undeclared_identity.get("field")
    if undeclared_field not in _OHLCV_FIELDS:
        row["reason"] = "undeclared_field_not_ohlcv"
        return row

    target_scope = _without_field(undeclared_identity)
    matches: list[tuple[str, dict[str, str]]] = []
    for declared_key in declared_keys:
        declared_entry = catalog.get(declared_key)
        if declared_entry is None:
            continue
        declared_identity = _canonical_identity(declared_entry)
        if declared_identity is None:
            continue
        if any(
            not declared_identity.get(dimension)
            for dimension in _REQUIRED_SIBLING_DIMENSIONS
        ):
            continue
        if declared_identity.get("field") not in _OHLCV_FIELDS:
            continue
        if _without_field(declared_identity) == target_scope:
            matches.append((declared_key, declared_identity))

    if not matches:
        row["reason"] = "no_exact_declared_ohlcv_sibling"
        return row
    if len(matches) > 1:
        row["reason"] = "ambiguous_declared_ohlcv_sibling"
        return row

    declared_key, declared_identity = matches[0]
    declared_field = declared_identity["field"]
    row.update(
        {
            "matched_declared_key": declared_key,
            "declared_identity": declared_identity,
            "field_transition": f"{declared_field}->{undeclared_field}",
            "eligible": True,
            "reason": "exact_declared_ohlcv_sibling",
        }
    )
    return row


def classify_undeclared_reads(
    undeclared_keys: object,
    declared_keys: object,
    catalog_snapshot: object,
) -> dict:
    """Classify resolved undeclared reads by strict catalog identity.

    Eligibility is all-or-nothing. Every undeclared key must have exactly one
    declared OHLCV sibling whose canonical identity dictionary is identical
    after removing ``field``. Any malformed input, missing identity, mismatch,
    or ambiguity fails closed.
    """
    undeclared, undeclared_error = _normalize_keys(undeclared_keys)
    if undeclared_error is not None:
        return {"eligible": False, "rows": [], "reason": undeclared_error}
    if not undeclared:
        return {"eligible": False, "rows": [], "reason": "no_undeclared_reads"}

    declared, declared_error = _normalize_keys(declared_keys)
    if declared_error is not None:
        return {
            "eligible": False,
            "rows": _failure_rows(undeclared, declared_error),
            "reason": declared_error,
        }

    catalog, catalog_error = _catalog_index(catalog_snapshot)
    if catalog_error is not None:
        return {
            "eligible": False,
            "rows": _failure_rows(undeclared, catalog_error),
            "reason": catalog_error,
        }

    rows = [
        _classify_key(key, declared_keys=declared, catalog=catalog)
        for key in undeclared
    ]
    eligible = all(row["eligible"] for row in rows)
    reason = (
        "all_undeclared_reads_are_exact_ohlcv_siblings"
        if eligible
        else "one_or_more_undeclared_reads_are_not_exact_ohlcv_siblings"
    )
    return {"eligible": eligible, "rows": rows, "reason": reason}
