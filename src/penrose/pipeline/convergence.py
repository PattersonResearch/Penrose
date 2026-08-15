"""Outcome-blind proxy convergence measurement.

The pure comparison in :func:`compute_convergence_gap` accepts only a frozen
semantic requirement and metadata describing data already consumed.  It has no
returns, metric, verdict, network, clock, or randomness seam.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Mapping, Sequence

import pandas as pd

from ..data.granularity import granularity_report


_UNKNOWN = frozenset({"", "unknown", "unspecified", "none", "null", "n/a", "na"})
_MATERIAL_AXES = (
    "domain",
    "entity",
    "instrument",
    "venue",
    "field",
    "unit_currency",
    "frequency",
    "adjustment_roll",
    "point_in_time",
    "coverage",
)
_FREQUENCY_ALIASES = {
    "1d": "daily", "d": "daily", "day": "daily", "daily": "daily",
    "1w": "weekly", "w": "weekly", "week": "weekly", "weekly": "weekly",
    "1m": "monthly", "m": "monthly", "month": "monthly", "monthly": "monthly",
    "1h": "hourly", "h": "hourly", "hour": "hourly", "hourly": "hourly",
}


def _json_value(value: Any) -> Any:
    """Return a deterministic JSON-shaped value without mutating the input."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _text(value: Any) -> str:
    if isinstance(value, Mapping) or isinstance(value, (list, tuple)):
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _known(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return _text(value) not in _UNKNOWN
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return bool(value)
    return True


def _canonical_scalar(axis: str, value: Any) -> str:
    normalized = _text(value)
    if axis == "frequency":
        return _FREQUENCY_ALIASES.get(normalized, normalized)
    return normalized


def _timestamp(value: Any) -> pd.Timestamp | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(result):
        return None
    return result.tz_localize(None) if result.tzinfo is not None else result


def _coverage_window(value: Any) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if isinstance(value, Mapping):
        start = value.get("start", value.get("first_timestamp", value.get("from")))
        end = value.get("end", value.get("last_timestamp", value.get("to")))
        lo, hi = _timestamp(start), _timestamp(end)
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        lo, hi = _timestamp(value[0]), _timestamp(value[1])
    else:
        dates = re.findall(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b", str(value or ""))
        lo, hi = (_timestamp(dates[0]), _timestamp(dates[1])) if len(dates) >= 2 else (None, None)
    if lo is None or hi is None or lo > hi:
        return None
    return lo, hi


def _observed_value(axis: str, consumed: Mapping[str, Any]) -> Any:
    if axis == "coverage":
        coverage = consumed.get("effective_coverage", consumed.get("coverage"))
        if coverage is None and any(
                key in consumed for key in ("first_timestamp", "last_timestamp", "observation_count")):
            coverage = {
                "first_timestamp": consumed.get("first_timestamp"),
                "last_timestamp": consumed.get("last_timestamp"),
                "observation_count": consumed.get("observation_count"),
            }
        return coverage
    if axis == "unit_currency":
        return consumed.get(axis, consumed.get("currency", consumed.get("unit")))
    if axis == "frequency":
        return consumed.get(axis, consumed.get("inferred_frequency"))
    if axis == "adjustment_roll":
        return consumed.get(axis, consumed.get("roll", consumed.get("adjustment")))
    return consumed.get(axis)


def _dimension(axis: str, required: Any, observed: Any) -> dict[str, Any]:
    if axis == "coverage":
        required_window = _coverage_window(required)
        observed_window = _coverage_window(observed)
        if required_window is not None and observed_window is not None:
            status = (
                "nil" if observed_window[0] <= required_window[0]
                and observed_window[1] >= required_window[1] else "non_nil"
            )
        elif _known(required) and _known(observed) and _text(required) == _text(observed):
            status = "nil"
        else:
            status = "non_nil"
    elif not _known(required) or not _known(observed):
        status = "non_nil"
    else:
        status = (
            "nil" if _canonical_scalar(axis, required) == _canonical_scalar(axis, observed)
            else "non_nil"
        )
    return {
        "axis": axis,
        "required": _json_value(required),
        "observed": _json_value(observed),
        "status": status,
    }


def compute_convergence_gap(requirement: Mapping[str, Any],
                            consumed: Mapping[str, Any]) -> dict[str, Any]:
    """Compare one frozen requirement with consumed-data metadata.

    Unknown or absent material facts are mismatches.  Consequently ``nil`` is
    possible only when every material dimension is known and matches.
    """
    requirement = requirement if isinstance(requirement, Mapping) else {}
    consumed = consumed if isinstance(consumed, Mapping) else {}
    dimensions = []
    for axis in _MATERIAL_AXES:
        required_key = "required_coverage" if axis == "coverage" else axis
        dimensions.append(_dimension(
            axis,
            requirement.get(required_key),
            _observed_value(axis, consumed),
        ))
    severity = "nil" if all(item["status"] == "nil" for item in dimensions) else "material"
    return {"dimensions": dimensions, "severity": severity}


def _explicit_periods(required_window: Any) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not isinstance(required_window, Mapping):
        return []
    raw = required_window.get("explicit_periods", required_window.get("cited_periods", []))
    if isinstance(raw, (str, Mapping)):
        raw = [raw]
    periods = []
    for item in raw if isinstance(raw, Sequence) else []:
        window = _coverage_window(item)
        if window is not None:
            periods.append(window)
    return periods


def below_coverage_floor(gap: Mapping[str, Any], required_window: Any,
                         *, minimum_fraction: float = 0.5) -> bool:
    """Return whether effective proxy coverage is below the predeclared floor.

    Unknown windows fail closed.  The overlap is measured in calendar duration;
    any explicitly cited subperiod must be wholly present regardless of the
    aggregate fraction.
    """
    required = _coverage_window(required_window)
    if required is None:
        return True
    coverages = [
        item for item in (gap.get("dimensions") or [])
        if isinstance(item, Mapping) and (
            item.get("axis") == "coverage" or str(item.get("axis") or "").endswith(".coverage")
        )
    ] if isinstance(gap, Mapping) else []
    observed_windows = [
        _coverage_window(item.get("observed")) for item in coverages
    ]
    if not observed_windows or any(window is None for window in observed_windows):
        return True
    required_start, required_end = required
    required_seconds = max((required_end - required_start).total_seconds(), 0.0)
    for observed_start, observed_end in observed_windows:
        overlap_start = max(required_start, observed_start)
        overlap_end = min(required_end, observed_end)
        overlap_seconds = max((overlap_end - overlap_start).total_seconds(), 0.0)
        if required_seconds == 0:
            fraction = 1.0 if observed_start <= required_start <= observed_end else 0.0
        else:
            fraction = overlap_seconds / required_seconds
        if fraction < minimum_fraction:
            return True
        if any(
            observed_start > cited_start or observed_end < cited_end
            for cited_start, cited_end in _explicit_periods(required_window)
        ):
            return True
    return False


def proxy_coverage_floor_failures(
    spec: Mapping[str, Any] | None,
    gap: Mapping[str, Any],
    claim_required_window: Any = None,
) -> tuple[str, ...]:
    """Return proxy roles whose sealed effective coverage fails the floor.

    For multi-proxy claims, each frozen requirement is checked against its own
    role-prefixed coverage dimension. A concrete binding window wins; the
    claim's frozen sample window supplies dates when the binding refers to the
    declared sample symbolically.
    """
    resolution = spec.get("data_binding_resolution") if isinstance(spec, Mapping) else None
    if not isinstance(resolution, Mapping):
        return ()
    proxies = [
        item for item in (resolution.get("bindings") or [])
        if isinstance(item, Mapping) and item.get("outcome") == "proxy_candidate"
    ]
    if not proxies:
        return ()
    dimensions = gap.get("dimensions") if isinstance(gap, Mapping) else None
    dimensions = dimensions if isinstance(dimensions, list) else []
    failures = []
    for binding in proxies:
        role = str(binding.get("role") or "proxy")
        requirement = binding.get("requirement")
        requirement = requirement if isinstance(requirement, Mapping) else {}
        required_window = requirement.get("required_coverage")
        if _coverage_window(required_window) is None and _coverage_window(
                claim_required_window) is not None:
            required_window = claim_required_window
        role_gap = gap
        if len(proxies) > 1:
            prefix = f"{role}."
            role_gap = {
                "dimensions": [
                    {**item, "axis": str(item.get("axis") or "")[len(prefix):]}
                    for item in dimensions
                    if isinstance(item, Mapping)
                    and str(item.get("axis") or "").startswith(prefix)
                ],
                "severity": gap.get("severity"),
            }
        if below_coverage_floor(role_gap, required_window):
            failures.append(role)
    return tuple(failures)


def _series_item(series_map: Any, key: str) -> Any:
    if isinstance(series_map, dict):
        return dict.get(series_map, key)
    getter = getattr(series_map, "get", None)
    return getter(key) if callable(getter) else None


def describe_consumed_data(bundle: Any, access_records: Sequence[Mapping[str, Any]],
                           *, required_key: str = "") -> dict[str, Any]:
    """Describe real consumed series without reading their values or statistics."""
    resolved_keys = sorted({
        str(row.get("resolved_key") or "").strip()
        for row in access_records if isinstance(row, Mapping)
        if str(row.get("resolved_key") or "").strip()
    })
    if required_key and required_key not in resolved_keys:
        resolved_keys = []
    series_map = getattr(bundle, "series", {})
    rows = []
    effective_index: pd.DatetimeIndex | None = None
    units = set()
    transformations = set()
    capture = getattr(bundle, "_reproduction_capture", {})
    capture = capture if isinstance(capture, Mapping) else {}
    for key in resolved_keys:
        item = _series_item(series_map, key)
        data = getattr(item, "data", None)
        index = getattr(data, "index", None)
        if not isinstance(index, pd.DatetimeIndex):
            rows.append({
                "resolved_key": key, "first_timestamp": None,
                "last_timestamp": None, "observation_count": 0,
                "inferred_frequency": "unknown",
            })
            continue
        valid = data.dropna() if callable(getattr(data, "dropna", None)) else data
        valid_index = pd.DatetimeIndex(getattr(valid, "index", index)).sort_values().unique()
        report = granularity_report(valid_index)
        first = valid_index[0].isoformat() if len(valid_index) else None
        last = valid_index[-1].isoformat() if len(valid_index) else None
        unit = str(getattr(item, "unit", "") or "").strip()
        if unit:
            units.add(unit)
        note = str(getattr(item, "note", "") or "").strip()
        if note:
            transformations.add(note)
        captured = capture.get(key)
        if isinstance(captured, Mapping):
            for transform in captured.get("transformations") or []:
                if str(transform).strip():
                    transformations.add(str(transform).strip())
        rows.append({
            "resolved_key": key,
            "first_timestamp": first,
            "last_timestamp": last,
            "observation_count": int(len(valid_index)),
            "inferred_frequency": report["frequency"],
            "unit_currency": unit or None,
        })
        effective_index = (
            valid_index if effective_index is None else effective_index.intersection(valid_index)
        )
    effective_index = effective_index if effective_index is not None else pd.DatetimeIndex([])
    effective_report = granularity_report(effective_index)
    effective = {
        "first_timestamp": effective_index[0].isoformat() if len(effective_index) else None,
        "last_timestamp": effective_index[-1].isoformat() if len(effective_index) else None,
        "observation_count": int(len(effective_index)),
    }
    return {
        "resolved_key": required_key or (resolved_keys[0] if len(resolved_keys) == 1 else None),
        "resolved_keys": resolved_keys,
        "effective_coverage": effective,
        "inferred_frequency": effective_report["frequency"],
        "frequency": effective_report["frequency"],
        "unit_currency": next(iter(units)) if len(units) == 1 else None,
        "transformations": sorted(transformations),
        "series": rows,
    }


def proxy_convergence_gap(spec: Mapping[str, Any] | None, bundle: Any,
                          runner_accesses: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any] | None:
    """Measure all proxy bindings from the frozen spec and actual read-set."""
    resolution = spec.get("data_binding_resolution") if isinstance(spec, Mapping) else None
    if not isinstance(resolution, Mapping):
        return None
    proxies = [
        item for item in (resolution.get("bindings") or [])
        if isinstance(item, Mapping) and item.get("outcome") == "proxy_candidate"
    ]
    if not proxies:
        return None
    parent = (
        bundle.access_records()
        if callable(getattr(bundle, "access_records", None)) else []
    )
    accesses = [
        dict(row) for row in [*(runner_accesses or ()), *(parent or ())]
        if isinstance(row, Mapping)
    ]
    gaps = []
    for binding in proxies:
        consumed = describe_consumed_data(
            bundle, accesses, required_key=str(binding.get("catalog_key") or "")
        )
        gaps.append((str(binding.get("role") or "proxy"), compute_convergence_gap(
            binding.get("requirement") if isinstance(binding.get("requirement"), Mapping) else {},
            consumed,
        )))
    if len(gaps) == 1:
        return gaps[0][1]
    dimensions = []
    for role, gap in gaps:
        dimensions.extend({**item, "axis": f"{role}.{item['axis']}"} for item in gap["dimensions"])
    severity = "nil" if all(gap["severity"] == "nil" for _role, gap in gaps) else "material"
    return {"dimensions": dimensions, "severity": severity}
