"""Fail-closed validation for operator-provided catalog aliases.

The validator is intentionally fail-soft when the out-of-repo catalog is absent:
Penrose can run without an external data catalog. When the catalog is present, alias
entries are treated as scientific bindings and unsoundness is reported as FAIL.
"""
from __future__ import annotations

import importlib
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .. import config

DEFAULT_CATALOG_PATH = config.DATA_DIR / "catalog.yaml"

SEVERITY_FAIL = "FAIL"
SEVERITY_INFO = "INFO"

_SEMANTIC_KEYS = {
    "repo",
    "path",
    "adapter",
    "value_col",
    "agg",
    "date_col",
    "day_basis",
}

_DIMENSION_KEYS = {
    "asset": ("asset", "symbol", "instrument", "entity", "ticker"),
    "venue": ("provenance", "venue"),
    "field-definition": ("field_definition", "field_definition_id", "field", "description"),
    "units": ("units", "unit"),
    "timestamp-convention": ("timestamp_convention", "timestamp_conventions"),
}

_FREQUENCY_TOKENS = (
    (re.compile(r"(^|[_\-.])8h($|[_\-.])", re.IGNORECASE), "8h"),
    (re.compile(r"(^|[_\-.])1h($|[_\-.])", re.IGNORECASE), "hourly"),
    (re.compile(r"(^|[_\-.])hourly($|[_\-.])", re.IGNORECASE), "hourly"),
    (re.compile(r"(^|[_\-.])1d($|[_\-.])", re.IGNORECASE), "daily"),
    (re.compile(r"(^|[_\-.])daily($|[_\-.])", re.IGNORECASE), "daily"),
)


@dataclass(frozen=True)
class AliasFinding:
    series: str
    dimension: str
    severity: str
    message: str


def validate_catalog_aliases(catalog_path: str | Path | None = None) -> list[AliasFinding]:
    """Validate every ``status: alias`` entry in an operator catalog.

    Missing or unreadable catalogs return one INFO finding and never raise. A
    present catalog with unsound aliases returns FAIL findings.
    """
    path = Path(catalog_path).expanduser() if catalog_path is not None else DEFAULT_CATALOG_PATH
    loaded = _load_catalog(path)
    if isinstance(loaded, AliasFinding):
        return [loaded]
    series = loaded
    loader, loader_error = _load_catalog_loader(path.parent)

    findings: list[AliasFinding] = []
    for name in sorted(series):
        entry = series.get(name)
        if not isinstance(entry, dict) or entry.get("status") != "alias":
            continue
        findings.extend(_validate_alias_entry(name, entry, series, loader, loader_error))
    return findings


def runtime_alias_metadata_failure(catalog: Any, name: str) -> str | None:
    """Cheap runtime guard for a single catalog alias.

    Returns a concrete reason when metadata proves the alias is unsound. Returns
    ``None`` for non-aliases, sound aliases, and infrastructure failures so the
    runtime path remains fail-open on the guard itself.
    """
    try:
        entry = _describe(catalog, name)
        if not isinstance(entry, dict) or entry.get("status") != "alias":
            return None
        series = getattr(catalog, "SERIES", None)
        if not isinstance(series, dict):
            return None
        target_name = entry.get("alias_of")
        if not _has_declared_value(entry, "venue"):
            return "alias metadata invalid: missing provenance"
        if target_name:
            target = series.get(target_name)
            if not isinstance(target, dict):
                return f"alias metadata invalid: alias_of target unknown: {target_name}"
            for dim in _DIMENSION_KEYS:
                alias_value = _declared_value(entry, dim)
                target_value = _declared_value(target, dim)
                # Symmetric with the offline validator (_metadata_findings): an alias that OMITS a
                # dimension its alias_of target declares is unsound — withhold it. (Harmless for
                # current pointer aliases, whose targets declare no dim beyond venue, handled above.)
                if alias_value is None and target_value is not None:
                    return (
                        f"alias metadata invalid: {dim} missing but declared by target {target_name}"
                    )
                if alias_value is not None and target_value is not None and alias_value != target_value:
                    return (
                        f"alias metadata invalid: {dim} differs from target "
                        f"{target_name} ({alias_value!r} != {target_value!r})"
                    )
            for key in _semantic_keys(entry, target):
                if key not in entry:
                    continue
                alias_value = _semantic_value(entry, key)
                target_value = _semantic_value(target, key)
                if alias_value != target_value:
                    return (
                        f"alias metadata invalid: alias_of target {target_name} semantic field "
                        f"{key!r} differs ({alias_value!r} != {target_value!r})"
                    )
        return None
    except Exception:  # noqa: BLE001 - runtime guard infrastructure is fail-open
        return None


def _validate_alias_entry(
    name: str,
    entry: dict,
    series: dict,
    loader: Any | None,
    loader_error: str | None,
) -> list[AliasFinding]:
    findings: list[AliasFinding] = []
    target_name = entry.get("alias_of")
    target = series.get(target_name) if target_name else None

    findings.extend(_metadata_findings(name, entry, target_name, target))
    if target_name:
        findings.extend(_alias_of_semantic_findings(name, entry, target_name, target))

    if loader is None:
        findings.append(AliasFinding(
            name,
            "frequency",
            SEVERITY_INFO,
            f"catalog loader unavailable -- empirical alias checks skipped ({loader_error})",
        ))
        return findings

    alias_loaded, alias_error = _load_series(loader, name)
    if alias_loaded is None:
        findings.append(AliasFinding(name, "frequency", SEVERITY_FAIL,
                                     f"alias series could not be loaded: {alias_error}"))
        return findings

    alias_series, _alias_prov = alias_loaded
    alias_series = _coerce_series(alias_series)
    if alias_series is None or alias_series.empty:
        findings.append(AliasFinding(name, "frequency", SEVERITY_FAIL,
                                     "alias series is empty or not a pandas Series"))
        return findings

    findings.extend(_index_sanity_findings(name, alias_series, entry, target_name, target))
    findings.extend(_frequency_findings(name, alias_series, entry, target_name, loader))
    findings.extend(_coverage_findings(name, alias_series, entry, target_name, loader))
    if target_name:
        findings.extend(_byte_identity_findings(name, alias_series, target_name, loader))
    return findings


def _metadata_findings(name: str, entry: dict, target_name: str | None, target: Any) -> list[AliasFinding]:
    findings: list[AliasFinding] = []
    for dim in _DIMENSION_KEYS:
        if dim == "venue" and not _has_declared_value(entry, dim):
            findings.append(AliasFinding(name, dim, SEVERITY_FAIL,
                                         "alias entry is missing provenance"))
            continue
        alias_value = _declared_value(entry, dim)
        target_value = _declared_value(target, dim) if isinstance(target, dict) else None
        if alias_value is None and target_value is None:
            findings.append(AliasFinding(
                name,
                dim,
                SEVERITY_INFO,
                "metadata not declared in alias or target; no equality assertion available",
            ))
            continue
        if target_name and isinstance(target, dict):
            if alias_value is None and target_value is not None:
                findings.append(AliasFinding(
                    name,
                    dim,
                    SEVERITY_FAIL,
                    f"alias metadata is missing {dim} declared by alias_of target {target_name}",
                ))
            elif alias_value is not None and target_value is not None and alias_value != target_value:
                findings.append(AliasFinding(
                    name,
                    dim,
                    SEVERITY_FAIL,
                    f"alias metadata differs from alias_of target {target_name}: "
                    f"{alias_value!r} != {target_value!r}",
                ))
    if target_name and not isinstance(target, dict):
        findings.append(AliasFinding(name, "alias_of", SEVERITY_FAIL,
                                     f"alias_of target unknown: {target_name}"))
    return findings


def _alias_of_semantic_findings(name: str, entry: dict, target_name: str, target: Any) -> list[AliasFinding]:
    if not isinstance(target, dict):
        return []
    findings: list[AliasFinding] = []
    for key in _semantic_keys(entry, target):
        if key not in entry:
            continue
        alias_value = _semantic_value(entry, key)
        target_value = _semantic_value(target, key)
        if alias_value != target_value:
            findings.append(AliasFinding(
                name,
                "field-definition",
                SEVERITY_FAIL,
                f"alias_of target {target_name} semantic field {key!r} differs: "
                f"{alias_value!r} != {target_value!r}",
            ))
    return findings


def _index_sanity_findings(
    name: str,
    alias: pd.Series,
    entry: dict,
    target_name: str | None,
    target: Any,
) -> list[AliasFinding]:
    findings: list[AliasFinding] = []
    idx = _utc_naive_index(alias)
    if idx is None:
        return [AliasFinding(name, "no-lookahead/timestamp", SEVERITY_FAIL,
                             "alias index is not datetime-like")]
    if not idx.is_monotonic_increasing:
        findings.append(AliasFinding(name, "no-lookahead/timestamp", SEVERITY_FAIL,
                                     "alias index is not monotonic increasing"))
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    future = idx[idx.normalize() > today]
    if len(future):
        findings.append(AliasFinding(name, "no-lookahead/timestamp", SEVERITY_FAIL,
                                     f"alias has future-dated rows after {today.date()}"))
    if target_name and isinstance(target, dict):
        for key in ("day_basis", "tz", "timezone"):
            if key in entry and key in target and entry.get(key) != target.get(key):
                findings.append(AliasFinding(
                    name,
                    "no-lookahead/timestamp",
                    SEVERITY_FAIL,
                    f"{key} differs from alias_of target {target_name}: "
                    f"{entry.get(key)!r} != {target.get(key)!r}",
                ))
    return findings


def _frequency_findings(
    name: str,
    alias: pd.Series,
    entry: dict,
    target_name: str | None,
    loader: Any,
) -> list[AliasFinding]:
    findings: list[AliasFinding] = []
    actual = _infer_frequency(alias)
    declared = _declared_frequency(entry)
    token = _name_frequency_token(name)
    if token and actual and token != actual:
        findings.append(AliasFinding(
            name,
            "frequency",
            SEVERITY_FAIL,
            f"series name declares {token} frequency but loaded data is {actual}",
        ))
    if token and declared and token != declared:
        findings.append(AliasFinding(
            name,
            "frequency",
            SEVERITY_FAIL,
            f"series name declares {token} frequency but catalog declares {declared}",
        ))
    if target_name:
        target_loaded, target_error = _load_series(loader, target_name)
        if target_loaded is None:
            findings.append(AliasFinding(name, "frequency", SEVERITY_FAIL,
                                         f"alias_of target could not be loaded: {target_error}"))
        else:
            target_actual = _infer_frequency(_coerce_series(target_loaded[0]))
            if actual and target_actual and actual != target_actual:
                findings.append(AliasFinding(
                    name,
                    "frequency",
                    SEVERITY_FAIL,
                    f"alias frequency {actual} differs from target {target_name} frequency {target_actual}",
                ))
    return findings


def _coverage_findings(
    name: str,
    alias: pd.Series,
    entry: dict,
    target_name: str | None,
    loader: Any,
) -> list[AliasFinding]:
    findings: list[AliasFinding] = []
    declared = _coverage(entry)
    if declared is None:
        return findings
    target_series = alias
    if target_name:
        target_loaded, target_error = _load_series(loader, target_name)
        if target_loaded is None:
            return [AliasFinding(name, "coverage", SEVERITY_FAIL,
                                 f"alias_of target could not be loaded: {target_error}")]
        target_series = _coerce_series(target_loaded[0])
        if target_series is None or target_series.empty:
            return [AliasFinding(name, "coverage", SEVERITY_FAIL,
                                 "alias_of target is empty or not a pandas Series")]
    actual_idx = _utc_naive_index(target_series)
    if actual_idx is None or len(actual_idx) == 0:
        return [AliasFinding(name, "coverage", SEVERITY_FAIL,
                             "target coverage cannot be established")]
    actual_start = actual_idx.min().normalize()
    actual_end = actual_idx.max().normalize()
    declared_start, declared_end = declared
    if declared_start < actual_start or declared_end > actual_end:
        findings.append(AliasFinding(
            name,
            "coverage",
            SEVERITY_FAIL,
            f"declared coverage {declared_start.date()}..{declared_end.date()} exceeds "
            f"target actual coverage {actual_start.date()}..{actual_end.date()}",
        ))
    return findings


def _byte_identity_findings(
    name: str,
    alias: pd.Series,
    target_name: str,
    loader: Any,
) -> list[AliasFinding]:
    target_loaded, target_error = _load_series(loader, target_name)
    if target_loaded is None:
        return [AliasFinding(name, "alias_of", SEVERITY_FAIL,
                             f"alias_of target could not be loaded: {target_error}")]
    target = _coerce_series(target_loaded[0])
    if target is None or target.empty:
        return [AliasFinding(name, "alias_of", SEVERITY_FAIL,
                             "alias_of target is empty or not a pandas Series")]
    a = alias.copy()
    t = target.copy()
    a.index = _utc_naive_index(a)
    t.index = _utc_naive_index(t)
    overlap = a.index.intersection(t.index)
    if len(overlap) == 0:
        return [AliasFinding(name, "alias_of", SEVERITY_FAIL,
                             f"alias and target {target_name} have no overlapping timestamps")]
    av = pd.to_numeric(a.loc[overlap], errors="coerce")
    tv = pd.to_numeric(t.loc[overlap], errors="coerce")
    if not av.equals(tv):
        return [AliasFinding(name, "alias_of", SEVERITY_FAIL,
                             f"alias values differ from target {target_name} over their overlap")]
    return []


def _load_catalog(path: Path) -> dict | AliasFinding:
    if not path.exists():
        return AliasFinding("*", "catalog", SEVERITY_INFO, "catalog unavailable -- skipped")
    try:
        import yaml
    except Exception as exc:  # noqa: BLE001
        return AliasFinding("*", "catalog", SEVERITY_INFO,
                            f"catalog unavailable -- skipped (PyYAML: {exc})")
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        series = doc.get("series") if isinstance(doc, dict) else None
        if not isinstance(series, dict):
            return AliasFinding("*", "catalog", SEVERITY_INFO,
                                "catalog unavailable -- skipped (no top-level series mapping)")
        return series
    except Exception as exc:  # noqa: BLE001
        return AliasFinding("*", "catalog", SEVERITY_INFO,
                            f"catalog unavailable -- skipped ({type(exc).__name__}: {exc})")


def _load_catalog_loader(data_dir: Path) -> tuple[Any | None, str | None]:
    sentinel = object()
    prior_loader = sys.modules.get("loader", sentinel)
    prior_path = list(sys.path)
    try:
        loader_path = data_dir / "loader.py"
        if not loader_path.exists():
            return None, f"{loader_path} not found"
        sys.path.insert(0, str(data_dir))
        sys.modules.pop("loader", None)
        return importlib.import_module("loader"), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        if prior_loader is sentinel:
            sys.modules.pop("loader", None)
        else:
            sys.modules["loader"] = prior_loader
        sys.path[:] = prior_path


def _load_series(loader: Any, name: str) -> tuple[tuple[pd.Series, str] | None, str | None]:
    try:
        result = loader.load_series(name)
        if result is None:
            reason = getattr(loader, "last_error", None)
            return None, str(reason or "loader returned None")
        return result, None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def _describe(catalog: Any, name: str) -> dict | None:
    if hasattr(catalog, "describe"):
        entry = catalog.describe(name)
        if isinstance(entry, dict):
            return entry
    series = getattr(catalog, "SERIES", None)
    if isinstance(series, dict):
        entry = series.get(name)
        if isinstance(entry, dict):
            return entry
    return None


def _coerce_series(value: Any) -> pd.Series | None:
    return value if isinstance(value, pd.Series) else None


def _utc_naive_index(series: pd.Series) -> pd.DatetimeIndex | None:
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(series.index, errors="coerce"))
    except Exception:  # noqa: BLE001
        return None
    if idx.isna().any():
        return None
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def _coverage(entry: dict) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    coverage = entry.get("coverage")
    if not isinstance(coverage, (list, tuple)) or len(coverage) != 2:
        return None
    start = _timestamp(coverage[0])
    end = _timestamp(coverage[1])
    if start is None or end is None:
        return None
    return start.normalize(), end.normalize()


def _timestamp(value: Any) -> pd.Timestamp | None:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    if getattr(ts, "tz", None) is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return pd.Timestamp(ts)


def _semantic_keys(*entries: dict) -> set[str]:
    keys = set(_SEMANTIC_KEYS)
    for entry in entries:
        keys.update(key for key in entry if key.startswith("filter"))
    return keys


def _semantic_value(entry: dict, key: str) -> Any:
    if key == "agg":
        return entry.get(key, "last")
    if key == "date_col" and entry.get("adapter") == "wide_col":
        return entry.get(key, "index")
    return entry.get(key)


def _has_declared_value(entry: dict, dimension: str) -> bool:
    return _declared_value(entry, dimension) is not None


def _declared_value(entry: Any, dimension: str) -> Any:
    if not isinstance(entry, dict):
        return None
    for key in _DIMENSION_KEYS[dimension]:
        value = entry.get(key)
        if value not in (None, ""):
            return value
    return None


def _declared_frequency(entry: dict) -> str | None:
    for key in ("frequency", "freq", "sampling_frequency", "granularity"):
        value = entry.get(key)
        if value not in (None, ""):
            return _canonical_frequency(str(value))
    return None


def _name_frequency_token(name: str) -> str | None:
    for pattern, canonical in _FREQUENCY_TOKENS:
        if pattern.search(name):
            return _canonical_frequency(canonical)
    return None


def _canonical_frequency(value: str) -> str:
    lowered = value.strip().lower()
    if lowered in {"1d", "d", "day", "daily", "1day"}:
        return "daily"
    if lowered in {"8h", "8hour", "8hours"}:
        return "8h"
    if lowered in {"1h", "h", "hour", "hourly"}:
        return "hourly"
    return lowered


def _infer_frequency(series: pd.Series | None) -> str | None:
    if series is None or len(series) < 2:
        return None
    idx = _utc_naive_index(series)
    if idx is None or len(idx) < 2:
        return None
    idx = idx.sort_values().unique()
    if len(idx) < 2:
        return None
    deltas = pd.Series(idx).diff().dropna()
    if deltas.empty:
        return None
    median_hours = deltas.median() / pd.Timedelta(hours=1)
    if 6.5 <= median_hours <= 9.5:
        return "8h"
    if 0.75 <= median_hours <= 1.5:
        return "hourly"
    if 20 <= median_hours <= 96:
        return "daily"
    return f"{median_hours:g}h"
