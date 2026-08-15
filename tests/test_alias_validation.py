from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from penrose.data.alias_validation import (
    DEFAULT_CATALOG_PATH,
    SEVERITY_FAIL,
    validate_catalog_aliases,
)
from penrose import config


def _fails(findings):
    return [f for f in findings if f.severity == SEVERITY_FAIL]


def _write_loader(root: Path) -> None:
    (root / "loader.py").write_text(
        """
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
CATALOG = yaml.safe_load((ROOT / "catalog.yaml").read_text()) or {}
SERIES = CATALOG.get("series", {})
last_error = None


def available():
    return sorted(SERIES)


def describe(name):
    return SERIES.get(name)


def load_series(name):
    global last_error
    last_error = None
    entry = SERIES.get(name)
    if not entry:
        last_error = f"{name}: unknown series"
        return None
    if entry.get("alias_values") is not None:
        target, _ = load_series(entry["alias_of"])
        vals = entry["alias_values"]
        return pd.Series(vals, index=target.index, name=name), entry.get("provenance", "fixture")
    if entry.get("alias_of") and not entry.get("path"):
        return load_series(entry["alias_of"])
    path = ROOT / entry["path"]
    if not path.exists():
        last_error = f"{name}: file missing"
        return None
    frame = pd.read_parquet(path)
    idx = pd.to_datetime(frame[entry.get("date_col", "date")])
    series = pd.Series(frame[entry.get("value_col", "value")].astype(float).to_numpy(), index=idx, name=name)
    series = series.resample("1D").last().dropna()
    return series, entry.get("provenance", "fixture")
""".lstrip(),
        encoding="utf-8",
    )


def _write_series(path: Path, values=(1.0, 2.0, 3.0), start="2024-01-01") -> None:
    dates = pd.date_range(start, periods=len(values), freq="D")
    pd.DataFrame({"date": dates, "value": list(values)}).to_parquet(path)


def _base_entry(path: str) -> dict:
    return {
        "domain": "unit",
        "repo": ".",
        "path": path,
        "adapter": "col",
        "date_col": "date",
        "value_col": "value",
        "provenance": "fixture",
        "status": "static",
        "asset": "TEST",
        "field_definition": "close",
        "unit": "price",
        "day_basis": "utc",
        "frequency": "daily",
    }


def _alias_entry(target="target") -> dict:
    return {
        "domain": "unit",
        "alias_of": target,
        "provenance": "fixture",
        "status": "alias",
        "asset": "TEST",
        "field_definition": "close",
        "unit": "price",
        "day_basis": "utc",
        "frequency": "daily",
    }


def _write_catalog(tmp_path: Path, series: dict) -> Path:
    _write_loader(tmp_path)
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump({"series": series}, sort_keys=True), encoding="utf-8")
    return path


def test_default_catalog_path_uses_runtime_data_dir_resolver():
    assert DEFAULT_CATALOG_PATH == config._resolve_data_dir() / "catalog.yaml"


def test_live_catalog_aliases_have_zero_fail_findings():
    if not DEFAULT_CATALOG_PATH.exists():
        pytest.skip(f"live catalog absent: {DEFAULT_CATALOG_PATH}")

    findings = validate_catalog_aliases(DEFAULT_CATALOG_PATH)

    assert _fails(findings) == []


def test_sound_alias_of_has_no_fail_findings(tmp_path):
    _write_series(tmp_path / "target.parquet")
    catalog = _write_catalog(tmp_path, {
        "target": _base_entry("target.parquet"),
        "alias": _alias_entry("target"),
    })

    assert _fails(validate_catalog_aliases(catalog)) == []


def test_alias_missing_provenance_fails_closed(tmp_path):
    _write_series(tmp_path / "target.parquet")
    alias = _alias_entry("target")
    alias.pop("provenance")
    catalog = _write_catalog(tmp_path, {
        "target": _base_entry("target.parquet"),
        "alias": alias,
    })

    fails = _fails(validate_catalog_aliases(catalog))

    assert any(f.series == "alias" and f.dimension == "venue" for f in fails)


def test_8h_named_alias_with_daily_data_fails_frequency_lint(tmp_path):
    _write_series(tmp_path / "target.parquet")
    catalog = _write_catalog(tmp_path, {
        "target": _base_entry("target.parquet"),
        "alias_8h": {**_alias_entry("target"), "frequency": "8h"},
    })

    fails = _fails(validate_catalog_aliases(catalog))

    assert any(f.series == "alias_8h" and f.dimension == "frequency" for f in fails)


def test_alias_declared_coverage_cannot_exceed_target_actual_coverage(tmp_path):
    _write_series(tmp_path / "target.parquet")
    alias = {**_alias_entry("target"), "coverage": ["2023-12-31", "2024-01-03"]}
    catalog = _write_catalog(tmp_path, {
        "target": _base_entry("target.parquet"),
        "alias": alias,
    })

    fails = _fails(validate_catalog_aliases(catalog))

    assert any(f.series == "alias" and f.dimension == "coverage" for f in fails)


def test_alias_of_values_must_match_target_over_overlap(tmp_path):
    _write_series(tmp_path / "target.parquet", values=(1.0, 2.0, 3.0))
    alias = {**_alias_entry("target"), "alias_values": [1.0, 99.0, 3.0]}
    catalog = _write_catalog(tmp_path, {
        "target": _base_entry("target.parquet"),
        "alias": alias,
    })

    fails = _fails(validate_catalog_aliases(catalog))

    assert any(f.series == "alias" and f.dimension == "alias_of" for f in fails)
