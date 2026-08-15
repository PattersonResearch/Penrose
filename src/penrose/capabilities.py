"""Deterministic capability, inventory, and fingerprint primitives.

These helpers describe the external data capability and replay inventory used by
Penrose generation and epoch tooling.  They are library-owned so an installed
Penrose package never needs the repository's ``scripts`` namespace.
"""
from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlparse

import yaml

from . import config
from .runtime import RuntimeContext

# Derive the default catalog path from the canonical, configurable data-dir resolver.
# This keeps capability inspection on the exact catalog used by the runtime.
DEFAULT_CATALOG_PATH = (config.DATA_DIR / "catalog.yaml")
CATALOG_UNAVAILABLE = "catalog_unavailable"


class CapabilitySnapshotArgs(Protocol):
    """Minimum typed interface required by :func:`_capability_snapshot_hash`."""

    inventory_path: Path


class _CatalogSeries(dict[str, Any]):
    """Catalog mapping carrying only the source path needed for relative file stats."""

    def __init__(self, values: dict[str, Any], catalog_path: Path):
        super().__init__(values)
        self.catalog_path = catalog_path


def _hash_file(path: Path) -> str:
    """Return a deterministic SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_catalog_series(
    catalog_path: Path | None = None,
    *,
    context: RuntimeContext | None = None,
) -> tuple[dict, str | None]:
    """Read-only, fail-soft catalog reader.

    This is metadata-only (no parquet loads) and never raises.  It returns a
    mapping of series names to declared entries plus an optional error message.
    """
    path = Path(catalog_path).expanduser() if catalog_path is not None else (
        context.paths.catalog_path if context is not None else DEFAULT_CATALOG_PATH)
    if not path.exists():
        return {}, "catalog unavailable: file not found"
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001 - catalog is fail-soft, read-only
        return {}, f"catalog unavailable: {type(exc).__name__}: {exc}"
    series = document.get("series") if isinstance(document, dict) else None
    if not isinstance(series, dict):
        return {}, "catalog unavailable: no top-level 'series' mapping"
    return _CatalogSeries(series, path), None


def _declared_path_values(value: Any):
    if isinstance(value, (str, Path)):
        yield value
    elif isinstance(value, dict):
        for key in ("path", "file", "uri", "source_path", "adapter_path"):
            if key in value:
                yield from _declared_path_values(value.get(key))


def _resolve_declared_path(value: Any, catalog_path: Path | None) -> Path | None:
    try:
        text = str(value).strip()
        if not text:
            return None
        parsed = urlparse(text)
        if parsed.scheme:
            if parsed.scheme.lower() != "file" or parsed.netloc not in ("", "localhost"):
                return None
            text = unquote(parsed.path)
        path = Path(text).expanduser()
        if not path.is_absolute():
            base = Path(catalog_path).expanduser().parent if catalog_path is not None else Path.cwd()
            path = base / path
        return path.resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _data_file_identity(entry: dict, catalog_path: Path | None) -> dict:
    """Stat a declared local backing file without reading its contents."""
    try:
        for key in ("path", "file", "uri", "adapter_path", "source_path"):
            raw = entry.get(key)
            for value in _declared_path_values(raw):
                path = _resolve_declared_path(value, catalog_path)
                if path is None:
                    continue
                try:
                    stat_result = path.stat()
                except OSError:
                    continue
                if not stat.S_ISREG(stat_result.st_mode):
                    continue
                return {
                    "data_path": str(path),
                    "data_size": stat_result.st_size,
                    "data_mtime_ns": stat_result.st_mtime_ns,
                }
    except Exception:  # noqa: BLE001 - catalog identity is fail-soft
        pass
    return {}


def _catalog_descriptor(name: str, entry: dict, catalog_path: Path | None = None) -> dict:
    """Build a lightweight per-series descriptor from catalog metadata only."""
    descriptor: dict = {"name": name}
    if not isinstance(entry, dict):
        return descriptor
    try:
        venue = entry.get("provenance")
        if venue in (None, ""):
            venue = entry.get("venue")
        if venue not in (None, ""):
            descriptor["venue"] = venue
        for key in ("frequency", "freq", "sampling_frequency", "granularity", "day_basis"):
            value = entry.get(key)
            if value not in (None, ""):
                descriptor[key] = value
        coverage = entry.get("coverage")
        if isinstance(coverage, (list, tuple)) and len(coverage) == 2:
            descriptor["coverage"] = [str(coverage[0]), str(coverage[1])]
        for key in ("status", "adapter", "point_in_time", "pit", "alias_of"):
            value = entry.get(key)
            if value not in (None, ""):
                descriptor[key] = value
        for key in ("freshness", "updated_at", "last_updated", "as_of", "staleness"):
            value = entry.get(key)
            if value not in (None, ""):
                descriptor[key] = value
        for key in (
            "units", "unit", "field", "column", "value_field", "field_definition",
            "contract", "contract_shape", "shape", "asset", "instrument", "loader",
            "adapter_path", "path", "uri", "file", "source_path", "schema_version",
            "version",
        ):
            value = entry.get(key)
            if value not in (None, ""):
                descriptor[key] = value
        descriptor.update(_data_file_identity(entry, catalog_path))
    except Exception:  # noqa: BLE001 - catalog descriptor is fail-soft
        pass
    return {key: descriptor[key] for key in sorted(descriptor)}


def _catalog_fingerprint(
    catalog_path: Path | None = None,
    *,
    context: RuntimeContext | None = None,
    catalog_series: dict | None = None,
    catalog_error: str | None = None,
) -> tuple[str, bool]:
    """Return a stable SHA-256 over sorted per-series catalog descriptors."""
    path = Path(catalog_path).expanduser() if catalog_path is not None else (
        context.paths.catalog_path if context is not None else DEFAULT_CATALOG_PATH)
    if catalog_series is None:
        series, error = _load_catalog_series(path, context=context)
    else:
        series, error = catalog_series, catalog_error
    if error or not isinstance(series, dict):
        return CATALOG_UNAVAILABLE, False
    descriptors = [
        _catalog_descriptor(str(name), series[name], path)
        for name in sorted(series)
        if isinstance(series.get(name), dict)
    ]
    payload = json.dumps(descriptors, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), True


def _inventory_hash(inventory_path: Path, rows: list[dict]) -> str:
    """Hash the replay inventory actually used for a run."""
    try:
        if inventory_path.exists():
            return _hash_file(inventory_path)
    except OSError:
        pass
    payload = json.dumps(
        sorted(rows, key=lambda row: str(row.get("identity") or row.get("claim_id") or "")),
        sort_keys=True, default=str, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _capability_snapshot_hash(
    args: CapabilitySnapshotArgs,
    rows: list[dict],
    engine_sha: str,
    *,
    context: RuntimeContext | None = None,
    catalog_series: dict | None = None,
    catalog_error: str | None = None,
) -> dict:
    """Fingerprint catalog metadata, replay inventory, and the pinned engine SHA."""
    catalog_path = getattr(args, "catalog_path", None) or (
        context.paths.catalog_path if context is not None else DEFAULT_CATALOG_PATH)
    catalog_fp, catalog_available = _catalog_fingerprint(
        catalog_path,
        context=context,
        catalog_series=catalog_series,
        catalog_error=catalog_error,
    )
    inventory_hash = _inventory_hash(args.inventory_path, rows)
    combined_payload = {
        "catalog_fingerprint": catalog_fp,
        "inventory_hash": inventory_hash,
        "engine_sha": engine_sha,
        "replay_primitive": "penrose.pipeline.run.replay_reconstruction_spec",
        "bundle_resolver": "penrose.receipt._resolve_replay_bundle",
    }
    combined = hashlib.sha256(
        json.dumps(combined_payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "capability_snapshot_hash": combined,
        "catalog_fingerprint": catalog_fp,
        "catalog_available": catalog_available,
        "inventory_hash": inventory_hash,
    }
