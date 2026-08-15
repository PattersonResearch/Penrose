"""Read-only capability assessment for a published adjudication bundle.

This module authenticates declared metadata, compares it with local metadata,
and stops. It does not run reproduction code, contact a source, or write state.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Mapping

from . import __version__, commons, config
from .capabilities import _load_catalog_series
from .commons_verify import (
    REPRODUCTION_SCHEMA_VERSION,
    VerificationError,
    VerifiedBundleMetadata,
    _publisher_authenticated as _authenticate_publisher,
    _shipped_publisher_key_bytes as _read_shipped_publisher_key_bytes,
    load_verified_bundle,
)
from .receipt import GATED_MARKERS, KEYLESS_OR_FETCHABLE_OPEN, PRIVATE_MARKERS


_TIERS = {"independently_reproducible", "refetch", "curator_only"}
_NOW = {"bundled", "local_catalog"}
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _failed_report(summary: str) -> dict[str, Any]:
    return {
        "signature_ok": False,
        "publisher_authenticated": False,
        "declared_tier": "unknown",
        "required_series": [],
        "missing_series": [],
        "engine": {"pinned": "unknown", "available": False, "detail": "bundle metadata unavailable"},
        "verdict": "cannot_reproduce",
        "human_summary": summary,
    }


def _shipped_publisher_key_bytes() -> bytes | None:
    """Compatibility seam around the shared package trust-anchor reader."""
    return _read_shipped_publisher_key_bytes()


def _publisher_authenticated(metadata: VerifiedBundleMetadata) -> bool:
    anchor = _shipped_publisher_key_bytes()
    if anchor is None:
        return False
    return _authenticate_publisher(metadata, anchor=anchor)


def _tier(metadata: VerifiedBundleMetadata) -> str:
    candidates = (
        metadata.reproduction.get("declared_tier"),
        metadata.reproduction.get("reproducibility_tier"),
        metadata.data_manifest.get("declared_tier"),
        metadata.data_manifest.get("reproducibility_tier"),
    )
    declared = next((str(value).strip() for value in candidates if str(value or "").strip()), "")
    aliases = {"self-contained-bundle": "independently_reproducible"}
    declared = aliases.get(declared, declared)
    if not declared and metadata.bundled_series == {
        str(item.get("name") or "")
        for item in metadata.data_manifest.get("series") or []
        if isinstance(item, dict)
    }:
        return "independently_reproducible"
    if declared not in _TIERS:
        raise VerificationError("bundle declares an unsupported reproducibility tier")
    return declared


def _validate_reproduction_declaration(metadata: VerifiedBundleMetadata) -> None:
    reproduction = metadata.reproduction
    if reproduction.get("schema_version") != REPRODUCTION_SCHEMA_VERSION:
        raise VerificationError("unsupported reproduction schema version")
    if reproduction.get("kind") != "python_entrypoint" or reproduction.get("runtime") != "python":
        raise VerificationError("unsupported reproduction kind")
    entrypoint = reproduction.get("entrypoint")
    if not isinstance(entrypoint, dict) or entrypoint.get("path") != "reproduction.py":
        raise VerificationError("reproduction entrypoint is invalid")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", str(entrypoint.get("callable") or "")):
        raise VerificationError("reproduction callable is invalid")
    if reproduction.get("output") != {"field": "verdict", "format": "penrose.verdict.v1"}:
        raise VerificationError("reproduction output schema is invalid")

    manifest_rows = metadata.data_manifest.get("series")
    inputs = reproduction.get("inputs")
    if not isinstance(manifest_rows, list) or not manifest_rows or not isinstance(inputs, list) or not inputs:
        raise VerificationError("reproduction inputs are missing")
    declared = {}
    for item in manifest_rows:
        if not isinstance(item, dict):
            raise VerificationError("data manifest series entry is invalid")
        name = str(item.get("name") or "")
        if not _SAFE_NAME.fullmatch(name) or name in declared:
            raise VerificationError("data manifest series name is invalid")
        declared[name] = str(item.get("path") or "")
    mounted = {}
    for item in inputs:
        if not isinstance(item, dict) or item.get("format") != "penrose.series.v1":
            raise VerificationError("reproduction input declaration is invalid")
        name = str(item.get("name") or "")
        path = str(item.get("path") or "")
        if not _SAFE_NAME.fullmatch(name) or name in mounted or declared.get(name) != path:
            raise VerificationError("reproduction inputs do not match the data manifest")
        mounted[name] = path
    if mounted != declared:
        raise VerificationError("reproduction inputs do not match the data manifest")


def _catalog_names() -> tuple[set[str], str | None]:
    series, error = _load_catalog_series(Path(config.DATA_DIR) / "catalog.yaml")
    return set(str(name) for name in series), error


def _source_kind(item: Mapping[str, Any]) -> tuple[str, str]:
    explicit = str(item.get("obtainable") or item.get("access") or "").strip().lower()
    if explicit in {"redistributable_domain", "access_gated", "unknown"}:
        return explicit, "bundle declaration"

    source = str(item.get("source") or "").strip().lower()
    license_text = str(
        item.get("license_or_provenance") or item.get("license") or item.get("provenance") or ""
    ).strip().lower()
    redistribution = item.get("redistribution")
    if redistribution is True or str(redistribution or "").strip().lower() in {
        "public", "attribution", "derived-ok", "redistributable",
    }:
        return "redistributable_domain", "declared redistribution permits retrieval"
    if redistribution is False or str(redistribution or "").strip().lower() in {
        "none", "restricted", "curator-only", "curator_only",
    }:
        return "access_gated", "declared access conditions require operator-provided access"

    blob = f"{source} {license_text}"
    if any(marker in blob for marker in PRIVATE_MARKERS | GATED_MARKERS):
        return "access_gated", "declared access conditions require operator-provided access"
    source_token = re.split(r"[:/\s]", source, maxsplit=1)[0]
    if source_token in KEYLESS_OR_FETCHABLE_OPEN or any(
        marker in license_text
        for marker in ("public domain", "cc0", "creative commons", "open data", "redistributable")
    ):
        return "redistributable_domain", "declared source can be retrieved independently"
    return "unknown", "no local series or independently retrievable source was established"


def _series_report(metadata: VerifiedBundleMetadata) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    catalog, catalog_error = _catalog_names()
    required: list[dict[str, str]] = []
    for item in sorted(metadata.data_manifest["series"], key=lambda row: str(row.get("name") or "")):
        name = str(item.get("name") or "")
        source = str(item.get("source") or "")
        if name in metadata.bundled_series:
            obtainable, detail = "bundled", "authenticated input is included in the bundle"
        elif name in catalog:
            obtainable, detail = "local_catalog", "exact series identifier is declared in the local catalog"
        else:
            obtainable, detail = _source_kind(item)
            if catalog_error and obtainable == "unknown":
                detail = "local catalog unavailable and no independently retrievable source was established"
        required.append({"id": name, "source": source, "obtainable": obtainable, "detail": detail})
    missing = [dict(item) for item in required if item["obtainable"] not in _NOW]
    return required, missing


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _engine_report(metadata: VerifiedBundleMetadata) -> dict[str, Any]:
    engine = metadata.reproduction.get("engine")
    if not isinstance(engine, dict):
        return {"pinned": "unknown", "available": False, "detail": "bundle has no valid engine pin"}
    version = str(engine.get("version") or metadata.receipt.get("engine_version") or "").strip()
    commit = str(engine.get("commit_sha") or "").strip().lower()
    pinned = version or commit or "unknown"
    if not version and not _COMMIT.fullmatch(commit):
        return {"pinned": pinned, "available": False, "detail": "bundle has no usable engine pin"}
    if version and version != __version__:
        return {
            "pinned": pinned,
            "available": False,
            "detail": f"installed engine version {__version__} does not match the pinned version",
        }

    local_commit = os.environ.get("PENROSE_ENGINE_COMMIT", "").strip().lower()
    if _COMMIT.fullmatch(commit) and _COMMIT.fullmatch(local_commit) and commit != local_commit:
        return {"pinned": pinned, "available": False, "detail": "installed engine commit does not match the pin"}

    lock = metadata.reproduction.get("dependency_lock")
    if not isinstance(lock, dict) or not _SHA256.fullmatch(str(lock.get("sha256") or "")):
        return {"pinned": pinned, "available": False, "detail": "bundle dependency lock is invalid"}
    lock_relative = Path(str(lock.get("path") or ""))
    if lock_relative.is_absolute() or ".." in lock_relative.parts or not lock_relative.parts:
        return {"pinned": pinned, "available": False, "detail": "bundle dependency lock is invalid"}
    bundle_lock = (metadata.root / lock_relative).resolve()
    if (
        not bundle_lock.is_relative_to(metadata.root.resolve())
        or not bundle_lock.is_file()
        or bundle_lock.is_symlink()
        or _sha256_file(bundle_lock) != lock["sha256"]
    ):
        return {"pinned": pinned, "available": False, "detail": "bundle dependency lock is invalid"}
    local_lock = Path(__file__).resolve().parent / "sandbox_image" / "requirements.lock"
    if not local_lock.is_file() or _sha256_file(local_lock) != lock["sha256"]:
        return {"pinned": pinned, "available": False, "detail": "local dependency lock does not match the bundle"}
    return {"pinned": pinned, "available": True, "detail": "pinned engine and dependency lock are available locally"}


def _verdict(
    tier: str,
    missing: list[dict[str, str]],
    engine: dict[str, Any],
) -> tuple[str, str]:
    if tier == "curator_only":
        return "curator_only_by_design", "This bundle is curator-only by design and cannot be reproduced here."
    if not engine["available"]:
        return "cannot_reproduce", "This Penrose install cannot reproduce the bundle because its pinned engine is unavailable."
    if not missing:
        return "reproducible_now", "This Penrose install can reproduce the bundle with inputs already available."
    if tier == "refetch" and all(item["obtainable"] == "redistributable_domain" for item in missing):
        count = len(missing)
        noun = "series" if count == 1 else "series"
        return "reproducible_after_fetch", f"This Penrose install can reproduce the bundle after fetching {count} declared {noun}."
    return "cannot_reproduce", "This Penrose install cannot reproduce the bundle with the declared inputs available here."


def assess_reproducibility(bundle_path_or_obj: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Report whether this install can reproduce a bundle, without running it."""
    try:
        verification, metadata = load_verified_bundle(
            bundle_path_or_obj,
            allow_missing_series=True,
        )
        if verification.get("status") != "PASS" or metadata is None:
            return _failed_report(
                "This bundle cannot be assessed because its integrity or signature verification failed."
            )
        _validate_reproduction_declaration(metadata)
        tier = _tier(metadata)
        required, missing = _series_report(metadata)
        engine = _engine_report(metadata)
        verdict, summary = _verdict(tier, missing, engine)
        publisher_authenticated = _publisher_authenticated(metadata)
        if not publisher_authenticated:
            summary += (
                " This bundle is self-signed and is not authenticated as coming from "
                "the known Penrose publisher."
            )
        return {
            "signature_ok": True,
            "publisher_authenticated": publisher_authenticated,
            "declared_tier": tier,
            "required_series": required,
            "missing_series": missing,
            "engine": engine,
            "verdict": verdict,
            "human_summary": summary,
        }
    except Exception:  # noqa: BLE001 - hostile bundle boundary returns a stable closed report
        return _failed_report("This bundle cannot be assessed because its declared metadata is invalid.")
