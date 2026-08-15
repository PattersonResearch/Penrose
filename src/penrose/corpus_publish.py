"""Build local, signed, independently reproducible adjudication records.

Publishing is opt-in and filesystem-only. A bundle contains the declared inputs,
their provenance and commitments, a self-contained reproduction module, and the
signed receipt needed for another researcher to check the decision.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

from . import commons, config
from .engine_identity import engine_source_sha256
from .pipeline import sandbox
from .pipeline.sandbox import MAX_OUTPUT_COLUMNS
from .publisher_keys import PublisherKeyError, public_key_from_private


BUNDLE_SCHEMA_VERSION = 1
REPRODUCTION_SCHEMA_VERSION = 1
SERIES_SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path("corpus_publish")
DEFAULT_PUBLIC_KEY = (
    config.ROOT / "PUBLISHER_PUBKEY"
    if (config.ROOT / "PUBLISHER_PUBKEY").is_file()
    else Path(__file__).resolve().parent / "PUBLISHER_PUBKEY"
)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class PublishError(ValueError):
    """A research record could not be assembled without weakening reproducibility."""


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_file(path_value: str | Path, *, label: str) -> Path:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file() or path.is_symlink():
        raise PublishError(f"{label} must be a regular file")
    return path


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PublishError(f"input {path.name} is not valid UTF-8 JSON") from exc


def _series_observations(value: Any) -> list[list[Any]]:
    if isinstance(value, dict):
        if value.get("schema_version") == SERIES_SCHEMA_VERSION and isinstance(value.get("observations"), list):
            value = value["observations"]
        else:
            return [[str(key), item] for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))]
    if not isinstance(value, list):
        raise PublishError("series JSON must be an object or an observation list")
    observations: list[list[Any]] = []
    for item in value:
        if isinstance(item, dict) and set(item) >= {"timestamp", "value"}:
            observations.append([str(item["timestamp"]), item["value"]])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            observations.append([str(item[0]), item[1]])
        else:
            raise PublishError("series observations must contain timestamp and value")
    return observations


def _decision_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise PublishError(f"decision ledger not found: {path}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PublishError(f"decision ledger line {number} is not valid JSON") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def find_decision(identifier: str, decisions_path: str | Path | None = None) -> dict[str, Any]:
    """Return the latest matching adjudication by decision_id or claim_id."""
    matches = [
        row for row in _decision_rows(Path(decisions_path or config.DECISIONS_LOG))
        if identifier in {str(row.get("decision_id") or ""), str(row.get("claim_id") or "")}
    ]
    if not matches:
        raise PublishError(f"no decision found for {identifier}")
    return matches[-1]


def find_killed_decision(identifier: str, decisions_path: str | Path | None = None) -> dict[str, Any]:
    """Return the latest matching adjudication only when its verdict is ``kill``."""
    row = find_decision(identifier, decisions_path)
    if str(row.get("verdict") or "") != "kill":
        raise PublishError(f"decision {identifier} is not a killed adjudication")
    return row


def _manifest_source(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    manifest = row.get("data_manifest")
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("schema_version", SERIES_SCHEMA_VERSION), int)
        or not isinstance(manifest.get("series"), list)
    ):
        raise PublishError("decision is missing data_manifest.series reproducibility metadata")
    return [dict(item) for item in manifest["series"] if isinstance(item, dict)]


def _require_complete_capture(row: Mapping[str, Any]) -> None:
    badge = row.get("reproducibility")
    if not isinstance(badge, dict) or badge.get("status") != "available":
        reason = (
            str(badge.get("reason") or "series_access_not_captured")
            if isinstance(badge, dict) else "series_access_not_captured"
        )
        raise PublishError(
            "decision reproducibility is unavailable; publication refused: " + reason
        )
    manifest = row.get("data_manifest")
    rows = manifest.get("series") if isinstance(manifest, dict) else None
    access = manifest.get("series_access") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(access, dict):
        raise PublishError(
            "decision lacks complete observed series-access capture; publication refused"
        )
    for item in rows:
        if (
            not isinstance(item, dict)
            or item.get("format") != "penrose.series.v1"
            or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("raw_file_sha256") or ""))
            or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("series_merkle_root") or ""))
        ):
            raise PublishError(
                "decision lacks complete observed-series hashes; publication refused"
            )
    if not isinstance(row.get("reproduction"), dict):
        raise PublishError("decision is missing reproduction metadata; publication refused")


def _manifest_series_access(row: Mapping[str, Any]) -> dict[str, Any] | None:
    manifest = row.get("data_manifest")
    value = manifest.get("series_access") if isinstance(manifest, dict) else None
    if value is None:
        return None
    if not isinstance(value, dict):
        raise PublishError("decision series-access provenance is malformed")
    return json.loads(json.dumps(value, sort_keys=True))


def _reproduction_source(row: Mapping[str, Any]) -> dict[str, Any]:
    value = row.get("reproduction")
    if not isinstance(value, dict):
        raise PublishError("decision is missing a structured reproduction object")
    if value.get("schema_version") != REPRODUCTION_SCHEMA_VERSION:
        raise PublishError("decision reproduction schema version is unsupported")
    if value.get("kind") != "python_entrypoint":
        raise PublishError("decision reproduction kind is unsupported")
    if "entrypoint" in value:
        if value.get("runtime") != "python":
            raise PublishError("decision reproduction runtime is unsupported")
        if value.get("entrypoint", {}).get("path") != "reproduction.py":
            raise PublishError("decision reproduction entrypoint is unsupported")
        if value.get("output") != {"field": "verdict", "format": "penrose.verdict.v1"}:
            raise PublishError("decision reproduction output is unsupported")
    return dict(value)


def _write_inputs(work: Path, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rendered: list[dict[str, Any]] = []
    roots: dict[str, str] = {}
    seen: set[str] = set()
    for item in sorted(rows, key=lambda value: str(value.get("name") or "")):
        name = str(item.get("name") or "")
        if not _SAFE_NAME.fullmatch(name) or name in seen:
            raise PublishError("series names must be unique safe identifiers")
        seen.add(name)
        source_path = _regular_file(str(item.get("path") or ""), label=f"series {name}")
        source_value = _read_json_file(source_path)
        observations = _series_observations(source_value)
        relative = Path("inputs") / f"{name}.series.json"
        producer_snapshot = (
            item.get("format") == "penrose.series.v1"
            and isinstance(source_value, dict)
            and source_value.get("schema_version") == SERIES_SCHEMA_VERSION
            and isinstance(source_value.get("series_metadata"), dict)
        )
        if not producer_snapshot:
            raise PublishError(
                f"series {name} is not an observed canonical admission capture"
            )
        payload = source_path.read_bytes() if producer_snapshot else _json_bytes({
            "schema_version": SERIES_SCHEMA_VERSION, "observations": observations,
        })
        target = work / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        raw_hash = _sha256_bytes(payload)
        root = commons.merkle_root({timestamp: value for timestamp, value in observations})
        if raw_hash != item.get("raw_file_sha256"):
            raise PublishError(f"series raw-file commitment changed before publish: {name}")
        if root != item.get("series_merkle_root"):
            raise PublishError(f"series Merkle commitment changed before publish: {name}")
        roots[name] = root
        entry = {
            "name": name,
            "path": relative.as_posix(),
            "format": "penrose.series.v1",
            "raw_file_sha256": raw_hash,
            "series_merkle_root": root,
        }
        for key in (
            "source", "endpoint", "retrieval_timestamp", "transformations",
            "missing_data_policy", "unit", "series_metadata", "exact_canonical_observations",
            "requested_names",
        ):
            if key in item:
                entry[key] = item[key]
        provenance = item.get("license_or_provenance") or item.get("license") or item.get("provenance")
        if provenance:
            entry["license_or_provenance"] = provenance
        rendered.append(entry)
    if not rendered:
        raise PublishError("at least one declared series is required")
    return rendered, roots


def _copy_reproduction(work: Path, source: dict[str, Any], series: list[dict[str, Any]]) -> dict[str, Any]:
    entrypoint = source.get("entrypoint") if isinstance(source.get("entrypoint"), dict) else None
    if entrypoint is not None:
        module_path = Path(__file__).resolve().parent / "sandbox_image" / "reproduction.py"
        callable_name = str(entrypoint.get("callable") or "")
        declared_inputs = source.get("inputs")
        expected_inputs = [
            {"name": item["name"], "path": item["path"], "format": item["format"]}
            for item in series
        ]
        if declared_inputs != expected_inputs:
            raise PublishError("decision reproduction inputs do not match its data manifest")
    else:  # v1 fixture/backward-compatible producer seam
        module_path = _regular_file(str(source.get("module_path") or ""), label="reproduction module")
        callable_name = str(source.get("callable") or "reproduce")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", callable_name):
        raise PublishError("reproduction callable is invalid")
    target = work / "reproduction.py"
    target.write_bytes(module_path.read_bytes())
    return {
        "schema_version": REPRODUCTION_SCHEMA_VERSION,
        "kind": "python_entrypoint",
        "runtime": "python",
        "entrypoint": {"path": "reproduction.py", "callable": callable_name},
        "inputs": [
            {"name": item["name"], "path": item["path"], "format": item["format"]}
            for item in series
        ],
        "parameters": source.get("parameters") if isinstance(source.get("parameters"), dict) else {},
        "output": {"format": "penrose.verdict.v1", "field": "verdict"},
    }


def _copy_lockfile(work: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    source = Path(__file__).resolve().parent / "sandbox_image" / "requirements.lock"
    if not source.is_file():
        raise PublishError("W10 dependency lockfile is unavailable")
    relative = Path("environment") / "requirements.lock"
    target = work / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    digest = _sha256_file(target)
    if expected_sha256 and digest != expected_sha256:
        raise PublishError("W10 dependency lock changed since adjudication")
    return {"path": relative.as_posix(), "sha256": digest, "sandbox": "W10"}


def _file_descriptor(work: Path) -> dict[str, str]:
    return {
        path.relative_to(work).as_posix(): _sha256_file(path)
        for path in sorted(work.rglob("*"))
        if path.is_file() and path.name != "bundle.json"
    }


def _canonical_access_rows(value: Any, *, label: str) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise PublishError(f"{label} must be a list")
    rows: list[dict[str, str]] = []
    pairs: set[tuple[str, str]] = set()
    requested_targets: dict[str, str] = {}
    for item in value:
        if not isinstance(item, dict) or set(item) != {"requested_name", "resolved_key"}:
            raise PublishError(f"{label} contains an invalid mapping")
        requested = item.get("requested_name")
        resolved = item.get("resolved_key")
        if not isinstance(requested, str) or not requested or not isinstance(resolved, str) or not resolved:
            raise PublishError(f"{label} contains an invalid series name")
        pair = (requested, resolved)
        if pair in pairs:
            raise PublishError(f"{label} contains duplicate mappings")
        prior = requested_targets.get(requested)
        if prior is not None and prior != resolved:
            raise PublishError(f"{label} contains conflicting mappings")
        requested_targets[requested] = resolved
        pairs.add(pair)
        rows.append({"requested_name": requested, "resolved_key": resolved})
    canonical = sorted(rows, key=lambda row: (row["requested_name"], row["resolved_key"]))
    if rows != canonical:
        raise PublishError(f"{label} is not canonicalized")
    return canonical


def _validate_series_access(
    value: dict[str, Any], series: list[dict[str, Any]],
) -> list[dict[str, str]]:
    required = {
        "runner_observed", "trusted_parent", "declared_resolved",
        "effective_resolved", "requested_to_resolved", "honesty_subset",
    }
    if set(value) != required:
        raise PublishError("decision series-access provenance has an unsupported schema")
    observed = _canonical_access_rows(value["runner_observed"], label="runner-observed access")
    parent = _canonical_access_rows(value["trusted_parent"], label="trusted-parent access")
    combined = _canonical_access_rows(
        value["requested_to_resolved"], label="combined series access"
    )
    expected_combined = [
        {"requested_name": requested, "resolved_key": resolved}
        for requested, resolved in sorted({
            (row["requested_name"], row["resolved_key"])
            for row in [*observed, *parent]
        })
    ]
    if combined != expected_combined:
        raise PublishError("combined series access does not match observed and parent reads")
    names = sorted(item["name"] for item in series)
    effective = value.get("effective_resolved")
    if not isinstance(effective, list) or effective != names:
        raise PublishError("consumed series do not exactly match the data manifest")
    if sorted({row["resolved_key"] for row in combined}) != names:
        raise PublishError("series access does not cover exactly the consumed series")
    declared = value.get("declared_resolved")
    if declared is not None:
        if not isinstance(declared, list) or declared != sorted(set(declared)):
            raise PublishError("declared series bindings are not canonicalized")
        subset = set(row["resolved_key"] for row in observed).issubset(declared)
        if not subset or value.get("honesty_subset") is not True:
            raise PublishError("runner-observed series are not a subset of declared bindings")
    elif value.get("honesty_subset") is not None:
        raise PublishError("series honesty status exists without declared bindings")
    return combined


def _prepublication_replay(
    *,
    work: Path,
    row: Mapping[str, Any],
    reproduction: dict[str, Any],
    series: list[dict[str, Any]],
    expected_access: list[dict[str, str]],
) -> dict[str, Any]:
    """Require two identical W10 runs before a modern reduced bundle is published."""
    if not sandbox.docker_available():
        return {
            "status": "not_yet_replay_verified",
            "reason": "docker_unavailable",
            "runs": 0,
        }
    input_files = {item["name"]: work / item["path"] for item in series}
    expected_hashes = {item["name"]: item["raw_file_sha256"] for item in series}
    actual_hashes = {name: _sha256_file(path) for name, path in input_files.items()}
    if actual_hashes != expected_hashes:
        raise PublishError("reduced-bundle series hashes changed before replay")
    results = [
        sandbox.run_reproduction(work / "reproduction.py", input_files, reproduction)
        for _ in range(2)
    ]
    replay_accesses: list[list[dict[str, str]]] = []
    for result in results:
        if not isinstance(result, dict) or not result.get("ok"):
            raise PublishError(
                "reduced-bundle W10 replay failed: "
                + str((result or {}).get("reason") or "invalid replay result")
            )
        accesses = _canonical_access_rows(
            result.get("_series_accesses"), label="W10 replay access"
        )
        replay_accesses.append(accesses)
        if _json_bytes({"verdict": result.get("verdict")}) != _json_bytes({"verdict": row.get("verdict")}):
            raise PublishError("reduced-bundle W10 replay verdict differed byte-for-byte")
        if {name: _sha256_file(path) for name, path in input_files.items()} != expected_hashes:
            raise PublishError("reduced-bundle series hashes changed during replay")
    if results[0].get("verdict") != results[1].get("verdict") or replay_accesses[0] != replay_accesses[1]:
        raise PublishError("reduced-bundle W10 replay was nondeterministic")
    if replay_accesses[0] != expected_access:
        raise PublishError("reduced-bundle W10 replay read-set differed from adjudication")
    replay_resolved = sorted({item["resolved_key"] for item in replay_accesses[0]})
    if replay_resolved != sorted(input_files):
        raise PublishError("reduced-bundle W10 replay did not consume the exact input set")
    return {
        "status": "verified",
        "runs": 2,
        "verdict_sha256": _sha256_bytes(_json_bytes({"verdict": row.get("verdict")})),
        "series_hashes": expected_hashes,
        "resolved_reads": sorted(input_files),
    }


def publish_bundle(
    identifier: str,
    *,
    decisions_path: str | Path | None = None,
    output_root: str | Path = DEFAULT_OUTPUT,
    writeup_path: str | Path | None = None,
    private_key_pem: str | bytes | None = None,
    trusted_public_key_path: str | Path | None = DEFAULT_PUBLIC_KEY,
) -> dict[str, Any]:
    """Assemble one deterministic signed adjudication bundle without network access."""
    row = find_decision(identifier, decisions_path)
    verdict = str(row.get("verdict") or "").strip()
    if not verdict:
        raise PublishError(f"decision {identifier} is missing its verdict")
    if verdict == "duplicate":
        raise PublishError(
            f"decision {identifier} is duplicate provenance, not an adjudication"
        )
    _require_complete_capture(row)
    manifest_rows = _manifest_source(row)
    series_access_source = _manifest_series_access(row)
    if len(manifest_rows) > MAX_OUTPUT_COLUMNS:
        raise PublishError(
            f"adjudication consumed {len(manifest_rows)} series; the reproducible-bundle "
            f"mount contract supports up to {MAX_OUTPUT_COLUMNS}"
        )
    key_material = private_key_pem or os.environ.get("PENROSE_PUBLISHER_PRIVATE_KEY", "")
    if not key_material:
        raise PublisherKeyError(
            "publisher private key is missing; configure PENROSE_PUBLISHER_PRIVATE_KEY through the secret seam"
        )
    public_pem = public_key_from_private(key_material)
    trust_path = Path(trusted_public_key_path) if trusted_public_key_path else None
    if trust_path is not None:
        if not trust_path.is_file():
            raise PublishError(f"publisher public key file not found: {trust_path}")
        if trust_path.read_text(encoding="ascii") != public_pem:
            raise PublishError("publisher private key does not match PUBLISHER_PUBKEY")

    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".publish-", dir=output))
    try:
        series, roots = _write_inputs(work, manifest_rows)
        base_footprint = commons.data_footprint_from_row(row)
        reproduction_source = _reproduction_source(row)
        reproduction = _copy_reproduction(work, reproduction_source, series)
        pinned = reproduction.get("parameters", {})
        pinned_engine = pinned.get("engine") if isinstance(pinned.get("engine"), dict) else None
        if pinned_engine:
            if pinned_engine.get("source_sha256") != engine_source_sha256():
                raise PublishError("engine source changed since adjudication")
            reproduction["engine"] = dict(pinned_engine)
        else:
            reproduction["engine"] = {"commit_sha": "unknown"}
        pinned_lock = pinned.get("dependency_lock") if isinstance(pinned.get("dependency_lock"), dict) else {}
        reproduction["dependency_lock"] = _copy_lockfile(work, pinned_lock.get("sha256"))
        if series_access_source is not None:
            expected_access = _validate_series_access(series_access_source, series)
            reproduction["prepublication_replay"] = _prepublication_replay(
                work=work,
                row=row,
                reproduction=reproduction,
                series=series,
                expected_access=expected_access,
            )
        (work / "reproduction.json").write_bytes(_json_bytes(reproduction))
        (work / "PUBLISHER_PUBKEY").write_text(public_pem, encoding="ascii")

        if writeup_path is not None:
            source = _regular_file(writeup_path, label="writeup")
            (work / "writeup.md").write_bytes(source.read_bytes())

        manifest_core = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "series": series,
            "data_footprint": base_footprint,
            "merkle_data_footprint": {
                "series_merkle_roots": roots,
                "root": commons.merkle_root(roots),
            },
        }
        if series_access_source is not None:
            manifest_core["series_access"] = series_access_source
        manifest_hash = commons.sha256_json(manifest_core)
        data_manifest = {**manifest_core, "manifest_hash": manifest_hash}
        (work / "data_manifest.json").write_bytes(_json_bytes(data_manifest))
        bound_artifacts = {
            relative: digest for relative, digest in _file_descriptor(work).items()
            if relative in {
                "reproduction.py", "reproduction.json", "environment/requirements.lock", "writeup.md"
            }
        }
        footprint = {
            **base_footprint,
            "published_data_manifest_hash": manifest_hash,
            "reproduction_artifacts": bound_artifacts,
            "research_record": {
                "decision_id": str(row.get("decision_id") or ""),
                "claim_id": str(row.get("claim_id") or ""),
            },
        }
        spec = commons._read_spec_for_claim(row)
        if series_access_source is not None:
            footprint["series_access"] = series_access_source
            footprint["prepublication_replay"] = reproduction.get("prepublication_replay")
        receipt = commons.build_receipt(row, spec, footprint, roots)
        pinned_gates = pinned.get("gate_config") if isinstance(pinned.get("gate_config"), dict) else None
        if pinned_gates is not None:
            receipt["config_hash"] = commons.sha256_json({
                key: pinned_gates[key]
                for key in commons.GATE_CONFIG_KEYS
                if key in pinned_gates
            })
            receipt["receipt_hash"] = commons.sha256_json({
                key: value for key, value in receipt.items() if key != "receipt_hash"
            })
        receipt = commons.sign_receipt(receipt, key_material)
        if receipt.get("signature_alg") != "ed25519" or not receipt.get("signature"):
            note = str(receipt.get("signature_note") or "Ed25519 signing failed")
            raise PublisherKeyError(note)
        (work / "receipt.json").write_bytes(_json_bytes(receipt))

        descriptor = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "record_type": "penrose.reproducible-adjudication",
            "decision_id": str(row.get("decision_id") or ""),
            "claim_id": str(row.get("claim_id") or ""),
            "verdict": verdict,
            "files": _file_descriptor(work),
        }
        content_hash = commons.sha256_json(descriptor)
        bundle_index = {**descriptor, "content_hash": content_hash}
        (work / "bundle.json").write_bytes(_json_bytes(bundle_index))
        destination = output / content_hash
        if destination.exists():
            if not destination.is_dir() or (destination / "bundle.json").read_bytes() != (work / "bundle.json").read_bytes():
                raise PublishError("content-addressed destination exists with different content")
            shutil.rmtree(work)
        else:
            work.replace(destination)
        return {"content_hash": content_hash, "bundle": str(destination), "verdict": verdict}
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
