"""Verify a shared independently reproducible adjudication bundle."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Mapping

from . import commons
from .corpus_publish import BUNDLE_SCHEMA_VERSION, REPRODUCTION_SCHEMA_VERSION
from .pipeline import sandbox


class VerificationError(ValueError):
    """A shared research record failed a closed verification check."""


@dataclass(frozen=True)
class VerifiedBundleMetadata:
    """Read-only bundle material authenticated before any reproduction runs."""

    root: Path
    index: dict[str, Any]
    receipt: dict[str, Any]
    data_manifest: dict[str, Any]
    reproduction: dict[str, Any]
    bundled_series: frozenset[str]


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise VerificationError(f"{path.name} must contain a JSON object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative(root: Path, value: Any) -> Path:
    text = str(value or "")
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise VerificationError("bundle contains an unsafe relative path")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file() or resolved.is_symlink():
        raise VerificationError("bundle references a missing or unsafe file")
    return resolved


def _declared_relative(root: Path, value: Any) -> Path:
    """Resolve a safe bundle-relative declaration without requiring it to exist."""
    text = str(value or "")
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise VerificationError("bundle contains an unsafe relative path")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise VerificationError("bundle contains an unsafe relative path")
    return resolved


def _bundle_root(bundle: str | Path | Mapping[str, Any]) -> Path:
    value: Any = bundle
    if isinstance(bundle, Mapping):
        value = bundle.get("bundle_path") or bundle.get("path") or bundle.get("bundle")
        if not isinstance(value, (str, Path)):
            raise VerificationError("bundle object must declare a bundle path")
    return Path(value).expanduser().resolve()


def _receipt_hash_payload(receipt: dict[str, Any]) -> dict[str, Any]:
    excluded = {"receipt_hash", "signature", "signature_alg", "signature_note", "public_key_pem"}
    return {key: value for key, value in receipt.items() if key not in excluded}


def _series_observations(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("schema_version") != 1 or not isinstance(value.get("observations"), list):
        raise VerificationError("series input has an unsupported schema")
    observations: dict[str, Any] = {}
    for item in value["observations"]:
        if not isinstance(item, list) or len(item) != 2 or str(item[0]) in observations:
            raise VerificationError("series input contains an invalid observation")
        observations[str(item[0])] = item[1]
    return observations


def _shipped_publisher_key_bytes() -> bytes | None:
    """Read the installed trust anchor, failing closed when it is unavailable."""
    try:
        return resources.files("penrose").joinpath("PUBLISHER_PUBKEY").read_bytes()
    except (AttributeError, OSError, TypeError):
        return None


def _publisher_authenticated(
    metadata: VerifiedBundleMetadata,
    *,
    anchor: bytes | None = None,
) -> bool:
    """Authenticate a receipt only against verifier-controlled trust material."""
    trust_anchor = _shipped_publisher_key_bytes() if anchor is None else anchor
    if trust_anchor is None:
        return False
    try:
        anchor_pem = trust_anchor.decode("ascii")
    except (AttributeError, UnicodeDecodeError):
        return False
    ok, reason = commons._verify_signature_with_key(metadata.receipt, anchor_pem)
    return ok and reason == "signature_ok"


def _trusted_reproduction_path() -> Path:
    """Return the verifier-owned reviewed harness; never consult bundle material."""
    path = Path(__file__).resolve().parent / "sandbox_image" / "reproduction.py"
    if not path.is_file() or path.is_symlink():
        raise VerificationError("verifier-owned reproduction harness is unavailable")
    return path


def _validate_reproduction(root: Path, value: dict[str, Any]) -> tuple[Path, dict[str, Path]]:
    if value.get("schema_version") != REPRODUCTION_SCHEMA_VERSION:
        raise VerificationError("unsupported reproduction schema version")
    if value.get("kind") != "python_entrypoint" or value.get("runtime") != "python":
        raise VerificationError("unsupported reproduction kind")
    entrypoint = value.get("entrypoint")
    if not isinstance(entrypoint, dict) or entrypoint.get("path") != "reproduction.py":
        raise VerificationError("reproduction entrypoint is invalid")
    if entrypoint.get("callable") != "reproduce":
        raise VerificationError("reproduction callable is invalid")
    if value.get("output") != {"field": "verdict", "format": "penrose.verdict.v1"}:
        raise VerificationError("reproduction output schema is invalid")
    inputs = value.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise VerificationError("reproduction inputs are missing")
    mounted: dict[str, Path] = {}
    for item in inputs:
        if not isinstance(item, dict) or item.get("format") != "penrose.series.v1":
            raise VerificationError("reproduction input declaration is invalid")
        name = str(item.get("name") or "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name) or name in mounted:
            raise VerificationError("reproduction input name is invalid")
        mounted[name] = _safe_relative(root, item.get("path"))
    # The bundle copy is authenticated as historical publication material, but
    # it is deliberately not resolved or returned as executable code here.
    return _trusted_reproduction_path(), mounted


def _verification_label(publisher_authenticated: bool) -> dict[str, Any]:
    return {
        "publisher_authenticated": publisher_authenticated,
        "verification_scope": (
            "PUBLISHER_AUTHENTICATED" if publisher_authenticated else "INTEGRITY_ONLY"
        ),
        "integrity_only": not publisher_authenticated,
    }


def load_verified_bundle(
    bundle: str | Path | Mapping[str, Any],
    *,
    expected_public_key_path: str | Path | None = None,
    allow_missing_series: bool = False,
) -> tuple[dict[str, Any], VerifiedBundleMetadata | None]:
    """Authenticate bundle metadata and data commitments without executing it.

    ``allow_missing_series`` exists only for metadata-only assessments of bundles
    that explicitly require a later refetch. Present files are always hashed and
    checked; an absent declaration is never treated as bundled.
    """
    checks: list[dict[str, str]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    try:
        root = _bundle_root(bundle)
        index = _load_json(root / "bundle.json")
        if index.get("schema_version") != BUNDLE_SCHEMA_VERSION:
            raise VerificationError("unsupported bundle schema version")
        files = index.get("files")
        if not isinstance(files, dict) or not files:
            raise VerificationError("bundle file descriptor is missing")
        for relative, expected in sorted(files.items()):
            path = _safe_relative(root, relative)
            if _sha256_file(path) != str(expected):
                raise VerificationError(f"file hash mismatch: {relative}")
        descriptor = {key: value for key, value in index.items() if key != "content_hash"}
        if commons.sha256_json(descriptor) != index.get("content_hash"):
            raise VerificationError("bundle content hash mismatch")
        record("bundle_integrity", True, f"content hash {index['content_hash']}")
    except Exception as exc:  # noqa: BLE001 - hostile shared-record boundary must fail closed
        record("bundle_integrity", False, f"{type(exc).__name__}: {exc}")
        return {"status": "FAIL", "checks": checks}, None

    try:
        receipt = _load_json(root / "receipt.json")
        public_pem = (root / "PUBLISHER_PUBKEY").read_text(encoding="ascii")
        if receipt.get("public_key_pem") != public_pem:
            raise VerificationError("receipt key does not match bundled publisher key")
        if expected_public_key_path is not None:
            expected_pem = Path(expected_public_key_path).read_text(encoding="ascii")
            if public_pem != expected_pem:
                raise VerificationError("bundled publisher key does not match the out-of-band key")
        if receipt.get("receipt_hash") != commons.sha256_json(_receipt_hash_payload(receipt)):
            raise VerificationError("receipt hash mismatch")
        ok, reason = commons._verify_signature(receipt)
        if not ok or reason != "signature_ok" or receipt.get("signature_alg") != "ed25519":
            raise VerificationError(f"signature check failed: {reason}")
        record("signature", True, "Ed25519 signature matches the published public key")
    except Exception as exc:  # noqa: BLE001 - hostile signature material must fail closed
        record("signature", False, f"{type(exc).__name__}: {exc}")
        return {"status": "FAIL", "checks": checks}, None

    try:
        manifest = _load_json(root / "data_manifest.json")
        manifest_core = {key: value for key, value in manifest.items() if key != "manifest_hash"}
        manifest_hash = commons.sha256_json(manifest_core)
        if manifest.get("manifest_hash") != manifest_hash:
            raise VerificationError("data manifest hash mismatch")
        expected_roots = manifest.get("merkle_data_footprint", {}).get("series_merkle_roots")
        if not isinstance(expected_roots, dict):
            raise VerificationError("Merkle data footprint is missing")
        computed: dict[str, str] = {}
        bundled_series: set[str] = set()
        for item in manifest.get("series") or []:
            if not isinstance(item, dict):
                raise VerificationError("data manifest series entry is invalid")
            name = str(item.get("name") or "")
            if not name or name in computed:
                raise VerificationError("data manifest series name is invalid")
            declared_path = _declared_relative(root, item.get("path"))
            if declared_path.is_symlink() or (declared_path.exists() and not declared_path.is_file()):
                raise VerificationError("bundle references a missing or unsafe file")
            if declared_path.is_file():
                path = _safe_relative(root, item.get("path"))
                if _sha256_file(path) != item.get("raw_file_sha256"):
                    raise VerificationError(f"raw file hash mismatch: {name}")
                observations = _series_observations(_load_json(path))
                computed[name] = commons.merkle_root(observations)
                bundled_series.add(name)
            elif allow_missing_series:
                root_value = item.get("series_merkle_root")
                if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("raw_file_sha256") or "")):
                    raise VerificationError(f"raw file commitment is invalid: {name}")
                if not re.fullmatch(r"[0-9a-f]{64}", str(root_value or "")):
                    raise VerificationError(f"series Merkle commitment is invalid: {name}")
                computed[name] = str(root_value)
            else:
                raise VerificationError("bundle references a missing or unsafe file")
            if computed[name] != item.get("series_merkle_root"):
                raise VerificationError(f"series Merkle mismatch: {name}")
        merkle_block = manifest.get("merkle_data_footprint") or {}
        if computed != expected_roots or commons.merkle_root(computed) != merkle_block.get("root"):
            raise VerificationError("Merkle data footprint mismatch")
        if receipt.get("series_merkle_roots") != computed:
            raise VerificationError("receipt series commitments do not match inputs")
        receipt_footprint = receipt.get("data_footprint")
        if not isinstance(receipt_footprint, dict):
            raise VerificationError("signed data footprint is invalid")
        reproduction = _load_json(root / "reproduction.json")
        if receipt_footprint.get("series_access") != manifest.get("series_access"):
            raise VerificationError("signed series-access provenance does not match manifest")
        if receipt_footprint.get("prepublication_replay") != reproduction.get(
            "prepublication_replay"
        ):
            raise VerificationError("signed prepublication replay status does not match reproduction")
        base_footprint = {
            key: value for key, value in receipt_footprint.items()
            if key not in {
                "published_data_manifest_hash", "reproduction_artifacts", "research_record",
                "series_access", "prepublication_replay",
            }
        }
        if base_footprint != manifest.get("data_footprint"):
            raise VerificationError("receipt data footprint does not match manifest")
        if receipt_footprint.get("published_data_manifest_hash") != manifest_hash:
            raise VerificationError("signed data manifest commitment does not match")
        record_identity = receipt_footprint.get("research_record")
        if record_identity != {
            "decision_id": str(index.get("decision_id") or ""),
            "claim_id": str(index.get("claim_id") or ""),
        }:
            raise VerificationError("signed research-record identity does not match bundle")
        artifacts = receipt_footprint.get("reproduction_artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            raise VerificationError("signed reproduction artifact commitments are missing")
        for relative, expected_hash in sorted(artifacts.items()):
            if _sha256_file(_safe_relative(root, relative)) != expected_hash:
                raise VerificationError(f"signed reproduction artifact mismatch: {relative}")
        declared_inputs = {
            str(item.get("name") or "") for item in (reproduction.get("inputs") or [])
            if isinstance(item, dict)
        }
        if declared_inputs != set(computed):
            raise VerificationError("reproduction inputs do not exactly match the data manifest")
        record("data_footprint", True, f"verified {len(computed)} referenced series")
    except Exception as exc:  # noqa: BLE001 - hostile input parsing must fail closed
        record("data_footprint", False, f"{type(exc).__name__}: {exc}")
        return {"status": "FAIL", "checks": checks}, None

    return {"status": "PASS", "checks": checks}, VerifiedBundleMetadata(
        root=root,
        index=index,
        receipt=receipt,
        data_manifest=manifest,
        reproduction=reproduction,
        bundled_series=frozenset(bundled_series),
    )


def verify_bundle(
    bundle: str | Path,
    *,
    expected_public_key_path: str | Path | None = None,
    sandbox_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all checks and return stable PASS/FAIL rows without raising."""
    metadata_report, metadata = load_verified_bundle(
        bundle, expected_public_key_path=expected_public_key_path
    )
    checks = metadata_report["checks"]
    if metadata is None:
        return {**metadata_report, **_verification_label(False)}

    root = metadata.root
    receipt = metadata.receipt
    reproduction = metadata.reproduction
    publisher_authenticated = _publisher_authenticated(metadata)

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    try:
        reproduction = _load_json(root / "reproduction.json")
        module_path, input_paths = _validate_reproduction(root, reproduction)
        runner = sandbox_runner or sandbox.run_reproduction
        command = {
            **reproduction,
            "entrypoint": {"path": "reproduction.py", "callable": "reproduce"},
        }
        result = runner(module_path, input_paths, command)
        if not isinstance(result, dict) or not result.get("ok"):
            raise VerificationError(str((result or {}).get("reason") or "sandbox reproduction failed"))
        manifest_names = {
            str(item.get("name") or "")
            for item in metadata.data_manifest.get("series") or []
            if isinstance(item, dict)
        }
        mounted_names = set(input_paths)
        consumed = result.get("_consumed_series")
        mounted = result.get("_mounted_inputs")
        if (
            not isinstance(consumed, list)
            or any(not isinstance(name, str) for name in consumed)
            or set(consumed) != mounted_names
            or set(consumed) != manifest_names
            or len(consumed) != len(mounted_names)
            or not isinstance(mounted, list)
            or mounted != sorted(mounted_names)
        ):
            raise VerificationError(
                "replay consumed-series set does not exactly match mounted manifest inputs"
            )
        expected_hashes = {
            str(item.get("name") or ""): str(item.get("raw_file_sha256") or "")
            for item in metadata.data_manifest.get("series") or []
            if isinstance(item, dict)
        }
        if result.get("_mounted_input_hashes") != expected_hashes:
            raise VerificationError(
                "replay mounted-input hashes do not match manifest commitments"
            )
        actual = str(result.get("verdict") or "").encode("utf-8")
        expected = str(receipt.get("verdict") or "").encode("utf-8")
        if actual != expected:
            raise VerificationError("sandbox verdict does not byte-match the signed receipt")
        record("sandboxed_reproduction", True, f"verdict byte-matches: {actual.decode('utf-8')}")
    except Exception as exc:  # noqa: BLE001 - sandbox/reproduction boundary must fail closed
        record("sandboxed_reproduction", False, f"{type(exc).__name__}: {exc}")

    status = "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL"
    return {
        "status": status,
        "checks": checks,
        **_verification_label(publisher_authenticated),
    }
