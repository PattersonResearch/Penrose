"""Hostile-code execution boundary for generated and community extensions.

The child receives only three bind mounts: immutable inputs, one immutable module
file, and an empty output directory. Attacker-produced output is bounded and
validated with the standard-library CSV/JSON parsers before pandas objects are
constructed. Docker unavailability always fails closed; untrusted Python is
never imported or executed by the host process.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from .. import config
from ..failures import EngineInvariantError, redact_operator_detail
from ..engine_identity import engine_source_sha256


class ModuleTrustLevel(str, Enum):
    """The only executable-extension trust levels Penrose recognizes."""

    BUILTIN_REVIEWED = "built_in_reviewed"
    OPERATOR_TRUSTED_LOCAL = "operator_trusted_local"
    GENERATED_COMMUNITY_UNTRUSTED = "generated_community_untrusted"


BASE_IMAGE = (
    "python:3.11.15-slim-bookworm@"
    "sha256:f5cf0344c9886ff24d34797578d5d7dd6e8911ae0fe5962bb55d0f89603ec361"
)
_IMAGE_CONTEXT = Path(__file__).resolve().parents[1] / "sandbox_image"
_BUILD_CONTEXT = Path(__file__).resolve().parents[2]
_DEFINITION_FILES = ("Dockerfile", "requirements.lock", "runner.py")
_WORK_ROOT = config.ROOT / ".sandbox_work"
_IMAGE_LABEL = "org.penrose.sandbox.definition-digest"
_BUILT_IMAGE_ID: str | None = None

MAX_MODULE_BYTES = 1024 * 1024
MAX_OUTPUT_FILES = 11
MAX_OUTPUT_TOTAL_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_FILE_BYTES = 32 * 1024 * 1024
MAX_OUTPUT_ROWS = 2_000_000
MAX_OUTPUT_COLUMNS = 64
MAX_JSON_BYTES = 64 * 1024
MAX_REASON_CHARS = 512
MAX_ACCESS_RECORDS = 4096
MAX_ACCESS_NAME_CHARS = 256

_SERIES_OUTPUTS = ("net", "positions", "payoff", "position_signed")
_FRAME_OUTPUT = "wf_frame"
_TYPED_POSITION_OUTPUTS = ("target_position", "executed_position")
_TYPED_FRAME_OUTPUT = "fill_ledger"
_TYPED_JSON_OUTPUT = "execution_report"
_TYPED_OUTPUTS = (*_TYPED_POSITION_OUTPUTS, _TYPED_FRAME_OUTPUT, _TYPED_JSON_OUTPUT)
_OUTPUT_CONTRACT_FAILURE_KIND = "output_contract_violation"
_ALLOWED_OUTPUT_FILES = {
    "access.json",
    "result.json",
    "verdict.json",
    *(f"{name}.csv" for name in _SERIES_OUTPUTS),
    f"{_FRAME_OUTPUT}.csv",
    *(f"{name}.csv" for name in _TYPED_POSITION_OUTPUTS),
    f"{_TYPED_FRAME_OUTPUT}.csv",
    f"{_TYPED_JSON_OUTPUT}.json",
}


def _definition_digest() -> str:
    digest = hashlib.sha256()
    for name in _DEFINITION_FILES:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((_IMAGE_CONTEXT / name).read_bytes())
        digest.update(b"\0")
    digest.update(b"penrose-engine\0")
    digest.update(engine_source_sha256().encode("ascii"))
    digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


SANDBOX_DEFINITION_DIGEST = _definition_digest()
IMAGE = f"penrose-sandbox:w10-{SANDBOX_DEFINITION_DIGEST.split(':', 1)[1][:20]}"


def classify_module_trust(module: Any) -> ModuleTrustLevel:
    """Classify code without accepting a self-asserted trust promotion.

    Generated/community markers can only lower trust. Built-in status is derived
    from the installed Penrose package path and module namespace; a local module
    cannot become reviewed by assigning an attribute to itself.
    """
    declared = str(getattr(module, "__penrose_trust_level__", "") or "").strip().lower()
    if getattr(module, "__auto_generated__", False) or declared in {
        "community",
        "community_untrusted",
        "generated_community_untrusted",
        ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED.value,
    }:
        return ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED

    raw_path = str(getattr(module, "__file__", "") or "")
    namespace = str(getattr(module, "__name__", "") or getattr(module, "__module__", "") or "")
    if raw_path:
        try:
            path = Path(raw_path).resolve(strict=True)
            package_root = Path(__file__).resolve().parents[1]
            if path.is_relative_to(package_root) and namespace.startswith("penrose."):
                return ModuleTrustLevel.BUILTIN_REVIEWED
        except (OSError, RuntimeError, ValueError):
            pass
    return ModuleTrustLevel.OPERATOR_TRUSTED_LOCAL


def requires_sandbox(module: Any) -> bool:
    return classify_module_trust(module) is ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED


def declared_source_trust(metadata: dict) -> ModuleTrustLevel:
    """Interpret static AST metadata; source declarations may only lower trust."""
    declared = str(metadata.get("trust_level") or "").strip().lower()
    if metadata.get("auto_generated") or declared in {
        "community",
        "community_untrusted",
        "generated_community_untrusted",
        ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED.value,
    }:
        return ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED
    return ModuleTrustLevel.OPERATOR_TRUSTED_LOCAL


def image_capability_receipt(*, image_id: str | None = None) -> dict:
    """Stable extension-execution identity suitable for capabilities/P6 receipts."""
    receipt = {
        "definition_digest": SANDBOX_DEFINITION_DIGEST,
        "image_reference": IMAGE,
        "base_image": BASE_IMAGE,
        "trust_levels": [level.value for level in ModuleTrustLevel],
        "untrusted_execution": "docker_required_fail_closed",
        "output_contract": "bounded-json-csv-v1",
    }
    if image_id and image_id.startswith("sha256:"):
        receipt["docker_image_id"] = image_id
    return receipt


def docker_available() -> bool:
    """True iff the Docker CLI and daemon are reachable."""
    try:
        return subprocess.run(
            ["docker", "info"], capture_output=True, timeout=12, text=True
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _inspect_image() -> dict | None:
    result = subprocess.run(
        ["docker", "image", "inspect", IMAGE],
        capture_output=True,
        timeout=15,
        text=True,
    )
    if result.returncode != 0:
        return None
    stdout = getattr(result, "stdout", "")
    if not isinstance(stdout, str) or not stdout:
        return None
    parsed = json.loads(stdout)
    if not isinstance(parsed, list) or len(parsed) != 1 or not isinstance(parsed[0], dict):
        return None
    return parsed[0]


def _image_matches_definition(image: dict | None) -> bool:
    if not isinstance(image, dict):
        return False
    labels = ((image.get("Config") or {}).get("Labels") or {})
    image_id = image.get("Id")
    return (
        isinstance(labels, dict)
        and labels.get(_IMAGE_LABEL) == SANDBOX_DEFINITION_DIGEST
        and isinstance(image_id, str)
        and image_id.startswith("sha256:")
    )


def ensure_image() -> bool:
    """Ensure the reviewed, content-addressed static build is locally available."""
    global _BUILT_IMAGE_ID
    try:
        inspected = _inspect_image()
        if _image_matches_definition(inspected):
            _BUILT_IMAGE_ID = inspected["Id"]
            return True
        if not _IMAGE_CONTEXT.is_dir() or any(
            not (_IMAGE_CONTEXT / name).is_file() for name in _DEFINITION_FILES
        ):
            return False
        build = subprocess.run(
            [
                "docker",
                "build",
                "--pull=false",
                "--build-arg",
                f"PENROSE_SANDBOX_DEFINITION_DIGEST={SANDBOX_DEFINITION_DIGEST}",
                "--tag",
                IMAGE,
                "--file",
                str(_IMAGE_CONTEXT / "Dockerfile"),
                str(_BUILD_CONTEXT),
            ],
            capture_output=True,
            timeout=900,
            text=True,
        )
        inspected = _inspect_image() if build.returncode == 0 else None
        if _image_matches_definition(inspected):
            _BUILT_IMAGE_ID = inspected["Id"]
            return True
        return False
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, TypeError, ValueError):
        return False


def _mounted(host_path: Path, container_path: str, *, readonly: bool) -> str:
    fields = ["type=bind", f"src={host_path}", f"dst={container_path}"]
    if readonly:
        fields.append("readonly")
    return ",".join(fields)


def build_run_argv(work: Path, *, container_name: str, timeout: int = 120) -> list[str]:
    """Build the security-critical Docker argv without contacting Docker."""
    cpu_seconds = max(1, min(int(timeout) + 5, 3600))
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--hostname",
        "penrose-sandbox",
        "--init",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges=true",
        "--user=65532:65532",
        "--pids-limit=64",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1.0",
        "--ulimit=nofile=64:64",
        # 32 MiB per file, matching the runner's MAX_FILE_BYTES and the host-side
        # MAX_OUTPUT_FILE_BYTES readback cap. The former 64 KiB was sized for tiny
        # planted fixtures and rejected (EFBIG) the first real multi-decade series
        # (e.g. 37 years of daily crude ~= 280 KB) materialized for a module to read.
        "--ulimit=fsize=33554432:33554432",
        "--ulimit=core=0:0",
        f"--ulimit=cpu={cpu_seconds}:{cpu_seconds}",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--env=PENROSE_SANDBOX=1",
        "--env=HOME=/nonexistent",
        "--env=PYTHONHASHSEED=0",
        "--mount",
        _mounted(work / "in", "/work/in", readonly=True),
        "--mount",
        _mounted(work / "mod", "/mod", readonly=True),
        "--mount",
        _mounted(work / "out", "/work/out", readonly=False),
        IMAGE,
    ]


def _read_regular_source(path_value: str) -> bytes:
    raw = Path(path_value)
    if ".." in raw.parts:
        raise EngineInvariantError("The extension path is unsafe; review is required.")
    path = raw if raw.is_absolute() else Path.cwd() / raw
    path = path.absolute()
    for candidate in reversed((path, *path.parents)):
        try:
            if stat.S_ISLNK(candidate.lstat().st_mode):
                raise EngineInvariantError("The extension path is unsafe; review is required.")
        except FileNotFoundError:
            if candidate == path:
                raise EngineInvariantError("The extension module is unavailable.") from None
            continue
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_MODULE_BYTES:
        raise EngineInvariantError("The extension module is not a bounded regular file.")
    payload = path.read_bytes()
    after = path.stat(follow_symlinks=False)
    if (
        len(payload) != before.st_size
        or (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size)
        != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size)
    ):
        raise EngineInvariantError("The extension module changed while it was admitted.")
    return payload


def _prepare_work(module_source: bytes, bundle: Any, claim: Any, cost_frac: float) -> Path:
    if _WORK_ROOT.exists() and _WORK_ROOT.is_symlink():
        raise EngineInvariantError("The sandbox workspace is unsafe; operator review is required.")
    _WORK_ROOT.mkdir(mode=0o700, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="sbx_", dir=_WORK_ROOT))
    os.chmod(work, 0o700)
    for name, mode in (("in", 0o755), ("mod", 0o755), ("out", 0o755)):
        (work / name).mkdir(mode=mode)

    manifest = {"series": {}, "cost_frac": float(cost_frac)}
    canonical_capture = dict(getattr(bundle, "_reproduction_capture", {}) or {})
    # Host admission inspects every mounted value but is not module consumption.
    # DataBundle.series is instrumented for trusted in-process modules, so bypass
    # that hook while constructing the runner-owned immutable input manifest.
    series_items = (
        dict.items(bundle.series)
        if isinstance(bundle.series, dict)
        else bundle.series.items()
    )
    for index, (name, series) in enumerate(series_items):
        data = getattr(series, "data", None)
        if data is None or not getattr(series, "available", False):
            continue
        captured = canonical_capture.get(str(name))
        if _capture_entry_complete(captured):
            source = Path(str(captured.get("path") or ""))
            try:
                before = source.stat(follow_symlinks=False)
                if source.is_symlink() or not stat.S_ISREG(before.st_mode):
                    raise EngineInvariantError("A canonical sandbox input was not a regular file.")
                payload = source.read_bytes()
                after = source.stat(follow_symlinks=False)
            except EngineInvariantError:
                raise
            except OSError:
                # The scientific input remains mountable from the admitted
                # in-memory Series. If the runner consumes it, initial access
                # validation will classify the missing capture as unavailable.
                payload = None
            if payload is not None:
                if len(payload) != before.st_size or (
                    before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size
                ) != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
                    raise EngineInvariantError("A canonical sandbox input changed after admission.")
                if hashlib.sha256(payload).hexdigest() != captured.get("raw_file_sha256"):
                    raise EngineInvariantError("A canonical sandbox input changed after admission.")
                target = work / "in" / f"series__{index}.json"
                target.write_bytes(payload)
                input_format = "penrose.series.v1"
            else:
                target = work / "in" / f"series__{index}.parquet"
                pd.DataFrame({"t": pd.Series(data.index).astype(str), "v": data.values}).to_parquet(target)
                input_format = "parquet"
        else:
            target = work / "in" / f"series__{index}.parquet"
            pd.DataFrame({"t": pd.Series(data.index).astype(str), "v": data.values}).to_parquet(target)
            input_format = "parquet"
        os.chmod(target, 0o444)
        manifest["series"][name] = {
            "idx": index,
            "provenance": getattr(series, "provenance", ""),
            "format": input_format,
        }

    claim_json = asdict(claim) if is_dataclass(claim) else {
        key: getattr(claim, key)
        for key in vars(claim)
        if isinstance(getattr(claim, key), (str, int, float))
    }
    files = {
        work / "in" / "manifest.json": json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8"),
        work / "in" / "claim.json": json.dumps(
            claim_json, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8"),
        work / "mod" / "impl.py": module_source,
    }
    for path, payload in files.items():
        path.write_bytes(payload)
        os.chmod(path, 0o444)
    os.chmod(work / "mod", 0o555)
    # The child cannot create an unbounded number of host files: it may only fill
    # this fixed allowlist, each bounded by RLIMIT_FSIZE/our post-run validator.
    for name in sorted(_ALLOWED_OUTPUT_FILES):
        target = work / "out" / name
        target.touch(mode=0o666)
        os.chmod(target, 0o666)
    os.chmod(work / "out", 0o555)
    return work


def _prepare_reproduction_work(
    module_source: bytes,
    input_files: dict[str, Path],
    command: dict[str, Any],
) -> tuple[Path, dict[str, str]]:
    """Prepare explicit immutable mounts for a versioned research reproduction."""
    if _WORK_ROOT.exists() and _WORK_ROOT.is_symlink():
        raise EngineInvariantError("The sandbox workspace is unsafe; operator review is required.")
    if not 1 <= len(input_files) <= MAX_OUTPUT_COLUMNS:
        raise EngineInvariantError("Reproduction inputs exceeded the bounded mount contract.")
    _WORK_ROOT.mkdir(mode=0o700, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="repro_", dir=_WORK_ROOT))
    os.chmod(work, 0o700)
    for name, mode in (("in", 0o755), ("mod", 0o755), ("out", 0o755)):
        (work / name).mkdir(mode=mode)
    (work / "in" / "inputs").mkdir(mode=0o755)

    declared: dict[str, str] = {}
    admitted_hashes: dict[str, str] = {}
    for index, (name, source) in enumerate(sorted(input_files.items())):
        before = source.stat(follow_symlinks=False)
        if source.is_symlink() or not stat.S_ISREG(before.st_mode) or before.st_size > MAX_OUTPUT_FILE_BYTES:
            raise EngineInvariantError("A reproduction input is not a bounded regular file.")
        payload = source.read_bytes()
        after = source.stat(follow_symlinks=False)
        if len(payload) != before.st_size or (
            before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size
        ) != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
            raise EngineInvariantError("A reproduction input changed while it was admitted.")
        relative = f"inputs/{index}.json"
        target = work / "in" / relative
        target.write_bytes(payload)
        os.chmod(target, 0o444)
        declared[name] = relative
        admitted_hashes[name] = hashlib.sha256(payload).hexdigest()

    entrypoint = command["entrypoint"]
    manifest = {
        "schema_version": 1,
        "mode": "reproduce_verdict",
        "callable": str(entrypoint["callable"]),
        "inputs": declared,
        "parameters": command.get("parameters") if isinstance(command.get("parameters"), dict) else {},
    }
    files = {
        work / "in" / "reproduction.json": json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8"),
        work / "mod" / "impl.py": module_source,
    }
    for path, payload in files.items():
        path.write_bytes(payload)
        os.chmod(path, 0o444)
    os.chmod(work / "in" / "inputs", 0o555)
    os.chmod(work / "mod", 0o555)
    for name in sorted(_ALLOWED_OUTPUT_FILES):
        target = work / "out" / name
        target.touch(mode=0o666)
        os.chmod(target, 0o666)
    os.chmod(work / "out", 0o555)
    return work, admitted_hashes


def _output_inventory(output: Path) -> dict[str, int]:
    inventory: dict[str, int] = {}
    total = 0
    with os.scandir(output) as entries:
        for entry in entries:
            if entry.name not in _ALLOWED_OUTPUT_FILES or entry.name in inventory:
                raise EngineInvariantError("Sandbox output contained an undeclared artifact.")
            info = entry.stat(follow_symlinks=False)
            if entry.is_symlink() or not stat.S_ISREG(info.st_mode):
                raise EngineInvariantError("Sandbox output contained an unsafe path.")
            if info.st_size == 0:
                continue
            if info.st_size > MAX_OUTPUT_FILE_BYTES:
                raise EngineInvariantError("Sandbox output exceeded the per-file limit.")
            total += info.st_size
            inventory[entry.name] = info.st_size
            if len(inventory) > MAX_OUTPUT_FILES or total > MAX_OUTPUT_TOTAL_BYTES:
                raise EngineInvariantError("Sandbox output exceeded the bounded output limit.")
    return inventory


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EngineInvariantError("Sandbox result contained duplicate JSON fields.")
        result[key] = value
    return result


def _read_result_json(path: Path, size: int) -> dict:
    if size > MAX_JSON_BYTES:
        raise EngineInvariantError("Sandbox result metadata exceeded its size limit.")
    raw = path.read_bytes()
    if len(raw) != size:
        raise EngineInvariantError("Sandbox result changed during validation.")
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(parsed, dict) or type(parsed.get("ok")) is not bool:
        raise EngineInvariantError("Sandbox result did not match the result schema.")
    return parsed


def _read_access_json(path: Path, size: int) -> list[dict[str, str]]:
    """Parse the runner receipt as hostile container output."""
    if size > MAX_JSON_BYTES:
        raise EngineInvariantError("Sandbox access metadata exceeded its size limit.")
    raw = path.read_bytes()
    if len(raw) != size:
        raise EngineInvariantError("Sandbox access metadata changed during validation.")
    document = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(document, dict) or set(document) != {"schema_version", "reads"}:
        raise EngineInvariantError("Sandbox access metadata did not match its schema.")
    if document.get("schema_version") != 1 or not isinstance(document.get("reads"), list):
        raise EngineInvariantError("Sandbox access metadata did not match its schema.")
    reads = document["reads"]
    if len(reads) > MAX_ACCESS_RECORDS:
        raise EngineInvariantError("Sandbox access metadata exceeded its record bound.")
    validated: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    requested_targets: dict[str, str] = {}
    for row in reads:
        if not isinstance(row, dict) or set(row) != {"requested_name", "resolved_key"}:
            raise EngineInvariantError("Sandbox access metadata contained an invalid mapping.")
        requested = row.get("requested_name")
        resolved = row.get("resolved_key")
        if (
            not isinstance(requested, str)
            or not isinstance(resolved, str)
            or not requested
            or not resolved
            or len(requested) > MAX_ACCESS_NAME_CHARS
            or len(resolved) > MAX_ACCESS_NAME_CHARS
        ):
            raise EngineInvariantError("Sandbox access metadata contained an invalid series name.")
        pair = (requested, resolved)
        if pair in seen_pairs:
            raise EngineInvariantError("Sandbox access metadata contained duplicate mappings.")
        prior = requested_targets.get(requested)
        if prior is not None and prior != resolved:
            raise EngineInvariantError("Sandbox access metadata contained conflicting mappings.")
        seen_pairs.add(pair)
        requested_targets[requested] = resolved
        validated.append({"requested_name": requested, "resolved_key": resolved})
    if validated != sorted(
        validated, key=lambda row: (row["requested_name"], row["resolved_key"])
    ):
        raise EngineInvariantError("Sandbox access metadata was not canonicalized.")
    return validated


def _capture_entry_complete(item: Any) -> bool:
    """Return whether an admission entry can support byte-verified publication."""
    if not isinstance(item, dict) or item.get("format") != "penrose.series.v1":
        return False
    path = item.get("path")
    raw_hash = item.get("raw_file_sha256")
    merkle_root = item.get("series_merkle_root")
    return (
        isinstance(path, str)
        and bool(path)
        and isinstance(raw_hash, str)
        and len(raw_hash) == 64
        and all(char in "0123456789abcdef" for char in raw_hash)
        and isinstance(merkle_root, str)
        and len(merkle_root) == 64
        and all(char in "0123456789abcdef" for char in merkle_root)
    )


def _validate_initial_access(
    output: Path,
    inventory: dict[str, int],
    *,
    bundle: Any,
    mounted_names: set[str],
) -> tuple[list[dict[str, str]], dict[str, str], str | None]:
    if "access.json" not in inventory:
        raise EngineInvariantError("Sandbox runner did not produce access metadata.")
    reads = _read_access_json(output / "access.json", inventory["access.json"])
    resolved = sorted({row["resolved_key"] for row in reads})
    unknown = sorted(set(resolved) - mounted_names)
    if unknown:
        raise EngineInvariantError("Sandbox access metadata referenced an unmounted series.")

    capture = dict(getattr(bundle, "_reproduction_capture", {}) or {})
    hashes: dict[str, str] = {}
    capture_gap = False
    for name in resolved:
        item = capture.get(name)
        if not _capture_entry_complete(item):
            capture_gap = True
            continue
        source = Path(str(item.get("path") or ""))
        try:
            before = source.stat(follow_symlinks=False)
            if source.is_symlink() or not stat.S_ISREG(before.st_mode):
                raise EngineInvariantError("A consumed admission capture was not a regular file.")
            payload = source.read_bytes()
            after = source.stat(follow_symlinks=False)
        except EngineInvariantError:
            raise
        except OSError:
            capture_gap = True
            continue
        if len(payload) != before.st_size or (
            before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size
        ) != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
            raise EngineInvariantError("A consumed admission capture changed during validation.")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != item.get("raw_file_sha256"):
            raise EngineInvariantError("A consumed admission capture hash did not match.")
        hashes[name] = digest
    reason = "series_access_not_captured" if capture_gap else None
    return reads, hashes, reason


def _parse_timestamp(value: str) -> datetime:
    if not value or len(value) > 64:
        raise EngineInvariantError("Sandbox output contained an invalid timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise EngineInvariantError("Sandbox output contained an invalid timestamp.") from None
    if not 1900 <= parsed.year <= 2200:
        raise EngineInvariantError("Sandbox output timestamp was outside supported bounds.")
    return parsed


def _parse_finite(value: str) -> float:
    if not value or len(value) > 128:
        raise EngineInvariantError("Sandbox output contained an invalid numeric value.")
    try:
        parsed = float(value)
    except ValueError:
        raise EngineInvariantError("Sandbox output contained a non-numeric value.") from None
    if not math.isfinite(parsed):
        raise EngineInvariantError("Sandbox output contained NaN or infinity.")
    return parsed


def _read_series_csv(path: Path) -> pd.Series:
    timestamps: list[datetime] = []
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["t", "v"]:
            raise EngineInvariantError("Sandbox series output had an invalid schema.")
        for row in reader:
            if len(row) != 2 or len(values) >= MAX_OUTPUT_ROWS:
                raise EngineInvariantError("Sandbox series output exceeded its schema bounds.")
            timestamps.append(_parse_timestamp(row[0]))
            values.append(_parse_finite(row[1]))
    return pd.Series(values, index=pd.DatetimeIndex(timestamps), dtype="float64")


def _read_frame_csv(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if (
            not isinstance(header, list)
            or not 1 <= len(header) <= MAX_OUTPUT_COLUMNS
            or len(set(header)) != len(header)
            or any(not name or len(name) > 128 for name in header)
        ):
            raise EngineInvariantError("Sandbox frame output had an invalid column schema.")
        if not {"signal", "fut_rv", "iv"}.issubset(header):
            raise EngineInvariantError("Sandbox frame output was missing required columns.")
        columns = {name: [] for name in header}
        rows = 0
        for row in reader:
            if len(row) != len(header) or rows >= MAX_OUTPUT_ROWS:
                raise EngineInvariantError("Sandbox frame output exceeded its schema bounds.")
            for name, value in zip(header, row):
                columns[name].append(_parse_finite(value))
            rows += 1
    return pd.DataFrame(columns, columns=header, dtype="float64")


def _read_position_carrier_csv(path: Path) -> pd.Series | pd.DataFrame:
    """Load one bounded typed position carrier after standard-library parsing."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if (
            not isinstance(header, list)
            or not 2 <= len(header) <= MAX_OUTPUT_COLUMNS + 1
            or header[0] != "t"
            or len(set(header)) != len(header)
            or any(not name or len(name) > 128 for name in header)
        ):
            raise EngineInvariantError(
                "Sandbox typed position output had an invalid column schema."
            )
        timestamps: list[datetime] = []
        values: list[list[float]] = []
        rows = 0
        for row in reader:
            if len(row) != len(header) or rows >= MAX_OUTPUT_ROWS:
                raise EngineInvariantError(
                    "Sandbox typed position output exceeded its schema bounds."
                )
            timestamps.append(_parse_timestamp(row[0]))
            values.append([_parse_finite(value) for value in row[1:]])
            rows += 1
    index = pd.DatetimeIndex(timestamps)
    if header == ["t", "v"]:
        return pd.Series(
            [row[0] for row in values],
            index=index,
            dtype="float64",
        )
    return pd.DataFrame(values, index=index, columns=header[1:], dtype="float64")


def _read_fill_ledger_csv(path: Path) -> pd.DataFrame:
    """Load bounded CSV shape only; ledger semantics belong to a later slice."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if (
            not isinstance(header, list)
            or not 1 <= len(header) <= MAX_OUTPUT_COLUMNS
            or len(set(header)) != len(header)
            or any(not name or len(name) > 128 for name in header)
        ):
            raise EngineInvariantError(
                "Sandbox fill-ledger output had an invalid column schema."
            )
        values: list[list[str]] = []
        rows = 0
        for row in reader:
            if len(row) != len(header) or rows >= MAX_OUTPUT_ROWS:
                raise EngineInvariantError(
                    "Sandbox fill-ledger output exceeded its schema bounds."
                )
            values.append(row)
            rows += 1
    return pd.DataFrame(values, columns=header)


def _read_execution_report_json(path: Path, size: int) -> dict[str, Any]:
    """Load a bounded execution report without interpreting its typed schema."""
    if size > MAX_JSON_BYTES:
        raise EngineInvariantError(
            "Sandbox execution report exceeded its size limit."
        )
    raw = path.read_bytes()
    if len(raw) != size:
        raise EngineInvariantError(
            "Sandbox execution report changed during validation."
        )
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(parsed, dict):
        raise EngineInvariantError(
            "Sandbox execution report was not a JSON object."
        )
    return parsed


def _output_filename(name: str) -> str:
    suffix = "json" if name == _TYPED_JSON_OUTPUT else "csv"
    return f"{name}.{suffix}"


def _validate_output(output: Path) -> dict:
    inventory = _output_inventory(output)
    if "result.json" not in inventory:
        raise EngineInvariantError("Sandbox did not produce result metadata.")
    result = _read_result_json(output / "result.json", inventory["result.json"])

    if result["ok"] is False:
        failure_kind = result.get("failure_kind")
        allowed_keys = (
            {"ok", "reason", "failure_kind"}
            if failure_kind == _OUTPUT_CONTRACT_FAILURE_KIND
            else {"ok", "reason"}
        )
        if set(result) != allowed_keys or not isinstance(result.get("reason"), str):
            raise EngineInvariantError("Sandbox not-ok result did not match the result schema.")
        reason = redact_operator_detail(result["reason"][:MAX_REASON_CHARS])
        # A module can discover an unavailable input before there is any
        # consumed-series receipt to validate.  Preserve that routing signal;
        # access metadata is authoritative only for successful executions.
        if reason.startswith("data_unavailable: "):
            return {"ok": False, "reason": reason}
        if set(inventory) != {"result.json", "access.json"}:
            raise EngineInvariantError("Sandbox not-ok result emitted undeclared data.")
        failure = {"ok": False, "reason": reason}
        if failure_kind == _OUTPUT_CONTRACT_FAILURE_KIND:
            failure["needs_implementer"] = True
        return failure

    if set(result) != {"ok", "bars_per_year", "n_trades", "outputs"}:
        raise EngineInvariantError("Sandbox ok result did not match the result schema.")
    bars = result.get("bars_per_year")
    trades = result.get("n_trades")
    outputs = result.get("outputs")
    if (
        isinstance(bars, bool)
        or not isinstance(bars, (int, float))
        or not math.isfinite(float(bars))
        or float(bars) <= 0
        or isinstance(trades, bool)
        or not isinstance(trades, int)
        or not 0 <= trades <= MAX_OUTPUT_ROWS
        or not isinstance(outputs, list)
        or len(outputs) != len(set(outputs))
        or any(
            name not in {*_SERIES_OUTPUTS, _FRAME_OUTPUT, *_TYPED_OUTPUTS}
            for name in outputs
        )
        or not {"net", "positions"}.issubset(outputs)
    ):
        raise EngineInvariantError("Sandbox result values violated the result schema.")
    expected_files = {
        "result.json",
        "access.json",
        *(_output_filename(name) for name in outputs),
    }
    if set(inventory) != expected_files:
        raise EngineInvariantError("Sandbox output files did not match the declared result.")

    validated = {"ok": True, "bars_per_year": float(bars), "n_trades": trades}
    for name in _SERIES_OUTPUTS:
        if name in outputs:
            validated[name] = _read_series_csv(output / f"{name}.csv")
    if _FRAME_OUTPUT in outputs:
        validated[_FRAME_OUTPUT] = _read_frame_csv(output / f"{_FRAME_OUTPUT}.csv")
    for name in _TYPED_POSITION_OUTPUTS:
        if name in outputs:
            validated[name] = _read_position_carrier_csv(output / f"{name}.csv")
    if _TYPED_FRAME_OUTPUT in outputs:
        validated[_TYPED_FRAME_OUTPUT] = _read_fill_ledger_csv(
            output / f"{_TYPED_FRAME_OUTPUT}.csv"
        )
    if _TYPED_JSON_OUTPUT in outputs:
        validated[_TYPED_JSON_OUTPUT] = _read_execution_report_json(
            output / f"{_TYPED_JSON_OUTPUT}.json",
            inventory[f"{_TYPED_JSON_OUTPUT}.json"],
        )
    if len(validated["net"]) != len(validated["positions"]):
        raise EngineInvariantError("Sandbox net and positions row counts differed.")
    return validated


def _validate_reproduction_output(output: Path) -> dict:
    inventory = _output_inventory(output)
    if set(inventory) != {"verdict.json", "access.json"}:
        raise EngineInvariantError("Sandbox reproduction emitted undeclared output.")
    result = _read_result_json(output / "verdict.json", inventory["verdict.json"])
    if result.get("ok") is False:
        if set(result) != {"ok", "reason"} or not isinstance(result.get("reason"), str):
            raise EngineInvariantError("Sandbox reproduction failure schema was invalid.")
        return {"ok": False, "reason": redact_operator_detail(result["reason"][:MAX_REASON_CHARS])}
    if set(result) != {"ok", "verdict"} or result.get("verdict") not in {
        "kill", "underpowered", "watch", "research-supported",
        "cannot_replicate", "needs_data", "needs_review", "needs_implementer",
        "proxy_provisional", "pending_module",
        "engine_error", "off_domain",
        "reproduces_as_stated", "portfolio_underdetermined_as_stated",
    }:
        raise EngineInvariantError("Sandbox reproduction verdict schema was invalid.")
    validated = {"ok": True, "verdict": result["verdict"]}
    reads = _read_access_json(output / "access.json", inventory["access.json"])
    validated["_series_accesses"] = reads
    validated["_consumed_series"] = sorted({row["resolved_key"] for row in reads})
    return validated


def _force_remove_container(name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "--force", name], capture_output=True, timeout=10, text=True
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _error_fingerprint(detail: EngineInvariantError) -> str:
    """Return a stable, operator-safe sandbox failure token.

    Validation details remain private.  The typed failure's already-redacted
    operator message is safe to classify without exposing its audit detail.
    """
    error_class = type(detail).__name__
    mode = detail.operator_message
    digest = hashlib.sha256(f"{error_class}\0{mode}".encode("utf-8")).hexdigest()[:10]
    return f"{error_class}:{digest}"


def _engine_error(message: str, *, detail: Any = None) -> dict:
    failure = EngineInvariantError(message, audit_detail=detail)
    suffix = (
        f" [{_error_fingerprint(detail)}]"
        if isinstance(detail, EngineInvariantError) else ""
    )
    return {"ok": False, "reason": f"engine_error: {failure.operator_message}{suffix}"}


def run_in_container(
    module_path: str, bundle: Any, claim: Any, cost_frac: float, timeout: int = 120
) -> dict:
    """Execute untrusted ``run`` and return only host-validated result carriers."""
    if not docker_available() or not ensure_image():
        return _engine_error("docker sandbox unavailable (auto-impl requires Docker)")
    work: Path | None = None
    container_name = ""
    try:
        source = _read_regular_source(module_path)
        work = _prepare_work(source, bundle, claim, cost_frac)
        container_name = f"penrose-{work.name}"
        command = build_run_argv(work, container_name=container_name, timeout=timeout)
        completed = subprocess.run(
            command, capture_output=True, timeout=timeout, text=True
        )
        result_path = work / "out" / "result.json"
        has_result = result_path.is_file() and result_path.stat(follow_symlinks=False).st_size > 0
        if completed.returncode != 0 and not has_result:
            safe_stderr = redact_operator_detail((completed.stderr or "")[:MAX_REASON_CHARS])
            return _engine_error(
                f"sandbox run failed rc={completed.returncode}: {safe_stderr}",
                detail=completed.stderr,
            )
        result = _validate_output(work / "out")
        if result.get("ok"):
            manifest = json.loads((work / "in" / "manifest.json").read_text(encoding="utf-8"))
            reads, hashes, unavailable_reason = _validate_initial_access(
                work / "out",
                _output_inventory(work / "out"),
                bundle=bundle,
                mounted_names=set((manifest.get("series") or {}).keys()),
            )
            result["_series_accesses"] = reads
            result["_consumed_series"] = sorted({row["resolved_key"] for row in reads})
            result["_consumed_series_hashes"] = hashes
            if unavailable_reason is not None:
                result["_reproducibility_unavailable_reason"] = unavailable_reason
            result["_sandbox"] = image_capability_receipt(image_id=_BUILT_IMAGE_ID)
        return result
    except subprocess.TimeoutExpired as exc:
        if container_name:
            _force_remove_container(container_name)
        return _engine_error("sandbox timeout", detail=exc)
    except EngineInvariantError as exc:
        return _engine_error("sandbox output validation failed", detail=exc)
    except (json.JSONDecodeError, UnicodeError, csv.Error) as exc:
        return _engine_error("sandbox output validation failed", detail=exc)
    except Exception as exc:  # noqa: BLE001 - outer hostile parser/runtime boundary must fail closed
        return _engine_error("sandbox execution failed", detail=exc)
    finally:
        if work is not None:
            for directory in (work / "in", work / "mod", work / "out"):
                try:
                    os.chmod(directory, 0o700, follow_symlinks=False)
                except OSError:
                    pass
            shutil.rmtree(work, ignore_errors=True)


def run_reproduction(
    module_path: str | Path,
    input_files: dict[str, Path],
    command: dict[str, Any],
    timeout: int = 120,
) -> dict:
    """Run a schema-reconstructed verdict reproduction inside the W10 boundary."""
    if not docker_available() or not ensure_image():
        return _engine_error("docker sandbox unavailable for research reproduction")
    work: Path | None = None
    container_name = ""
    try:
        source = _read_regular_source(str(module_path))
        work, admitted_hashes = _prepare_reproduction_work(source, input_files, command)
        container_name = f"penrose-{work.name}"
        completed = subprocess.run(
            build_run_argv(work, container_name=container_name, timeout=timeout),
            capture_output=True, timeout=timeout, text=True,
        )
        result_path = work / "out" / "verdict.json"
        has_result = result_path.is_file() and result_path.stat(follow_symlinks=False).st_size > 0
        if completed.returncode != 0 and not has_result:
            safe_stderr = redact_operator_detail((completed.stderr or "")[:MAX_REASON_CHARS])
            return _engine_error(
                f"sandbox reproduction failed rc={completed.returncode}: {safe_stderr}",
                detail=completed.stderr,
            )
        result = _validate_reproduction_output(work / "out")
        if result.get("ok"):
            result["_mounted_inputs"] = sorted(admitted_hashes)
            result["_mounted_input_hashes"] = admitted_hashes
            result["_sandbox"] = image_capability_receipt(image_id=_BUILT_IMAGE_ID)
        return result
    except subprocess.TimeoutExpired as exc:
        if container_name:
            _force_remove_container(container_name)
        return _engine_error("sandbox reproduction timeout", detail=exc)
    except EngineInvariantError as exc:
        return _engine_error("sandbox reproduction validation failed", detail=exc)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, UnicodeError, TypeError, ValueError) as exc:
        return _engine_error("sandbox reproduction failed", detail=exc)
    finally:
        if work is not None:
            for directory in (work / "in", work / "mod", work / "out"):
                try:
                    os.chmod(directory, 0o700, follow_symlinks=False)
                except OSError:
                    pass
            shutil.rmtree(work, ignore_errors=True)
