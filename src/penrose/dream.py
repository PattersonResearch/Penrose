"""Registered hypothesis generation for penrose.

Dreaming is a SOURCE ADAPTER, not a second research pipeline:

  observe flat-file evidence -> generate immutable raw hypotheses -> register the COMPLETE search
  -> normalize to canonical Claim objects -> send eligible claims through the existing P3-P9 path

The generator never writes to the knowledge store. It can run without it because its evidence packet
comes from penrose's own reports and advisory connection output. During dream triage the production
holdout is physically read-only; generated hypotheses are capped below `research-supported` until
an independent forward/external confirmation round exists.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import uuid
import urllib.error
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .capabilities import (
    CATALOG_UNAVAILABLE,
    DEFAULT_CATALOG_PATH,
    _catalog_descriptor,
    _catalog_fingerprint,
    _load_catalog_series,
)

from . import config, llm, storage
from .brain import Claim
from .failures import ArtifactWriteFailure, EngineInvariantError
from .generation_archive import (
    append_manifest_state,
    create_base_manifest,
    load_latest_manifest,
)
from .runtime import RuntimeContext


_DREAM_SYSTEM = """You generate falsifiable quantitative-research hypotheses for penrose.
You are a generator, not a judge. Prior kills and principles INFORM your search but never forbid a
candidate. Return exactly the requested number of candidates; do not privately select a smaller
"best" subset. Every candidate must be distinct and must honestly declare whether it is testable
with the supplied data capabilities. Do not claim that an idea works. Output strict JSON only."""

_DREAM_USER = """Create exactly {n} candidate hypotheses.

AVAILABLE DATA / FEATURES:
{capabilities}

EVIDENCE PACKET (conditional observations, not universal truths):
{evidence}

Output:
{{"candidates": [{{
  "statement": "directional falsifiable claim",
  "mechanism": "why it might occur",
  "scope": "assets/market/universe",
  "horizon": "measurable horizon",
  "strategy_class": "stable concise class",
  "candidate_class": "testable_now|testable_with_new_module|requires_data_acquisition|conceptual_only",
  "required_series": ["exact available keys when possible"],
  "inspired_by": ["claim/principle/cluster ids"],
  "falsifier": "specific observation that would reject it"
}}]}}

Do not omit weak-looking ideas after considering them: the complete emitted set is registered as the
search denominator and penrose, not you, decides what survives."""

_MAX_RUN_ARTIFACT_BYTES = 64 * 1024 * 1024
_BASE_MANIFEST_ORPHAN = re.compile(
    r"^\.manifest\.json\.[1-9][0-9]*-[0-9a-f]{32}\.penrose-storage-tmp\.lock$"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_relative_parts(root: Path, path: Path) -> tuple[str, ...]:
    """Return a strict lexical descendant path, never a normalized alias."""
    root = Path(root)
    path = Path(path)
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("generation artifact path escapes its authoritative run root") from exc
    parts = relative.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("generation artifact path contains an unsafe alias")
    return parts


@contextmanager
def _run_parent_fd(
    root: Path, path: Path, *, create_parents: bool = False
):
    """Yield the no-follow parent descriptor and final basename for a run artifact."""
    root = Path(root)
    path = Path(path)
    parts = _run_relative_parts(root, path)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | nofollow
    current_fd = -1
    try:
        current_fd = os.open(root, directory_flags)
        if not stat.S_ISDIR(os.fstat(current_fd).st_mode):
            raise ValueError("generation run root is not a real directory")
        for part in parts[:-1]:
            if create_parents:
                try:
                    os.mkdir(part, 0o700, dir_fd=current_fd)
                except FileExistsError:
                    pass
            next_fd = os.open(part, directory_flags, dir_fd=current_fd)
            if not stat.S_ISDIR(os.fstat(next_fd).st_mode):
                os.close(next_fd)
                raise ValueError("generation artifact parent is not a real directory")
            os.close(current_fd)
            current_fd = next_fd
        yield current_fd, parts[-1]
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError("generation artifact path contains a symlink or non-directory") from exc
        raise
    finally:
        if current_fd >= 0:
            os.close(current_fd)


def _same_inode(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _stable_file_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        value.st_dev, value.st_ino, value.st_size,
        value.st_mtime_ns, value.st_ctime_ns,
    )


def _read_run_bytes(root: Path, path: Path) -> bytes:
    """Read one regular descendant without following links or blocking on special files."""
    with _run_parent_fd(root, path) as (parent_fd, name):
        fd = -1
        try:
            fd = os.open(
                name,
                os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=parent_fd,
            )
            opened = os.fstat(fd)
            named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISREG(opened.st_mode) or not _same_inode(opened, named):
                raise ValueError("generation artifact must be one stable regular file")
            if opened.st_size > _MAX_RUN_ARTIFACT_BYTES:
                raise ValueError("generation artifact exceeds the bounded read limit")
            chunks = []
            total = 0
            while True:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > _MAX_RUN_ARTIFACT_BYTES:
                    raise ValueError("generation artifact exceeds the bounded read limit")
            content = b"".join(chunks)
            opened_after = os.fstat(fd)
            named_after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if (len(content) != opened.st_size
                    or _stable_file_identity(opened) != _stable_file_identity(opened_after)
                    or _stable_file_identity(opened) != _stable_file_identity(named_after)):
                raise ValueError("generation artifact changed identity or content while it was read")
            return content
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENXIO, errno.ENOTDIR}:
                raise ValueError("generation artifact is a symlink or special file") from exc
            raise
        finally:
            if fd >= 0:
                os.close(fd)


def _read_run_text(root: Path, path: Path) -> str:
    try:
        return _read_run_bytes(root, path).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("generation artifact is not valid UTF-8 text") from exc


def _read_run_json(root: Path, path: Path) -> dict:
    value = json.loads(_read_run_text(root, path))
    if not isinstance(value, dict):
        raise ValueError("generation JSON artifact must contain an object")
    return value


def _run_artifact_exists(root: Path, path: Path) -> bool:
    """Return regular-file existence; reject every other existing endpoint."""
    try:
        with _run_parent_fd(root, path) as (parent_fd, name):
            try:
                metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                return False
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError(
                    "generation artifact endpoint is a symlink or special file; "
                    "a regular file is required")
            return True
    except FileNotFoundError:
        return False


def _upsert_run_summary(payload: dict) -> None:
    """Append one full lifecycle snapshot; readers select the latest physical row."""
    path = config.DREAM_RUNS
    serialized = json.dumps(payload, default=str) + "\n"
    # A durability failure after append is commit-uncertain. Retrying may add an
    # identical snapshot; latest-row readers deliberately collapse that safely.
    storage.locked_append(
        path, serialized=serialized, require_clean_jsonl_tail=True)


def _read_jsonl(path: Path, *, root: Path | None = None) -> list[dict]:
    if root is not None:
        if not _run_artifact_exists(root, path):
            return []
        text = _read_run_text(root, path)
    elif not path.exists():
        return []
    else:
        text = path.read_text()
    out = []

    def reject_constant(token: str):
        raise ValueError(f"non-standard JSON constant {token}")

    def reject_duplicates(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON object key {key!r}")
            value[key] = item
        return value

    for row_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(
                line,
                parse_constant=reject_constant,
                object_pairs_hook=reject_duplicates,
            )
        except (json.JSONDecodeError, TypeError, ValueError, RecursionError) as exc:
            raise ValueError(
                f"generation JSONL artifact contains invalid row {row_number}"
            ) from exc
        if not isinstance(value, dict):
            raise ValueError(
                f"generation JSONL artifact row {row_number} must be an object"
            )
        out.append(value)
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:48] or "hypothesis"


def _validate_run_id(run_id: object) -> str:
    if (not isinstance(run_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", run_id)
            or run_id in {".", ".."} or ".." in run_id):
        raise ValueError("run_id must be 1-96 safe filename characters without path traversal")
    return run_id


def _validate_loaded_manifest_identity(
    manifest: object,
    *,
    authoritative_root: Path,
    run_id: str,
    expected_source_type: str,
) -> dict:
    """Bind a loaded generation manifest to its authoritative archive path.

    The manifest controls subsequent write locations and search identity.  A
    loaded document therefore receives no opportunity to repair or normalize
    aliases: its artifact directory, run-id fields, and source type must
    already match the path selected by the validated operator input.
    """
    run_id = _validate_run_id(run_id)
    root = Path(authoritative_root)
    if root.name != run_id or not isinstance(manifest, dict):
        raise ValueError("generation manifest identity does not match its authoritative run path")
    try:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("generation manifest run root must be a real directory, not a symlink")
        canonical_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("generation manifest run root is unavailable") from exc

    artifact_raw = manifest.get("artifact_dir")
    if not isinstance(artifact_raw, str) or not artifact_raw:
        raise ValueError("generation manifest artifact_dir is missing or invalid")
    artifact_path = Path(artifact_raw)
    # Exact lexical equality rejects relative, dot-segment, duplicate-separator,
    # and trailing-separator aliases even when they resolve to the same inode.
    if str(artifact_path) != artifact_raw or artifact_path != root:
        raise ValueError("generation manifest artifact_dir does not match its authoritative run root")
    try:
        if artifact_path.is_symlink() or artifact_path.resolve(strict=True) != canonical_root:
            raise ValueError("generation manifest artifact_dir is a symlink or path alias")
    except (OSError, RuntimeError) as exc:
        raise ValueError("generation manifest artifact_dir is unavailable") from exc

    if manifest.get("source_type") != expected_source_type:
        raise ValueError("generation manifest source_type does not match the expected run kind")
    required_ids = ["dream_run_id"]
    if expected_source_type == "synthesized_hypothesis":
        required_ids.append("synthesis_run_id")
    for field in required_ids:
        value = manifest.get(field)
        if not isinstance(value, str) or _validate_run_id(value) != run_id:
            raise ValueError(f"generation manifest {field} does not match its archive path")
    return manifest


def _load_run_manifest(
    authoritative_root: Path,
    run_id: str,
    expected_source_type: str,
) -> dict:
    """Read and identity-check one manifest through the no-follow run boundary.

    Historical manifests that predate ``artifact_dir``, typed run-id fields, or
    ``source_type`` are deliberately refused without mutation. Penrose never
    infers or writes those authority fields during resume; migration must be an
    explicit operator action with an independently reviewed source archive.
    """
    root = Path(authoritative_root)
    try:
        manifest = load_latest_manifest(
            root,
            run_id=run_id,
            source_type=expected_source_type,
            run_id_validator=_validate_run_id,
        )
    except EngineInvariantError as exc:
        message = str(exc)
        if "changed" in message:
            message = "generation manifest changed identity or content during read"
        elif "regular file" in message or "real directory" in message:
            message = "generation manifest endpoint is a symlink or special file"
        else:
            message = f"generation manifest could not be loaded safely: {message}"
        raise ValueError(message) from exc
    return _validate_loaded_manifest_identity(
        manifest,
        authoritative_root=root,
        run_id=run_id,
        expected_source_type=expected_source_type,
    )


def _write_immutable(path: Path, content: str, *, root: Path | None = None) -> None:
    """Create an artifact once; a retry may only confirm identical bytes."""
    encoded = content.encode("utf-8")
    if root is not None:
        try:
            _immutable_run_create(Path(root), path, encoded)
        except EngineInvariantError as exc:
            raise RuntimeError(
                f"immutable dream artifact already exists with different content: {path}"
            ) from exc
        return
    try:
        storage.immutable_create(path, encoded)
    except EngineInvariantError as exc:
        try:
            different = (
                _read_run_bytes(Path(root), path) != encoded
                if root is not None
                else path.read_bytes() != encoded
            )
        except (OSError, ValueError):
            different = False
        if different:
            raise RuntimeError(
                f"immutable dream artifact already exists with different content: {path}"
            ) from exc
        raise


def _immutable_run_create(root: Path, path: Path, payload: bytes) -> bool:
    """Publish while the authoritative no-follow parent descriptor stays held."""
    with _run_parent_fd(root, path, create_parents=True) as (parent_fd, name):
        return storage.immutable_create_at(
            parent_fd, name, payload, audit_path=path
        )


def _manifest_authority(manifest: dict) -> tuple[Path, str, str]:
    source_type = manifest.get("source_type")
    run_id = (
        manifest.get("synthesis_run_id")
        if source_type == "synthesized_hypothesis"
        else manifest.get("dream_run_id")
    )
    if not isinstance(run_id, str) or not isinstance(source_type, str):
        raise ValueError("generation manifest authority fields are missing")
    root = Path(manifest.get("artifact_dir", ""))
    _validate_loaded_manifest_identity(
        manifest,
        authoritative_root=root,
        run_id=run_id,
        expected_source_type=source_type,
    )
    return root, run_id, source_type


def _append_run_manifest(manifest: dict) -> dict:
    root, run_id, source_type = _manifest_authority(manifest)
    kwargs = {
        "run_id": run_id,
        "source_type": source_type,
        "run_id_validator": _validate_run_id,
    }
    try:
        return append_manifest_state(root, manifest, **kwargs).latest_manifest
    except ArtifactWriteFailure:
        # Resolve the storage primitive's documented post-link directory-fsync
        # uncertainty once. A pre-publication or persistent failure still
        # escapes; a visible exact state is revalidated and durably reasserted.
        return append_manifest_state(root, manifest, **kwargs).latest_manifest


def _create_run_manifest(
    root: Path, manifest: dict, *, run_id: str, source_type: str
) -> dict:
    kwargs = {
        "run_id": run_id,
        "source_type": source_type,
        "run_id_validator": _validate_run_id,
    }
    try:
        return create_base_manifest(root, manifest, **kwargs).latest_manifest
    except ArtifactWriteFailure:
        return create_base_manifest(root, manifest, **kwargs).latest_manifest


def _generation_operation_target(root: Path) -> Path:
    """A per-run lock target outside the not-yet-created run directory."""
    return root.parent / f".{root.name}.generation"


def _recoverable_unregistered_root(root: Path) -> bool:
    """Allow only lock state owned by interrupted base-manifest publication."""
    try:
        if root.is_symlink() or not root.is_dir():
            return False
        return all(
            item.name == "manifest.json.lock"
            or _BASE_MANIFEST_ORPHAN.fullmatch(item.name) is not None
            for item in root.iterdir()
        )
    except OSError:
        return False


def _snapshot_hash(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def create_manifest(*, run_id: str, generation_budget: int, model: str,
                    corpus_snapshot_hash: str, root: Path | None = None,
                    capability_snapshot_hash: str | None = None,
                    catalog_available: bool | None = None,
                    generation_grounding: dict | None = None,
                    calibration_arm: dict | None = None,
                    context: RuntimeContext | None = None) -> dict:
    """Create the pre-generation manifest. The budget exists before model output."""
    run_id = _validate_run_id(run_id)
    root = Path(root or ((context.paths.dream_archives if context is not None
                          else config.DREAM_ARCHIVES) / run_id))
    root.mkdir(parents=True, exist_ok=True)
    if capability_snapshot_hash is None and catalog_available is None:
        capabilities = (capability_manifest(context=context) if context is not None
                        else capability_manifest())
        capability_snapshot_hash = capabilities.get(
            "capability_snapshot_hash", CATALOG_UNAVAILABLE)
        catalog_available = bool(capabilities.get("catalog_available", False))
    manifest = {
        "schema_version": 1,
        "dream_run_id": run_id,
        "source_type": "generated_hypothesis",
        "status": "registered",
        "registered_at": _now(),
        "generation_budget": int(generation_budget),
        "candidates_generated": 0,
        "candidates_admitted": 0,
        "model": model,
        "corpus_snapshot_hash": corpus_snapshot_hash,
        "capability_snapshot_hash": capability_snapshot_hash or CATALOG_UNAVAILABLE,
        "catalog_available": bool(catalog_available),
        "prompt_hash": None,
        "family_denominators": {},
        "artifact_dir": str(root),
    }
    if generation_grounding is not None:
        from .generation_grounding import grounding_receipt
        manifest.update(grounding_receipt(generation_grounding))
    if calibration_arm is not None:
        from .learning_telemetry import validate_arm_registration
        manifest["calibration_arm"] = validate_arm_registration(calibration_arm)
    return _create_run_manifest(
        root, manifest, run_id=run_id, source_type="generated_hypothesis"
    )


_GENERATED_COMPATIBILITY_FIELDS = {
    "generated_hypothesis": frozenset(
        {"capability_snapshot_hash", "catalog_available"}
    ),
    "synthesized_hypothesis": frozenset(
        {"capability_snapshot_hash", "catalog_available", "generation_seed"}
    ),
}


def _reconcile_generated_retry(
    manifest: dict,
    latest: dict,
    *,
    candidate_count: int,
    raw_path: Path,
) -> dict:
    """Reconcile one immutable raw population without dropping legacy enrichments."""
    detail = {"path": str(raw_path), "operation": "record_candidates"}
    latest_count = latest.get("candidates_generated")
    if (
        isinstance(latest_count, bool)
        or not isinstance(latest_count, int)
        or latest_count != candidate_count
    ):
        raise EngineInvariantError(
            "Registered generation state disagrees with the immutable raw population",
            audit_detail=detail,
        )
    latest_budget = latest.get("generation_budget")
    requested_budget = manifest.get("generation_budget")
    if (
        isinstance(latest_budget, bool)
        or not isinstance(latest_budget, int)
        or isinstance(requested_budget, bool)
        or not isinstance(requested_budget, int)
        or latest_budget != requested_budget
    ):
        raise EngineInvariantError(
            "Generation retry disagrees with the registered search denominator",
            audit_detail=detail,
        )

    latest_status = latest.get("status")
    requested_status = manifest.get("status")
    expected_requested_count = 0 if requested_status == "registered" else candidate_count
    requested_count = manifest.get("candidates_generated")
    if (
        requested_status not in {"registered", latest_status}
        or isinstance(requested_count, bool)
        or not isinstance(requested_count, int)
        or requested_count != expected_requested_count
    ):
        raise EngineInvariantError(
            "Generation retry lifecycle identity conflicts with the archived state",
            audit_detail=detail,
        )

    if latest_status != "generated":
        if manifest != latest:
            raise EngineInvariantError(
                "Generation retry attempted to enrich an advanced lifecycle state",
                audit_detail=detail,
            )
        return latest

    requested = dict(manifest)
    requested["status"] = "generated"
    requested["candidates_generated"] = candidate_count
    requested["generated_at"] = latest.get("generated_at") or _now()
    comparable_latest = dict(latest)
    comparable_requested = dict(requested)
    comparable_latest.pop("generated_at", None)
    comparable_requested.pop("generated_at", None)
    if comparable_latest == comparable_requested:
        return latest

    added = set(comparable_requested) - set(comparable_latest)
    removed = set(comparable_latest) - set(comparable_requested)
    changed = {
        key
        for key in set(comparable_latest) & set(comparable_requested)
        if comparable_latest[key] != comparable_requested[key]
    }
    allowed = _GENERATED_COMPATIBILITY_FIELDS.get(latest.get("source_type"))
    if allowed is None or removed or changed or not added or not added <= allowed:
        raise EngineInvariantError(
            "Generation retry contains unsupported or conflicting compatibility fields",
            audit_detail={
                **detail,
                "added": sorted(added),
                "removed": sorted(removed),
                "changed": sorted(changed),
            },
        )
    expected_compatibility: dict[str, object] = {}
    if added & {"capability_snapshot_hash", "catalog_available"}:
        try:
            capabilities = _read_run_json(
                raw_path.parent, raw_path.parent / "capabilities.json"
            )
        except (OSError, TypeError, ValueError, EngineInvariantError) as exc:
            raise EngineInvariantError(
                "Generation retry cannot independently verify capability compatibility",
                audit_detail=detail,
                cause=exc,
            ) from exc
        expected_compatibility.update(
            {
                "capability_snapshot_hash": capabilities.get(
                    "capability_snapshot_hash", CATALOG_UNAVAILABLE
                ),
                "catalog_available": bool(
                    capabilities.get("catalog_available", False)
                ),
            }
        )
    if "generation_seed" in added:
        expected_compatibility["generation_seed"] = hashlib.sha256(
            f"penrose-synthesis-generation-seed\0{latest['dream_run_id']}".encode()
        ).hexdigest()[:16]
    conflicts = {
        key
        for key in added
        if key in expected_compatibility
        and requested[key] != expected_compatibility[key]
    }
    if conflicts:
        raise EngineInvariantError(
            "Generation retry compatibility fields disagree with durable inputs",
            audit_detail={**detail, "conflicts": sorted(conflicts)},
        )
    if (
        "capability_snapshot_hash" in added
        and (
            not isinstance(requested["capability_snapshot_hash"], str)
            or not requested["capability_snapshot_hash"].strip()
        )
    ):
        raise EngineInvariantError(
            "Generation retry capability identity is invalid", audit_detail=detail
        )
    if "catalog_available" in added and not isinstance(
        requested["catalog_available"], bool
    ):
        raise EngineInvariantError(
            "Generation retry catalog availability is invalid", audit_detail=detail
        )
    if (
        "generation_seed" in added
        and (
            not isinstance(requested["generation_seed"], str)
            or not requested["generation_seed"].strip()
        )
    ):
        raise EngineInvariantError(
            "Generation retry seed identity is invalid", audit_detail=detail
        )
    return _append_run_manifest(requested)


def record_candidates(manifest: dict, candidates: list[dict]) -> dict:
    """Persist the complete raw emitted set before normalization or selection."""
    root = Path(manifest["artifact_dir"])
    raw_path = root / "candidates.raw.jsonl"
    existed = _run_artifact_exists(root, raw_path)
    _write_immutable(
        raw_path,
        "".join(
            json.dumps(c, default=str, allow_nan=False) + "\n" for c in candidates
        ),
        root=root,
    )
    if existed:
        latest = _load_run_manifest(
            root,
            manifest.get("synthesis_run_id") or manifest["dream_run_id"],
            manifest["source_type"],
        )
        if latest.get("status") in {
            "generated",
            "search_registered",
            "complete",
            "generated_only",
            "no_admitted_candidates",
        }:
            return _reconcile_generated_retry(
                manifest,
                latest,
                candidate_count=len(candidates),
                raw_path=raw_path,
            )
    manifest = dict(manifest)
    manifest["candidates_generated"] = len(candidates)
    manifest["status"] = "generated"
    manifest["generated_at"] = _now()
    return _append_run_manifest(manifest)


def build_evidence_packet(limit: int = 16, *, context: RuntimeContext | None = None) -> dict:
    """Build a flat-file, eligibility-filtered reflection packet. The knowledge store is optional.

    Reads evidence CARDS (`evidence_cards.build_cards`), not raw `ANALYSIS_INDEX` rows directly
    (wave-3 work order): a card is already one-per-latest-live-decision-identity, so this no
    longer needs its own claim_id dedupe, and it inherits the same supersession-aware identity
    `decisions_io.latest_live_decisions` guarantees elsewhere. Eligibility filters are unchanged,
    just applied to card fields."""
    from . import evidence_cards
    paths = context.paths if context is not None else RuntimeContext.from_config().paths
    eligible = []
    for c in evidence_cards.build_cards(
        decisions_path=paths.decisions_log,
        analysis_path=paths.analysis_index,
        ledger_path=paths.root / "backtest_ledger.tsv",
        specs_dir=paths.modules / "_specs",
        concepts_path=paths.concepts,
    ):
        if evidence_cards.new_schema_nonadjudicable(c):
            continue
        verdict = c.get("verdict")
        fidelity = c.get("fidelity") or {}
        # Audit U-3: a card with no analysis_index join has synthetic/fidelity == None, which
        # would BYPASS the two filters below (None is falsy) -- a decision-only claim (incl. a
        # synthetic/calibration one whose analysis row was never written) must not enter the
        # reflection packet as if it were real, faithful, metric-bearing evidence.
        if not c.get("analysis_backed"):
            continue
        if verdict in {"cannot_replicate", "pending_module"}:
            continue
        if c.get("synthetic"):
            continue
        # Strict corpus admission uses evidence_cards.corpus_eligibility; converge these filters
        # once the legacy epoch of null-fidelity cards has been replaced.
        if fidelity and fidelity.get("faithful") is False:
            continue
        eligible.append({
            "claim_id": c.get("claim_id"),
            "statement": c.get("statement"),
            "verdict": verdict,
            "kill_reason": c.get("kill_reason"),
            "source_title": c.get("source_title"),
        })
    eligible = eligible[-limit:]
    from .generation_grounding import load_generation_grounding, grounding_receipt
    grounding = load_generation_grounding(context=context)
    # Contrastive observations are human-facing descriptions, not generator priors. Keep the
    # top-level ``contrastive`` artifact out of the reflection packet entirely.
    connections = {
        "failure_clusters": grounding["failure_clusters"],
        "cross_domain": grounding["cross_domain"],
        "principles": grounding["principles"],
    }
    packet = {
        "eligible_verdicts": eligible,
        "connections": connections,
        "generation_grounding": grounding_receipt(grounding),
    }
    packet["snapshot_hash"] = _snapshot_hash(packet)
    return packet


def capability_manifest(*, context: RuntimeContext | None = None) -> dict:
    """Machine-readable snapshot of the capabilities available to this run.

    Catalog access is metadata-only and fail-soft. The engine's executable bundle keys are an
    allowlist, while the catalog supplies the runtime presence and immutable descriptor snapshot.
    """
    from .pipeline.impl_gen import BUNDLE_KEYS

    try:
        catalog_path = context.paths.catalog_path if context is not None else DEFAULT_CATALOG_PATH
        catalog_series, catalog_error = _load_catalog_series(catalog_path, context=context)
        snapshot_hash, fingerprint_available = _catalog_fingerprint(
            catalog_path,
            context=context,
            catalog_series=catalog_series,
            catalog_error=catalog_error,
        )
        catalog_available = bool(
            fingerprint_available and isinstance(catalog_series, dict) and catalog_series)
        catalog_path = getattr(catalog_series, "catalog_path", DEFAULT_CATALOG_PATH)
        adapter_names = {str(name) for name in BUNDLE_KEYS}
        loaded_series = {
            str(key): entry for key, entry in catalog_series.items()
        } if isinstance(catalog_series, dict) else {}
        series = {
            name: _catalog_descriptor(name, loaded_series[name], catalog_path)
            for name in sorted(adapter_names & set(loaded_series))
            if isinstance(loaded_series.get(name), dict)
        } if catalog_available else {}
    except Exception:  # noqa: BLE001 - capability discovery must never block generation
        snapshot_hash = CATALOG_UNAVAILABLE
        catalog_available = False
        series = {}

    from .pipeline import sandbox

    return {
        "series": series,
        "available_series": sorted(series),
        "capability_snapshot_hash": snapshot_hash,
        "catalog_available": catalog_available,
        "trusted_strategy_classes": (
            _trusted_classes(context=context) if context is not None else _trusted_classes()
        ),
        "cost_provenance": config.COST_PROVENANCE,
        "minimum_oos_trades": config.DSR_DECISION["min_oos_bars"],
        "extension_execution": sandbox.image_capability_receipt(),
        "note": ("Claims outside this envelope may be retained as requires_data_acquisition, "
                 "but must not masquerade as testable_now."),
    }


def _trusted_classes(*, context: RuntimeContext | None = None) -> list[str]:
    try:
        from .pipeline import run as runmod
        context = context or RuntimeContext.from_config()
        runmod._register_known_modules(registry=context.module_registry, context=context)
        return sorted(context.module_registry.known_classes().keys())
    except Exception:  # noqa: BLE001
        return []


class GenerationFailure(RuntimeError):
    """A generation failure with enough metadata for the run manifest to stay honest."""

    def __init__(self, message: str, *, generation_attempts: int, degraded_reason: str):
        super().__init__(message)
        self.generation_attempts = int(generation_attempts)
        self.degraded_reason = degraded_reason


class TransientGenerationError(GenerationFailure):
    """A transient generator failure after the fixed retry budget was exhausted."""


def _is_transient_generation_error(exc: BaseException) -> bool:
    """Recognize only transport/throttle failures from the generation seam.

    ``llm.call_json`` normalizes final network failures to ``RuntimeError`` and preserves HTTP
    429/5xx text, while tests/providers may expose typed timeout/rate-limit/connection errors.
    Schema and programming errors deliberately do not match this list.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, urllib.error.HTTPError):
            code = getattr(current, "code", None)
            if code == 429 or (isinstance(code, int) and 500 <= code <= 599):
                return True
        elif isinstance(current, (TimeoutError, ConnectionError, urllib.error.URLError)):
            return True

        name = type(current).__name__.lower().replace("-", "_")
        if name in {"httperror", "httpstatuserror"}:
            response = getattr(current, "response", None)
            code = (getattr(current, "status_code", None)
                    or getattr(response, "status_code", None))
            if code == 429 or (isinstance(code, int) and 500 <= code <= 599):
                return True
        if any(marker in name for marker in (
            "timeout", "timedout", "ratelimit", "rate_limit", "toomanyrequests",
            "throttl", "serviceunavailable", "badgateway", "gatewaytimeout",
            "servererror", "internalservererror", "temporarilyunavailable",
            "connectionreset", "connectionrefused", "connectionaborted", "brokenpipe",
            "remotedisconnected", "incompleteread",
        )):
            return True

        message = str(current).lower()
        message_head = message.split(":", 1)[0]
        if ((isinstance(current, RuntimeError) and (
                "network error after" in message_head or "rate limit" in message_head
                or "rate_limit" in message_head
                or re.search(r"\b(?:llm\s+)?http\s+(?:429|5\d\d)\b", message_head)))
                or (isinstance(current, OSError) and any(marker in message_head for marker in (
                    "connection", "socket", "network", "reset", "refused", "unreachable",
                    "broken pipe", "timed out",
                )))):
            return True
        current = current.__cause__ or current.__context__
    return False


def _call_generation_json(role: str, messages: list[dict], **kwargs):
    """Call one generator response with a fixed, transport-only retry budget."""
    max_attempts = max(1, int(config.GENERATION_LLM_MAX_ATTEMPTS))
    call_kwargs = dict(kwargs)
    # The outer loop owns the generator budget.  This also prevents call_json's generic JSON
    # repair/retry loop from retrying deterministic schema failures at this seam.
    call_kwargs["_max_attempts"] = 1
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            parsed, response = llm.call_json(role, messages, **call_kwargs)
            return parsed, response, attempt
        except Exception as exc:  # noqa: BLE001 - classify at the generation boundary
            if not _is_transient_generation_error(exc):
                raise GenerationFailure(
                    f"non-transient generation error on attempt {attempt}: "
                    f"{type(exc).__name__}: {exc}",
                    generation_attempts=attempt,
                    degraded_reason=f"non_transient_generation_error:{type(exc).__name__}",
                ) from exc
            last_error = exc

    assert last_error is not None
    raise TransientGenerationError(
        f"transient generation error after {max_attempts} attempts: "
        f"{type(last_error).__name__}: {last_error}",
        generation_attempts=max_attempts,
        degraded_reason=f"transient_generation_error:{type(last_error).__name__}",
    ) from last_error


def generate_candidates(n: int, evidence: dict, capabilities: dict) -> tuple[list[dict], dict]:
    user = _DREAM_USER.format(
        n=n,
        capabilities=json.dumps(capabilities, indent=2, default=str)[:10000],
        evidence=json.dumps(evidence, indent=2, default=str)[:10000],
    )
    parsed, resp, generation_attempts = _call_generation_json(
        "dreamer",
        [{"role": "system", "content": _DREAM_SYSTEM},
         {"role": "user", "content": user}],
        temperature=0.7,
        timeout=300,
    )
    raw = parsed.get("candidates", []) if isinstance(parsed, dict) else []
    if not isinstance(raw, list):
        raw = []
    candidates = [c for c in raw if isinstance(c, dict) and str(c.get("statement", "")).strip()]
    provenance = {
        "model": resp.model, "in_tokens": resp.in_tokens, "out_tokens": resp.out_tokens,
        "cost_usd": round(resp.cost_usd, 5), "cached": resp.cached,
        "generation_attempts": generation_attempts,
        "prompt_hash": _snapshot_hash({"system": _DREAM_SYSTEM, "user": user}),
    }
    return candidates, provenance


def normalize_candidates(
    run_id: str,
    candidates: list[dict],
    *,
    valid_grounding_refs: set[str] | None = None,
) -> tuple[list[Claim], list[dict]]:
    """Create canonical Claims while preserving every raw candidate and duplicate."""
    claims = []
    normalized = []
    seen = set()
    allowed = {
        "testable_now", "testable_with_new_module",
        "requires_data_acquisition", "conceptual_only",
    }
    for i, raw in enumerate(candidates, 1):
        statement = " ".join(str(raw.get("statement", "")).split())
        raw_id = f"{run_id}-raw-{i:03d}"
        klass = str(raw.get("candidate_class", "conceptual_only"))
        if klass not in allowed:
            klass = "conceptual_only"
        key = statement.lower()
        duplicate = key in seen
        seen.add(key)
        claim_id = f"{run_id}-c{i:03d}"
        claim = Claim(
            claim_id=claim_id,
            statement=statement,
            mechanism=str(raw.get("mechanism", ""))[:1000],
            scope=str(raw.get("scope", ""))[:300],
            horizon=str(raw.get("horizon", ""))[:120],
            source_id=run_id,
            source_span=statement,  # exact immutable generated source
            claimed_metric_quote="",
            applicable_strategy_class=str(raw.get("strategy_class") or _slug(statement)),
            source_type="generated_hypothesis",
            search_cohort_id=run_id,
            raw_hypothesis_id=raw_id,
        )
        normalized_row = {
            "raw_hypothesis_id": raw_id,
            "claim_id": claim_id,
            "raw": raw,
            "candidate_class": klass,
            "duplicate_in_run": duplicate,
            "admitted": (klass in {"testable_now", "testable_with_new_module"} and not duplicate),
        }
        if valid_grounding_refs is not None:
            citations = raw.get("inspired_by")
            normalized_row["grounded_principle_ids"] = sorted({
                str(value)
                for value in citations
                if str(value) in valid_grounding_refs
            }) if isinstance(citations, list) else []
        normalized.append(normalized_row)
        claims.append(claim)
    return claims, normalized


def _family_for(claim: Claim) -> str:
    from .pipeline.run import _data_domain
    # Generated searches use a stable, conservative domain family. The model may invent or rename
    # strategy classes between nights; allowing that vocabulary to define the family would reset
    # the accumulated multiple-testing denominator.
    return f"generated::{_data_domain(claim)}"


def register_search(manifest: dict, claims: list[Claim], normalized: list[dict]) -> dict:
    """Register the full emitted search before any admitted claim enters P3."""
    from .pipeline import p7_backtest as p7
    by_id = {c.claim_id: c for c in claims}
    family_counts = Counter(_family_for(c) for c in claims)
    # Every emitted candidate competed inside the same generator search. The conservative,
    # auditable denominator is the PRE-REGISTERED cohort budget for every family the run touched,
    # not merely the candidates that happened to share that family or survive normalization.
    cohort_denominator = max(
        int(manifest["generation_budget"]), int(manifest.get("candidates_generated", 0)))
    rows = []
    for item in normalized:
        claim = by_id[item["claim_id"]]
        family = _family_for(claim)
        claim.search_denominator = cohort_denominator
        rows.append({
            "strategy": claim.claim_id,
            "family": family,
            "generation_source": "dream",
            "search_cohort_id": manifest["dream_run_id"],
            "search_denominator": cohort_denominator,
        })
    root = Path(manifest["artifact_dir"])
    normalized_path = root / "candidates.normalized.jsonl"
    if _run_artifact_exists(root, normalized_path):
        latest = _load_run_manifest(
            root,
            manifest.get("synthesis_run_id") or manifest["dream_run_id"],
            manifest["source_type"],
        )
        if latest.get("status") == "search_registered":
            return latest
    p7.register_trials(rows)
    manifest = dict(manifest)
    manifest["family_emitted_counts"] = dict(family_counts)
    manifest["family_denominators"] = {
        family: cohort_denominator for family in family_counts
    }
    manifest["effective_search_denominator"] = cohort_denominator
    manifest["candidates_admitted"] = sum(bool(x["admitted"]) for x in normalized)
    from .learning_telemetry import register_manifest_arm_population
    manifest = register_manifest_arm_population(
        manifest,
        normalized,
        denominator=cohort_denominator,
    )
    manifest["status"] = "search_registered"
    manifest["search_registered_at"] = _now()
    _write_immutable(
        normalized_path,
        "".join(
            json.dumps(x, default=str, allow_nan=False) + "\n" for x in normalized
        ),
        root=root)
    return _append_run_manifest(manifest)


def _write_source(root: Path, run_id: str, normalized: list[dict]) -> Path:
    lines = [
        f"# Penrose Dream Run {run_id}",
        "",
        "Generated hypotheses below are untrusted source material. Their complete search was "
        "registered before any candidate entered the falsification pipeline.",
        "",
    ]
    for item in normalized:
        raw = item["raw"]
        lines += [
            f"## {item['claim_id']}",
            "",
            str(raw.get("statement", "")),
            "",
            f"- candidate_class: {item['candidate_class']}",
            f"- mechanism: {raw.get('mechanism', '')}",
            f"- falsifier: {raw.get('falsifier', '')}",
            "",
        ]
    path = root / "source.md"
    _write_immutable(path, "\n".join(lines), root=root)
    return path


def run_dream(*, n: int = 10, generate_only: bool = False,
              run_id: str | None = None,
              calibration_arm: dict | None = None,
              context: RuntimeContext | None = None) -> dict:
    """Generate, register, and optionally falsify one dream search."""
    if not config.GENERATIVE_LAYER_ENABLED:
        raise RuntimeError("the generative layer is frozen (PEN-17): the verdict corpus is being "
                           "recalibrated; set PENROSE_GENERATIVE_LAYER=1 to override")
    if n < 1 or n > 100:
        raise ValueError("n must be between 1 and 100")
    run_id = _validate_run_id(
        run_id or datetime.now(timezone.utc).strftime("dream-%Y%m%dT%H%M%S.%fZ")
        + f"-{uuid.uuid4().hex[:8]}")
    explicit_context = context is not None
    context = context or RuntimeContext.from_config()
    root = context.paths.dream_archives / run_id
    with storage.operation_lock(_generation_operation_target(root)):
        return _run_dream_locked(
            n=n,
            generate_only=generate_only,
            run_id=run_id,
            calibration_arm=calibration_arm,
            context=context,
            explicit_context=explicit_context,
        )


def _run_dream_locked(
    *,
    n: int,
    generate_only: bool,
    run_id: str,
    calibration_arm: dict | None,
    context: RuntimeContext,
    explicit_context: bool,
) -> dict:
    def call_with_context(function, *args):
        return function(*args, context=context) if explicit_context else function(*args)
    root = context.paths.dream_archives / run_id
    manifest_path = root / "manifest.json"
    terminal = {"complete", "generated_only", "no_admitted_candidates"}
    if _run_artifact_exists(root, manifest_path):
        manifest = _load_run_manifest(root, run_id, "generated_hypothesis")
        manifest = _append_run_manifest(manifest)
        if manifest.get("status") in terminal:
            _upsert_run_summary(manifest)
            return manifest
        if int(manifest.get("generation_budget", n)) != n:
            raise ValueError("existing run_id has a different generation budget")
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        initialize = False
        try:
            root.mkdir()
        except FileExistsError:
            if not _run_artifact_exists(root, manifest_path):
                if not _recoverable_unregistered_root(root):
                    raise RuntimeError(
                        f"dream run directory exists without a manifest: {root}"
                    )
                initialize = True
            else:
                manifest = _load_run_manifest(
                    root, run_id, "generated_hypothesis"
                )
        else:
            initialize = True
        if initialize:
            evidence = call_with_context(build_evidence_packet)
            capabilities = call_with_context(capability_manifest)
            manifest = create_manifest(
                run_id=run_id, generation_budget=n,
                model=config.LLM_ROLES["dreamer"]["model"],
                corpus_snapshot_hash=evidence["snapshot_hash"], root=root,
                capability_snapshot_hash=capabilities.get("capability_snapshot_hash"),
                catalog_available=capabilities.get("catalog_available", False),
                generation_grounding=evidence.get("generation_grounding"),
                calibration_arm=calibration_arm,
                context=context)
            _write_immutable(
                root / "evidence.json", json.dumps(evidence, indent=2, default=str), root=root)
            _write_immutable(
                root / "capabilities.json", json.dumps(capabilities, indent=2, default=str),
                root=root)

    if not _run_artifact_exists(root, root / "evidence.json"):
        evidence = call_with_context(build_evidence_packet)
        _write_immutable(
            root / "evidence.json", json.dumps(evidence, indent=2, default=str), root=root)
    else:
        evidence = _read_run_json(root, root / "evidence.json")
    if not _run_artifact_exists(root, root / "capabilities.json"):
        capabilities = call_with_context(capability_manifest)
        _write_immutable(
            root / "capabilities.json", json.dumps(capabilities, indent=2, default=str), root=root)
    else:
        capabilities = _read_run_json(root, root / "capabilities.json")
    manifest.setdefault(
        "capability_snapshot_hash",
        capabilities.get("capability_snapshot_hash", CATALOG_UNAVAILABLE),
    )
    manifest.setdefault("catalog_available", bool(capabilities.get("catalog_available", False)))
    manifest.pop("error", None)
    manifest.pop("degraded_reason", None)
    manifest.pop("completed_at", None)

    try:
        raw_path = root / "candidates.raw.jsonl"
        if _run_artifact_exists(root, raw_path):
            candidates = _read_jsonl(raw_path, root=root)
            manifest = record_candidates(manifest, candidates)
            manifest.setdefault("generation_attempts", 1)
        else:
            candidates, prov = generate_candidates(n, evidence, capabilities)
            manifest["prompt_hash"] = prov["prompt_hash"]
            manifest["generation_provenance"] = prov
            manifest["generation_attempts"] = int(prov.get("generation_attempts", 1))
            manifest = record_candidates(manifest, candidates)
        claims, normalized = normalize_candidates(
            run_id,
            candidates,
            valid_grounding_refs={
                str(value)
                for value in manifest.get("grounding_principle_ids", [])
                if value
            },
        )
        manifest = register_search(manifest, claims, normalized)
        from .synthesize import build_generation_funnel
        manifest["generation_funnel"] = build_generation_funnel(manifest, normalized)
        manifest = _append_run_manifest(manifest)
        source_path = _write_source(root, run_id, normalized)

        admitted_ids = {x["claim_id"] for x in normalized if x["admitted"]}
        admitted = [c for c in claims if c.claim_id in admitted_ids]
        discovery_decisions = None
        if generate_only or not admitted:
            manifest["status"] = "generated_only" if generate_only else "no_admitted_candidates"
        else:
            # Structural holdout isolation is explicit and run-local. No other
            # thread can observe or inherit this discovery-only authority.
            from .pipeline.run import _progress, run_source
            try:
                result = run_source(
                    source_path,
                    use_llm=True,
                    claims_override=admitted,
                    source_type="generated_hypothesis",
                    context=context.with_holdout(mode="readonly"),
                )
            finally:
                _progress(None)
            discovery_decisions = result.get("decisions", [])
            manifest["pipeline_run"] = {
                "source_id": result.get("source_id"),
                "report": result.get("report"),
                "decisions": discovery_decisions,
            }
            manifest["status"] = "complete"
        manifest["generation_funnel"] = build_generation_funnel(
            manifest, normalized, discovery_decisions=discovery_decisions)
        manifest["completed_at"] = _now()
    except Exception as e:
        manifest["status"] = "failed"
        if getattr(e, "generation_attempts", None) is not None:
            manifest["generation_attempts"] = int(e.generation_attempts)
        else:
            manifest.setdefault("generation_attempts", 1)
        if getattr(e, "degraded_reason", None):
            manifest["degraded_reason"] = str(e.degraded_reason)
        manifest["error"] = f"{type(e).__name__}: {e}"[:500]
        manifest["completed_at"] = _now()
        manifest = _append_run_manifest(manifest)
        _upsert_run_summary(manifest)
        raise

    manifest = _append_run_manifest(manifest)
    _upsert_run_summary(manifest)
    from .learning_telemetry import record_generation_exposures
    record_generation_exposures(
        manifest=manifest,
        normalized_rows=normalized,
        decisions=discovery_decisions or [],
        principle_rows=(
            (evidence.get("connections") or {}).get("principles") or []
            if isinstance(evidence, dict)
            else []
        ),
        context=context,
    )
    return manifest
