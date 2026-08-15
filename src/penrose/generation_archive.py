"""Immutable, hash-linked lifecycle manifests for production generation runs.

Dream and synthesis keep the exact registration manifest frozen, then publish
full lifecycle snapshots through this descriptor-anchored state chain.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable

from . import storage
from .brain import validate_source_type
from .failures import ArtifactWriteFailure, EngineInvariantError


STATE_SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_STATE_FILES = 10_000
MAX_JSON_DEPTH = 64
_STATE_NAME = re.compile(r"^(?P<sequence>[0-9]{8})-(?P<digest>[0-9a-f]{64})\.json$")
_SLOT_NAME = re.compile(r"^(?P<sequence>[0-9]{8})\.sha256$")
_PENDING_NAME = re.compile(r"^(?P<sequence>[0-9]{8})\.json$")
_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_RUN_ID_FIELDS = ("dream_run_id", "synthesis_run_id", "run_id")


@dataclass(frozen=True)
class GenerationArchiveView:
    base_manifest: dict[str, Any]
    latest_manifest: dict[str, Any]
    base_manifest_sha256: str
    latest_state_sha256: str | None
    sequence: int
    _latest_state_bytes: bytes | None = field(default=None, repr=False, compare=False)
    _pending_state_bytes: bytes | None = field(default=None, repr=False, compare=False)


@dataclass
class _HeldDescriptor:
    fd: int
    path: Path
    metadata: tuple[int, int, int, int, int]
    parent_fd: int | None = None
    name: str | None = None


@dataclass(frozen=True)
class _ObservedFile:
    parent_fd: int
    name: str
    path: Path
    metadata: tuple[int, int, int, int, int]


def _before_snapshot_revalidation() -> None:
    """Fault-injection seam used by deterministic race tests."""


def _before_sequence_claim() -> None:
    """Fault-injection seam used by deterministic concurrent-writer tests."""


def _before_pending_claim() -> None:
    """Fault-injection seam immediately before the immutable pending journal."""


def default_run_id_validator(run_id: str) -> str:
    """Match the existing Dream/synthesis safe filename boundary without importing it."""
    if (
        not isinstance(run_id, str)
        or not _SAFE_RUN_ID.fullmatch(run_id)
        or run_id in {".", ".."}
        or ".." in run_id
    ):
        raise ValueError(
            "run_id must be 1-96 safe filename characters without path traversal"
        )
    return run_id


def _invariant(message: str, *, path: Path, detail: dict[str, Any] | None = None):
    raise EngineInvariantError(
        message,
        audit_detail={"path": str(path), **(detail or {})},
    )


def _reject_constant(token: str):
    raise ValueError(f"non-standard JSON constant {token}")


def _reject_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def _strict_json_object(payload: bytes, path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            payload.decode("utf-8", errors="strict"),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        _invariant(
            "Generation archive contains invalid JSON",
            path=path,
            detail={"error": f"{type(exc).__name__}: {exc}"},
        )
    if not isinstance(value, dict):
        _invariant("Generation archive JSON must be an object", path=path)
    try:
        stack: list[tuple[Any, int]] = [(value, 1)]
        while stack:
            node, depth = stack.pop()
            if depth > MAX_JSON_DEPTH:
                _invariant(
                    "Generation archive JSON exceeds the structural depth limit",
                    path=path,
                    detail={"depth_limit": MAX_JSON_DEPTH},
                )
            if isinstance(node, dict):
                stack.extend((child, depth + 1) for child in node.values())
            elif isinstance(node, list):
                stack.extend((child, depth + 1) for child in node)
    except RecursionError as exc:
        _invariant(
            "Generation archive JSON exceeds the structural depth limit",
            path=path,
            detail={"error": f"RecursionError: {exc}"},
        )
    return value


def _snapshot_metadata(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


class _ArchiveSnapshot:
    """One descriptor-anchored, mutation-detecting view of an archive tree."""

    def __init__(self, root: Path):
        self.root = root
        self._held: list[_HeldDescriptor] = []
        self._observed_files: list[_ObservedFile] = []
        flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            fd = os.open(root, flags)
        except OSError as exc:
            _invariant(
                "Generation archive root must be a real directory",
                path=root,
                detail={"error": repr(exc)},
            )
        opened = os.fstat(fd)
        if not stat.S_ISDIR(opened.st_mode):
            os.close(fd)
            _invariant("Generation archive root must be a real directory", path=root)
        try:
            named = os.stat(root, follow_symlinks=False)
        except OSError as exc:
            os.close(fd)
            _invariant(
                "Generation archive root is unavailable",
                path=root,
                detail={"error": repr(exc)},
            )
        if (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino):
            os.close(fd)
            _invariant("Generation archive root changed while being opened", path=root)
        self.root_fd = fd
        self._held.append(
            _HeldDescriptor(fd=fd, path=root, metadata=_snapshot_metadata(opened))
        )

    def close(self) -> None:
        for held in reversed(self._held):
            try:
                os.close(held.fd)
            except OSError:
                pass
        self._held.clear()

    def open_directory(
        self,
        parent_fd: int,
        name: str,
        path: Path,
        *,
        optional: bool = False,
    ) -> int | None:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            fd = os.open(name, flags, dir_fd=parent_fd)
        except FileNotFoundError:
            if optional:
                return None
            _invariant("Generation archive directory is unavailable", path=path)
        except OSError as exc:
            _invariant(
                "Generation archive path must be a directory",
                path=path,
                detail={"error": repr(exc)},
            )
        opened = os.fstat(fd)
        if not stat.S_ISDIR(opened.st_mode):
            os.close(fd)
            _invariant("Generation archive path must be a directory", path=path)
        self._held.append(
            _HeldDescriptor(
                fd=fd,
                path=path,
                metadata=_snapshot_metadata(opened),
                parent_fd=parent_fd,
                name=name,
            )
        )
        return fd

    def read_regular(
        self,
        parent_fd: int,
        name: str,
        path: Path,
        *,
        max_bytes: int,
    ) -> bytes:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(name, flags, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.EMLINK}:
                _invariant("Generation archive artifact must be a regular file", path=path)
            _invariant(
                "Generation archive artifact could not be read safely",
                path=path,
                detail={"error": repr(exc)},
            )
        metadata: tuple[int, int, int, int, int]
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                _invariant("Generation archive artifact must be a regular file", path=path)
            if before.st_size > max_bytes:
                _invariant(
                    "Generation archive artifact exceeds the bounded read limit",
                    path=path,
                    detail={"size": before.st_size, "limit": max_bytes},
                )
            chunks: list[bytes] = []
            remaining = max_bytes + 1
            while remaining:
                chunk = os.read(fd, min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            payload = b"".join(chunks)
            after = os.fstat(fd)
            if _snapshot_metadata(before) != _snapshot_metadata(after):
                _invariant("Generation archive artifact changed during read", path=path)
            metadata = _snapshot_metadata(before)
            if len(payload) > max_bytes:
                _invariant(
                    "Generation archive artifact exceeds the bounded read limit",
                    path=path,
                    detail={"limit": max_bytes},
                )
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        self._observed_files.append(
            _ObservedFile(
                parent_fd=parent_fd,
                name=name,
                path=path,
                metadata=metadata,
            )
        )
        return payload

    def scan_names(self, fd: int, path: Path, *, limit: int) -> list[str]:
        names: list[str] = []
        try:
            with os.scandir(fd) as entries:
                for entry in entries:
                    names.append(entry.name)
                    if len(names) > limit:
                        _invariant(
                            "Generation archive directory exceeds the bounded entry limit",
                            path=path,
                            detail={"entries": len(names), "limit": limit},
                        )
        except EngineInvariantError:
            raise
        except OSError as exc:
            _invariant(
                "Generation archive directory could not be enumerated safely",
                path=path,
                detail={"error": repr(exc)},
            )
        return names

    def verify_unchanged(self) -> None:
        for observed in self._observed_files:
            try:
                current = os.stat(
                    observed.name,
                    dir_fd=observed.parent_fd,
                    follow_symlinks=False,
                )
            except OSError as exc:
                _invariant(
                    "Generation archive path changed during validation",
                    path=observed.path,
                    detail={"error": repr(exc)},
                )
            if not stat.S_ISREG(current.st_mode):
                _invariant(
                    "Generation archive artifact must remain a regular file",
                    path=observed.path,
                )
            if _snapshot_metadata(current) != observed.metadata:
                _invariant(
                    "Generation archive changed during validation", path=observed.path
                )
        for held in self._held:
            try:
                current = os.fstat(held.fd)
            except OSError as exc:
                _invariant(
                    "Generation archive snapshot descriptor became unavailable",
                    path=held.path,
                    detail={"error": repr(exc)},
                )
            if _snapshot_metadata(current) != held.metadata:
                _invariant("Generation archive changed during validation", path=held.path)
            try:
                if held.parent_fd is None:
                    named = os.stat(self.root, follow_symlinks=False)
                else:
                    named = os.stat(
                        held.name,
                        dir_fd=held.parent_fd,
                        follow_symlinks=False,
                    )
            except OSError as exc:
                _invariant(
                    "Generation archive path changed during validation",
                    path=held.path,
                    detail={"error": repr(exc)},
                )
            if (named.st_dev, named.st_ino) != (current.st_dev, current.st_ino):
                _invariant("Generation archive path changed during validation", path=held.path)


def _validate_read_limit(max_bytes: int) -> int:
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not 1 <= max_bytes <= MAX_MANIFEST_BYTES
    ):
        raise ValueError(
            f"max_bytes must be an integer between 1 and {MAX_MANIFEST_BYTES}"
        )
    return max_bytes


def _public_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return json.dumps(manifest, indent=2, default=str).encode("utf-8")


def _manifest_identity_bytes(manifest: dict[str, Any]) -> bytes:
    return json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _pending_replays_request(pending: dict[str, Any], requested: dict[str, Any]) -> bool:
    if _manifest_identity_bytes(pending) == _manifest_identity_bytes(requested):
        return True
    status = pending.get("status")
    if status != requested.get("status"):
        return False
    timestamp = {
        "generated": "generated_at",
        "search_registered": "search_registered_at",
        "complete": "completed_at",
        "generated_only": "completed_at",
        "no_admitted_candidates": "completed_at",
        "failed": "completed_at",
    }.get(status)
    if timestamp is None:
        return False
    frozen = dict(pending)
    retry = dict(requested)
    frozen.pop(timestamp, None)
    retry.pop(timestamp, None)
    return _manifest_identity_bytes(frozen) == _manifest_identity_bytes(retry)


def _state_bytes(state: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            state,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
            default=str,
        )
        + "\n"
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@contextmanager
def _publication_parent_at(
    root_fd: int, root: Path, components: tuple[str, ...]
):
    """Descend from one already-authoritative archive-root descriptor."""
    current_fd = root_fd
    current_path = root
    opened: list[int] = []
    try:
        for component in components:
            child_path = current_path / component
            try:
                os.mkdir(component, 0o700, dir_fd=current_fd)
            except FileExistsError:
                pass
            else:
                storage._fsync_directory_descriptor(current_fd)
            flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            next_fd = os.open(component, flags, dir_fd=current_fd)
            opened_metadata = os.fstat(next_fd)
            named_metadata = os.stat(
                component, dir_fd=current_fd, follow_symlinks=False
            )
            if (
                not stat.S_ISDIR(opened_metadata.st_mode)
                or not stat.S_ISDIR(named_metadata.st_mode)
                or (opened_metadata.st_dev, opened_metadata.st_ino)
                != (named_metadata.st_dev, named_metadata.st_ino)
            ):
                os.close(next_fd)
                _invariant(
                    "Generation archive publication parent changed identity",
                    path=child_path,
                )
            opened.append(next_fd)
            current_fd = next_fd
            current_path = child_path
        yield current_fd
    finally:
        for fd in reversed(opened):
            try:
                os.close(fd)
            except OSError:
                pass


def _publish_at(
    root_fd: int,
    root: Path,
    components: tuple[str, ...],
    name: str,
    payload: bytes,
) -> bool:
    path = root.joinpath(*components, name)
    try:
        with _publication_parent_at(root_fd, root, components) as parent_fd:
            return storage.immutable_create_at(
                parent_fd,
                name,
                payload,
                audit_path=path,
            )
    except (ArtifactWriteFailure, EngineInvariantError):
        raise
    except OSError as exc:
        raise ArtifactWriteFailure(
            "A generation archive publication failed",
            audit_detail={
                "path": str(path),
                "operation": "generation_archive_publish",
                "error": repr(exc),
            },
            cause=exc,
        ) from exc


def _publish(root: Path, components: tuple[str, ...], name: str, payload: bytes) -> bool:
    """Anchor a standalone publication to one held archive-root descriptor."""
    root.mkdir(parents=True, exist_ok=True)
    snapshot = _ArchiveSnapshot(root)
    try:
        return _publish_at(snapshot.root_fd, root, components, name, payload)
    finally:
        snapshot.close()


def _validated_binding(
    manifest: dict[str, Any],
    *,
    artifact_dir: Path,
    run_id: str,
    source_type: str,
    run_id_validator: Callable[[str], str],
) -> None:
    validated_run_id = run_id_validator(run_id)
    if validated_run_id != run_id:
        raise ValueError("run_id validator must preserve the authoritative run_id exactly")
    validated_source_type = validate_source_type(source_type)
    if manifest.get("source_type") != validated_source_type:
        raise ValueError("manifest source_type does not match the authoritative source_type")

    present_ids = [manifest[field] for field in _RUN_ID_FIELDS if field in manifest]
    if not present_ids or any(value != validated_run_id for value in present_ids):
        raise ValueError("manifest run_id fields do not match the authoritative run_id")

    raw_dir = manifest.get("artifact_dir")
    if not isinstance(raw_dir, str) or not raw_dir.strip():
        raise ValueError("manifest artifact_dir must be a non-empty filesystem path")
    try:
        declared = Path(raw_dir).expanduser().resolve(strict=False)
        authoritative = artifact_dir.expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError("manifest artifact_dir could not be resolved safely") from exc
    if declared != authoritative:
        raise ValueError("manifest artifact_dir does not match the authoritative artifact_dir")


def _state_files(
    snapshot: _ArchiveSnapshot,
    states_fd: int,
    states_dir: Path,
) -> list[tuple[int, str, str, Path]]:
    found: list[tuple[int, str, str, Path]] = []
    for name in snapshot.scan_names(
        states_fd, states_dir, limit=2 * MAX_STATE_FILES + 16
    ):
        match = _STATE_NAME.fullmatch(name)
        if match is None:
            if Path(name).suffix == ".json":
                _invariant(
                    "Generation manifest state filename is malformed",
                    path=states_dir / name,
                )
            continue
        found.append(
            (
                int(match.group("sequence")),
                match.group("digest"),
                name,
                states_dir / name,
            )
        )
        if len(found) > MAX_STATE_FILES:
            _invariant(
                "Generation archive has too many manifest states",
                path=states_dir,
                detail={"limit": MAX_STATE_FILES},
            )
    return sorted(found, key=lambda item: (item[0], item[1]))


def _slot_path(states_dir: Path, sequence: int) -> Path:
    return states_dir / "_slots" / f"{sequence:08d}.sha256"


def _slot_claims(
    snapshot: _ArchiveSnapshot,
    states_fd: int,
    states_dir: Path,
) -> dict[int, str]:
    slots_dir = states_dir / "_slots"
    slots_fd = snapshot.open_directory(
        states_fd, "_slots", slots_dir, optional=True
    )
    if slots_fd is None:
        return {}
    claims: dict[int, str] = {}
    for name in snapshot.scan_names(
        slots_fd, slots_dir, limit=2 * MAX_STATE_FILES + 4
    ):
        child = slots_dir / name
        match = _SLOT_NAME.fullmatch(name)
        if match is None:
            if child.suffix == ".sha256":
                _invariant("Generation manifest sequence-claim filename is malformed", path=child)
            continue
        sequence = int(match.group("sequence"))
        payload = snapshot.read_regular(
            slots_fd, name, child, max_bytes=256
        )
        try:
            text = payload.decode("ascii")
        except UnicodeDecodeError:
            _invariant("Generation manifest sequence claim is malformed", path=child)
        if not re.fullmatch(r"[0-9a-f]{64}\n", text):
            _invariant("Generation manifest sequence claim is malformed", path=child)
        claims[sequence] = text[:-1]
        if len(claims) > MAX_STATE_FILES + 1:
            _invariant(
                "Generation archive has too many sequence claims",
                path=slots_dir,
                detail={"limit": MAX_STATE_FILES + 1},
            )
    return claims


def _pending_files(
    snapshot: _ArchiveSnapshot,
    states_fd: int,
    states_dir: Path,
) -> tuple[int | None, dict[int, tuple[str, Path]]]:
    pending_dir = states_dir / "_pending"
    pending_fd = snapshot.open_directory(
        states_fd, "_pending", pending_dir, optional=True
    )
    if pending_fd is None:
        return None, {}
    found: dict[int, tuple[str, Path]] = {}
    for name in snapshot.scan_names(
        pending_fd, pending_dir, limit=MAX_STATE_FILES + 1
    ):
        path = pending_dir / name
        match = _PENDING_NAME.fullmatch(name)
        if match is None:
            if path.suffix == ".json":
                _invariant(
                    "Generation pending-state filename is malformed", path=path
                )
            continue
        sequence = int(match.group("sequence"))
        if sequence in found:
            _invariant("Generation pending-state sequence is duplicated", path=path)
        found[sequence] = (name, path)
    return pending_fd, found


def validate_archive(
    artifact_dir: str | Path,
    *,
    run_id: str,
    source_type: str,
    run_id_validator: Callable[[str], str] = default_run_id_validator,
    max_bytes: int = MAX_MANIFEST_BYTES,
    _snapshot: _ArchiveSnapshot | None = None,
) -> GenerationArchiveView:
    root = Path(os.path.abspath(os.fspath(artifact_dir)))
    max_bytes = _validate_read_limit(max_bytes)
    base_path = root / "manifest.json"
    owns_snapshot = _snapshot is None
    snapshot = _snapshot or _ArchiveSnapshot(root)
    try:
        base_bytes = snapshot.read_regular(
            snapshot.root_fd, "manifest.json", base_path, max_bytes=max_bytes
        )
        base_manifest = _strict_json_object(base_bytes, base_path)
        _validated_binding(
            base_manifest,
            artifact_dir=root,
            run_id=run_id,
            source_type=source_type,
            run_id_validator=run_id_validator,
        )
        base_hash = _sha256(base_bytes)
        states_dir = root / "manifest_states"
        states_fd = snapshot.open_directory(
            snapshot.root_fd, "manifest_states", states_dir, optional=True
        )
        if states_fd is None:
            files: list[tuple[int, str, str, Path]] = []
            claims: dict[int, str] = {}
            pending_fd: int | None = None
            pending_files: dict[int, tuple[str, Path]] = {}
        else:
            files = _state_files(snapshot, states_fd, states_dir)
            claims = _slot_claims(snapshot, states_fd, states_dir)
            pending_fd, pending_files = _pending_files(
                snapshot, states_fd, states_dir
            )
        latest_manifest = base_manifest
        latest_hash: str | None = None
        latest_state_bytes: bytes | None = None
        expected_previous = base_hash

        for expected_sequence, (sequence, filename_hash, name, path) in enumerate(
            files, start=1
        ):
            if sequence != expected_sequence:
                _invariant(
                    "Generation manifest state chain has a gap or fork",
                    path=states_dir,
                    detail={
                        "expected_sequence": expected_sequence,
                        "found_sequence": sequence,
                    },
                )
            assert states_fd is not None
            payload = snapshot.read_regular(
                states_fd, name, path, max_bytes=max_bytes
            )
            payload_hash = _sha256(payload)
            if payload_hash != filename_hash:
                _invariant(
                    "Generation manifest state filename hash does not match bytes",
                    path=path,
                )
            state = _strict_json_object(payload, path)
            if state.get("schema_version") != STATE_SCHEMA_VERSION:
                _invariant("Unknown generation manifest state schema", path=path)
            if state.get("sequence") != sequence:
                _invariant(
                    "Generation manifest state sequence does not match filename", path=path
                )
            if state.get("base_manifest_sha256") != base_hash:
                _invariant("Generation manifest state base anchor does not match", path=path)
            if state.get("previous_state_sha256") != expected_previous:
                _invariant("Generation manifest state predecessor does not match", path=path)
            manifest = state.get("manifest")
            if not isinstance(manifest, dict):
                _invariant(
                    "Generation manifest state must contain a full manifest object", path=path
                )
            _validated_binding(
                manifest,
                artifact_dir=root,
                run_id=run_id,
                source_type=source_type,
                run_id_validator=run_id_validator,
            )
            slot = _slot_path(states_dir, sequence)
            if claims.get(sequence) != payload_hash:
                _invariant(
                    "Generation manifest sequence claim does not match state", path=slot
                )
            latest_manifest = manifest
            latest_hash = payload_hash
            latest_state_bytes = payload
            expected_previous = payload_hash
            pending_file = pending_files.get(sequence)
            if pending_file is not None:
                if pending_fd is None:  # pragma: no cover - construction invariant
                    _invariant(
                        "Generation pending-state directory is unavailable",
                        path=pending_file[1],
                    )
                pending_name, pending_path = pending_file
                pending_payload = snapshot.read_regular(
                    pending_fd,
                    pending_name,
                    pending_path,
                    max_bytes=max_bytes,
                )
                if pending_payload != payload:
                    _invariant(
                        "Completed generation state disagrees with its pending journal",
                        path=pending_path,
                    )

        extra_claims = set(claims) - set(range(1, len(files) + 1))
        if extra_claims and extra_claims != {len(files) + 1}:
            _invariant(
                "Generation manifest sequence claims have a gap or fork",
                path=states_dir / "_slots",
                detail={"unexpected_sequences": sorted(extra_claims)},
            )

        pending_state_bytes: bytes | None = None
        for sequence, (_name, path) in pending_files.items():
            if sequence > MAX_STATE_FILES:
                _invariant(
                    "Generation pending state exceeds the manifest-state limit",
                    path=path,
                    detail={"limit": MAX_STATE_FILES},
                )
            if sequence <= len(files):
                continue
            if sequence != len(files) + 1:
                _invariant(
                    "Generation pending-state journal has a gap or fork", path=path
                )
            if pending_fd is None:  # pragma: no cover - construction invariant
                _invariant(
                    "Generation pending-state directory is unavailable", path=path
                )
            payload = snapshot.read_regular(
                pending_fd, _name, path, max_bytes=max_bytes
            )
            pending_state_bytes = payload
            state = _strict_json_object(payload, path)
            if state.get("schema_version") != STATE_SCHEMA_VERSION:
                _invariant("Unknown generation pending-state schema", path=path)
            if state.get("sequence") != sequence:
                _invariant(
                    "Generation pending-state sequence does not match filename", path=path
                )
            if state.get("base_manifest_sha256") != base_hash:
                _invariant("Generation pending-state base anchor does not match", path=path)
            if state.get("previous_state_sha256") != expected_previous:
                _invariant(
                    "Generation pending-state predecessor does not match", path=path
                )
            pending_manifest = state.get("manifest")
            if not isinstance(pending_manifest, dict):
                _invariant(
                    "Generation pending state must contain a full manifest object", path=path
                )
            _validated_binding(
                pending_manifest,
                artifact_dir=root,
                run_id=run_id,
                source_type=source_type,
                run_id_validator=run_id_validator,
            )
            digest = _sha256(payload)
            if claims.get(sequence) not in {None, digest}:
                _invariant(
                    "Generation pending state disagrees with its sequence claim", path=path
                )

        if extra_claims and pending_state_bytes is None:
            _invariant(
                "Generation sequence claim has no recoverable pending state",
                path=states_dir / "_slots",
            )
        unexpected_pending = set(pending_files) - set(range(1, len(files) + 2))
        if unexpected_pending:
            _invariant(
                "Generation pending-state journal has unexpected sequences",
                path=states_dir / "_pending",
                detail={"unexpected_sequences": sorted(unexpected_pending)},
            )

        _before_snapshot_revalidation()
        snapshot.verify_unchanged()
        return GenerationArchiveView(
            base_manifest=base_manifest,
            latest_manifest=latest_manifest,
            base_manifest_sha256=base_hash,
            latest_state_sha256=latest_hash,
            sequence=len(files),
            _latest_state_bytes=latest_state_bytes,
            _pending_state_bytes=pending_state_bytes,
        )
    finally:
        if owns_snapshot:
            snapshot.close()


def create_base_manifest(
    artifact_dir: str | Path,
    manifest: dict[str, Any],
    *,
    run_id: str,
    source_type: str,
    run_id_validator: Callable[[str], str] = default_run_id_validator,
) -> GenerationArchiveView:
    root = Path(artifact_dir)
    _validated_binding(
        manifest,
        artifact_dir=root,
        run_id=run_id,
        source_type=source_type,
        run_id_validator=run_id_validator,
    )
    base_path = root / "manifest.json"
    try:
        payload = _public_manifest_bytes(manifest)
    except (TypeError, ValueError, RecursionError) as exc:
        _invariant(
            "Generation base manifest could not be serialized as bounded JSON",
            path=base_path,
            detail={"error": f"{type(exc).__name__}: {exc}"},
        )
    _strict_json_object(payload, base_path)
    if len(payload) > MAX_MANIFEST_BYTES:
        _invariant(
            "Generation base manifest exceeds the bounded read limit",
            path=base_path,
            detail={"size": len(payload), "limit": MAX_MANIFEST_BYTES},
        )
    _publish(root, (), "manifest.json", payload)
    return validate_archive(
        root,
        run_id=run_id,
        source_type=source_type,
        run_id_validator=run_id_validator,
    )


def append_manifest_state(
    artifact_dir: str | Path,
    manifest: dict[str, Any],
    *,
    run_id: str,
    source_type: str,
    run_id_validator: Callable[[str], str] = default_run_id_validator,
    max_bytes: int = MAX_MANIFEST_BYTES,
) -> GenerationArchiveView:
    root = Path(artifact_dir)
    _validated_binding(
        manifest,
        artifact_dir=root,
        run_id=run_id,
        source_type=source_type,
        run_id_validator=run_id_validator,
    )
    candidate_path = root / "manifest_states" / "pending.json"
    try:
        candidate_bytes = _public_manifest_bytes(manifest)
    except (TypeError, ValueError, RecursionError) as exc:
        _invariant(
            "Generation manifest state could not be serialized as bounded JSON",
            path=candidate_path,
            detail={"error": f"{type(exc).__name__}: {exc}"},
        )
    _strict_json_object(candidate_bytes, candidate_path)
    snapshot = _ArchiveSnapshot(root)
    expected_sequence: int | None = None
    expected_state_sha256: str | None = None
    try:
        view = validate_archive(
            root,
            run_id=run_id,
            source_type=source_type,
            run_id_validator=run_id_validator,
            max_bytes=max_bytes,
            _snapshot=snapshot,
        )
        payload = view._pending_state_bytes
        if payload is not None:
            pending_path = (
                root / "manifest_states" / "_pending" / f"{view.sequence + 1:08d}.json"
            )
            state = _strict_json_object(payload, pending_path)
            sequence = view.sequence + 1
            expected_sequence = sequence
            if not _pending_replays_request(state["manifest"], manifest):
                _invariant(
                    "Pending generation state belongs to a different lifecycle transition",
                    path=pending_path,
                )
        elif _manifest_identity_bytes(view.latest_manifest) == _manifest_identity_bytes(manifest):
            expected_sequence = view.sequence
            expected_state_sha256 = view.latest_state_sha256
            if view.sequence:
                if view.latest_state_sha256 is None or view._latest_state_bytes is None:
                    _invariant(
                        "Generation archive latest-state recovery metadata is incomplete",
                        path=root / "manifest_states",
                    )
                state_name = f"{view.sequence:08d}-{view.latest_state_sha256}.json"
                _publish_at(
                    snapshot.root_fd,
                    root,
                    ("manifest_states",),
                    state_name,
                    view._latest_state_bytes,
                )
        else:
            if view.sequence >= MAX_STATE_FILES:
                _invariant(
                    "Generation archive has reached the manifest-state limit",
                    path=root / "manifest_states",
                    detail={"limit": MAX_STATE_FILES},
                )
            sequence = view.sequence + 1
            expected_sequence = sequence
            previous = view.latest_state_sha256 or view.base_manifest_sha256
            state = {
                "schema_version": STATE_SCHEMA_VERSION,
                "sequence": sequence,
                "previous_state_sha256": previous,
                "base_manifest_sha256": view.base_manifest_sha256,
                "manifest": manifest,
            }
            states_dir = root / "manifest_states"
            pending_path = states_dir / f"{sequence:08d}-pending.json"
            try:
                payload = _state_bytes(state)
            except (TypeError, ValueError, RecursionError) as exc:
                _invariant(
                    "Generation manifest state could not be serialized as bounded JSON",
                    path=pending_path,
                    detail={"error": f"{type(exc).__name__}: {exc}"},
                )
            _strict_json_object(payload, pending_path)
            if len(payload) > max_bytes:
                _invariant(
                    "Generation manifest state exceeds the bounded read limit",
                    path=pending_path,
                    detail={"size": len(payload), "limit": max_bytes},
                )
            # The fixed sequence journal wins before the digest slot. A hard
            # crash at any later boundary can therefore replay these exact
            # bytes instead of recomputing wall-clock fields.
            _before_pending_claim()
            _publish_at(
                snapshot.root_fd,
                root,
                ("manifest_states", "_pending"),
                f"{sequence:08d}.json",
                payload,
            )
        if payload is not None:
            if sequence > MAX_STATE_FILES:
                _invariant(
                    "Generation pending state exceeds the manifest-state limit",
                    path=root / "manifest_states" / "_pending",
                    detail={"limit": MAX_STATE_FILES},
                )
            digest = _sha256(payload)
            expected_state_sha256 = digest
            _before_sequence_claim()
            _publish_at(
                snapshot.root_fd,
                root,
                ("manifest_states", "_slots"),
                f"{sequence:08d}.sha256",
                (digest + "\n").encode("ascii"),
            )
            _publish_at(
                snapshot.root_fd,
                root,
                ("manifest_states",),
                f"{sequence:08d}-{digest}.json",
                payload,
            )
    finally:
        snapshot.close()
    # Never return the pre-publication view. Besides validating the completed
    # chain, this binds the result to the currently named archive root.
    committed = validate_archive(
        root,
        run_id=run_id,
        source_type=source_type,
        run_id_validator=run_id_validator,
        max_bytes=max_bytes,
    )
    if committed.sequence != expected_sequence:
        _invariant(
            "Generation archive no longer contains the requested lifecycle commit",
            path=root / "manifest_states",
            detail={
                "expected_sequence": expected_sequence,
                "observed_sequence": committed.sequence,
            },
        )
    if committed.latest_state_sha256 != expected_state_sha256:
        _invariant(
            "Generation archive lifecycle commit identity changed before return",
            path=root / "manifest_states",
            detail={
                "expected_state_sha256": expected_state_sha256,
                "observed_state_sha256": committed.latest_state_sha256,
            },
        )
    if not _pending_replays_request(committed.latest_manifest, manifest):
        _invariant(
            "Generation archive lifecycle commit does not satisfy the requested transition",
            path=root / "manifest_states",
        )
    return committed


def load_latest_manifest(
    artifact_dir: str | Path,
    *,
    run_id: str,
    source_type: str,
    run_id_validator: Callable[[str], str] = default_run_id_validator,
    max_bytes: int = MAX_MANIFEST_BYTES,
) -> dict[str, Any]:
    root = Path(os.path.abspath(os.fspath(artifact_dir)))
    view = validate_archive(
        artifact_dir,
        run_id=run_id,
        source_type=source_type,
        run_id_validator=run_id_validator,
        max_bytes=max_bytes,
    )
    if view._pending_state_bytes is not None:
        path = root / "manifest_states" / "_pending" / f"{view.sequence + 1:08d}.json"
        state = _strict_json_object(view._pending_state_bytes, path)
        manifest = state.get("manifest")
        if not isinstance(manifest, dict):  # already validated; keep this seam fail closed
            _invariant("Generation pending state has no manifest", path=path)
        return manifest
    return view.latest_manifest


__all__ = [
    "GenerationArchiveView",
    "STATE_SCHEMA_VERSION",
    "MAX_MANIFEST_BYTES",
    "MAX_STATE_FILES",
    "MAX_JSON_DEPTH",
    "default_run_id_validator",
    "create_base_manifest",
    "append_manifest_state",
    "load_latest_manifest",
    "validate_archive",
]
