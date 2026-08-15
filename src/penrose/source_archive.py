"""Fail-soft, content-addressed archives for original Penrose submissions.

The source archive is deliberately separate from the existing per-kind paper
archive.  Its content directory is addressed by the bytes received at the
submission boundary, so changing a source with the same ``source_id`` creates
history instead of replacing it.

Archive IO is observability only.  Every public helper catches its own errors
and reports one concise line; a broken archive must never change a pipeline
outcome.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .corpus_epoch_meta import active_corpus_epoch_id


_SAFE_COMPONENT = re.compile(r"^[^/\\]+$")
_SAFE_EXTENSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_STRUCTURED_KINDS = frozenset({"claims_json", "mcp_inline"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _warn(message: str, exc: BaseException | None = None) -> None:
    detail = f": {type(exc).__name__}: {exc}" if exc is not None else ""
    # Keep this a single calm, visible line.  Do not emit a traceback from an
    # archival failure or make a caller special-case archive exceptions.
    print(f"[penrose] source archive unavailable; continuing{detail} ({message})",
          file=sys.stderr)


def _plain(value: Any) -> Any:
    """Convert Claim/dataclass-like values into deterministic JSON values."""
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(item) for item in value), key=lambda item: str(item))
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dict__") and not isinstance(value, type):
        try:
            return _plain(vars(value))
        except Exception:  # noqa: BLE001 - JSON fallback below is still fail-soft
            pass
    return value


def _json_bytes(value: Any, *, pretty: bool) -> bytes:
    kwargs = {
        "sort_keys": True,
        "ensure_ascii": False,
        "default": str,
    }
    if pretty:
        rendered = json.dumps(_plain(value), indent=2, **kwargs)
    else:
        rendered = json.dumps(_plain(value), separators=(",", ":"), **kwargs)
    return (rendered + "\n").encode("utf-8")


def serialize_submission_payload(payload: Any) -> bytes:
    """Serialize a structured submission deterministically for ``submission.json``.

    A structured MCP request is already parsed by the connector, so there is
    no wire-level JSON formatting left to preserve.  This canonical encoding is
    the exact byte representation Penrose records for that parsed payload.
    """
    return _json_bytes(payload, pretty=False)


def serialize_normalized_claims(claims: Any) -> bytes:
    """Return the stable on-disk representation of normalized claims."""
    return _json_bytes(list(claims or []), pretty=True)


def _safe_source_id(source_id: Any) -> str:
    value = str(source_id or "").strip()
    if not value or value in {".", ".."} or not _SAFE_COMPONENT.fullmatch(value):
        raise ValueError("source_id is not a safe archive path component")
    return value


def _extension(value: Any, *, fallback: str = ".txt") -> str:
    raw = str(value or "").strip()
    if not raw:
        raw = fallback
    if not raw.startswith("."):
        raw = "." + raw
    suffix = raw[1:].lower()
    if suffix == "markdown":
        suffix = "md"
    if not _SAFE_EXTENSION.fullmatch(suffix):
        raise ValueError("original_ext is not a safe file extension")
    return "." + suffix


def _archive_root() -> Path:
    return Path(getattr(config, "ARCHIVES", config.ROOT / "archives"))


def _logical_relative(path: Path) -> str:
    """Return a clone-safe ROOT-relative name for a runtime archive path.

    Tests and operators may redirect ``config.ARCHIVES`` outside ``ROOT``.  In
    that case the logical layout remains ``archives/...`` while the helper's
    resolver below still finds the redirected filesystem path.
    """
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        root = _archive_root()
        try:
            tail = path.resolve().relative_to(root.resolve())
            return (Path("archives") / tail).as_posix()
        except ValueError:
            return path.name


def _resolve_archive_dir(archive_dir: str | Path) -> Path:
    path = Path(archive_dir)
    if path.is_absolute():
        return path
    # Production receipts/runs use ``archives/...``.  The second branch keeps
    # the same logical path usable when tests redirect ARCHIVES elsewhere.
    parts = path.parts
    configured_root = _archive_root()
    if len(parts) >= 2 and parts[0] == "archives":
        default_root = Path(config.ROOT) / "archives"
        if configured_root.resolve() != default_root.resolve():
            return configured_root / Path(*parts[1:])
        configured_candidate = configured_root / Path(*parts[1:])
        if configured_candidate.exists():
            return configured_candidate
    root_candidate = Path(config.ROOT) / path
    if root_candidate.exists():
        return root_candidate
    if len(parts) >= 2 and parts[0] == "archives":
        return configured_root / Path(*parts[1:])
    return root_candidate


def _existing_original(destination: Path) -> Path | None:
    for child in sorted(destination.iterdir(), key=lambda item: item.name):
        if child.is_file() and (
            child.name == "submission.json" or child.name.startswith("original.")
        ):
            return child
    return None


def _write_immutable(path: Path, payload: bytes) -> None:
    """Write bytes only if absent; a race that creates the file is harmless."""
    try:
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
    except FileExistsError:
        return


def _write_refreshable(path: Path, payload: bytes) -> None:
    """Atomically refresh metadata without leaving a partial JSON document."""
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def archive_submission(
    source_id: str,
    *,
    source_type: str,
    run_id: str,
    original_path: str | Path | None = None,
    original_bytes: bytes | bytearray | memoryview | None = None,
    original_ext: str | None = None,
    submission_kind: str,
    ingested: Any = None,
    corpus_epoch_id: str | None = None,
    ingested_at: str | None = None,
    engine_sha: str | None = None,
    metadata_note: str | None = None,
    original_available: bool = True,
) -> dict | None:
    """Archive one submission and return ROOT-relative lookup paths.

    ``original_path`` wins over ``original_bytes`` when both are supplied, so
    callers can use the exact file boundary without first decoding it.  The
    optional ``original_available=False`` mode is used only for the documented
    fail-soft fallback: the content address is the deterministic fallback
    bytes, no file is falsely labelled as the original, and metadata says why.
    """
    try:
        sid = _safe_source_id(source_id)
        kind = str(submission_kind or "paper")
        path = Path(original_path) if original_path is not None else None
        filename = path.name if path is not None else ""

        if path is not None:
            raw = path.read_bytes()
            ext = _extension(original_ext or path.suffix, fallback=".txt")
        elif original_bytes is not None:
            raw = bytes(original_bytes)
            ext = _extension(original_ext, fallback=".json" if kind in _STRUCTURED_KINDS else ".txt")
            filename = "submission.json" if kind in _STRUCTURED_KINDS else f"original{ext}"
        else:
            raise ValueError("original input bytes were not supplied")

        content_sha256 = hashlib.sha256(raw).hexdigest()
        destination = _archive_root() / "sources" / sid / content_sha256
        destination.mkdir(parents=True, exist_ok=True)

        original_file: Path | None = None
        if original_available:
            existing = _existing_original(destination)
            if existing is None:
                target_name = "submission.json" if kind in _STRUCTURED_KINDS else f"original{ext}"
                target = destination / target_name
                _write_immutable(target, raw)
                existing = _existing_original(destination)
            original_file = existing

        # Preserve the first filename/extension associated with an immutable
        # original even when a later run refreshes the run metadata.
        old_metadata: dict[str, Any] = {}
        metadata_path = destination / "metadata.json"
        if metadata_path.exists():
            try:
                candidate = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(candidate, dict):
                    old_metadata = candidate
            except Exception:  # noqa: BLE001 - refresh below remains authoritative
                old_metadata = {}

        epoch = corpus_epoch_id
        if epoch is None:
            epoch = active_corpus_epoch_id()
        text_sha256 = str(getattr(ingested, "text_sha256", "") or "")
        try:
            n_pages = int(getattr(ingested, "n_pages", 0) or 0)
        except (TypeError, ValueError):
            n_pages = 0
        flags = getattr(ingested, "injection_flags", []) or []
        if not isinstance(flags, list):
            flags = list(flags) if isinstance(flags, (tuple, set, frozenset)) else [str(flags)]

        preserved_filename = old_metadata.get("original_filename")
        preserved_ext = old_metadata.get("original_ext")
        if original_file is not None:
            filename = str(preserved_filename or filename)
            ext = str(preserved_ext or original_file.suffix or ext)

        metadata: dict[str, Any] = {
            "source_id": sid,
            "source_type": str(source_type or ""),
            "ingested_at": str(ingested_at or _now()),
            "content_sha256": content_sha256,
            "text_sha256": text_sha256,
            "original_filename": str(filename or ""),
            "original_ext": str(ext or "") if original_file is not None else None,
            "n_bytes": len(raw),
            "n_pages": n_pages,
            "injection_flags": _plain(flags),
            "submission_kind": kind,
            "run_id": str(run_id or ""),
            "corpus_epoch_id": epoch,
            "original_available": bool(original_available and original_file is not None),
        }
        if engine_sha or os.environ.get("PENROSE_ENGINE_SHA"):
            metadata["engine_sha"] = str(engine_sha or os.environ.get("PENROSE_ENGINE_SHA"))
        if metadata_note:
            metadata["archive_note"] = str(metadata_note)
        if original_file is None and not metadata.get("archive_note"):
            metadata["archive_note"] = "original submission unavailable; fallback bytes archived"

        _write_refreshable(metadata_path, _json_bytes(metadata, pretty=True))

        archive_rel = _logical_relative(destination)
        metadata_rel = _logical_relative(metadata_path)
        original_rel = _logical_relative(original_file) if original_file is not None else None
        return {
            "archive_dir": archive_rel,
            "content_sha256": content_sha256,
            "original_relpath": original_rel,
            "metadata_path": metadata_rel,
        }
    except Exception as exc:  # noqa: BLE001 — source archiving is always fail-soft
        _warn("submission was not archived", exc)
        return None


def archive_normalized_claims(archive_dir: str | Path, claims: Any) -> None:
    """Write the deterministic normalized-claims record once, fail-soft."""
    try:
        destination = _resolve_archive_dir(archive_dir)
        if not destination.is_dir():
            raise FileNotFoundError(f"archive directory not found: {destination}")
        _write_immutable(destination / "normalized_claims.json", serialize_normalized_claims(claims))
    except Exception as exc:  # noqa: BLE001 — normalized archival is observability only
        _warn("normalized claims were not archived", exc)
