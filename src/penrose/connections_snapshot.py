"""Immutable snapshots and deterministic diffs for advisory corpus connections.

``dashboard/connections.json`` remains a replaceable derived view. Every distinct view written
through this module is first published into an append-only content-addressed directory, so the
prior projection remains recoverable. Nothing here participates in verdict logic.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import storage
from .brain_connect import Record, evidence_root

CONNECTIONS_SCHEMA_VERSION = 2
SNAPSHOT_SCHEMA_VERSION = 1
_SNAPSHOT_NAME = re.compile(r"^[0-9a-f]{64}--[0-9a-f]{64}\.json$")


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(
        value,
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    ) + "\n").encode("utf-8")


def _compact_hash(value: Any) -> str:
    return hashlib.sha256(storage.stable_dumps(value).encode("utf-8")).hexdigest()


def _byte_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_connections(path: str | Path) -> dict | None:
    """Read one connections object; missing, unreadable, or malformed data fails soft."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def principles(payload: Mapping[str, Any] | None) -> list[dict]:
    rows = (payload or {}).get("principles")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def connections_diff(
    current: Mapping[str, Any] | None,
    previous: Mapping[str, Any] | None,
) -> dict:
    """Compare principle projections by stable lineage id."""
    current_by_id = {
        str(row["principle_id"]): row
        for row in principles(current)
        if row.get("principle_id")
    }
    previous_by_id = {
        str(row["principle_id"]): row
        for row in principles(previous)
        if row.get("principle_id")
    }
    current_ids = set(current_by_id)
    previous_ids = set(previous_by_id)
    moved = []
    for principle_id in sorted(current_ids & previous_ids):
        old = previous_by_id[principle_id].get("confidence")
        new = current_by_id[principle_id].get("confidence")
        if old != new:
            moved.append({"principle_id": principle_id, "old": old, "new": new})
    return {
        "appeared": sorted(current_ids - previous_ids),
        "disappeared": sorted(previous_ids - current_ids),
        "confidence_moved": moved,
    }


def _projection_core(payload: Mapping[str, Any]) -> dict:
    core = {
        str(key): value
        for key, value in payload.items()
        if key not in {"diff", "snapshot"}
    }
    core["connections_schema_version"] = CONNECTIONS_SCHEMA_VERSION
    return core


def _snapshot_name(corpus_root: str, payload: bytes) -> str:
    return f"{corpus_root}--{_byte_hash(payload)}.json"


def _reassert_current_snapshot(
    payload: Mapping[str, Any],
    raw: bytes,
    snapshots_dir: Path,
) -> str | None:
    snapshot = payload.get("snapshot")
    corpus_root = (snapshot or {}).get("corpus_evidence_root") if isinstance(snapshot, dict) else None
    if not isinstance(corpus_root, str) or not re.fullmatch(r"[0-9a-f]{64}", corpus_root):
        return None
    name = _snapshot_name(corpus_root, raw)
    storage.immutable_create(snapshots_dir / name, raw)
    return name


def write_connections(
    payload: Mapping[str, Any],
    *,
    records: Iterable[Record],
    connections_path: str | Path,
    snapshots_dir: str | Path,
) -> dict:
    """Publish a distinct connections projection snapshot, then replace the live pointer.

    Rebuilding an identical projection is idempotent: it reasserts the existing immutable
    snapshot and leaves the pointer bytes unchanged. A changed projection links to the prior
    snapshot by its safe content-addressed basename.
    """
    target = Path(connections_path)
    snapshot_store = Path(snapshots_dir)
    previous = read_connections(target)
    previous_raw: bytes | None = None
    try:
        if previous is not None:
            previous_raw = target.read_bytes()
    except OSError:
        previous = None

    corpus_root = evidence_root(records)
    core = _projection_core(payload)
    core["corpus_evidence_root"] = corpus_root
    projection_hash = _compact_hash(core)

    if previous is not None and _compact_hash(_projection_core(previous)) == projection_hash:
        assert previous_raw is not None
        name = _reassert_current_snapshot(previous, previous_raw, snapshot_store)
        if name is not None:
            return {
                "snapshot_path": str(snapshot_store / name),
                "snapshot_content_hash": _byte_hash(previous_raw),
                "corpus_evidence_root": corpus_root,
                "projection_hash": projection_hash,
                "created": False,
                "diff": connections_diff(previous, _previous_snapshot(previous, snapshot_store)),
            }

    previous_name = None
    if previous is not None and previous_raw is not None:
        previous_name = _reassert_current_snapshot(previous, previous_raw, snapshot_store)

    diff = connections_diff(core, previous)
    emitted = dict(core)
    emitted["diff"] = diff
    emitted["snapshot"] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "corpus_evidence_root": corpus_root,
        "previous_snapshot": previous_name,
    }
    encoded = _canonical_bytes(emitted)
    name = _snapshot_name(corpus_root, encoded)
    snapshot_path = snapshot_store / name
    created = storage.immutable_create(snapshot_path, encoded)
    storage.atomic_replace(target, encoded)
    return {
        "snapshot_path": str(snapshot_path),
        "snapshot_content_hash": _byte_hash(encoded),
        "corpus_evidence_root": corpus_root,
        "projection_hash": projection_hash,
        "created": created,
        "diff": diff,
    }


def _previous_snapshot(
    current: Mapping[str, Any],
    snapshots_dir: str | Path,
) -> dict | None:
    snapshot = current.get("snapshot")
    name = snapshot.get("previous_snapshot") if isinstance(snapshot, dict) else None
    if not isinstance(name, str) or not _SNAPSHOT_NAME.fullmatch(name):
        return None
    return read_connections(Path(snapshots_dir) / name)


def current_diff(
    connections_path: str | Path,
    snapshots_dir: str | Path,
) -> dict:
    """Return the current-vs-prior derived diff, including a clean empty-store result."""
    current = read_connections(connections_path)
    if current is None:
        return {
            "status": "no_connections",
            "appeared": [],
            "disappeared": [],
            "confidence_moved": [],
        }
    return {
        "status": "ok",
        **connections_diff(current, _previous_snapshot(current, snapshots_dir)),
    }
