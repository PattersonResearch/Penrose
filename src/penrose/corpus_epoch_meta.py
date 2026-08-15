"""Learning-corpus epoch metadata.

This is distinct from confirmation-reserve epochs in ``corpus.py``. The active
``corpus_epoch_id`` is provenance only; missing or broken metadata fails open to
``None`` and must never affect verdict computation.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import storage
from .runtime import RuntimeContext


LEGACY_EPOCH_ID = "legacy-epoch-0"
LEGACY_EPOCH_NOTE = "pre-reset corpus, preserved, not re-scored"


def manifest_path(context: RuntimeContext | None = None) -> Path:
    context = context or RuntimeContext.from_config()
    return context.paths.corpus_epoch_manifest


def active_corpus_epoch_id(*, context: RuntimeContext | None = None) -> str | None:
    path = manifest_path(context)
    try:
        if not path.exists() or path.stat().st_size == 0:
            return None
        doc = json.loads(path.read_text())
        if not isinstance(doc, dict):
            return None
        epoch_id = doc.get("active_corpus_epoch_id")
        if not isinstance(epoch_id, str) or not epoch_id.strip():
            return None
        return epoch_id
    except Exception:  # noqa: BLE001 - manifest failures are fail-open metadata misses
        return None


def set_active_corpus_epoch(
    epoch_id: str, *, context: RuntimeContext | None = None,
) -> None:
    epoch_id = str(epoch_id).strip()
    if not epoch_id:
        raise ValueError("epoch_id must be a non-empty string")
    path = manifest_path(context)
    payload = {
        "active_corpus_epoch_id": epoch_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    storage.atomic_replace(path, json.dumps(payload, sort_keys=True) + "\n")


def stamp_epoch(d: dict, *, context: RuntimeContext | None = None) -> dict:
    if d.get("corpus_epoch_id") is not None:
        return d
    d["corpus_epoch_id"] = active_corpus_epoch_id(context=context)
    return d
