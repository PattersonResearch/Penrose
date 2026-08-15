"""Deterministic advisory grounding for every generation surface.

The mutable ``dashboard/connections.json`` file is only a view.  Generation checks that view
against the effective latest-live decision corpus and refreshes it through the immutable Phase 2
snapshot writer when its corpus evidence root is stale.  Nothing in this module participates in
verdict execution or ranking.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from . import brain_connect, connections_snapshot
from .learning import load_decision_records
from .runtime import RuntimeContext

LOG = logging.getLogger(__name__)
GENERATION_PRINCIPLE_LIMIT = 6


def _paths(context: RuntimeContext | Any) -> tuple[Path, Path, Path, Path]:
    paths = context.paths
    snapshots = Path(getattr(
        paths,
        "connections_snapshots",
        Path(paths.root) / "dashboard" / "connections_snapshots",
    ))
    current = Path(getattr(paths, "connections_json", snapshots.parent / "connections.json"))
    return (
        Path(paths.decisions_log),
        Path(paths.analysis_index),
        current,
        snapshots,
    )


def _payload(result: brain_connect.Connections) -> dict:
    return asdict(result)


def _view_root(payload: Mapping[str, Any] | None) -> str | None:
    value = (payload or {}).get("corpus_evidence_root")
    return value if isinstance(value, str) and value else None


def _snapshot_id(path: Path, corpus_root: str | None) -> str | None:
    if corpus_root is None:
        return None
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    return f"{corpus_root}--{digest}.json"


def select_principles(
    payload: Mapping[str, Any] | None,
    *,
    limit: int = GENERATION_PRINCIPLE_LIMIT,
) -> list[dict]:
    """Return the existing confidence-only generation shortlist deterministically.

    Confidence remains the ranking signal.  Support and immutable identities are tie-breakers
    only; no verdict-survival or usage signal is consulted.
    """
    rows = connections_snapshot.principles(payload)

    def order(row: Mapping[str, Any]) -> tuple:
        try:
            confidence = float(row.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            support = int(row.get("supporting_kill_count", row.get("n_observations", 0)))
        except (TypeError, ValueError):
            support = 0
        return (
            -confidence,
            -support,
            str(row.get("principle_id") or ""),
            str(row.get("principle_version_id") or ""),
        )

    return [dict(row) for row in sorted(rows, key=order)[:max(0, int(limit))]]


def grounding_artifact(
    payload: Mapping[str, Any] | None,
    *,
    connections_path: Path,
    limit: int = GENERATION_PRINCIPLE_LIMIT,
) -> dict:
    """Freeze the exact distillation identities and rows injected into one run."""
    selected = select_principles(payload, limit=limit)
    corpus_root = _view_root(payload)
    failure_clusters = (payload or {}).get("failure_clusters")
    cross_domain = (payload or {}).get("cross_domain")
    return {
        "corpus_evidence_root": corpus_root,
        "connections_snapshot_id": _snapshot_id(connections_path, corpus_root),
        "principle_ids": [
            str(row["principle_id"])
            for row in selected
            if row.get("principle_id")
        ],
        "principle_version_ids": [
            str(row["principle_version_id"])
            for row in selected
            if row.get("principle_version_id")
        ],
        "principles": selected,
        "failure_clusters": [
            dict(row) for row in failure_clusters[:6] if isinstance(row, Mapping)
        ] if isinstance(failure_clusters, list) else [],
        "cross_domain": [
            dict(row) for row in cross_domain[:4] if isinstance(row, Mapping)
        ] if isinstance(cross_domain, list) else [],
    }


def grounding_receipt(grounding: Mapping[str, Any] | None) -> dict:
    """Return the compact identity copied into immutable generation manifests."""
    value = grounding or {}
    return {
        "corpus_evidence_root": value.get("corpus_evidence_root"),
        "connections_snapshot_id": value.get("connections_snapshot_id"),
        "grounding_principle_ids": list(
            value.get("principle_ids") or value.get("grounding_principle_ids") or []
        ),
        "grounding_principle_version_ids": list(
            value.get("principle_version_ids")
            or value.get("grounding_principle_version_ids")
            or []
        ),
    }


def load_generation_grounding(
    *,
    context: RuntimeContext | Any | None = None,
    corpus_epoch_id: str | None = None,
    limit: int = GENERATION_PRINCIPLE_LIMIT,
) -> dict:
    """Return evidence-root-matched generation grounding, refreshing stale views inline.

    Refresh is content-triggered only.  If discovery or publication fails, the existing view is
    retained and returned with a warning; generation remains available and the frozen artifact
    truthfully identifies the possibly stale grounding it actually used.
    """
    context = context or RuntimeContext.from_config()
    decisions_path, analysis_path, current_path, snapshots_dir = _paths(context)
    existing = connections_snapshot.read_connections(current_path)
    current_root: str | None = None
    refresh_attempted = False
    try:
        records = load_decision_records(
            decisions_path,
            analysis_path,
            corpus_epoch_id=corpus_epoch_id,
            context=context,
        )
        current_root = brain_connect.evidence_root(records)
        if _view_root(existing) != current_root:
            refresh_attempted = True
            result = brain_connect.discover(
                records,
                prior_principles=connections_snapshot.principles(existing),
            )
            connections_snapshot.write_connections(
                _payload(result),
                records=records,
                connections_path=current_path,
                snapshots_dir=snapshots_dir,
            )
            existing = connections_snapshot.read_connections(current_path)
            if _view_root(existing) != current_root:
                raise RuntimeError("refreshed connections view did not retain its evidence_root")
            LOG.warning(
                "connections stale for evidence_root %s \u2192 refreshed",
                current_root,
            )
    except Exception as exc:  # noqa: BLE001 - advisory grounding must never block generation
        # A durable replace can be commit-uncertain if directory fsync reports after rename.
        # Re-read the view so the returned grounding always matches bytes now on disk.
        on_disk = connections_snapshot.read_connections(current_path)
        if on_disk is not None:
            existing = on_disk
        if refresh_attempted and current_root is not None:
            LOG.warning(
                "connections stale for evidence_root %s; refresh failed (%s); "
                "using the existing connections view",
                current_root,
                type(exc).__name__,
            )
        else:
            LOG.warning(
                "connections freshness could not compute the current evidence_root (%s); "
                "using the existing connections view",
                type(exc).__name__,
            )

    return grounding_artifact(existing, connections_path=current_path, limit=limit)


__all__ = [
    "GENERATION_PRINCIPLE_LIMIT",
    "grounding_artifact",
    "grounding_receipt",
    "load_generation_grounding",
    "select_principles",
]
