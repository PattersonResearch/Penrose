"""Shared decision-log recording helpers for batch referees.

This module intentionally writes only the recorded-adjudication corpus
(`decisions.jsonl`). It does not queue proposals and does not promote anything
to the approved brain; P9 remains the only promotion path.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import asdict
from typing import Any

from . import config
from .brain import Claim, Decision
from .pipeline import decisions


def stable_claim_id(prefix: str, identity: dict[str, Any]) -> str:
    """Return a deterministic content-hash claim id for a batch claim.

    List values are normalized order-insensitively (sort_keys handles dict keys but not list contents),
    so e.g. reordering the `universe` constant does not change ids and orphan prior decisions. Identity
    lists must therefore be order-insensitive (they are — the universe is a set of names)."""
    norm = {k: (sorted(v, key=str) if isinstance(v, list) else v) for k, v in identity.items()}
    payload = json.dumps(norm, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix.strip())
    return f"{safe_prefix}_{digest}"


def has_live_decision(source_id: str) -> bool:
    """True when the latest decision state for this per-claim source is active.

    Superseded rows count as not adjudicated, so a claim whose latest state is a
    supersession marker is eligible to re-run.
    """
    path = config.DECISIONS_LOG
    if not path.exists():
        return False
    try:
        latest: dict[str, dict] = {}
        order: list[str] = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ident = str(row.get("decision_id") or row.get("claim_id") or "")
            if not ident:
                continue
            if ident not in latest:
                order.append(ident)
            latest[ident] = row
        for ident in order:
            row = latest[ident]
            if decisions._decision_row_source_id(row) == source_id and row.get("verdict") != "superseded":
                return True
    except Exception as exc:  # noqa: BLE001 - skip-adjudicated must fail open
        print(f"[penrose] decision-log read failed for {source_id}: {exc}", file=sys.stderr)
    return False


def record_batch_decision(
    claim: Claim,
    decision: Decision,
    backtest: dict | None,
    *,
    source_id: str,
    run_id: str,
    family: str,
    search_denominator: int | None,
    search_cohort_id: str | None = None,
) -> bool:
    """Append one batch referee decision using the run_source decision schema.

    `source_id` is the deterministic per-claim content hash. The replacement row is APPENDED first, then
    the supersede pass runs — matching `run_source`'s append-then-supersede order. That closes a crash-window
    integrity gap (a crash after the append leaves the new row live, never a superseded-with-no-replacement
    state) and lets the run.py skip logic drop the redundant self-marker.
    """
    try:
        log_claim = copy.copy(claim)
        log_claim.source_id = source_id
        log_claim.search_cohort_id = str(search_cohort_id or family)
        log_claim.search_denominator = search_denominator

        dec = copy.copy(decision)
        dec.claim_id = claim.claim_id
        if not str(dec.decision_id or "").strip():
            dec.decision_id = f"{claim.claim_id}-d1"

        metrics = dict(dec.metrics or {})
        if backtest:
            for key in (
                "claim_type",
                "n_trials",
                "psr",
                "dsr",
                "oos_sharpe",
                "edge_t",
                "n_oos",
                "bars_per_year",
            ):
                if key in backtest and key not in metrics:
                    metrics[key] = backtest.get(key)
        if search_denominator is not None:
            metrics.setdefault("search_denominator", search_denominator)
        metrics.setdefault("batch_family", family)
        dec.metrics = metrics

        run_log = {"source_id": source_id, "idempotency": {"run_id": run_id}}
        row = decisions._decision_log_row(dec, log_claim, run_log)
        # Batch decisions have no durable P7 ledger (the referee uses an isolated temporary
        # ledger), so keep the declared cohort and denominator on the append-only decision row.
        row["search_cohort_id"] = log_claim.search_cohort_id
        row["search_denominator"] = search_denominator
        decisions._append_scientific_jsonl(config.DECISIONS_LOG, row)
        # Supersede AFTER the append (run_source order): the new row is now the latest for this source, so
        # a prior live row is marked superseded and the run's own row is skipped (no redundant self-marker).
        decisions._supersede_decision_rows(source_id, run_id)
        return True
    except Exception as exc:  # noqa: BLE001 - corpus persistence must be fail-open for batch runs
        print(f"[penrose] decision-log write failed for {source_id}: {exc}", file=sys.stderr)
        return False
