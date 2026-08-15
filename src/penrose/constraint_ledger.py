"""Append-only feasibility constraints, isolated from empirical evidence stores.

Constraint rows describe cost feasibility only.  This module deliberately has
no imports from corpus, learning, or principle-minting code; those surfaces must
never treat a constraint as empirical support.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from . import config, storage


ENTRY_FIELDS = (
    "claim_id",
    "family",
    "direction",
    "breakeven_cost_frac",
    "configured_cost_frac",
    "margin",
    "basis",
    "cost_model_version",
    "logged_at",
)
_BASIS_RANK = {"estimated": 0, "measured": 1}


def cost_model_version(current_config: Any = config) -> str:
    """Return a deterministic version for the cost inputs used by this run."""
    payload = {
        name: getattr(current_config, name, None)
        for name in (
            "FEE_CURVE",
            "VOL_TRADE_COST",
            "COST_SENSITIVITY_GATE",
            "COST_PROVENANCE",
        )
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def stamp_cost_constraint(decision: Any, cost_sensitivity: Mapping[str, Any]) -> None:
    """Attach the non-evidential cost stamp to a decision when the gate acts."""
    margin = cost_sensitivity.get("margin")
    if cost_sensitivity.get("net_positive_at_cost_upper") is False:
        severity = "underwater"
    elif cost_sensitivity.get("capacity_pass") is False:
        severity = "over_capacity"
    else:
        severity = (
            "underwater"
            if margin is not None and float(margin) < 1.0
            else "under_buffered"
        )
    stamp = {
        "evidence_type": "constraint:cost",
        "basis": "measured",
        "breakeven_cost_frac": cost_sensitivity.get("breakeven_cost_frac"),
        "configured_cost_frac": cost_sensitivity.get("configured_cost_frac"),
        "margin": margin,
        "severity": severity,
        "cost_model_version": cost_model_version(),
    }
    decision.metrics.update(stamp)
    for name, value in stamp.items():
        setattr(decision, name, value)


def stamp_estimated_constraint(
    decision: Any,
    *,
    breakeven_cost_frac: float | None,
    configured_cost_frac: float | None,
    margin: float | None,
) -> None:
    """Attach P4's estimated feasibility inputs for persistence only."""
    stamp = {
        "evidence_type": "constraint:cost",
        "basis": "estimated",
        "breakeven_cost_frac": breakeven_cost_frac,
        "configured_cost_frac": configured_cost_frac,
        "margin": margin,
        "cost_model_version": cost_model_version(),
    }
    for name, value in stamp.items():
        setattr(decision, name, value)


def entry_from_decision(decision: Any, decision_row: Mapping[str, Any]) -> dict | None:
    """Project one stamped decision into the constraint-ledger schema."""
    metrics = decision.metrics if isinstance(getattr(decision, "metrics", None), dict) else {}
    evidence_type = getattr(decision, "evidence_type", metrics.get("evidence_type"))
    if evidence_type != "constraint:cost":
        return None

    def field(name: str) -> Any:
        value = getattr(decision, name, None)
        return metrics.get(name) if value is None else value

    return {
        "claim_id": decision.claim_id,
        "family": getattr(decision, "constraint_family", None)
        or decision_row.get("strategy_family")
        or "unknown",
        "direction": getattr(decision, "constraint_direction", "positive"),
        "breakeven_cost_frac": field("breakeven_cost_frac"),
        "configured_cost_frac": field("configured_cost_frac"),
        "margin": field("margin"),
        "basis": field("basis"),
        "cost_model_version": field("cost_model_version"),
        "logged_at": decision_row.get("logged_at"),
    }


def append_entry(
    entry: Mapping[str, Any],
    *,
    path: Path | str | None = None,
    writer: Callable[[Path | str, dict], None] | None = None,
) -> dict:
    """Append one schema-normalized constraint row and return it."""
    row = {name: entry.get(name) for name in ENTRY_FIELDS}
    if row["basis"] not in _BASIS_RANK:
        raise ValueError("constraint basis must be 'estimated' or 'measured'")
    target = Path(path or config.CONSTRAINT_LEDGER)
    if writer is not None:
        writer(target, row)
    else:
        payload = (json.dumps(row, default=str) + "\n").encode("utf-8")
        storage.locked_append(
            target, serialized=payload, require_clean_jsonl_tail=True,
        )
    return row


def append_from_decision(
    decision: Any,
    decision_row: Mapping[str, Any],
    *,
    path: Path | str | None = None,
    writer: Callable[[Path | str, dict], None] | None = None,
) -> dict | None:
    entry = entry_from_decision(decision, decision_row)
    if entry is None:
        return None
    return append_entry(entry, path=path, writer=writer)


def _family_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def read_effective(path: Path | str | None = None) -> list[dict]:
    """Return the effective view, retaining measured rows over estimates."""
    rows, _reports = storage.read_jsonl(
        Path(path or config.CONSTRAINT_LEDGER), policy=storage.DERIVED_FAIL_OPEN
    )
    effective: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for raw in rows:
        if not isinstance(raw, dict) or raw.get("basis") not in _BASIS_RANK:
            continue
        key = (_family_key(raw.get("family")), str(raw.get("direction") or "unknown"))
        if key not in effective:
            order.append(key)
            effective[key] = raw
            continue
        if _BASIS_RANK[raw["basis"]] >= _BASIS_RANK[effective[key]["basis"]]:
            effective[key] = raw
    return [effective[key] for key in order]


def _configured_cost_frac(current_config: Any) -> float | None:
    if isinstance(current_config, Mapping):
        if "configured_cost_frac" in current_config:
            value = current_config.get("configured_cost_frac")
        elif "VOL_TRADE_COST" in current_config:
            value = (current_config.get("VOL_TRADE_COST") or {}).get(
                "deribit_roundtrip_bps_of_vega"
            )
            value = None if value is None else float(value) / 1e4
        else:
            value = current_config.get("deribit_roundtrip_bps_of_vega")
            value = None if value is None else float(value) / 1e4
    else:
        direct = getattr(current_config, "configured_cost_frac", None)
        if direct is not None:
            value = direct
        else:
            cost = getattr(current_config, "VOL_TRADE_COST", {}) or {}
            value = cost.get("deribit_roundtrip_bps_of_vega")
            value = None if value is None else float(value) / 1e4
    return None if value is None else float(value)


def is_stale(entry: Mapping[str, Any], current_config: Any = config) -> bool:
    """Return whether the row's configured cost differs from current config."""
    recorded = entry.get("configured_cost_frac")
    current = _configured_cost_frac(current_config)
    if recorded is None or current is None:
        return recorded != current
    return not math.isclose(float(recorded), current, rel_tol=0.0, abs_tol=1e-12)


read_effective_constraints = read_effective
