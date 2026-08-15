"""Venue-aware execution-cost resolution (Fable+Sol consult; both converged).

Resolves the all-in round-trip cost for a claim from its DECLARED execution contract against the
frozen versioned `config.EXECUTION_COST_SCHEDULE`. Pure and deterministic: given a claim + a
schedule it always returns the same (cost_frac, provenance), so the resolved value can be pinned
in the replay receipt for byte-exact replay.

Falsification-first invariants (see the schedule docstring in config.py):
  * TAKER is the only survivable default; a maker *assertion* is not evidence, so it resolves at
    taker + an availability hazard until forward fill-evidence exists (a future "cost-contingent"
    verdict lifts it).
  * UNDECLARED execution -> conservative flat fallback (omission never earns a cheaper cost).
  * DECLARED-but-unknown venue/instrument -> at least the flat fallback, never a claimant value.
  * all-in = max(scheduled, friction_floor) — entries are already all-in (fee + typical spread);
    the floor is a MINIMUM (only bites on a sub-floor venue), never added on top.

This module does NOT itself gate or mutate a verdict; it only prices execution. Wiring it into the
single cost_frac resolution point (so the same value threads through net construction, the
walk-forward/permutation tests, and the cost gate) is a separate, later slice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .. import config


@dataclass(frozen=True)
class ResolvedCost:
    """One frozen execution-cost decision threaded through scoring and replay."""

    cost_frac: float
    provenance: dict
    schedule_version: str

    @classmethod
    def from_claim(
        cls,
        claim: Any,
        *,
        schedule: dict | None = None,
    ) -> "ResolvedCost":
        """Resolve a claim exactly once against the selected frozen schedule."""

        cost_frac, provenance = resolve_execution_cost_frac(
            claim,
            schedule=schedule,
        )
        version = provenance.get("schedule_version")
        return cls(
            cost_frac=cost_frac,
            provenance=dict(provenance),
            schedule_version=str(version or ""),
        )


def _norm(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _claim_execution(claim: Any) -> dict:
    """Read a claim's declared execution contract, if any: {venue, instrument, order_mode}.

    Looks first for an explicit `execution` attr/key, then under the existing `data_provenance`
    dict (`data_provenance.execution`) — the latter needs no Claim-schema change, so a claim that
    does not declare execution serializes byte-identically to today. Absent -> {} -> fallback."""
    def _dp(obj):
        dp = obj.get("data_provenance") if isinstance(obj, dict) else getattr(obj, "data_provenance", None)
        return dp.get("execution") if isinstance(dp, dict) else None

    if isinstance(claim, dict):
        exe = claim.get("execution") or _dp(claim)
    else:
        exe = getattr(claim, "execution", None) or _dp(claim)
    return exe if isinstance(exe, dict) else {}


def resolve_execution_cost_frac(claim: Any, *, schedule: dict | None = None) -> tuple[float, dict]:
    """Return (cost_frac, provenance) for a claim. cost_frac is an all-in round-trip fraction."""
    sched = schedule if isinstance(schedule, dict) else config.EXECUTION_COST_SCHEDULE
    friction = float(sched.get("friction_floor_bps", 0.0))
    fallback_bps = float(sched.get("default_fallback_bps", 8.0))
    venues = sched.get("venues", {}) if isinstance(sched.get("venues"), dict) else {}

    exe = _claim_execution(claim)
    venue = _norm(exe.get("venue"))
    instrument = _norm(exe.get("instrument"))
    order_mode = _norm(exe.get("order_mode")) or "taker"

    prov: dict = {
        "schedule_version": sched.get("version"),
        "declared_venue": venue or None,
        "declared_instrument": instrument or None,
        "order_mode_requested": order_mode,
        "friction_floor_bps": friction,
        "availability_hazard": False,
    }

    if not venue or not instrument:
        scheduled_bps = fallback_bps
        prov.update(basis="undeclared_fallback", order_mode_applied="taker")
    else:
        # normalize BOTH sides so a schedule authored with natural-case/hyphenated keys can't
        # silently miss and degrade to fallback (GLM audit MEDIUM: lookup was raw-keyed).
        venue_tbl = next((v for k, v in venues.items() if _norm(k) == venue and isinstance(v, dict)), None) or {}
        entry = next((e for k, e in venue_tbl.items() if _norm(k) == instrument), None)
        if not isinstance(entry, dict):
            # declared but not in the frozen table -> never cheaper than the conservative flat
            scheduled_bps = fallback_bps
            prov.update(basis="declared_unknown_fallback", order_mode_applied="taker")
        else:
            # TAKER is the only survivable default. A maker *request* does not lower the cost; it is
            # honored only with forward fill-evidence (not yet available), so we charge taker and
            # raise an availability hazard so the strategy cannot claim a passive fill for free.
            scheduled_bps = float(entry.get("taker", fallback_bps))
            if order_mode == "maker":
                prov.update(availability_hazard=True)
            prov.update(basis="scheduled", order_mode_applied="taker")

    # Entries are ALL-IN; the floor is a minimum, never an addition -> a declared liquid venue
    # (e.g. CME == fallback) is byte-identical to the legacy flat cost, and only a sub-floor venue
    # is ever lifted. This keeps existing/eval claims unchanged while pricing declared venues honestly.
    all_in_bps = max(scheduled_bps, friction)
    prov.update(all_in_bps=all_in_bps)
    return all_in_bps / 1e4, prov


def maker_cost_frac(claim: Any, *, schedule: dict | None = None) -> float | None:
    """Return the declared venue's lower maker all-in cost, when one exists.

    This deliberately does not price the backtest at maker: a daily backtest cannot establish
    passive-fill probability.  It only exposes the frozen schedule value for P8 to identify the
    narrow ``cost_contingent`` case, which remains availability-hazard-capped pending forward
    fill validation.  Undeclared and unknown contracts have no maker counterfactual.
    """
    sched = schedule if isinstance(schedule, dict) else config.EXECUTION_COST_SCHEDULE
    friction = float(sched.get("friction_floor_bps", 0.0))
    venues = sched.get("venues", {}) if isinstance(sched.get("venues"), dict) else {}

    exe = _claim_execution(claim)
    venue = _norm(exe.get("venue"))
    instrument = _norm(exe.get("instrument"))
    if not venue or not instrument:
        return None

    venue_tbl = next(
        (value for key, value in venues.items() if _norm(key) == venue and isinstance(value, dict)),
        None,
    ) or {}
    entry = next(
        (value for key, value in venue_tbl.items() if _norm(key) == instrument),
        None,
    )
    if not isinstance(entry, dict):
        return None
    try:
        maker_bps = float(entry["maker"])
        taker_bps = float(entry["taker"])
    except (KeyError, TypeError, ValueError):
        return None
    if (not math.isfinite(maker_bps) or not math.isfinite(taker_bps)
            or maker_bps < 0.0 or taker_bps < 0.0 or maker_bps >= taker_bps):
        return None
    return max(maker_bps, friction) / 1e4
