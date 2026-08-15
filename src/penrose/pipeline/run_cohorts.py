"""Run-cohort and strategy-family accounting for the P7 orchestration path."""
from __future__ import annotations

import hashlib
import sys

from ..brain import Claim, source_is_unanchored
from ..strategy_family import declared_strategy_family
from . import fidelity_memory, p7_backtest


def _data_domain(claim) -> str:
    """Coarse data-domain bucket for C1 family scoping, inferred from the claim text/class."""
    t = ((getattr(claim, "statement", "") or "") + " " +
         (getattr(claim, "applicable_strategy_class", "") or "")).lower()
    if any(k in t for k in ("polymarket", "kalshi", "prediction market", "election", "event contract")):
        return "prediction_market"
    if any(k in t for k in ("weather", "temperature", "noaa", "hdd", "cdd")):
        return "weather"
    if any(k in t for k in ("btc", "eth", "sol", "crypto", "bitcoin", "funding", "perp", "altcoin")):
        return "crypto"
    if any(k in t for k in ("equity", "equities", "stock", "spx", "s&p", "sp500", "nasdaq", "share")):
        return "equities"
    if any(k in t for k in ("cpi", "fed", "recession", "inflation", "treasury", "bond", "macro", "rate")):
        return "macro"
    return "general"


def _is_preregistered_single_cohort(claim, source=None) -> bool:
    try:
        if source is None and hasattr(claim, "preregistered_single_cohort"):
            return bool(getattr(claim, "preregistered_single_cohort"))
        return fidelity_memory.is_preregistered_single_cohort(claim, source)
    except Exception:  # noqa: BLE001
        return False


def _stamp_resolved_claim_type(claim, claim_type: str) -> str:
    claim_type = str(claim_type or "").strip() or fidelity_memory.DEFAULT_CLAIM_TYPE
    try:
        setattr(claim, "resolved_claim_type", claim_type)
    except Exception:  # noqa: BLE001
        pass
    return claim_type


def _authoritative_claim_type(claim, spec: dict | None = None, source=None) -> str:
    """Resolve the run's single claim_type decision.

    The source-aware classifier can see declarations omitted from extracted claim fields.
    Once resolved, keep that value on the Claim so later no-source paths cannot drift.
    """
    stamped = str(getattr(claim, "resolved_claim_type", "") or "").strip()
    if stamped:
        return stamped
    spec_type = str((spec or {}).get("claim_type") or "").strip()
    if spec_type:
        return _stamp_resolved_claim_type(claim, spec_type)
    if source is not None:
        try:
            return _stamp_resolved_claim_type(
                claim, fidelity_memory.classify_claim_type(claim, source)
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        return fidelity_memory.classify_claim_type(claim)
    except Exception:  # noqa: BLE001
        return fidelity_memory.DEFAULT_CLAIM_TYPE


def _structured_strategy_family(claim, source=None, spec: dict | None = None) -> dict:
    raw = (spec or {}).get("strategy_family")
    if raw is None:
        raw = getattr(claim, "strategy_family", None)
    family = declared_strategy_family(claim, source, raw=raw)
    try:
        setattr(claim, "strategy_family", family)
    except Exception:  # noqa: BLE001
        pass
    return family


def _generation_source_for(claim: Claim, spec: dict | None = None, source=None) -> str:
    if _authoritative_claim_type(claim, spec, source) == "provided_series_statistic":
        return "provided_series_statistic"
    if _authoritative_claim_type(claim, spec, source) == "predictive_regression":
        return "predictive_regression"
    if _authoritative_claim_type(claim, spec, source) == "factor_spanning":
        return "factor_spanning"
    if _authoritative_claim_type(claim, spec, source) == "relative_sharpe":
        return "relative_sharpe"
    if _authoritative_claim_type(claim, spec, source) == "cross_sectional_sort":
        return "cross_sectional_sort"
    if _authoritative_claim_type(claim, spec, source) == "event_study":
        return "event_study"
    if _authoritative_claim_type(claim, spec, source) == "forecast_skill":
        return "forecast_skill"
    if _authoritative_claim_type(claim, spec, source) == "formulaic_signal":
        return "formulaic_signal"
    if _authoritative_claim_type(claim, spec, source) == "frozen_portfolio":
        return "frozen_portfolio"
    if _authoritative_claim_type(claim, spec, source) == "cross_sectional_alpha":
        return "cross_sectional_alpha"
    if _authoritative_claim_type(claim, spec, source) == "relationship_signal":
        return "relationship_signal"
    if claim.source_type == "confirmation":
        return "confirmation"
    if source_is_unanchored(claim.source_type):
        return "generated"
    return "paper"


def _cohort_id(source_id: str, family: str) -> str:
    digest = hashlib.sha256(family.encode("utf-8")).hexdigest()[:16]
    return f"{source_id}:p7:{digest}"


def _family(claim, module, source=None, spec: dict | None = None) -> str:
    """Resolve the live run-module family seam without an import-time cycle."""
    from .run import _family as run_family

    return run_family(claim, module, source, spec)


def _register_run_cohorts(ready_for_backtest: list[dict], source_id: str, source=None) -> None:
    """Register the run's P7-ready claims as per-family cohorts before backtesting.

    This fixes the paper/external path's order-dependent running denominator. The cohort is
    built only from claims that survived P3-P6 and are about to enter P7; if ledger registration
    fails, leave newly computed cohort fields unset so P7 falls back to the prior running count.
    """
    if not ready_for_backtest:
        return
    grouped: dict[str, list[dict]] = {}
    prepared: list[tuple[Claim, str, str, int]] = []
    rows: list[dict] = []
    for item in ready_for_backtest:
        claim = item["claim"]
        spec = item.get("spec")
        claim_type = _authoritative_claim_type(claim, spec, source)
        preregistered_single_cohort = (
            claim_type == "provided_series_statistic"
            and fidelity_memory.is_preregistered_single_cohort(claim, source)
        )
        try:
            setattr(claim, "preregistered_single_cohort", preregistered_single_cohort)
        except Exception:  # noqa: BLE001
            pass
        family = _family(claim, item["module"], source, spec)
        _structured_strategy_family(claim, source, spec)
        item["family"] = family
        if claim_type == "provided_series_statistic" and preregistered_single_cohort:
            cohort_id = f"{source_id}:provided_series:{claim.claim_id}"
            denominator = 1
            prepared.append((claim, family, cohort_id, denominator))
            rows.append({
                "strategy": claim.claim_id,
                "family": family,
                "generation_source": _generation_source_for(claim, spec, source),
                "search_cohort_id": cohort_id,
                "search_denominator": denominator,
            })
            continue
        # A3: cohort authority. A claim flagged `cohort_authoritative` (engine-only; confirmation.py
        # sets it for re-adjudication) with a valid declared cohort/denominator keeps them exactly
        # as declared -- it is NOT added to `prepared`, so the per-run family-size overwrite below
        # never touches it. This is the fix for the whole-search denominator being destroyed at
        # confirmation: without it, this function unconditionally rewrote every claim's
        # search_denominator to this run's own (~1-claim) family size, deflating N down to 1 at
        # exactly the step that must stay conservative. The ledger row below still gets written
        # with the DECLARED denominator, so register_trials' existing monotonic-max-per-cohort
        # rule (a re-registration can only raise, never shrink, an already-registered cohort's
        # denominator) protects it against a future run trying to shrink it.
        if getattr(claim, "cohort_authoritative", False):
            declared_cohort = str(getattr(claim, "search_cohort_id", "") or "").strip()
            declared_denominator = getattr(claim, "search_denominator", None)
            valid_denominator = (
                isinstance(declared_denominator, int) and not isinstance(declared_denominator, bool)
                and declared_denominator >= 1
            )
            if declared_cohort and valid_denominator:
                rows.append({
                    "strategy": claim.claim_id,
                    "family": family,
                    "generation_source": _generation_source_for(claim, spec, source),
                    "search_cohort_id": declared_cohort,
                    "search_denominator": declared_denominator,
                })
                continue
            print(f"[penrose] WARNING: cohort_authoritative claim {claim.claim_id!r} has no "
                  f"valid declared cohort/denominator (search_cohort_id={declared_cohort!r}, "
                  f"search_denominator={declared_denominator!r}); falling back to per-run cohort "
                  "sizing", file=sys.stderr)
        grouped.setdefault(family, []).append(item)

    for family, items in sorted(grouped.items()):
        # The per-run cohort size is this run's P7-ready claim count only. Ignore any
        # stale cohort fields if a Claim object is accidentally reused across runs.
        denominator = len(items)
        cohort_id = _cohort_id(source_id, family)
        for item in items:
            claim = item["claim"]
            prepared.append((claim, family, cohort_id, denominator))
            rows.append({
                "strategy": claim.claim_id,
                "family": family,
                "generation_source": _generation_source_for(claim, item.get("spec"), source),
                "search_cohort_id": cohort_id,
                "search_denominator": denominator,
            })
    try:
        p7_backtest.register_trials(rows)
    except Exception as e:  # noqa: BLE001
        print(f"[penrose] cohort pre-registration failed; falling back to running count: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return
    for claim, _family_name, cohort_id, denominator in prepared:
        claim.search_cohort_id = cohort_id
        claim.search_denominator = denominator


def _cleanup_run_cohorts(ready_for_backtest: list[dict]) -> None:
    cleanup_items = [
        item for item in ready_for_backtest
        if getattr(item["claim"], "source_type", "external_source") != "confirmation"
        and not source_is_unanchored(
            getattr(item["claim"], "source_type", "external_source")
        )
        and _generation_source_for(item["claim"], item.get("spec")) in {
            "paper", "provided_series_statistic", "predictive_regression",
            "factor_spanning", "relative_sharpe", "cross_sectional_sort", "event_study", "forecast_skill",
            "formulaic_signal",
            "frozen_portfolio",
            "cross_sectional_alpha",
        }
    ]
    cohort_ids = {
        str(getattr(item["claim"], "search_cohort_id", "") or "")
        for item in cleanup_items
    }
    strategy_ids = {str(item["claim"].claim_id) for item in cleanup_items}
    try:
        p7_backtest.cleanup_unscored_paper_cohorts(
            cohort_ids, strategy_ids=strategy_ids
        )
    except Exception as e:  # noqa: BLE001
        print(f"[penrose] cohort cleanup failed; continuing: {type(e).__name__}: {e}",
              file=sys.stderr)
