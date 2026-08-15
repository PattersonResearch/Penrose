"""Cheap-kill + routing + verdict stages (P1, P3, P4, P5, P6, P8).

Each returns a small dict describing what it did and whether it killed the claim.
The expensive P7 backtest only runs if a claim survives P3–P5.
"""
from __future__ import annotations

import math
import re
import sys

import numpy as np
try:
    from scipy.stats import norm
except ModuleNotFoundError:
    norm = None

from collections.abc import Mapping

from .. import config, constraint_ledger
from ..brain import (
    BrainReader,
    Claim,
    Decision,
    EXECUTION_EVIDENCE_SUPPORTS_RESEARCH,
    Principle,
    derive_execution_evidence,
    source_is_unanchored,
)
from .. import stats as H        # vendored DSR/Sharpe/capacity — penrose is self-contained
from . import fidelity_memory
from .execution_realism import (
    BOOK_REPLAY_LIMITATION,
    book_replay_decision_effect,
    decision_availability,
    execution_hazards,
)
from .p8_rules import (
    RuleTrace,
    VerdictState,
    append_first_match_phase,
    append_rule_result,
    assert_typed_full_matches_legacy,
    apply_execution_typing_quarantine,
    cost_contingency_detail,
    cost_contingency_reason,
    evaluate_typed_atomic,
    freeze_trace_value,
    _cost_contingency_availability,
)


def _genuine_cscv_pbo(candidate_oos_series, cpcv: dict) -> float | None:
    """Real CSCV PBO for a supplied >=2 candidate family.

    Current production callers do not pass such a family. This helper stays inert
    unless a future caller supplies candidate return series explicitly; the
    single-strategy CPCV path must keep `pbo` as None.
    """
    if not candidate_oos_series:
        return None
    fam = list(candidate_oos_series.values()) if isinstance(candidate_oos_series, dict) else list(candidate_oos_series)
    if len(fam) < 2:
        return None
    vals = []
    for series in fam:
        try:
            arr = [float(x) for x in series if x is not None and not math.isnan(float(x))]
        except (TypeError, ValueError):
            return None
        vals.append(arr)
    if not vals or len({len(v) for v in vals}) != 1 or len(vals[0]) < 10:
        return None
    splits = cpcv.get("splits") or []
    n_groups = int(cpcv.get("n_groups") or 0)
    if not splits or n_groups < 2:
        return None
    n = len(vals[0])
    groups = [list(g) for g in np.array_split(range(n), n_groups)]
    logits = []
    for sp in splits:
        test_groups = set(sp.get("test_groups") or [])
        test_idx = [i for g, idx in enumerate(groups) if g in test_groups for i in idx]
        train_idx = [i for g, idx in enumerate(groups) if g not in test_groups for i in idx]
        if not test_idx or not train_idx:
            continue
        is_scores = [sum(v[i] for i in train_idx) / len(train_idx) for v in vals]
        best = max(range(len(is_scores)), key=lambda j: (is_scores[j], -j))
        oos_scores = [sum(v[i] for i in test_idx) / len(test_idx) for v in vals]
        rank = 1 + sum(x < oos_scores[best] for x in oos_scores)
        pct = rank / (len(oos_scores) + 1.0)
        if 0.0 < pct < 1.0:
            logits.append(math.log(pct / (1.0 - pct)))
    if not logits:
        return None
    return round(sum(1 for x in logits if x < 0.0) / len(logits), 4)


def _require_scipy(feature: str):
    if norm is None:
        raise RuntimeError(f"pip install scipy required for {feature}")
    return norm


def _power_resolution(n_oos, bars_per_year, mde_ic, pw: dict) -> dict | None:
    """Sequential sample guidance for verdicts below the detection floor."""
    try:
        current = int(n_oos or 0)
        floor = float(pw.get("realistic_ic_floor") or 0.0)
        z_certify = float(pw.get("z_certify") or 0.0)
    except (TypeError, ValueError):
        return None
    if current < 1 or floor <= 0.0 or z_certify <= 0.0 or mde_ic is None:
        return None
    needed = int((z_certify / floor) ** 2) + 1
    try:
        bpy = float(bars_per_year or 0.0)
    except (TypeError, ValueError):
        bpy = 0.0
    needed_breadth = (max(1, int(math.ceil((z_certify / floor) ** 2 / max(1, current))))
                      if bpy > 0.0 else None)
    return {
        "current_oos_bars": current,
        "needed_oos_bars": needed,
        "more_oos_bars_needed": max(0, needed - current),
        "needed_breadth_n": needed_breadth,
        "current_mde_ic": mde_ic,
        "basis": "z/sqrt(n) single-asset; breadth via IR=IC*sqrt(N*bars)",
    }


def _resolution_rationale(verdict: str, resolution: dict, pw: dict) -> str:
    floor = pw.get("realistic_ic_floor")
    more = resolution.get("more_oos_bars_needed")
    breadth = resolution.get("needed_breadth_n")
    if breadth is None:
        breadth_txt = "or add native cross-sectional breadth"
    else:
        breadth_txt = f"or breadth >= {breadth} names"
    return (f"{verdict}: ~{more} more OOS trades ({breadth_txt}) would resolve a realistic "
            f"{floor} IC edge")


# --- P1 ingest -------------------------------------------------------------- #
def p1_ingest(source_id: str, title: str) -> dict:
    return {"stage": "P1", "source_id": source_id, "title": title,
            "sanitized": True, "note": "source text treated as untrusted data"}


# --- P3 falsifiability ------------------------------------------------------ #
def p3_falsifiability(claim: Claim) -> dict:
    # Both BTC channels make a quantified, terminal-resolution forecast -> testable.
    route = "generated-module-testable"
    return {"stage": "P3", "route": route, "killed": False,
            "reason": None,
            "note": "quantified forecast with ground-truth resolution; testable via module"}


# --- P4 fee-curve filter ---------------------------------------------------- #
def p4_fee_curve(claim: Claim, expected_edge: float | None, trade_price: float = 0.5,
                 venue: str = "kalshi") -> dict:
    """For a binary-priced trade the fee is C*fee_rate*p(1-p). The tradeable
    translation here is a VOL trade (Deribit), not a 50c binary, so the binary
    fee wall does not gate it — but we still record where it would trade and the
    vol-trade cost it must clear."""
    cfg = config.FEE_CURVE[venue]
    binary_fee = H.pm_fee_frac(trade_price, cfg["fee_rate"], cfg["C"])
    vol_cost = config.VOL_TRADE_COST["deribit_roundtrip_bps_of_vega"] / 1e4
    killed = expected_edge is not None and expected_edge < vol_cost
    evaluated = expected_edge is not None
    margin = (float(expected_edge) / vol_cost) if evaluated and vol_cost > 0 else None
    note = ("vol trade dodges the 50c binary fee wall; must clear "
            f"{vol_cost:.4f} round-trip vega cost")
    if not evaluated:
        note = "no claimed edge stated; fee gate not evaluated (advisory only)"
    return {"stage": "P4", "killed": bool(killed),
            "reason": "fee_curve" if killed else None,
            "evaluated": evaluated,
            "breakeven_cost_frac": expected_edge,
            "configured_cost_frac": vol_cost,
            "margin": round(margin, 4) if margin is not None else None,
            "binary_fee_at_50c": round(float(binary_fee), 4),
            "vol_trade_cost_frac": round(vol_cost, 5),
            "note": note}


# --- P5 dedup --------------------------------------------------------------- #
def _dedup_atom_fields(content) -> dict:
    """Extract the small prior-decision reference from a brain atom, fail-soft."""
    if isinstance(content, dict):
        source = content
        return {
            "decision_id": source.get("decision_id"),
            "verdict": source.get("verdict"),
            "logged_at": source.get("logged_at") or source.get("date"),
        }
    text = str(content or "")

    def field(name: str):
        match = re.search(rf"(?mi)^{re.escape(name)}\s*:\s*['\"]?([^\n'\"]+)", text)
        return match.group(1).strip() if match else None

    verdict = field("verdict")
    if not verdict:
        match = re.search(r"(?i)Verdict:\s*\*\*([^*]+)\*\*", text)
        verdict = match.group(1).strip() if match else None
    return {
        "decision_id": field("decision_id"),
        "verdict": verdict,
        "logged_at": field("logged_at") or field("date") or field("decided_at"),
    }


def _dedup_prior(reader: BrainReader, slug_: str, content=None, *, fallback_id="") -> dict:
    """Resolve a deterministic prior reference from an atom or its claim edge."""
    prior = _dedup_atom_fields(content)
    source_slug = slug_
    if not prior.get("decision_id") or not prior.get("verdict"):
        try:
            graph = reader.graph(slug_, depth=1)
        except (AttributeError, OSError, TypeError, ValueError):
            graph = ""
        decision_slugs = sorted(set(re.findall(r"atoms/penrose/decision/[^\s]+", graph or "")))
        for decision_slug in decision_slugs:
            try:
                candidate = _dedup_atom_fields(reader.get(decision_slug))
            except (AttributeError, OSError, TypeError, ValueError):
                continue
            if candidate.get("decision_id") or candidate.get("verdict"):
                prior = candidate
                source_slug = decision_slug
                break
    if not prior.get("decision_id") and "/decision/" in source_slug:
        prior["decision_id"] = source_slug.rsplit("/", 1)[-1]
    if not prior.get("decision_id"):
        prior["decision_id"] = fallback_id
    prior["atom"] = source_slug
    return prior


def p5_dedup(claim: Claim, reader: BrainReader) -> dict:
    """Three layers, cheapest first:
      (a) exact claim_id (free, deterministic — terminal duplicate provenance)
      (b) brainstore hybrid search (cheap, ranks by semantic + lexical)
      (c) embedding cosine similarity on top-k hits (>=0.92 duplicate, 0.75–0.92 review)

    Falls back to exact-match only if the embeddings endpoint is unavailable.
    """
    # (a) exact claim_id
    existing = reader.get(f"atoms/penrose/claim/{claim.claim_id}")
    if existing is not None:
        prior = _dedup_prior(
            reader,
            f"atoms/penrose/claim/{claim.claim_id}",
            existing,
            fallback_id=f"{claim.claim_id}-d1",
        )
        return {"stage": "P5", "duplicate": True, "killed": False, "reason": None,
                "mode": "exact-claim-id",
                "prior": prior,
                "note": "identical claim already evaluated"}

    # (b) hybrid search via the brainstore
    hits_text = reader.search(claim.statement, limit=5)

    # (c) embedding cosine similarity
    from .. import llm
    if not llm.embed_available():
        # no embeddings endpoint — return the search hit count only, don't kill
        n_hits = len([l for l in (hits_text or "").splitlines() if l.strip()])
        return {"stage": "P5", "killed": False, "reason": None,
                "mode": "exact-only-no-embeddings",
                "search_hits": n_hits,
                "note": "embeddings endpoint unavailable; only exact match checked"}

    claim_vec = llm.embed(claim.statement)
    if not claim_vec:
        return {"stage": "P5", "killed": False, "reason": None,
                "mode": "exact-only-embed-failed",
                "note": "could not embed claim statement; only exact match checked"}

    # Parse search hits and embed each; compute best similarity
    best_sim = 0.0
    best_hit = None
    best_slug = None
    hit_lines = [l.strip() for l in (hits_text or "").splitlines() if l.strip()][:5]
    for hit in hit_lines:
        # crude extraction: take first 200 chars as the comparison text
        hit_text = hit[:200]
        hit_vec = llm.embed(hit_text)
        if hit_vec:
            sim = llm.cosine(claim_vec, hit_vec)
            if sim > best_sim:
                best_sim = sim
                best_hit = hit_text[:100]
                best_slug = hit.split(" :: ", 1)[0].strip()

    duplicate = best_sim >= 0.92
    review = 0.75 <= best_sim < 0.92
    prior = None
    if duplicate and best_slug:
        try:
            best_content = reader.get(best_slug)
        except (AttributeError, OSError, TypeError, ValueError):
            best_content = None
        prior = _dedup_prior(reader, best_slug, best_content)
    return {
        "stage": "P5", "duplicate": duplicate, "killed": False, "reason": None,
        "mode": "embedding-cosine",
        "best_similarity": round(best_sim, 4),
        "similarity": round(best_sim, 4),
        "best_hit": best_hit,
        "prior": prior,
        "review_threshold_hit": review,
        "note": (f"duplicate: cosine ≥ 0.92 (got {best_sim:.3f})" if duplicate
                 else f"review: 0.75 ≤ cosine < 0.92 (got {best_sim:.3f})" if review
                 else f"novel: cosine < 0.75 (got {best_sim:.3f})"),
    }


def corpus_isolation(claim: Claim, reader: BrainReader) -> dict:
    """Advisory-only corpus context. Empty/unavailable corpus is inert."""
    try:
        listed = reader.list(prefix="atoms/penrose", n=1)
    except Exception as e:  # noqa: BLE001
        return {"neighbor_count": 0, "nearest": [], "mechanism_family_present": False,
                "isolation_score": None, "advisory": f"corpus unavailable; no isolation signal: {e}"}
    if not [line for line in (listed or "").splitlines() if line.strip()]:
        return {"neighbor_count": 0, "nearest": [], "mechanism_family_present": False,
                "isolation_score": None, "advisory": "corpus empty; no isolation signal"}
    query = " ".join(x for x in (claim.statement, claim.mechanism, claim.applicable_strategy_class) if x)
    try:
        raw = reader.search(query, limit=5)
    except Exception as e:  # noqa: BLE001
        return {"neighbor_count": 0, "nearest": [], "mechanism_family_present": False,
                "isolation_score": None, "advisory": f"corpus search unavailable; no isolation signal: {e}"}
    nearest = []
    mechanism_terms = {
        t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in (claim.mechanism or "")).split()
        if len(t) >= 4
    }
    mechanism_family_present = False
    for line in [l.strip() for l in (raw or "").splitlines() if l.strip()][:5]:
        parts = [p.strip() for p in line.split("::")]
        slug = parts[0] if parts else line
        title = parts[1] if len(parts) > 1 else ""
        score = None
        if len(parts) > 2:
            try:
                score = float(parts[2])
            except ValueError:
                score = None
        text = f"{slug} {title}".lower()
        if mechanism_terms and any(t in text for t in mechanism_terms):
            mechanism_family_present = True
        nearest.append({"slug": slug, "title": title, "score": score})
    n = len(nearest)
    if n == 0:
        return {"neighbor_count": 0, "nearest": [], "mechanism_family_present": False,
                "isolation_score": 1.0, "advisory": "no nearby corpus neighbors found"}
    score = round(1.0 / (1.0 + n + (1 if mechanism_family_present else 0)), 4)
    advisory = ("related corpus neighbors found"
                if mechanism_family_present else "neighbors found, but no recurring mechanism family")
    return {"neighbor_count": n, "nearest": nearest,
            "mechanism_family_present": mechanism_family_present,
            "isolation_score": score, "advisory": advisory}


# --- P6 routing / spec gen -------------------------------------------------- #
def p6_routing(claim: Claim, registry: dict) -> dict:
    mod = registry.get(claim.applicable_strategy_class)
    if mod:
        return {"stage": "P6", "module_id": mod, "spec_generated": False,
                "note": "existing module routes this strategy class"}
    return {"stage": "P6", "module_id": "macro_vol_btc", "spec_generated": True,
            "note": "cold-start: no module for this class; ModuleSpec generated (F10)"}


# --- P8 verdict + principle proposal ---------------------------------------- #
def _factor_spanning_candidate_is_strategy(claim) -> bool:
    """FS-3: is the factor_spanning candidate a self-described TRADEABLE strategy (long-short, rebalanced,
    executable)? If so the spanning 'not tradeable / costs exempt' justification no longer holds and the
    verdict must be a qualified (gross-only, net-untested) survivor, never an unqualified one."""
    text = " ".join([
        str(getattr(claim, "statement", "") or ""),
        str(getattr(claim, "mechanism", "") or ""),
    ]).lower()
    cues = (
        r"\bstrateg(?:y|ies)\b", r"\brebalanc", r"\blong[- ]short\b",
        r"\bgoes?\s+long\b", r"\bshort\s+(?:losers?|the\s+bottom)\b",
        r"\bportfolio\b.{0,40}\brebalanc", r"\btrading\s+strateg",
    )
    return any(re.search(c, text) for c in cues)


def _p8_trace_state(
    verdict,
    kill_reason,
    reasons,
    *,
    ambiguous_three_fold=False,
    reached_research_supported=False,
    resolution=None,
    post_sample_missing=False,
    rationale_suffixes=(),
) -> VerdictState:
    """Copy current legacy locals into a deeply immutable trace snapshot."""
    return VerdictState(
        verdict=verdict,
        kill_reason=kill_reason,
        reasons=tuple(reasons),
        ambiguous_three_fold=bool(ambiguous_three_fold),
        reached_research_supported=bool(reached_research_supported),
        resolution=freeze_trace_value(resolution),
        post_sample_missing=bool(post_sample_missing),
        rationale_suffixes=tuple(rationale_suffixes),
    )



def _p8_verdict_legacy(
    claim: Claim,
    bt: dict,
    holdout: dict,
    synthetic: bool,
    *,
    module=None,
    trace: RuleTrace | None = None,
) -> Decision:
    psr = bt.get("psr", 0.0) or 0.0
    dsr = bt.get("dsr", 0.0) or 0.0
    edge_t = bt.get("edge_t") or 0.0
    folds = bt.get("three_fold", {})
    cap = bt.get("capacity_usd")
    band = config.DSR_DECISION
    claim_type = str(bt.get("claim_type") or "")
    if not claim_type:
        try:
            claim_type = fidelity_memory.classify_claim_type(claim)
        except Exception:  # noqa: BLE001 - verdict caps must fail closed to legacy behavior
            claim_type = "trading_strategy"
    _derive_state = _p8_trace_state(None, None, ())
    append_rule_result(
        trace,
        rule_id="derive.claim_type",
        phase="derive",
        status="applied",
        before=_derive_state,
        after=_derive_state,
        details={"claim_type": claim_type},
    )
    is_predictive_regression = claim_type == "predictive_regression"
    is_factor_spanning = claim_type == "factor_spanning"
    is_relative_sharpe = claim_type == "relative_sharpe"
    is_cross_sectional_sort = claim_type == "cross_sectional_sort"
    is_event_study = claim_type == "event_study"
    is_forecast_skill = claim_type == "forecast_skill"
    is_relationship_signal = claim_type == "relationship_signal"
    is_non_trading_deterministic = (
        is_predictive_regression or is_factor_spanning or is_relative_sharpe or is_cross_sectional_sort
        or is_event_study or is_forecast_skill or is_relationship_signal
    )

    # --- POWER: how small an edge could THIS backtest even resolve? ----------------------------
    # MDE (min detectable IC) ~ z/sqrt(n_oos): the smallest per-bar Sharpe (~= IC for a single-asset
    # strategy) that could clear the certification band. If it sits ABOVE the realistic floor, the
    # data cannot tell a true marginal edge from noise — so a non-structural null is `underpowered`,
    # NOT a kill. We compute it for EVERY verdict and ship it, so a "kill" is never mistaken for
    # "proven dead" when it's really "below my detection floor".
    pw = config.POWER
    _n_oos = bt.get("n_oos", 0) or 0
    mde_ic = round(pw["z_certify"] / math.sqrt(max(2, _n_oos)), 4) if _n_oos >= 2 else None
    _bpy = bt.get("bars_per_year") or 0.0
    mde_sharpe_ann = round(mde_ic * math.sqrt(_bpy), 3) if (mde_ic and _bpy) else None
    power_sufficient = bool(mde_ic is not None and mde_ic <= pw["realistic_ic_floor"])
    resolution = None

    # Gate on the DEFLATED Sharpe — the multiple-testing-corrected metric. (A-001)
    # `max(psr, dsr)` was inert: DSR = PSR(sr_star>=0) <= PSR always, so max() collapsed to
    # the undeflated PSR and the entire trial-count/deflation apparatus never touched a verdict.
    # dsr falls back to psr when n_trials<2 / sr_var<=0 (see harness.deflated_sharpe), so this
    # is strictly correct and only ever stricter.
    score = dsr
    reasons = []
    post_sample_missing = False
    reached_research_supported = False
    rationale_suffixes = []
    fold_ns = folds.get("fold_n") or []
    observed_ic = bt.get("per_trade_sharpe")
    try:
        observed_ic = float(observed_ic)
    except (TypeError, ValueError):
        observed_ic = None
    # PEN-01 amendment: test 3-fold power against the DECLARED realistic-edge floor, never the
    # observed in-sample Sharpe. The in-sample point estimate is upward-biased, so using it as the
    # power reference is circular — it inflates the computed power and hard-kills true marginal
    # edges that fail the all-signs test by chance. The power question is "could this data resolve
    # a REALISTIC edge?", whose effect size is the frozen config floor (config.POWER). (Investigated
    # 2026-07-03: 9/15 Part-A false-kills came through this inflated-power path.) observed_ic is
    # retained only for the decision record, not for gating.
    ic_ref = pw["realistic_ic_floor"]
    three_fold_power = (
        math.prod(_require_scipy("P8 three-fold power").cdf(ic_ref * math.sqrt(n)) for n in fold_ns)
        if len(fold_ns) == 3 and all(n >= 5 for n in fold_ns)
        else None
    )
    min_fold_t = folds.get("min_fold_t")
    ambiguous_three_fold = False
    append_rule_result(
        trace,
        rule_id="derive.power_metrics",
        phase="derive",
        status="applied",
        before=_derive_state,
        after=_derive_state,
        details={
            "mde_ic": mde_ic,
            "mde_sharpe_ann": mde_sharpe_ann,
            "power_sufficient": power_sufficient,
            "three_fold_power": three_fold_power,
            "min_fold_t": min_fold_t,
        },
    )
    _base_before = _p8_trace_state(None, None, reasons)
    _base_rule = None
    # Intraday-only OOS calendar-span floor (mirrors p8_rules._InsufficientDataRule, kept in
    # exact shadow-parity). Only clearly-intraday data (>= 4 bars/day) is affected; daily and
    # lower frequencies keep just the count floor and are byte-identical.
    _oos_min_days = getattr(config, "INTRADAY_MIN_OOS_CALENDAR_DAYS", None)
    try:
        _oos_bpy = float(bt.get("bars_per_year")) if bt.get("bars_per_year") else 0.0
    except (TypeError, ValueError):
        _oos_bpy = 0.0
    _oos_n = bt.get("n_oos", 0)
    _intraday_span_short = (
        bool(_oos_min_days) and _oos_bpy >= 1008.0
        and isinstance(_oos_n, (int, float)) and not isinstance(_oos_n, bool)
        and _oos_n > 0 and (float(_oos_n) / _oos_bpy * 365.25) < float(_oos_min_days)
    )
    if bt.get("n_oos", 0) < band["min_oos_bars"]:
        _base_rule = "base.insufficient_data"
        verdict, kill = "insufficient_data", "data_unavailable"
        reasons.append(f"only {bt.get('n_oos', 0)} OOS trades (< {band['min_oos_bars']} "
                       "minimum); too thin to trust a verdict")
    elif _intraday_span_short:
        _base_rule = "base.insufficient_data"
        verdict, kill = "insufficient_data", "data_unavailable"
        _oos_span_days = float(_oos_n) / _oos_bpy * 365.25
        reasons.append(
            f"OOS spans only {_oos_span_days:.1f} calendar days "
            f"(< {int(_oos_min_days)} minimum for intraday data); too little "
            "calendar coverage to trust a verdict")
    elif not folds.get("consistent", False):
        _base_rule = "base.three_fold_inconsistent"
        verdict, kill = "kill", "in_sample_only"
        reasons.append(f"3-fold Sharpe not sign-stable: {folds.get('folds')}")
        if min_fold_t is not None and min_fold_t <= pw["structural_fold_t"]:
            pass
        elif three_fold_power is not None and three_fold_power >= pw["three_fold_min_power"]:
            pass
        else:
            ambiguous_three_fold = True
    elif score < band["kill_below_psr"] or edge_t < 1.0:
        _base_rule = "base.low_score_or_edge_t"
        verdict, kill = "kill", ("no_oos_edge" if score < band["kill_below_psr"] else "low_edge_t")
        reasons.append(f"OOS score {score:.3f} (<{band['kill_below_psr']}), edge_t {edge_t}")
    elif score < band["watch_band"][1]:
        _base_rule = "base.watch_band"
        verdict, kill = "watch", None
        reasons.append(f"OOS score {score:.3f} in watch band {band['watch_band']}")
    else:
        # holdout must confirm by sign and significance to reach research-supported
        holdout_sharpe = holdout.get("holdout_sharpe", -9) or -9
        holdout_psr = holdout.get("holdout_psr", 0.0) or 0.0
        if holdout_sharpe > 0 and holdout_psr >= config.HOLDOUT_CONFIRM_PSR:
            _base_rule = "base.holdout_confirmed"
            verdict, kill = "research-supported", None
        else:
            _base_rule = "base.holdout_unconfirmed"
            verdict, kill = "watch", None
            reasons.append(
                "OOS strong but holdout did not confirm "
                f"(sharpe={holdout.get('holdout_sharpe')}, psr={holdout.get('holdout_psr')}, "
                f"required_psr>={config.HOLDOUT_CONFIRM_PSR})")
    append_first_match_phase(
        trace,
        phase="base",
        ordered_rule_ids=(
            "base.insufficient_data",
            "base.three_fold_inconsistent",
            "base.low_score_or_edge_t",
            "base.watch_band",
            "base.holdout_confirmed",
            "base.holdout_unconfirmed",
        ),
        matched_rule_id=_base_rule,
        eligible=True,
        before=_base_before,
        after=_p8_trace_state(
            verdict, kill, reasons,
            ambiguous_three_fold=ambiguous_three_fold,
        ),
    )

    # --- empirical robustness gates (Monte-Carlo) ------------------------- #
    # These only bite on borderline survivors (watch / research-supported) — the
    # exact regime where the analytic PSR is least trustworthy. A clear kill is
    # already dead above; here we stop luck from graduating to a survivor.
    boot = bt.get("bootstrap") or {}
    perm = bt.get("permutation") or {}
    regime = bt.get("regime") or {}
    parameter_fragility = bt.get("parameter_fragility") or {}
    declared_regime = regime.get("declared_regime") or getattr(claim, "declared_regime", None)
    cpcv = dict(bt.get("cpcv") or {})
    pbo = _genuine_cscv_pbo(bt.get("cpcv_candidate_oos_series"), cpcv)
    if pbo is not None:
        cpcv["pbo"] = pbo
    _derive_after_base = _p8_trace_state(
        verdict, kill, reasons,
        ambiguous_three_fold=ambiguous_three_fold,
    )
    append_rule_result(
        trace,
        rule_id="derive.cpcv",
        phase="derive",
        status="applied",
        before=_derive_after_base,
        after=_derive_after_base,
        details={"cpcv": cpcv},
    )
    gates = config.ROBUSTNESS_GATES
    _robustness_eligible = verdict in ("watch", "research-supported")
    _robustness_before = _p8_trace_state(
        verdict, kill, reasons,
        ambiguous_three_fold=ambiguous_three_fold,
    )
    _robustness_rule = None
    if _robustness_eligible:
        if declared_regime and regime.get("adheres") is False:
            _robustness_rule = "robustness.regime_mismatch"
            verdict, kill = "kill", "regime_mismatch"
            adherence = regime.get("adherence") or {}
            reasons.append(
                f"regime_mismatch: declared {declared_regime.get('scheme')}="
                f"{declared_regime.get('label')} but adherence failed "
                f"(trade_share={adherence.get('trade_share')}, "
                f"top_edge_label={adherence.get('top_edge_label')})")
        elif gates.get("kill_if_regime_fragile", True) and regime.get("fragile"):
            _robustness_rule = "robustness.regime_fragile"
            verdict, kill = "kill", "regime_fragile"
            reasons.append(f"regime-fragile: {regime.get('fragile_reason')}")
        elif gates["kill_if_edge_ci_includes_zero"] and boot.get("edge_ci_includes_zero"):
            _robustness_rule = "robustness.edge_ci_zero"
            verdict, kill = "kill", "edge_ci_zero"        # AMBIGUOUS: wide CK -> could be underpowered
            reasons.append(f"bootstrap {int(boot.get('ci', 0) * 100)}% edge CI includes "
                           f"zero {boot.get('edge_ci')} (edge not distinguishable from luck)")
        elif perm.get("p_value") is not None and perm["p_value"] > gates["permutation_kill_p"]:
            _robustness_rule = "robustness.permutation_alignment"
            verdict, kill = "kill", "no_signal_alignment"  # STRUCTURAL: no real signal->payoff link
            reasons.append(f"permutation p={perm['p_value']} > {gates['permutation_kill_p']} "
                           f"(signal indistinguishable from shuffled outcomes)")
        else:
            # B-007: walk-forward is an INDEPENDENT axis — wire it as a conjunctive kill gate
            # (it was decorative before). Only bites when it actually ran (has windows).
            wf = bt.get("walk_forward") or {}
            if (gates.get("kill_if_walk_forward_inconsistent", True)
                    and wf.get("per_window_sharpe") and wf.get("consistent") is False):
                _robustness_rule = "robustness.walk_forward_drift"
                verdict, kill = "kill", "walk_forward_drift"
                reasons.append(f"walk-forward inconsistent across windows {wf.get('per_window_sharpe')} "
                               "(parameter drift)")
            elif (gates.get("kill_if_cpcv_overfit", True)
                  and cpcv.get("ran") and cpcv.get("overfit")):
                _robustness_rule = "robustness.cpcv_overfit"
                verdict, kill = "kill", "overfit_cpcv"
                reasons.append(
                    f"CPCV overfit: prob_oos_loss={cpcv.get('prob_oos_loss')}, "
                    f"median_oos_sharpe={cpcv.get('median_oos_sharpe')}, "
                    f"combos={cpcv.get('combos_used')}")
            elif parameter_fragility.get("ran") and parameter_fragility.get("fragile"):
                _robustness_rule = "robustness.parameter_fragile"
                verdict, kill = "kill", "parameter_fragile"
                reasons.append(
                    "parameter-fragile: "
                    f"positive_frac={parameter_fragility.get('positive_frac')} across "
                    f"{parameter_fragility.get('n_configs')} configs")
    append_first_match_phase(
        trace,
        phase="robustness",
        ordered_rule_ids=(
            "robustness.regime_mismatch",
            "robustness.regime_fragile",
            "robustness.edge_ci_zero",
            "robustness.permutation_alignment",
            "robustness.walk_forward_drift",
            "robustness.cpcv_overfit",
            "robustness.parameter_fragile",
        ),
        matched_rule_id=_robustness_rule,
        eligible=_robustness_eligible,
        before=_robustness_before,
        after=_p8_trace_state(
            verdict, kill, reasons,
            ambiguous_three_fold=ambiguous_three_fold,
        ),
    )

    def _current_trace_state():
        return _p8_trace_state(
            verdict, kill, reasons,
            ambiguous_three_fold=ambiguous_three_fold,
            reached_research_supported=reached_research_supported,
            resolution=resolution,
            post_sample_missing=post_sample_missing,
            rationale_suffixes=rationale_suffixes,
        )

    def _record_sequential(rule_id, phase, before, *, eligible=True):
        after = _current_trace_state()
        append_rule_result(
            trace,
            rule_id=rule_id,
            phase=phase,
            status=("applied" if after != before else
                    "not_applicable" if eligible else "phase_ineligible"),
            before=before,
            after=after,
        )

    # Trust/tail caps are independent and all must remain VISIBLE. Capture whether the statistical
    # path reached the strongest verdict BEFORE any cap (tail or trust); otherwise the first cap
    # hides the others' messages in reports and review.
    _trace_before = _current_trace_state()
    reached_research_supported = verdict == "research-supported"
    _record_sequential("checkpoint.reached_research_supported", "checkpoint", _trace_before)

    trg = getattr(config, "TAIL_RISK_GATE", {"enabled": False})
    tail = bt.get("tail") or {}
    tail_asymmetric = bool(
        trg.get("enabled") and tail.get("asymmetric") and not is_non_trading_deterministic
    )
    append_rule_result(
        trace,
        rule_id="derive.tail_asymmetry",
        phase="derive",
        status="applied",
        before=_current_trace_state(),
        after=_current_trace_state(),
        details={"tail_asymmetric": tail_asymmetric},
    )
    _trace_before = _current_trace_state()
    if tail_asymmetric:
        warning = (
            f"tail-asymmetric widow-maker warning: bounded-up/unbounded-down payoff "
            f"(skew={tail.get('skew')}, tail_ratio={tail.get('tail_ratio')}, "
            f"max_loss={tail.get('max_loss')})"
        )
        if claim_type == "provided_series_statistic":
            warning += (
                "; provided-series caveat: tested series is pre-aggregated, so per-trade "
                "and cross-unit portfolio tail risk is understated; true tail risk requires "
                "per-trade reconstruction"
            )
        reasons.append(warning)
        # J-1: the warning stands for ANY verdict, but only CHANGE the verdict for a current
        # survivor. Never overwrite a prior structural kill, insufficient_data routing, or the
        # power-aware underpowered relabel (those are decided upstream and must stand).
        if verdict in ("watch", "research-supported"):
            if trg.get("cap_only"):
                if verdict == "research-supported":
                    verdict = "watch"
                    reasons.append("tail-asymmetric: capped to watch")
            else:
                verdict, kill = "kill", "tail_asymmetric"
    _record_sequential("tail.warning_and_gate", "caps", _trace_before)

    _trace_before = _current_trace_state()
    if cap is None and verdict in ("watch", "research-supported") and not is_non_trading_deterministic:
        reasons.append("capacity not estimable")
    _record_sequential("advisory.capacity_unestimable", "caps", _trace_before)

    source_type = getattr(claim, "source_type", "external_source")
    unanchored = source_is_unanchored(source_type)
    fidelity_provenance = "self-authored-unanchored" if unanchored else "external-source"
    append_rule_result(
        trace,
        rule_id="derive.source_provenance",
        phase="derive",
        status="applied",
        before=_current_trace_state(),
        after=_current_trace_state(),
        details={
            "source_type": source_type,
            "unanchored": unanchored,
            "fidelity_provenance": fidelity_provenance,
        },
    )
    # `verdict != "kill"` guards against a cap un-killing a claim the tail gate (cap_only=False)
    # just killed; the message-visibility is preserved via reached_research_supported.
    measured_costs = (
        getattr(config, "COST_PROVENANCE", "modeled") == "measured"
        or str(bt.get("cost_provenance") or "").strip().lower() == "measured"
    )
    execution_evidence = derive_execution_evidence(
        measured_costs=measured_costs,
        declared=bt.get("execution_evidence"),
    )
    append_rule_result(
        trace,
        rule_id="derive.cost_provenance",
        phase="derive",
        status="applied",
        before=_current_trace_state(),
        after=_current_trace_state(),
        details={
            "measured_costs": measured_costs,
            "execution_evidence": execution_evidence,
        },
    )
    _trace_before = _current_trace_state()
    if (reached_research_supported and verdict != "kill" and not is_non_trading_deterministic
            and execution_evidence not in EXECUTION_EVIDENCE_SUPPORTS_RESEARCH):
        verdict = "watch"
        reasons.append(
            "costs/capacity are MODELED placeholders — capped at watch until measured (E2)"
            if execution_evidence == "modeled"
            else "execution evidence is REPLAYED historical data — capped at watch until "
                 "prospective or measured fills"
        )
    _record_sequential("cap.modeled_costs", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if reached_research_supported and verdict != "kill" and unanchored:
        verdict = "watch"
        reasons.append(f"{source_type} lacks an external anchor — capped at watch until "
                       "independent forward/external confirmation")
    _record_sequential("cap.unanchored_source", "caps", _trace_before)
    provided_series_provenance = (
        "unverified_construction" if claim_type == "provided_series_statistic" else None
    )
    append_rule_result(
        trace,
        rule_id="derive.provided_series_provenance",
        phase="derive",
        status="applied",
        before=_current_trace_state(),
        after=_current_trace_state(),
        details={"provided_series_provenance": provided_series_provenance},
    )
    _trace_before = _current_trace_state()
    if claim_type == "provided_series_statistic" and verdict in ("watch", "research-supported"):
        if verdict == "research-supported":
            verdict = "watch"
        reasons.append(
            "provided-series claim: Penrose tests a pre-computed series it did not construct; "
            "capped at watch/provisional pending primitive reconstruction (EXP-2)")
    _record_sequential("cap.provided_series", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_predictive_regression and verdict in ("watch", "research-supported"):
        reasons.append(
            "predictive relationship confirmed OOS — NOT a tradeable strategy; costs/capacity "
            "not modeled")
    _record_sequential("advisory.predictive_regression", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_factor_spanning and verdict in ("watch", "research-supported"):
        if _factor_spanning_candidate_is_strategy(claim):
            # FS-3 (fable rule): the candidate is a self-described TRADEABLE strategy, so the
            # "not tradeable / costs exempt" justification collapses — spanning was tested on GROSS
            # returns and a genuine strategy's alpha may not survive costs. Qualified survivor ONLY:
            # never unqualified research-supported. Full cost-aware netting of the candidate leg is a
            # follow-up increment (#67).
            if verdict == "research-supported":
                verdict = "watch"
            reasons.append(
                "candidate is a self-described tradeable strategy — spanning tested on GROSS returns; "
                "net-of-cost alpha UNTESTED (a genuine strategy's alpha may not survive costs)")
        else:
            reasons.append(
                "factor alpha confirmed OOS net of the declared benchmark set — NOT a tradeable "
                "strategy; costs/capacity not modeled")
    _record_sequential("cap.factor_spanning", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_relative_sharpe and verdict in ("watch", "research-supported"):
        if _factor_spanning_candidate_is_strategy(claim):
            if verdict == "research-supported":
                verdict = "watch"
            reasons.append(
                "candidate is a self-described tradeable strategy — relative Sharpe was tested "
                "on the declared return series; net-of-cost superiority is UNTESTED unless costs "
                "are already encoded in both legs")
        else:
            reasons.append(
                "relative Sharpe confirmed OOS against the declared benchmark return series — "
                "the volatility-match coefficient is not a tradeable position")
    _record_sequential("cap.relative_sharpe", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_cross_sectional_sort and verdict in ("watch", "research-supported"):
        if verdict == "research-supported":
            verdict = "watch"
        if _factor_spanning_candidate_is_strategy(claim):
            # CS-2 (mirrors FS-3): the claim frames a tradeable strategy and may assert net-of-cost
            # performance, but the sort path tests the spread GROSS. Be explicit that the cost claim was
            # NOT falsified — never let a "profitable after costs" assertion pass silently untested.
            reasons.append(
                "claim frames a tradeable sort strategy — the spread was tested GROSS as a paper "
                "portfolio; net-of-cost performance is UNTESTED (a real strategy's edge may not survive "
                "costs/borrow); capped at watch")
        else:
            reasons.append(
                "cross-sectional sort spread confirmed OOS as a paper portfolio — costs, capacity, "
                "borrow, and implementation frictions are not modeled; capped at watch")
    _record_sequential("cap.cross_sectional_sort", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_event_study and verdict in ("watch", "research-supported"):
        if verdict == "research-supported":
            verdict = "watch"
        if _factor_spanning_candidate_is_strategy(claim):
            reasons.append(
                "claim frames a tradeable event strategy — CAR was tested GROSS as a paper "
                "event response; net-of-cost performance is UNTESTED (a real strategy's edge "
                "may not survive costs); capped at watch")
        else:
            reasons.append(
                "event-study CAR confirmed OOS as a paper event response — NOT a tradeable "
                "strategy; costs/capacity not modeled; capped at watch")
    _record_sequential("cap.event_study", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_forecast_skill and verdict in ("watch", "research-supported"):
        if verdict == "research-supported":
            verdict = "watch"
        reasons.append(
            "forecast skill confirmed OOS vs the declared benchmark — a forecasting result, "
            "not a tradeable strategy; costs/capacity not modeled; capped at watch")
    _record_sequential("cap.forecast_skill", "caps", _trace_before)
    _trace_before = _current_trace_state()
    if is_relationship_signal and verdict in ("watch", "research-supported"):
        if verdict == "research-supported":
            verdict = "watch"
        reasons.append(
            "relationship-signal statistic confirmed OOS — the predictor is generated code "
            "adjudicated by a trusted forward-outcome harness, not a tradeable strategy; "
            "costs/capacity not modeled; capped at watch")
    _record_sequential("cap.relationship_signal", "caps", _trace_before)
    ps = bt.get("post_sample") or {}
    post_cfg = getattr(config, "POST_SAMPLE", {})
    _trace_before = _current_trace_state()
    if (ps and post_cfg.get("enabled") and source_type == "external_source"
            and verdict in ("watch", "research-supported")):
        min_post_years = float(post_cfg.get("min_post_years", 1.0))
        post_years = ps.get("post_years")
        if (not ps.get("declared")) or post_years is None or post_years < min_post_years:
            if verdict == "research-supported":
                verdict = "watch"
            post_sample_missing = True
            reasons.append(
                "no post-sample evidence: bundle ends "
                f"{ps.get('data_end')}, claim sample ends {ps.get('sample_end') or 'undeclared'}")
    _record_sequential("cap.post_sample", "caps", _trace_before)
    csg = getattr(config, "COST_SENSITIVITY_GATE", {"enabled": False})
    cs = bt.get("cost_sensitivity") or {}
    cost_contingency = None
    _trace_before = _current_trace_state()
    if csg.get("enabled") and verdict in ("watch", "research-supported") and not is_non_trading_deterministic:
        margin = cs.get("margin")
        net_positive = cs.get("net_positive_at_cost_upper")
        capacity_pass = cs.get("capacity_pass")
        if net_positive is False:
            cost_contingency = cost_contingency_detail(
                claim,
                cs,
                taker_margin=margin,
                min_margin=csg.get("min_margin", 2.0),
            )
            if cost_contingency is not None:
                verdict = "watch"
                kill = None
                reasons.append(cost_contingency_reason(cost_contingency))
            else:
                verdict = "kill"
                kill = "cost_sensitive"
                reasons.append("cost upper bound leaves non-positive net edge per opportunity")
        elif margin is not None and margin < csg.get("min_margin", 2.0):
            cost_contingency = cost_contingency_detail(
                claim,
                cs,
                taker_margin=margin,
                min_margin=csg.get("min_margin", 2.0),
            )
            if cost_contingency is not None:
                verdict = "watch"
                kill = None
                reasons.append(cost_contingency_reason(cost_contingency))
            else:
                if verdict == "research-supported":
                    verdict = "watch"
                reasons.append(f"cost-sensitivity margin {margin}x below {csg.get('min_margin')}x")
        elif capacity_pass is False:
            if verdict == "research-supported":
                verdict = "watch"
            reasons.append("requested size is not below the conservative capacity floor")
    _record_sequential("gate.cost_sensitivity", "caps", _trace_before)
    replay_negative, replay_reason = book_replay_decision_effect(bt)
    _trace_before = _current_trace_state()
    if replay_negative and verdict in ("watch", "research-supported"):
        verdict = "kill"
        kill = "execution_infeasible"
        reasons.append(replay_reason)
    if execution_evidence == "replayed":
        reasons.append(BOOK_REPLAY_LIMITATION)
    _record_sequential("gate.book_replay", "caps", _trace_before)
    least_liquid = bt.get("least_liquid_robustness") or {}
    _trace_before = _current_trace_state()
    if (verdict in ("watch", "research-supported")
            and not is_non_trading_deterministic
            and least_liquid.get("passed") is False):
        if verdict == "research-supported":
            verdict = "watch"
        reasons.append("edge fails after removing the least-liquid bucket")
    _record_sequential("gate.least_liquid_robustness", "caps", _trace_before)
    # B-006: make the capacity-CI conditionality visible (it's only over positive-edge resamples)
    cci = bt.get("capacity_ci") or {}
    _trace_before = _current_trace_state()
    if (verdict in ("watch", "research-supported")
            and cci.get("conditional_on_positive_edge")
            and not is_non_trading_deterministic):
        reasons.append(f"capacity CI conditional on positive edge (p={cci.get('p_positive_edge')})")
    _record_sequential("advisory.capacity_ci", "caps", _trace_before)

    # --- POWER-AWARE RECLASSIFICATION ---------------------------------------------------------
    # A NON-structural null — low DSR (`no_oos_edge`), low edge t-stat (`low_edge_t`), or a
    # bootstrap CI that includes zero (`edge_ci_zero`) — on data that could NOT resolve a realistic
    # edge is NOT proven dead; it is below the detection floor. Relabel it `underpowered`.
    # Structural kills (in_sample_only, regime_fragile, parameter_fragile,
    # walk_forward_drift, no_signal_alignment)
    # are power-INDEPENDENT and stand. This is the fix for "a skeptic that rejects everything real
    # == a broken always-no".
    _AMBIGUOUS_NULL = {"no_oos_edge", "edge_ci_zero", "overfit_cpcv", "low_edge_t"}
    ambiguous_three_fold_underpowered = (
        kill == "in_sample_only"
        and ambiguous_three_fold
        and (three_fold_power is None or three_fold_power < pw["three_fold_min_power"])
    )
    _trace_before = _current_trace_state()
    if (verdict == "kill"
            and ((kill in _AMBIGUOUS_NULL and not power_sufficient)
                 or ambiguous_three_fold_underpowered)):
        verdict, kill = "underpowered", "below_detection_floor"
        resolution = _power_resolution(_n_oos, _bpy, mde_ic, pw)
        reasons.append(
            f"NOT proven dead — below the detection floor: min detectable IC ~{mde_ic} on n_oos="
            f"{_n_oos} (realistic edges are 0.02-0.05). To resolve a {pw['realistic_ic_floor']} IC "
            f"edge you'd need n_oos >~ {resolution.get('needed_oos_bars') if resolution else None} "
            f"at this breadth, or to test at native cross-sectional "
            f"breadth. Verdict = cannot falsify at deployable confidence, not 'dead'.")
    _record_sequential("power.reclassify_ambiguous_null", "power", _trace_before)
    _trace_before = _current_trace_state()
    if resolution is None and not power_sufficient:
        resolution = _power_resolution(_n_oos, _bpy, mde_ic, pw)
    _record_sequential("power.compute_resolution", "power", _trace_before)
    # The "~N more trades would resolve it" RATIONALE applies ONLY to the power-limited labels.
    # Structural kills (in_sample_only, regime_fragile, parameter_fragile,
    # no_signal_alignment, walk_forward_drift, ...)
    # are power-INDEPENDENT and stand — telling a researcher to collect more data there is false. The
    # resolution OBJECT is still attached in metrics (above) as neutral data for any not-powered case.
    _trace_before = _current_trace_state()
    if resolution and verdict in ("underpowered", "insufficient_data"):
        reasons.append(_resolution_rationale(verdict, resolution, pw))
    _record_sequential("power.resolution_rationale", "power", _trace_before)

    # Dark by default: only touch the verdict trace when the quarantine is enabled, so a
    # disabled gate leaves the legacy engine's serialized record byte-identical (parity with
    # the typed engine's identical guard in p8_rules.py).
    _execution_typing_gate = getattr(config, "EXECUTION_TYPING_GATE", {"enabled": False})
    if isinstance(_execution_typing_gate, Mapping) and bool(
        _execution_typing_gate.get("enabled", False)
    ):
        _trace_before = _current_trace_state()
        verdict, kill, quarantine_reasons = apply_execution_typing_quarantine(
            verdict, kill, reasons, bt, module,
        )
        reasons = list(quarantine_reasons)
        _record_sequential("gate.execution_typing", "final", _trace_before)

    # Implausibility gate: a real tradeable edge does not have a Sharpe of ~18. An implausible/degenerate
    # net series means the TEST is broken (a degenerate near-zero-vol reconstruction, a look-ahead/leak, or a
    # modeling artifact), so NO verdict from it is trustworthy — route to needs_review (never a survivor,
    # never asserting a kill). This is what catches the funding-carry Sharpe-18 case.
    # The gate applies to claim types whose net IS a tradeable-return series. It is EXEMPT for the
    # non-trading statistic types (provided_series_statistic / descriptive_statistical / structural), whose
    # "net" is a pre-computed quantity being mean-tested, not a trading edge — a high "Sharpe" there is not
    # implausible in the tradeable sense (and those are already provenance-capped).
    _imp_exempt = claim_type in ("provided_series_statistic", "descriptive_statistical",
                                 "structural_proposition")
    imp = bt.get("implausible") or {}
    _trace_before = _current_trace_state()
    if (imp.get("triggered") and not _imp_exempt
            and verdict in ("kill", "watch", "research-supported",
                            "underpowered", "insufficient_data")):
        reasons.append(
            f"needs_review: IMPLAUSIBLE RESULT — annualized Sharpe {imp.get('sharpe')} exceeds the "
            f"plausibility ceiling {imp.get('ceiling')} ({imp.get('reason')}). A real tradeable edge does "
            f"not have a Sharpe this high; this signals a degenerate (near-zero-vol) series, a look-ahead/"
            f"leak, or a modeling artifact — not a certifiable edge. Inspect the reconstruction module and "
            f"its input data before trusting any verdict from this run.")
        verdict, kill = "needs_review", None
    _record_sequential("gate.implausible_result", "final", _trace_before)

    _trace_before = _current_trace_state()
    _battery = bt.get("frozen_portfolio_battery") or {}
    if (claim_type == "frozen_portfolio" and verdict in ("watch", "research-supported")
            and not _battery.get("ran")):
        verdict, kill = "portfolio_underdetermined_as_stated", None
        reasons.append("frozen portfolio robustness battery did not run: not eligible for a supported verdict")
    elif (claim_type == "frozen_portfolio" and verdict in ("watch", "research-supported")
            and (_battery.get("battery_fragile") or _battery.get("jackknife_fragile"))):
        verdict, kill = "kill", "portfolio_fragile"
        reasons.append(
            "frozen portfolio perturbation battery fragile: "
            f"worst={_battery.get('worst_perturbation')}; "
            f"battery_fragile={_battery.get('battery_fragile')}; "
            f"jackknife_fragile={_battery.get('jackknife_fragile')}"
        )
    _record_sequential("gate.frozen_portfolio_battery", "final", _trace_before)

    _trace_before = _current_trace_state()
    _frozen = bt.get("frozen_portfolio") or {}
    _drift = _frozen.get("weight_drift") or {}
    _active = _frozen.get("active_summary") or {}
    _policy = _frozen.get("active_leg_policy") or {}
    _mode = _policy.get("policy") or _policy.get("mode")
    _drift_cap = config.FROZEN_PORTFOLIO_DRIFT_CAP
    if (_drift_cap.get("enabled", True) and claim_type == "frozen_portfolio"
            and verdict in ("watch", "research-supported") and _mode != "require_all_legs"):
        _max_l1, _median, _nlegs, _never = (_drift.get("max_l1"), _active.get("active_median"),
                                             _active.get("n_legs_declared"), _active.get("n_legs_never_active"))
        try:
            _breach = (float(_max_l1) > float(_drift_cap["max_weight_drift_l1"])
                       or float(_median) < float(_drift_cap["min_median_active_frac"]) * float(_nlegs)
                       or int(_never) > 0)
        except (TypeError, ValueError):
            _breach = True
        if _breach:
            verdict, kill = "portfolio_underdetermined_as_stated", None
            reasons.append("frozen portfolio drift cap: "
                           f"max_l1={_max_l1}, active_median={_median}, n_legs={_nlegs}, "
                           f"n_legs_never_active={_never}")
    _record_sequential("cap.frozen_portfolio_drift", "final", _trace_before)

    # A frozen portfolio may only be softened after every ordinary kill gate.
    # Its claimant-declared denominator never grants authority: only the
    # engine-owned cohort fields can preserve a would-be survivor as watch.
    frozen_portfolio_cap = None
    _trace_before = _current_trace_state()
    if claim_type == "frozen_portfolio" and verdict in ("watch", "research-supported"):
        frozen_portfolio_cap = {"would_be_verdict": verdict}
        has_declared_denominator = bool(
            getattr(claim, "cohort_authoritative", False)
            and getattr(claim, "search_cohort_id", None)
            and isinstance(getattr(claim, "search_denominator", None), int)
            and not isinstance(getattr(claim, "search_denominator", None), bool)
            and getattr(claim, "search_denominator", 0) >= 1
        )
        if has_declared_denominator:
            if verdict == "research-supported":
                verdict = "watch"
            reasons.append(
                "frozen portfolio with declared denominator "
                f"{claim.search_denominator}: capped at watch pending a post-freeze holdout"
            )
        else:
            repro = (bt.get("frozen_portfolio") or {}).get("reproduction") or {}
            verdict = (
                "reproduces_as_stated" if repro.get("reproduced") is True
                else "portfolio_underdetermined_as_stated"
            )
            kill = None
            reasons.append("frozen portfolio has no engine-authoritative search denominator")
    _record_sequential("cap.frozen_portfolio", "final", _trace_before)

    rationale = "; ".join(reasons) or "passed all gates"
    _trace_before = _current_trace_state()
    if declared_regime and verdict != "kill" and regime.get("adheres") is True:
        _regime_suffix = (f"; valid within declared regime: {declared_regime.get('scheme')}="
                          f"{declared_regime.get('label')}; not a claim about other regimes")
        rationale += _regime_suffix
        rationale_suffixes.append(_regime_suffix)
    _record_sequential("rationale.declared_regime", "rationale", _trace_before)
    _trace_before = _current_trace_state()
    if synthetic:
        _synthetic_suffix = ". NOTE: macro signal SYNTHETIC this run — provisional verdict."
        rationale += _synthetic_suffix
        rationale_suffixes.append(_synthetic_suffix)
    _record_sequential("rationale.synthetic", "rationale", _trace_before)

    _final_state = _current_trace_state()
    append_rule_result(
        trace,
        rule_id="finalize.decision",
        phase="final",
        status="applied",
        before=_final_state,
        after=_final_state,
    )

    availability = decision_availability(
        bt,
        claim,
        claim_type=claim_type,
        non_trading=is_non_trading_deterministic,
    )
    availability = _cost_contingency_availability(availability, cost_contingency)
    metrics = {"psr": psr, "dsr": dsr, "edge_t": edge_t,
                 "n_trials": bt.get("n_trials"),
                 "oos_sharpe": bt.get("oos_sharpe"), "capacity_usd": cap,
                 "mde_ic": mde_ic, "mde_sharpe_ann": mde_sharpe_ann,   # power: smallest edge resolvable
                 "power_sufficient": power_sufficient,                  # could we have seen a realistic edge?
                 "three_fold_power": three_fold_power,
                 "min_fold_t": min_fold_t,
                 "no_post_sample_data": post_sample_missing,
                 "resolution": resolution,
                 # B2 (in-sample replication proxy): a KILL is only corpus-worthy if the edge was
                 # first reproduced IN-SAMPLE (positive IS Sharpe) and then died OOS. If we never
                 # saw the edge even in-sample, the "kill" reflects our build, not the paper.
                 "replicated_in_sample": (bt.get("is_sharpe") is not None and (bt.get("is_sharpe") or 0) > 0),
                 "is_sharpe": bt.get("is_sharpe"),
                 "three_fold": folds.get("folds"), "n_trades": bt.get("n"),
                 "bootstrap": boot, "permutation": perm, "regime": regime,
                 "tail": bt.get("tail"),
                 "tail_asymmetric": tail_asymmetric,
                 "tail_skew": tail.get("skew"),
                 "tail_tail_ratio": tail.get("tail_ratio"),
                 "tail_max_loss": tail.get("max_loss"),
                 "parameter_fragility": parameter_fragility,
                 "cpcv": cpcv,
                 "capacity_ci": bt.get("capacity_ci"),
                 "cost_sensitivity": bt.get("cost_sensitivity"),
                 "cost_contingency": cost_contingency,
                 "book_replay": bt.get("book_replay"),
                 "availability": availability,
                 "execution_hazards": execution_hazards(availability),
                 "least_liquid_robustness": bt.get("least_liquid_robustness"),
                 "walk_forward": bt.get("walk_forward"),
                 "event_market": bt.get("event_market"),
                 "frozen_portfolio": bt.get("frozen_portfolio"),
                 "frozen_portfolio_battery": bt.get("frozen_portfolio_battery"),
                 "cost_provenance": bt.get("cost_provenance"),
                 "capacity_provenance": bt.get("capacity_provenance"),
                 "declared_regime": declared_regime,
                 "regime_adherence": regime.get("adherence"),
                 "fidelity_provenance": fidelity_provenance,
                 "provided_series_provenance": provided_series_provenance,
                 "claim_type": claim_type,
                 "holdout": holdout, "synthetic_signal": synthetic}
    if frozen_portfolio_cap is not None:
        metrics["frozen_portfolio_cap"] = frozen_portfolio_cap
    decision = Decision(
        decision_id=f"{claim.claim_id}-d1",
        claim_id=claim.claim_id, verdict=verdict, kill_reason=kill,
        rationale=rationale,
        metrics=metrics,
        revisit_at=None,
        execution_evidence=execution_evidence,
    )
    decision.availability_unverified = availability["availability_unverified"]
    decision.execution_hazards = tuple(execution_hazards(availability))
    if any(
        reason.startswith("cost-sensitivity margin ")
        or reason.startswith("cost_contingent:")
        or reason.startswith("cost upper bound ")
        or reason.startswith("requested size ")
        for reason in reasons
    ):
        constraint_ledger.stamp_cost_constraint(
            decision, decision.metrics.get("cost_sensitivity") or {},
        )
    return decision


def p8_verdict_typed(
    claim: Claim,
    bt: dict,
    holdout: dict,
    synthetic: bool,
    *,
    module=None,
    trace: RuleTrace | None = None,
) -> Decision:
    """Run the complete typed P8 engine without legacy fallback or voting."""
    decision, _events, _inputs = evaluate_typed_atomic(
        claim,
        bt,
        holdout,
        synthetic,
        module=module,
        through_final_decision=True,
        trace_sink=trace,
    )
    return decision


def p8_verdict(
    claim: Claim,
    bt: dict,
    holdout: dict,
    synthetic: bool,
    *,
    module=None,
    trace: RuleTrace | None = None,
) -> Decision:
    """Strict call-time P8 selector with one-release legacy rollback."""
    engine = config.P8_ENGINE
    if engine == "typed":
        return p8_verdict_typed(
            claim, bt, holdout, synthetic, module=module, trace=trace,
        )
    if engine == "legacy":
        return _p8_verdict_legacy(
            claim, bt, holdout, synthetic, module=module, trace=trace,
        )
    raise ValueError(
        "config.P8_ENGINE must be exactly 'typed' or 'legacy'; "
        f"got {engine!r}"
    )


def _p8_verdict_shadow_assert(
    claim: Claim,
    bt: dict,
    holdout: dict,
    synthetic: bool,
    *,
    module=None,
    trace: RuleTrace | None = None,
) -> Decision:
    """Test-only side-by-side oracle; never selected by the production facade."""
    legacy_trace = []
    legacy = _p8_verdict_legacy(
        claim, bt, holdout, synthetic, module=module, trace=legacy_trace,
    )
    typed_trace = []
    typed = p8_verdict_typed(
        claim, bt, holdout, synthetic, module=module, trace=typed_trace,
    )
    assert_typed_full_matches_legacy(
        typed, tuple(typed_trace), legacy, legacy_trace,
    )
    if trace is not None:
        trace.extend(typed_trace)
    return typed


def propose_principle(decisions: list[Decision]) -> Principle | None:
    """N≥3 supporting kills, consistent kill_reason + strategy class. With BTC
    only (2 claims) we cannot reach N≥3 — return a sub-threshold note instead."""
    kills = [d for d in decisions if d.verdict == "kill"]
    if len(kills) < 3:
        return None
    reasons = {d.kill_reason for d in kills}
    if len(reasons) != 1:
        return None
    return Principle(
        principle_id="principle-macro-vol-fed-fragile",
        statement=("Macro-prediction-market signals that are strong in-sample on "
                   "crypto vol tend to lose their edge out-of-sample net of vol-trade "
                   "costs."),
        supporting_kills=[d.decision_id for d in kills],
        applicable_strategy_classes=[config.STRATEGY_CLASS_VOL],
        n_observations=len(kills), confidence=0.5,
    )
