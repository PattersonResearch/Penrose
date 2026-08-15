"""Complete typed P8 engine and retained legacy-characterization trace contract.

Every extraction was verified verdict- and rule-trace-identical over the full
test corpus.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Optional, Protocol, Tuple

from .. import config, constraint_ledger
from ..brain import (
    Decision,
    EXECUTION_EVIDENCE_SUPPORTS_RESEARCH,
    derive_execution_evidence,
)
from .p8_inputs import (
    VerdictInputs,
    _isolate_supported,
    _isolated_mapping,
    _isolated_optional_rule_mapping,
    _typed_base_inputs_for_rule,
    _typed_genuine_cscv_pbo,
    _typed_require_scipy,
    _typed_robustness_inputs_for_rule,
    derive_typed_robustness_inputs,
)
from .execution_realism import (
    BOOK_REPLAY_LIMITATION,
    book_replay_decision_effect,
    decision_availability,
    execution_hazards,
)
from .execution_cost import maker_cost_frac
from .sandbox import ModuleTrustLevel, classify_module_trust
from .p8_parity import (
    RuleResult,
    RuleStatus,
    RuleTrace,
    RuleTraceMismatch,
    VerdictState,
    _canonical_equal_value,
    append_first_match_phase,
    append_rule_result,
    assert_rule_trace_equal,
    assert_typed_full_matches_legacy,
    freeze_trace_value,
)



class VerdictRule(Protocol):
    """Pure ordered rule used by the typed P8 engine."""

    rule_id: str
    phase: str

    def evaluate(
        self, inputs: VerdictInputs, state: VerdictState,
    ) -> Optional[VerdictState]: ...


def cost_contingency_detail(
    claim: Any,
    cost_sensitivity: Mapping[str, Any],
    *,
    taker_margin: Any,
    min_margin: Any,
) -> dict | None:
    """Describe a maker-only survivor without repricing the backtest.

    The net series and taker gate remain authoritative.  This only compares the already-computed
    breakeven cost against the declared venue's frozen maker schedule, so a daily-bar maker fill
    can lower a taker kill only to an availability-hazard-capped ``watch``.
    """
    try:
        breakeven = float(cost_sensitivity.get("breakeven_cost_frac"))
        gate_margin = float(taker_margin)
        threshold = float(min_margin)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (breakeven, gate_margin, threshold)):
        return None
    maker = maker_cost_frac(claim)
    if maker is None or maker <= 0.0:
        return None
    try:
        taker = float(cost_sensitivity.get("configured_cost_frac"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(taker) or taker <= 0.0:
        return None
    # A raw fee discount can disappear under the all-in friction floor.  It cannot create a
    # maker contingency unless the effective maker schedule is still actually cheaper.
    if maker >= taker:
        return None
    maker_margin = breakeven / maker
    if not math.isfinite(maker_margin) or maker_margin < threshold:
        return None
    return {
        "taker_cost_frac": taker,
        "maker_cost_frac": maker,
        "taker_margin": gate_margin,
        "maker_margin": maker_margin,
        "min_margin": threshold,
        "availability_hazard": "availability_unverified",
        "availability_reason": "maker_execution_fill_unverified",
    }


def cost_contingency_reason(detail: Mapping[str, Any]) -> str:
    """Stable human/replay rationale for a maker-only cost survivor."""
    return (
        "cost_contingent: clears the "
        f"{detail['min_margin']:g}x cost margin only at maker execution "
        f"({detail['maker_cost_frac'] * 1e4:g}bps); dies at taker "
        f"({detail['taker_cost_frac'] * 1e4:g}bps). "
        "Forward fill-rate validation required."
    )


def _cost_contingency_availability(
    availability: Mapping[str, Any], detail: Mapping[str, Any] | None,
) -> dict:
    """Attach the maker-fill nonexistence risk to the execution availability axis."""
    result = dict(availability)
    if not detail:
        return result
    reasons = set(str(reason) for reason in result.get("reasons") or () if reason)
    reasons.add(str(detail["availability_reason"]))
    result.update(
        status="unverified",
        availability_unverified=True,
        hazard=str(detail["availability_hazard"]),
        reasons=sorted(reasons),
    )
    return result


@dataclass(frozen=True)
class _InsufficientDataRule:
    rule_id: str = "base.insufficient_data"
    phase: str = "base"

    def evaluate(self, inputs, state):
        band = inputs.decision_band
        if inputs.n_oos_raw < band["min_oos_bars"]:
            return VerdictState(
                verdict="insufficient_data",
                kill_reason="data_unavailable",
                reasons=(
                    f"only {inputs.n_oos_raw} OOS trades "
                    f"(< {band['min_oos_bars']} "
                    "minimum); too thin to trust a verdict",
                ),
            )
        # Intraday-only OOS calendar-span floor. A raw bar count is frequency-blind, so at hourly
        # 30 bars (~1.3 days) clears the count floor while covering almost no calendar time. Apply
        # the span floor ONLY to clearly-intraday data (>= 4 bars/day); daily and lower frequencies
        # (bars_per_year far below the guard) keep just the count floor and stay byte-identical.
        min_days = getattr(config, "INTRADAY_MIN_OOS_CALENDAR_DAYS", None)
        try:
            bpy = float(inputs.bars_per_year) if inputs.bars_per_year else 0.0
        except (TypeError, ValueError):
            bpy = 0.0
        if min_days and bpy >= 1008.0 and inputs.n_oos_raw > 0:
            oos_span_days = float(inputs.n_oos_raw) / bpy * 365.25
            if oos_span_days < float(min_days):
                return VerdictState(
                    verdict="insufficient_data",
                    kill_reason="data_unavailable",
                    reasons=(
                        f"OOS spans only {oos_span_days:.1f} calendar days "
                        f"(< {int(min_days)} minimum for intraday data); too little "
                        "calendar coverage to trust a verdict",
                    ),
                )
        return None


@dataclass(frozen=True)
class _ThreeFoldInconsistentRule:
    rule_id: str = "base.three_fold_inconsistent"
    phase: str = "base"

    def evaluate(self, inputs, state):
        if inputs.folds.get("consistent", False):
            return None
        ambiguous = False
        if (inputs.min_fold_t is not None
                and inputs.min_fold_t <= inputs.power_config["structural_fold_t"]):
            pass
        elif (inputs.three_fold_power is not None
              and inputs.three_fold_power
              >= inputs.power_config["three_fold_min_power"]):
            pass
        else:
            ambiguous = True
        return VerdictState(
            verdict="kill",
            kill_reason="in_sample_only",
            reasons=(
                f"3-fold Sharpe not sign-stable: {inputs.folds.get('folds')}",
            ),
            ambiguous_three_fold=ambiguous,
        )


@dataclass(frozen=True)
class _LowScoreOrEdgeRule:
    rule_id: str = "base.low_score_or_edge_t"
    phase: str = "base"

    def evaluate(self, inputs, state):
        if (inputs.score < inputs.decision_band["kill_below_psr"]
                or inputs.edge_t < 1.0):
            kill_reason = (
                "no_oos_edge"
                if inputs.score < inputs.decision_band["kill_below_psr"]
                else "low_edge_t"
            )
            return VerdictState(
                verdict="kill",
                kill_reason=kill_reason,
                reasons=(
                    f"OOS score {inputs.score:.3f} "
                    f"(<{inputs.decision_band['kill_below_psr']}), "
                    f"edge_t {inputs.edge_t}",
                ),
            )
        return None


@dataclass(frozen=True)
class _WatchBandRule:
    rule_id: str = "base.watch_band"
    phase: str = "base"

    def evaluate(self, inputs, state):
        if inputs.score < inputs.decision_band["watch_band"][1]:
            return VerdictState(
                verdict="watch",
                kill_reason=None,
                reasons=(
                    f"OOS score {inputs.score:.3f} in watch band "
                    f"{inputs.decision_band['watch_band']}",
                ),
            )
        return None


@dataclass(frozen=True)
class _HoldoutConfirmedRule:
    rule_id: str = "base.holdout_confirmed"
    phase: str = "base"

    def evaluate(self, inputs, state):
        holdout_sharpe = inputs.holdout.get("holdout_sharpe", -9) or -9
        holdout_psr = inputs.holdout.get("holdout_psr", 0.0) or 0.0
        if (holdout_sharpe > 0
                and holdout_psr >= config.HOLDOUT_CONFIRM_PSR):
            return VerdictState(
                verdict="research-supported",
                kill_reason=None,
                reasons=(),
            )
        return None


@dataclass(frozen=True)
class _HoldoutUnconfirmedRule:
    rule_id: str = "base.holdout_unconfirmed"
    phase: str = "base"

    def evaluate(self, inputs, state):
        return VerdictState(
            verdict="watch",
            kill_reason=None,
            reasons=(
                "OOS strong but holdout did not confirm "
                f"(sharpe={inputs.holdout.get('holdout_sharpe')}, "
                f"psr={inputs.holdout.get('holdout_psr')}, "
                f"required_psr>={config.HOLDOUT_CONFIRM_PSR})",
            ),
        )


BASE_RULES: Tuple[VerdictRule, ...] = (
    _InsufficientDataRule(),
    _ThreeFoldInconsistentRule(),
    _LowScoreOrEdgeRule(),
    _WatchBandRule(),
    _HoldoutConfirmedRule(),
    _HoldoutUnconfirmedRule(),
)


@dataclass(frozen=True)
class _RegimeMismatchRule:
    rule_id: str = "robustness.regime_mismatch"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        if not (inputs.declared_regime and inputs.regime.get("adheres") is False):
            return None
        adherence = inputs.regime.get("adherence") or {}
        reason = (
            f"regime_mismatch: declared {inputs.declared_regime.get('scheme')}="
            f"{inputs.declared_regime.get('label')} but adherence failed "
            f"(trade_share={adherence.get('trade_share')}, "
            f"top_edge_label={adherence.get('top_edge_label')})"
        )
        return replace(
            state,
            verdict="kill",
            kill_reason="regime_mismatch",
            reasons=state.reasons + (reason,),
        )


@dataclass(frozen=True)
class _RegimeFragileRule:
    rule_id: str = "robustness.regime_fragile"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        if not (
            inputs.robustness_gates.get("kill_if_regime_fragile", True)
            and inputs.regime.get("fragile")
        ):
            return None
        return replace(
            state,
            verdict="kill",
            kill_reason="regime_fragile",
            reasons=state.reasons + (
                f"regime-fragile: {inputs.regime.get('fragile_reason')}",
            ),
        )


@dataclass(frozen=True)
class _EdgeCiZeroRule:
    rule_id: str = "robustness.edge_ci_zero"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        if not (
            inputs.robustness_gates["kill_if_edge_ci_includes_zero"]
            and inputs.bootstrap.get("edge_ci_includes_zero")
        ):
            return None
        reason = (
            f"bootstrap {int(inputs.bootstrap.get('ci', 0) * 100)}% edge CI includes "
            f"zero {inputs.bootstrap.get('edge_ci')} "
            "(edge not distinguishable from luck)"
        )
        return replace(
            state,
            verdict="kill",
            kill_reason="edge_ci_zero",
            reasons=state.reasons + (reason,),
        )


@dataclass(frozen=True)
class _PermutationAlignmentRule:
    rule_id: str = "robustness.permutation_alignment"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        if inputs.permutation.get("p_value") is None:
            return None
        if not (
            inputs.permutation["p_value"]
            > inputs.robustness_gates["permutation_kill_p"]
        ):
            return None
        reason = (
            f"permutation p={inputs.permutation['p_value']} > "
            f"{inputs.robustness_gates['permutation_kill_p']} "
            "(signal indistinguishable from shuffled outcomes)"
        )
        return replace(
            state,
            verdict="kill",
            kill_reason="no_signal_alignment",
            reasons=state.reasons + (reason,),
        )


@dataclass(frozen=True)
class _WalkForwardDriftRule:
    rule_id: str = "robustness.walk_forward_drift"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        walk_forward = inputs.walk_forward or {}
        if not (
            inputs.robustness_gates.get("kill_if_walk_forward_inconsistent", True)
            and walk_forward.get("per_window_sharpe")
            and walk_forward.get("consistent") is False
        ):
            return None
        reason = (
            f"walk-forward inconsistent across windows "
            f"{walk_forward.get('per_window_sharpe')} (parameter drift)"
        )
        return replace(
            state,
            verdict="kill",
            kill_reason="walk_forward_drift",
            reasons=state.reasons + (reason,),
        )


@dataclass(frozen=True)
class _CpcvOverfitRule:
    rule_id: str = "robustness.cpcv_overfit"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        if not (
            inputs.robustness_gates.get("kill_if_cpcv_overfit", True)
            and inputs.cpcv.get("ran")
            and inputs.cpcv.get("overfit")
        ):
            return None
        reason = (
            f"CPCV overfit: prob_oos_loss={inputs.cpcv.get('prob_oos_loss')}, "
            f"median_oos_sharpe={inputs.cpcv.get('median_oos_sharpe')}, "
            f"combos={inputs.cpcv.get('combos_used')}"
        )
        return replace(
            state,
            verdict="kill",
            kill_reason="overfit_cpcv",
            reasons=state.reasons + (reason,),
        )


@dataclass(frozen=True)
class _ParameterFragileRule:
    rule_id: str = "robustness.parameter_fragile"
    phase: str = "robustness"

    def evaluate(self, inputs, state):
        if not (
            inputs.parameter_fragility.get("ran")
            and inputs.parameter_fragility.get("fragile")
        ):
            return None
        reason = (
            "parameter-fragile: "
            f"positive_frac={inputs.parameter_fragility.get('positive_frac')} across "
            f"{inputs.parameter_fragility.get('n_configs')} configs"
        )
        return replace(
            state,
            verdict="kill",
            kill_reason="parameter_fragile",
            reasons=state.reasons + (reason,),
        )


ROBUSTNESS_RULES: Tuple[VerdictRule, ...] = (
    _RegimeMismatchRule(),
    _RegimeFragileRule(),
    _EdgeCiZeroRule(),
    _PermutationAlignmentRule(),
    _WalkForwardDriftRule(),
    _CpcvOverfitRule(),
    _ParameterFragileRule(),
)


SEQUENTIAL_PREFIX_RULE_IDS = (
    "checkpoint.reached_research_supported",
    "derive.tail_asymmetry",
    "tail.warning_and_gate",
    "advisory.capacity_unestimable",
    "derive.source_provenance",
    "derive.cost_provenance",
    "cap.modeled_costs",
    "cap.unanchored_source",
    "derive.provided_series_provenance",
    "cap.provided_series",
    "advisory.predictive_regression",
    "cap.factor_spanning",
    "cap.relative_sharpe",
    "cap.cross_sectional_sort",
    "cap.event_study",
    "cap.forecast_skill",
    "cap.post_sample",
    "gate.cost_sensitivity",
    "gate.book_replay",
    "gate.least_liquid_robustness",
    "advisory.capacity_ci",
)
FINAL_RULE_IDS = (
    "power.reclassify_ambiguous_null",
    "power.compute_resolution",
    "power.resolution_rationale",
    "gate.execution_typing",
    "gate.implausible_result",
    "gate.frozen_portfolio_battery",
    "cap.frozen_portfolio_drift",
    "cap.frozen_portfolio",
    "rationale.declared_regime",
    "rationale.synthetic",
    "finalize.decision",
)

EXECUTION_TYPING_QUARANTINE_REASON = (
    "self-reported net without a typed execution contract — the engine could not "
    "re-derive net from a decision-time-realizable position; not eligible for a "
    "supported verdict"
)
_EXECUTION_TYPING_SUPPORTED_VERDICTS = frozenset({
    "watch", "research-supported",
})


def apply_execution_typing_quarantine(
    verdict: str,
    kill_reason: str | None,
    reasons: tuple[str, ...] | list[str],
    backtest: Mapping[str, Any],
    module: Any,
) -> tuple[str, str | None, tuple[str, ...]]:
    """Cap only opaque untrusted survivors; low-level calls without context stay inert."""
    original = (verdict, kill_reason, tuple(reasons))
    gate = getattr(config, "EXECUTION_TYPING_GATE", {"enabled": False})
    enabled = isinstance(gate, Mapping) and bool(gate.get("enabled", False))
    if not enabled or module is None:
        return original

    execution_typing = backtest.get("execution_typing")
    engine_authority = (
        isinstance(execution_typing, Mapping)
        and execution_typing.get("authority") == "engine"
    )
    built_in_reviewed = (
        classify_module_trust(module) is ModuleTrustLevel.BUILTIN_REVIEWED
    )
    if (engine_authority or built_in_reviewed
            or verdict not in _EXECUTION_TYPING_SUPPORTED_VERDICTS):
        # This rule is a support cap, never a route out of a terminal/dead state.
        assert (verdict, kill_reason, tuple(reasons)) == original
        return original

    quarantined = (
        "needs_review",
        None,
        tuple(reasons) + (EXECUTION_TYPING_QUARANTINE_REASON,),
    )
    assert verdict in _EXECUTION_TYPING_SUPPORTED_VERDICTS
    assert quarantined[0] == "needs_review"
    return quarantined

_SOURCE_TYPES = frozenset({
    "external_source", "generated_hypothesis", "synthesized_hypothesis",
    "confirmation", "chat",
})
_UNANCHORED_SOURCE_TYPES = frozenset({
    "generated_hypothesis", "synthesized_hypothesis", "chat",
})
_STRATEGY_CUES = (
    r"\bstrateg(?:y|ies)\b", r"\brebalanc", r"\blong[- ]short\b",
    r"\bgoes?\s+long\b", r"\bshort\s+(?:losers?|the\s+bottom)\b",
    r"\bportfolio\b.{0,40}\brebalanc", r"\btrading\s+strateg",
)


def _typed_source_is_unanchored(value: Any) -> bool:
    if value not in _SOURCE_TYPES:
        raise ValueError(
            f"unsupported source_type {value!r}; expected one of {sorted(_SOURCE_TYPES)}"
        )
    return value in _UNANCHORED_SOURCE_TYPES


def _typed_candidate_is_strategy(claim: Any) -> bool:
    text = " ".join([
        str(getattr(claim, "statement", "") or ""),
        str(getattr(claim, "mechanism", "") or ""),
    ]).lower()
    return any(re.search(cue, text) for cue in _STRATEGY_CUES)


def _append_sequential_result(
    trace: Optional[RuleTrace],
    rule_id: str,
    phase: str,
    before: VerdictState,
    after: VerdictState,
) -> None:
    append_rule_result(
        trace,
        rule_id=rule_id,
        phase=phase,
        status="applied" if after != before else "not_applicable",
        before=before,
        after=after,
    )


def _evaluate_typed_sequential_prefix(
    inputs: VerdictInputs,
    claim: Any,
    backtest: Mapping[str, Any],
    state: VerdictState,
    prior_trace: Tuple[RuleResult, ...],
    *,
    trace_sink: Optional[RuleTrace] = None,
) -> Tuple[VerdictState, Tuple[RuleResult, ...], VerdictInputs]:
    """Continue one atomic call through ``advisory.capacity_ci`` only."""
    trace = trace_sink

    before = state
    state = replace(
        state,
        reached_research_supported=state.verdict == "research-supported",
    )
    _append_sequential_result(
        trace, "checkpoint.reached_research_supported", "checkpoint", before, state,
    )

    tail_gate = getattr(config, "TAIL_RISK_GATE", {"enabled": False})
    tail = backtest.get("tail") or {}
    tail_enabled = tail_gate.get("enabled")
    tail_consumed = []
    if tail_enabled:
        asymmetric = tail.get("asymmetric")
        tail_consumed.append("asymmetric")
        if asymmetric:
            tail_expression = not inputs.is_non_trading_deterministic
        else:
            tail_expression = asymmetric
    else:
        tail_expression = tail_enabled
    # Preserve the outer bool() from legacy, including its second truthiness
    # read when a false custom operand was returned by short-circuiting `and`.
    tail_asymmetric = bool(tail_expression)
    append_rule_result(
        trace,
        rule_id="derive.tail_asymmetry",
        phase="derive",
        status="applied",
        before=state,
        after=state,
        details={"tail_asymmetric": tail_asymmetric},
    )

    before = state
    if tail_asymmetric:
        warning = (
            "tail-asymmetric widow-maker warning: bounded-up/unbounded-down payoff "
            f"(skew={tail.get('skew')}, tail_ratio={tail.get('tail_ratio')}, "
            f"max_loss={tail.get('max_loss')})"
        )
        if inputs.claim_type == "provided_series_statistic":
            warning += (
                "; provided-series caveat: tested series is pre-aggregated, so per-trade "
                "and cross-unit portfolio tail risk is understated; true tail risk requires "
                "per-trade reconstruction"
            )
        reasons = state.reasons + (warning,)
        verdict, kill_reason = state.verdict, state.kill_reason
        if verdict in ("watch", "research-supported"):
            if tail_gate.get("cap_only"):
                if verdict == "research-supported":
                    verdict = "watch"
                    reasons += ("tail-asymmetric: capped to watch",)
            else:
                verdict, kill_reason = "kill", "tail_asymmetric"
        state = replace(
            state, verdict=verdict, kill_reason=kill_reason, reasons=reasons,
        )
    _append_sequential_result(trace, "tail.warning_and_gate", "caps", before, state)
    # Legacy retains the live source mapping for the whole block. Detach only
    # after config/value hooks have had the same opportunity to mutate siblings.
    inputs = replace(
        inputs,
        tail=_isolated_optional_rule_mapping(
            tail,
            tuple(tail_consumed + (
                ["skew", "tail_ratio", "max_loss"] if tail_asymmetric else []
            )),
        ),
        tail_risk_gate=tail_gate,
        tail_asymmetric=tail_asymmetric,
        metric_tail=tail,
    )

    before = state
    if (inputs.capacity_usd is None
            and state.verdict in ("watch", "research-supported")
            and not inputs.is_non_trading_deterministic):
        state = replace(state, reasons=state.reasons + ("capacity not estimable",))
    _append_sequential_result(
        trace, "advisory.capacity_unestimable", "caps", before, state,
    )

    source_type = getattr(claim, "source_type", "external_source")
    unanchored = _typed_source_is_unanchored(source_type)
    fidelity_provenance = (
        "self-authored-unanchored" if unanchored else "external-source"
    )
    inputs = replace(
        inputs,
        source_type=_isolate_supported(source_type),
        unanchored=unanchored,
        fidelity_provenance=fidelity_provenance,
    )
    append_rule_result(
        trace,
        rule_id="derive.source_provenance",
        phase="derive",
        status="applied",
        before=state,
        after=state,
        details={
            "source_type": source_type,
            "unanchored": unanchored,
            "fidelity_provenance": fidelity_provenance,
        },
    )

    measured_costs = (
        getattr(config, "COST_PROVENANCE", "modeled") == "measured"
        or str(backtest.get("cost_provenance") or "").strip().lower() == "measured"
    )
    execution_evidence = derive_execution_evidence(
        measured_costs=measured_costs,
        declared=backtest.get("execution_evidence"),
    )
    inputs = replace(
        inputs,
        measured_costs=measured_costs,
        execution_evidence=execution_evidence,
    )
    append_rule_result(
        trace,
        rule_id="derive.cost_provenance",
        phase="derive",
        status="applied",
        before=state,
        after=state,
        details={
            "measured_costs": measured_costs,
            "execution_evidence": execution_evidence,
        },
    )

    before = state
    if (state.reached_research_supported and state.verdict != "kill"
            and not inputs.is_non_trading_deterministic
            and execution_evidence not in EXECUTION_EVIDENCE_SUPPORTS_RESEARCH):
        reason = (
            "costs/capacity are MODELED placeholders — capped at watch until measured (E2)"
            if execution_evidence == "modeled"
            else "execution evidence is REPLAYED historical data — capped at watch until "
                 "prospective or measured fills"
        )
        state = replace(
            state,
            verdict="watch",
            reasons=state.reasons + (reason,),
        )
    _append_sequential_result(trace, "cap.modeled_costs", "caps", before, state)

    before = state
    if state.reached_research_supported and state.verdict != "kill" and unanchored:
        state = replace(
            state,
            verdict="watch",
            reasons=state.reasons + (
                f"{source_type} lacks an external anchor — capped at watch until "
                "independent forward/external confirmation",
            ),
        )
    _append_sequential_result(trace, "cap.unanchored_source", "caps", before, state)

    provided_series_provenance = (
        "unverified_construction"
        if inputs.claim_type == "provided_series_statistic" else None
    )
    inputs = replace(
        inputs, provided_series_provenance=provided_series_provenance,
    )
    append_rule_result(
        trace,
        rule_id="derive.provided_series_provenance",
        phase="derive",
        status="applied",
        before=state,
        after=state,
        details={"provided_series_provenance": provided_series_provenance},
    )

    before = state
    if (inputs.claim_type == "provided_series_statistic"
            and state.verdict in ("watch", "research-supported")):
        state = replace(
            state,
            verdict="watch" if state.verdict == "research-supported" else state.verdict,
            reasons=state.reasons + (
                "provided-series claim: Penrose tests a pre-computed series it did not construct; "
                "capped at watch/provisional pending primitive reconstruction (EXP-2)",
            ),
        )
    _append_sequential_result(trace, "cap.provided_series", "caps", before, state)

    before = state
    if (inputs.is_predictive_regression
            and state.verdict in ("watch", "research-supported")):
        state = replace(
            state,
            reasons=state.reasons + (
                "predictive relationship confirmed OOS — NOT a tradeable strategy; costs/capacity "
                "not modeled",
            ),
        )
    _append_sequential_result(
        trace, "advisory.predictive_regression", "caps", before, state,
    )

    before = state
    if inputs.is_factor_spanning and state.verdict in ("watch", "research-supported"):
        if _typed_candidate_is_strategy(claim):
            state = replace(
                state,
                verdict="watch" if state.verdict == "research-supported" else state.verdict,
                reasons=state.reasons + (
                    "candidate is a self-described tradeable strategy — spanning tested on GROSS returns; "
                    "net-of-cost alpha UNTESTED (a genuine strategy's alpha may not survive costs)",
                ),
            )
        else:
            state = replace(
                state,
                reasons=state.reasons + (
                    "factor alpha confirmed OOS net of the declared benchmark set — NOT a tradeable "
                    "strategy; costs/capacity not modeled",
                ),
            )
    _append_sequential_result(trace, "cap.factor_spanning", "caps", before, state)

    before = state
    if inputs.is_relative_sharpe and state.verdict in ("watch", "research-supported"):
        if _typed_candidate_is_strategy(claim):
            state = replace(
                state,
                verdict="watch" if state.verdict == "research-supported" else state.verdict,
                reasons=state.reasons + (
                    "candidate is a self-described tradeable strategy — relative Sharpe was tested "
                    "on the declared return series; net-of-cost superiority is UNTESTED unless costs "
                    "are already encoded in both legs",
                ),
            )
        else:
            state = replace(
                state,
                reasons=state.reasons + (
                    "relative Sharpe confirmed OOS against the declared benchmark return series — "
                    "the volatility-match coefficient is not a tradeable position",
                ),
            )
    _append_sequential_result(trace, "cap.relative_sharpe", "caps", before, state)

    before = state
    if (inputs.is_cross_sectional_sort
            and state.verdict in ("watch", "research-supported")):
        strategy = _typed_candidate_is_strategy(claim)
        state = replace(state, verdict="watch")
        if strategy:
            reason = (
                "claim frames a tradeable sort strategy — the spread was tested GROSS as a paper "
                "portfolio; net-of-cost performance is UNTESTED (a real strategy's edge may not survive "
                "costs/borrow); capped at watch"
            )
        else:
            reason = (
                "cross-sectional sort spread confirmed OOS as a paper portfolio — costs, capacity, "
                "borrow, and implementation frictions are not modeled; capped at watch"
            )
        state = replace(state, reasons=state.reasons + (reason,))
    _append_sequential_result(trace, "cap.cross_sectional_sort", "caps", before, state)

    before = state
    if inputs.is_event_study and state.verdict in ("watch", "research-supported"):
        strategy = _typed_candidate_is_strategy(claim)
        state = replace(state, verdict="watch")
        if strategy:
            reason = (
                "claim frames a tradeable event strategy — CAR was tested GROSS as a paper "
                "event response; net-of-cost performance is UNTESTED (a real strategy's edge "
                "may not survive costs); capped at watch"
            )
        else:
            reason = (
                "event-study CAR confirmed OOS as a paper event response — NOT a tradeable "
                "strategy; costs/capacity not modeled; capped at watch"
            )
        state = replace(state, reasons=state.reasons + (reason,))
    _append_sequential_result(trace, "cap.event_study", "caps", before, state)

    before = state
    if inputs.is_forecast_skill and state.verdict in ("watch", "research-supported"):
        state = replace(
            state,
            verdict="watch",
            reasons=state.reasons + (
                "forecast skill confirmed OOS vs the declared benchmark — a forecasting result, "
                "not a tradeable strategy; costs/capacity not modeled; capped at watch",
            ),
        )
    _append_sequential_result(trace, "cap.forecast_skill", "caps", before, state)

    before = state
    if inputs.is_relationship_signal and state.verdict in ("watch", "research-supported"):
        state = replace(
            state,
            verdict="watch",
            reasons=state.reasons + (
                "relationship-signal statistic confirmed OOS — the predictor is generated code "
                "adjudicated by a trusted forward-outcome harness, not a tradeable strategy; "
                "costs/capacity not modeled; capped at watch",
            ),
        )
    _append_sequential_result(trace, "cap.relationship_signal", "caps", before, state)

    post_sample = backtest.get("post_sample") or {}
    post_config = getattr(config, "POST_SAMPLE", {})
    post_consumed = []
    before = state
    if (post_sample and post_config.get("enabled")
            and source_type == "external_source"
            and state.verdict in ("watch", "research-supported")):
        min_post_years = float(post_config.get("min_post_years", 1.0))
        post_years = post_sample.get("post_years")
        post_consumed.extend(("post_years", "declared"))
        if (not post_sample.get("declared")
                or post_years is None or post_years < min_post_years):
            post_consumed.extend(("data_end", "sample_end"))
            state = replace(
                state,
                verdict=(
                    "watch" if state.verdict == "research-supported" else state.verdict
                ),
                post_sample_missing=True,
                reasons=state.reasons + (
                    "no post-sample evidence: bundle ends "
                    f"{post_sample.get('data_end')}, claim sample ends "
                    f"{post_sample.get('sample_end') or 'undeclared'}",
                ),
            )
    _append_sequential_result(trace, "cap.post_sample", "caps", before, state)
    inputs = replace(
        inputs,
        post_sample=_isolated_optional_rule_mapping(
            post_sample, tuple(post_consumed),
        ),
        post_sample_config=post_config,
    )

    cost_gate = getattr(config, "COST_SENSITIVITY_GATE", {"enabled": False})
    cost_sensitivity = backtest.get("cost_sensitivity") or {}
    cost_consumed = []
    cost_contingency = None
    before = state
    if (cost_gate.get("enabled")
            and state.verdict in ("watch", "research-supported")
            and not inputs.is_non_trading_deterministic):
        margin = cost_sensitivity.get("margin")
        net_positive = cost_sensitivity.get("net_positive_at_cost_upper")
        capacity_pass = cost_sensitivity.get("capacity_pass")
        cost_consumed.extend(("margin", "net_positive_at_cost_upper", "capacity_pass"))
        if net_positive is False:
            cost_consumed.extend((
                "cost_upper_bound_frac", "net_edge_at_cost_upper_per_opportunity",
                "breakeven_cost_frac", "configured_cost_frac", "margin",
            ))
            cost_contingency = cost_contingency_detail(
                claim,
                cost_sensitivity,
                taker_margin=margin,
                min_margin=cost_gate.get("min_margin", 2.0),
            )
            if cost_contingency is not None:
                state = replace(
                    state,
                    verdict="watch",
                    kill_reason=None,
                    reasons=state.reasons + (cost_contingency_reason(cost_contingency),),
                )
            else:
                state = replace(
                    state,
                    verdict="kill",
                    kill_reason="cost_sensitive",
                    reasons=state.reasons + (
                        "cost upper bound leaves non-positive net edge per opportunity",
                    ),
                )
        elif margin is not None and margin < cost_gate.get("min_margin", 2.0):
            cost_consumed.extend(("breakeven_cost_frac", "configured_cost_frac", "margin"))
            cost_contingency = cost_contingency_detail(
                claim,
                cost_sensitivity,
                taker_margin=margin,
                min_margin=cost_gate.get("min_margin", 2.0),
            )
            if cost_contingency is not None:
                state = replace(
                    state,
                    verdict="watch",
                    kill_reason=None,
                    reasons=state.reasons + (cost_contingency_reason(cost_contingency),),
                )
            else:
                state = replace(
                    state,
                    verdict=("watch" if state.verdict == "research-supported" else state.verdict),
                    reasons=state.reasons + (
                        f"cost-sensitivity margin {margin}x below "
                        f"{cost_gate.get('min_margin')}x",
                    ),
                )
        elif capacity_pass is False:
            cost_consumed.extend(("requested_size_usd", "capacity_floor_usd"))
            state = replace(
                state,
                verdict=("watch" if state.verdict == "research-supported" else state.verdict),
                reasons=state.reasons + (
                    "requested size is not below the conservative capacity floor",
                ),
            )
    _append_sequential_result(trace, "gate.cost_sensitivity", "caps", before, state)
    inputs = replace(
        inputs,
        cost_sensitivity=_isolated_optional_rule_mapping(
            cost_sensitivity, tuple(cost_consumed),
        ),
        cost_sensitivity_gate=cost_gate,
        cost_contingency=cost_contingency,
    )

    replay_negative, replay_reason = book_replay_decision_effect(backtest)
    before = state
    if replay_negative and state.verdict in ("watch", "research-supported"):
        state = replace(
            state,
            verdict="kill",
            kill_reason="execution_infeasible",
            reasons=state.reasons + (replay_reason,),
        )
    if execution_evidence == "replayed":
        state = replace(state, reasons=state.reasons + (BOOK_REPLAY_LIMITATION,))
    _append_sequential_result(trace, "gate.book_replay", "caps", before, state)

    least_liquid = backtest.get("least_liquid_robustness") or {}
    liquidity_consumed = []
    before = state
    if (state.verdict in ("watch", "research-supported")
            and not inputs.is_non_trading_deterministic):
        liquidity_consumed.append("passed")
        if least_liquid.get("passed") is False:
            liquidity_consumed.extend((
                "bottom_fraction", "n_removed", "remaining_mean_edge",
                "remaining_dsr", "remaining_edge_ci",
            ))
            state = replace(
                state,
                verdict=("watch" if state.verdict == "research-supported" else state.verdict),
                reasons=state.reasons + (
                    "edge fails after removing the least-liquid bucket",
                ),
            )
    _append_sequential_result(
        trace, "gate.least_liquid_robustness", "caps", before, state,
    )
    inputs = replace(
        inputs,
        least_liquid_robustness=_isolated_optional_rule_mapping(
            least_liquid, tuple(liquidity_consumed),
        ),
    )

    capacity_ci = backtest.get("capacity_ci") or {}
    capacity_consumed = []
    before = state
    if state.verdict in ("watch", "research-supported"):
        conditional = capacity_ci.get("conditional_on_positive_edge")
        capacity_consumed.append("conditional_on_positive_edge")
        if conditional and not inputs.is_non_trading_deterministic:
            capacity_consumed.append("p_positive_edge")
            state = replace(
                state,
                reasons=state.reasons + (
                    "capacity CI conditional on positive edge "
                    f"(p={capacity_ci.get('p_positive_edge')})",
                ),
            )
    _append_sequential_result(trace, "advisory.capacity_ci", "caps", before, state)
    inputs = replace(
        inputs,
        capacity_ci=_isolated_optional_rule_mapping(
            capacity_ci, tuple(capacity_consumed),
        ),
    )
    return state, (), inputs


def _typed_power_resolution(n_oos, bars_per_year, mde_ic, power_config):
    try:
        current = int(n_oos or 0)
        floor = float(power_config.get("realistic_ic_floor") or 0.0)
        z_certify = float(power_config.get("z_certify") or 0.0)
    except (TypeError, ValueError):
        return None
    if current < 1 or floor <= 0.0 or z_certify <= 0.0 or mde_ic is None:
        return None
    needed = int((z_certify / floor) ** 2) + 1
    try:
        bpy = float(bars_per_year or 0.0)
    except (TypeError, ValueError):
        bpy = 0.0
    needed_breadth = (
        max(1, int(math.ceil((z_certify / floor) ** 2 / max(1, current))))
        if bpy > 0.0 else None
    )
    return {
        "current_oos_bars": current,
        "needed_oos_bars": needed,
        "more_oos_bars_needed": max(0, needed - current),
        "needed_breadth_n": needed_breadth,
        "current_mde_ic": mde_ic,
        "basis": "z/sqrt(n) single-asset; breadth via IR=IC*sqrt(N*bars)",
    }


def _typed_resolution_rationale(verdict, resolution, power_config):
    floor = power_config.get("realistic_ic_floor")
    more = resolution.get("more_oos_bars_needed")
    breadth = resolution.get("needed_breadth_n")
    breadth_text = (
        "or add native cross-sectional breadth"
        if breadth is None else f"or breadth >= {breadth} names"
    )
    return (
        f"{verdict}: ~{more} more OOS trades ({breadth_text}) would resolve a realistic "
        f"{floor} IC edge"
    )


def _evaluate_typed_final(
    inputs: VerdictInputs,
    claim: Any,
    backtest: Mapping[str, Any],
    module: Any,
    state: VerdictState,
    prior_trace: Tuple[RuleResult, ...],
    *,
    trace_sink: Optional[RuleTrace] = None,
) -> Tuple[Decision, Tuple[RuleResult, ...], VerdictInputs]:
    """Finish the test-only typed shadow and assemble an exact Decision."""
    trace = trace_sink
    resolution = None
    ambiguous_null = {"no_oos_edge", "edge_ci_zero", "overfit_cpcv", "low_edge_t"}
    ambiguous_three_fold_underpowered = (
        state.kill_reason == "in_sample_only"
        and state.ambiguous_three_fold
        and (
            inputs.three_fold_power is None
            or inputs.three_fold_power
            < inputs.power_config["three_fold_min_power"]
        )
    )
    before = state
    if (state.verdict == "kill"
            and ((state.kill_reason in ambiguous_null and not inputs.power_sufficient)
                 or ambiguous_three_fold_underpowered)):
        resolution = _typed_power_resolution(
            inputs.n_oos_power,
            inputs.bars_per_year,
            inputs.mde_ic,
            inputs.power_config,
        )
        reason = (
            "NOT proven dead — below the detection floor: min detectable IC "
            f"~{inputs.mde_ic} on n_oos={inputs.n_oos_power} "
            "(realistic edges are 0.02-0.05). To resolve a "
            f"{inputs.power_config['realistic_ic_floor']} IC edge you'd need n_oos >~ "
            f"{resolution.get('needed_oos_bars') if resolution else None} at this breadth, "
            "or to test at native cross-sectional breadth. Verdict = cannot falsify at "
            "deployable confidence, not 'dead'."
        )
        state = replace(
            state,
            verdict="underpowered",
            kill_reason="below_detection_floor",
            resolution=freeze_trace_value(resolution),
            reasons=state.reasons + (reason,),
        )
    _append_sequential_result(
        trace, "power.reclassify_ambiguous_null", "power", before, state,
    )

    before = state
    if resolution is None and not inputs.power_sufficient:
        resolution = _typed_power_resolution(
            inputs.n_oos_power,
            inputs.bars_per_year,
            inputs.mde_ic,
            inputs.power_config,
        )
        state = replace(
            state,
            resolution=freeze_trace_value(resolution),
        )
    _append_sequential_result(trace, "power.compute_resolution", "power", before, state)

    before = state
    if resolution and state.verdict in ("underpowered", "insufficient_data"):
        state = replace(
            state,
            reasons=state.reasons + (
                _typed_resolution_rationale(
                    state.verdict, resolution, inputs.power_config,
                ),
            ),
        )
    _append_sequential_result(
        trace, "power.resolution_rationale", "power", before, state,
    )

    # The execution-typing quarantine is dark by default. Only touch the verdict trace
    # when it is enabled, so a disabled gate leaves the serialized record byte-identical.
    _execution_typing_gate = getattr(config, "EXECUTION_TYPING_GATE", {"enabled": False})
    if isinstance(_execution_typing_gate, Mapping) and bool(
        _execution_typing_gate.get("enabled", False)
    ):
        before = state
        verdict, kill_reason, reasons = apply_execution_typing_quarantine(
            state.verdict,
            state.kill_reason,
            state.reasons,
            backtest,
            module,
        )
        state = replace(
            state,
            verdict=verdict,
            kill_reason=kill_reason,
            reasons=reasons,
        )
        _append_sequential_result(
            trace, "gate.execution_typing", "final", before, state,
        )

    implausibility_exempt = inputs.claim_type in (
        "provided_series_statistic", "descriptive_statistical", "structural_proposition",
    )
    implausible = backtest.get("implausible") or {}
    before = state
    if (implausible.get("triggered") and not implausibility_exempt
            and state.verdict in (
                "kill", "watch", "research-supported", "underpowered", "insufficient_data",
            )):
        reason = (
            "needs_review: IMPLAUSIBLE RESULT — annualized Sharpe "
            f"{implausible.get('sharpe')} exceeds the plausibility ceiling "
            f"{implausible.get('ceiling')} ({implausible.get('reason')}). A real tradeable "
            "edge does not have a Sharpe this high; this signals a degenerate "
            "(near-zero-vol) series, a look-ahead/leak, or a modeling artifact — not a "
            "certifiable edge. Inspect the reconstruction module and its input data before "
            "trusting any verdict from this run."
        )
        state = replace(
            state,
            verdict="needs_review",
            kill_reason=None,
            reasons=state.reasons + (reason,),
        )
    _append_sequential_result(trace, "gate.implausible_result", "final", before, state)

    before = state
    battery = backtest.get("frozen_portfolio_battery") or {}
    if (inputs.claim_type == "frozen_portfolio"
            and state.verdict in ("watch", "research-supported")
            and not battery.get("ran")):
        state = replace(
            state, verdict="portfolio_underdetermined_as_stated", kill_reason=None,
            reasons=state.reasons + (
                "frozen portfolio robustness battery did not run: not eligible for a supported verdict",
            ),
        )
    elif (inputs.claim_type == "frozen_portfolio"
            and state.verdict in ("watch", "research-supported")
            and (battery.get("battery_fragile") or battery.get("jackknife_fragile"))):
        state = replace(
            state, verdict="kill", kill_reason="portfolio_fragile",
            reasons=state.reasons + (
                "frozen portfolio perturbation battery fragile: "
                f"worst={battery.get('worst_perturbation')}; "
                f"battery_fragile={battery.get('battery_fragile')}; "
                f"jackknife_fragile={battery.get('jackknife_fragile')}",
            ),
        )
    _append_sequential_result(trace, "gate.frozen_portfolio_battery", "final", before, state)

    before = state
    frozen = backtest.get("frozen_portfolio") or {}
    drift = frozen.get("weight_drift") or {}
    active = frozen.get("active_summary") or {}
    policy = frozen.get("active_leg_policy") or {}
    mode = policy.get("policy") or policy.get("mode")
    cap = config.FROZEN_PORTFOLIO_DRIFT_CAP
    if (cap.get("enabled", True) and inputs.claim_type == "frozen_portfolio"
            and state.verdict in ("watch", "research-supported")
            and mode != "require_all_legs"):
        max_l1 = drift.get("max_l1")
        active_median = active.get("active_median")
        n_legs = active.get("n_legs_declared")
        never_active = active.get("n_legs_never_active")
        try:
            breached = (float(max_l1) > float(cap["max_weight_drift_l1"])
                        or float(active_median) < float(cap["min_median_active_frac"]) * float(n_legs)
                        or int(never_active) > 0)
        except (TypeError, ValueError):
            breached = True
        if breached:
            state = replace(
                state, verdict="portfolio_underdetermined_as_stated", kill_reason=None,
                reasons=state.reasons + (
                    "frozen portfolio drift cap: "
                    f"max_l1={max_l1}, active_median={active_median}, "
                    f"n_legs={n_legs}, n_legs_never_active={never_active}",
                ),
            )
    _append_sequential_result(trace, "cap.frozen_portfolio_drift", "final", before, state)

    frozen_portfolio_cap = None
    before = state
    if (inputs.claim_type == "frozen_portfolio"
            and state.verdict in ("watch", "research-supported")):
        frozen_portfolio_cap = {"would_be_verdict": state.verdict}
        denominator = getattr(claim, "search_denominator", None)
        has_declared_denominator = bool(
            getattr(claim, "cohort_authoritative", False)
            and getattr(claim, "search_cohort_id", None)
            and isinstance(denominator, int)
            and not isinstance(denominator, bool)
            and denominator >= 1
        )
        if has_declared_denominator:
            state = replace(
                state,
                verdict="watch" if state.verdict == "research-supported" else state.verdict,
                reasons=state.reasons + (
                    "frozen portfolio with declared denominator "
                    f"{denominator}: capped at watch pending a post-freeze holdout",
                ),
            )
        else:
            repro = (backtest.get("frozen_portfolio") or {}).get("reproduction") or {}
            state = replace(
                state,
                verdict=(
                    "reproduces_as_stated" if repro.get("reproduced") is True
                    else "portfolio_underdetermined_as_stated"
                ),
                kill_reason=None,
                reasons=state.reasons + (
                    "frozen portfolio has no engine-authoritative search denominator",
                ),
            )
    _append_sequential_result(trace, "cap.frozen_portfolio", "final", before, state)

    rationale = "; ".join(state.reasons) or "passed all gates"
    before = state
    if (inputs.metric_declared_regime and state.verdict != "kill"
            and inputs.metric_regime.get("adheres") is True):
        suffix = (
            f"; valid within declared regime: {inputs.metric_declared_regime.get('scheme')}="
            f"{inputs.metric_declared_regime.get('label')}; not a claim about other regimes"
        )
        rationale += suffix
        state = replace(
            state, rationale_suffixes=state.rationale_suffixes + (suffix,),
        )
    _append_sequential_result(trace, "rationale.declared_regime", "rationale", before, state)

    before = state
    if inputs.synthetic:
        suffix = ". NOTE: macro signal SYNTHETIC this run — provisional verdict."
        rationale += suffix
        state = replace(
            state, rationale_suffixes=state.rationale_suffixes + (suffix,),
        )
    _append_sequential_result(trace, "rationale.synthetic", "rationale", before, state)

    append_rule_result(
        trace,
        rule_id="finalize.decision",
        phase="final",
        status="applied",
        before=state,
        after=state,
    )

    # Match the legacy Decision(...) argument evaluation order: claim ids are
    # read before any final metric getter/property hooks.
    decision_id = f"{claim.claim_id}-d1"
    claim_id = claim.claim_id
    availability = decision_availability(
        backtest,
        claim,
        claim_type=inputs.claim_type,
        non_trading=inputs.is_non_trading_deterministic,
    )
    availability = _cost_contingency_availability(
        availability, inputs.cost_contingency,
    )
    metrics = {
        "psr": inputs.metric_psr,
        "dsr": inputs.metric_dsr,
        "edge_t": inputs.metric_edge_t,
        "n_trials": backtest.get("n_trials"),
        "oos_sharpe": backtest.get("oos_sharpe"),
        "capacity_usd": inputs.capacity_usd,
        "mde_ic": inputs.mde_ic,
        "mde_sharpe_ann": inputs.mde_sharpe_ann,
        "power_sufficient": inputs.power_sufficient,
        "three_fold_power": inputs.three_fold_power,
        "min_fold_t": inputs.metric_min_fold_t,
        "no_post_sample_data": state.post_sample_missing,
        "resolution": resolution,
        "replicated_in_sample": (
            backtest.get("is_sharpe") is not None
            and (backtest.get("is_sharpe") or 0) > 0
        ),
        "is_sharpe": backtest.get("is_sharpe"),
        "three_fold": inputs.metric_folds.get("folds"),
        "n_trades": backtest.get("n"),
        "bootstrap": inputs.metric_bootstrap,
        "permutation": inputs.metric_permutation,
        "regime": inputs.metric_regime,
        "tail": backtest.get("tail"),
        "tail_asymmetric": inputs.tail_asymmetric,
        "tail_skew": inputs.metric_tail.get("skew"),
        "tail_tail_ratio": inputs.metric_tail.get("tail_ratio"),
        "tail_max_loss": inputs.metric_tail.get("max_loss"),
        "parameter_fragility": inputs.metric_parameter_fragility,
        "cpcv": inputs.metric_cpcv,
        "capacity_ci": backtest.get("capacity_ci"),
        "cost_sensitivity": backtest.get("cost_sensitivity"),
        "cost_contingency": inputs.cost_contingency,
        "book_replay": backtest.get("book_replay"),
        "availability": availability,
        "execution_hazards": execution_hazards(availability),
        "least_liquid_robustness": backtest.get("least_liquid_robustness"),
        "walk_forward": backtest.get("walk_forward"),
        "event_market": backtest.get("event_market"),
        "frozen_portfolio": backtest.get("frozen_portfolio"),
        "frozen_portfolio_battery": backtest.get("frozen_portfolio_battery"),
        "cost_provenance": backtest.get("cost_provenance"),
        "capacity_provenance": backtest.get("capacity_provenance"),
        "declared_regime": inputs.metric_declared_regime,
        "regime_adherence": inputs.metric_regime.get("adherence"),
        "fidelity_provenance": inputs.fidelity_provenance,
        "provided_series_provenance": inputs.provided_series_provenance,
        "claim_type": inputs.claim_type,
        "holdout": inputs.metric_holdout,
        "synthetic_signal": inputs.synthetic,
    }
    if frozen_portfolio_cap is not None:
        metrics["frozen_portfolio_cap"] = frozen_portfolio_cap
    decision = Decision(
        decision_id=decision_id,
        claim_id=claim_id,
        verdict=state.verdict,
        kill_reason=state.kill_reason,
        rationale=rationale,
        metrics=metrics,
        revisit_at=None,
        execution_evidence=inputs.execution_evidence or "modeled",
    )
    decision.availability_unverified = availability["availability_unverified"]
    decision.execution_hazards = tuple(execution_hazards(availability))
    if any(
        reason.startswith("cost-sensitivity margin ")
        or reason.startswith("cost_contingent:")
        or reason.startswith("cost upper bound ")
        or reason.startswith("requested size ")
        for reason in state.reasons
    ):
        constraint_ledger.stamp_cost_constraint(
            decision, metrics.get("cost_sensitivity") or {},
        )
    return decision, (), inputs


def evaluate_typed_base(
    inputs: VerdictInputs,
    *,
    rules: Tuple[VerdictRule, ...] = BASE_RULES,
    trace_sink: Optional[RuleTrace] = None,
    derivation_already_traced: bool = False,
) -> Tuple[VerdictState, Tuple[RuleResult, ...]]:
    """Evaluate only derivation trace + base ladder; never build a Decision."""
    trace = trace_sink
    empty = VerdictState(None, None, ())
    if not derivation_already_traced:
        append_rule_result(
            trace,
            rule_id="derive.claim_type",
            phase="derive",
            status="applied",
            before=empty,
            after=empty,
            details={"claim_type": inputs.claim_type},
        )
        append_rule_result(
            trace,
            rule_id="derive.power_metrics",
            phase="derive",
            status="applied",
            before=empty,
            after=empty,
            details={
                "mde_ic": inputs.mde_ic,
                "mde_sharpe_ann": inputs.mde_sharpe_ann,
                "power_sufficient": inputs.power_sufficient,
                "three_fold_power": inputs.three_fold_power,
                "min_fold_t": inputs.min_fold_t,
            },
        )

    matched_rule_id = None
    final_state = empty
    for rule in rules:
        rule_inputs = _typed_base_inputs_for_rule(inputs, rule.rule_id)
        candidate = rule.evaluate(rule_inputs, empty)
        if candidate is not None:
            matched_rule_id = rule.rule_id
            final_state = candidate
            break
    if matched_rule_id is None:
        raise RuntimeError("typed P8 base ladder produced no verdict")
    append_first_match_phase(
        trace,
        phase="base",
        ordered_rule_ids=tuple(rule.rule_id for rule in rules),
        matched_rule_id=matched_rule_id,
        eligible=True,
        before=empty,
        after=final_state,
    )
    return final_state, ()


def assert_typed_base_matches_legacy(
    inputs: VerdictInputs,
    legacy_trace,
    *,
    rules: Tuple[VerdictRule, ...] = BASE_RULES,
) -> VerdictState:
    """Test-only shadow comparator for the characterized base boundary."""
    trace: RuleTrace = []
    state, _events = evaluate_typed_base(
        inputs, rules=rules, trace_sink=trace,
    )
    typed_trace = tuple(trace)
    expected = tuple(
        event for event in legacy_trace
        if event.rule_id in {"derive.claim_type", "derive.power_metrics"}
        or event.phase == "base"
    )
    assert_rule_trace_equal(expected, typed_trace)
    return state


def evaluate_typed_through_robustness(
    inputs: VerdictInputs,
    *,
    backtest: Optional[Mapping[str, Any]] = None,
    base_rules: Tuple[VerdictRule, ...] = BASE_RULES,
    robustness_rules: Tuple[VerdictRule, ...] = ROBUSTNESS_RULES,
) -> Tuple[VerdictState, Tuple[RuleResult, ...]]:
    """Evaluate pre-derived inputs; callers must not mutate config after derive.

    This split helper exists for migration tests.  Production-shaped callers
    should use :func:`evaluate_typed_atomic`, which preserves the legacy
    derive/evaluate timing boundary and evaluates the base ladder only once.
    """
    trace: RuleTrace = []
    base_state, base_trace = evaluate_typed_base(
        inputs, rules=base_rules, trace_sink=trace,
    )
    state, _events, _inputs = _evaluate_typed_robustness_from_base(
        inputs,
        backtest,
        base_state,
        base_trace,
        robustness_rules=robustness_rules,
        trace_sink=trace,
    )
    return state, tuple(trace)


def _evaluate_typed_robustness_from_base(
    inputs: VerdictInputs,
    backtest: Optional[Mapping[str, Any]],
    base_state: VerdictState,
    base_trace: Tuple[RuleResult, ...],
    *,
    robustness_rules: Tuple[VerdictRule, ...] = ROBUSTNESS_RULES,
    trace_sink: Optional[RuleTrace] = None,
) -> Tuple[VerdictState, Tuple[RuleResult, ...], VerdictInputs]:
    """Continue one already-evaluated atomic call through robustness."""
    if inputs.cpcv is None:
        raise RuntimeError("typed P8 robustness inputs were not derived")
    trace = trace_sink
    append_rule_result(
        trace,
        rule_id="derive.cpcv",
        phase="derive",
        status="applied",
        before=base_state,
        after=base_state,
        details={"cpcv": inputs.cpcv},
    )
    # Legacy binds gates only after the derive.cpcv append returns, then keeps
    # that exact live mapping throughout the ladder.
    inputs = replace(inputs, robustness_gates=config.ROBUSTNESS_GATES)

    eligible = base_state.verdict in ("watch", "research-supported")
    matched_rule_id = None
    final_state = base_state
    if eligible:
        for rule in robustness_rules:
            rule_inputs = _typed_robustness_inputs_for_rule(
                inputs, backtest, rule.rule_id,
            )
            candidate = rule.evaluate(rule_inputs, base_state)
            if candidate is not None:
                matched_rule_id = rule.rule_id
                final_state = candidate
                inputs = rule_inputs
                break
    append_first_match_phase(
        trace,
        phase="robustness",
        ordered_rule_ids=tuple(rule.rule_id for rule in robustness_rules),
        matched_rule_id=matched_rule_id,
        eligible=eligible,
        before=base_state,
        after=final_state,
    )
    return final_state, (), inputs


def evaluate_typed_atomic(
    claim: Any,
    backtest: Mapping[str, Any],
    holdout: Mapping[str, Any],
    synthetic: bool,
    *,
    module: Any = None,
    through_robustness: bool = False,
    through_advisory_capacity_ci: bool = False,
    through_final_decision: bool = False,
    base_rules: Tuple[VerdictRule, ...] = BASE_RULES,
    robustness_rules: Tuple[VerdictRule, ...] = ROBUSTNESS_RULES,
    trace_sink: Optional[RuleTrace] = None,
) -> Tuple[VerdictState, Tuple[RuleResult, ...], VerdictInputs]:
    """Derive and evaluate one typed P8 call without an observable config gap.

    Source containers are detached where legacy precedence permits, while the
    three configuration mappings retain legacy's bound-live-reference
    semantics.  No caller mutation may interleave these steps.
    """
    # ``None`` is an explicit no-trace mode, matching the legacy engine: no
    # diagnostic value is frozen, copied, or otherwise inspected unless the
    # caller supplied a sink. Test comparators opt in with their own list.
    working_trace = trace_sink
    inputs = VerdictInputs.derive(
        claim, backtest, holdout, synthetic, trace=working_trace,
    )
    base_state, base_trace = evaluate_typed_base(
        inputs,
        rules=base_rules,
        trace_sink=working_trace,
        derivation_already_traced=True,
    )
    if not (through_robustness or through_advisory_capacity_ci or through_final_decision):
        return base_state, base_trace, inputs
    inputs = derive_typed_robustness_inputs(inputs, claim, backtest)
    state, trace, inputs = _evaluate_typed_robustness_from_base(
        inputs,
        backtest,
        base_state,
        base_trace,
        robustness_rules=robustness_rules,
        trace_sink=working_trace,
    )
    if through_advisory_capacity_ci or through_final_decision:
        state, trace, inputs = _evaluate_typed_sequential_prefix(
            inputs, claim, backtest, state, trace, trace_sink=working_trace,
        )
        if through_final_decision:
            return _evaluate_typed_final(
                inputs, claim, backtest, module, state, trace,
                trace_sink=working_trace,
            )
        return state, trace, inputs
    return state, trace, inputs


def assert_typed_sequential_prefix_matches_legacy(
    typed_trace: Tuple[RuleResult, ...],
    legacy_trace: Any,
) -> None:
    """Test-only comparator through the capacity-CI advisory prefix."""
    expected = tuple(
        event for event in legacy_trace
        if event.rule_id in SEQUENTIAL_PREFIX_RULE_IDS
    )
    actual = tuple(
        event for event in typed_trace
        if event.rule_id in SEQUENTIAL_PREFIX_RULE_IDS
    )
    assert_rule_trace_equal(expected, actual)


def assert_typed_robustness_matches_legacy(
    inputs: VerdictInputs,
    legacy_trace,
    *,
    robustness_rules: Tuple[VerdictRule, ...] = ROBUSTNESS_RULES,
) -> VerdictState:
    """Test-only shadow comparator for CSCV derivation + robustness."""
    state, typed_trace = evaluate_typed_through_robustness(
        inputs,
        robustness_rules=robustness_rules,
    )
    expected = tuple(
        event for event in legacy_trace
        if event.rule_id == "derive.cpcv" or event.phase == "robustness"
    )
    actual = tuple(
        event for event in typed_trace
        if event.rule_id == "derive.cpcv" or event.phase == "robustness"
    )
    assert_rule_trace_equal(expected, actual)
    return state
