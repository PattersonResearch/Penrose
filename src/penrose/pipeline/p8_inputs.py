"""Input freezing, typing, and isolation plumbing for the typed P8 engine."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Optional, Tuple

import numpy as np
try:
    from scipy.stats import norm
except ModuleNotFoundError:
    norm = None

from .. import config
from . import fidelity_memory
from .p8_parity import RuleTrace, VerdictState, append_rule_result


def _isolate_supported(value: Any) -> Any:
    """Detach supported mutable data without invoking user-defined hooks.

    Unknown objects are retained by identity. That is intentional: invoking an
    arbitrary ``__deepcopy__`` before the first-match ladder can preempt a legacy
    verdict whose earlier rule would never inspect that object.
    """
    if isinstance(value, np.ndarray):
        return value.copy()
    if type(value) is list:
        return [_isolate_supported(item) for item in value]
    if type(value) is tuple:
        return tuple(_isolate_supported(item) for item in value)
    if type(value) is dict:
        return {
            _isolate_supported(key): _isolate_supported(item)
            for key, item in value.items()
        }
    if type(value) is set:
        return {_isolate_supported(item) for item in value}
    if type(value) is frozenset:
        return frozenset(_isolate_supported(item) for item in value)
    if type(value) is bytearray:
        return bytearray(value)
    if type(value) is memoryview:
        try:
            return memoryview(bytes(value))
        except ValueError:
            # A released view can still be formatted/retained by legacy but no
            # longer exposes mutable bytes. Preserve its identity rather than
            # turning a completed rule match into a snapshot-time exception.
            return value
    return value


def _isolated_mapping(
    value: Mapping[str, Any],
    *,
    consumed_keys: Optional[Tuple[str, ...]] = None,
) -> Mapping[str, Any]:
    """Detach a rule-consumed mapping while retaining each value's exact type.

    The top-level dict is read-only. Supported nested values retain their
    original concrete types because truthiness, comparisons, native exceptions,
    and repr are part of legacy behavior. Unknown objects retain identity and
    are inspected only if normal rule precedence reaches them.
    """
    if consumed_keys is None:
        detached = {
            key: _isolate_supported(item)
            for key, item in value.items()
        }
    else:
        detached = {
            key: _isolate_supported(value[key])
            for key in consumed_keys
            if key in value
        }
    return MappingProxyType(detached)


def _isolated_optional_rule_mapping(value: Any, consumed_keys: Tuple[str, ...]) -> Any:
    """Isolate ordinary dict inputs without probing unknown mapping-like objects early."""
    if type(value) is dict:
        return _isolated_mapping(value, consumed_keys=consumed_keys)
    return value


def _typed_genuine_cscv_pbo(candidate_oos_series, cpcv: Mapping[str, Any]):
    """Independent typed implementation of the characterized CSCV-PBO derivation."""
    if not candidate_oos_series:
        return None
    family = (
        list(candidate_oos_series.values())
        if isinstance(candidate_oos_series, dict)
        else list(candidate_oos_series)
    )
    if len(family) < 2:
        return None
    values = []
    for series in family:
        try:
            array = [
                float(item) for item in series
                if item is not None and not math.isnan(float(item))
            ]
        except (TypeError, ValueError):
            return None
        values.append(array)
    if not values or len({len(value) for value in values}) != 1 or len(values[0]) < 10:
        return None
    splits = cpcv.get("splits") or []
    n_groups = int(cpcv.get("n_groups") or 0)
    if not splits or n_groups < 2:
        return None
    n_values = len(values[0])
    groups = [list(group) for group in np.array_split(range(n_values), n_groups)]
    logits = []
    for split in splits:
        test_groups = set(split.get("test_groups") or [])
        test_idx = [
            index
            for group_number, group in enumerate(groups)
            if group_number in test_groups
            for index in group
        ]
        train_idx = [
            index
            for group_number, group in enumerate(groups)
            if group_number not in test_groups
            for index in group
        ]
        if not test_idx or not train_idx:
            continue
        in_sample_scores = [
            sum(value[index] for index in train_idx) / len(train_idx)
            for value in values
        ]
        best = max(
            range(len(in_sample_scores)),
            key=lambda index: (in_sample_scores[index], -index),
        )
        oos_scores = [
            sum(value[index] for index in test_idx) / len(test_idx)
            for value in values
        ]
        rank = 1 + sum(score < oos_scores[best] for score in oos_scores)
        percentile = rank / (len(oos_scores) + 1.0)
        if 0.0 < percentile < 1.0:
            logits.append(math.log(percentile / (1.0 - percentile)))
    if not logits:
        return None
    return round(sum(1 for value in logits if value < 0.0) / len(logits), 4)


@dataclass(frozen=True)
class VerdictInputs:
    """Exact base-P8 values for one atomic typed-engine evaluation.

    Raw values intentionally remain raw.  In particular, NaN stays truthy,
    ``None`` OOS counts are not normalized for the minimum-data comparison, and
    an explicit ``three_fold=None`` remains invalid.  W8 is a parity migration,
    not an input-cleaning change. Pre-bound source references remain raw until
    the rule that consumes them is reached; that rule evaluates the exact live
    source in legacy operand order. Unknown objects retain legacy identity
    semantics, so no eager copy can preempt first-match precedence or hide a
    hook mutation from a later operand or rule.

    Configuration mappings are deliberately *not* snapshots.  Legacy binds
    those mappings once and then reads them live as the ordered ladder runs;
    retained input objects can therefore mutate a later threshold.  Callers
    must treat source derivation and evaluation as one atomic engine call and
    must not mutate configuration in the artificial gap exposed by the
    migration's lower-level test helpers.
    """

    holdout: Mapping[str, Any]
    synthetic: bool
    dsr: Any
    edge_t: Any
    folds: Any
    claim_type: str
    is_predictive_regression: bool
    is_factor_spanning: bool
    is_relative_sharpe: bool
    is_cross_sectional_sort: bool
    is_event_study: bool
    is_forecast_skill: bool
    is_relationship_signal: bool
    is_non_trading_deterministic: bool
    n_oos_raw: Any
    mde_ic: Any
    mde_sharpe_ann: Any
    power_sufficient: bool
    score: Any
    three_fold_power: Any
    min_fold_t: Any
    decision_band: Mapping[str, Any]
    power_config: Mapping[str, Any]
    capacity_usd: Any = None
    bootstrap: Any = None
    permutation: Any = None
    regime: Any = None
    declared_regime: Any = None
    walk_forward: Any = None
    cpcv: Optional[Mapping[str, Any]] = None
    parameter_fragility: Any = None
    robustness_gates: Optional[Mapping[str, Any]] = None
    tail: Any = None
    tail_risk_gate: Any = None
    tail_asymmetric: Optional[bool] = None
    source_type: Any = None
    unanchored: Optional[bool] = None
    fidelity_provenance: Optional[str] = None
    measured_costs: Optional[bool] = None
    execution_evidence: Optional[str] = None
    provided_series_provenance: Optional[str] = None
    post_sample: Any = None
    post_sample_config: Any = None
    cost_sensitivity: Any = None
    cost_sensitivity_gate: Any = None
    cost_contingency: Any = None
    least_liquid_robustness: Any = None
    capacity_ci: Any = None
    metric_psr: Any = None
    metric_dsr: Any = None
    metric_edge_t: Any = None
    metric_holdout: Any = None
    n_oos_power: Any = None
    bars_per_year: Any = None
    metric_bootstrap: Any = None
    metric_permutation: Any = None
    metric_regime: Any = None
    metric_parameter_fragility: Any = None
    metric_cpcv: Any = None
    metric_tail: Any = None
    metric_folds: Any = None
    metric_declared_regime: Any = None
    metric_min_fold_t: Any = None

    @classmethod
    def derive(
        cls,
        claim: Any,
        backtest: Mapping[str, Any],
        holdout: Mapping[str, Any],
        synthetic: bool,
        *,
        trace: Optional[RuleTrace] = None,
    ) -> "VerdictInputs":
        """Repeat legacy base derivation in its original evaluation order."""
        psr = backtest.get("psr", 0.0) or 0.0
        dsr = backtest.get("dsr", 0.0) or 0.0
        edge_t = backtest.get("edge_t") or 0.0
        folds = backtest.get("three_fold", {})
        capacity_usd = backtest.get("capacity_usd")
        # Legacy binds this mapping before claim classification.  Keep the
        # reference itself: an in-place classifier side effect is visible, but
        # replacing config.DSR_DECISION does not retarget the bound mapping.
        decision_band = config.DSR_DECISION
        claim_type = str(backtest.get("claim_type") or "")
        if not claim_type:
            try:
                claim_type = fidelity_memory.classify_claim_type(claim)
            except Exception:  # noqa: BLE001 - exact legacy fail-closed fallback
                claim_type = "trading_strategy"
        derive_state = VerdictState(None, None, ())
        append_rule_result(
            trace,
            rule_id="derive.claim_type",
            phase="derive",
            status="applied",
            before=derive_state,
            after=derive_state,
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
            is_predictive_regression or is_factor_spanning or is_relative_sharpe
            or is_cross_sectional_sort
            or is_event_study or is_forecast_skill or is_relationship_signal
        )

        # POWER is bound after classification and likewise remains live for the
        # rest of this atomic evaluation.
        power_config = config.POWER
        n_oos_power = backtest.get("n_oos", 0) or 0
        mde_ic = (
            round(
                power_config["z_certify"] / math.sqrt(max(2, n_oos_power)), 4,
            )
            if n_oos_power >= 2 else None
        )
        bars_per_year = backtest.get("bars_per_year") or 0.0
        mde_sharpe_ann = (
            round(mde_ic * math.sqrt(bars_per_year), 3)
            if (mde_ic and bars_per_year) else None
        )
        power_sufficient = bool(
            mde_ic is not None
            and mde_ic <= power_config["realistic_ic_floor"]
        )
        score = dsr
        fold_ns = folds.get("fold_n") or []
        observed_ic = backtest.get("per_trade_sharpe")
        try:
            observed_ic = float(observed_ic)
        except (TypeError, ValueError):
            observed_ic = None
        ic_ref = power_config["realistic_ic_floor"]
        three_fold_power = (
            math.prod(
                _typed_require_scipy("P8 three-fold power").cdf(
                    ic_ref * math.sqrt(n)
                )
                for n in fold_ns
            )
            if len(fold_ns) == 3 and all(n >= 5 for n in fold_ns)
            else None
        )
        min_fold_t = folds.get("min_fold_t")
        append_rule_result(
            trace,
            rule_id="derive.power_metrics",
            phase="derive",
            status="applied",
            before=derive_state,
            after=derive_state,
            details={
                "mde_ic": mde_ic,
                "mde_sharpe_ann": mde_sharpe_ann,
                "power_sufficient": power_sufficient,
                "three_fold_power": three_fold_power,
                "min_fold_t": min_fold_t,
            },
        )
        # Legacy reads n_oos again at the base comparison.  Capturing that raw
        # value keeps None/falsey/NaN behavior distinct from n_oos_power.
        n_oos_raw = backtest.get("n_oos", 0)
        return cls(
            # These are pre-bound raw references, matching legacy. Each base
            # rule snapshots only its own consumed values when it is reached,
            # after every earlier rule hook has run.
            holdout=holdout,
            synthetic=synthetic,
            dsr=dsr,
            edge_t=edge_t,
            folds=folds,
            claim_type=claim_type,
            is_predictive_regression=is_predictive_regression,
            is_factor_spanning=is_factor_spanning,
            is_relative_sharpe=is_relative_sharpe,
            is_cross_sectional_sort=is_cross_sectional_sort,
            is_event_study=is_event_study,
            is_forecast_skill=is_forecast_skill,
            is_relationship_signal=is_relationship_signal,
            is_non_trading_deterministic=is_non_trading_deterministic,
            n_oos_raw=n_oos_raw,
            mde_ic=mde_ic,
            mde_sharpe_ann=mde_sharpe_ann,
            power_sufficient=power_sufficient,
            score=dsr,
            three_fold_power=three_fold_power,
            min_fold_t=min_fold_t,
            decision_band=decision_band,
            power_config=power_config,
            capacity_usd=capacity_usd,
            metric_psr=psr,
            metric_dsr=dsr,
            metric_edge_t=edge_t,
            metric_holdout=holdout,
            metric_folds=folds,
            metric_min_fold_t=min_fold_t,
            n_oos_power=n_oos_power,
            bars_per_year=bars_per_year,
        )


def derive_typed_robustness_inputs(
    inputs: VerdictInputs,
    claim: Any,
    backtest: Mapping[str, Any],
) -> VerdictInputs:
    """Derive robustness snapshots only after typed base evaluation succeeds."""
    bootstrap = backtest.get("bootstrap") or {}
    permutation = backtest.get("permutation") or {}
    regime = backtest.get("regime") or {}
    parameter_fragility = backtest.get("parameter_fragility") or {}
    declared_regime = (
        regime.get("declared_regime")
        or getattr(claim, "declared_regime", None)
    )
    cpcv_mutable = dict(backtest.get("cpcv") or {})
    pbo = _typed_genuine_cscv_pbo(
        backtest.get("cpcv_candidate_oos_series"), cpcv_mutable,
    )
    if pbo is not None:
        cpcv_mutable["pbo"] = pbo
    # Keep the pre-event raw references. Legacy emits derive.cpcv before it
    # binds ROBUSTNESS_GATES or consumes these mappings; an append hook may
    # mutate the already-bound mappings in place. Isolation therefore happens
    # only after the event has been appended.
    return replace(
        inputs,
        bootstrap=bootstrap,
        permutation=permutation,
        regime=regime,
        declared_regime=declared_regime,
        # Legacy does not read walk_forward until rule 5 is actually reached.
        # Keep a placeholder here; atomic evaluation binds the raw value at
        # that exact precedence point, and final metrics perform their own
        # separate fresh read.
        walk_forward=None,
        cpcv=cpcv_mutable,
        parameter_fragility=parameter_fragility,
        robustness_gates=None,
        metric_bootstrap=bootstrap,
        metric_permutation=permutation,
        metric_regime=regime,
        metric_declared_regime=declared_regime,
        metric_parameter_fragility=parameter_fragility,
        metric_cpcv=cpcv_mutable,
    )


def _typed_robustness_inputs_for_rule(
    inputs: VerdictInputs,
    backtest: Optional[Mapping[str, Any]],
    rule_id: str,
) -> VerdictInputs:
    """Expose the exact live mapping when the next robustness rule is reached."""
    if rule_id == "robustness.walk_forward_drift":
        return replace(
            inputs,
            walk_forward=(
                backtest.get("walk_forward")
                if backtest is not None else inputs.walk_forward
            ),
        )
    return inputs


def _typed_require_scipy(feature: str):
    if norm is None:
        raise RuntimeError(f"pip install scipy required for {feature}")
    return norm


def _typed_base_inputs_for_rule(
    inputs: VerdictInputs,
    rule_id: str,
) -> VerdictInputs:
    """Expose only legacy-bound raw values when the next base rule is reached.

    A rule must evaluate operands in legacy order against the same live source:
    an earlier operand hook can mutate a later sibling inside that rule.
    """
    return inputs
