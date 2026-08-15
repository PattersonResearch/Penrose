"""One-shot, full-window evaluation of a frozen formulaic strategy on a reserve.

This intentionally bypasses P7: a confirmation reserve is final OOS evidence,
not another development split.  The normal/HAC calculation below is a necessary
condition only; TODO: replace/augment it with frozen Politis--White block-bootstrap
power once that deterministic policy is specified.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .. import config, stats
from . import formulaic_signal

_HAIRCUT = 0.75  # frozen policy: 25% winner's-curse haircut of discovery Sharpe
_ANNUAL_CAP = 1.5  # frozen policy: no candidate gets an easier power target above this
_ALPHA = 0.05
_POWER = 0.80
_RAW_BAR_FLOOR = 60
CANONICAL_DIRECTION_VERSION = "mean_net_return-sign-v1"
CONFIRMATION_POLICY_VERSION = "full-window-formulaic-confirmation-v1"
DENOMINATOR_FORMULA_VERSION = "monotone-confirmation-denominator-v1"
DENOMINATOR_FORMULA = (
    "max(whole_search, assigned_epoch_distinct_lineages, assigned_epoch_max_tests, "
    "cross_epoch_lineage_test_count)"
)
DISCOVERY_EFFECT_FIELDS = ("holdout_sharpe", "oos_sharpe", "full_sharpe")


def _finite(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def effective_sample_size(net, bars_per_year: float | None = None) -> tuple[float, dict]:
    """Newey--West automatic-bandwidth independent-count estimate.

    The automatic Bartlett bandwidth expands sharply for persistent paths, so a
    long overlapping holding period is not misrepresented by an ``n**(1/3)``
    short-memory cutoff.  As before, negative autocorrelation cannot create
    more independent observations than actually occurred.

    ``bars_per_year`` (optional) lets the estimator see the sampling frequency.
    Intraday returns carry PERIODIC (diurnal) dependence at a lag near the
    bars-per-day that the AR(1) plug-in -- keyed on lag-1 autocorrelation -- misses
    whenever the lag-1 term is small (e.g. a lag-24 seasonal effect with tiny lag-1
    rho).  For clearly-intraday data the Bartlett bandwidth is floored at ~1.5x the
    diurnal period so the variance-inflation sum spans a full diurnal cycle and the
    seasonal spike enters n_eff.  Daily and lower-frequency data are untouched (the
    floor is only applied at >= 4 bars/day), so every existing verdict is
    byte-identical when ``bars_per_year`` is omitted or daily-scale.
    """
    values = np.asarray(net, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 3 or (n and float(np.std(values, ddof=1)) == 0.0):
        return float(n), {"method": "newey_west_auto_bartlett", "lags": 0, "variance_inflation": 1.0}
    if not n:
        return 0.0, {"method": "newey_west_auto_bartlett", "lags": 0, "variance_inflation": None}
    centered = values - values.mean()
    denom = float(np.dot(centered, centered))
    rho1 = float(np.dot(centered[1:], centered[:-1]) / denom)
    # Andrews/Newey--West's AR(1) plug-in bandwidth for the Bartlett kernel.
    # Bound the plug-in away from one to avoid infinities, then retain up to half
    # the path: enough to see a long overlapping position while avoiding a
    # terminal lag estimate made from a single pair.
    rho = min(0.999, max(0.0, rho1))
    scale = (4.0 * rho ** 2 / max(1e-12, (1.0 - rho) ** 4)) ** (1.0 / 3.0)
    automatic = int(math.ceil(1.1447 * scale * n ** (1.0 / 3.0)))
    lags = min(n - 1, max(1, int(math.floor(n ** (1.0 / 3.0))), automatic))
    # Diurnal-seasonality bandwidth floor for clearly-intraday data only.
    seasonal_floor_lags = 0
    seasonal_window: list[int] = []
    if bars_per_year is not None and math.isfinite(bars_per_year):
        bars_per_day = float(bars_per_year) / 252.0
        if bars_per_day >= 4.0:
            seasonal_floor_lags = int(math.ceil(1.5 * bars_per_day))
            lags = min(n - 1, max(lags, seasonal_floor_lags))
            # The exact diurnal period in bar-index terms is uncertain (session gaps,
            # holidays, DST make it drift a bar or two off bars_per_day), so scan a
            # tight neighborhood for the diurnal autocorrelation peak rather than a
            # single point lag that an off-by-one would miss.
            low = max(2, int(math.floor(bars_per_day * 0.9)))
            high = min(n - 1, int(math.ceil(bars_per_day * 1.1)))
            seasonal_window = list(range(low, high + 1))
    vif = 1.0
    for lag in range(1, lags + 1):
        rho = float(np.dot(centered[lag:], centered[:-lag]) / denom)
        vif += 2.0 * (1.0 - lag / (lags + 1.0)) * rho
    # A Bartlett sum is noisy at the far lags of a finite path.  Its plug-in
    # bandwidth must not erase the plainly observed one-step persistence: the
    # AR(1) long-run variance floor is exact for an AR(1) path and conservative
    # for the block-held positions confirmation is designed to police.
    ar1_vif = (1.0 + rho1) / max(1e-12, 1.0 - rho1)
    vif = max(vif, ar1_vif)
    # Intraday seasonal-persistence floor: the Bartlett kernel down-weights the far
    # diurnal lag, so a strong lag-~bars_per_day dependence (small lag-1 rho) is only
    # partly counted by the tapered sum above.  Mirror the AR(1) floor at the diurnal
    # lag -- (1+rho_S)/(1-rho_S) is exact for a seasonal-AR(1) path -- so a diurnal
    # artifact cannot masquerade as ~n independent observations.  Positive seasonal
    # persistence only; a negative diurnal correlation never manufactures observations.
    seasonal_vif = 1.0
    if seasonal_window:
        rho_s = max(
            float(np.dot(centered[lag:], centered[:-lag]) / denom)
            for lag in seasonal_window
        )
        rho_s = min(0.999, rho_s)
        seasonal_vif = (1.0 + rho_s) / max(1e-12, 1.0 - rho_s)
        vif = max(vif, seasonal_vif)
    # Negative autocorrelation must never manufacture more observations than exist.
    vif = max(1.0, vif)
    return min(float(n), float(n / vif)), {"method": "newey_west_auto_bartlett", "lags": lags,
                                            "variance_inflation": vif,
                                            "ar1_persistence_floor": ar1_vif,
                                            "seasonal_persistence_floor": seasonal_vif,
                                            "seasonal_floor_lags": seasonal_floor_lags}


def canonical_expected_direction(value: Any) -> str:
    """Return the sole confirmation direction vocabulary.

    This is the expected sign of ``mean_net_return``.  ``two_sided`` is valid
    only when that exact value was explicitly declared by the original
    hypothesis; absence and aliases are deliberately not inferred.
    """
    text = str(value or "").strip().lower()
    if text in {"positive", "negative", "two_sided"}:
        return text
    raise ValueError(
        "expected_direction must explicitly be positive, negative, or two_sided "
        "(the expected sign of mean_net_return)"
    )


def _direction(expected_direction: Any) -> int | None:
    canonical = canonical_expected_direction(expected_direction)
    if canonical == "positive":
        return 1
    if canonical == "negative":
        return -1
    return None


def discovery_effect(discovery_decision: dict) -> dict | None:
    """The exact discovery field/value consumed by the power contract."""
    for field in DISCOVERY_EFFECT_FIELDS:
        value = _finite(discovery_decision.get(field))
        if value is not None:
            return {"field": field, "value": value}
    return None


def _discovery_sharpe(discovery_decision: dict) -> float | None:
    effect = discovery_effect(discovery_decision)
    return effect["value"] if effect is not None else None


def _policy(epoch: dict) -> dict:
    """Read a frozen epoch policy, accepting overrides only when they harden it."""
    raw = epoch.get("power_contract_epoch") if isinstance(epoch, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    alpha = _finite(raw.get("power_alpha"))
    power = _finite(raw.get("target_power"))
    haircut = _finite(raw.get("winner_curse_haircut"))
    cap = _finite(raw.get("annual_sharpe_cap"))
    try:
        raw_floor = int(raw.get("min_raw_bars", _RAW_BAR_FLOOR))
    except (TypeError, ValueError):
        raw_floor = _RAW_BAR_FLOOR
    return {"alpha": min(_ALPHA, alpha) if alpha and alpha < 1 else _ALPHA,
            "power": max(_POWER, power) if power and power < 1 else _POWER,
            "haircut": min(_HAIRCUT, haircut) if haircut else _HAIRCUT,
            "cap": min(_ANNUAL_CAP, cap) if cap else _ANNUAL_CAP,
            "min_raw_bars": max(_RAW_BAR_FLOOR, raw_floor)}


def power_contract(discovery_decision: dict, bars_per_year: float, direction: int | None,
                   epoch: dict) -> dict | None:
    """Freeze policy-calibrated power from the candidate's discovery decision only."""
    discovery = _discovery_sharpe(discovery_decision)
    if discovery is None or discovery <= 0:
        return None
    bpy = _finite(bars_per_year)
    if bpy is None or bpy <= 0:
        raise ValueError("confirmation execution did not report a positive bars_per_year")
    policy = _policy(epoch)
    delta_annual = min(policy["haircut"] * discovery, policy["cap"])
    delta_per_obs = delta_annual / math.sqrt(bpy)
    sidedness = "one-sided" if direction is not None else "two-sided"
    alpha = policy["alpha"]
    z_alpha = float(stats.norm.ppf(1.0 - alpha if direction is not None else 1.0 - alpha / 2.0))
    z_power = float(stats.norm.ppf(policy["power"]))
    required = int(math.ceil(((z_alpha + z_power) / delta_per_obs) ** 2))
    return {"discovery_sharpe": discovery, "haircut": policy["haircut"], "cap": policy["cap"],
            "delta_annual": delta_annual, "delta_per_obs": delta_per_obs, "alpha": alpha,
            "power": policy["power"], "beta": round(1.0 - policy["power"], 12), "sidedness": sidedness, "bars_per_year": bpy,
            "required_n": required, "min_raw_bars": policy["min_raw_bars"]}


def confirmation_evaluate(claim, bundle, epoch: dict, *, denominator: int,
                          discovery_decision: dict, expected_direction: str | None = None,
                          pre_registration_status: str = "derived_post_hoc",
                          context=None,
                          frozen_portfolio_window: dict | None = None,
                          _adaptive_shadow_observer: Callable | None = None) -> dict:
    """Score a strict, hash-bound confirmation executor exactly once."""
    if int(denominator) < 2:
        return {"status": "cannot_confirm",
                "reason": "deflation denominator too small to carry multiplicity"}
    provenance = getattr(claim, "data_provenance", {}) or {}
    formulaic_spec = provenance.get("formulaic_signal_spec")
    frozen_portfolio_spec = provenance.get("frozen_portfolio_spec")
    is_frozen_portfolio = isinstance(frozen_portfolio_spec, dict)
    spec = frozen_portfolio_spec if is_frozen_portfolio else formulaic_spec
    if not isinstance(spec, dict):
        return {"status": "cannot_confirm", "reason": "a frozen confirmation spec is required"}
    try:
        if is_frozen_portfolio:
            from .execution_cost import resolve_execution_cost_frac
            from .frozen_portfolio import build_module, canonical_spec, frozen_spec_hash
            if spec.get("claim_type") != "frozen_portfolio":
                return {"status": "cannot_confirm", "reason": "frozen frozen_portfolio spec is required"}
            canonical_spec(spec)
            if spec.get("frozen_spec_hash") != frozen_spec_hash(spec):
                return {"status": "cannot_confirm", "reason": "frozen_portfolio frozen_spec_hash mismatch"}
            cost, _cost_provenance = resolve_execution_cost_frac(claim)
            execution = build_module(spec, claim).run_confirmation_window(
                bundle, claim, cost,
                (frozen_portfolio_window if frozen_portfolio_window is not None else
                 {"start": epoch["start"], "end": epoch["end"]}),
            )
        else:
            if spec.get("claim_type") != "formulaic_signal":
                return {"status": "cannot_confirm", "reason": "frozen formulaic_signal spec is required"}
            cost = config.VOL_TRADE_COST["deribit_roundtrip_bps_of_vega"] / 1e4
            execution = formulaic_signal.build_module(spec, claim).run(bundle, claim, cost)
    except Exception as exc:
        return {"status": "cannot_confirm", "reason": f"confirmation execution unavailable: {type(exc).__name__}: {exc}"}
    if not isinstance(execution, dict) or not execution.get("ok"):
        reason = execution.get("reason") if isinstance(execution, dict) else "invalid executor result"
        return {"status": "cannot_confirm", "reason": str(reason or "frozen execution failed")}
    raw_net = execution["net"].dropna()
    values = np.asarray(raw_net, dtype=float)
    finite_mask = np.isfinite(values)
    values = values[finite_mask]
    finite_net = raw_net.iloc[np.flatnonzero(finite_mask)]
    observed = int(len(values))

    def finish(result: dict) -> dict:
        # Slice 5's observer is an internal, observe-only integration seam. Its
        # implementation owns the fail-soft boundary and writes outside every
        # confirmation/verdict artifact; with no configured observer this is a
        # literal no-op and the returned dict is untouched.
        if _adaptive_shadow_observer is not None:
            observed_result = _adaptive_shadow_observer(
                finite_net, result, execution, finite_mask
            )
            if isinstance(observed_result, dict):
                return observed_result
        return result

    try:
        if expected_direction is None:
            # Explicit legacy compatibility only. New runs always pass the
            # direction loaded from their canonical pre-registration.
            legacy_value = (
                spec.get("confirmation_expected_direction")
                or spec.get("pre_registered_direction")
                or spec.get("expected_direction")
                or spec.get("direction")
            )
            direction = _direction(legacy_value) if legacy_value is not None else None
            canonical_direction = (
                canonical_expected_direction(legacy_value)
                if legacy_value is not None else "two_sided"
            )
        else:
            canonical_direction = canonical_expected_direction(expected_direction)
            direction = _direction(canonical_direction)
    except ValueError as exc:
        return {"status": "cannot_confirm",
                "reason": f"confirmation direction unavailable: {exc}",
                "evaluated_observations": observed, "executed_spec": dict(spec)}
    try:
        contract = power_contract(discovery_decision, execution.get("bars_per_year"), direction, epoch)
    except Exception as exc:
        return {"status": "cannot_confirm", "reason": f"confirmation power contract unavailable: {type(exc).__name__}: {exc}",
                "evaluated_observations": observed, "executed_spec": dict(spec)}
    if contract is None:
        return {"status": "cannot_confirm", "reason": "not confirmation-ready: no frozen positive discovery effect",
                "evaluated_observations": observed, "executed_spec": dict(spec)}
    n_eff, hac = effective_sample_size(values, bars_per_year=contract["bars_per_year"])
    mds = ((float(stats.norm.ppf(1.0 - contract["alpha"] if direction is not None else 1.0 - contract["alpha"] / 2.0))
            + float(stats.norm.ppf(contract["power"]))) / math.sqrt(n_eff) * math.sqrt(contract["bars_per_year"])
           if n_eff > 0 else None)
    common = {"evaluated_observations": observed, "n_eff": round(n_eff, 6),
              "min_detectable_annual_sharpe": mds, "effective_sample_estimator": hac,
              "search_denominator": max(1, int(denominator)), "executed_spec": dict(spec), **contract}
    if observed < contract["min_raw_bars"] or n_eff < contract["required_n"]:
        return finish({"status": "underpowered", "reason": (
            f"reserve can confirm annual Sharpe >= {mds:.4f}; "
            f"candidate claimed {contract['discovery_sharpe']:.4f}"
            if mds is not None else "no finite reserve returns"
        ), **common})
    variance = float(config.DEFLATION_PRIOR.get("sr_var_prior", 0.01))
    dsr = float(stats.deflated_sharpe(values, int(denominator), variance,
                                      n_effective=n_eff))
    psr = float(stats.probabilistic_sharpe(values, n_effective=n_eff))
    mean = float(np.mean(values))
    threshold = max(float(context.policy.DSR_DECISION["kill_below_psr"]) if context else
                    float(config.DSR_DECISION["kill_below_psr"]), float(config.HOLDOUT_CONFIRM_PSR))
    if direction is not None and mean * direction <= 0:
        status = "refuted_on_reserve"
    elif math.isfinite(dsr) and dsr >= threshold and mean * (direction or 1) > 0:
        status = "confirmed"
    else:
        status = "failed_on_reserve"
    return finish({"status": status, "dsr": round(dsr, 6), "psr": round(psr, 6),
                   "oos_sharpe": stats.sharpe(values, contract["bars_per_year"]),
                   "mean_net_return": mean, "threshold": threshold,
                   "pre_registered_direction": canonical_direction,
                   "pre_registration_status": pre_registration_status, **common})
