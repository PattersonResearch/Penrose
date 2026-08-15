"""penrose eval suite — planted strategies with KNOWN-correct verdicts.

Ground truth for a falsification engine. We feed strategies whose answer we already
know and assert penrose's verdict. Two jobs:
  1. Runtime-loop proof: penrose actually DISCRIMINATES signal from overfit (not just
     internally consistent — correct on cases where we know the truth).
  2. Dev-loop regression net: every bug we find becomes a new case here, so it can
     never silently come back.

Deterministic: fixed seeds, and the DSR trial count is pinned (no dependence on the
global ledger) so a verdict is a function of the strategy alone.

Run:  make eval     (or: PYTHONPATH=src:. python scripts/eval_suite.py)
Exit code 1 on any FAIL — loop-friendly, same contract as `make verify`.
"""
from __future__ import annotations

import sys
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from penrose.pipeline import p7_backtest as P7   # noqa: E402 (self-adds harness path)
from penrose.pipeline import run as RUN          # noqa: E402
from penrose.pipeline import fidelity_memory     # noqa: E402
from penrose.pipeline import robustness as R     # noqa: E402
from penrose.pipeline import stages              # noqa: E402
from penrose.pipeline import event_market        # noqa: E402
from penrose.pipeline import predictive_regression  # noqa: E402
from penrose.pipeline import factor_spanning     # noqa: E402
from penrose.pipeline import cross_sectional_sort  # noqa: E402
from penrose.pipeline import event_study         # noqa: E402
from penrose.pipeline import forecast_skill      # noqa: E402
from penrose.pipeline import formulaic_signal    # noqa: E402
from penrose.pipeline import cross_sectional_alpha  # noqa: E402
from penrose.pipeline import provided_series     # noqa: E402
from penrose.data.contract import DataBundle, Series  # noqa: E402
from penrose.data.event_market import EventMarketPanel  # noqa: E402
from penrose.pipeline.event_market_backtest import run_event_market_backtest  # noqa: E402
from penrose.brain import Claim                  # noqa: E402
from penrose import config                       # noqa: E402
from penrose import evidence_cards               # noqa: E402
from penrose import corpus                       # noqa: E402

# --- isolation: pin the trial count so a verdict depends only on the strategy ------- #
_REAL_TRIAL_STATS = P7._trial_stats          # keep the real one for the A-004/C1 tests
P7._trial_stats = lambda *a, **k: (1, 0.0)   # pin (now takes family, strategy, generation_source)

BPY = 365.0 / 5.0           # bars/year for a 5-day hold (realistic, not daily)


def _claim() -> Claim:
    return Claim(claim_id="eval", statement="eval planted strategy", mechanism="",
                 scope="", horizon="", source_id="eval", source_span="",
                 claimed_metric_quote="", applicable_strategy_class="eval")


class _EvalModule:
    __strategy_class__ = "eval"
    __module_id__ = "eval"


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2023-01-01", periods=n, freq="D")


def _verdict(result):
    claim_type = None
    if isinstance(result, dict):
        net = result["net"]
        positions = result["positions"]
        bars_per_year = result["bars_per_year"]
        spec = result.get("_spec")
        module = result.get("_module")
        claim_type = result.get("_claim_type")
    elif isinstance(result, tuple):
        net, positions, bars_per_year = result[:3]
        spec = None
        # In-package deterministic-executor eval fixtures: leave module unset so the
        # execution-typing quarantine stays inert (these are reviewed executors, not
        # opaque untrusted nets). The quarantine is exercised by its own dedicated tests.
        module = None
    else:
        net = result
        positions = pd.Series(1.0, index=net.index)
        bars_per_year = BPY
        spec = None
        module = None
        claim_type = None
    bt = P7.run_backtest(
        "eval", net, positions, bars_per_year, log=False,
        declared_grid_size=P7.declared_grid_size(spec))
    if claim_type:
        bt["claim_type"] = claim_type
    if isinstance(result, dict):
        for key in ("event_market", "cost_provenance", "capacity_provenance"):
            if key in result:
                bt[key] = result[key]
    dec = stages.p8_verdict(
        _claim(), bt, {}, synthetic=False, module=module,
    )
    if spec and module is not None and dec.verdict in ("watch", "research-supported"):
        bt["parameter_fragility"] = R.parameter_fragility(
            module, None, _claim(), 0.0, spec, P7.OOS_FRAC)
        dec = stages.p8_verdict(
            _claim(), bt, {}, synthetic=False, module=module,
        )
    return dec, bt


# --- planted strategies (deterministic given the seed) ------------------------------ #
def build_overfit(rng):
    """Strong in-sample, dead out-of-sample -> the classic overfit. Must KILL."""
    n = 200
    v = np.empty(n)
    cut = int(n * 0.5)                       # the IS window
    v[:cut] = rng.normal(0.015, 0.006, cut)  # strong IS edge
    v[cut:] = rng.normal(0.0, 0.012, n - cut)  # dead OOS
    return pd.Series(v, index=_idx(n))


def build_robust(rng):
    """Persistent, uniform edge across time AND regimes. Must SURVIVE (watch)."""
    n = 220
    v = rng.normal(0.0035, 0.008, n)   # realistic daily edge -> plausible annualized Sharpe (~3-4)
    return pd.Series(v, index=_idx(n))


def build_regime_fragile(rng):
    """Edge lives almost entirely on weekends; weekdays barely positive. Strong enough
    to pass 3-fold + OOS (reach a survivor verdict), then the regime lens must KILL it."""
    n = 240
    idx = _idx(n)
    v = rng.normal(0.002, 0.007, n)          # weekdays: barely positive (more noise -> ceiling headroom)
    wknd = idx.dayofweek >= 5
    v[wknd] = rng.normal(0.048, 0.010, int(wknd.sum()))  # weekends: big edge (headroom below ceiling)
    return pd.Series(v, index=idx)


def build_random(rng):
    """Zero-mean noise — no edge at all. Must KILL."""
    n = 200
    return pd.Series(rng.normal(0.0, 0.011, n), index=_idx(n))


def build_thin(rng):
    """Too few trades to trust any verdict. Must be insufficient_data."""
    n = 20
    return pd.Series(rng.normal(0.012, 0.01, n), index=_idx(n))


def _normal_cdf(z: float) -> float:
    import math

    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def _normal_bracket_prob(underlying, strike_low, strike_high, params):
    del params
    mu = float(underlying["mu"])
    sigma = float(underlying["sigma"])
    return _normal_cdf((strike_high - mu) / sigma) - _normal_cdf((strike_low - mu) / sigma)


def _event_market_panel(n: int, *, entry_offset: float) -> EventMarketPanel:
    strike_low, strike_high = -0.5, 1.0
    prob = _normal_bracket_prob({"mu": 0.0, "sigma": 1.0}, strike_low, strike_high, {})
    rows = []
    wins_per_10 = int(round(prob * 10))
    for i in range(n):
        decision = pd.Timestamp("2023-01-01", tz="UTC") + pd.Timedelta(days=i)
        rows.append({
            "event_id": f"eval-bracket-{i:03d}",
            "decision_time": decision,
            "close_time": decision + pd.Timedelta(hours=12),
            "strike_low": strike_low,
            "strike_high": strike_high,
            "entry_price": max(0.01, min(0.99, prob + entry_offset)),
            "outcome": 1 if (i % 10) < wins_per_10 else 0,
            "underlying": {"mu": 0.0, "sigma": 1.0},
        })
    return EventMarketPanel("eval_event_market", pd.DataFrame(rows), "planted-eval")


def build_event_market_calibrated(rng):
    """Model equals truth and entry is underpriced. Must reach a survivor verdict."""
    del rng
    out = run_event_market_backtest(
        _event_market_panel(260, entry_offset=-0.18),
        _normal_bracket_prob,
        min_ev=0.05,
        max_price=0.80,
        kelly_fraction=0.75,
        size_cap=1.0,
    )
    return out


def build_event_market_noedge(rng):
    """Model equals market price everywhere. Zero Kelly size means no survivor."""
    del rng
    out = run_event_market_backtest(
        _event_market_panel(260, entry_offset=0.0),
        _normal_bracket_prob,
        min_ev=0.0,
        max_price=0.99,
        kelly_fraction=1.0,
        size_cap=1.0,
    )
    return out


def _overpriced_model(underlying, strike_low, strike_high, params):
    del underlying, strike_low, strike_high, params
    return 0.90  # systematically OVERestimates the bracket probability


def build_event_market_losing(rng):
    """M-4: exercise the bracket KILL branch. The model overestimates, so it BUYS (nonzero Kelly size)
    brackets priced ABOVE their true value; the outcomes lose. Trades ARE taken and the edge is
    negative — so this must reach `kill`, unlike the no-edge case which takes no trades."""
    del rng
    out = run_event_market_backtest(
        _event_market_panel(260, entry_offset=0.10),  # entry ~0.63, above the true ~0.53 value (milder, plausible loss)
        _overpriced_model,
        min_ev=0.05, max_price=0.90, kelly_fraction=0.75, size_cap=1.0,
    )
    return out


def _event_market_table(path: Path, n: int, *, entry_offset: float) -> None:
    strike_low, strike_high = -0.5, 1.0
    prob = _normal_bracket_prob({"mu": 0.0, "sigma": 1.0}, strike_low, strike_high, {})
    wins_per_10 = int(round(prob * 10))
    rows = []
    for i in range(n):
        decision = pd.Timestamp("2023-01-01", tz="UTC") + pd.Timedelta(days=i)
        rows.append({
            "event_id": f"eval-param-bracket-{i:03d}",
            "decision_time": decision.isoformat(),
            "close_time": (decision + pd.Timedelta(hours=12)).isoformat(),
            "strike_low": strike_low,
            "strike_high": strike_high,
            "entry_price": max(0.01, min(0.99, prob + entry_offset)),
            "outcome": 1 if (i % 10) < wins_per_10 else 0,
            "underlying": json.dumps({"mu": 0.0, "sigma": 1.0}),
            "underlying_time": decision.isoformat(),
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def _event_market_param_module(param_grid: dict) -> dict:
    digest = hashlib.sha256(json.dumps(param_grid, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    tmp = Path(tempfile.gettempdir()) / f"penrose_eval_param_{digest}.csv"
    _event_market_table(tmp, 260, entry_offset=-0.18)
    spec = {
        "module_id": "eval_event_market_param",
        "strategy_class": "eval_event_market_param",
        "claim_type": "event_market_strategy",
        "event_market": {"path": str(tmp), "name": "eval_param_brackets"},
        "pricing_model": {"family": "normal_bracket"},
        "entry": {"min_ev": 0.05, "max_price": 0.80, "kelly_fraction": 0.75, "size_cap": 1.0},
        "param_grid": param_grid,
    }
    claim = _claim()
    claim.applicable_strategy_class = "eval_event_market_param"
    module = event_market.build_module(spec, claim)
    out = module.run(None, claim, 0.0)
    out["_module"] = module
    out["_spec"] = spec
    return out


def build_event_market_param_stable(rng):
    """Declared grid keeps the bracket edge across nearby entry thresholds. Must survive."""
    del rng
    return _event_market_param_module({"min_ev": [0.01, 0.03, 0.05, 0.07]})


def build_event_market_param_fragile(rng):
    """Edge trades only at the declared threshold; higher thresholds produce no positive OOS edge."""
    del rng
    return _event_market_param_module({"min_ev": [0.05, 0.25, 0.30, 0.35]})


def _weather_tail_table(
    n_days: int,
    *,
    p_close: float,
    realized_freq: float,
    volume: float,
    open_interest,
    cities: list[str] | None = None,
) -> pd.DataFrame:
    cities = cities or ["NYC", "BOS", "CHI", "DAL", "DEN", "LAX", "MIA", "SEA", "ATL", "PHL", "PHX", "DCA"]
    period = 200
    threshold = int(round(realized_freq * period))
    rows = []
    for day in range(n_days):
        close = pd.Timestamp("2023-01-01", tz="UTC") + pd.Timedelta(days=day)
        for j, city in enumerate(cities):
            oi = open_interest(day, j, city) if callable(open_interest) else open_interest
            outcome = 1 if ((day * 17 + j * 29) % period) < threshold else 0
            rows.append({
                "ticker": f"KXWEATHER-{city}-{day:04d}",
                "city": city,
                "close_date": close.isoformat(),
                "p_close": p_close,
                "outcome": outcome,
                "volume": volume,
                "open_interest": oi,
                "is_tail": True,
                "underlying_time": close.isoformat(),
            })
    return pd.DataFrame(rows)


def _weather_tail_result(
    table: pd.DataFrame,
    *,
    capacity_frac: float = 0.10,
    max_pair_gross: float = 0.20,
    portfolio_notional: float = 1000.0,
) -> dict:
    digest = hashlib.sha256(pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes()).hexdigest()[:12]
    tmp = Path(tempfile.gettempdir()) / f"penrose_eval_weather_tail_{digest}.csv"
    table.to_csv(tmp, index=False)
    spec = {
        "module_id": "eval_kalshi_weather_tail_fade",
        "strategy_class": "kalshi_weather_tail_fade",
        "claim_type": "event_market_strategy",
        "primitive": "kalshi_weather_tail_fade",
        "event_market": {"path": str(tmp), "name": "eval_weather_tail"},
        "entry": {
            "fee_coeff": 0.07,
            "capacity_frac": capacity_frac,
            "max_pair_gross": max_pair_gross,
            "high_corr_pair": ["NYC", "BOS"],
            "portfolio_notional": portfolio_notional,
        },
    }
    claim = _claim()
    claim.applicable_strategy_class = "kalshi_weather_tail_fade"
    module = event_market.build_module(spec, claim)
    out = module.run(None, claim, 0.0)
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "event_market_strategy"
    return out


def build_weather_tail_fade_real(rng):
    """EXP-2 planted REAL: tail brackets are overpriced; capacity-constrained Sharpe stays plausible."""
    del rng
    return _weather_tail_result(
        _weather_tail_table(420, p_close=0.025, realized_freq=0.015, volume=100.0, open_interest=100.0)
    )


def build_weather_tail_fade_null(rng):
    """EXP-2 planted NULL: prices match realized frequencies; measured fees erase the edge."""
    del rng
    return _weather_tail_result(
        _weather_tail_table(420, p_close=0.025, realized_freq=0.025, volume=100.0, open_interest=100.0)
    )


def build_weather_tail_fade_capacity_teeth(rng):
    """EXP-2 capacity teeth: same edge, but near-zero OI leaves too few executable daily bars."""
    del rng
    def oi(day, _j, _city):
        return 100.0 if day < 40 else 0.0
    return _weather_tail_result(
        _weather_tail_table(420, p_close=0.025, realized_freq=0.015, volume=100.0, open_interest=oi)
    )


def build_weather_tail_fade_provided_series_refusal(rng):
    """EXP-2 provided-series refusal: strong supplied returns stay provenance-capped."""
    net = pd.Series(rng.normal(0.0035, 0.008, 240), index=_idx(240), name="hold_no_pnl_net")
    return {
        "net": net,
        "positions": pd.Series(1.0, index=net.index),
        "bars_per_year": 252.0,
        "_claim_type": "provided_series_statistic",
        "_module": provided_series,
        "_spec": {
            "claim_type": "provided_series_statistic",
            "inputs": ["hold_no_pnl_net"],
            "module_id": "eval_weather_tail_provided_series",
        },
    }


def _predictive_regression_result(x: pd.Series, y: pd.Series, *, horizon: int = 5) -> dict:
    spec = {
        "module_id": "eval_predictive_regression",
        "strategy_class": "predictive_regression",
        "claim_type": "predictive_regression",
        "inputs": ["predictor", "target"],
        "predictor": "predictor",
        "target": "target",
        "horizon": horizon,
        "estimator": "single_predictor_ols_covariance_sign",
    }
    claim = _claim()
    claim.applicable_strategy_class = "predictive_regression"
    module = predictive_regression.build_module(spec, claim)
    bundle = DataBundle(series={
        "predictor": Series("predictor", x, "planted-eval", "z"),
        "target": Series("target", y, "planted-eval", "z"),
    })
    out = module.run(bundle, claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "predictive_regression"
    return out


def _target_from_aligned(aligned_y: np.ndarray, horizon: int, rng) -> np.ndarray:
    del rng
    return np.concatenate([np.full(horizon, 0.0), aligned_y[:-horizon]])


def build_predictive_regression_null(rng):
    """Unrelated predictor and target: must not certify."""
    n, h = 5000, 5
    idx = _idx(n)
    x = rng.normal(0.0, 1.0, n)
    aligned_y = rng.normal(0.0, 1.0, n)
    y = _target_from_aligned(aligned_y, h, rng)
    return _predictive_regression_result(pd.Series(x, index=idx), pd.Series(y, index=idx), horizon=h)


def build_predictive_regression_real(rng):
    """Genuine lead relationship with adequate sample: must survive."""
    n, h = 5000, 5
    idx = _idx(n)
    x = rng.normal(0.0, 1.0, n)
    eps = rng.normal(0.0, 1.0, n)
    aligned_y = 0.45 * x + 0.55 * eps
    y = _target_from_aligned(aligned_y, h, rng)
    return _predictive_regression_result(pd.Series(x, index=idx), pd.Series(y, index=idx), horizon=h)


def build_predictive_regression_is_only(rng):
    """Strong IS fit, no OOS predictive survival: must kill.

    N is sized so that after non-overlapping h-sampling (~N/h emitted obs) the OOS segment still
    carries enough independent observations for the engine to CONFIDENTLY reject an OOS edge and
    kill (in_sample_only) rather than fall back to underpowered."""
    n, h = 25000, 5
    idx = _idx(n)
    x = rng.normal(0.0, 1.0, n)
    cut = int((n - h) * P7.IS_FRAC)
    aligned_y = rng.normal(0.0, 1.0, n)
    aligned_y[:cut] = 0.75 * x[:cut] + 0.25 * rng.normal(0.0, 1.0, cut)
    y = _target_from_aligned(aligned_y, h, rng)
    return _predictive_regression_result(pd.Series(x, index=idx), pd.Series(y, index=idx), horizon=h)


def _factor_spanning_result(candidate: pd.Series, b1: pd.Series, b2: pd.Series) -> dict:
    spec = {
        "module_id": "eval_factor_spanning",
        "strategy_class": "factor_spanning",
        "claim_type": "factor_spanning",
        "inputs": ["candidate", "b1", "b2"],
        "candidate_factor": "candidate",
        "benchmark_set": "ff3",
        "benchmark_factors": ["b1", "b2"],
        "estimator": "multivariate_ols_is_frozen_betas",
    }
    claim = _claim()
    claim.applicable_strategy_class = "factor_spanning"
    module = factor_spanning.build_module(spec, claim)
    bundle = DataBundle(series={
        "candidate": Series("candidate", candidate, "planted-eval", "ret"),
        "b1": Series("b1", b1, "planted-eval", "ret"),
        "b2": Series("b2", b2, "planted-eval", "ret"),
    })
    out = module.run(bundle, claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "factor_spanning"
    return out


def build_factor_spanning_null(rng):
    """Spanned factor, true alpha zero: must not certify."""
    n = 5000
    idx = _idx(n)
    b1 = rng.normal(0.0, 0.01, n)
    b2 = rng.normal(0.0, 0.01, n)
    eps = rng.normal(0.0, 0.002, n)
    candidate = 0.3 * b1 + 0.2 * b2 + eps
    return _factor_spanning_result(
        pd.Series(candidate, index=idx),
        pd.Series(b1, index=idx),
        pd.Series(b2, index=idx),
    )


def build_factor_spanning_real(rng):
    """Genuine benchmark-net alpha with adequate sample: must survive."""
    n = 5000
    idx = _idx(n)
    b1 = rng.normal(0.0, 0.01, n)
    b2 = rng.normal(0.0, 0.01, n)
    eps = rng.normal(0.0, 0.002, n)
    candidate = 0.00045 + 0.3 * b1 + 0.2 * b2 + eps   # plausible-magnitude alpha (annualized Sharpe ~4)
    return _factor_spanning_result(
        pd.Series(candidate, index=idx),
        pd.Series(b1, index=idx),
        pd.Series(b2, index=idx),
    )


def build_factor_spanning_is_only(rng):
    """Alpha appears in IS only and vanishes OOS: must kill."""
    n = 20000
    idx = _idx(n)
    b1 = rng.normal(0.0, 0.01, n)
    b2 = rng.normal(0.0, 0.01, n)
    eps = rng.normal(0.0, 0.002, n)
    cut = int(n * P7.IS_FRAC)
    alpha = np.zeros(n)
    alpha[:cut] = 0.0012
    candidate = alpha + 0.3 * b1 + 0.2 * b2 + eps
    return _factor_spanning_result(
        pd.Series(candidate, index=idx),
        pd.Series(b1, index=idx),
        pd.Series(b2, index=idx),
    )


def _write_panel_table(path: Path, data: pd.DataFrame) -> None:
    out = data.copy()
    out.insert(0, "date", out.index.astype(str))
    out.to_csv(path, index=False)


def _cross_sectional_sort_result(returns: pd.DataFrame, characteristic: pd.DataFrame) -> dict:
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(returns.fillna(0.0), index=True).values.tobytes()
        + pd.util.hash_pandas_object(characteristic.fillna(0.0), index=True).values.tobytes()
    ).hexdigest()[:12]
    ret_path = Path(tempfile.gettempdir()) / f"penrose_eval_css_returns_{digest}.csv"
    char_path = Path(tempfile.gettempdir()) / f"penrose_eval_css_char_{digest}.csv"
    _write_panel_table(ret_path, returns)
    _write_panel_table(char_path, characteristic)
    spec = {
        "module_id": "eval_cross_sectional_sort",
        "strategy_class": "cross_sectional_sort",
        "claim_type": "cross_sectional_sort",
        "panel_inputs": {
            "returns": {"path": str(ret_path), "survivorship": "corrected", "name": "returns"},
            "characteristic": {"path": str(char_path), "name": "characteristic"},
        },
        "characteristic": "synthetic characteristic",
        "n_buckets": 10,
        "rebalance": "ME",
        "hold": "1M",
        "min_names": 40,
        "estimator": "characteristic_sorted_top_minus_bottom",
    }
    claim = _claim()
    claim.applicable_strategy_class = "cross_sectional_sort"
    module = cross_sectional_sort.build_module(spec, claim)
    out = module.run(None, claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "cross_sectional_sort"
    return out


def _cross_sectional_panels(rng, *, kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_months, n_names = (4200 if kind == "is_only" else 420), 80
    dates = pd.date_range("1985-01-31", periods=n_months, freq="ME", tz="UTC")
    names = [f"stock_{i:03d}" for i in range(n_names)]
    characteristic = pd.DataFrame(rng.normal(0.0, 1.0, (n_months, n_names)), index=dates, columns=names)
    returns = pd.DataFrame(rng.normal(0.0, 0.012, (n_months, n_names)), index=dates, columns=names)
    if kind == "real":
        for i in range(n_months - 1):
            returns.iloc[i + 1] += 0.0024 * characteristic.iloc[i].to_numpy()  # plausible spread (headroom)
    elif kind == "is_only":
        cut = int((n_months - 1) * P7.IS_FRAC)
        for i in range(cut):
            returns.iloc[i + 1] += 0.024 * characteristic.iloc[i].to_numpy()
    elif kind != "null":
        raise ValueError(kind)
    # Survivorship fixture: a delisted name is retained while alive, then NaN after delisting.
    characteristic.iloc[:120, 0] = 5.0
    returns.iloc[1:120, 0] += 0.003 if kind == "real" else 0.0
    returns.iloc[120:, 0] = np.nan
    characteristic.iloc[120:, 0] = np.nan
    return returns, characteristic


def build_cross_sectional_sort_null(rng):
    """Characteristic independent of forward returns: must not certify."""
    returns, characteristic = _cross_sectional_panels(rng, kind="null")
    return _cross_sectional_sort_result(returns, characteristic)


def build_cross_sectional_sort_real(rng):
    """Forward returns are genuinely monotone in C: must survive."""
    returns, characteristic = _cross_sectional_panels(rng, kind="real")
    return _cross_sectional_sort_result(returns, characteristic)


def build_cross_sectional_sort_is_only(rng):
    """Spread is planted only in-sample and vanishes OOS: must kill."""
    returns, characteristic = _cross_sectional_panels(rng, kind="is_only")
    return _cross_sectional_sort_result(returns, characteristic)


def _event_calendar_table(path: Path, events: pd.DatetimeIndex) -> None:
    pd.DataFrame({"date": [d.isoformat() for d in events]}).to_csv(path, index=False)


def _event_study_result(returns: pd.Series, events: pd.DatetimeIndex, *,
                        window: list[int] | None = None,
                        estimation_window: int = 20) -> dict:
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(returns.fillna(0.0), index=True).values.tobytes()
        + "|".join(d.isoformat() for d in events).encode("utf-8")
    ).hexdigest()[:12]
    calendar_path = Path(tempfile.gettempdir()) / f"penrose_eval_event_calendar_{digest}.csv"
    _event_calendar_table(calendar_path, events)
    spec = {
        "module_id": "eval_event_study",
        "strategy_class": "event_study",
        "claim_type": "event_study",
        "inputs": ["asset_returns"],
        "return_series": "asset_returns",
        "event_calendar": {"path": str(calendar_path), "date_col": "date", "name": "events"},
        "window": window or [0, 2],
        "estimation_window": estimation_window,
        "baseline": "mean_adjusted",
        "statistic": "average_car",
    }
    claim = _claim()
    claim.applicable_strategy_class = "event_study"
    module = event_study.build_module(spec, claim)
    bundle = DataBundle(series={
        "asset_returns": Series("asset_returns", returns, "planted-eval", "return"),
    })
    out = module.run(bundle, claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "event_study"
    return out


def _event_study_fixture(rng, *, kind: str) -> tuple[pd.Series, pd.DatetimeIndex]:
    n_events = 260 if kind != "is_only" else 4000
    spacing = 24
    estimation_window = 20
    event_offsets = estimation_window + 5 + np.arange(n_events) * spacing
    n_days = int(event_offsets[-1] + 10)
    idx = pd.date_range("2000-01-01", periods=n_days, freq="D", tz="UTC")
    returns = rng.normal(0.0, 0.006, n_days)
    if kind == "real":
        for pos in event_offsets:
            returns[pos:pos + 3] += 0.004   # plausible per-event CAR
    elif kind == "is_only":
        cut = int(n_events * P7.IS_FRAC)
        for pos in event_offsets[:cut]:
            returns[pos:pos + 3] += 0.018
    elif kind != "null":
        raise ValueError(kind)
    events = idx[event_offsets]
    return pd.Series(returns, index=idx), events


def build_event_study_null(rng):
    """Random event dates with no event effect: average CAR must not certify."""
    returns, events = _event_study_fixture(rng, kind="null")
    return _event_study_result(returns, events)


def build_event_study_real(rng):
    """Persistent event-window return bump: average CAR must survive."""
    returns, events = _event_study_fixture(rng, kind="real")
    return _event_study_result(returns, events)


def build_event_study_is_only(rng):
    """CAR bump appears only in-sample and vanishes OOS: must kill."""
    returns, events = _event_study_fixture(rng, kind="is_only")
    return _event_study_result(returns, events)


def _forecast_skill_result(forecast: pd.Series, target: pd.Series, *, benchmark=None) -> dict:
    spec = {
        "module_id": "eval_forecast_skill",
        "strategy_class": "forecast_skill",
        "claim_type": "forecast_skill",
        "inputs": ["model_forecast", "target"],
        "model_forecast": "model_forecast",
        "target": "target",
        "benchmark": benchmark or {"kind": "implied", "method": "random_walk"},
        "loss": "squared_error",
    }
    claim = _claim()
    claim.applicable_strategy_class = "forecast_skill"
    module = forecast_skill.build_module(spec, claim)
    bundle = DataBundle(series={
        "model_forecast": Series("model_forecast", forecast, "planted-eval", "forecast"),
        "target": Series("target", target, "planted-eval", "target"),
    })
    out = module.run(bundle, claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "forecast_skill"
    return out


def _forecast_target(rng, n: int) -> pd.Series:
    idx = _idx(n)
    shocks = rng.normal(0.0, 1.0, n)
    target = np.cumsum(shocks)
    return pd.Series(target, index=idx)


def build_forecast_skill_null(rng):
    """Naive random-walk forecast: zero loss differential must not certify."""
    y = _forecast_target(rng, 1800)
    f = y.shift(1)
    f.iloc[0] = y.iloc[0]
    return _forecast_skill_result(f, y)


def build_forecast_skill_real(rng):
    """Model forecast is genuinely closer to Y than the random-walk benchmark."""
    y = _forecast_target(rng, 1800)
    f = y + rng.normal(0.0, 0.85, len(y))   # only modestly better than the RW benchmark (plausible skill)
    return _forecast_skill_result(pd.Series(f, index=y.index), y)


def build_forecast_skill_is_only(rng):
    """Model beats the benchmark in-sample only and vanishes OOS: must kill."""
    y = _forecast_target(rng, 4000)
    rw = y.shift(1)
    rw.iloc[0] = y.iloc[0]
    f = rw.copy()
    cut = int(len(y) * P7.IS_FRAC)
    f.iloc[:cut] = y.iloc[:cut] + rng.normal(0.0, 0.12, cut)
    return _forecast_skill_result(f, y)


def _price_from_returns(ret: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(100.0 * np.cumprod(1.0 + ret), index=idx)


def _formulaic_signal_result(trade_price: pd.Series, signal: pd.Series, *,
                             signal_formula: str = "price(signal)") -> dict:
    inputs = sorted(formulaic_signal.referenced_names(signal_formula) | {"trade"})
    spec = {
        "module_id": "eval_formulaic_signal",
        "strategy_class": "formulaic_signal",
        "claim_type": "formulaic_signal",
        "inputs": inputs,
        "trade_series": "trade",
        "signal": signal_formula,
        "position_map": "sign",
        "param_grid": {"window": [1]},
    }
    claim = _claim()
    claim.applicable_strategy_class = "formulaic_signal"
    module = formulaic_signal.build_module(spec, claim)
    bundle = DataBundle(series={
        "trade": Series("trade", trade_price, "planted-eval", "price"),
        "signal": Series("signal", signal, "planted-eval", "signal"),
    })
    out = module.run(bundle, claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "formulaic_signal"
    return out


def build_formulaic_signal_null(rng):
    """Formulaic signal independent of the next trade return: must kill, not certify."""
    n = 8000
    idx = _idx(n)
    signal = rng.choice([-1.0, 1.0], size=n)
    ret = rng.normal(0.0, 0.008, n)
    return _formulaic_signal_result(
        _price_from_returns(ret, idx),
        pd.Series(signal, index=idx),
    )


def build_formulaic_signal_real(rng):
    """Mild predictive signal with plausible annualized Sharpe: must survive."""
    n = 8000
    idx = _idx(n)
    signal = rng.choice([-1.0, 1.0], size=n)
    ret = rng.normal(0.0, 0.008, n)
    ret[1:] += 0.0012 * signal[:-1]
    return _formulaic_signal_result(
        _price_from_returns(ret, idx),
        pd.Series(signal, index=idx),
    )


def build_formulaic_signal_is_only(rng):
    """Signal predicts only the IS prefix and dies OOS: must kill."""
    n = 12000
    idx = _idx(n)
    signal = rng.choice([-1.0, 1.0], size=n)
    ret = rng.normal(0.0, 0.008, n)
    cut = int(n * P7.IS_FRAC)
    ret[1:cut] += 0.0025 * signal[:cut - 1]
    return _formulaic_signal_result(
        _price_from_returns(ret, idx),
        pd.Series(signal, index=idx),
    )


def build_formulaic_signal_lookahead_trap(rng):
    """Formula sees same-bar returns; executor lag must prevent same-bar scoring."""
    n = 8000
    idx = _idx(n)
    ret = rng.normal(0.0, 0.008, n)
    trade = _price_from_returns(ret, idx)
    signal = pd.Series(rng.normal(0.0, 1.0, n), index=idx)
    return _formulaic_signal_result(trade, signal, signal_formula="returns(trade, 1)")


_CSA_COINS = ("btc", "eth", "sol", "bnb", "xrp", "doge")


def _cross_sectional_alpha_bundle(returns: pd.DataFrame) -> DataBundle:
    series = {}
    for coin in _CSA_COINS:
        close = 100.0 * (1.0 + returns[coin]).cumprod()
        open_ = close.shift(1).fillna(close.iloc[0])
        high = pd.concat([open_, close], axis=1).max(axis=1) * 1.001
        low = pd.concat([open_, close], axis=1).min(axis=1) * 0.999
        volume = pd.Series(1000.0, index=returns.index)
        series[f"{coin}_perp_open_daily_5y"] = Series(f"{coin}_perp_open_daily_5y", open_, "planted-eval", "usd")
        series[f"{coin}_perp_high_daily_5y"] = Series(f"{coin}_perp_high_daily_5y", high, "planted-eval", "usd")
        series[f"{coin}_perp_low_daily_5y"] = Series(f"{coin}_perp_low_daily_5y", low, "planted-eval", "usd")
        series[f"{coin}_perp_close_daily_5y"] = Series(f"{coin}_perp_close_daily_5y", close, "planted-eval", "usd")
        series[f"{coin}_perp_volume_daily"] = Series(f"{coin}_perp_volume_daily", volume, "planted-eval", "contracts")
    return DataBundle(series=series)


def _cross_sectional_alpha_result(returns: pd.DataFrame, formula: str = "rank(returns)") -> dict:
    spec = {
        "module_id": "eval_cross_sectional_alpha",
        "strategy_class": "cross_sectional_alpha",
        "claim_type": "cross_sectional_alpha",
        "formula": formula,
        "universe": list(_CSA_COINS),
        "param_grid": {"formula": [formula]},
    }
    claim = _claim()
    claim.applicable_strategy_class = "cross_sectional_alpha"
    module = cross_sectional_alpha.build_module(spec, claim)
    out = module.run(_cross_sectional_alpha_bundle(returns), claim, 0.0)
    if not out.get("ok"):
        raise RuntimeError(out.get("reason"))
    out["_module"] = module
    out["_spec"] = spec
    out["_claim_type"] = "cross_sectional_alpha"
    return out


def _xs_alpha_returns(rng, *, kind: str) -> pd.DataFrame:
    n = 9000 if kind == "is_only" else 4500
    idx = _idx(n)
    ret = rng.normal(0.0, 0.008, (n, len(_CSA_COINS)))
    if kind in {"real", "is_only"}:
        cut = int(n * P7.IS_FRAC) if kind == "is_only" else n
        for t in range(1, cut):
            prior = ret[t - 1]
            prior = prior - prior.mean()
            ret[t] += 0.00075 * prior / (np.std(prior) or 1.0)
    elif kind != "null":
        raise ValueError(kind)
    return pd.DataFrame(ret, index=idx, columns=_CSA_COINS)


def build_cross_sectional_alpha_null(rng):
    """Formulaic alpha independent of next cross-sectional returns: must kill."""
    return _cross_sectional_alpha_result(_xs_alpha_returns(rng, kind="null"))


def build_cross_sectional_alpha_real(rng):
    """Persistent planted cross-sectional momentum: must survive."""
    return _cross_sectional_alpha_result(_xs_alpha_returns(rng, kind="real"))


def build_cross_sectional_alpha_is_only(rng):
    """Alpha works only in-sample and vanishes OOS: must kill."""
    return _cross_sectional_alpha_result(_xs_alpha_returns(rng, kind="is_only"))


# (name, builder, expected verdict(s), expected kill_reason substring or None)
CASES = [
    # PEN-01: the low-power 3-fold failure may reclassify; this planted case must not survive.
    ("overfit (IS-only)",        build_overfit,        ("kill", "underpowered"),            None),
    ("robust edge",              build_robust,         ("watch", "research-supported"),     None),
    ("regime-fragile (weekend)", build_regime_fragile, ("kill",),                           "regime_fragile"),
    ("random noise",             build_random,         ("kill",),                           None),
    ("thin sample",              build_thin,           ("insufficient_data",),              None),
    ("event-market calibrated",   build_event_market_calibrated, ("watch", "research-supported"), None),
    ("event-market no-edge",      build_event_market_noedge, ("kill", "underpowered", "insufficient_data"), None),
    ("event-market losing",       build_event_market_losing, ("kill", "underpowered"), None),
    ("event-market param-stable",  build_event_market_param_stable, ("watch", "research-supported"), None),
    ("event-market param-fragile", build_event_market_param_fragile, ("kill",), "parameter_fragile"),
    ("EXP-2 weather REAL",         build_weather_tail_fade_real, ("watch", "research-supported"), None),
    ("EXP-2 weather NULL",         build_weather_tail_fade_null, ("kill", "underpowered"), None),
    ("EXP-2 capacity teeth",       build_weather_tail_fade_capacity_teeth,
     ("underpowered", "insufficient_data"), None),
    ("EXP-2 provided refusal",     build_weather_tail_fade_provided_series_refusal, ("watch",), None),
    ("predictive-reg null",        build_predictive_regression_null, ("kill", "underpowered", "insufficient_data"), None),
    ("predictive-reg real",        build_predictive_regression_real, ("watch", "research-supported"), None),
    ("predictive-reg IS-only",     build_predictive_regression_is_only, ("kill",), None),
    ("factor-spanning null",       build_factor_spanning_null, ("kill", "underpowered", "insufficient_data"), None),
    ("factor-spanning real",       build_factor_spanning_real, ("watch", "research-supported"), None),
    ("factor-spanning IS-only",    build_factor_spanning_is_only, ("kill",), None),
    ("cross-sectional null",       build_cross_sectional_sort_null, ("kill", "underpowered", "insufficient_data"), None),
    ("cross-sectional real",       build_cross_sectional_sort_real, ("watch", "research-supported"), None),
    ("cross-sectional IS-only",    build_cross_sectional_sort_is_only, ("kill",), None),
    ("event-study null",           build_event_study_null, ("kill", "underpowered", "insufficient_data"), None),
    ("event-study real",           build_event_study_real, ("watch", "research-supported"), None),
    ("event-study IS-only",        build_event_study_is_only, ("kill",), None),
    ("forecast-skill null",        build_forecast_skill_null, ("kill", "underpowered", "insufficient_data"), None),
    ("forecast-skill real",        build_forecast_skill_real, ("watch", "research-supported"), None),
    ("forecast-skill IS-only",     build_forecast_skill_is_only, ("kill",), None),
    ("formulaic-signal null",      build_formulaic_signal_null, ("kill",), None),
    ("formulaic-signal real",      build_formulaic_signal_real, ("watch", "research-supported"), None),
    ("formulaic-signal IS-only",   build_formulaic_signal_is_only, ("kill",), None),
    ("formulaic-signal lookahead", build_formulaic_signal_lookahead_trap,
     ("kill", "underpowered", "insufficient_data"), None),
    ("xs-alpha null",              build_cross_sectional_alpha_null, ("kill", "underpowered", "insufficient_data"), None),
    ("xs-alpha real",              build_cross_sectional_alpha_real, ("watch", "research-supported"), None),
    ("xs-alpha IS-only",           build_cross_sectional_alpha_is_only, ("kill",), None),
]


def invariants() -> list[tuple[str, bool]]:
    """Component-level regression guards — each locks in a bug we already fixed so it can
    never silently come back (the DISTILL station of the dev loop, made permanent)."""
    from penrose.data.contract import DataBundle, Series
    from penrose.pipeline import robustness as R
    out = []

    # --- alias normalization in bundle.get (guards the naming-drift fix) ------------- #
    ix = _idx(30)
    mk = lambda nm: Series(nm, pd.Series(np.arange(30, dtype=float), index=ix), "test", "lake")
    b = DataBundle(series={k: mk(k) for k in ("eth_spot_daily", "sol_spot_daily", "funding_eth")})
    out.append(("alias: 'price.eth_usd_spot_daily' -> eth_spot_daily", b.get("price.eth_usd_spot_daily") is not None))
    out.append(("alias: 'eth_funding' -> funding_eth",                 b.get("eth_funding") is not None))
    out.append(("alias: distinct entity stays missing (no false match)", b.get("crypto_market_cap_usd") is None))
    out.append(("alias: exact key still resolves",                      b.get("eth_spot_daily") is not None))

    # --- regime lens flags concentration, passes uniform (guards the kill-lens) ------ #
    rng = np.random.default_rng(7)
    n = 220
    iz = _idx(n)
    frag = pd.Series(rng.normal(0.0, 0.004, n), index=iz)
    wknd = iz.dayofweek >= 5
    frag[wknd] += rng.normal(0.05, 0.01, int(wknd.sum()))
    out.append(("regime: weekend-concentrated -> fragile", R.regime_split(frag, BPY).get("fragile") is True))
    unif = pd.Series(rng.normal(0.010, 0.008, n), index=iz)
    out.append(("regime: uniform edge -> not fragile",      R.regime_split(unif, BPY).get("fragile") is False))
    # PEN-02: seed 0 is a marginal uniform edge where the old drop-best rule fires, but the
    # permutation null shows the concentration is ordinary noise-selection (p=0.5).
    rng_marg = np.random.default_rng(0)
    marg = pd.Series(rng_marg.normal(0.05, 1.0, 240),
                     index=pd.date_range("2020-01-01", periods=240, freq="D"))
    marg_regime = R.regime_split(marg, BPY)
    out.append(("PEN-02: marginal uniform day-of-week concentration is not fragile",
                marg_regime.get("fragile") is False
                and (marg_regime.get("fragility_p") or {}).get("day_of_week", 0.0) >= 0.05))

    # --- fidelity refuter errors are inconclusive, never permission to trust a module -------- #
    from penrose.pipeline import fidelity
    f0 = fidelity.assess(_claim(), "")            # no code -> early inconclusive, no LLM call
    out.append(("fidelity: empty code is unverified (never faithful)",
                f0.get("faithful") is False and f0.get("verified") is False))

    # --- A-001: the verdict gates on DEFLATED Sharpe, not max(psr,dsr) ---------------- #
    # With AMPLE power (large n_oos so MDE-IC < the realistic floor), a low DSR is a genuine kill;
    # PSR(0.97) must not sneak it past the DSR(0.80) gate.
    bt = {"psr": 0.97, "dsr": 0.80, "edge_t": 3.0, "n_oos": 1100, "oos_sharpe": 1.5, "bars_per_year": 252,
          "three_fold": {"folds": [1, 1, 1], "consistent": True}, "capacity_usd": 1e6,
          "bootstrap": {}, "permutation": {}, "regime": {}}
    d = stages.p8_verdict(_claim(), bt, {}, False)
    out.append(("A-001: high PSR(0.97) + low DSR(0.80), ample power -> kill (gate uses DSR)", d.verdict == "kill"))

    # --- POWER-aware taxonomy: dead vs underpowered vs structural ---------------------- #
    # Same low DSR but a THIN sample -> `underpowered` (below detection floor), NOT a kill: a
    # non-structural null on data that can't resolve a realistic edge is not "proven dead".
    _bt_up = dict(bt); _bt_up["n_oos"] = 60
    _d_up = stages.p8_verdict(_claim(), _bt_up, {}, False)
    out.append(("POWER: low DSR + thin sample -> underpowered (not kill); MDE reported",
                _d_up.verdict == "underpowered" and _d_up.kill_reason == "below_detection_floor"
                and _d_up.metrics.get("mde_ic") and _d_up.metrics.get("power_sufficient") is False))
    _res_up = _d_up.metrics.get("resolution") or {}
    out.append(("POWER: underpowered exposes marginal more_oos_bars_needed",
                isinstance(_res_up.get("more_oos_bars_needed"), int)
                and _res_up.get("more_oos_bars_needed") >= 0))
    _bt_low_t = dict(bt)
    _bt_low_t.update({"dsr": 0.95, "edge_t": 0.5, "n_oos": 60})
    _d_low_t = stages.p8_verdict(_claim(), _bt_low_t, {}, False)
    out.append(("PEN-03: low edge-t + thin sample -> underpowered",
                _d_low_t.verdict == "underpowered"
                and _d_low_t.kill_reason == "below_detection_floor"))
    _bt_low_t_big = dict(_bt_low_t)
    _bt_low_t_big["n_oos"] = 5000
    _d_low_t_big = stages.p8_verdict(_claim(), _bt_low_t_big, {}, False)
    out.append(("PEN-03: low edge-t + ample sample -> kill(low_edge_t)",
                _d_low_t_big.verdict == "kill" and _d_low_t_big.kill_reason == "low_edge_t"))
    # PEN-01: structural 3-fold failures now need either fold-level power or a significantly
    # negative fold t-stat; this synthetic case pins the latter.
    _bt_st = {"psr": 0.5, "dsr": 0.5, "edge_t": 0.2, "n_oos": 60, "oos_sharpe": 0.3, "bars_per_year": 252,
              "three_fold": {"folds": [1, -1, 1], "consistent": False,
                             "fold_n": [20, 20, 20], "fold_t": [1.0, -2.0, 1.0],
                             "min_fold_t": -2.0}, "capacity_usd": 1e6,
              "bootstrap": {}, "permutation": {}, "regime": {}}
    _d_st = stages.p8_verdict(_claim(), _bt_st, {}, False)
    out.append(("POWER: structural kill (3-fold unstable) stays kill even when thin (power-independent)",
                _d_st.verdict == "kill" and _d_st.kill_reason == "in_sample_only"))
    _bt_amb_tf = dict(_bt_st)
    _bt_amb_tf["three_fold"] = {"folds": [1, -0.3, 1], "consistent": False,
                                "fold_n": [20, 20, 20], "fold_t": [1.0, -0.3, 1.0],
                                "min_fold_t": -0.3}
    _d_amb_tf = stages.p8_verdict(_claim(), _bt_amb_tf, {}, False)
    out.append(("PEN-01: low-power 3-fold failure -> underpowered",
                _d_amb_tf.verdict == "underpowered"
                and _d_amb_tf.kill_reason == "below_detection_floor"))

    # --- A-002: the locked holdout tail must not influence the 3-fold/regime gates ---- #
    n = 250
    base = np.concatenate([np.full(80, 0.012), np.zeros(120)])   # seen[:200]: fold1 + flat -> inconsistent
    s_zero = pd.Series(np.concatenate([base, np.zeros(50)]), index=_idx(n))
    s_rich = pd.Series(np.concatenate([base, np.full(50, 0.08)]), index=_idx(n))  # strong holdout tail
    b_zero = P7.run_backtest("a002z", s_zero, pd.Series(1.0, index=s_zero.index), BPY, log=False)
    b_rich = P7.run_backtest("a002r", s_rich, pd.Series(1.0, index=s_rich.index), BPY, log=False)
    out.append(("A-002: holdout tail can't change the 3-fold gate",
                b_zero.get("three_fold") == b_rich.get("three_fold")))

    # --- A-004: the trial ledger dedups re-runs (a trial is a strategy, not a run) ---- #
    import tempfile
    tmp = Path(tempfile.gettempdir()) / "_eval_ledger.tsv"
    pd.DataFrame({"strategy": ["a", "a", "a", "b", "b"],
                  "per_trade_sharpe": [1.0, 1.0, 1.0, 2.0, 2.0],
                  "dsr": [0] * 5, "n": [100] * 5}).to_csv(tmp, sep="\t", index=False)
    old = P7.LEDGER
    P7.LEDGER = tmp
    try:
        # PEN-06: generated source keeps these dedup/scoping mechanics isolated from paper floors.
        n_distinct, _ = _REAL_TRIAL_STATS(generation_source="generated")             # no current strategy
        n_rerun, _ = _REAL_TRIAL_STATS(strategy="a", generation_source="generated")  # re-run of existing 'a'
        n_new, _ = _REAL_TRIAL_STATS(strategy="c", generation_source="generated")    # a genuinely new strategy
    finally:
        P7.LEDGER = old
    out.append(("A-004: 5 rows / 2 distinct strategies -> 2 trials (deduped)", n_distinct == 2))
    out.append(("B-016: re-running existing 'a' does NOT add a trial (no +1)", n_rerun == 2))
    out.append(("B-016: a new strategy 'c' counts once -> 3", n_new == 3))

    # 5c: paper/ad-hoc runs pre-register P7-ready claims as a per-family cohort, so the
    # DSR denominator is fixed before any backtest reads it. PEN-06 adds the external effective-
    # trials floor and prior-cohort variance rule: first-vs-last order cannot change n_trials,
    # DSR, or verdict, while a single paper claim floors at config.DEFLATION_PRIOR.
    def _eval_claim(cid: str) -> Claim:
        return Claim(claim_id=cid, statement="BTC eval cohort", mechanism="",
                     scope="", horizon="", source_id="eval", source_span="",
                     claimed_metric_quote="", applicable_strategy_class="eval")

    _cohort_net = pd.Series(np.random.default_rng(905).normal(0.002, 0.004, 240),
                            index=_idx(240))

    def _cohort_score(claim: Claim, family: str) -> tuple[dict, str]:
        _bt = P7.run_backtest(
            claim.claim_id, _cohort_net, pd.Series(1.0, index=_cohort_net.index),
            252.0, family=family, search_cohort_id=claim.search_cohort_id,
            search_denominator=claim.search_denominator, log=True)
        _dec = stages.p8_verdict(claim, _bt, {}, False)
        return _bt, _dec.verdict

    _old_stats = P7._trial_stats
    P7._trial_stats = _REAL_TRIAL_STATS
    _order_ok = False
    _single_ok = False
    _provided_decoupled_ok = False
    _provided_prereg_ok = False
    _order_a = Path(tempfile.gettempdir()) / "_eval_5c_order_a.tsv"
    _order_b = Path(tempfile.gettempdir()) / "_eval_5c_order_b.tsv"
    _single_l = Path(tempfile.gettempdir()) / "_eval_5c_single.tsv"
    _base_l = Path(tempfile.gettempdir()) / "_eval_5c_single_base.tsv"
    _provided_l = Path(tempfile.gettempdir()) / "_eval_provided_decoupled.tsv"
    _provided_prereg_l = Path(tempfile.gettempdir()) / "_eval_provided_prereg.tsv"
    for _p in (_order_a, _order_b, _single_l, _base_l, _provided_l, _provided_prereg_l):
        _p.unlink(missing_ok=True)
        Path(str(_p) + ".lock").unlink(missing_ok=True)
    _old_ledger = P7.LEDGER
    try:
        P7.LEDGER = _order_a
        _target_first = _eval_claim("target")
        _first_claims = [_target_first, *[_eval_claim(f"filler-{i}") for i in range(4)]]
        _first_ready = [{"claim": c, "module": _EvalModule()} for c in _first_claims]
        RUN._register_run_cohorts(_first_ready, "eval-source")
        _bt_first, _v_first = _cohort_score(_target_first, _first_ready[0]["family"])

        P7.LEDGER = _order_b
        _target_last = _eval_claim("target")
        _last_claims = [*[_eval_claim(f"filler-{i}") for i in range(4)], _target_last]
        _last_ready = [{"claim": c, "module": _EvalModule()} for c in _last_claims]
        RUN._register_run_cohorts(_last_ready, "eval-source")
        for _item in _last_ready[:-1]:
            _cohort_score(_item["claim"], _item["family"])
        _bt_last, _v_last = _cohort_score(_target_last, _last_ready[-1]["family"])
        _first_family_n = _bt_first["n_trials"] - int(_bt_first["regime"].get("n_partitions", 0))
        _last_family_n = _bt_last["n_trials"] - int(_bt_last["regime"].get("n_partitions", 0))
        _order_ok = (
            _bt_first["n_trials"] == _bt_last["n_trials"]
            and _first_family_n == _last_family_n == config.DEFLATION_PRIOR["external_min_trials"]
            and _bt_first["dsr"] == _bt_last["dsr"]
            and _v_first == _v_last
        )

        P7.LEDGER = _base_l
        _base_claim = _eval_claim("single")
        _base_family = RUN._family(_base_claim, _EvalModule())
        _bt_base, _ = _cohort_score(_base_claim, _base_family)
        P7.LEDGER = _single_l
        _single_claim = _eval_claim("single")
        _single_ready = [{"claim": _single_claim, "module": _EvalModule()}]
        RUN._register_run_cohorts(_single_ready, "eval-source")
        _bt_single, _ = _cohort_score(_single_claim, _single_ready[0]["family"])
        _single_family_n = _bt_single["n_trials"] - int(_bt_single["regime"].get("n_partitions", 0))
        # PEN-06: a paper-source single claim is deflated with the configured external floor.
        _single_ok = (
            _bt_single == _bt_base
            and _single_family_n == config.DEFLATION_PRIOR["external_min_trials"]
        )

        def _provided_eval_claim(cid: str, statement: str) -> Claim:
            return Claim(claim_id=cid, statement=statement, mechanism="", scope="",
                         horizon="", source_id="eval", source_span=statement,
                         claimed_metric_quote="", applicable_strategy_class="eval-provided")

        _provided_statement = "The pooled mean of declared provided series is greater than zero."
        _prereg_statement = (
            "There is exactly one pre-registered statistic; because it is a single pooled "
            "test, no multiplicity correction applies for the declared provided series."
        )
        P7.LEDGER = _provided_l
        _pa = _provided_eval_claim("provided-a", _provided_statement)
        _pb = _provided_eval_claim("provided-b", _provided_statement)
        _provided_ready = [{"claim": c, "module": _EvalModule()} for c in (_pa, _pb)]
        RUN._register_run_cohorts(_provided_ready, "eval-source")
        _n_provided, _ = P7._trial_stats(
            _provided_ready[0]["family"], "provided-a",
            registered_trials=_pa.search_denominator,
            generation_source="provided_series_statistic",
            search_cohort_id=_pa.search_cohort_id,
            preregistered_single_cohort=False)
        _bt_provided = P7.run_backtest(
            "provided-a", _cohort_net, pd.Series(1.0, index=_cohort_net.index), 252.0,
            family=_provided_ready[0]["family"], generation_source="provided_series_statistic",
            search_cohort_id=_pa.search_cohort_id, search_denominator=_pa.search_denominator,
            preregistered_single_cohort=False, log=False)
        _provided_decoupled_ok = (
            fidelity_memory.classify_claim_type(_pa) == "provided_series_statistic"
            and not fidelity_memory.is_preregistered_single_cohort(_pa)
            and _pa.search_denominator == _pb.search_denominator == 2
            and _provided_ready[0]["family"] == _provided_ready[1]["family"]
            and _n_provided == config.DEFLATION_PRIOR["external_min_trials"]
            and int(_bt_provided["regime"].get("n_partitions", 0)) > 0
        )

        P7.LEDGER = _provided_prereg_l
        _pra = _provided_eval_claim("prereg-a", _prereg_statement)
        _prb = _provided_eval_claim("prereg-b", _prereg_statement)
        _prereg_ready = [{"claim": c, "module": _EvalModule()} for c in (_pra, _prb)]
        RUN._register_run_cohorts(_prereg_ready, "eval-source")
        _n_prereg, _ = P7._trial_stats(
            _prereg_ready[0]["family"], "prereg-a",
            registered_trials=_pra.search_denominator,
            generation_source="provided_series_statistic",
            search_cohort_id=_pra.search_cohort_id,
            preregistered_single_cohort=True)
        _bt_prereg = P7.run_backtest(
            "prereg-a", _cohort_net, pd.Series(1.0, index=_cohort_net.index), 252.0,
            family=_prereg_ready[0]["family"], generation_source="provided_series_statistic",
            search_cohort_id=_pra.search_cohort_id, search_denominator=_pra.search_denominator,
            preregistered_single_cohort=True, log=False)
        _provided_prereg_ok = (
            fidelity_memory.is_preregistered_single_cohort(_pra)
            and _pra.search_denominator == _prb.search_denominator == 1
            and _prereg_ready[0]["family"] != _prereg_ready[1]["family"]
            and _n_prereg == 1
            and _bt_prereg["regime"].get("n_partitions") == 0
            and _bt_prereg["n_trials"] == 1
        )
    finally:
        P7.LEDGER = _old_ledger
        P7._trial_stats = _old_stats
        for _p in (_order_a, _order_b, _single_l, _base_l, _provided_l, _provided_prereg_l):
            _p.unlink(missing_ok=True)
            Path(str(_p) + ".lock").unlink(missing_ok=True)
    out.append(("5c: same strategy first-vs-last in a paper cohort has identical n_trials + DSR + verdict",
                _order_ok))
    out.append(("5c: PEN-06 single-claim paper cohort is byte-identical at external floor", _single_ok))
    out.append(("6g: provided-series classification without pre-registration uses normal deflation",
                _provided_decoupled_ok))
    out.append(("6g: explicit pre-registered provided-series claim keeps singleton deflation break",
                _provided_prereg_ok))

    # EVENT_STUDY: baseline estimation is strictly pre-event. Mutating returns after the event
    # window must not change the prior event's baseline, and overlapping event windows are skipped
    # instead of contaminating another event's estimation window.
    _es_idx = pd.date_range("2020-01-01", periods=90, freq="D", tz="UTC")
    _es_returns = pd.Series(np.linspace(-0.002, 0.003, len(_es_idx)), index=_es_idx)
    _es_events = pd.DatetimeIndex([_es_idx[40]])
    _car_a, _rows_a = event_study._event_car_rows(
        _es_returns, _es_events, event_window=(0, 2), estimation_window=20,
        baseline="mean_adjusted")
    _mut = _es_returns.copy()
    _mut.loc[_es_idx[50:]] = _mut.loc[_es_idx[50:]] + 10.0
    _car_b, _rows_b = event_study._event_car_rows(
        _mut, _es_events, event_window=(0, 2), estimation_window=20,
        baseline="mean_adjusted")
    out.append(("event-study no-lookahead: post-event mutation leaves prior baseline unchanged",
                len(_car_a) == len(_car_b) == 1
                and _rows_a[0]["baseline"] == _rows_b[0]["baseline"]))
    _near_events = pd.DatetimeIndex([_es_idx[40], _es_idx[41], _es_idx[70]])
    _car_overlap, _rows_overlap = event_study._event_car_rows(
        _es_returns, _near_events, event_window=(0, 2), estimation_window=20,
        baseline="mean_adjusted")
    out.append(("event-study overlap handling: overlapping event window is skipped",
                len(_car_overlap) == 2
                and any(r.get("skipped") == "overlaps_prior_event_window" for r in _rows_overlap)))

    # FORECAST_SKILL: constructed benchmarks must be strictly causal. Mutating Y_t
    # or later cannot change the benchmark value used at t.
    _fs_idx = pd.date_range("2020-01-01", periods=8, freq="D")
    _fs_y = pd.Series(np.arange(8, dtype=float), index=_fs_idx)
    _fs_b = forecast_skill._construct_implied_benchmark(_fs_y, "historical_mean")
    _fs_mut = _fs_y.copy()
    _fs_mut.loc[_fs_idx[4:]] = 1000.0
    _fs_b_mut = forecast_skill._construct_implied_benchmark(_fs_mut, "historical_mean")
    out.append(("forecast-skill no-lookahead: constructed benchmark uses only Y before t",
                _fs_b.loc[_fs_idx[4]] == _fs_b_mut.loc[_fs_idx[4]]))

    # ===================== Wave 2/3 audit-fix regression guards ===================== #
    import tempfile
    import pathlib
    from penrose.pipeline import impl_gen as ig
    from penrose.pipeline import robustness as R
    from penrose.data.contract import DataBundle, Series, _norm_key
    from penrose.pipeline.extract import span_in_text
    from penrose.llm import _repair_truncated_json

    # A-010: denylisted ops in generated code are rejected pre-exec; clean code passes
    out.append(("A-010: 'import os' in module code is rejected", ig._scan_code_text("import os\ndef run(): pass") is not None))
    out.append(("A-010: 'open(' rejected", ig._scan_code_text("x=open('/etc/passwd')") is not None))
    out.append(("A-010: clean numpy/pandas code passes scan", ig._scan_code_text("import pandas as pd\ndef run(b,c,f): pass") is None))
    # C-009: a harmless `from __future__ import annotations` must NOT cost a repair attempt
    out.append(("C-009: 'from __future__ import annotations' is allowed",
                ig._ast_import_violation("from __future__ import annotations\nimport os") is not None
                and ig._ast_import_violation("from __future__ import annotations\nimport numpy as np") is None))
    # A-012: look-ahead static guard
    out.append(("A-012: '.shift(-1)' (look-ahead) rejected", ig._scan_code_text("s.shift(-1)") is not None))
    out.append(("A-012: honest '.shift(1)' allowed", ig._scan_code_text("s.shift(1)") is None))

    # A-011/A-013/A-014: validator rejects degenerate/absurd modules, passes a good one
    _td = pathlib.Path(tempfile.mkdtemp())
    _H = "__strategy_class__='x'\nimport pandas as pd, numpy as np\n"
    def _mod(body):
        p = _td / "impl.py"; p.write_text(_H + body); return p
    _const = ("def run(b,c,f):\n idx=pd.date_range('2024-01-01',periods=14)\n"
              " return {'ok':True,'net':pd.Series(0.01,index=idx),'positions':pd.Series(1.0,index=idx),'bars_per_year':52,'n_trades':14}\n")
    ok_c, _ = ig._validate_module(_mod(_const), "m", None, None, 0.0)
    out.append(("A-011: near-constant net rejected", ok_c is False))
    _bpy = ("def run(b,c,f):\n idx=pd.date_range('2024-01-01',periods=60)\n"
            " return {'ok':True,'net':pd.Series(np.linspace(-0.02,0.03,60),index=idx),'positions':pd.Series(1.0,index=idx),'bars_per_year':100000,'n_trades':60}\n")
    ok_b, _ = ig._validate_module(_mod(_bpy), "m", None, None, 0.0)
    out.append(("A-013: absurd bars_per_year rejected", ok_b is False))
    _good = ("def run(b,c,f):\n idx=pd.date_range('2024-01-01',periods=20)\n"
             " return {'ok':True,'net':pd.Series(np.linspace(-0.02,0.03,20),index=idx),'positions':pd.Series(1.0,index=idx),'bars_per_year':52,'n_trades':20}\n")
    ok_g, why_g = ig._validate_module(_mod(_good), "m", None, None, 0.0)
    out.append(("A-014: a well-formed module still passes validation", ok_g is True))

    # W7/#18: smoothed vs filtered regime probabilities. The dynamic truncated-bundle
    # rerun must reject full-sample smoothed probabilities (future-dependent early
    # signals) while allowing the identical trailing/filtered construction.
    class _EvalSeries:
        def __init__(self, data):
            self.data = data
            self.available = True

    class _EvalBundle:
        def __init__(self, price):
            self.series = {"regime_price": _EvalSeries(price)}

        def get(self, key):
            return self.series.get(key)

    _rpx = pd.Series(
        np.r_[np.linspace(100, 200, 112), np.linspace(198, 50, 48)],
        index=pd.date_range("2023-01-01", periods=160, freq="D"),
    )
    _rbundle = _EvalBundle(_rpx)
    _smoothed = _td / "smoothed_impl.py"
    _smoothed.write_text(_H + """
__module_id__='m'
def run(bundle, claim, cost_frac):
    px = bundle.get('regime_price').data.astype(float)
    ret = px.pct_change().dropna()
    idx = ret.index[:-1]
    signal = pd.Series(np.where(px.iloc[-1] > px.reindex(idx), 1.0, -1.0), index=idx)
    future_ret = pd.Series(ret.to_numpy()[1:], index=idx)
    net = pd.Series(signal.values * future_ret.values, index=idx)
    return {'ok': True, 'net': net, 'positions': pd.Series(1.0, index=idx),
            'bars_per_year': 1.0, 'n_trades': len(net)}
""")
    _filtered = _td / "filtered_impl.py"
    _filtered.write_text(_H + """
__module_id__='m'
def run(bundle, claim, cost_frac):
    px = bundle.get('regime_price').data.astype(float)
    ret = px.pct_change().dropna()
    idx = ret.index[20:-1]
    trailing = px.rolling(20, min_periods=20).mean().reindex(idx)
    signal = pd.Series(np.where(px.reindex(idx) > trailing, 1.0, -1.0), index=idx)
    future_ret = pd.Series(ret.to_numpy()[21:], index=idx)
    net = pd.Series(signal.values * future_ret.values, index=idx)
    return {'ok': True, 'net': net, 'positions': pd.Series(1.0, index=idx),
            'bars_per_year': 1.0, 'n_trades': len(net)}
""")
    _sm_ok, _sm_why = ig._validate_module(_smoothed, "m", _rbundle, None, 0.0)
    _fl_ok, _fl_why = ig._validate_module(_filtered, "m", _rbundle, None, 0.0)
    out.append(("W7/#18: smoothed regime probability strategy is rejected for dynamic look-ahead",
                _sm_ok is False and "look-ahead" in str(_sm_why)))
    out.append(("W7/#18: filtered real-time regime probability strategy passes dynamic look-ahead",
                _fl_ok is True))

    # A-023: _sharpe distinguishes deterministic edge from no-edge
    out.append(("A-023: constant +series -> Sharpe > 0", R._sharpe(np.array([0.01] * 5), 25) > 0))
    out.append(("A-023: constant 0series -> Sharpe == 0", R._sharpe(np.array([0.0] * 5), 25) == 0.0))
    # A-022: a constant-positive weekend bucket (std==0) is still caught as fragile
    _ix = pd.date_range("2024-01-01", periods=160, freq="D")
    _net = pd.Series(np.where(np.asarray(_ix.dayofweek) >= 5, 0.02, -0.001), index=_ix)
    out.append(("A-022: constant-positive weekend regime -> fragile", R.regime_split(_net, 365).get("fragile") is True))
    # A-021 / B-020: the inert cost term was removed — permutation now reports the honest
    # ALIGNMENT statistic (not a cost-laden 'edge'). (The old "p independent of cost" test was
    # vacuous: cost cancels under permutation regardless of the fix.)
    _rng = np.random.default_rng(0); _pos = _rng.choice([-1, 1], 40); _pay = _rng.normal(0, 0.01, 40)
    _pt = R.permutation_test(_pos, _pay, 0.0, n_perm=200)
    out.append(("A-021/B-020: permutation reports observed_alignment, not cost-laden edge",
                "observed_alignment" in _pt and "observed_edge" not in _pt))

    # A-007: empty-normalized-key never produces a false alias match
    _b = DataBundle()
    _b.series["USD Close"] = Series("USD Close", pd.Series([1.0]), "x", "native")
    out.append(("A-007: all-filler query 'rate' does not false-match", _norm_key("USD Close") == "" and _b.get("rate") is None))
    out.append(("A-007: exact all-filler key still resolves", _b.get("USD Close") is not None))
    # A-008: alias index not stale after series added post first get()
    _b2 = DataBundle()
    _b2.series["eth_spot_daily"] = Series("eth_spot_daily", pd.Series([1.0]), "x", "native")
    assert _b2.get("price.eth_usd_spot_daily") is not None      # builds cache
    _b2.series["sol_spot_daily"] = Series("sol_spot_daily", pd.Series([2.0]), "x", "native")
    out.append(("A-008: series added after first get() is found via alias", _b2.get("price.sol_usd_spot_daily") is not None))

    # A-031/A-032: source_span must occur (verbatim/ws-normalized) in the source text
    out.append(("A-031: ws-normalized in-text span accepted", span_in_text("hello   world", "say hello world now") is True))
    out.append(("A-032: fabricated span rejected", span_in_text("fabricated span", "say hello world now") is False))
    # A-034: truncation repair is brace-in-string safe
    _rep = _repair_truncated_json('{"claims": [{"statement": "a}, b", "x": 1}, {"statement": "second incomplete')
    out.append(("A-034: repair keeps a complete claim whose span contains '},'",
                _rep is not None and __import__("json").loads(_rep) == {"claims": [{"statement": "a}, b", "x": 1}]}))

    # ===================== Wave 4 core regression guards ===================== #
    # C1: trial count is scoped to the family (strategy_class + data_domain)
    _ft = Path(tempfile.gettempdir()) / "_eval_family_ledger.tsv"
    pd.DataFrame({"strategy": ["a", "b", "c", "d"], "family": ["X", "X", "Y", "Y"],
                  "per_trade_sharpe": [1, 1, 2, 2], "dsr": [0] * 4, "n": [100] * 4}).to_csv(_ft, sep="\t", index=False)
    _ol = P7.LEDGER; P7.LEDGER = _ft
    try:
        # PEN-06: generated source keeps these scoping mechanics isolated from paper floors.
        nX, _ = _REAL_TRIAL_STATS("X", "new", generation_source="generated")
        nAll, _ = _REAL_TRIAL_STATS(None, "new", generation_source="generated")
    finally:
        P7.LEDGER = _ol
    out.append(("C1: family X scoping -> 2 in-family + current = 3", nX == 3))
    out.append(("C1: unscoped would count all 4 + current = 5 (shows scoping bites)", nAll == 5))

    # E2: modeled costs cap a would-be research-supported at watch
    _bt_rs = {"psr": 0.99, "dsr": 0.99, "edge_t": 5, "n_oos": 80, "oos_sharpe": 2, "is_sharpe": 1.5,
              "three_fold": {"folds": [1, 1, 1], "consistent": True}, "capacity_usd": 1e6,
              "bootstrap": {"edge_ci_includes_zero": False}, "permutation": {"p_value": 0.01},
              "regime": {"fragile": False}, "walk_forward": {}, "capacity_ci": {}}
    out.append(("E2: modeled costs cap research-supported -> watch",
                stages.p8_verdict(_claim(), _bt_rs, {"holdout_sharpe": 1.0}, False).verdict == "watch"))

    # B-007: walk-forward drift kills an otherwise-survivor (independent axis)
    _bt_wf = dict(_bt_rs); _bt_wf["walk_forward"] = {"per_window_sharpe": [1.0, -0.5, -0.3], "consistent": False}
    _d_wf = stages.p8_verdict(_claim(), _bt_wf, {}, False)
    out.append(("B-007: walk-forward drift -> kill(walk_forward_drift)",
                _d_wf.verdict == "kill" and _d_wf.kill_reason == "walk_forward_drift"))

    # B2: a kill we never reproduced in-sample is flagged not-replicated (excluded from principles)
    _bt_nr = {"psr": 0.2, "dsr": 0.2, "edge_t": 0.1, "n_oos": 80, "is_sharpe": -0.5,
              "three_fold": {"folds": [-1, -1, -1], "consistent": False}, "capacity_usd": 1e6,
              "bootstrap": {}, "permutation": {}, "regime": {}}
    out.append(("B2: kill with negative IS Sharpe -> replicated_in_sample False",
                stages.p8_verdict(_claim(), _bt_nr, {}, False).metrics.get("replicated_in_sample") is False))

    # F-finding (CZ swarm): calibration/referee harnesses must NOT pollute the PRODUCTION holdout
    # lock. final_holdout_eval honors $PENROSE_HOLDOUT_LOCK -> an isolated lock writes there, never
    # to P7.HOLDOUT_LOCK (the real .holdout/burned the live pipeline depends on).
    import os as _os, tempfile as _tf
    _iso = _os.path.join(_tf.gettempdir(), "_eval_iso_holdout.lock")
    if _os.path.exists(_iso): _os.unlink(_iso)
    _prod_before = P7.HOLDOUT_LOCK.exists()
    _os.environ["PENROSE_HOLDOUT_LOCK"] = _iso
    _ix2 = _idx(120); _hn = pd.Series(np.tile([0.01, -0.005], 60), index=_ix2)
    P7.final_holdout_eval("eval_iso", _hn, BPY, force=True)
    _os.environ.pop("PENROSE_HOLDOUT_LOCK", None)
    out.append(("HOLDOUT-ISO: $PENROSE_HOLDOUT_LOCK writes the isolated lock, not production",
                _os.path.exists(_iso) and P7.HOLDOUT_LOCK.exists() == _prod_before))
    if _os.path.exists(_iso): _os.unlink(_iso)

    # REGIME-SERIES: point-in-time vol_regime labels are look-ahead-free, and feeding them to
    # regime_split catches a VOL-regime-concentrated edge the calendar-only lens misses.
    from penrose import regime as _RG
    from penrose.pipeline import robustness as _RB
    _rng = np.random.default_rng(0)
    _px = pd.Series(100 * np.exp(np.cumsum(_rng.normal(0, 0.01, 600))),
                    index=pd.date_range("2020-01-01", periods=600))
    _vr_full = _RG.vol_regime(_px); _vr_trunc = _RG.vol_regime(_px.iloc[:400])
    _common = _vr_full.index.intersection(_vr_trunc.index)
    _pit = (_vr_full.reindex(_common) == _vr_trunc.reindex(_common)).mean()
    out.append(("REGIME: vol_regime label is point-in-time (unchanged when future data appended)",
                _pit == 1.0))
    _vr = _RG.vol_regime(_px); _ix = _vr.index
    _edge = np.where(_vr.values == "high_vol", _rng.normal(0.004, 0.002, len(_ix)),
                     _rng.normal(0.0, 0.004, len(_ix)))
    _net = pd.Series(_edge, index=_ix)
    _cal = _RB.regime_split(_net, 252.0)
    _vol = _RB.regime_split(_net, 252.0, extra_schemes={"vol_regime": _vr})
    out.append(("REGIME: vol_regime lens catches a vol-concentrated edge the calendar lens misses",
                _cal["fragile"] is False and _vol["fragile"] is True))
    # H-001: a tz-NAIVE trade index vs tz-AWARE UTC labels must still align (regime_split normalizes
    # both to UTC); pre-fix the mismatch reindexed to all-"unknown" and the partition silently vanished.
    _vr_utc = _vr.copy(); _vr_utc.index = pd.DatetimeIndex(_vr_utc.index).tz_localize("UTC")
    _mismatch = _RB.regime_split(_net, 252.0, extra_schemes={"vol_regime": _vr_utc})
    out.append(("REGIME H-001: vol lens fires across a tz-naive/tz-aware index mismatch",
                "vol_regime" in _mismatch.get("schemes", {}) and _mismatch["fragile"] is True))
    # REGIME-SCOPE: declaring a regime is ADDITIVE (declared=None byte-identical to the undeclared
    # lens), it exempts the DECLARED concentration, and the adherence gate refuses a regime you do not
    # actually trade in — so declaring a regime can never become a free pass.
    out.append(("REGIME-SCOPE: declared=None is byte-identical to the undeclared lens (additive)",
                _RB.regime_split(_net, 252.0, extra_schemes={"vol_regime": _vr}, declared=None) == _vol))
    _hv = _vr.index[_vr.values == "high_vol"]
    _net_hv = pd.Series(_rng.normal(0.004, 0.002, len(_hv)), index=_hv)
    _scoped = _RB.regime_split(_net_hv, 252.0, extra_schemes={"vol_regime": _vr},
                               declared={"scheme": "vol_regime", "label": "high_vol"})
    out.append(("REGIME-SCOPE: a declared high_vol strategy that trades there adheres and is not fragile",
                _scoped.get("adheres") is True and _scoped.get("fragile") is False))
    _lv = _vr.index[_vr.values == "low_vol"]
    _net_lv = pd.Series(_rng.normal(0.004, 0.002, len(_lv)), index=_lv)
    _scoped_bad = _RB.regime_split(_net_lv, 252.0, extra_schemes={"vol_regime": _vr},
                                   declared={"scheme": "vol_regime", "label": "high_vol"})
    out.append(("REGIME-SCOPE: declaring high_vol while trading low_vol fails adherence (no free pass)",
                _scoped_bad.get("adheres") is False))
    # REGIME-WIRING: the PRODUCTION path (run_backtest) threads regime_schemes into the kill-lens,
    # so vol/trend buckets appear in P7's regime output AND inflate the DSR trial count (no free look).
    _pos = pd.Series(1.0, index=_ix)
    _bt_cal = P7.run_backtest("eval_regime_cal", _net, _pos, 252.0, log=False)
    _bt_vol = P7.run_backtest("eval_regime_vol", _net, _pos, 252.0, log=False,
                              regime_schemes={"vol_regime": _vr})
    out.append(("REGIME-WIRING: run_backtest threads regime_schemes into the kill-lens",
                "vol_regime" in _bt_vol["regime"].get("schemes", {})
                and "vol_regime" not in _bt_cal["regime"].get("schemes", {})))
    out.append(("REGIME-WIRING: vol/trend partitions inflate the DSR trial count",
                _bt_vol["n_trials"] > _bt_cal["n_trials"]))
    # PROVENANCE-SHELF: auto-generated (UNTRUSTED) modules live under modules/_auto and are NEVER
    # registered for cross-claim routing; operator-curated trusted modules ARE. (H-iteration-1)
    from penrose.pipeline import run as _RUN
    from penrose import config as _CFG
    _RUN.REGISTRY.clear()
    _RUN._register_known_modules()
    _reg_ids = {getattr(m, "__module_id__", "?") for m in _RUN.REGISTRY.values()}
    _auto_ids = {p.parent.name for p in (_CFG.AUTO_MODULES.glob("*/impl.py"))} if _CFG.AUTO_MODULES.exists() else set()
    out.append(("PROVENANCE-SHELF: no _auto (machine-generated) module is registered for routing",
                len(_reg_ids & _auto_ids) == 0))
    out.append(("PROVENANCE-SHELF: trusted operator module crypto_funding_carry IS registered",
                "crypto_funding_carry" in _reg_ids))

    # ===================== Wave 5 regression guards ===================== #
    # C-004: the walk-forward KILL gate must never read the locked holdout. run_backtest
    # truncates wf_frame to IS+OOS (final 0.20 dropped), so flipping ONLY the holdout tail of
    # wf_frame cannot change walk_forward. Build a frame whose non-holdout portion is identical
    # in both cases and whose holdout tail differs wildly; the walk_forward result must match.
    _n = 200
    _wf_idx = _idx(_n)
    _sig = pd.Series(np.tile([1.0, -1.0], _n // 2), index=_wf_idx)
    _rv = pd.Series(np.tile([0.02, 0.01], _n // 2), index=_wf_idx)
    _iv = pd.Series(0.015, index=_wf_idx)
    _base = pd.DataFrame({"signal": _sig, "fut_rv": _rv, "iv": _iv})
    _o = int(_n * (P7.IS_FRAC + P7.OOS_FRAC))
    _frame_a = _base.copy()
    _frame_b = _base.copy()
    _frame_b.iloc[_o:, _frame_b.columns.get_loc("fut_rv")] = -5.0   # corrupt ONLY the holdout tail
    _net = pd.Series(np.tile([0.001, -0.0005], _n // 2), index=_wf_idx)
    _pos = pd.Series(1.0, index=_wf_idx)
    _wa = P7.run_backtest("eval_wf_a", _net, _pos, BPY, log=False, cost_frac=0.0008, wf_frame=_frame_a)
    _wb = P7.run_backtest("eval_wf_b", _net, _pos, BPY, log=False, cost_frac=0.0008, wf_frame=_frame_b)
    out.append(("C-004: corrupting only the holdout tail of wf_frame leaves walk_forward unchanged",
                _wa.get("walk_forward") == _wb.get("walk_forward")))

    # C-005 (per-verdict synthetic): accessed_synthetic() trips ONLY on a synthetic series the
    # module actually READ, not merely because one EXISTS in the bundle.
    from penrose.data.contract import DataBundle, Series as _DSeries  # noqa: E402
    _si = _idx(10)
    _b = DataBundle(series={
        "real_one": _DSeries("real_one", pd.Series(1.0, index=_si), "binance-live", "frac"),
        "synth_one": _DSeries("synth_one", pd.Series(1.0, index=_si), "synthetic", "frac"),
    })
    _b.reset_access(); _b.get("real_one")
    out.append(("C-005: reading only a real series -> accessed_synthetic False",
                _b.accessed_synthetic() is False))
    _b.reset_access(); _b.get("synth_one")
    out.append(("C-005: reading a synthetic series -> accessed_synthetic True",
                _b.accessed_synthetic() is True))

    # LEDGER-SCHEMA: a ragged trial ledger (legacy 4-col header + a newer 5-col `family` row)
    # must NEVER raise into a backtest -> _trial_stats reads defensively and degrades gracefully.
    _rl = Path(tempfile.gettempdir()) / "_eval_ragged_ledger.tsv"
    _rl.write_text("strategy\tper_trade_sharpe\tdsr\tn\n"
                   "a\t1.0\t0.5\t100\n"
                   "b\tfam::x\t0.9\t0.4\t100\n")     # 5 fields under a 4-field header
    _ol2 = P7.LEDGER; P7.LEDGER = _rl
    try:
        _ok = True
        try:
            _n, _v = _REAL_TRIAL_STATS("fam::x", "cur")
        except Exception:
            _ok = False
    finally:
        P7.LEDGER = _ol2
    out.append(("LEDGER: ragged/schema-drifted ledger does not crash _trial_stats", _ok))

    # Appending to a legacy ledger must rewrite the canonical header rather than add a wider row
    # beneath the old schema.
    _ml = Path(tempfile.gettempdir()) / "_eval_migrate_ledger.tsv"
    _ml.write_text("strategy\tper_trade_sharpe\tdsr\tn\nold\t0.1\t0.2\t50\n")
    _old_ml = P7.LEDGER; P7.LEDGER = _ml
    try:
        P7._append_ledger("new", {"per_trade_sharpe": 0.2, "dsr": 0.3, "n": 60},
                          family="generated::crypto")
        _migrated = pd.read_csv(_ml, sep="\t")
    finally:
        P7.LEDGER = _old_ml
        _ml.unlink(missing_ok=True)
        Path(str(_ml) + ".lock").unlink(missing_ok=True)
    out.append(("LEDGER-MIGRATION: append rewrites the canonical schema",
                list(_migrated.columns) == P7._LEDGER_COLS and len(_migrated) == 2))

    # ===================== Pass-4 swarm fixes (D-findings) ===================== #
    # D-001/D-002: untrusted (auto-generated) module code must NEVER be import-exec'd in penrose's
    # process — the Docker sandbox only confines run(), not the file's top-level code. Registration
    # and the sandboxed validation path read the contract STATICALLY via ast_module_meta. A file
    # whose top-level code would CRASH if executed (1/0) must still yield correct metadata.
    _modtext = ("__strategy_class__ = 'x'\n__module_id__ = 'm'\n__auto_generated__ = True\n"
                "1/0  # would raise if this were executed\n"
                "def run(b, c, f):\n    return {'ok': True}\n")
    _meta = ig.ast_module_meta(_modtext)
    out.append(("D-001/002: ast_module_meta reads contract WITHOUT executing top-level code",
                _meta["has_run"] and _meta["strategy_class"] == "x" and _meta["module_id"] == "m"))
    out.append(("D-002: __auto_generated__ detected statically -> registration skips in-process exec",
                _meta["auto_generated"] is True))
    out.append(("D-002: a trusted operator module is not mis-flagged auto_generated",
                ig.ast_module_meta("__strategy_class__='y'\ndef run(b,c,f): pass\n")["auto_generated"] is False))
    out.append(("D-001: scanner now rejects pd.read_pickle (one-line RCE that \\bpickle\\b missed)",
                ig._scan_code_text("import pandas as pd\npd.read_pickle('/tmp/x')") is not None))

    # D-004: the SANDBOXED validation path (prerun_result provided) must return (True, handle) on a
    # clean module — the D-001 refactor left `return True, module` referencing an unbound name there,
    # silently breaking auto-impl on the production path while eval (which omits prerun_result) stayed
    # green. This guard exercises the real production branch.
    import tempfile as _tf, os as _os
    _md = _tf.mkdtemp(); _ip = _os.path.join(_md, "impl.py")
    open(_ip, "w").write("__strategy_class__='x'\n__module_id__='m'\n__auto_generated__=True\n"
                         "def run(b,c,f):\n return {'ok':True}\n")
    _ix = pd.date_range("2024-01-01", periods=60)
    _nz = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 60), index=_ix)
    _pr = {"ok": True, "net": _nz, "positions": pd.Series(1.0, index=_ix), "bars_per_year": 365.0,
           "n_trades": 60, "payoff": _nz, "position_signed": pd.Series(1.0, index=_ix)}
    _ok4, _h4 = ig._validate_module(_ip, "m", None, None, 0.0008, prerun_result=_pr)
    out.append(("D-004: sandboxed _validate_module returns (True, handle) on a clean module",
                _ok4 is True and getattr(_h4, "__auto_generated__", False) is True))

    # D-005: the REJECTED stub must (a) be marked __auto_generated__ so _register_known_modules skips
    # it (never exec'd), and (b) collapse an LLM-controlled last_err so an embedded newline+code
    # can't break out of the `#` comment into an executable top-level statement.
    _payload = 'm\nimport os\nos.system("x")\n#'
    _safe = repr(str(_payload))[:300].replace("\n", " ")
    _stub = ("__auto_generated__ = True  # REJECTED stub\n"
             f"# auto-impl REJECTED after 3 attempts: {_safe}\n# spec kept.\n")
    _sm = ig.ast_module_meta(_stub)
    _stub_tree = __import__("ast").parse(_stub)
    _injected = any(isinstance(n, (__import__("ast").Import, __import__("ast").Expr,
                                   __import__("ast").Call)) for n in _stub_tree.body)
    out.append(("D-005: rejected stub is __auto_generated__ (registration skips it)",
                _sm["auto_generated"] is True))
    out.append(("D-005: newline-injected last_err cannot become an executable stub statement",
                _injected is False))

    # ===================== DREAM CYCLE invariants ===================== #
    # Define the methodology BEFORE the generator exists. A dream run is a registered search,
    # not a prompt that quietly hands the pipeline only its favorite candidates.
    from penrose import dream as _DR
    _dream_dir = Path(tempfile.mkdtemp()) / "dream-test"
    _manifest = _DR.create_manifest(
        run_id="dream-test", generation_budget=7, model="test-model",
        corpus_snapshot_hash="abc123", root=_dream_dir)
    _raw = [
        {"statement": f"candidate {i}", "mechanism": "m", "scope": "BTC",
         "horizon": "1d", "strategy_class": "dream-eval",
         "candidate_class": "testable_now"}
        for i in range(5)
    ]
    _DR.record_candidates(_manifest, _raw)
    _saved = _DR._load_run_manifest(
        _dream_dir, "dream-test", "generated_hypothesis"
    )
    out.append(("DREAM-MANIFEST: candidates_generated equals the actual immutable emitted count",
                _saved["candidates_generated"] == 5
                and _saved["generation_budget"] == 7))

    # An untrusted generator may over-emit. The effective denominator must never be smaller than
    # the actual population that can enter testing.
    _over_dir = Path(tempfile.mkdtemp()) / "dream-over"
    _over_manifest = _DR.create_manifest(
        run_id="dream-over", generation_budget=2, model="test-model",
        corpus_snapshot_hash="abc123", root=_over_dir)
    _over_raw = [
        {"statement": f"over candidate {i}", "strategy_class": f"class-{i}",
         "candidate_class": "testable_now"} for i in range(3)
    ]
    _over_manifest = _DR.record_candidates(_over_manifest, _over_raw)
    _over_claims, _over_norm = _DR.normalize_candidates("dream-over", _over_raw)
    _odl = Path(tempfile.gettempdir()) / "_eval_dream_over.tsv"
    _odl.unlink(missing_ok=True); _old_odl = P7.LEDGER; P7.LEDGER = _odl
    try:
        _over_manifest = _DR.register_search(_over_manifest, _over_claims, _over_norm)
    finally:
        P7.LEDGER = _old_odl
        _odl.unlink(missing_ok=True)
        Path(str(_odl) + ".lock").unlink(missing_ok=True)
    out.append(("DREAM-OVEREMIT: effective denominator >= actual emitted population",
                _over_manifest["effective_search_denominator"] == 3))

    # Pre-registration: even candidates that never reach P7 count in the search denominator.
    _dl = Path(tempfile.gettempdir()) / "_eval_dream_ledger.tsv"
    _dl.unlink(missing_ok=True)
    _old_dl = P7.LEDGER; P7.LEDGER = _dl
    try:
        P7.register_trials([
            {"strategy": f"dream-test-c{i}", "family": "dream-eval::crypto",
             "generation_source": "dream", "search_cohort_id": "dream-test",
             "search_denominator": 7}
            for i in range(5)
        ])
        _dn, _ = _REAL_TRIAL_STATS("dream-eval::crypto", "dream-test-c1",
                                   generation_source="generated")
        _ddf = pd.read_csv(_dl, sep="\t")
    finally:
        P7.LEDGER = _old_dl; _dl.unlink(missing_ok=True)
    out.append(("DREAM-SEARCH: P7 uses the pre-registered budget, not emitted/admitted backtests",
                _dn == 7))
    out.append(("DREAM-LEDGER: generation source + cohort are durable audit columns",
                {"generation_source", "search_cohort_id", "search_denominator"}.issubset(_ddf.columns)
                and set(_ddf["generation_source"]) == {"dream"}))

    # Generator vocabulary cannot reset a family: distinct/renamed strategy classes in one data
    # domain share Penrose's stable generated::<domain> family.
    _fam_raw = [
        {"statement": "BTC carry candidate", "strategy_class": "carry-alpha",
         "candidate_class": "testable_now"},
        {"statement": "Bitcoin carry candidate", "strategy_class": "renamed-carry-system",
         "candidate_class": "testable_now"},
    ]
    _fam_claims, _ = _DR.normalize_candidates("family-test", _fam_raw)
    out.append(("DREAM-FAMILY-CANON: generator class renames cannot reset the family",
                len({_DR._family_for(c) for c in _fam_claims}) == 1))

    # Repeated cohorts in the SAME stable family accumulate.
    _dl2 = Path(tempfile.gettempdir()) / "_eval_dream_accum.tsv"
    _dl2.unlink(missing_ok=True); _old_dl2 = P7.LEDGER; P7.LEDGER = _dl2
    try:
        for cohort in ("r1", "r2"):
            P7.register_trials([
                {"strategy": f"{cohort}-c{i}", "family": "generated::crypto",
                 "generation_source": "dream", "search_cohort_id": cohort,
                 "search_denominator": 3}
                for i in range(3)
            ])
        _accum_n, _ = _REAL_TRIAL_STATS("generated::crypto", "r2-c0",
                                        generation_source="generated")
    finally:
        P7.LEDGER = _old_dl2; _dl2.unlink(missing_ok=True)
    out.append(("DREAM-FAMILY: repeated dream cohorts accumulate in one persistent strategy family",
                _accum_n == 6))

    # Dream triage cannot burn ANY holdout lock, including when force=True is accidentally passed.
    _ro = Path(tempfile.gettempdir()) / "_eval_dream_readonly_holdout.lock"
    _ro.unlink(missing_ok=True)
    _old_mode = _os.environ.get("PENROSE_HOLDOUT_MODE")
    _old_lock_env = _os.environ.get("PENROSE_HOLDOUT_LOCK")
    _os.environ["PENROSE_HOLDOUT_MODE"] = "readonly"
    _os.environ["PENROSE_HOLDOUT_LOCK"] = str(_ro)
    _ro_res = P7.final_holdout_eval("dream", _hn, BPY, force=True)
    if _old_mode is None: _os.environ.pop("PENROSE_HOLDOUT_MODE", None)
    else: _os.environ["PENROSE_HOLDOUT_MODE"] = _old_mode
    if _old_lock_env is None: _os.environ.pop("PENROSE_HOLDOUT_LOCK", None)
    else: _os.environ["PENROSE_HOLDOUT_LOCK"] = _old_lock_env
    out.append(("DREAM-HOLDOUT: read-only mode refuses and never writes a lock (even force=True)",
                _ro_res.get("refused") is True and not _ro.exists()))

    # LLM-originated hypotheses have no external anchor. Even a positive holdout cannot let a
    # self-consistent dream claim claim the strongest external-evidence verdict.
    _old_cost = _CFG.COST_PROVENANCE
    _CFG.COST_PROVENANCE = "measured"  # isolate the source-origin cap from E2
    try:
        _dc = _claim(); _dc.source_type = "generated_hypothesis"
        _ddec = stages.p8_verdict(_dc, _bt_rs, {"holdout_sharpe": 1.0, "holdout_psr": 0.99}, False)
        _cc = _claim(); _cc.source_type = "chat"
        _cdec = stages.p8_verdict(_cc, _bt_rs, {"holdout_sharpe": 1.0, "holdout_psr": 0.99}, False)
    finally:
        _CFG.COST_PROVENANCE = _old_cost
    out.append(("DREAM-FIDELITY: generated hypotheses are capped below research-supported",
                _ddec.verdict == "watch"
                and _ddec.metrics.get("fidelity_provenance") == "self-authored-unanchored"
                and "external anchor" in _ddec.rationale))
    out.append(("CHAT-FIDELITY: chat hypotheses receive the same unanchored-source cap",
                _cdec.verdict == "watch"
                and _cdec.metrics.get("fidelity_provenance") == "self-authored-unanchored"))

    # ===================== PENROSE EDGE engine guards (WP1-WP6) ===================== #
    from penrose.concepts import extract as _extract_concept
    from penrose.corpus import build as _build_corpus
    from penrose.confirmation import validate_firewall as _validate_firewall
    from penrose.explanations import exposure_decomposition as _exposure
    from penrose.synthesize import normalize as _normalize_synthesis

    _kc = _extract_concept({
        "claim_id": "edge-kill", "statement": "noise edge", "verdict": "kill",
        "competing_explanations": [{"explanation": "carry survived", "verdict": "survives"}],
    }, use_llm=False)
    out.append(("EDGE-WP1: kill cannot emit a supported surviving explanation",
                _kc is not None and _kc.surviving_explanation == ""))

    _base = [{"concept_id": f"e{i}", "source_claim_id": f"edge-wp2-crypto-{i}",
              "statement": "positive observation",
              "created_at": "2026-01-01", "evidence_direction": "positive", "data_provenance":
              {"strategy_family": "carry", "data_domain": "crypto"}} for i in range(3)]
    _cg1 = _build_corpus(_base, min_support=3, current_year=2026)
    _more = _base + [{"concept_id": f"r{i}", "source_claim_id": f"edge-wp2-rates-{i}",
                      "statement": "positive observation",
                      "created_at": "2026-01-01", "evidence_direction": "positive", "data_provenance":
                      {"strategy_family": "yield", "data_domain": "rates"}} for i in range(3)]
    _cg2 = _build_corpus(_more, min_support=3, current_year=2026)
    out.append(("EDGE-WP2: cross-family mechanism requires two distinct domains",
                not any(n["level"] == "cross_family_mechanism" for n in _cg1["nodes"])
                and any(n["level"] == "cross_family_mechanism" for n in _cg2["nodes"])))

    _x = pd.Series(np.linspace(-1, 1, 100)); _y = 0.002 + 2 * _x
    _xd = _exposure(_y, market=_x)
    out.append(("EDGE-WP3: exposure decomposition recovers known beta",
                _xd.get("applicable") and abs(_xd["betas"]["market"] - 2) < 1e-9
                and _xd.get("survives") is True))

    _sg = {"nodes": [{"node_id": "cross-1", "level": "cross_family_mechanism"}]}
    # W4: executable contract only -- signal/trade_series/position_map (no params/param_grid/
    # conditioning/entry_exit/horizon; see synthesize.UNSUPPORTED_SEMANTICS_FIELDS).
    _sc, _sn = _normalize_synthesis("edge-s", [{
        "statement": "candidate hypothesis", "candidate_class": "testable_now",
        "strategy_class": "edge", "inspired_by": ["cross-1"],
        "spec": {
            "signal": "zscore(edge_series, 20)",
            "trade_series": "edge_series",
            "position_map": "sign",
        }}], _sg, {"series": ["edge_series"]})
    out.append(("EDGE-WP4: synthesized hypotheses are unanchored candidates with grounded lineage",
                len(_sc) == 1 and _sc[0].source_type == "synthesized_hypothesis"
                and _sn[0]["grounded"] and _sn[0]["admitted"]))

    _fw_ok, _fw_reason = _validate_firewall(
        {"data_provenance": {"data_domains": ["reserved"],
                             "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]}},
        {"epoch_id": "r", "start": "2024-01-01", "end": "2025-01-01",
         "data_domains": ["reserved"], "datasets": []})
    out.append(("EDGE-WP5: confirmation refuses reserve-touching provenance",
                not _fw_ok and "intersects" in _fw_reason))

    _noise = [{"concept_id": f"n{i}", "statement": "random observation",
               "created_at": "2026-01-01", "evidence_direction": "unknown", "data_provenance":
               {"strategy_family": f"noise-{i}", "data_domain": f"noise-{i}"}} for i in range(9)]
    _ng = _build_corpus(_noise, min_support=3, current_year=2026)
    out.append(("EDGE-WP6: noise placebo yields zero cross-family synthesis inputs",
                not any(n["level"] == "cross_family_mechanism" for n in _ng["nodes"])))

    # ============== CONFIRMATION INTEGRITY (Part A: A1 frozen-spec replay, A3 denominator) ============= #
    # A1: two admitted candidates whose formulas differ materially. confirmation._claim carries each
    # candidate's OWN frozen pipeline_spec into data_provenance["formulaic_signal_spec"]; spec_gen's
    # embedded-spec short-circuit must replay THAT exact formula, never the OTHER candidate's, and never a
    # prose reconstruction -- even though both candidates' raw claim text shares an identical, generic
    # "signal:/trade_series:" classifier marker (needed only so a plain-prose fallback would even be
    # reachable at all) and both appear in the SAME shared source.md-style text.
    from penrose.confirmation import _claim as _confirm_claim
    from penrose.pipeline import spec_gen as _spec_gen

    _generic_marker = ("Formulaic rule; signal: price(placeholder); trade_series: trade; "
                       "position_map: sign")
    _confeval_row_a = {
        "claim_id": "confeval-cA",
        "raw": {"statement": "Momentum in the underlying predicts continuation.",
                "mechanism": _generic_marker, "strategy_class": "formulaic_signal"},
        "pipeline_spec": {"claim_type": "formulaic_signal", "signal": "returns(x, 20)",
                          "trade_series": "trade", "position_map": "sign"},
    }
    _confeval_row_b = {
        "claim_id": "confeval-cB",
        "raw": {"statement": "Mean reversion in the alternate series predicts a reversal.",
                "mechanism": _generic_marker, "strategy_class": "formulaic_signal"},
        "pipeline_spec": {"claim_type": "formulaic_signal", "signal": "-zscore(y, 10)",
                          "trade_series": "trade", "position_map": "sign"},
    }
    _confeval_source_text = "\n".join([
        "# fixture synthesis run (untrusted, shared multi-candidate prose)", "",
        "## confeval-cA", "", _confeval_row_a["raw"]["statement"], "",
        f"- signal: {_confeval_row_a['pipeline_spec']['signal']}",
        f"- trade_series: {_confeval_row_a['pipeline_spec']['trade_series']}", "",
        "## confeval-cB", "", _confeval_row_b["raw"]["statement"], "",
        f"- signal: {_confeval_row_b['pipeline_spec']['signal']}",
        f"- trade_series: {_confeval_row_b['pipeline_spec']['trade_series']}", "",
    ])
    _confeval_source = type("Source", (), {
        "source_id": "confeval-src", "text": _confeval_source_text})()
    _confeval_epoch_a = {"epoch_id": "confeval-ea", "start": "2030-01-01", "end": "2030-06-30"}
    _confeval_epoch_b = {"epoch_id": "confeval-eb", "start": "2030-07-01", "end": "2030-12-31"}
    _confeval_claim_a = _confirm_claim("confeval-run", _confeval_row_a, _confeval_epoch_a, whole_search=2)
    _confeval_claim_b = _confirm_claim("confeval-run", _confeval_row_b, _confeval_epoch_b, whole_search=2)
    _old_modules = _CFG.MODULES
    _CFG.MODULES = Path(tempfile.gettempdir()) / "_eval_confeval_modules"
    try:
        _confeval_spec_a = _spec_gen.generate_spec(_confeval_claim_a, _confeval_source, use_llm=False)
        _confeval_spec_b = _spec_gen.generate_spec(_confeval_claim_b, _confeval_source, use_llm=False)
    finally:
        _CFG.MODULES = _old_modules
    out.append(("A1-CONFIRM-DISTINCT: each epoch's executed signal equals its OWN candidate's "
               "frozen signal (fails if the A1 data_provenance carry is reverted)",
                _confeval_spec_a["signal"] == _confeval_row_a["pipeline_spec"]["signal"]
                and _confeval_spec_b["signal"] == _confeval_row_b["pipeline_spec"]["signal"]
                and _confeval_spec_a["signal"] != _confeval_spec_b["signal"]))

    # A3: a confirmation claim's declared search_denominator (here 25, chosen above
    # DEFLATION_PRIOR.external_min_trials=10 so a lost/reset-to-1 denominator floored back up to 10
    # is still visibly distinguishable from the correct 25) must survive _register_run_cohorts AND
    # actually be consumed by the DSR-deflation trial count -- not just preserved as inert metadata.
    _old_denom_ledger = P7.LEDGER
    P7.LEDGER = Path(tempfile.gettempdir()) / "_eval_confeval_denom_ledger.tsv"
    P7.LEDGER.unlink(missing_ok=True)
    try:
        _confeval_denom_claim = Claim(
            claim_id="confeval-denom-c1", statement="s", mechanism="", scope="", horizon="",
            source_id="confeval-denom-src", source_span="", claimed_metric_quote="",
            applicable_strategy_class="confeval-denom-family", source_type="confirmation",
            search_cohort_id="confeval-denom-cohort", search_denominator=25,
            cohort_authoritative=True,
        )
        _confeval_denom_module = type(
            "M", (), {"__strategy_class__": "confeval-denom-family",
                     "__module_id__": "confeval-denom-family"})()
        _confeval_denom_ready = [{"claim": _confeval_denom_claim, "module": _confeval_denom_module}]
        RUN._register_run_cohorts(_confeval_denom_ready, "confeval-denom-source")
        _confeval_denom_family = _confeval_denom_ready[0]["family"]
        _confeval_denom_n, _ = _REAL_TRIAL_STATS(
            _confeval_denom_family, _confeval_denom_claim.claim_id,
            generation_source="confirmation", search_cohort_id=_confeval_denom_claim.search_cohort_id)
    finally:
        P7.LEDGER = _old_denom_ledger
    out.append(("A3-CONFIRM-DENOM: confirmation's declared search_denominator=25 survives cohort "
               "registration and the DSR gate's n_trials consumes 25, not a reset-to-1 per-run "
               "family size (floored to 10)",
                _confeval_denom_claim.search_denominator == 25
                and _confeval_denom_n == 25))

    # ===================== Falsification-gate battery (G1/G3) ===================== #
    from scripts.calibration_persistence import (
        block_flip as _block_flip,
        dead_persistent_series as _dead_persistent_series,
        per_period_flip as _per_period_flip,
        real_btc_returns as _real_btc_returns,
        verdict_for_dead_persistent as _verdict_for_dead_persistent,
        verdict_for_return_momentum as _verdict_for_return_momentum,
    )

    _ret = _real_btc_returns()
    _pp_ok = True
    _block_ok = True
    for _k in range(5):
        _pp = _per_period_flip(_ret, np.random.default_rng(411_000 + _k))
        _pv, _ = _verdict_for_return_momentum(_pp, 0.0, name="eval_persist_pp")
        _pp_ok = _pp_ok and _pv not in ("watch", "research-supported")
        _bf = _block_flip(_ret, np.random.default_rng(420_000 + _k), 12)
        _bv, _ = _verdict_for_return_momentum(_bf, 0.0, name="eval_persist_b12")
        _block_ok = _block_ok and _bv != "research-supported"
    out.append(("CALIB-PERSIST-1: block-preserving drift-destroyed null never certifies",
                _block_ok))
    out.append(("CALIB-PERSIST-2: per-period sign-flip null never reaches watch+",
                _pp_ok))
    _dead = _verdict_for_dead_persistent(seed=430_000)
    out.append(("CALIB-DEAD-1: dead-but-persistent null never reaches watch+",
                _dead in ("kill", "underpowered", "insufficient_data")))
    # Degenerate dead-state helper fails clearly instead of surfacing a raw numeric traceback.
    _dead_msg = ""
    try:
        _dead_persistent_series(n=10, seed=1)
    except ValueError as e:
        _dead_msg = str(e)
    out.append(("CALIB-DEAD: degenerate series has a clear failure message",
                "at least 40 observations" in _dead_msg))

    # ===================== CPCV / overfitting-lens invariants ===================== #
    _cidx = _idx(160)
    _crng = np.random.default_rng(10)
    _over = pd.Series(np.r_[
        _crng.normal(0.006, 0.001, 80),
        _crng.normal(-0.008, 0.001, 80),
    ], index=_cidx)
    _persist = pd.Series(np.random.default_rng(11).normal(0.008, 0.001, 160), index=_cidx)
    _cv_over = R.cpcv(_over, BPY, n_groups=8, k_test=2, embargo_frac=0.01, seed=3)
    _cv_persist = R.cpcv(_persist, BPY, n_groups=8, k_test=2, embargo_frac=0.01, seed=3)
    out.append(("CPCV: early-edge/later-loss series is caught as overfit",
                _cv_over.get("ran") is True
                and _cv_over.get("prob_oos_loss", 0) >= 0.50
                and _cv_over.get("overfit") is True
                and _cv_over.get("pbo") is None))
    out.append(("CPCV: persistent edge survives the combinatorial loss lens",
                _cv_persist.get("ran") is True
                and _cv_persist.get("prob_oos_loss") == 0.0
                and _cv_persist.get("overfit") is False))

    def _cpcv_bt(cv):
        return {"psr": 0.98, "dsr": 0.98, "edge_t": 3.0, "n_oos": 1200,
                "bars_per_year": BPY, "oos_sharpe": 1.2, "is_sharpe": 1.0,
                "n_trials": 1,
                "three_fold": {"folds": [1, 1, 1], "consistent": True},
                "capacity_usd": 1e6,
                "bootstrap": {"edge_ci_includes_zero": False},
                "permutation": {"p_value": 0.01},
                "regime": {"fragile": False}, "walk_forward": {},
                "capacity_ci": {}, "cpcv": cv}

    _base_cpcv_dec = stages.p8_verdict(_claim(), _cpcv_bt({}), {}, False)
    _over_cpcv_dec = stages.p8_verdict(_claim(), _cpcv_bt(_cv_over), {}, False)
    _persist_cpcv_dec = stages.p8_verdict(_claim(), _cpcv_bt(_cv_persist), {}, False)
    _rank = {"kill": 0, "underpowered": 1, "insufficient_data": 1, "watch": 2, "research-supported": 3}
    out.append(("CPCV: overfit lens can only demote a borderline survivor",
                _rank[_over_cpcv_dec.verdict] <= _rank[_base_cpcv_dec.verdict]
                and "CPCV overfit" in _over_cpcv_dec.rationale))
    out.append(("CPCV: persistent edge leaves the borderline verdict unchanged",
                _persist_cpcv_dec.verdict == _base_cpcv_dec.verdict
                and _persist_cpcv_dec.kill_reason == _base_cpcv_dec.kill_reason))
    _short_cv = R.cpcv(pd.Series([0.1, -0.1, 0.2], index=_idx(3)), BPY)
    _skip_cpcv_dec = stages.p8_verdict(_claim(), _cpcv_bt(_short_cv), {}, False)
    out.append(("CPCV: graceful skip is inert for verdicts",
                _short_cv.get("ran") is False
                and _skip_cpcv_dec.verdict == _base_cpcv_dec.verdict
                and _skip_cpcv_dec.kill_reason == _base_cpcv_dec.kill_reason))

    # --- W1 (learning-integrity work order): distillation must see latest-live decisions ---
    # only, never phantom superseded history (mirrors the measured 225-kill-rows-visible-vs-
    # 50-actually-live corpus defect at HEAD 565cb30). Fixture: 3 identities stay live kills;
    # 3 more identities were ALSO killed the same way but are now superseded (a later row
    # reuses their decision_id with verdict=superseded, per pipeline/run.py's supersede
    # docs) -- so naive full-physical-row iteration still sees 6 structural "kill" rows for
    # the group (the dead identities' now-stale kill row is still sitting in the file), while
    # the canonical latest-live reader correctly excludes the 3 dead identities entirely,
    # leaving 3. (3-vs-6, not the measured corpus's exact 2-vs-6: propose_principles enforces
    # a hard `max(3, ...)` statistical-significance floor -- an intentional gate this work
    # order must not weaken -- so the smallest floor-respecting fixture that still isolates
    # the identical defect mechanism is 3 live / 3 phantom-dead, not 2 live / 4 phantom-dead.)
    from penrose.learning import distill_principles as _w1_distill_principles
    from penrose.learning import load_decision_records as _w1_load_decision_records

    _w1_dir = Path(tempfile.mkdtemp(prefix="penrose_eval_w1_"))
    _w1_decisions = _w1_dir / "decisions.jsonl"
    _w1_analysis = _w1_dir / "analysis_index.jsonl"  # deliberately absent -> supplements fail open
    _w1_rows = []
    for _i in range(3):
        _w1_rows.append({
            "decision_id": f"w1-live-{_i}", "claim_id": f"w1-live-{_i}-claim",
            "verdict": "kill", "kill_reason": "in_sample_only",
            "domain": "eval-w1-domain", "logged_at": "2026-01-01T00:00:00Z",
        })
    for _i in range(3):
        _dead_id = f"w1-dead-{_i}"
        _w1_rows.append({
            "decision_id": _dead_id, "claim_id": f"{_dead_id}-claim",
            "verdict": "kill", "kill_reason": "in_sample_only",
            "domain": "eval-w1-domain", "logged_at": "2025-01-01T00:00:00Z",
        })
        _w1_rows.append({  # supersession marker -- reuses _dead_id, kills the identity
            "decision_id": _dead_id, "verdict": "superseded", "type": "supersession_marker",
            "logged_at": "2026-01-01T00:00:00Z",
        })
    _w1_decisions.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in _w1_rows))

    _w1_live_recs = _w1_load_decision_records(decisions_path=_w1_decisions, analysis_path=_w1_analysis)
    _w1_naive_recs = _w1_load_decision_records(decisions_path=_w1_decisions, analysis_path=_w1_analysis,
                                               include_superseded=True)
    _w1_live_principles = _w1_distill_principles(records=_w1_live_recs)
    _w1_naive_principles = _w1_distill_principles(records=_w1_naive_recs)

    def _w1_find(principles):
        return next((p for p in principles if p.get("kill_reason") == "in_sample_only"
                    and p.get("domain") == "eval-w1-domain"), None)

    _w1_live_p, _w1_naive_p = _w1_find(_w1_live_principles), _w1_find(_w1_naive_principles)
    out.append(("W1: distillation cites LIVE kills only (3), not phantom superseded history "
               "(6) -- mirror of the measured 225-vs-50 corpus defect",
               _w1_live_p is not None and _w1_naive_p is not None
               and _w1_live_p.get("supporting_kill_count") == 3
               and _w1_naive_p.get("supporting_kill_count") == 6))

    # --- W2 (learning-integrity work order): confirmation confirms discovery survivors only. ---
    # Planted mirror of the actual bypass: a `generated_only` manifest (candidates were never
    # run through discovery at all) reaching confirm_run() used to consume one reserve epoch per
    # structurally-admitted candidate -- including discovery kills and data failures, since
    # `admitted` (generation-time structural admission) was used as the confirmable set instead
    # of a discovery-survivor shortlist.
    from penrose.confirmation import confirm_run as _w2_confirm_run

    _w2_dir = Path(tempfile.mkdtemp(prefix="penrose_eval_w2_"))
    _w2_root = _w2_dir / "w2-bypass-run"
    _w2_root.mkdir(parents=True)
    (_w2_root / "manifest.json").write_text(json.dumps({
        "status": "generated_only", "generation_budget": 1, "candidates_generated": 1,
        "dream_run_id": "w2-bypass-run", "synthesis_run_id": "w2-bypass-run",
        "source_type": "synthesized_hypothesis", "artifact_dir": str(_w2_root)}))
    (_w2_root / "candidates.normalized.jsonl").write_text(json.dumps({
        "claim_id": "w2-bypass-run-c001", "raw_hypothesis_id": "raw-1", "admitted": True,
        "raw": {"statement": "candidate", "strategy_class": "x"},
        "pipeline_spec": {"claim_type": "formulaic_signal", "signal": "price(sig)",
                         "trade_series": "trade", "position_map": "sign"},
        "data_provenance": {"periods": [{"start": "2020-01-01", "end": "2021-01-01"}]},
    }) + "\n")
    (_w2_root / "source.md").write_text("# frozen synthesis (untrusted shared prose)")

    _old_archives, _old_reserve = _CFG.SYNTHESIS_ARCHIVES, _CFG.CONFIRMATION_RESERVE
    _CFG.SYNTHESIS_ARCHIVES = _w2_dir
    _CFG.CONFIRMATION_RESERVE = {"reserve_id": "reserve",
                                 "epochs": [{"epoch_id": "e0", "start": "2024-01-01",
                                            "end": "2024-12-31"}]}
    try:
        _w2_result = _w2_confirm_run("w2-bypass-run")
    finally:
        _CFG.SYNTHESIS_ARCHIVES, _CFG.CONFIRMATION_RESERVE = _old_archives, _old_reserve

    out.append(("W2: confirmation refuses a generated_only run reaching it -- the exact bypass "
               "this order fixes (discovery must complete, and the candidate must be a "
               "discovery survivor, before it can consume a reserve epoch)",
               _w2_result.get("status") == "refused"
               and _w2_result.get("reason") == "confirmation requires a completed discovery run"))

    # --- WQ (evidence-cards work order): dependence-aware support ------------------------------
    # Fixture modeled on the real corpus shape (the actual WorldQuant/Kakushadze 101-alpha batch:
    # 83 claims, 45 kills, ONE run_id, ZERO backtest_ledger rows -- see evidence_cards._cohort_id's
    # docstring): 45 kill decisions sharing ONE cohort/source/window (via a shared `run_id`, the
    # ledger-absent fallback), plus 2 kills from 2 distinct cohorts/sources. Under naive
    # distinct-claim counting these 45 can masquerade as 45 independent studies; the dependence
    # vector must report them as ONE independent unit.
    _wq_dir = Path(tempfile.mkdtemp(prefix="penrose_eval_wq_"))
    _wq_decisions = _wq_dir / "decisions.jsonl"
    _wq_rows = []
    for _i in range(45):
        _wq_rows.append({
            "decision_id": f"wq-eval-{_i}", "claim_id": f"wq-eval-{_i}", "verdict": "kill",
            "kill_reason": "in_sample_only", "source_id": "wq-source-shared",
            "run_id": "wq-eval-cohort", "strategy_class": "cross_sectional_alpha",
        })
    for _i in range(2):
        _wq_rows.append({
            "decision_id": f"wq-eval-indep-{_i}", "claim_id": f"wq-eval-indep-{_i}",
            "verdict": "kill", "kill_reason": "in_sample_only",
            "source_id": f"wq-indep-source-{_i}", "run_id": f"wq-indep-cohort-{_i}",
            "strategy_class": "cross_sectional_alpha",
        })
    _wq_decisions.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in _wq_rows))
    _wq_missing = _wq_dir / "does_not_exist"

    _wq_cards = evidence_cards.build_cards(
        decisions_path=_wq_decisions, analysis_path=_wq_missing / "analysis_index.jsonl",
        ledger_path=_wq_missing / "backtest_ledger.tsv", specs_dir=_wq_missing / "_specs",
        concepts_path=_wq_missing / "concepts.jsonl")
    _wq_cohort_cards = [c for c in _wq_cards if c["claim_id"].startswith("wq-eval-")
                       and "indep" not in c["claim_id"]]
    _wq_indep_cards = [c for c in _wq_cards if "indep" in c["claim_id"]]
    _wq_dep_cohort = evidence_cards.dependence_vector(_wq_cohort_cards)
    _wq_dep_indep = evidence_cards.dependence_vector(_wq_indep_cards)

    out.append(("WQ-1: 45 claims sharing one cohort/source aggregate to n_claims=45, "
               "n_cohorts_known=1, n_sources=1, independence_basis=1 (one study, not 45)",
               _wq_dep_cohort == {
                   "n_trials": 45, "n_claims": 45, "n_cohorts_known": 1,
                   "unknown_cohort_claims": 0, "n_sources": 1,
                   "n_independent_datasets": None, "n_nonoverlapping_periods": None,
                   "independence_basis": 1,
               }))
    out.append(("WQ-2: 2 claims from 2 distinct cohorts/sources aggregate to n_claims=2, "
               "n_cohorts_known=2, n_sources=2, independence_basis=2 (genuinely independent)",
               _wq_dep_indep == {
                   "n_trials": 2, "n_claims": 2, "n_cohorts_known": 2,
                   "unknown_cohort_claims": 0, "n_sources": 2,
                   "n_independent_datasets": None, "n_nonoverlapping_periods": None,
                   "independence_basis": 2,
               }))

    # corpus.py: the 45-member cohort's family-level CONFIDENCE must be computed over the
    # collapsed independence unit (1), not averaged across 45 per-claim representative rows.
    # 44 of the 45 concepts are stale (2016, far outside CORPUS_HALF_LIFE_YEARS); exactly 1 is
    # fresh (2026, the current year -- decay 1.0). The old (pre-fix) behavior averages all 45
    # per-claim representatives (~0.196: swamped by the 44 stale rows); the fixed behavior
    # collapses the whole shared cohort to its ONE newest representative (decay 1.0 exactly) --
    # a revert of corpus.py's `_confidence` call back to `_representative_rows` (S6F-1's basis)
    # makes this assertion fail, which is the required revert-check for this planted eval.
    _wq_cohort_index = evidence_cards.claim_cohort_index(_wq_cohort_cards)
    _wq_concepts = [
        {"concept_id": f"wq-eval-concept-{_i}", "source_claim_id": f"wq-eval-{_i}",
         "statement": "wq eval shared statement", "reusable_principle": "wq eval shared statement",
         "evidence_direction": "negative",
         "created_at": "2026-01-01" if _i == 0 else "2016-01-01",
         "data_provenance": {"strategy_family": "wq-eval-family", "data_domain": "wq-eval-domain"}}
        for _i in range(45)
    ]
    _wq_graph = corpus.build(_wq_concepts, min_support=3, current_year=2026,
                             cohort_index=_wq_cohort_index)
    _wq_family = next(
        (n for n in _wq_graph["nodes"] if n.get("level") == "family_principle"
         and n.get("family") == "wq-eval-family"), None)
    out.append(("WQ-3: corpus family confidence for the 45-claim single-cohort family uses "
               "basis 1 (a 45-member cohort is ONE study), not the distinct-claim count",
               _wq_family is not None
               and _wq_family.get("support_count") == 45
               and _wq_family.get("independence_basis") == 1
               and _wq_family.get("confidence", 0) > 0.9))
    return out


def main() -> None:
    rows = []
    for name, build, expect_v, expect_k in CASES:
        rng = np.random.default_rng(42)
        net = build(rng)
        dec, bt = _verdict(net)
        vpass = dec.verdict in expect_v
        kpass = expect_k is None or expect_k in str(dec.kill_reason or "")
        rows.append((name, dec.verdict, dec.kill_reason, expect_v, expect_k, vpass and kpass))

    print("== verdict ground-truth ==")
    print(f"{'case':28s} {'verdict':20s} {'kill_reason':16s} {'expected':30s} result")
    print("-" * 100)
    for name, v, k, ev, ek, ok in rows:
        exp = "|".join(ev) + (f" /{ek}" if ek else "")
        print(f"{name:28s} {v:20s} {str(k or '-'):16s} {exp:30s} {'OK' if ok else 'FAIL'}")

    inv = invariants()
    print("\n== regression invariants ==")
    for name, ok in inv:
        print(f"{name:60s} {'OK' if ok else 'FAIL'}")

    all_rows = [r[-1] for r in rows] + [ok for _, ok in inv]
    npass, total = sum(all_rows), len(all_rows)
    print("-" * 100)
    print(f"{npass}/{total} passed")
    sys.exit(0 if npass == total else 1)


if __name__ == "__main__":
    from penrose.script_guard import run_guarded

    run_guarded(
        main,
        label="eval",
        hint="Re-run with PENROSE_DEBUG=1 for details.",
    )
