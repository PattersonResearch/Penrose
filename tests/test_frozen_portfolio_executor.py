import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import frozen_portfolio


def _spec(keys, *, end="2021-03-05", benchmark=False, missing_instrument="require_all_legs", weights=None):
    weights = weights or [1.0 / len(keys)] * len(keys)
    spec = {
        "schema_version": 1, "strategy_class": "frozen_portfolio", "strategy_family": "unit-frozen",
        "legs": [
            {"leg_id": key, "catalog_key": key, "reviewed_rule_class": "ewmac_set", "weight": weight}
            for key, weight in zip(keys, weights, strict=True)
        ],
        "combination": {"method": "declared_weights", "normalization": "sum_abs_to_one"},
        "missing_instrument": missing_instrument,
        "rebalance": {"clock": "daily", "phase": None, "execution_lag_bars": 1},
        "risk_scaling": {"method": "per_leg_volatility_target", "vol_target": .15, "vol_window": 32, "max_leverage": 4.0},
        "data_convention": {"roll_convention": "pinnacle_continuous_back_adjusted", "price_adjustment": "back_adjusted", "bad_print_guard": {"ret_clip": .5}},
        "costs": {"execution": {"venue": "cme", "instrument": "futures", "order_mode": "taker"}},
        "calendar": {
            "common_date_policy": (
                "intersection_all_legs"
                if missing_instrument == "require_all_legs" else "union_active_legs"
            ),
            "timezone": "UTC",
        },
        "data_cutoff": {"start": "2020-01-01", "end": end},
        "selection_lineage": {"status": "not_declared", "universe_rule": "declared", "weights_provenance": "declared", "design_window": "not_declared"},
        "search": {"cohort_id": "unit", "denominator": 1, "source": "operator"},
    }
    if benchmark:
        spec["benchmark_metric"] = {"metric": "sharpe_ann", "claimed": -10.0, "comparison": "at_least", "tolerance": 0.5}
    spec["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(spec)
    return spec


def _claim():
    return Claim("frozen-executor", "", "", "", "daily", "unit", "", "", applicable_strategy_class="frozen_portfolio")


def _bundle(keys=("a", "b"), n=430, *, truncate=None):
    index = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    series = {}
    for offset, key in enumerate(keys):
        returns = .002 * np.sin(np.arange(n) / (7 + offset)) + .0005 * np.cos(np.arange(n) / (17 + offset))
        prices = pd.Series((100 + offset * 10) * np.cumprod(1 + returns), index=index)
        if truncate == key:
            prices = prices.iloc[:-20]
        series[key] = Series(key, prices, "unit", "usd")
    return DataBundle(series=series)


def _run(spec, bundle):
    return frozen_portfolio.build_module(spec, _claim()).run(bundle, _claim(), .0001)


def _leg_matrix(spec, bundle):
    canonical = frozen_portfolio.canonical_spec(spec)
    pieces, positions = [], []
    for leg in canonical["legs"]:
        price = frozen_portfolio._clean(bundle.get(leg["catalog_key"]))
        net, held, _ = frozen_portfolio._instrument_net(
            price, .0001, leg["reviewed_rule_class"], canonical["risk_scaling"], .5,
        )
        pieces.append(net.rename(leg["leg_id"]))
        positions.append(held.rename(leg["leg_id"]))
    return pd.concat(pieces, axis=1), pd.concat(positions, axis=1)


def _staggered_bundle(keys=("a", "b", "c")):
    bundle = _bundle(keys)
    bundle.series["c"].data = bundle.series["c"].data.iloc[100:]
    return bundle


def test_lags_volatility_and_cutoff_are_causal():
    spec = _spec(("a", "b"))
    bundle = _bundle()
    base = _run(spec, bundle)
    assert base["ok"] is True
    changed = _bundle()
    changed.series["a"].data.iloc[-1] *= 1.4
    rerun = _run(spec, changed)
    assert rerun["positions"].iloc[-1] == base["positions"].iloc[-1]
    assert rerun["net"].iloc[-1] != base["net"].iloc[-1]
    cutoff = _spec(("a", "b"), end="2020-12-31")
    pd.testing.assert_series_equal(_run(cutoff, bundle)["net"], _run(cutoff, changed)["net"])


def test_confirmation_window_warms_causally_but_scores_only_committed_bars():
    spec = _spec(("a", "b"), end="2020-12-31")
    module = frozen_portfolio.build_module(spec, _claim())
    window = {"start": "2021-01-01", "end": "2021-03-05"}
    result = module.run_confirmation_window(_bundle(), _claim(), .0001, window)
    assert result["ok"] is True
    assert str(result["net"].index.min().date()) >= window["start"]
    assert str(result["net"].index.max().date()) <= window["end"]
    # The declaration remains the same immutable hash after the window runner.
    assert spec["frozen_spec_hash"] == frozen_portfolio.frozen_spec_hash(spec)


def test_all_leg_intersection_preserves_earlier_values_and_declared_weight_fidelity():
    spec = _spec(("a", "b"))
    full = _run(spec, _bundle())
    truncated = _run(spec, _bundle(truncate="b"))
    assert truncated["ok"] is True
    pd.testing.assert_series_equal(full["net"].reindex(truncated["net"].index), truncated["net"])
    canonical = frozen_portfolio.canonical_spec(spec)
    pieces = []
    for leg in canonical["legs"]:
        price = frozen_portfolio._clean(_bundle().get(leg["catalog_key"]))
        net, _, _ = frozen_portfolio._instrument_net(price, .0001, leg["reviewed_rule_class"], canonical["risk_scaling"], .5)
        pieces.append(net.rename(leg["leg_id"]))
    matrix = pd.concat(pieces, axis=1).dropna(how="any")
    expected = matrix.mul([.5, .5], axis=1).sum(axis=1).rename("frozen_portfolio_net")
    pd.testing.assert_series_equal(full["net"], expected, check_exact=True)
    assert full["net"].to_numpy().tobytes() == expected.to_numpy().tobytes()
    assert full["frozen_portfolio"]["weight_drift"] == {
        "max_l1": 0.0, "median_l1": 0.0, "frac_dates_drifted": 0.0,
    }
    active = full["frozen_portfolio"]["active_summary"]
    assert active["active_min"] == active["active_median"] == active["active_max"] == 2
    assert active["frac_dates_full"] == 1.0


def test_missing_leg_reproduction_and_degenerate_inputs_fail_cleanly():
    spec = _spec(("a", "b"), benchmark=True)
    missing = _run(spec, _bundle(("a",)))
    assert missing == {"ok": False, "reason": "data_unavailable: frozen_portfolio missing declared leg(s)"}
    out = _run(spec, _bundle())
    reproduction = out["frozen_portfolio"]["reproduction"]
    realized = out["net"].mean() / out["net"].std(ddof=1) * np.sqrt(252)
    assert reproduction["realized_sharpe_ann"] == realized
    assert reproduction["reproduced"] is True
    bad = _bundle(n=1)
    assert _run(spec, bad)["ok"] is False


def test_twin_matches_reviewed_futures_panel_primitive_on_the_same_fixture():
    path = Path(__file__).parents[1] / "modules" / "futures_panel_trend_multi" / "impl.py"
    if not path.is_file():
        pytest.skip("reviewed futures-panel fixture is not included in the public distribution")
    module_spec = importlib.util.spec_from_file_location("panel_twin", path)
    panel = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(panel)
    keys = tuple(panel.SYMBOLS[:5])
    bundle = _bundle(keys, n=430)
    frozen = _run(
        _spec(
            keys, end="2021-03-05",
            missing_instrument={"policy": "min_active_renormalize", "min_active": 5},
        ),
        bundle,
    )
    panel_out = panel.run(bundle, _claim(), .0001)
    assert frozen["ok"] is panel_out["ok"] is True
    pd.testing.assert_series_equal(frozen["net"], panel_out["net"].rename("frozen_portfolio_net"), check_exact=True)


def test_min_active_future_truncation_is_causal_for_earlier_portfolio_values():
    spec = _spec(
        ("a", "b", "c"),
        missing_instrument={"policy": "min_active_renormalize", "min_active": 2},
    )
    full = _run(spec, _bundle(("a", "b", "c")))
    truncated_bundle = _bundle(("a", "b", "c"), truncate="c")
    truncated = _run(spec, truncated_bundle)
    assert full["ok"] is truncated["ok"] is True
    last_c_date = truncated_bundle.series["c"].data.index[-1].tz_localize(None)
    pd.testing.assert_series_equal(
        full["net"].loc[:last_c_date].reindex(
            truncated["net"].loc[:last_c_date].index,
        ),
        truncated["net"].loc[:last_c_date],
        check_exact=True,
    )


def test_min_active_hold_weight_dilutes_thin_dates_without_growing_a_leg():
    spec = _spec(
        ("a", "b", "c"),
        missing_instrument={"policy": "min_active_hold_weight", "min_active": 2},
    )
    bundle = _staggered_bundle()
    out = _run(spec, bundle)
    matrix, _ = _leg_matrix(spec, bundle)
    active = matrix.notna().sum(axis=1)
    thin = matrix.index[active == 2]
    assert len(thin) > 0
    date = thin[0]
    expected = matrix.loc[date].fillna(0.0).sum() / 3.0
    active_mean = matrix.loc[date].mean(skipna=True)
    assert out["net"].loc[date] == expected
    assert out["net"].loc[date] == pytest.approx(active_mean * (2.0 / 3.0))


def test_min_active_positions_and_cost_turnover_use_effective_weights():
    spec = _spec(
        ("a", "b", "c"),
        missing_instrument={"policy": "min_active_renormalize", "min_active": 2},
    )
    bundle = _staggered_bundle()
    out = _run(spec, bundle)
    matrix, held = _leg_matrix(spec, bundle)
    active = matrix.notna().reindex(out["net"].index)
    weights = pd.Series(1.0 / 3.0, index=matrix.columns)
    effective = active.mul(weights, axis=1).div(active.mul(weights.abs(), axis=1).sum(axis=1), axis=0)
    expected_positions = held.reindex(out["net"].index).abs().mul(effective.abs(), axis=1).sum(axis=1)
    declared_positions = held.reindex(out["net"].index).abs().mul(weights.abs(), axis=1).sum(axis=1)
    pd.testing.assert_series_equal(
        out["positions"], expected_positions.rename("frozen_portfolio_position"), check_exact=True,
    )
    thin = active.sum(axis=1) == 2
    assert not np.array_equal(
        out["positions"].diff().loc[thin].to_numpy(), declared_positions.diff().loc[thin].to_numpy(),
    )


def test_referee_perturbations_are_deterministic_and_do_not_mutate_the_spec():
    spec = _spec(("a", "b", "c"), missing_instrument={"policy": "min_active_renormalize", "min_active": 2})
    original = frozen_portfolio.sha256_json(spec)
    module = frozen_portfolio.build_module(spec, _claim())
    probes = (
        {"name": "start_jitter_21", "start_offset_bars": 21},
        {"name": "lag_plus_one", "execution_lag_bars": 2},
        {"name": "costs_x1.5", "cost_multiplier": 1.5},
        {"name": "jackknife_drop_a", "exclude_leg_id": "a"},
    )
    assert frozen_portfolio.BATTERY_VERSION == 1
    assert frozen_portfolio.BATTERY_START_JITTER_BARS == (21, 63, 126)
    assert tuple(probe["name"] for probe in frozen_portfolio.referee_perturbations(spec)) == (
        "start_jitter_21", "start_jitter_63", "start_jitter_126", "lag_plus_one",
        "costs_x1.5", "jackknife_drop_a", "jackknife_drop_b", "jackknife_drop_c",
    )
    for probe in probes:
        first = module.run_perturbed(_bundle(("a", "b", "c")), _claim(), .0001, probe)
        second = module.run_perturbed(_bundle(("a", "b", "c")), _claim(), .0001, probe)
        assert first["ok"] is second["ok"] is True
        pd.testing.assert_series_equal(first["net"], second["net"], check_exact=True)
    assert frozen_portfolio.sha256_json(spec) == original
    assert frozen_portfolio.frozen_spec_hash(spec) == spec["frozen_spec_hash"]
