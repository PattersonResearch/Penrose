"""Slice 6 full-window reserve evaluator and calibrated power contract."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from penrose.brain import Claim
from penrose.pipeline import confirmation_eval


def _claim(direction="positive"):
    return Claim(claim_id="c1", statement="", mechanism="", scope="", horizon="1d",
                 source_id="test", source_span="", claimed_metric_quote="",
                 applicable_strategy_class="test", data_provenance={"formulaic_signal_spec": {
                     "claim_type": "formulaic_signal", "signal": "price(sig)",
                     "trade_series": "trade", "position_map": "sign",
                     "confirmation_expected_direction": direction}})


def _execution(monkeypatch, net, *, bars_per_year=252.0):
    class Module:
        def run(self, *_args):
            return {"ok": True, "net": pd.Series(net), "bars_per_year": bars_per_year}
    monkeypatch.setattr(confirmation_eval.formulaic_signal, "build_module", lambda *_args: Module())


def test_full_window_scoring_uses_every_reserve_observation(monkeypatch):
    _execution(monkeypatch, np.tile([0.012, -0.004], 350))
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=20,
        discovery_decision={"holdout_sharpe": 2.0})
    assert result["evaluated_observations"] == 700


def test_capped_strong_discovery_effect_can_confirm_on_700_daily_bars(monkeypatch):
    _execution(monkeypatch, np.tile([0.012, -0.004], 350))
    # Two is the smallest confirmation denominator that carries multiplicity.
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=2,
        discovery_decision={"holdout_sharpe": 2.0})
    assert result["delta_annual"] == 1.5
    assert result["status"] == "confirmed"


def test_modest_discovery_effect_is_underpowered_with_minimum_detectable_sharpe(monkeypatch):
    _execution(monkeypatch, np.tile([0.01, -0.004], 300))
    # Two is the smallest confirmation denominator that carries multiplicity.
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=2,
        discovery_decision={"oos_sharpe": 1.0})
    assert result["status"] == "underpowered"
    assert result["min_detectable_annual_sharpe"] is not None


def test_alpha_is_one_sided_point_zero_five_not_family_budget(monkeypatch):
    _execution(monkeypatch, np.tile([0.012, -0.004], 350))
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=10_000,
        discovery_decision={"full_sharpe": 2.0})
    expected = math.ceil(((confirmation_eval.stats.norm.ppf(.95) + confirmation_eval.stats.norm.ppf(.80))
                          / (1.5 / math.sqrt(252))) ** 2)
    assert result["alpha"] == .05
    assert result["beta"] == .20
    assert result["required_n"] == expected


def test_confirmation_never_mutates_discovery_decision(monkeypatch):
    _execution(monkeypatch, np.tile([-0.012, 0.004], 350))
    discovery = {"claim_id": "c1", "verdict": "watch", "holdout_sharpe": 2.0}
    before = dict(discovery)
    # Two is the smallest confirmation denominator that carries multiplicity.
    result = confirmation_eval.confirmation_evaluate(_claim(), object(), {}, denominator=2,
                                                     discovery_decision=discovery)
    assert result["status"] == "refuted_on_reserve"
    assert discovery == before


def test_larger_search_denominator_only_lowers_dsr(monkeypatch):
    _execution(monkeypatch, np.tile([0.012, -0.004], 350))
    low = confirmation_eval.confirmation_evaluate(_claim(), object(), {}, denominator=2,
                                                  discovery_decision={"holdout_sharpe": 2.0})
    high = confirmation_eval.confirmation_evaluate(_claim(), object(), {}, denominator=200,
                                                   discovery_decision={"holdout_sharpe": 2.0})
    assert high["dsr"] <= low["dsr"]


def test_overlapping_position_noise_is_not_confirmed(monkeypatch):
    rng = np.random.default_rng(71)
    # A 30-bar hold turns iid innovations into strongly correlated overlapping returns.
    _execution(monkeypatch, np.repeat(rng.normal(0.0, 0.01, 24), 30), bars_per_year=24.0)
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=20,
        discovery_decision={"holdout_sharpe": 2.5})
    assert result["status"] != "confirmed"


def test_clean_iid_strong_edge_still_confirms(monkeypatch):
    rng = np.random.default_rng(0)
    _execution(monkeypatch, rng.normal(0.003, 0.01, 700))
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=20,
        discovery_decision={"holdout_sharpe": 2.0})
    assert result["status"] == "confirmed"


def test_too_small_confirmation_denominator_cannot_confirm(monkeypatch):
    _execution(monkeypatch, np.tile([0.012, -0.004], 350))
    result = confirmation_eval.confirmation_evaluate(
        _claim(), object(), {}, denominator=1,
        discovery_decision={"holdout_sharpe": 2.0})
    assert result["status"] == "cannot_confirm"
    assert "denominator" in result["reason"]


def test_persistent_series_has_materially_smaller_effective_sample(monkeypatch):
    rng = np.random.default_rng(4)
    values = np.repeat(rng.normal(size=12), 60)
    n_eff, details = confirmation_eval.effective_sample_size(values)
    assert n_eff < len(values) / 4
    assert details["lags"] > int(len(values) ** (1 / 3))
