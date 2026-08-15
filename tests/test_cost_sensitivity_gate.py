from __future__ import annotations

from collections import Counter
from copy import deepcopy

import numpy as np
import pandas as pd

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import p7_backtest, stages


def _claim(claim_id: str = "cost-sensitivity") -> Claim:
    return Claim(
        claim_id=claim_id,
        statement="cost-sensitivity control",
        mechanism="",
        scope="",
        horizon="",
        source_id="unit",
        source_span="cost-sensitivity control",
        claimed_metric_quote="",
    )


def _survivor_backtest(margin: float | None) -> dict:
    configured_cost = 0.0005
    return {
        "psr": 0.99,
        "dsr": 0.95,
        "edge_t": 3.0,
        "n_oos": 240,
        "n_trials": 10,
        "oos_sharpe": 1.5,
        "bars_per_year": 252.0,
        "three_fold": {
            "folds": [1.2, 1.1, 1.3],
            "consistent": True,
            "fold_n": [80, 80, 80],
            "min_fold_t": 1.1,
        },
        "capacity_usd": 1_000_000,
        "bootstrap": {},
        "permutation": {},
        "regime": {},
        "cost_provenance": "measured",
        "cost_sensitivity": {
            "breakeven_cost_frac": (
                None if margin is None else configured_cost * margin
            ),
            "configured_cost_frac": configured_cost,
            "margin": margin,
        },
    }


def test_cost_sensitivity_gate_is_enabled_by_default():
    assert config.COST_SENSITIVITY_GATE == {
        "enabled": True,
        "min_margin": 2.0,
        "model_error_inflation": 1.25,
    }


def test_planted_optimistic_fill_is_monotonically_downgraded(monkeypatch):
    # The planted edge has only 1.2x breakeven room over modeled cost.
    thin = _survivor_backtest(margin=1.2)
    original = deepcopy(thin)
    holdout = {"holdout_sharpe": 1.0, "holdout_psr": 1.0}

    monkeypatch.setattr(
        config, "COST_SENSITIVITY_GATE", {"enabled": False, "min_margin": 1.5}
    )
    ungated = stages.p8_verdict(_claim("thin-ungated"), thin, holdout, synthetic=False)

    monkeypatch.setattr(
        config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5}
    )
    gated = stages.p8_verdict(_claim("thin-gated"), thin, holdout, synthetic=False)
    watch_gated = stages.p8_verdict(_claim("thin-watch"), thin, {}, synthetic=False)

    assert ungated.verdict == "research-supported"
    assert gated.verdict == "watch"
    assert gated.kill_reason is None
    assert watch_gated.verdict == "watch"
    assert watch_gated.kill_reason is None
    for decision in (gated, watch_gated):
        assert decision.metrics["evidence_type"] == "constraint:cost"
        assert decision.metrics["basis"] == "measured"
        assert decision.metrics["breakeven_cost_frac"] == 0.0006
        assert decision.metrics["configured_cost_frac"] == 0.0005
        assert decision.metrics["margin"] == 1.2
        assert decision.metrics["severity"] == "under_buffered"
    assert thin == original


def test_fat_or_unavailable_cost_margin_leaves_survivor_unchanged():
    holdout = {"holdout_sharpe": 1.0, "holdout_psr": 1.0}
    for margin in (3.0, None):
        backtest = _survivor_backtest(margin)
        original = deepcopy(backtest)

        decision = stages.p8_verdict(
            _claim(f"margin-{margin}"), backtest, holdout, synthetic=False
        )

        assert decision.verdict == "research-supported"
        assert decision.kill_reason is None
        assert backtest == original


def test_underwater_cost_margin_is_only_a_watch_annotation():
    decision = stages.p8_verdict(
        _claim("underwater"), _survivor_backtest(0.8), {}, synthetic=False
    )

    assert decision.verdict == "watch"
    assert decision.kill_reason is None
    assert decision.metrics["evidence_type"] == "constraint:cost"
    assert decision.metrics["severity"] == "underwater"


def _placebo_backtests() -> list[dict]:
    """Mirror calibration_placebo's seeded independent AR(1)-signal construction."""
    n = 360
    index = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    returns = np.random.default_rng(20260717).normal(0.0, 0.01, n)
    backtests = []
    for trial in range(6):
        rng = np.random.default_rng(10_000 + trial)
        signal = np.zeros(n)
        for i in range(1, n):
            signal[i] = 0.9 * signal[i - 1] + rng.normal()
        signed = np.sign(signal[:-1])
        payoff = returns[1:]
        trade_index = index[1:]
        net = pd.Series(signed * payoff, index=trade_index)
        backtests.append(
            p7_backtest.run_backtest(
                f"cost-placebo-{trial}",
                net,
                pd.Series(np.abs(signed), index=trade_index),
                365.0,
                payoff=pd.Series(payoff, index=trade_index),
                position_signed=pd.Series(signed, index=trade_index),
                cost_frac=0.0,
                family=f"cost-placebo-{trial}::crypto",
                log=False,
            )
        )
    return backtests


def test_pure_noise_verdict_distribution_is_unchanged(monkeypatch):
    backtests = _placebo_backtests()

    def distribution(enabled: bool) -> Counter:
        monkeypatch.setattr(
            config,
            "COST_SENSITIVITY_GATE",
            {"enabled": enabled, "min_margin": 1.5},
        )
        return Counter(
            stages.p8_verdict(
                _claim(f"noise-{trial}"), backtest, {}, synthetic=False
            ).verdict
            for trial, backtest in enumerate(backtests)
        )

    assert distribution(enabled=True) == distribution(enabled=False)
    assert all(
        (backtest.get("cost_sensitivity") or {}).get("margin") is None
        for backtest in backtests
    )
