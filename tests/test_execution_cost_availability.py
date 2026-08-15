from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import p7_backtest, stages


def _claim(claim_id: str = "slice-3", *, execution: dict | None = None) -> Claim:
    return Claim(
        claim_id=claim_id,
        statement="A frozen trading strategy survives its statistical tests.",
        mechanism="unit",
        scope="unit",
        horizon="daily",
        source_id="slice-3",
        source_span="A frozen trading strategy survives its statistical tests.",
        claimed_metric_quote="",
        data_provenance={} if execution is None else {"execution": execution},
    )


def _survivor_backtest(**changes) -> dict:
    backtest = {
        "psr": 0.99,
        "dsr": 0.99,
        "edge_t": 3.0,
        "n_oos": 1200,
        "n_trials": 3,
        "oos_sharpe": 2.0,
        "bars_per_year": 252.0,
        "three_fold": {
            "folds": [1.2, 1.3, 1.1],
            "consistent": True,
            "fold_n": [400, 400, 400],
            "min_fold_t": 1.1,
        },
        "capacity_usd": 1_000_000,
        "bootstrap": {},
        "permutation": {},
        "regime": {},
        "cost_provenance": "measured",
    }
    backtest.update(changes)
    return backtest


_HOLDOUT = {"holdout_sharpe": 1.0, "holdout_psr": 0.99}


def test_a_robust_margin_strategy_is_unchanged_by_enabled_cost_gate(monkeypatch):
    backtest = _survivor_backtest(cost_sensitivity={
        "margin": 2.8,
        "net_positive_at_cost_upper": True,
        "capacity_pass": True,
    })
    original = deepcopy(backtest)

    monkeypatch.setattr(
        config,
        "COST_SENSITIVITY_GATE",
        {"enabled": False, "min_margin": 2.0, "model_error_inflation": 1.25},
    )
    without_gate = stages.p8_verdict(
        _claim("robust-disabled"), backtest, _HOLDOUT, synthetic=False,
    )
    monkeypatch.setattr(
        config,
        "COST_SENSITIVITY_GATE",
        {"enabled": True, "min_margin": 2.0, "model_error_inflation": 1.25},
    )
    with_gate = stages.p8_verdict(
        _claim("robust-enabled"), backtest, _HOLDOUT, synthetic=False,
    )

    assert without_gate.verdict == with_gate.verdict == "research-supported"
    assert without_gate.kill_reason is with_gate.kill_reason is None
    assert backtest == original


@pytest.mark.parametrize(
    ("cost_sensitivity", "expected_verdict", "expected_reason"),
    [
        (
            {"margin": 1.99, "net_positive_at_cost_upper": True, "capacity_pass": True},
            "watch",
            "cost-sensitivity margin",
        ),
        (
            {
                "margin": 0.8,
                "net_positive_at_cost_upper": False,
                "net_edge_at_cost_upper_per_opportunity": -0.0001,
                "capacity_pass": True,
            },
            "kill",
            "non-positive net edge per opportunity",
        ),
        (
            {"margin": 3.0, "net_positive_at_cost_upper": True, "capacity_pass": False},
            "watch",
            "requested size is not below",
        ),
    ],
)
def test_a_thin_underwater_or_oversized_strategy_gets_the_cost_reason(
    cost_sensitivity, expected_verdict, expected_reason,
):
    decision = stages.p8_verdict(
        _claim(f"cost-{expected_verdict}"),
        _survivor_backtest(cost_sensitivity=cost_sensitivity),
        _HOLDOUT,
        synthetic=False,
    )

    assert decision.verdict == expected_verdict
    assert expected_reason in decision.rationale
    assert decision.metrics["evidence_type"] == "constraint:cost"
    if expected_verdict == "kill":
        assert decision.kill_reason == "cost_sensitive"


def test_a_cost_screen_uses_one_conservative_breakeven_ratio():
    index = pd.date_range("2020-01-01", periods=300, freq="D", tz="UTC")
    rng = np.random.default_rng(3003)
    net = pd.Series(rng.normal(0.004, 0.002, len(index)), index=index)
    positions = pd.Series(np.arange(len(index)) % 2, index=index, dtype=float)

    result = p7_backtest._cost_sensitivity(
        net,
        positions,
        252.0,
        0.001,
        1,
        0.0,
        execution_context={
            "modeled_cost_components": {
                "fees": 0.0002,
                "spread": 0.0005,
                "impact": 0.0003,
            },
            "requested_size_usd": 10_000,
        },
        capacity_usd=100_000,
    )

    assert result["model_error_inflation"] == 1.25
    assert result["cost_upper_bound_frac"] == 0.00125
    assert result["margin"] == round(
        result["gross_breakeven_cost_lower_frac"] / result["cost_upper_bound_frac"], 4,
    )
    assert result["net_positive_at_cost_upper"] is True
    assert result["capacity_pass"] is True


def test_cost_contingent_declared_hl_perp_is_watch_with_execution_hazard():
    decision = stages.p8_verdict(
        _claim(
            "cost-contingent-hl",
            execution={"venue": "hyperliquid", "instrument": "perp"},
        ),
        _survivor_backtest(
            availability={
                "status": "proxy_passed",
                "availability_unverified": False,
                "hazard": None,
                "reasons": [],
            },
            cost_sensitivity={
                "breakeven_cost_frac": 0.001,
                "configured_cost_frac": 0.0007,
                "margin": 1.4286,
                "net_positive_at_cost_upper": False,
                "capacity_pass": True,
            },
        ),
        _HOLDOUT,
        synthetic=False,
    )

    assert decision.verdict == "watch"
    assert decision.kill_reason is None
    assert "cost_contingent: clears the 2x cost margin only at maker execution (3bps)" in decision.rationale
    assert "Forward fill-rate validation required." in decision.rationale
    contingency = decision.metrics["cost_contingency"]
    assert contingency["taker_cost_frac"] == 0.0007
    assert contingency["maker_cost_frac"] == 0.0003
    assert contingency["taker_margin"] == 1.4286
    assert contingency["maker_margin"] > 2.0
    assert contingency["availability_hazard"] == "availability_unverified"
    assert decision.availability_unverified is True
    assert decision.metrics["execution_hazards"] == ["availability_unverified"]
    assert "maker_execution_fill_unverified" in decision.metrics["availability"]["reasons"]


def test_cost_contingent_hl_perp_that_fails_at_maker_stays_a_kill():
    decision = stages.p8_verdict(
        _claim(
            "cost-contingent-hl-fails-maker",
            execution={"venue": "hyperliquid", "instrument": "perp"},
        ),
        _survivor_backtest(cost_sensitivity={
            "breakeven_cost_frac": 0.0005,
            "configured_cost_frac": 0.0007,
            "margin": 0.7143,
            "net_positive_at_cost_upper": False,
            "capacity_pass": True,
        }),
        _HOLDOUT,
        synthetic=False,
    )

    assert decision.verdict == "kill"
    assert decision.kill_reason == "cost_sensitive"
    assert decision.metrics["cost_contingency"] is None


def test_cost_contingent_undeclared_cost_failure_stays_a_kill():
    decision = stages.p8_verdict(
        _claim("cost-contingent-undeclared"),
        _survivor_backtest(cost_sensitivity={
            "breakeven_cost_frac": 0.001,
            "configured_cost_frac": 0.0007,
            "margin": 1.4286,
            "net_positive_at_cost_upper": False,
            "capacity_pass": True,
        }),
        _HOLDOUT,
        synthetic=False,
    )

    assert decision.verdict == "kill"
    assert decision.kill_reason == "cost_sensitive"
    assert decision.metrics["cost_contingency"] is None


def test_b_near_close_binary_zero_tape_raises_availability_hazard_despite_cost_room():
    index = pd.date_range("2025-01-01", periods=40, freq="h", tz="UTC")
    availability = p7_backtest._availability_screen(index, {
        "entry_timing": "near_close",
        "instrument_type": "binary_prediction_market",
        "tape_volume": pd.Series(0.0, index=index),
        "intended_size": pd.Series(1.0, index=index),
        "crossable_size": pd.Series(0.0, index=index),
    })
    decision = stages.p8_verdict(
        _claim("availability-structural"),
        _survivor_backtest(
            cost_provenance="modeled",
            cost_sensitivity={
                "margin": 5.0,
                "net_positive_at_cost_upper": True,
                "capacity_pass": True,
            },
            availability=availability,
        ),
        _HOLDOUT,
        synthetic=False,
    )

    assert decision.verdict == "watch"
    assert decision.kill_reason is None
    assert decision.availability_unverified is True
    assert decision.metrics["execution_hazards"] == ["availability_unverified"]
    assert {
        "near_close_entry",
        "binary_prediction_market",
        "zero_volume_interval",
        "empty_crossable_side",
    } <= set(decision.metrics["availability"]["reasons"])


def test_b_availability_is_a_flag_not_a_haircut_or_needs_data():
    availability = {
        "status": "unverified",
        "availability_unverified": True,
        "hazard": "availability_unverified",
        "reasons": ["trade_tape_unavailable"],
    }
    before = _survivor_backtest(availability=availability)
    statistical = {key: before[key] for key in ("psr", "dsr", "edge_t", "oos_sharpe")}

    decision = stages.p8_verdict(
        _claim("availability-only"), before, _HOLDOUT, synthetic=False,
    )

    assert decision.verdict == "research-supported"
    assert decision.verdict != "needs_data"
    assert decision.kill_reason is None
    assert decision.availability_unverified is True
    assert {key: decision.metrics[key] for key in statistical} == statistical


def test_c_edge_concentrated_in_least_liquid_bucket_fails_robustness_check():
    index = pd.date_range("2021-01-01", periods=300, freq="D", tz="UTC")
    net = pd.Series(0.0002, index=index)
    liquidity = pd.Series(100.0, index=index)
    oos_start = int(len(index) * p7_backtest.IS_FRAC)
    oos_end = int(len(index) * (p7_backtest.IS_FRAC + p7_backtest.OOS_FRAC))
    bottom_n = int(np.ceil((oos_end - oos_start) * 0.10))
    net.iloc[oos_start:oos_end] = -0.001
    net.iloc[oos_start:oos_start + bottom_n] = 0.02
    liquidity.iloc[oos_start:oos_start + bottom_n] = 1.0

    robustness = p7_backtest._least_liquid_robustness(
        net, liquidity, 252.0, n_trials=1, sr_var=0.0,
    )
    decision = stages.p8_verdict(
        _claim("least-liquid"),
        _survivor_backtest(least_liquid_robustness=robustness),
        _HOLDOUT,
        synthetic=False,
    )

    assert robustness["status"] == "failed"
    assert robustness["passed"] is False
    assert robustness["bottom_fraction"] == 0.10
    assert robustness["n_removed"] == bottom_n
    assert decision.verdict == "watch"
    assert "least-liquid bucket" in decision.rationale
