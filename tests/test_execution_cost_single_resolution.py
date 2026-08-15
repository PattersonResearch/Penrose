from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from penrose import config
from penrose.brain import Claim
from penrose.data.contract import DataBundle
from penrose.pipeline import execution_cost, run as runmod, stages
from penrose.pipeline.reproducibility import build_reproduction, replay_verdict
from penrose.pipeline.run_services import BacktestControl, BacktestDeps, BacktestService


def _claim() -> Claim:
    return Claim(
        claim_id="resolved-cost-once",
        statement="A declared strategy is evaluated under one frozen cost.",
        mechanism="unit",
        scope="unit",
        horizon="daily",
        source_id="typed-exec-s5",
        source_span="single resolution fixture",
        claimed_metric_quote="",
        source_type="chat",
        search_cohort_id="typed-exec-s5",
        search_denominator=1,
        data_provenance={
            "execution": {
                "venue": "hyperliquid",
                "instrument": "perp",
                "order_mode": "taker",
            }
        },
    )


def _module_result() -> dict:
    index = pd.date_range("2024-01-01", periods=400, freq="D", tz="UTC")
    net = pd.Series(-0.001, index=index, dtype="float64")
    positions = pd.Series(
        [float(i % 2) for i in range(len(index))],
        index=index,
        dtype="float64",
    )
    return {
        "ok": True,
        "net": net,
        "positions": positions,
        "bars_per_year": 252.0,
        "position_signed": positions,
    }


def _survivor_backtest(cost_frac: float) -> dict:
    return {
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
        "cost_sensitivity": {
            "breakeven_cost_frac": 0.001,
            "configured_cost_frac": cost_frac,
            "margin": 1.4286,
            "net_positive_at_cost_upper": False,
            "capacity_pass": True,
        },
    }


def _deps(module_result: dict, seen_costs: dict[str, list[float]]) -> BacktestDeps:
    def run_module_once(_module, _bundle, _claim, cost_frac, _is_auto):
        seen_costs["module"].append(cost_frac)
        return module_result

    def run_backtest(_claim_id, _net, _positions, _bars_per_year, **kwargs):
        seen_costs["p7"].append(kwargs["cost_frac"])
        return _survivor_backtest(kwargs["cost_frac"])

    return BacktestDeps(
        run_module_once=run_module_once,
        is_data_unavailable_reason=lambda _reason: False,
        auto_fetch_and_retry=lambda *_args: {
            "retried": False,
            "attempted": [],
            "added": [],
            "status": "miss",
        },
        needs_review=lambda *_args, **_kwargs: "needs_review",
        needs_data=lambda *_args, **_kwargs: "needs_data",
        needs_implementer=lambda *_args, **_kwargs: "needs_implementer",
        engine_error=lambda _claim, stage, exc, *_args: (
            "engine_error",
            stage,
            str(exc),
        ),
        variable_coverage_check=lambda _code, _spec: {"needs_review": False},
        family=lambda *_args: "family::resolved-cost",
        structured_family=lambda *_args: {"name": "resolved-cost"},
        regime_schemes=lambda _prices: {},
        run_backtest=run_backtest,
        generation_source=lambda *_args: "internal",
        preregistered_single_cohort=lambda *_args: True,
        declared_grid_size=lambda _spec: 1,
        authoritative_claim_type=lambda *_args: "formulaic_signal",
        claim_budget_exceeded=lambda _started: False,
        skip=lambda *_args: "skip",
        timestamp=pd.Timestamp,
    )


def test_one_resolution_threads_through_p7_p8_and_replay(monkeypatch):
    claim = _claim()
    module_result = _module_result()
    seen_costs = {"module": [], "p7": [], "replay_module": [], "replay_p7": []}
    calls = 0
    original_resolver = execution_cost.resolve_execution_cost_frac

    def counted_resolver(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_resolver(*args, **kwargs)

    monkeypatch.setattr(
        execution_cost, "resolve_execution_cost_frac", counted_resolver
    )
    monkeypatch.setattr(
        config,
        "COST_SENSITIVITY_GATE",
        {"enabled": True, "min_margin": 2.0, "model_error_inflation": 1.25},
    )

    result = BacktestService(_deps(module_result, seen_costs)).execute(
        claim=claim,
        source=object(),
        module=SimpleNamespace(),
        spec={"claim_type": "formulaic_signal"},
        bundle=DataBundle(),
        record={"stages": {}},
        run_log={},
        cost_frac=0.0008,
        claim_started=0.0,
        provenance={},
        synthetic=False,
        auto_fetch_attempted=set(),
    )
    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert result.resolved_cost is not None
    assert result.resolved_cost.cost_frac == 0.0007

    decision = stages.p8_verdict(
        claim,
        result.backtest,
        {"holdout_sharpe": 1.0, "holdout_psr": 0.99},
        synthetic=False,
    )
    assert decision.verdict == "watch"
    assert decision.metrics["cost_contingency"]["taker_cost_frac"] == 0.0007

    class ReplayModule:
        @staticmethod
        def run(_bundle, _claim, cost_frac):
            seen_costs["replay_module"].append(cost_frac)
            return module_result

    monkeypatch.setattr(
        runmod, "module_for_replay", lambda *_args, **_kwargs: ReplayModule()
    )
    original_p7 = runmod.p7_backtest.run_backtest

    def capture_replay_p7(*args, **kwargs):
        seen_costs["replay_p7"].append(kwargs["cost_frac"])
        return original_p7(*args, **kwargs)

    monkeypatch.setattr(runmod.p7_backtest, "run_backtest", capture_replay_p7)
    runmod.replay_reconstruction_spec(
        {"claim_type": "formulaic_signal"},
        claim,
        DataBundle(),
        resolved_cost=result.resolved_cost,
    )

    assert calls == 1
    assert seen_costs == {
        "module": [0.0007],
        "p7": [0.0007],
        "replay_module": [0.0007],
        "replay_p7": [0.0007],
    }


def test_reproduction_pins_the_full_resolved_cost():
    claim = _claim()
    resolved = execution_cost.ResolvedCost.from_claim(claim)
    reproduction = build_reproduction(
        claim=claim,
        spec={"claim_type": "formulaic_signal"},
        family="family::resolved-cost",
        resolved_cost=resolved,
        generation_source="internal",
        preregistered_single_cohort=True,
        declared_grid_size=1,
        authoritative_claim_type="formulaic_signal",
        trial_stats={"n_trials": 1},
        holdout={},
        synthetic=False,
        backtest={},
        fidelity=None,
        manifest={"series": []},
    )
    parameters = reproduction["parameters"]

    assert parameters["cost_frac"] == resolved.cost_frac
    assert parameters["cost_provenance"] == resolved.provenance
    assert parameters["cost_schedule_version"] == resolved.schedule_version

    parameters["cost_schedule_version"] = "different-schedule"
    try:
        replay_verdict({}, parameters)
    except RuntimeError as exc:
        assert "execution-cost schedule version" in str(exc)
    else:
        raise AssertionError("replay accepted a different cost schedule version")
