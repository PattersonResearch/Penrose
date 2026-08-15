from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from penrose.data.contract import DataBundle, Series
from penrose.pipeline import execution_typing
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.execution_typing import (
    ExecutionCarriers,
    ParsedExecutionReport,
    derive_engine_net,
    parse_execution_report,
)
from penrose.pipeline.predictive_regression import _observations_per_year
from penrose.pipeline.run_services import BacktestControl, BacktestDeps, BacktestService


def _claim(*, execution: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        claim_id="typed-authority",
        search_cohort_id="typed-authority-cohort",
        search_denominator=1,
        declared_regime=None,
        source_type="internal",
        sample_period=None,
        data_provenance=(
            {} if execution is None else {"execution": execution}
        ),
    )


def _report(*, series: str = "price") -> dict:
    return {
        "schema_version": 1,
        "strategy_shape": "bar_close_vector",
        "timing_convention": "payoff_end_indexed",
        "decision_lag_bars": 1,
        "payoff_binding": {
            "series": series,
            "transform": "level_passthrough",
            "horizon_bars": 1,
            "adjustments": [],
        },
        "asset_columns": None,
    }


def _fixture() -> tuple[dict, DataBundle, dict]:
    index = pd.date_range("2024-06-01", periods=4, freq="D", tz="UTC")
    payoff = pd.Series([0.0, 0.02, -0.01, 0.03], index=index, dtype="float64")
    target = pd.Series([1.0, -1.0, 1.0, 1.0], index=index, dtype="float64")
    executed = pd.Series([0.0, 1.0, -1.0, 1.0], index=index, dtype="float64")
    module_net = (executed * payoff).dropna()
    poisoned = pd.Series([99.0] * len(index), index=index, dtype="float64")
    module_result = {
        "ok": True,
        "net": module_net,
        "positions": poisoned,
        "bars_per_year": max(
            1.0,
            _observations_per_year(pd.DatetimeIndex(module_net.index), len(module_net)),
        ),
        "payoff": poisoned,
        "position_signed": poisoned,
        "target_position": target,
        "executed_position": executed,
        "execution_report": _report(),
    }
    bundle = DataBundle(
        series={
            "price": Series(
                name="price",
                data=payoff,
                provenance="typed-authority-fixture",
                unit="fraction",
            )
        }
    )
    spec = {
        "claim_type": "formulaic_signal",
        "inputs": ["price"],
        "execution_typing": 1,
    }
    return module_result, bundle, spec


def _deps(module_result: dict, calls: list[dict]) -> BacktestDeps:
    def run_backtest(claim_id, net, positions, bars_per_year, **kwargs):
        calls.append(
            {
                "claim_id": claim_id,
                "net": net,
                "positions": positions,
                "bars_per_year": bars_per_year,
                "kwargs": kwargs,
            }
        )
        return {
            "verdict": "watch" if float(net.sum()) >= 0.0 else "kill",
            "scored_sum": float(net.sum()),
        }

    return BacktestDeps(
        run_module_once=lambda *_args: module_result,
        is_data_unavailable_reason=lambda reason: str(reason or "").startswith(
            "data_unavailable:"
        ),
        auto_fetch_and_retry=lambda *_args: {
            "retried": False,
            "attempted": [],
            "added": [],
            "status": "miss",
        },
        needs_review=lambda _claim, reason, _record, _run_log, **kwargs: (
            "needs_review",
            reason,
            kwargs,
        ),
        needs_data=lambda _claim, reason, _record, _run_log, **kwargs: (
            "needs_data",
            reason,
            kwargs,
        ),
        needs_implementer=lambda _claim, reason, _record, _run_log, **kwargs: (
            "needs_implementer",
            reason,
            kwargs,
        ),
        engine_error=lambda _claim, stage, exc, _record, _run_log: (
            "engine_error",
            stage,
            str(exc),
        ),
        variable_coverage_check=lambda _code, _spec: {"needs_review": False},
        family=lambda *_args: "family::typed-authority",
        structured_family=lambda *_args: {"name": "typed-authority"},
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


def _execute(
    module_result: dict,
    bundle: DataBundle,
    spec: dict,
    calls: list[dict],
    *,
    claim: SimpleNamespace | None = None,
):
    return BacktestService(_deps(module_result, calls)).execute(
        claim=claim or _claim(),
        source=object(),
        module=SimpleNamespace(),
        spec=spec,
        bundle=bundle,
        record={"stages": {}},
        run_log={},
        cost_frac=0.0,
        claim_started=0.0,
        provenance={},
        synthetic=False,
        auto_fetch_attempted=set(),
    )


def _expected_derivation(
    module_result: dict,
    bundle: DataBundle,
    cost_frac: float = 0.0,
):
    report = parse_execution_report(module_result["execution_report"])
    assert isinstance(report, ParsedExecutionReport)
    return derive_engine_net(
        report,
        ExecutionCarriers(
            target_position=module_result["target_position"],
            executed_position=module_result["executed_position"],
        ),
        bundle,
        ResolvedCost(cost_frac, {}, "test-schedule"),
    )


def _align_module_net_to_claim_cost(
    module_result: dict,
    bundle: DataBundle,
    claim: SimpleNamespace,
) -> None:
    resolved = ResolvedCost.from_claim(claim)
    module_result["net"] = _expected_derivation(
        module_result,
        bundle,
        resolved.cost_frac,
    ).engine_net


def _use_backward_transform(
    module_result: dict,
    bundle: DataBundle,
    *,
    timing_convention: str,
) -> None:
    index = module_result["target_position"].index
    prices = pd.Series(
        [100.0, 102.0, 101.0, 104.0],
        index=index,
        dtype="float64",
    )
    bundle.series["price"] = Series(
        name="price",
        data=prices,
        provenance="typed-authority-backward-transform",
        unit="price",
    )
    module_result["execution_report"] = {
        **_report(),
        "timing_convention": timing_convention,
        "decision_lag_bars": 0,
        "payoff_binding": {
            "series": "price",
            "transform": "arith_return",
            "horizon_bars": 1,
            "adjustments": [],
        },
    }
    module_result["executed_position"] = module_result["target_position"].copy()
    module_result["net"] = (
        module_result["executed_position"] * prices.pct_change(fill_method=None)
    ).dropna()
    module_result["bars_per_year"] = max(
        1.0,
        _observations_per_year(
            pd.DatetimeIndex(module_result["net"].index),
            len(module_result["net"]),
        ),
    )


def test_opted_in_clean_report_scores_engine_authority():
    module_result, bundle, spec = _fixture()
    expected = _expected_derivation(module_result, bundle)
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert result.backtest["verdict"] == "watch"
    assert result.backtest["execution_typing"]["authority"] == "engine"
    assert len(calls) == 1
    scored = calls[0]
    assert np.array_equal(
        scored["net"].to_numpy(dtype="float64"),
        expected.engine_net.to_numpy(dtype="float64"),
    )
    assert np.array_equal(
        scored["positions"].to_numpy(dtype="float64"),
        expected.engine_positions.to_numpy(dtype="float64"),
    )
    assert np.array_equal(
        scored["kwargs"]["payoff"].to_numpy(dtype="float64"),
        expected.payoff.to_numpy(dtype="float64"),
    )
    assert np.array_equal(
        scored["kwargs"]["position_signed"].to_numpy(dtype="float64"),
        expected.executed_restricted.to_numpy(dtype="float64"),
    )
    assert scored["net"] is not module_result["net"]
    assert scored["positions"] is not module_result["positions"]
    assert scored["bars_per_year"] == module_result["bars_per_year"]


def test_opted_in_module_wf_frame_is_neutralized():
    module_result, bundle, spec = _fixture()
    module_result["wf_frame"] = pd.DataFrame(
        {
            "signal": [999.0],
            "fut_rv": [999.0],
            "iv": [-999.0],
        }
    )
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert len(calls) == 1
    assert calls[0]["kwargs"]["wf_frame"] is None


def test_opted_in_module_execution_context_disagreement_needs_review():
    module_result, bundle, spec = _fixture()
    declared = {
        "venue": "hyperliquid",
        "instrument": "perp",
        "order_mode": "taker",
    }
    claim = _claim(execution=declared)
    _align_module_net_to_claim_cost(module_result, bundle, claim)
    module_result["execution_context"] = {
        **declared,
        "venue": "different_venue",
    }
    calls: list[dict] = []

    result = _execute(
        module_result,
        bundle,
        spec,
        calls,
        claim=claim,
    )

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0:2] == (
        "needs_review",
        (
            "execution typing: module execution_context disagrees with "
            "the declared claim execution context"
        ),
    )
    assert calls == []


def test_opted_in_claim_execution_context_is_used_without_module_echo():
    module_result, bundle, spec = _fixture()
    declared = {
        "venue": "hyperliquid",
        "instrument": "perp",
        "order_mode": "taker",
    }
    claim = _claim(execution=declared)
    _align_module_net_to_claim_cost(module_result, bundle, claim)
    calls: list[dict] = []

    result = _execute(
        module_result,
        bundle,
        spec,
        calls,
        claim=claim,
    )

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert len(calls) == 1
    assert calls[0]["kwargs"]["execution_context"] == declared


@pytest.mark.parametrize(
    ("timing_convention", "failure_code"),
    [
        ("payoff_end_indexed", "nonrealizable_lag"),
        ("decision_indexed", "nonrealizable_timing"),
    ],
)
def test_opted_in_backward_transform_requires_realizable_timing(
    timing_convention,
    failure_code,
):
    module_result, bundle, spec = _fixture()
    _use_backward_transform(
        module_result,
        bundle,
        timing_convention=timing_convention,
    )
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert result.decision[2]["metrics"]["execution_typing"]["reason"]["code"] == (
        failure_code
    )
    assert calls == []


def test_non_opted_nonrealizable_contract_is_audited_without_authority_flip():
    module_result, bundle, spec = _fixture()
    spec.pop("execution_typing")
    _use_backward_transform(
        module_result,
        bundle,
        timing_convention="payoff_end_indexed",
    )
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert calls[0]["net"] is module_result["net"]
    audit = result.backtest["execution_typing"]
    assert audit["authority"] == "module"
    assert audit["nonrealizable"] is True
    assert audit["reason"]["code"] == "nonrealizable_lag"


def test_opted_in_inflated_module_annualization_routes_to_needs_review():
    module_result, bundle, spec = _fixture()
    module_result["bars_per_year"] *= 10.0
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0:2] == (
        "needs_review",
        (
            "execution typing: module bars_per_year disagrees with "
            "engine-derived annualization"
        ),
    )
    assert calls == []


@pytest.mark.parametrize(
    "declared_value",
    [True, "1", 2, np.int64(1), 0, "0"],
)
def test_malformed_execution_typing_declaration_is_loud(declared_value):
    module_result, bundle, spec = _fixture()
    spec["execution_typing"] = declared_value
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0:2] == (
        "needs_review",
        (
            "execution typing: execution_typing must be exactly 1 to opt in, "
            f"got {declared_value!r}"
        ),
    )
    assert calls == []


def test_opted_in_divergent_module_net_routes_to_needs_review():
    module_result, bundle, spec = _fixture()
    module_result["net"] = module_result["net"].copy()
    module_result["net"].iloc[-1] = np.nextafter(
        module_result["net"].iloc[-1], np.inf
    )
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert result.decision[1].startswith("execution typing: ")
    assert "divergence" in result.decision[1]
    assert calls == []


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("malformed_carrier", "executed_position must be a pandas Series"),
        (
            "missing_report",
            "execution_report is required for an opted-in spec",
        ),
        ("undeclared_payoff", "binds undeclared series: undeclared"),
    ],
)
def test_opted_in_malformed_contracts_route_gracefully(mutation, message):
    module_result, bundle, spec = _fixture()
    if mutation == "malformed_carrier":
        module_result["executed_position"] = ["not", "a", "series"]
    elif mutation == "missing_report":
        module_result.pop("execution_report")
    else:
        module_result["execution_report"] = _report(series="undeclared")
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert result.decision[1].startswith("execution typing: ")
    assert message in result.decision[1]
    assert calls == []


def test_double_lag_canary_never_re_lags_and_scores():
    module_result, bundle, spec = _fixture()
    correct_executed = module_result["executed_position"]
    module_result["net"] = (
        correct_executed * bundle.series["price"].data
    ).dropna()
    module_result["executed_position"] = module_result["target_position"].copy()
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert result.decision[1].startswith("execution typing: ")
    assert "T-001" in result.decision[1]
    assert calls == []


def test_opted_in_derivation_exception_has_no_module_net_fallback(monkeypatch):
    module_result, bundle, spec = _fixture()
    calls: list[dict] = []

    def fail_derivation(*_args, **_kwargs):
        raise RuntimeError("forced derivation failure")

    monkeypatch.setattr(execution_typing, "derive_engine_net", fail_derivation)
    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0:2] == (
        "needs_review",
        "execution typing: engine net derivation failed",
    )
    assert calls == []


def test_same_claim_opted_out_scores_module_net_byte_identically():
    module_result, bundle, spec = _fixture()
    opted_out_spec = deepcopy(spec)
    opted_out_spec.pop("execution_typing")
    module_result["net"] = module_result["net"] + 0.125
    calls: list[dict] = []

    result = _execute(module_result, bundle, opted_out_spec, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert result.backtest["execution_typing"]["authority"] == "module"
    assert len(calls) == 1
    assert calls[0]["net"] is module_result["net"]
    assert calls[0]["positions"] is module_result["positions"]
    assert calls[0]["kwargs"]["payoff"] is module_result["payoff"]
    assert (
        calls[0]["kwargs"]["position_signed"]
        is module_result["position_signed"]
    )


def test_opted_out_preserves_module_wf_frame_and_execution_context_identity():
    module_result, bundle, spec = _fixture()
    spec.pop("execution_typing")
    module_wf_frame = pd.DataFrame(
        {
            "signal": [1.0],
            "fut_rv": [2.0],
            "iv": [3.0],
        }
    )
    module_execution_context = {
        "venue": "module_venue",
        "instrument": "module_instrument",
        "order_mode": "maker",
    }
    module_result["wf_frame"] = module_wf_frame
    module_result["execution_context"] = module_execution_context
    calls: list[dict] = []

    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert len(calls) == 1
    assert calls[0]["kwargs"]["wf_frame"] is module_wf_frame
    assert (
        calls[0]["kwargs"]["execution_context"]
        is module_execution_context
    )


def test_opted_out_derivation_exception_is_audited_without_crashing(
    monkeypatch,
):
    module_result, bundle, spec = _fixture()
    spec.pop("execution_typing")
    calls: list[dict] = []

    def fail_derivation(*_args, **_kwargs):
        raise RuntimeError("forced audit derivation failure")

    monkeypatch.setattr(execution_typing, "derive_engine_net", fail_derivation)
    result = _execute(module_result, bundle, spec, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert calls[0]["net"] is module_result["net"]
    assert calls[0]["positions"] is module_result["positions"]
    assert result.backtest["execution_typing"] == {
        "authority": "module",
        "engine_net_available": False,
        "reason": "audit_derivation_error",
        "error_type": "RuntimeError",
    }
