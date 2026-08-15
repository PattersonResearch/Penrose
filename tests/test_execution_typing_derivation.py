from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from penrose.data.contract import DataBundle, Series
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.execution_typing import (
    ExecutionCarriers,
    ExecutionTypingError,
    ParsedExecutionReport,
    TypedDerivation,
    derive_engine_net,
    parse_execution_report,
    resolve_typed_authority,
)
from penrose.pipeline.run_services import BacktestControl, BacktestDeps, BacktestService


def _resolved(cost_frac: float) -> ResolvedCost:
    return ResolvedCost(cost_frac, {}, "test-schedule")


def _report(
    *,
    series: str = "price",
    transform: str = "level_passthrough",
    timing: str = "decision_indexed",
    lag: int = 0,
    adjustments: list[dict[str, str]] | None = None,
) -> ParsedExecutionReport:
    parsed = parse_execution_report(
        {
            "schema_version": 1,
            "strategy_shape": "bar_close_vector",
            "timing_convention": timing,
            "decision_lag_bars": lag,
            "payoff_binding": {
                "series": series,
                "transform": transform,
                "horizon_bars": 1,
                "adjustments": adjustments or [],
            },
            "asset_columns": None,
        }
    )
    assert isinstance(parsed, ParsedExecutionReport)
    return parsed


def _bundle(name: str, values: pd.Series) -> DataBundle:
    return DataBundle(
        series={
            name: Series(
                name=name,
                data=values,
                provenance="test-fixture",
                unit="unitless",
            )
        }
    )


def test_vector_derivation_reproduces_known_net_bit_exactly():
    index = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    price = pd.Series([100.0, 110.0, 99.0, 108.9], index=index, dtype="float64")
    target = pd.Series([1.0, 1.0, -1.0, 0.0], index=index, dtype="float64")
    executed = pd.Series([0.0, 1.0, 1.0, -1.0], index=index, dtype="float64")
    funding = pd.Series([0.001, 0.001, 0.001, 0.001], index=index, dtype="float64")
    cost_frac = 0.001
    bundle = _bundle("price", price)
    bundle.series["funding"] = Series(
        name="funding",
        data=funding,
        provenance="test-fixture",
        unit="fraction",
    )

    derivation = derive_engine_net(
        _report(
            transform="arith_return",
            timing="payoff_end_indexed",
            lag=1,
            adjustments=[{"series": "funding", "op": "subtract"}],
        ),
        ExecutionCarriers(target_position=target, executed_position=executed),
        bundle,
        _resolved(cost_frac),
    )

    payoff = price.pct_change(1, fill_method=None) - funding.reindex(price.index)
    turnover = executed.fillna(0.0).diff().abs().fillna(
        executed.fillna(0.0).abs()
    )
    expected = (
        executed * payoff - turnover * cost_frac
    ).replace([np.inf, -np.inf], np.nan).dropna()
    assert isinstance(derivation, TypedDerivation)
    assert derivation.failure is None
    assert derivation.engine_net is not None
    assert np.array_equal(
        derivation.engine_net.to_numpy(dtype="float64"),
        expected.to_numpy(dtype="float64"),
    )
    assert derivation.t001_violation is False


@pytest.mark.parametrize(
    ("transform", "expected_factory"),
    [
        ("arith_return", lambda value: value.pct_change(1, fill_method=None)),
        ("log_return", lambda value: np.log(value).diff(1)),
        ("diff", lambda value: value.diff(1)),
        ("level_passthrough", lambda value: value.copy()),
    ],
)
def test_declared_payoff_transforms_are_bundle_derived(transform, expected_factory):
    index = pd.date_range("2024-01-10", periods=3, freq="D", tz="UTC")
    source = pd.Series([1.0, 2.0, 4.0], index=index, dtype="float64")
    position = pd.Series([1.0, 1.0, 1.0], index=index, dtype="float64")

    derivation = derive_engine_net(
        _report(transform=transform),
        ExecutionCarriers(position, position),
        _bundle("price", source),
        _resolved(0.0),
    )

    assert derivation.payoff is not None
    assert np.array_equal(
        derivation.payoff.to_numpy(dtype="float64"),
        expected_factory(source).to_numpy(dtype="float64"),
        equal_nan=True,
    )


def test_interior_nan_keeps_turnover_on_full_pre_dropna_index():
    index = pd.date_range("2024-02-01", periods=4, freq="D", tz="UTC")
    payoff = pd.Series([0.1, np.nan, 0.2, 0.3], index=index, dtype="float64")
    executed = pd.Series([0.0, 1.0, -1.0, -1.0], index=index, dtype="float64")
    cost_frac = 0.01

    derivation = derive_engine_net(
        _report(),
        ExecutionCarriers(
            target_position=executed.copy(),
            executed_position=executed,
        ),
        _bundle("price", payoff),
        _resolved(cost_frac),
    )

    full_turnover = executed.fillna(0.0).diff().abs().fillna(
        executed.fillna(0.0).abs()
    )
    full_expected = (
        executed * payoff - full_turnover * cost_frac
    ).replace([np.inf, -np.inf], np.nan).dropna()
    scored_positions = executed.reindex(payoff.dropna().index)
    wrong_turnover = scored_positions.fillna(0.0).diff().abs().fillna(
        scored_positions.fillna(0.0).abs()
    )
    wrong_dropna_first = (
        scored_positions * payoff.dropna() - wrong_turnover * cost_frac
    ).dropna()

    assert derivation.engine_net is not None
    assert np.array_equal(
        derivation.engine_net.to_numpy(dtype="float64"),
        full_expected.to_numpy(dtype="float64"),
    )
    assert not np.array_equal(
        full_expected.to_numpy(dtype="float64"),
        wrong_dropna_first.to_numpy(dtype="float64"),
    )
    assert derivation.engine_net.loc[index[2]] == -0.22
    assert wrong_dropna_first.loc[index[2]] == -0.21000000000000002


def test_payoff_and_net_are_resolved_from_bundle_not_poisoned_module_values():
    index = pd.date_range("2024-03-01", periods=3, freq="D", tz="UTC")
    bundle_payoff = pd.Series([0.01, -0.02, 0.03], index=index, dtype="float64")
    position = pd.Series([1.0, 1.0, -1.0], index=index, dtype="float64")
    poisoned_module_result = {
        "target_position": position,
        "executed_position": position,
        "payoff": pd.Series([999.0, 999.0, 999.0], index=index),
        "net": pd.Series([-999.0, -999.0, -999.0], index=index),
    }

    derivation = derive_engine_net(
        _report(),
        poisoned_module_result,
        _bundle("price", bundle_payoff),
        _resolved(0.0),
    )

    expected = position * bundle_payoff
    assert derivation.engine_net is not None
    assert np.array_equal(
        derivation.engine_net.to_numpy(dtype="float64"),
        expected.to_numpy(dtype="float64"),
    )
    assert derivation.audit["payoff_source"]["series"] == "price"


def test_t001_violation_is_recorded_without_rejecting_derivation():
    index = pd.date_range("2024-04-01", periods=4, freq="D", tz="UTC")
    target = pd.Series([1.0, -1.0, 1.0, 0.0], index=index, dtype="float64")
    mislagged = target.copy()
    payoff = pd.Series([0.01, 0.02, -0.01, 0.03], index=index, dtype="float64")

    derivation = derive_engine_net(
        _report(timing="payoff_end_indexed", lag=1),
        ExecutionCarriers(
            target_position=target,
            executed_position=mislagged,
        ),
        _bundle("price", payoff),
        _resolved(0.0),
    )

    assert derivation.engine_net_available is True
    assert derivation.failure is None
    assert derivation.t001_violation is True


def test_missing_bound_or_adjustment_series_is_a_typed_failure():
    index = pd.date_range("2024-04-10", periods=3, freq="D", tz="UTC")
    position = pd.Series([0.0, 1.0, 1.0], index=index, dtype="float64")
    raw = {
        "schema_version": 1,
        "strategy_shape": "bar_close_vector",
        "timing_convention": "decision_indexed",
        "decision_lag_bars": 0,
        "payoff_binding": {
            "series": "price",
            "transform": "level_passthrough",
            "horizon_bars": 1,
            "adjustments": [{"series": "funding", "op": "subtract"}],
        },
        "asset_columns": None,
    }
    parsed = parse_execution_report(raw)
    assert isinstance(parsed, ParsedExecutionReport)

    missing_adjustment = derive_engine_net(
        parsed,
        ExecutionCarriers(position, position),
        _bundle("price", pd.Series([0.1, 0.2, 0.3], index=index)),
        _resolved(0.0),
    )
    missing_binding = derive_engine_net(
        _report(series="absent"),
        ExecutionCarriers(position, position),
        DataBundle(),
        _resolved(0.0),
    )

    assert missing_adjustment.engine_net_available is False
    assert missing_adjustment.failure == ExecutionTypingError(
        "payoff_series_unavailable",
        "declared payoff series 'funding' is absent from the bundle.",
    )
    assert missing_binding.failure == ExecutionTypingError(
        "payoff_series_unavailable",
        "declared payoff series 'absent' is absent from the bundle.",
    )


def test_fill_ledger_missing_carrier_is_a_typed_failure():
    ledger_report = parse_execution_report(
        {
            "schema_version": 1,
            "strategy_shape": "fill_ledger",
            "timing_convention": "decision_indexed",
        }
    )
    assert isinstance(ledger_report, ParsedExecutionReport)

    derivation = derive_engine_net(
        ledger_report, ExecutionCarriers(), DataBundle(), _resolved(0.0)
    )
    assert derivation.engine_net_available is False
    assert derivation.unsupported_shape is False
    assert derivation.failure is not None
    assert derivation.failure.code == "invalid_fill_ledger"


def test_derivation_digest_is_deterministic():
    index = pd.date_range("2024-04-20", periods=3, freq="D", tz="UTC")
    payoff = pd.Series([0.01, -0.02, 0.03], index=index, dtype="float64")
    position = pd.Series([0.0, 1.0, -1.0], index=index, dtype="float64")
    report = _report()
    first = derive_engine_net(
        report,
        ExecutionCarriers(position.copy(), position.copy()),
        _bundle("price", payoff.copy()),
        _resolved(0.001),
    )
    second = derive_engine_net(
        report,
        ExecutionCarriers(position.copy(), position.copy()),
        _bundle("price", payoff.copy()),
        _resolved(0.001),
    )

    assert first.audit["derivation_sha256"] == second.audit["derivation_sha256"]
    assert first.engine_net is not None and second.engine_net is not None
    assert np.array_equal(first.engine_net.to_numpy(), second.engine_net.to_numpy())


def test_typed_cost_seams_reject_a_naked_float():
    with pytest.raises(TypeError, match="ResolvedCost"):
        derive_engine_net(  # type: ignore[arg-type]
            _report(), ExecutionCarriers(), DataBundle(), 0.0
        )
    with pytest.raises(TypeError, match="ResolvedCost"):
        resolve_typed_authority(  # type: ignore[arg-type]
            {}, {}, DataBundle(), 0.0
        )


def _claim() -> SimpleNamespace:
    return SimpleNamespace(
        claim_id="typed-audit-only",
        search_cohort_id="cohort",
        search_denominator=1,
        declared_regime=None,
        source_type="internal",
        sample_period=None,
    )


def _deps(module_result: dict, scored: list[pd.Series]) -> BacktestDeps:
    def run_backtest(_claim_id, net, *_args, **_kwargs):
        scored.append(net)
        return {
            "verdict": "kill" if float(net.sum()) < 0.0 else "watch",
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
        needs_review=lambda *_args, **_kwargs: "needs_review",
        needs_data=lambda *_args, **_kwargs: "needs_data",
        needs_implementer=lambda *_args, **_kwargs: "needs_implementer",
        engine_error=lambda _claim, stage, exc, *_args: (
            "engine_error",
            stage,
            str(exc),
        ),
        variable_coverage_check=lambda _code, _spec: {"needs_review": False},
        family=lambda *_args: "family::typed-audit",
        structured_family=lambda *_args: {"name": "typed-audit"},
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


def _execute(module_result: dict, bundle: DataBundle, scored: list[pd.Series]):
    return BacktestService(_deps(module_result, scored)).execute(
        claim=_claim(),
        source=object(),
        module=SimpleNamespace(),
        spec={"claim_type": "formulaic_signal", "inputs": ["price"]},
        bundle=bundle,
        record={"stages": {}},
        run_log={},
        cost_frac=0.0,
        claim_started=0.0,
        provenance={},
        synthetic=False,
        auto_fetch_attempted=set(),
    )


def test_backtest_service_typed_carriers_are_audit_only():
    index = pd.date_range("2024-05-01", periods=3, freq="D", tz="UTC")
    module_net = pd.Series([-0.4, 0.1, -0.2], index=index, dtype="float64")
    positions = pd.Series([1.0, 1.0, 1.0], index=index, dtype="float64")
    payoff = pd.Series([0.5, 0.5, 0.5], index=index, dtype="float64")
    base = {
        "ok": True,
        "net": module_net,
        "positions": positions,
        "bars_per_year": 252.0,
    }
    typed = {
        **base,
        "target_position": positions,
        "executed_position": positions,
        "execution_report": {
            "schema_version": 1,
            "strategy_shape": "bar_close_vector",
            "timing_convention": "decision_indexed",
            "decision_lag_bars": 0,
            "payoff_binding": {
                "series": "price",
                "transform": "level_passthrough",
                "horizon_bars": 1,
                "adjustments": [],
            },
            "asset_columns": None,
        },
        # These poisoned module values must be irrelevant to shadow derivation.
        "payoff": pd.Series([999.0, 999.0, 999.0], index=index),
    }
    untyped_scored: list[pd.Series] = []
    typed_scored: list[pd.Series] = []

    untyped_result = _execute(
        dict(base), _bundle("price", payoff), untyped_scored
    )
    typed_result = _execute(
        dict(typed), _bundle("price", payoff), typed_scored
    )

    assert untyped_result.control is BacktestControl.READY_FOR_VERDICT
    assert typed_result.control is BacktestControl.READY_FOR_VERDICT
    assert untyped_result.backtest is not None
    assert typed_result.backtest is not None
    assert "execution_typing" not in untyped_result.backtest
    assert typed_result.backtest["verdict"] == untyped_result.backtest["verdict"]
    assert typed_result.backtest["scored_sum"] == untyped_result.backtest["scored_sum"]
    assert typed_scored[0] is module_net
    assert np.array_equal(
        typed_scored[0].to_numpy(dtype="float64"),
        untyped_scored[0].to_numpy(dtype="float64"),
    )
    audit = typed_result.backtest["execution_typing"]
    assert audit["authority"] == "module"
    assert audit["engine_net_available"] is True
    assert audit["module_net_divergence"]["n_diverging_rows"] == 3
    assert audit["t001_violation"] is False
    assert audit["unsupported_shape"] is False
