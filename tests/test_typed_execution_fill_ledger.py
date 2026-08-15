from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from penrose.data.contract import DataBundle, Series
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.execution_typing import (
    ExecutionCarriers,
    ParsedExecutionReport,
    derive_engine_net,
    parse_execution_report,
)
from penrose.pipeline.predictive_regression import _observations_per_year
from penrose.pipeline.run_services import BacktestControl, BacktestDeps, BacktestService


def _marks(values=(100.0, 110.0, 105.0, 120.0, 115.0)) -> DataBundle:
    index = pd.date_range("2024-01-01", periods=len(values), freq="D", tz="UTC")
    return DataBundle(
        series={
            "mark": Series(
                name="mark",
                data=pd.Series(values, index=index, dtype="float64"),
                provenance="synthetic-fill-ledger",
                unit="price",
            )
        }
    )


def _report(*, mark_binding: str | None = None) -> dict:
    report = {
        "schema_version": 1,
        "strategy_shape": "fill_ledger",
        "timing_convention": "decision_indexed",
    }
    if mark_binding is not None:
        report["mark_binding"] = mark_binding
    return report


def _clean_ledger() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "trade_id": "long-1",
                "info_cutoff_time": "2024-01-01T00:00:00Z",
                "order_time": "2024-01-01T00:00:00Z",
                "fill_time": "2024-01-01T00:00:00Z",
                "fill_qty": 1.0,
                "fill_price": 99.0,
                "exit_time": "2024-01-02T00:00:00Z",
                "exit_price": 111.0,
                "mark_binding": "mark",
                "notional_base": 100.0,
                "charges_frac": 0.75,
            },
            {
                "trade_id": "short-2",
                "info_cutoff_time": "2024-01-03T00:00:00Z",
                "order_time": "2024-01-03T00:00:00Z",
                "fill_time": "2024-01-03T00:00:00Z",
                "fill_qty": -2.0,
                "fill_price": 104.0,
                "exit_time": "2024-01-04T00:00:00Z",
                "exit_price": 119.0,
                "mark_binding": "mark",
                "notional_base": 210.0,
                "charges_frac": 0.0,
            },
        ]
    )


def _derive(
    ledger: pd.DataFrame,
    bundle: DataBundle | None = None,
    *,
    cost_frac: float = 0.001,
    report: dict | None = None,
):
    parsed = parse_execution_report(report or _report())
    assert isinstance(parsed, ParsedExecutionReport)
    return derive_engine_net(
        parsed,
        ExecutionCarriers(fill_ledger=ledger),
        bundle or _marks(),
        ResolvedCost(cost_frac, {}, "test-schedule"),
    )


def test_clean_two_trade_ledger_reconstructs_known_engine_net():
    derivation = _derive(_clean_ledger())

    assert derivation.failure is None
    assert derivation.engine_net is not None
    expected = pd.Series(
        [
            1.0 * (110.0 - 100.0) / 100.0 - 0.001,
            -2.0 * (120.0 - 105.0) / 210.0 - 0.001,
        ],
        index=pd.DatetimeIndex(
            ["2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z"],
            name="exit_time",
        ),
        name="engine_fill_ledger_net",
    )
    pd.testing.assert_series_equal(derivation.engine_net, expected)
    assert derivation.audit["mark_source"]["module_prices_scored"] is False
    assert derivation.audit["mark_source"]["module_charges_scored"] is False


def test_better_than_next_bar_module_prices_are_ignored_and_audited():
    ledger = _clean_ledger().iloc[[0]].copy()
    ledger.loc[:, "order_time"] = "2024-01-01T06:00:00Z"
    ledger.loc[:, "fill_time"] = "2024-01-01T12:00:00Z"
    ledger.loc[:, "fill_price"] = 90.0
    ledger.loc[:, "exit_time"] = "2024-01-02T12:00:00Z"
    ledger.loc[:, "exit_price"] = 130.0

    derivation = _derive(ledger, cost_frac=0.0)

    assert derivation.failure is None
    assert derivation.engine_net is not None
    assert derivation.engine_net.iloc[0] == pytest.approx(-0.05)
    repricing = derivation.audit["fill_repricing"][0]
    assert repricing["entry_mark"] == 110.0
    assert repricing["exit_mark"] == 105.0
    assert repricing["module_entry_better_than_next_mark"] is True
    assert repricing["module_exit_better_than_next_mark"] is True
    assert repricing["module_fill_price"] == 90.0
    assert repricing["module_exit_price"] == 130.0


@pytest.mark.parametrize(
    ("mutation", "trade_id", "message"),
    [
        (
            lambda ledger: ledger.assign(
                order_time=["2024-01-01T12:00:00Z", ledger.iloc[1]["order_time"]],
                fill_time=["2024-01-01T06:00:00Z", ledger.iloc[1]["fill_time"]],
            ),
            "long-1",
            "info_cutoff_time <= order_time <= fill_time <= exit_time",
        ),
        (
            lambda ledger: ledger.iloc[[0]].assign(
                info_cutoff_time="2024-01-01T00:30:00Z",
                order_time="2024-01-01T01:00:00Z",
                fill_time="2024-01-01T02:00:00Z",
                exit_time="2024-01-02T00:00:00Z",
            ),
            "long-1",
            "after the mark timestamp used for entry repricing",
        ),
    ],
)
def test_ill_ordered_or_post_mark_cutoff_routes_to_needs_review(
    mutation,
    trade_id,
    message,
):
    ledger = mutation(_clean_ledger())
    bundle = _marks((120.0, 110.0, 105.0, 120.0, 115.0))
    module_result = _module_result(ledger, bundle)
    calls: list[dict] = []

    result = _execute(module_result, bundle, {"inputs": ["mark"]}, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert message in result.decision[1]
    assert trade_id in result.decision[1]
    assert calls == []


def test_undeclared_mark_binding_routes_to_needs_review():
    ledger = _clean_ledger()
    ledger.loc[:, "mark_binding"] = "undeclared_mark"
    bundle = _marks()
    bundle.series["undeclared_mark"] = bundle.series["mark"]
    module_result = _module_result(ledger, bundle)
    calls: list[dict] = []

    result = _execute(module_result, bundle, {"inputs": ["mark"]}, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert "binds undeclared series: undeclared_mark" in result.decision[1]
    assert calls == []


def test_nonpositive_notional_routes_to_needs_review_naming_trade():
    ledger = _clean_ledger()
    ledger.loc[1, "notional_base"] = 0.0
    bundle = _marks()
    module_result = _module_result(ledger, bundle)
    calls: list[dict] = []

    result = _execute(module_result, bundle, {"inputs": ["mark"]}, calls)

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert "notional_base must be greater than 0" in result.decision[1]
    assert "short-2" in result.decision[1]
    assert calls == []


def test_report_level_mark_binding_can_supply_rows():
    ledger = _clean_ledger().drop(columns=["mark_binding"])

    derivation = _derive(ledger, report=_report(mark_binding="mark"))

    assert derivation.failure is None
    assert derivation.engine_net_available is True


@pytest.mark.parametrize(
    ("mutation", "failure_code", "message"),
    [
        (
            lambda ledger: ledger.drop(columns=["fill_time"]),
            "missing_fill_ledger_column",
            "missing required column 'fill_time'",
        ),
        (
            lambda ledger: ledger.assign(fill_qty=[np.inf, -2.0]),
            "invalid_fill_qty",
            "fill_ledger.fill_qty must be finite",
        ),
    ],
)
def test_missing_or_nonfinite_required_fields_name_the_trade(
    mutation,
    failure_code,
    message,
):
    derivation = _derive(mutation(_clean_ledger()))

    assert derivation.failure is not None
    assert derivation.failure.code == failure_code
    assert message in derivation.failure.message
    assert "long-1" in derivation.failure.message


def test_opted_in_clean_fill_ledger_flips_to_engine_authority_and_scores():
    ledger = _clean_ledger()
    bundle = _marks()
    module_result = _module_result(ledger, bundle)
    module_result["net"] = module_result["net"] + 999.0
    calls: list[dict] = []

    result = _execute(module_result, bundle, {"inputs": ["mark"]}, calls)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert result.backtest["execution_typing"]["authority"] == "engine"
    assert len(calls) == 1
    expected = _derive(ledger).engine_net
    pd.testing.assert_series_equal(calls[0]["net"], expected)
    assert not np.array_equal(
        calls[0]["net"].to_numpy(),
        module_result["net"].to_numpy(),
    )


def test_same_ledger_replays_to_the_same_net_and_digest():
    ledger = _clean_ledger()

    first = _derive(deepcopy(ledger))
    second = _derive(deepcopy(ledger))
    reordered = _derive(ledger.iloc[::-1].reset_index(drop=True))

    pd.testing.assert_series_equal(first.engine_net, second.engine_net)
    pd.testing.assert_series_equal(first.engine_net, reordered.engine_net)
    assert (
        first.audit["derivation_sha256"]
        == second.audit["derivation_sha256"]
        == reordered.audit["derivation_sha256"]
    )


def _module_result(ledger: pd.DataFrame, bundle: DataBundle) -> dict:
    derivation = _derive(ledger, bundle)
    if derivation.engine_net is not None:
        net = derivation.engine_net.copy()
        bars_per_year = max(
            1.0,
            _observations_per_year(
                pd.DatetimeIndex(net.index),
                len(net),
            ),
        )
    else:
        net = pd.Series(
            [0.0],
            index=pd.DatetimeIndex(["2024-01-02T00:00:00Z"]),
            dtype="float64",
        )
        bars_per_year = 1.0
    return {
        "ok": True,
        "net": net,
        "bars_per_year": bars_per_year,
        "fill_ledger": ledger,
        "execution_report": _report(),
    }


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
        return {"verdict": "watch", "n": len(net)}

    return BacktestDeps(
        run_module_once=lambda *_args: module_result,
        is_data_unavailable_reason=lambda _reason: False,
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
        family=lambda *_args: "family::fill-ledger",
        structured_family=lambda *_args: {"name": "fill-ledger"},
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
    spec_fields: dict,
    calls: list[dict],
):
    spec = {
        "claim_type": "formulaic_signal",
        "execution_typing": 1,
        **spec_fields,
    }
    claim = SimpleNamespace(
        claim_id="typed-fill-ledger",
        search_cohort_id="typed-fill-ledger-cohort",
        search_denominator=1,
        declared_regime=None,
        source_type="internal",
        sample_period=None,
    )
    return BacktestService(_deps(module_result, calls)).execute(
        claim=claim,
        source=object(),
        module=SimpleNamespace(),
        spec=spec,
        bundle=bundle,
        record={"stages": {}},
        run_log={},
        cost_frac=0.001,
        claim_started=0.0,
        provenance={},
        synthetic=False,
        auto_fetch_attempted=set(),
    )
