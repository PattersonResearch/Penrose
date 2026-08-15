from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd

from penrose.data.contract import DataBundle, Series
from penrose.pipeline.convergence import (
    below_coverage_floor,
    compute_convergence_gap,
    describe_consumed_data,
    proxy_convergence_gap,
)
from penrose.pipeline.run_services import (
    BacktestControl,
    BacktestDeps,
    BacktestService,
    VerdictControl,
    VerdictDeps,
    VerdictService,
)


def _requirement() -> dict:
    return {
        "role": "input_0",
        "domain": "futures",
        "entity": "S&P 500",
        "instrument": "E-mini futures",
        "venue": "CME",
        "field": "close",
        "unit_currency": "USD",
        "frequency": "daily",
        "adjustment_roll": "unadjusted continuous roll",
        "point_in_time": "as_of_close",
        "required_coverage": {"start": "2020-01-01", "end": "2020-12-31"},
    }


def _consumed() -> dict:
    return {
        "resolved_key": "es_close_daily",
        "domain": "futures",
        "entity": "S&P 500",
        "instrument": "E-mini futures",
        "venue": "CME",
        "field": "close",
        "unit_currency": "USD",
        "inferred_frequency": "daily",
        "adjustment_roll": "unadjusted continuous roll",
        "point_in_time": "as_of_close",
        "first_timestamp": "2020-01-01",
        "last_timestamp": "2020-12-31",
        "observation_count": 262,
    }


def test_identical_requirement_and_consumed_data_have_nil_gap():
    gap = compute_convergence_gap(_requirement(), _consumed())

    assert gap["severity"] == "nil"
    assert {item["status"] for item in gap["dimensions"]} == {"nil"}


def test_coverage_shortfall_and_frequency_mismatch_are_material():
    consumed = _consumed()
    consumed.update({
        "inferred_frequency": "weekly",
        "first_timestamp": "2020-08-01",
        "last_timestamp": "2020-12-31",
        "observation_count": 22,
    })

    gap = compute_convergence_gap(_requirement(), consumed)
    by_axis = {item["axis"]: item for item in gap["dimensions"]}

    assert by_axis["frequency"]["status"] == "non_nil"
    assert by_axis["coverage"]["status"] == "non_nil"
    assert gap["severity"] == "material"


def test_unknown_material_dimension_fails_toward_material():
    consumed = _consumed()
    consumed["venue"] = "unknown"

    gap = compute_convergence_gap(_requirement(), consumed)

    assert next(item for item in gap["dimensions"] if item["axis"] == "venue")["status"] == "non_nil"
    assert gap["severity"] == "material"


def test_coverage_floor_below_and_above_cases():
    required = {
        "start": "2020-01-01",
        "end": "2020-12-31",
        "explicit_periods": [{"start": "2020-03-01", "end": "2020-03-31"}],
    }
    below = compute_convergence_gap(_requirement(), {
        **_consumed(), "first_timestamp": "2020-09-01", "last_timestamp": "2020-12-31",
    })
    above = compute_convergence_gap(_requirement(), {
        **_consumed(), "first_timestamp": "2019-12-01", "last_timestamp": "2021-01-31",
    })

    assert below_coverage_floor(below, required) is True
    assert below_coverage_floor(above, required) is False


def test_missing_explicitly_cited_period_is_below_floor_even_with_majority_coverage():
    required = {
        "start": "2020-01-01",
        "end": "2020-12-31",
        "explicit_periods": [{"start": "2020-01-01", "end": "2020-02-01"}],
    }
    gap = compute_convergence_gap(_requirement(), {
        **_consumed(), "first_timestamp": "2020-03-01", "last_timestamp": "2020-12-31",
    })

    assert below_coverage_floor(gap, required) is True


def test_convergence_gap_is_byte_deterministic():
    first = compute_convergence_gap(_requirement(), _consumed())
    second = compute_convergence_gap(_requirement(), _consumed())

    encode = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    assert encode(first) == encode(second)


def test_consumed_description_uses_effective_multi_input_intersection():
    left_index = pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC")
    right_index = pd.date_range("2020-01-03", periods=5, freq="D", tz="UTC")
    bundle = DataBundle(series={
        "left": Series("left", pd.Series(range(5), index=left_index), "fixture", "USD"),
        "right": Series("right", pd.Series(range(5), index=right_index), "fixture", "USD"),
    })
    accesses = [
        {"requested_name": "left", "resolved_key": "left"},
        {"requested_name": "right", "resolved_key": "right"},
    ]

    consumed = describe_consumed_data(bundle, accesses)

    assert consumed["effective_coverage"] == {
        "first_timestamp": "2020-01-03T00:00:00+00:00",
        "last_timestamp": "2020-01-05T00:00:00+00:00",
        "observation_count": 3,
    }


def test_non_proxy_spec_is_a_no_op():
    spec = {
        "data_binding_resolution": {
            "bindings": [{"outcome": "exact_catalog", "catalog_key": "left"}],
        },
    }

    assert proxy_convergence_gap(spec, DataBundle()) is None


def test_proxy_bound_run_seals_gap_then_relabels_the_completed_verdict():
    index = pd.date_range("2020-01-01", "2020-12-31", freq="D", tz="UTC")
    source = Series(
        "es_close_daily",
        pd.Series(range(1, len(index) + 1), index=index, dtype=float),
        "unit-fixture",
        "USD",
    )
    bundle = DataBundle(series={"es_close_daily": source})
    spec = {
        "claim_type": "trading_strategy",
        "inputs": ["es_close_daily"],
        "data_binding_resolution": {
            "schema_version": 2,
            "proxy_bound": True,
            "bindings": [{
                "role": "input_0",
                "declared_identifier": "micro_es_futures_close_daily",
                "requirement": _requirement(),
                "outcome": "proxy_candidate",
                "catalog_key": "es_close_daily",
                "same_underlying": True,
                "proxy_reason": "MES wrapper versus ES wrapper.",
            }],
        },
    }
    record = {"stages": {}}
    p7_calls = []

    def run_module(_module, data_bundle, _claim, _cost, _is_auto):
        loaded = data_bundle.get("es_close_daily").data
        return {
            "ok": True,
            "net": loaded.pct_change().fillna(0.0),
            "positions": pd.Series(1.0, index=loaded.index),
            "bars_per_year": 365.0,
        }

    def run_backtest(*_args, **_kwargs):
        assert record["stages"]["P6_convergence"][
            "proxy_provisional_required"
        ] is True
        p7_calls.append(True)
        return {"dsr": 0.1}

    backtest = BacktestService(BacktestDeps(
        run_module_once=run_module,
        is_data_unavailable_reason=lambda _reason: False,
        auto_fetch_and_retry=lambda *_args: {"retried": False},
        needs_review=lambda *_args, **_kwargs: SimpleNamespace(verdict="needs_review"),
        needs_data=lambda *_args, **_kwargs: SimpleNamespace(verdict="needs_data"),
        needs_implementer=lambda *_args, **_kwargs: SimpleNamespace(verdict="needs_implementer"),
        engine_error=lambda *_args, **_kwargs: SimpleNamespace(verdict="engine_error"),
        variable_coverage_check=lambda _code, _spec: {"needs_review": False},
        family=lambda *_args: "family::unit",
        structured_family=lambda *_args: {"name": "unit"},
        regime_schemes=lambda _prices: {},
        run_backtest=run_backtest,
        generation_source=lambda *_args: "external",
        preregistered_single_cohort=lambda *_args: True,
        declared_grid_size=lambda _spec: 1,
        authoritative_claim_type=lambda *_args: "trading_strategy",
        claim_budget_exceeded=lambda _started: False,
        skip=lambda *_args: SimpleNamespace(verdict="timeout"),
        timestamp=pd.Timestamp,
    ))
    claim = SimpleNamespace(
        claim_id="proxy-run", search_cohort_id=None, search_denominator=None,
        declared_regime=None, source_type="internal", sample_period=None,
    )
    backtest_result = backtest.execute(
        claim=claim, source=object(), module=SimpleNamespace(), spec=spec,
        bundle=bundle, record=record, run_log={}, cost_frac=0.0,
        claim_started=0.0, provenance={}, synthetic=False,
        auto_fetch_attempted=set(),
    )
    assert backtest_result.control is BacktestControl.READY_FOR_VERDICT
    assert p7_calls == [True]

    normal = SimpleNamespace(
        verdict="watch", kill_reason=None, rationale="normal verdict", metrics={}
    )
    verdict = VerdictService(VerdictDeps(
        p8_verdict=lambda *_args, **kwargs: normal,
        attach_parameter_fragility=lambda *_args: False,
        attach_frozen_portfolio_battery=lambda *_args: False,
        holdout_lock=nullcontext(),
        consult_holdout=lambda _claim, _bt, _mres, decision, _synthetic, module=None: (decision, {}),
        corpus_isolation=lambda *_args: {"nearest": None},
        progress=lambda *_args, **_kwargs: None,
        short_name=lambda _claim: "proxy run",
        timed_stage_call=lambda _record, _stage, fn, *args: fn(*args),
        assess_fidelity=lambda *_args: {},
        proxy_provisional=lambda claim, outcome, gap, *_args, **_kwargs: SimpleNamespace(
            verdict="proxy_provisional", kill_reason=None,
            rationale="proxy provisional", metrics={},
            proxy_test_outcome=outcome, convergence_gap=gap,
        ),
        fidelity_check=False,
        fidelity_kill_confidence=0.9,
    )).evaluate(
        claim=claim, backtest=backtest_result.backtest,
        module_result=backtest_result.module_result, module=SimpleNamespace(),
        bundle=bundle, spec=spec, record=record, run_log={}, reader=object(),
        cost_frac=0.0, bundle_synthetic=False, is_auto=False, use_llm=False,
        paper_title="Proxy", claim_i=1, claim_n=1,
    )

    assert verdict.control is VerdictControl.READY_FOR_COMMIT
    assert verdict.decision.verdict == "proxy_provisional"
    assert verdict.decision.proxy_test_outcome["would_be_verdict"] == "watch"
    assert verdict.decision.convergence_gap == record["stages"]["P6_convergence"]["convergence_gap"]
    assert verdict.decision.convergence_gap["severity"] == "material"
