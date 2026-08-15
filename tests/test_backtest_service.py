from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from penrose.pipeline.run_services import (
    BacktestControl,
    BacktestDeps,
    BacktestResult,
    BacktestService,
)


class _Bundle:
    def __init__(self):
        self.series = {}
        self.reset_calls = 0
        self.current_provenance = {"base": {"provenance": "fixture"}}
        self.current_synthetic = False

    def reset_access(self):
        self.reset_calls += 1

    def provenance_summary(self):
        return self.current_provenance

    def any_synthetic(self):
        return self.current_synthetic


def _claim(**overrides):
    values = dict(
        claim_id="claim-1",
        search_cohort_id="cohort-1",
        search_denominator=7,
        declared_regime="high_vol",
        source_type="external_source",
        sample_period={"start": "2020-01-01", "end": "2020-12-31"},
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _module_result(**overrides):
    index = pd.date_range("2021-01-01", periods=3, tz="UTC")
    values = dict(
        ok=True,
        net=pd.Series([0.01, -0.005, 0.02], index=index),
        positions=pd.Series([1.0, 1.0, 0.0], index=index),
        bars_per_year=252.0,
    )
    values.update(overrides)
    return values


def _deps(calls: list, **overrides):
    defaults = dict(
        run_module_once=lambda module, bundle, claim, cost, is_auto: _module_result(),
        is_data_unavailable_reason=lambda reason: str(reason or "").startswith(
            "data_unavailable:"
        ),
        auto_fetch_and_retry=lambda *args: {
            "retried": False,
            "attempted": [],
            "added": [],
            "status": "miss",
        },
        needs_review=lambda claim, reason, record, run_log, **kwargs: (
            "needs_review",
            reason,
            kwargs,
        ),
        needs_data=lambda claim, reason, record, run_log, **kwargs: (
            "needs_data",
            reason,
            kwargs,
        ),
        needs_implementer=lambda claim, reason, record, run_log, **kwargs: (
            "needs_implementer",
            reason,
            kwargs,
        ),
        engine_error=lambda claim, stage, exc, record, run_log: (
            "engine_error",
            stage,
            str(exc),
        ),
        variable_coverage_check=lambda code, spec: {"needs_review": False},
        family=lambda claim, module, source, spec: "family::unit",
        structured_family=lambda claim, source, spec: {"name": "structured"},
        regime_schemes=lambda prices: {"derived": prices},
        run_backtest=lambda *args, **kwargs: calls.append(("p7", args, kwargs))
        or {"dsr": 0.1},
        generation_source=lambda claim, spec, source: "external",
        preregistered_single_cohort=lambda claim, source: True,
        declared_grid_size=lambda spec: 4,
        authoritative_claim_type=lambda claim, spec, source: "formulaic_signal",
        claim_budget_exceeded=lambda started: False,
        skip=lambda claim, reason, note, record, run_log: ("skip", reason, note),
        timestamp=pd.Timestamp,
    )
    defaults.update(overrides)
    return BacktestDeps(**defaults)


def _execute(
    service,
    *,
    claim=None,
    module=None,
    spec=None,
    bundle=None,
    record=None,
    retry_allowed=False,
    reconciliation_attempted=False,
):
    return service.execute(
        claim=claim or _claim(),
        source=object(),
        module=module or SimpleNamespace(),
        spec=spec or {"claim_type": "formulaic_signal"},
        bundle=bundle or _Bundle(),
        record=record or {"stages": {}},
        run_log={},
        cost_frac=0.002,
        claim_started=1.0,
        provenance={"initial": True},
        synthetic=False,
        auto_fetch_attempted=set(),
        retry_allowed=retry_allowed,
        reconciliation_attempted=reconciliation_attempted,
    )


def test_success_preserves_p7_arguments_regimes_metadata_and_post_sample():
    calls = []
    bundle = _Bundle()
    bundle.series["btc_vol_regime"] = SimpleNamespace(
        available=True, data="bundle-vol"
    )
    mres = _module_result(
        payoff="payoff",
        position_signed=True,
        wf_frame="walk-forward",
        regime_schemes={"btc_vol_regime": "module-vol", "module": "labels"},
        event_market={"venue": "kalshi"},
        cost_provenance="measured",
        capacity_provenance="reconstructed",
        frozen_portfolio={"planted": True},
    )
    deps = _deps(calls, run_module_once=lambda *args: mres)
    record = {"stages": {}}

    result = _execute(BacktestService(deps), bundle=bundle, record=record)

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert bundle.reset_calls == 1
    _, args, kwargs = calls[0]
    assert args == (
        "claim-1",
        mres["net"],
        mres["positions"],
        252.0,
    )
    assert kwargs == {
        "payoff": "payoff",
        "position_signed": True,
        "cost_frac": 0.002,
        "wf_frame": "walk-forward",
        "family": "family::unit",
        "generation_source": "external",
        "search_cohort_id": "cohort-1",
        "search_denominator": 7,
        "preregistered_single_cohort": True,
        "declared_grid_size": 4,
        "regime_schemes": {
            "btc_vol_regime": "module-vol",
            "module": "labels",
        },
        "declared_regime": "high_vol",
        "trial_stats_capture": {},
    }
    assert result.backtest["claim_type"] == "formulaic_signal"
    assert result.backtest["event_market"] == {"venue": "kalshi"}
    assert result.backtest["cost_provenance"] == "measured"
    assert result.backtest["capacity_provenance"] == "reconstructed"
    assert "frozen_portfolio" not in result.backtest
    assert result.backtest["post_sample"] == {
        "sample_end": "2020-12-31",
        "data_end": "2021-01-03",
        "post_years": 3 / 365.25,
        "declared": True,
    }
    assert record["stages"]["P7"] is result.backtest


def test_successful_retry_records_second_p7_declared_observed_access_summary():
    bundle = _Bundle()
    bundle.series["equity_spy"] = object()
    mres = _module_result(_series_accesses=[{
        "requested_name": "equity_spy",
        "resolved_key": "equity_spy",
    }])
    record = {
        "stages": {
            "P7_spec_reconciliation": {
                "outcome": "retry_access_failed",
                "refusal_reason": "awaiting re-check",
            },
        },
    }

    result = _execute(
        BacktestService(_deps([], run_module_once=lambda *args: mres)),
        spec={"claim_type": "formulaic_signal", "inputs": ["equity_spy"]},
        bundle=bundle,
        record=record,
        reconciliation_attempted=True,
    )

    assert result.control is BacktestControl.READY_FOR_VERDICT
    sidecar = record["stages"]["P7_spec_reconciliation"]
    assert sidecar["outcome"] == "passed"
    assert "refusal_reason" not in sidecar
    assert sidecar["retry_p7_access"] == {
        "runner_observed": [{
            "requested_name": "equity_spy",
            "resolved_key": "equity_spy",
        }],
        "declared_resolved": ["equity_spy"],
        "honesty_subset": True,
    }


@pytest.mark.parametrize(
    ("mres", "expected"),
    [
        ({"ok": False, "needs_review": True, "reason": "inspect"}, "needs_review"),
        ("not a dict", "engine_error"),
        ({"ok": False, "reason": "bad module"}, "engine_error"),
    ],
)
def test_module_failure_routes_preserve_order(mres, expected):
    service = BacktestService(_deps([], run_module_once=lambda *args: mres))
    result = _execute(service)
    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == expected
    if mres == "not a dict":
        assert result.decision == (
            "engine_error",
            "module run",
            "module returned non-dict",
        )


def test_output_contract_failure_routes_to_needs_implementer():
    mres = {
        "ok": False,
        "needs_implementer": True,
        "reason": "output-contract violation: output series 'net': 10001 rows exceeds cap 10000",
    }
    service = BacktestService(_deps([], run_module_once=lambda *args: mres))

    result = _execute(service, module=SimpleNamespace(__auto_generated__=True))

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_implementer"
    assert "10001 rows exceeds cap 10000" in result.decision[1]


def test_auto_fetch_retry_updates_provenance_and_synthetic_on_terminal():
    calls = []
    bundle = _Bundle()
    bundle.current_provenance = {"fetched": {"provenance": "vendor"}}
    bundle.current_synthetic = True
    first = {"ok": False, "reason": "data_unavailable: missing series_a"}
    retry_result = {
        "retried": True,
        "attempted": ["series_a"],
        "added": ["series_a"],
        "status": "retried",
        "mres": {"ok": False, "reason": "data_unavailable: still missing"},
        "reason": "data_unavailable: still missing",
    }
    record = {"stages": {}}
    service = BacktestService(
        _deps(
            calls,
            run_module_once=lambda *args: first,
            auto_fetch_and_retry=lambda *args: retry_result,
        )
    )

    result = _execute(service, bundle=bundle, record=record)

    assert result.decision[0:2] == (
        "needs_data",
        "data_unavailable: still missing",
    )
    assert result.provenance == bundle.current_provenance
    assert result.synthetic is True
    assert result.decision[2] == {"auto_fetch_attempted": ["series_a"]}
    assert record["stages"]["P7_auto_fetch"] == {
        "attempted": ["series_a"],
        "added": ["series_a"],
        "status": "retried",
    }


def test_auto_fetch_retry_success_continues_to_backtest():
    bundle = _Bundle()
    first = {"ok": False, "reason": "data_unavailable: missing series_a"}
    retried = _module_result()
    service = BacktestService(
        _deps(
            [],
            run_module_once=lambda *args: first,
            auto_fetch_and_retry=lambda *args: {
                "retried": True,
                "attempted": ["series_a"],
                "added": ["series_a"],
                "status": "retried",
                "mres": retried,
            },
        )
    )
    result = _execute(service, bundle=bundle)
    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert result.module_result is retried


def test_coverage_missing_keys_and_regime_mapping_are_terminal():
    coverage = {"needs_review": True, "reason": "uncovered variable"}
    record = {"stages": {}}
    result = _execute(
        BacktestService(_deps([], variable_coverage_check=lambda code, spec: coverage)),
        record=record,
    )
    assert result.decision[0:2] == ("needs_review", "uncovered variable")
    assert record["stages"]["P6_variable_coverage"] is coverage

    missing = _module_result()
    del missing["net"]
    del missing["bars_per_year"]
    result = _execute(
        BacktestService(_deps([], run_module_once=lambda *args: missing))
    )
    assert result.decision[1] == (
        "data_unavailable: module result missing keys ['net', 'bars_per_year']"
    )

    malformed = _module_result(regime_schemes="not-a-mapping")
    result = _execute(
        BacktestService(_deps([], run_module_once=lambda *args: malformed))
    )
    assert result.decision[1] == (
        "data_unavailable: module regime_schemes must be a mapping"
    )


def test_price_regimes_fail_open_and_backtest_exception_is_engine_error():
    mres = _module_result(prices="prices")
    seen = []
    ready = BacktestService(
        _deps(
            seen,
            run_module_once=lambda *args: mres,
            regime_schemes=lambda prices: (_ for _ in ()).throw(RuntimeError("bad labels")),
        )
    )
    result = _execute(ready)
    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert seen[0][2]["regime_schemes"] is None

    broken = BacktestService(
        _deps(
            [],
            run_module_once=lambda *args: mres,
            run_backtest=lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("bad stats")
            ),
        )
    )
    result = _execute(broken)
    assert result.decision == ("engine_error", "P7 backtest", "bad stats")


def test_timeout_occurs_after_p7_stage_write_and_auto_flag_is_returned():
    record = {"stages": {}}
    module = SimpleNamespace(__auto_generated__=True)
    service = BacktestService(
        _deps([], claim_budget_exceeded=lambda started: True)
    )
    result = _execute(service, module=module, record=record)
    assert result.control is BacktestControl.TERMINAL
    assert result.is_auto is True
    assert result.backtest is record["stages"]["P7"]
    assert result.decision == (
        "skip",
        "timeout",
        "skipped: per-claim time budget exceeded before verdict",
    )


def test_result_invariants():
    with pytest.raises(ValueError, match="ready backtest"):
        BacktestResult(BacktestControl.READY_FOR_VERDICT)
    with pytest.raises(ValueError, match="terminal backtest"):
        BacktestResult(BacktestControl.TERMINAL)
    with pytest.raises(ValueError, match="reconstruction retry"):
        BacktestResult(BacktestControl.RETRY_RECONSTRUCTION)


def _catalog_snapshot() -> dict:
    from penrose.commons import sha256_json

    entries = [
        {
            "key": "equity_spy",
            "identity": {
                "entity": "SPY",
                "instrument": "equity",
                "field": "close",
                "frequency": "1d",
            },
        },
        {
            "key": "equity_spy_high",
            "identity": {
                "entity": "SPY",
                "instrument": "equity",
                "field": "high",
                "frequency": "1d",
            },
        },
        {
            "key": "equity_qqq_high",
            "identity": {
                "entity": "QQQ",
                "instrument": "equity",
                "field": "high",
                "frequency": "1d",
            },
        },
    ]
    return {
        "hash": sha256_json(entries),
        "entries": entries,
    }


def _undeclared_read_fixture(
    tmp_path,
    *,
    resolved_key="equity_spy_high",
    catalog_snapshot=None,
):
    module_path = tmp_path / "impl.py"
    module_path.write_text("# frozen parent module\n")
    module = SimpleNamespace(
        __file__=str(module_path),
        __auto_generated__=True,
    )
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text("inputs:\n  - equity_spy\n")
    spec = {
        "_path": str(spec_path),
        "claim_type": "formulaic_signal",
        "inputs": ["equity_spy"],
    }
    bundle = _Bundle()
    bundle.series = {
        "equity_spy": object(),
        resolved_key: object(),
    }
    mres = _module_result(_series_accesses=[{
        "requested_name": resolved_key,
        "resolved_key": resolved_key,
    }])
    calls = []
    snapshot = _catalog_snapshot() if catalog_snapshot is None else catalog_snapshot
    deps = _deps(
        calls,
        run_module_once=lambda *args: mres,
        catalog_snapshot=lambda: snapshot,
    )
    return BacktestService(deps), module, spec, bundle, calls


def test_eligible_sibling_default_retry_disabled_is_byte_identical_needs_review(
    tmp_path,
):
    service, module, spec, bundle, backtest_calls = _undeclared_read_fixture(
        tmp_path
    )
    record = {"stages": {}}

    result = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        record=record,
    )

    assert result.control is BacktestControl.TERMINAL
    assert result.decision == (
        "needs_review",
        "sandbox observed undeclared series reads: equity_spy_high",
        {
            "metrics": {
                "observed_series": ["equity_spy_high"],
                "declared_series": ["equity_spy"],
            },
        },
    )
    assert result.reconciliation_request is None
    assert "P7_series_access" not in record["stages"]
    assert backtest_calls == []


def test_eligible_sibling_retry_signal_has_request_and_no_scientific_result(
    tmp_path,
):
    service, module, spec, bundle, backtest_calls = _undeclared_read_fixture(
        tmp_path
    )

    result = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        retry_allowed=True,
    )

    assert result.control is BacktestControl.RETRY_RECONSTRUCTION
    assert result.decision is None
    assert result.module_result is None
    assert result.backtest is None
    assert result.family is None
    assert result.structured_family is None
    assert result.trial_stats is None
    assert result.reconciliation_request is not None
    assert result.reconciliation_request.ordinal == 1
    assert result.reconciliation_request.evidence["undeclared_series"] == [
        "equity_spy_high"
    ]
    assert backtest_calls == []
    with pytest.raises(ValueError, match="reconstruction retry"):
        replace(result, reconciliation_request=None)
    with pytest.raises(ValueError, match="reconstruction retry"):
        replace(result, module_result=_module_result())


def test_ineligible_different_instrument_never_emits_retry_signal(tmp_path):
    service, module, spec, bundle, backtest_calls = _undeclared_read_fixture(
        tmp_path,
        resolved_key="equity_qqq_high",
    )

    result = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        retry_allowed=True,
    )

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0:2] == (
        "needs_review",
        "sandbox observed undeclared series reads: equity_qqq_high",
    )
    assert result.reconciliation_request is None
    assert backtest_calls == []


def test_retry_id_is_deterministic_for_identical_frozen_inputs(tmp_path):
    service, module, spec, bundle, _ = _undeclared_read_fixture(tmp_path)

    first = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        retry_allowed=True,
    )
    second = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        retry_allowed=True,
    )

    assert first.reconciliation_request is not None
    assert second.reconciliation_request is not None
    assert (
        first.reconciliation_request.retry_id
        == second.reconciliation_request.retry_id
    )
    assert first.reconciliation_request == second.reconciliation_request


@pytest.mark.parametrize("catalog_snapshot", [None, {}, {"entries": "malformed"}])
def test_retry_catalog_snapshot_failure_falls_through_to_needs_review(
    tmp_path,
    catalog_snapshot,
):
    service, module, spec, bundle, backtest_calls = _undeclared_read_fixture(
        tmp_path,
        catalog_snapshot={},
    )
    service = BacktestService(replace(
        service._deps,
        catalog_snapshot=lambda: catalog_snapshot,
    ))

    result = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        retry_allowed=True,
    )

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0:2] == (
        "needs_review",
        "sandbox observed undeclared series reads: equity_spy_high",
    )
    assert result.reconciliation_request is None
    assert backtest_calls == []


def test_retry_classifier_exception_falls_through_to_needs_review(
    monkeypatch,
    tmp_path,
):
    from penrose.pipeline import sibling_scope

    service, module, spec, bundle, backtest_calls = _undeclared_read_fixture(
        tmp_path
    )
    monkeypatch.setattr(
        sibling_scope,
        "classify_undeclared_reads",
        lambda *args: (_ for _ in ()).throw(RuntimeError("classifier failed")),
    )

    result = _execute(
        service,
        module=module,
        spec=spec,
        bundle=bundle,
        retry_allowed=True,
    )

    assert result.control is BacktestControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert result.reconciliation_request is None
    assert backtest_calls == []


def test_scored_receipt_clears_stale_auto_impl_unavailable_marker(tmp_path):
    module_path = tmp_path / "impl.py"
    module_path.write_text("# scored sandbox module\n")
    module = SimpleNamespace(__file__=str(module_path), __auto_generated__=True)
    bundle = _Bundle()
    bundle._access_records = set()
    bundle.access_records = lambda: []
    digest_a = "a" * 64
    digest_b = "b" * 64
    capture = {
        "equity_spy": {
            "format": "penrose.series.v1",
            "raw_file_sha256": digest_a,
            "series_merkle_root": "1" * 64,
        },
        "us_tbill_3m": {
            "format": "penrose.series.v1",
            "raw_file_sha256": digest_b,
            "series_merkle_root": "2" * 64,
        },
        "admitted_but_unread": {
            "format": "penrose.series.v1",
            "raw_file_sha256": "c" * 64,
            "series_merkle_root": "3" * 64,
        },
    }

    def admit(scored_bundle):
        scored_bundle._reproduction_capture = capture
        return capture

    mres = _module_result(
        _series_accesses=[
            {"requested_name": "equity_spy", "resolved_key": "equity_spy"},
            {"requested_name": "us_tbill_3m", "resolved_key": "us_tbill_3m"},
        ],
        _consumed_series=["equity_spy", "us_tbill_3m"],
        _consumed_series_hashes={
            "equity_spy": digest_a,
            "us_tbill_3m": digest_b,
        },
        # Simulates the earlier empty-capture validation result. The scored
        # receipt above is complete and must replace this stale status.
        _reproducibility_unavailable_reason="series_access_not_captured",
    )
    result = _execute(
        BacktestService(_deps(
            [], run_module_once=lambda *args: mres, admit_bundle_series=admit,
        )),
        module=module,
        bundle=bundle,
    )

    assert result.control is BacktestControl.READY_FOR_VERDICT
    assert result.consumed_series == ("equity_spy", "us_tbill_3m")
    assert result.reproducibility_unavailable_reason is None
    assert "_reproducibility_unavailable_reason" not in result.module_result
    assert result.module_result["_consumed_series"] == [
        "equity_spy", "us_tbill_3m",
    ]
    assert set(result.reproduction_capture) == {
        "equity_spy", "us_tbill_3m", "admitted_but_unread",
    }
