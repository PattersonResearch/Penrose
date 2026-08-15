from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest

from penrose import config, evidence_cards
from penrose.brain import Claim, Decision
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import decisions
from penrose.pipeline.run_data_requests import _structured_proxy_requirements
from penrose.pipeline.run_services import (
    BacktestControl,
    BacktestDeps,
    BacktestService,
    VerdictControl,
    VerdictDeps,
    VerdictService,
)


def _claim() -> Claim:
    return Claim(
        claim_id="proxy-emission-c1",
        statement="The declared MES test holds over 2020.",
        mechanism="declared mechanism",
        scope="unit",
        horizon="daily",
        source_id="proxy-emission-source",
        source_span="The declared MES test holds over 2020.",
        claimed_metric_quote="declared metric",
        applicable_strategy_class="unit",
        sample_period={"start": "2020-01-01", "end": "2020-12-31"},
    )


def _requirement() -> dict:
    return {
        "role": "input_0",
        "domain": "futures",
        "entity": "S&P 500",
        "instrument": "Micro E-mini futures (MES)",
        "venue": "CME",
        "field": "close",
        "unit_currency": "USD",
        "frequency": "daily",
        "adjustment_roll": "unadjusted continuous roll",
        "point_in_time": "as_of_close",
        "required_coverage": {"start": "2020-01-01", "end": "2020-12-31"},
    }


def _spec(outcome: str = "proxy_candidate") -> dict:
    binding = {
        "role": "input_0",
        "declared_identifier": "micro_es_futures_close_daily",
        "requirement": _requirement(),
        "outcome": outcome,
        "catalog_key": "es_close_daily",
    }
    if outcome == "proxy_candidate":
        binding.update({
            "same_underlying": True,
            "proxy_reason": "MES wrapper versus ES wrapper.",
        })
    return {
        "claim_type": "trading_strategy",
        "inputs": ["es_close_daily"],
        "data_binding_resolution": {
            "schema_version": 2,
            "proxy_bound": outcome == "proxy_candidate",
            "bindings": [binding],
        },
    }


def _gap() -> dict:
    return {
        "dimensions": [{
            "axis": "instrument",
            "required": "Micro E-mini futures (MES)",
            "observed": None,
            "status": "non_nil",
        }],
        "severity": "material",
    }


class _Bundle:
    def accessed_synthetic(self):
        return False


def _would_be(verdict: str) -> Decision:
    return Decision(
        decision_id="proxy-emission-c1-d1",
        claim_id="proxy-emission-c1",
        verdict=verdict,
        kill_reason="no_oos_edge" if verdict == "kill" else None,
        rationale=f"would have emitted {verdict}",
        metrics={"dsr": -0.4 if verdict == "kill" else 0.8, "n_trials": 1},
    )


def _verdict_result(verdict: str, *, spec=None, record=None):
    record = record or {
        "stages": {
            "P6_convergence": {
                "convergence_gap": _gap(),
                "coverage_floor_passed": True,
                "proxy_provisional_required": True,
            },
        },
    }
    service = VerdictService(VerdictDeps(
        p8_verdict=lambda *_args, **kwargs: _would_be(verdict),
        attach_parameter_fragility=lambda *_args: False,
        attach_frozen_portfolio_battery=lambda *_args: False,
        holdout_lock=nullcontext(),
        consult_holdout=lambda _claim, _bt, _mres, decision, _synthetic, module=None: (
            decision, {}
        ),
        corpus_isolation=lambda *_args: {"nearest": None},
        progress=lambda *_args, **_kwargs: None,
        short_name=lambda _claim: "proxy emission",
        timed_stage_call=lambda _record, _stage, fn, *args: fn(*args),
        assess_fidelity=lambda *_args: {},
        proxy_provisional=decisions._proxy_provisional,
        fidelity_check=False,
        fidelity_kill_confidence=0.9,
    ))
    result = service.evaluate(
        claim=_claim(),
        backtest={"dsr": 0.8},
        module_result={"ok": True},
        module=SimpleNamespace(),
        bundle=_Bundle(),
        spec=spec or _spec(),
        record=record,
        run_log={"claims": []},
        reader=object(),
        cost_frac=0.0,
        bundle_synthetic=False,
        is_auto=False,
        use_llm=False,
        paper_title="Proxy emission",
        claim_i=1,
        claim_n=1,
    )
    return result, record


@pytest.mark.parametrize(
    ("would_be", "kill_reason"),
    [("research-supported", None), ("kill", "no_oos_edge")],
)
def test_proxy_survival_and_kill_emit_the_same_quarantined_state(
    would_be, kill_reason
):
    result, record = _verdict_result(would_be)

    assert result.control is VerdictControl.READY_FOR_COMMIT
    assert result.decision.verdict == "proxy_provisional"
    assert result.decision.kill_reason is None
    assert result.decision.adjudication_status == "non_adjudicable"
    assert result.decision.proxy_test_outcome == {
        "would_be_verdict": would_be,
        "kill_reason": kill_reason,
        "metrics": {
            "dsr": -0.4 if would_be == "kill" else 0.8,
            "n_trials": 1,
            "corpus_isolation": {"nearest": None},
            "convergence_gap": _gap(),
        },
    }
    assert record["stages"]["P8"]["verdict"] == "proxy_provisional"


def test_proxy_relabel_is_outcome_blind():
    survival, _ = _verdict_result("research-supported")
    killed, _ = _verdict_result("kill")

    assert (
        survival.decision.verdict,
        survival.decision.kill_reason,
        survival.decision.adjudication_status,
        survival.decision.decision_id,
    ) == (
        killed.decision.verdict,
        killed.decision.kill_reason,
        killed.decision.adjudication_status,
        killed.decision.decision_id,
    ) == (
        "proxy_provisional",
        None,
        "non_adjudicable",
        "proxy-emission-c1-proxy-provisional",
    )
    assert survival.decision.proxy_test_outcome["would_be_verdict"] != (
        killed.decision.proxy_test_outcome["would_be_verdict"]
    )


def test_exact_catalog_binding_keeps_its_real_verdict():
    result, record = _verdict_result(
        "research-supported",
        spec=_spec("exact_catalog"),
        record={"stages": {}},
    )

    assert result.decision.verdict == "research-supported"
    assert not hasattr(result.decision, "proxy_test_outcome") or (
        result.decision.proxy_test_outcome is None
    )
    assert record["stages"]["P8"]["verdict"] == "research-supported"


def test_below_floor_proxy_routes_needs_data_before_p7(tmp_path, monkeypatch):
    index = pd.date_range("2020-10-01", "2020-12-31", freq="D", tz="UTC")
    bundle = DataBundle(series={
        "es_close_daily": Series(
            "es_close_daily",
            pd.Series(range(1, len(index) + 1), index=index, dtype=float),
            "unit-fixture",
            "USD",
        ),
    })
    record = {"stages": {}}
    p7_calls = []
    monkeypatch.setattr(config, "DATA_REQUESTS", tmp_path / "data_requests.jsonl")
    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(decisions, "_emit_trace", lambda *_args, **_kwargs: None)

    def run_module(_module, data_bundle, _claim, _cost, _is_auto):
        loaded = data_bundle.get("es_close_daily").data
        return {
            "ok": True,
            "net": loaded.pct_change().fillna(0.0),
            "positions": pd.Series(1.0, index=loaded.index),
            "bars_per_year": 365.0,
        }

    service = BacktestService(BacktestDeps(
        run_module_once=run_module,
        is_data_unavailable_reason=lambda _reason: False,
        auto_fetch_and_retry=lambda *_args: {"retried": False},
        needs_review=lambda *_args, **_kwargs: None,
        needs_data=decisions._needs_data,
        needs_implementer=lambda *_args, **_kwargs: None,
        engine_error=lambda *_args, **_kwargs: None,
        variable_coverage_check=lambda _code, _spec: {"needs_review": False},
        family=lambda *_args: "family::unit",
        structured_family=lambda *_args: {"name": "unit"},
        regime_schemes=lambda _prices: {},
        run_backtest=lambda *_args, **_kwargs: p7_calls.append(True) or {},
        generation_source=lambda *_args: "external",
        preregistered_single_cohort=lambda *_args: True,
        declared_grid_size=lambda _spec: 1,
        authoritative_claim_type=lambda *_args: "trading_strategy",
        claim_budget_exceeded=lambda _started: False,
        skip=lambda *_args: None,
        timestamp=pd.Timestamp,
    ))
    run_log = {
        "claims": [],
        "source_id": "proxy-emission-source",
        "idempotency": {"run_id": "unit"},
    }

    result = service.execute(
        claim=_claim(),
        source=object(),
        module=SimpleNamespace(),
        spec=_spec(),
        bundle=bundle,
        record=record,
        run_log=run_log,
        cost_frac=0.0,
        claim_started=0.0,
        provenance={},
        synthetic=False,
        auto_fetch_attempted=set(),
    )

    expected = _structured_proxy_requirements(_spec())
    request_row = json.loads(config.DATA_REQUESTS.read_text().splitlines()[-1])
    assert result.control is BacktestControl.TERMINAL
    assert result.decision.verdict == "needs_data"
    assert p7_calls == []
    assert record["stages"]["P6_convergence"]["coverage_floor_passed"] is False
    assert record["data_binding_requests"] == expected
    assert request_row["structured_requirements"] == expected
    assert request_row["missing_series"] == [expected[0]["request_key"]]


def test_emitted_proxy_row_carries_gap_and_fails_both_eligibility_gates(
    tmp_path, monkeypatch
):
    result, record = _verdict_result("research-supported")
    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "REVIEW_QUEUE", tmp_path / "review_queue.jsonl")
    monkeypatch.setattr(decisions, "_emit_trace", lambda *_args, **_kwargs: None)
    run_log = {
        "claims": [],
        "source_id": "proxy-emission-source",
        "idempotency": {"run_id": "unit"},
    }

    decisions._queue_and_log(_claim(), result.decision, run_log, record)

    row = json.loads(config.DECISIONS_LOG.read_text().splitlines()[-1])
    queued = json.loads(config.REVIEW_QUEUE.read_text().splitlines()[-1])
    card = {
        **row,
        "analysis_backed": True,
        "synthetic": False,
        "fidelity": {"faithful": True},
    }
    assert row["verdict"] == "proxy_provisional"
    assert row["convergence_gap"] == _gap()
    assert row["proxy_test_outcome"]["would_be_verdict"] == "research-supported"
    assert evidence_cards.scientific_eligibility(card) == (
        False, "not_adjudicable"
    )
    assert evidence_cards._adjudicable_for_tally(row) is False
    assert queued["type"] == "proxy_convergence"
    assert queued["convergence_gap"] == _gap()
    assert "proxy_test_outcome" not in queued
