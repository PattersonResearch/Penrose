from __future__ import annotations

from types import SimpleNamespace

import pytest

from penrose.brain import Claim, Decision
from penrose.pipeline import decisions, fidelity_memory, run, spec_gen
from penrose.pipeline.p1_ingest import IngestedSource


def _claim(
    *, claim_kind: str, claim_type: str, statement: str = "A declared quantitative claim."
) -> Claim:
    claim = Claim(
        claim_id=f"kind-{claim_kind}-{claim_type}",
        statement=statement,
        mechanism="unit",
        scope="unit",
        horizon="1d",
        source_id="kind-routing",
        source_span=statement,
        claimed_metric_quote="",
        applicable_strategy_class="unit",
        claim_kind=claim_kind,
    )
    claim.resolved_claim_type = claim_type
    return claim


def _predictive_spec() -> dict:
    return {
        "module_id": "relationship-executor",
        "claim_type": "predictive_regression",
        "claim_translation": "Test X_t against Y_t+1.",
        "inputs": ["x", "y"],
        "predictor": "x",
        "target": "y",
        "horizon": 1,
        "estimator": "single_predictor_ols_covariance_sign",
        "statistic": "coefficient",
        "param_grid": {},
        "signal_logic": "Emit the aligned relationship statistic; no trading overlay.",
        "kill_criterion": "The holdout coefficient does not retain the declared sign.",
    }


def _request_bindings(inputs: list[str]) -> list[dict]:
    """Minimal valid Phase-1 bindings for fake LLM specs with no test catalog."""
    return [{
        "role": f"input_{i}", "declared_identifier": identifier,
        "requirement": {
            "role": f"input_{i}", "domain": "unknown", "entity": "unknown",
            "instrument": "unknown", "venue": "unknown", "field": "unknown",
            "unit_currency": "unknown", "frequency": "unknown", "adjustment_roll": "unknown",
            "point_in_time": "unknown", "required_coverage": "claim sample",
        },
        "outcome": "request_new", "catalog_key": None,
        "equivalence_basis": "", "dimensions_checked": [],
    } for i, identifier in enumerate(inputs)]


def test_needs_kind_review_decision_is_a_non_kill_held_state(monkeypatch):
    claim = _claim(claim_kind="needs_kind_review", claim_type="trading_strategy")
    scientific = []
    operational = []
    monkeypatch.setattr(
        decisions, "_append_scientific_jsonl", lambda path, row: scientific.append(row)
    )
    monkeypatch.setattr(
        decisions, "_append_operational_jsonl", lambda path, row: operational.append(row)
    )
    monkeypatch.setattr(decisions, "_emit_trace", lambda *args: None)
    monkeypatch.setattr(decisions, "_now", lambda: "2026-07-18T00:00:00+00:00")
    monkeypatch.setattr(decisions, "_short_name", lambda value: value.claim_id)
    record = {"stages": {}}
    run_log = {
        "claims": [],
        "source_id": claim.source_id,
        "idempotency": {"run_id": "kind-run"},
    }

    decision = decisions._needs_kind_review(
        claim, run._claim_kind_routing(claim), record, run_log
    )

    assert decision.verdict == "needs_kind_review"
    assert decision.kill_reason is None
    assert record["stages"]["P3_kind_routing"]["verdict"] == "needs_kind_review"
    assert record["stages"]["P8"]["verdict"] == "needs_kind_review"
    assert scientific[0]["verdict"] == "needs_kind_review"
    assert scientific[0]["claim_kind"] == "needs_kind_review"
    assert operational[0]["type"] == "needs_kind_review"


def test_non_strategy_inoperable_spec_is_not_emitted(tmp_path, monkeypatch):
    claim = _claim(
        claim_kind="relationship",
        claim_type="descriptive_statistical",
    )
    source = IngestedSource(
        source_id=claim.source_id,
        title="A correlation paper",
        text="The paper reports a descriptive correlation.",
        n_pages=1,
        n_chars=43,
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.setattr(
        spec_gen,
        "classify_claim_type",
        lambda claim, source=None: "descriptive_statistical",
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_spec",
        lambda *args, **kwargs: {
            "module_id": "auto_bad_relationship",
            "strategy_class": "correlation",
            "strategy_family": {"components": ["correlation"], "method": "single"},
            "claim_type": "descriptive_statistical",
            "claim_translation": "No positions can be constructed.",
            "inputs": ["series_a", "series_b"],
            "signal_logic": "No trading signal.",
            "kill_criterion": "N/A — this is not a trading strategy",
            "unknowns": [],
        },
    )

    with pytest.raises(spec_gen.SpecKindReviewRequired) as caught:
        spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)

    assert caught.value.routing["claim_kind"] == "relationship"
    assert caught.value.routing["claim_type"] == "descriptive_statistical"
    assert not (tmp_path / f"{claim.claim_id}.yaml").exists()


def test_relationship_strategy_shaped_spec_bounces_before_archive(tmp_path, monkeypatch):
    claim = _claim(claim_kind="relationship", claim_type="trading_strategy")
    source = IngestedSource(
        source_id=claim.source_id,
        title="A measurement paper",
        text="The paper measures a persistent forecast error.",
        n_pages=1,
        n_chars=47,
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.setattr(
        spec_gen, "classify_claim_type", lambda claim, source=None: "trading_strategy"
    )
    monkeypatch.setattr(
        fidelity_memory, "confident_strategy_signature", lambda claim, source=None: True
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_spec",
        lambda *args, **kwargs: {
            "module_id": "auto_strategy_translation",
            "claim_type": "trading_strategy",
            "claim_translation": "Trade the forecast error.",
            "inputs": ["forecast", "actual"],
            "signal_logic": "Take positions from the error sign.",
            "kill_criterion": "OOS strategy return fails.",
            "unknowns": [],
        },
    )

    with pytest.raises(spec_gen.SpecKindReviewRequired) as caught:
        spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)

    assert "strategy or unsupported claim_type" in caught.value.routing["reason"]
    assert not (tmp_path / f"{claim.claim_id}.yaml").exists()


def test_fail_open_relationship_uses_llm_type_and_operable_statistical_spec(
    tmp_path, monkeypatch
):
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="The ensemble forecast has a persistent non-zero mean error versus NOAA actuals.",
    )
    source = IngestedSource(
        source_id=claim.source_id,
        title="Forecast error measurement",
        text=claim.statement,
        n_pages=1,
        n_chars=len(claim.statement),
        text_sha256="unit",
        injection_flags=[],
    )
    responses = iter([
        (
            {"claim_type": "descriptive_statistical", "rationale": "A mean error estimand."},
            SimpleNamespace(model="resolver-model"),
        ),
        (
            {
                "module_id": "ensemble_mean_error",
                "strategy_class": "forecast_measurement",
                "strategy_family": {"components": ["forecast_measurement"], "method": "single"},
                "claim_type": "descriptive_statistical",
                "claim_translation": "Estimate the mean of forecast minus NOAA actuals.",
                "inputs": ["ensemble_forecast", "noaa_actual"],
                "statistic_logic": "Compute paired forecast errors, their mean, and uncertainty.",
                "signal_logic": "Compute a descriptive statistic; no positions or P&L.",
                "kill_criterion": "The holdout mean-error confidence interval includes zero.",
                "unknowns": [],
                "data_bindings": _request_bindings(["ensemble_forecast", "noaa_actual"]),
            },
            SimpleNamespace(model="spec-model"),
        ),
    ])
    calls = []

    def fake_call_json(role, messages, **kwargs):
        calls.append((role, messages, kwargs))
        return next(responses)

    monkeypatch.setenv("PENROSE_LLM_API_KEY", "unit-key")
    monkeypatch.setattr(spec_gen.llm, "call_json", fake_call_json)
    monkeypatch.setattr(spec_gen, "_catalog_vocab", lambda: "")

    assert fidelity_memory.classify_claim_type(claim) == "trading_strategy"
    assert fidelity_memory.confident_strategy_signature(claim) is False
    spec = spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)

    assert len(calls) == 2
    assert spec_gen.relationship_spec_kind_routing(claim, spec) is None
    assert run._claim_kind_routing(claim, claim_type=spec["claim_type"]) is None
    assert spec["claim_type"] == "descriptive_statistical"
    assert spec["claim_type_resolution"] == {
        "method": "llm_allowlist",
        "claim_type": "descriptive_statistical",
        "model": "resolver-model",
        "prompt_version": spec_gen.RELATIONSHIP_CLAIM_TYPE_PROMPT_VERSION,
        "schema_version": spec_gen.RELATIONSHIP_CLAIM_TYPE_SCHEMA_VERSION,
    }
    assert spec["statistical_spec_generation"]["model"] == "spec-model"
    assert claim.resolved_claim_type == "descriptive_statistical"
    archived = (tmp_path / f"{claim.claim_id}.yaml").read_text()
    assert "claim_type_resolution:" in archived
    assert "statistical_spec_generation:" in archived
    del claim.resolved_claim_type
    monkeypatch.setattr(
        fidelity_memory,
        "classify_claim_type",
        lambda *args, **kwargs: pytest.fail("replay must use the frozen spec claim_type"),
    )
    assert run._authoritative_claim_type(claim, spec) == "descriptive_statistical"


@pytest.mark.parametrize(
    ("responses", "reason_fragment"),
    [
        (
            [({"claim_type": "trading_strategy"}, SimpleNamespace(model="bad-model"))],
            "could not select a valid statistical type",
        ),
        (
            [
                ({"claim_type": "descriptive_statistical"}, SimpleNamespace(model="resolver")),
                (
                    {
                        "module_id": "inoperable_relationship",
                        "strategy_class": "measurement",
                        "strategy_family": {"components": ["measurement"], "method": "single"},
                        "claim_type": "descriptive_statistical",
                        "claim_translation": "Measure the error.",
                        "inputs": ["forecast", "actual"],
                        "statistic_logic": "Compute the mean error.",
                        "signal_logic": "No trading overlay.",
                        "kill_criterion": "cannot_operationalize",
                        "unknowns": [],
                    },
                    SimpleNamespace(model="spec-model"),
                ),
            ],
            "inoperable statistical kill criterion",
        ),
    ],
)
def test_fail_open_relationship_invalid_llm_result_still_holds(
    tmp_path, monkeypatch, responses, reason_fragment
):
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="The ensemble forecast has a persistent non-zero mean error versus NOAA actuals.",
    )
    source = IngestedSource(
        source_id=claim.source_id,
        title="Measurement",
        text=claim.statement,
        n_pages=1,
        n_chars=len(claim.statement),
        text_sha256="unit",
        injection_flags=[],
    )
    normalized = []
    for result, response in responses:
        if isinstance(result, dict) and isinstance(result.get("inputs"), list):
            result = {**result, "data_bindings": _request_bindings(result["inputs"])}
        normalized.append((result, response))
    queued = iter(normalized)
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "unit-key")
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *args, **kwargs: next(queued))
    monkeypatch.setattr(spec_gen, "_catalog_vocab", lambda: "")

    with pytest.raises(spec_gen.SpecKindReviewRequired) as caught:
        spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)

    assert reason_fragment in caught.value.routing["reason"]
    assert not (tmp_path / f"{claim.claim_id}.yaml").exists()


def test_fail_open_relationship_offline_holds_without_calling_llm(tmp_path, monkeypatch):
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="The ensemble forecast has a persistent non-zero mean error versus NOAA actuals.",
    )
    source = IngestedSource(
        source_id=claim.source_id,
        title="Measurement",
        text=claim.statement,
        n_pages=1,
        n_chars=len(claim.statement),
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.delenv("PENROSE_LLM_API_KEY", raising=False)
    monkeypatch.setattr(
        spec_gen.llm,
        "call_json",
        lambda *args, **kwargs: pytest.fail("offline relationship resolution must not call the LLM"),
    )

    with pytest.raises(spec_gen.SpecKindReviewRequired, match="unavailable offline"):
        spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)


@pytest.mark.parametrize(
    ("claim_kind", "declared_type", "expected_kind"),
    [
        ("relationship", "formulaic_signal", "strategy"),
        ("strategy", "descriptive_statistical", "relationship"),
    ],
)
def test_operator_declared_claim_type_conflict_is_held(
    tmp_path, monkeypatch, claim_kind, declared_type, expected_kind
):
    claim = _claim(claim_kind=claim_kind, claim_type="trading_strategy")
    claim.data_provenance["claim_type"] = declared_type
    source = IngestedSource(
        source_id=claim.source_id,
        title="Operator claim",
        text=claim.statement,
        n_pages=1,
        n_chars=len(claim.statement),
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_relationship_claim_type",
        lambda *args: pytest.fail("conflicting declaration must hold before LLM resolution"),
    )

    routing = run._claim_kind_routing(claim, source=source)
    assert routing["claim_type"] == declared_type
    assert routing["expected_kind"] == expected_kind
    with pytest.raises(spec_gen.SpecKindReviewRequired):
        spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)


def test_valid_operator_relationship_type_overrides_classifier_and_selector(tmp_path, monkeypatch):
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="An unusually phrased assertion with no keyword signature.",
    )
    claim.data_provenance["claim_type"] = "descriptive_statistical"
    source = IngestedSource(
        source_id=claim.source_id,
        title="Operator claim",
        text=claim.statement,
        n_pages=1,
        n_chars=len(claim.statement),
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_relationship_claim_type",
        lambda *args: pytest.fail("valid operator declaration must bypass LLM type selection"),
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_spec",
        lambda *args, **kwargs: {
            "module_id": "operator_statistic",
            "strategy_class": "measurement",
            "strategy_family": {"components": ["measurement"], "method": "single"},
            "claim_type": "descriptive_statistical",
            "claim_translation": "Estimate the declared statistic.",
            "inputs": ["observations"],
            "statistic_logic": "Estimate the mean and uncertainty.",
            "signal_logic": "No positions or P&L.",
            "kill_criterion": "The holdout interval excludes the declared value.",
            "unknowns": [],
        },
    )

    assert fidelity_memory.classify_claim_type(claim) == "descriptive_statistical"
    assert run._claim_kind_routing(claim, source=source) is None
    spec = spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)
    assert spec["claim_type"] == "descriptive_statistical"


def test_strategy_spec_generation_never_calls_relationship_type_selector(tmp_path, monkeypatch):
    claim = _claim(
        claim_kind="strategy",
        claim_type="trading_strategy",
        statement="A momentum strategy earns positive net returns.",
    )
    source = IngestedSource(
        source_id=claim.source_id,
        title="Strategy",
        text=claim.statement,
        n_pages=1,
        n_chars=len(claim.statement),
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "unit-key")
    monkeypatch.setattr(
        spec_gen,
        "_llm_relationship_claim_type",
        lambda *args: pytest.fail("strategy claims must not call relationship type selection"),
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_spec",
        lambda *args, **kwargs: {
            "module_id": "legacy_strategy",
            "strategy_class": "momentum",
            "strategy_family": {"components": ["momentum"], "method": "single"},
            "claim_type": "trading_strategy",
            "claim_translation": "Run the declared momentum strategy.",
            "inputs": ["price"],
            "signal_logic": "Use the declared momentum signal.",
            "kill_criterion": "The OOS strategy statistic fails.",
            "unknowns": [],
        },
    )

    spec = spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)
    assert spec["claim_type"] == "trading_strategy"
    assert "claim_type_resolution" not in spec
    assert "statistical_spec_generation" not in spec


def test_relationship_operable_statistical_spec_proceeds(tmp_path, monkeypatch):
    claim = _claim(
        claim_kind="relationship",
        claim_type="descriptive_statistical",
    )
    source = IngestedSource(
        source_id=claim.source_id,
        title="A correlation paper",
        text="The paper reports a descriptive correlation.",
        n_pages=1,
        n_chars=43,
        text_sha256="unit",
        injection_flags=[],
    )
    monkeypatch.setattr(
        spec_gen,
        "classify_claim_type",
        lambda claim, source=None: "descriptive_statistical",
    )
    monkeypatch.setattr(
        spec_gen,
        "_llm_spec",
        lambda *args, **kwargs: {
            "module_id": "auto_operable_relationship",
            "strategy_class": "correlation",
            "strategy_family": {"components": ["correlation"], "method": "single"},
            "claim_type": "descriptive_statistical",
            "claim_translation": "Estimate the declared correlation.",
            "inputs": ["series_a", "series_b"],
            "statistic_logic": "Estimate correlation and its confidence interval.",
            "signal_logic": "No positions or PnL.",
            "kill_criterion": "The holdout confidence interval includes zero.",
            "unknowns": [],
        },
    )

    spec = spec_gen.generate_spec(claim, source, use_llm=True, specs_dir=tmp_path)

    assert spec["claim_type"] == "descriptive_statistical"
    assert claim.resolved_claim_type == "descriptive_statistical"
    assert (tmp_path / f"{claim.claim_id}.yaml").exists()


def test_relationship_claim_uses_existing_relationship_executor(monkeypatch):
    claim = _claim(claim_kind="relationship", claim_type="predictive_regression")
    built = SimpleNamespace(__module_id__="relationship-executor")
    calls = []
    monkeypatch.setattr(
        run.predictive_regression,
        "build_module",
        lambda spec, routed_claim: calls.append((spec, routed_claim)) or built,
    )

    spec = _predictive_spec()
    assert run._claim_kind_routing(claim) is None
    assert run.module_for_replay(spec, claim) is built
    assert calls == [(spec, claim)]


def test_relationship_fail_open_default_proceeds_past_b3a():
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="The forecast has a persistent non-zero mean error versus NOAA actuals.",
    )

    assert fidelity_memory.classify_claim_type(claim) == "trading_strategy"
    assert fidelity_memory.confident_strategy_signature(claim) is False
    assert run._claim_kind_routing(claim) is None


def test_relationship_claim_with_strategy_type_is_held_before_executor(monkeypatch):
    claim = _claim(
        claim_kind="relationship",
        claim_type="formulaic_signal",
        statement="signal formula: rank(close); trade_series: btc_spot; position_map: sign",
    )
    monkeypatch.setattr(
        run.formulaic_signal,
        "build_module",
        lambda *args: pytest.fail("strategy executor must not run"),
    )

    routing = run._claim_kind_routing(claim)
    assert fidelity_memory.confident_strategy_signature(claim) is True
    assert routing["expected_kind"] == "strategy"
    with pytest.raises(ValueError, match="^needs_kind_review:"):
        run.module_for_replay({"claim_type": "formulaic_signal"}, claim)


def test_confident_trading_strategy_reconciliation_is_recorded_in_decision_metrics():
    claim = _claim(
        claim_kind="relationship",
        claim_type="",
        statement="Trade the momentum signal with a long position.",
    )
    routing = run._claim_kind_routing(claim)

    assert routing["action"] == "reconcile_confident_trading_strategy"
    record = {"stages": {}}
    from penrose.pipeline.run_services.claim_screening import ClaimScreening

    ClaimScreening._reconcile_confident_trading_strategy(claim, routing, record)
    decision = Decision(
        decision_id="kind-reconciliation-d1",
        claim_id=claim.claim_id,
        verdict="underpowered",
        kill_reason=None,
        rationale="unit",
        metrics={},
    )
    row = decisions._decision_log_row(
        decision, claim, {"source_id": claim.source_id, "idempotency": {}}
    )

    expected = {
        "from": {"claim_kind": "relationship", "claim_type": None},
        "to": {"claim_kind": "strategy", "claim_type": "trading_strategy"},
        "confidence_signal": "confident_strategy_signature",
        "reason": routing["reason"],
    }
    assert decision.metrics["kind_auto_reconciliation"] == expected
    assert row["metrics"]["kind_auto_reconciliation"] == expected


def test_incomplete_relationship_contract_still_requires_kind_review():
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="The forecast has a persistent non-zero mean error versus NOAA actuals.",
    )
    incomplete_spec = {
        "claim_type": "descriptive_statistical",
        "inputs": ["forecast", "actual"],
        "signal_logic": "Estimate the declared relationship.",
        "kill_criterion": "The estimate does not retain the declared sign.",
        # The required statistical contract deliberately omits statistic_logic.
    }

    assert fidelity_memory.confident_strategy_signature(claim) is False
    assert run._claim_kind_routing(claim) is None
    routing = spec_gen.relationship_spec_kind_routing(claim, incomplete_spec)

    assert routing is not None
    assert "incomplete statistical contract" in routing["reason"]


def test_strategy_claim_replay_path_is_unchanged(monkeypatch):
    claim = _claim(claim_kind="strategy", claim_type="formulaic_signal")
    built = SimpleNamespace(__module_id__="strategy-executor")
    calls = []
    monkeypatch.setattr(
        run.formulaic_signal,
        "build_module",
        lambda spec, routed_claim: calls.append((spec, routed_claim)) or built,
    )

    assert run._claim_kind_routing(claim) is None
    assert run.module_for_replay({"claim_type": "formulaic_signal"}, claim) is built
    assert calls == [({"claim_type": "formulaic_signal"}, claim)]


def test_relationship_replay_never_uses_strategy_executor_without_text_signature(monkeypatch):
    claim = _claim(
        claim_kind="relationship",
        claim_type="trading_strategy",
        statement="The forecast has a persistent non-zero mean error versus NOAA actuals.",
    )
    monkeypatch.setattr(
        run.formulaic_signal,
        "build_module",
        lambda *args: pytest.fail("strategy executor must not run"),
    )

    with pytest.raises(ValueError, match="^needs_kind_review:"):
        run.module_for_replay({"claim_type": "formulaic_signal"}, claim)
