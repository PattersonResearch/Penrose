from __future__ import annotations

from dataclasses import replace
import hashlib
from types import SimpleNamespace

import pytest

from penrose.commons import sha256_json
from penrose.pipeline.run_services import (
    BacktestService,
    DeterministicExecutor,
    FeedbackReconstructionControl,
    ReconstructionControl,
    ReconstructionDeps,
    ReconstructionResult,
    ReconstructionService,
    validate_reconciliation_delta,
)
from penrose.pipeline.spec_gen import SpecKindReviewRequired, SpecModelRejected


def _claim():
    return SimpleNamespace(
        claim_id="claim-1",
        applicable_strategy_class="novel",
        statement="A falsifiable claim",
        mechanism="declared mechanism",
    )


def _deps(calls: list, **overrides) -> ReconstructionDeps:
    def timed(record, stage, fn, *args, **kwargs):
        calls.append(("timed", stage))
        return fn(*args, **kwargs)

    defaults = dict(
        registry_get=lambda cls: None,
        timed_stage_call=timed,
        claim_budget_exceeded=lambda started: False,
        skip=lambda claim, reason, note, record, run_log: (
            "skip",
            reason,
            note,
        ),
        assess_route_fidelity=lambda claim, code: {"verified": True},
        generate_spec=lambda claim, source, **kwargs: {
            "claim_type": "novel",
            "_path": "spec.json",
        },
        spec_kind_routing=lambda claim, spec: None,
        record_spec_inputs=lambda record, spec: calls.append(("inputs", spec)),
        authoritative_claim_type=lambda claim, spec=None, source=None: (
            spec or {}
        ).get("claim_type", "novel"),
        binding_review=lambda claim, spec, bundle: None,
        missing_spec_inputs=lambda spec, bundle: [],
        assess_spec_fidelity=lambda claim, spec: {"faithful": True, "confidence": 1},
        fidelity_confidently_unfaithful=lambda result: result.get("faithful") is False,
        persist_fidelity_rejection=lambda claim, spec, result: calls.append(
            ("rejected", spec, result)
        ),
        cannot_replicate_unfaithful_spec=lambda *args: ("cannot_replicate", args[1]),
        p3_engine_error=lambda claim, exc, record, run_log: ("engine_error", str(exc)),
        needs_kind_review=lambda claim, routing, record, run_log: (
            "needs_kind_review",
            routing,
        ),
        needs_implementer=lambda claim, reason, record, run_log, **kwargs: (
            "needs_implementer",
            reason,
            kwargs,
        ),
        auto_implement=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("auto implementation was not expected")
        ),
        docker_available=lambda: False,
        ensure_docker_image=lambda: False,
        needs_review=lambda claim, reason, record, run_log, **kwargs: (
            "needs_review",
            reason,
            kwargs,
        ),
        needs_data=lambda claim, reason, record, run_log: ("needs_data", reason),
        human_review_explanation=lambda kind, detail: {"kind": kind, "detail": detail},
        append_operational_jsonl=lambda path, row: calls.append(("append", path, row)),
        review_queue="review.jsonl",
        now=lambda: "fixed-time",
        short_name=lambda claim: "short claim",
        fidelity_check=False,
        auto_implement_modules=False,
        max_spec_attempts=3,
    )
    defaults.update(overrides)
    return ReconstructionDeps(**defaults)


def _run(service, *, claim=None, record=None, run_log=None, use_llm=False, register=None):
    return service.reconstruct(
        claim=claim or _claim(),
        source=object(),
        bundle=object(),
        record=record or {"stages": {}},
        run_log=run_log or {},
        use_llm=use_llm,
        cost_frac=0.001,
        claim_started=1.0,
        register_generated_module=register or (lambda: None),
    )


def _retry_snapshot():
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
    return {"entries": entries, "hash": sha256_json(entries)}


def _retry_fixture(tmp_path):
    claim = _claim()
    claim.search_cohort_id = "cohort-original"
    claim.search_denominator = 9
    source = SimpleNamespace(source_id="source-1")
    parent_path = tmp_path / "parent.yaml"
    parent_path.write_text("frozen: parent\n")
    parent_spec = {
        "_path": str(parent_path),
        "_claim_id": claim.claim_id,
        "_source_id": source.source_id,
        "claim_type": "novel",
        "strategy_family": {"method": "single", "components": ["unit"]},
        "estimand": "mean net return",
        "search_denominator": 9,
        "param_grid": {"lookback": [5, 10]},
        "execution_contract": {"order_mode": "taker"},
        "kill_criterion": "mean <= 0",
        "inputs": ["equity_spy"],
    }
    parent_module_path = tmp_path / "parent.py"
    parent_module_path.write_text("# rejected parent\n")
    parent_module = SimpleNamespace(
        __file__=str(parent_module_path),
        __module_id__="parent-module",
    )
    snapshot = _retry_snapshot()
    request = BacktestService._reconciliation_request(
        claim=claim,
        module=parent_module,
        spec=parent_spec,
        catalog_snapshot=snapshot,
        observed_series=("equity_spy_high",),
        declared_series={"equity_spy"},
        undeclared=["equity_spy_high"],
        classification={
            "eligible": True,
            "reason": "all_undeclared_reads_are_exact_ohlcv_siblings",
            "rows": [{
                "undeclared_key": "equity_spy_high",
                "matched_declared_key": "equity_spy",
                "eligible": True,
                "reason": "exact_declared_ohlcv_sibling",
            }],
        },
    )
    return claim, source, parent_spec, parent_module, snapshot, request


def _child_spec(tmp_path, parent, request, snapshot, *, inputs=None):
    child_path = tmp_path / "child.yaml"
    child_path.write_text("frozen: child\n")
    inputs = list(inputs or ["equity_spy", "equity_spy_high"])
    child = dict(parent)
    child.update({
        "_path": str(child_path),
        "_spec_sha256": hashlib.sha256(child_path.read_bytes()).hexdigest(),
        "inputs": inputs,
        "artifact_lineage": {
            "artifact_revision": 2,
            "retry_ordinal": 1,
            "retry_id": request.retry_id,
            "parent_spec_sha256": request.parent_spec_sha256,
            "parent_module_sha256": request.parent_module_sha256,
            "evidence_sha256": request.evidence_sha256,
            "feedback_sha256": request.feedback_sha256,
            "catalog_snapshot_sha256": request.catalog_snapshot_sha256,
        },
        "data_binding_resolution": {
            "catalog_snapshot_hash": snapshot["hash"],
            "bindings": [
                {
                    "role": f"input_{index}",
                    "outcome": "exact_catalog",
                    "catalog_key": key,
                }
                for index, key in enumerate(inputs)
            ],
        },
    })
    return child


def test_feedback_reconstruction_calls_spec_once_faces_full_p6_and_forces_fresh_build(
    tmp_path,
):
    claim, source, parent, parent_module, snapshot, request = _retry_fixture(tmp_path)
    calls = []
    child = _child_spec(tmp_path, parent, request, snapshot)
    fresh_path = tmp_path / "fresh-p7r1.py"
    fresh_path.write_text("# fresh retry module\n")
    fresh_module = SimpleNamespace(
        __file__=str(fresh_path),
        __module_id__="fresh-p7r1-module",
    )

    def generate(*args, **kwargs):
        calls.append(("generate", kwargs))
        return child

    def implement(*args, **kwargs):
        calls.append(("implement", kwargs))
        return {
            "ok": True,
            "module": fresh_module,
            "module_id": fresh_module.__module_id__,
            "validation": {"passed": True},
        }

    deps = _deps(
        calls,
        registry_get=lambda cls: (_ for _ in ()).throw(
            AssertionError("feedback reconstruction must never registry_get")
        ),
        generate_spec=generate,
        spec_kind_routing=lambda claim, spec: calls.append(("kind", spec)) or None,
        record_spec_inputs=lambda record, spec: calls.append(("inputs", spec)),
        binding_review=lambda claim, spec, bundle: calls.append(("binding", spec)) or None,
        missing_spec_inputs=lambda spec, bundle: calls.append(("availability", spec)) or [],
        assess_spec_fidelity=lambda claim, spec: calls.append(("fidelity", spec)) or {
            "faithful": True,
            "confidence": 1,
        },
        auto_implement=implement,
        docker_available=lambda: True,
        ensure_docker_image=lambda: True,
        fidelity_check=True,
        auto_implement_modules=True,
        catalog_snapshot=lambda: snapshot,
    )
    service = ReconstructionService({}, deps)

    result = service.reconstruct_from_feedback_once(
        claim=claim,
        source=source,
        parent_spec=parent,
        parent_module=parent_module,
        request=request,
        bundle=object(),
        cost_frac=0.001,
        use_llm=True,
        catalog_snapshot=snapshot,
        record={"stages": {}},
    )

    assert result.control is FeedbackReconstructionControl.READY
    assert result.spec is child and result.module is fresh_module
    assert result.child_artifacts == {
        "revision": 2,
        "spec_path": child["_path"],
        "spec_sha256": child["_spec_sha256"],
        "module_path": str(fresh_path),
        "module_sha256": hashlib.sha256(fresh_path.read_bytes()).hexdigest(),
    }
    assert [name for name, *_ in calls].count("generate") == 1
    assert [name for name, *_ in calls].count("implement") == 1
    assert {"kind", "binding", "availability", "fidelity"} <= {
        name for name, *_ in calls
    }
    generate_kwargs = next(row[1] for row in calls if row[0] == "generate")
    assert generate_kwargs["model_fix_feedback"] == request.feedback_text
    assert generate_kwargs["catalog_snapshot"] is snapshot
    assert generate_kwargs["allow_degraded_fallback"] is False
    implement_kwargs = next(row[1] for row in calls if row[0] == "implement")
    assert implement_kwargs["build_id"]
    assert claim.search_cohort_id == "cohort-original"
    assert claim.search_denominator == 9


def test_feedback_reconstruction_stub_refuses_once_without_decision_writer(tmp_path):
    claim, source, parent, parent_module, snapshot, request = _retry_fixture(tmp_path)
    calls = []
    stub = _child_spec(tmp_path, parent, request, snapshot)
    stub["_llm_mode"] = "stub"
    deps = _deps(
        calls,
        generate_spec=lambda *args, **kwargs: calls.append(("generate", kwargs)) or stub,
        needs_review=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("feedback reconstruction cannot write a decision")
        ),
        needs_data=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("feedback reconstruction cannot write a decision")
        ),
        auto_implement=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("stub must not reach implementer")
        ),
        auto_implement_modules=True,
        catalog_snapshot=lambda: snapshot,
    )

    result = ReconstructionService({}, deps).reconstruct_from_feedback_once(
        claim=claim,
        source=source,
        parent_spec=parent,
        parent_module=parent_module,
        request=request,
        bundle=object(),
        cost_frac=0.001,
        use_llm=True,
        catalog_snapshot=snapshot,
    )

    assert result.control is FeedbackReconstructionControl.FAILED
    assert result.failure_outcome == "spec_refused"
    assert "degraded stub" in result.reason
    assert [row[0] for row in calls].count("generate") == 1


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ({"strategy_family": {"method": "changed"}}, "strategy_family"),
        ({"estimand": "different estimand"}, "estimand"),
        ({"claim_type": "different"}, "claim_type"),
    ],
)
def test_reconciliation_delta_refuses_claim_family_or_estimand_change(
    tmp_path, mutation, reason
):
    _claim_obj, _source, parent, _module, snapshot, request = _retry_fixture(tmp_path)
    child = _child_spec(tmp_path, parent, request, snapshot)
    child.update(mutation)

    assert reason in validate_reconciliation_delta(parent, child, request, snapshot)


def test_reconciliation_delta_refuses_different_instrument_and_collapsed_slot(
    tmp_path,
):
    _claim_obj, _source, parent, _module, snapshot, request = _retry_fixture(tmp_path)
    different = _child_spec(
        tmp_path, parent, request, snapshot,
        inputs=["equity_spy", "equity_qqq_high"],
    )
    assert "outside the retry-eligible" in validate_reconciliation_delta(
        parent, different, request, snapshot
    )

    collapsed = _child_spec(tmp_path, parent, request, snapshot)
    collapsed["data_binding_resolution"]["bindings"] = collapsed[
        "data_binding_resolution"
    ]["bindings"][:1]
    assert "separate input_1 binding" in validate_reconciliation_delta(
        parent, collapsed, request, snapshot
    )


def test_reconciliation_delta_refuses_scalar_field_series_smuggling(tmp_path):
    """A child cannot launder a different-instrument read through a scalar input-bearing
    field (predictor/market_series/...) that ``inputs`` alone would not surface but the
    P7 honesty gate declares via ``spec_input_names``."""
    _claim_obj, _source, parent, _module, snapshot, request = _retry_fixture(tmp_path)

    # inputs stays legal (the eligible OHLCV sibling), but a NEW scalar field points at
    # a different instrument -- invisible to an inputs-only validator, declared by the gate.
    smuggled = _child_spec(tmp_path, parent, request, snapshot)
    smuggled["market_series"] = "equity_qqq_high"
    reason = validate_reconciliation_delta(parent, smuggled, request, snapshot)
    assert reason is not None
    assert (
        "input-bearing spec field market_series" in reason
        or "outside the retry-eligible" in reason
    )

    # Repointing an EXISTING scalar field to a different instrument is likewise refused.
    parent_with_field = dict(parent)
    parent_with_field["predictor"] = "equity_spy"
    repointed = _child_spec(tmp_path, parent_with_field, request, snapshot)
    repointed["predictor"] = "equity_qqq_high"
    reason = validate_reconciliation_delta(
        parent_with_field, repointed, request, snapshot
    )
    assert reason is not None
    assert (
        "input-bearing spec field predictor" in reason
        or "outside the retry-eligible" in reason
    )


def test_registered_module_and_timeout_preserve_control_boundaries():
    calls = []
    module = SimpleNamespace(__module_id__="registered")
    service = ReconstructionService({}, _deps(calls, registry_get=lambda cls: module))
    record = {"stages": {}}

    result = _run(service, record=record)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert result.module is module and result.spec is None
    assert record["stages"]["P6"] == {
        "module_id": "registered",
        "spec_generated": False,
    }

    timeout = ReconstructionService(
        {},
        _deps(
            [],
            registry_get=lambda cls: module,
            claim_budget_exceeded=lambda started: True,
        ),
    )
    result = _run(timeout)
    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision == (
        "skip",
        "timeout",
        "skipped: per-claim time budget exceeded before module routing",
    )


def test_deterministic_frozen_portfolio_is_not_registered_as_generated():
    calls, registered = [], []
    module = SimpleNamespace(__module_id__="frozen-portfolio")
    service = ReconstructionService(
        {
            "frozen_portfolio": DeterministicExecutor(
                lambda spec, routed_claim: module,
                "deterministic_frozen_portfolio",
            )
        },
        _deps(
            calls,
            generate_spec=lambda claim, source, **kwargs: {
                "claim_type": "frozen_portfolio", "_path": "spec.json",
            },
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, register=lambda: registered.append(True))

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert result.module is module
    assert registered == []
    assert record["stages"]["P6"] == {
        "module_id": "frozen-portfolio",
        "spec_generated": True,
        "auto_implemented": False,
        "deterministic_provided_series": False,
        "deterministic_event_market": False,
        "deterministic_regression": False,
        "deterministic_factor_spanning": False,
        "deterministic_relative_sharpe": False,
        "deterministic_cross_sectional_sort": False,
        "deterministic_event_study": False,
        "deterministic_forecast_skill": False,
        "deterministic_cross_sectional_alpha": False,
        "deterministic_formulaic_signal": False,
        "deterministic_frozen_portfolio": True,
        "spec_path": "spec.json",
        "validation": {"deterministic": "frozen_portfolio"},
        "note": "deterministic frozen-portfolio executor; backtesting",
    }


def test_relationship_bypasses_registered_strategy_module_for_statistical_executor():
    calls = []
    strategy_module = SimpleNamespace(__module_id__="registered-strategy")
    statistical_module = SimpleNamespace(__module_id__="deterministic-regression")
    claim = _claim()
    claim.claim_kind = "relationship"
    service = ReconstructionService(
        {
            "predictive_regression": DeterministicExecutor(
                lambda spec, routed_claim: statistical_module,
                "deterministic_regression",
            )
        },
        _deps(
            calls,
            registry_get=lambda cls: strategy_module,
            generate_spec=lambda claim, source, **kwargs: {
                "claim_type": "predictive_regression",
                "_path": "spec.json",
            },
        ),
    )

    result = _run(service, claim=claim)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert result.module is statistical_module
    assert result.module is not strategy_module


def test_route_fidelity_rejection_falls_through_and_spec_error_is_terminal():
    calls = []
    module = SimpleNamespace(__module_id__="wrong", __file__="/does/not/exist")

    def fail_spec(*args, **kwargs):
        raise RuntimeError("provider down")

    record = {"stages": {}}
    service = ReconstructionService(
        {},
        _deps(
            calls,
            registry_get=lambda cls: module,
            fidelity_check=True,
            assess_route_fidelity=lambda claim, code: {
                "verified": False,
                "note": "x" * 200,
                "confidence": 0.9,
            },
            generate_spec=fail_spec,
        ),
    )

    result = _run(service, record=record, use_llm=True)

    assert result.decision == ("engine_error", "provider down")
    assert result.generated_specs == ()
    assert record["stages"]["P6_route_fidelity"] == {
        "reused": False,
        "reason": "x" * 140,
        "confidence": 0.9,
        "trusted_override": False,
    }
    assert [entry for entry in calls if entry[0] == "timed"] == [
        ("timed", "P6_route_fidelity"),
        ("timed", "P6"),
    ]


def test_trust_declared_routing_keeps_module_on_route_fidelity_failure(monkeypatch):
    """With PENROSE_TRUST_DECLARED_ROUTING, a failed LLM route-fidelity check is ADVISORY:
    the operator-declared module is kept (and still faces every downstream gate) instead of
    being discarded to spec-gen. Off by default (previous test) -> fail-closed."""
    import penrose.config as config

    monkeypatch.setattr(config, "TRUST_DECLARED_ROUTING", True, raising=False)
    calls = []
    module = SimpleNamespace(__module_id__="declared", __file__="/does/not/exist")
    record = {"stages": {}}
    service = ReconstructionService(
        {},
        _deps(
            calls,
            registry_get=lambda cls: module,
            fidelity_check=True,
            assess_route_fidelity=lambda claim, code: {
                "verified": False, "note": "mismatch", "confidence": 0.9,
            },
        ),
    )

    result = _run(service, record=record, use_llm=True)

    assert result.module is module              # kept despite route-fidelity failure
    assert result.spec is None
    assert record["stages"]["P6_route_fidelity"]["trusted_override"] is True
    assert record["stages"]["P6_route_fidelity"]["reused"] is True
    assert record["stages"]["P6"] == {"module_id": "declared", "spec_generated": False}


def test_spec_kind_review_bounce_uses_held_path_not_engine_error():
    claim = _claim()
    claim.claim_kind = "relationship"
    routing = {
        "reason": "generated non-strategy spec has an inoperable strategy kill criterion",
        "claim_kind": "relationship",
        "claim_type": "descriptive_statistical",
        "expected_kind": "relationship",
    }

    def bounce(*args, **kwargs):
        raise SpecKindReviewRequired(routing)

    result = _run(
        ReconstructionService({}, _deps([], generate_spec=bounce)),
        claim=claim,
    )

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision == ("needs_kind_review", routing)
    assert result.spec is None
    assert result.generated_specs == ()


def test_relationship_incompatible_generated_spec_cannot_reach_strategy_executor():
    claim = _claim()
    claim.claim_kind = "relationship"
    routing = {
        "reason": "generated relationship spec has a strategy claim_type",
        "claim_kind": "relationship",
        "claim_type": "formulaic_signal",
        "expected_kind": "relationship",
    }
    executor_called = []
    service = ReconstructionService(
        {
            "formulaic_signal": DeterministicExecutor(
                lambda spec, routed_claim: executor_called.append(True),
                "deterministic_formulaic_signal",
            )
        },
        _deps(
            [],
            generate_spec=lambda claim, source, **kwargs: {
                "claim_type": "formulaic_signal",
                "_path": "spec.json",
            },
            spec_kind_routing=lambda claim, spec: routing,
        ),
    )

    result = _run(service, claim=claim)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision == ("needs_kind_review", routing)
    assert executor_called == []


def test_binding_review_and_missing_data_keep_exact_stage_payloads():
    review = {
        "kind": "cross_venue_funding_price_binding",
        "reason": "venue_uncertain",
        "detail": {"price_venue": "okx", "funding_venue": "binance"},
        "explanation": {"title": "Review venue binding"},
    }
    record = {"stages": {}}
    service = ReconstructionService(
        {}, _deps([], binding_review=lambda claim, spec, bundle: review)
    )
    result = _run(service, record=record)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0:2] == ("needs_review", "venue_uncertain")
    assert record["stages"]["P6_data_binding"] == {
        "blocked": True,
        "price_venue": "okx",
        "funding_venue": "binance",
    }
    assert record["stages"]["P6"]["note"] == (
        "cross_venue_funding_price_binding -> needs_review"
    )

    missing_record = {"stages": {}}
    missing = ReconstructionService(
        {}, _deps([], missing_spec_inputs=lambda spec, bundle: ["series_a", "series_b"])
    )
    result = _run(missing, record=missing_record)
    assert result.decision == ("needs_data", "data_unavailable: series_a, series_b")
    assert missing_record["stages"]["P6_data_availability"] == {
        "blocked": True,
        "inputs_requested": [],
        "missing_series": ["series_a", "series_b"],
        "spec_path": "spec.json",
    }


def test_request_new_routes_needs_data_before_binding_review():
    calls = []
    request = {
        "request_key": "request_new_1234",
        "requirement": {
            "role": "input_0",
            "domain": "equity",
            "entity": "SPY",
            "instrument": "ETF",
            "venue": "US",
            "field": "close",
            "unit_currency": "USD",
            "frequency": "daily",
            "adjustment_roll": "adjusted",
            "point_in_time": "as_of_close",
            "required_coverage": "declared sample",
        },
    }
    spec = {
        "claim_type": "novel",
        "_path": "request-spec.json",
        "data_binding_resolution": {
            "schema_version": 2,
            "prompt_version": "catalog-binding-v2",
            "resolver_method": "llm_catalog_constrained_single_shot",
            "catalog_snapshot_hash": "hash-1",
            "bindings": [{"outcome": "request_new", **request}],
        },
    }
    service = ReconstructionService(
        {},
        _deps(
            calls,
            generate_spec=lambda *args, **kwargs: spec,
            binding_review=lambda *args: (_ for _ in ()).throw(
                AssertionError("binding review must not run before request_new")
            ),
            missing_spec_inputs=lambda *args: (_ for _ in ()).throw(
                AssertionError("bundle lookup must not run for request_new")
            ),
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision == ("needs_data", "data_unavailable: request_new_1234")
    assert record["data_binding_requests"] == [request]
    assert record["stages"]["P6_data_availability"]["missing_series"] == [
        "request_new_1234"
    ]


def test_self_correction_preserves_attempt_trace_and_generated_specs():
    calls = []
    attempts = []

    def generate(claim, source, *, use_llm, prior_divergences):
        attempts.append(prior_divergences)
        return {
            "claim_type": "deterministic",
            "_path": f"spec-{len(attempts)}.json",
            "data_binding_resolution": {
                "schema_version": 2,
                "prompt_version": "catalog-binding-v2",
                "resolver_method": "llm_catalog_constrained_single_shot",
                "catalog_snapshot_hash": f"hash-{len(attempts)}",
                "bindings": [],
            },
        }

    fidelity_results = iter(
        [
            {"faithful": False, "confidence": 0.99, "divergences": ["wrong horizon"]},
            {"faithful": True, "confidence": 0.95, "divergences": []},
        ]
    )
    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {
            "deterministic": DeterministicExecutor(
                lambda spec, claim: module, "deterministic_regression"
            )
        },
        _deps(
            calls,
            fidelity_check=True,
            generate_spec=generate,
            assess_spec_fidelity=lambda claim, spec: next(fidelity_results),
        ),
    )
    record = {"stages": {}}
    run_log = {}

    result = _run(service, record=record, run_log=run_log, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert attempts == [None, ["wrong horizon"]]
    assert [spec["_path"] for spec in result.generated_specs] == [
        "spec-1.json",
        "spec-2.json",
    ]
    assert [row["blocked"] for row in record["stages"]["P6_pre_fidelity_attempts"]] == [
        True,
        False,
    ]
    assert len([entry for entry in calls if entry[0] == "rejected"]) == 1
    assert record["n_binding_resolutions"] == 2
    assert record["n_binding_reresolutions"] == 1
    assert record["stages"]["P6_binding_resolution_attempts"] == [
        {
            "attempt": 1,
            "re_resolution": False,
            "catalog_snapshot_hash": "hash-1",
            "resolver_method": "llm_catalog_constrained_single_shot",
            "schema_version": 2,
            "prompt_version": "catalog-binding-v2",
        },
        {
            "attempt": 2,
            "re_resolution": True,
            "catalog_snapshot_hash": "hash-2",
            "resolver_method": "llm_catalog_constrained_single_shot",
            "schema_version": 2,
            "prompt_version": "catalog-binding-v2",
        },
    ]
    assert record["stages"]["P6"]["note"] == (
        "deterministic predictive-regression executor; backtesting"
    )


def _spec_chain():
    return (
        {
            "provider": "openai_compat",
            "model": "proposal-model",
            "reasoning_effort": "",
            "max_attempts": 2,
        },
        {
            "provider": "openai_compat",
            "model": "escalated-model",
            "reasoning_effort": "high",
            "max_attempts": 2,
        },
    )


def test_generic_binding_rejection_terminates_without_backend_escalation():
    calls = []
    gate_specs = []
    binding_error = "LLM spec has unbound data role(s): input_0"

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        backend_index = kwargs["backend"]["backend_index"]
        if backend_index == 1:
            raise SpecModelRejected(
                binding_error,
                failure_code="binding_invalid",
                attempt_audit={
                    "model": "proposal-actual",
                    "prompt_sha256": "prompt-1",
                    "response_sha256": "response-1",
                    "catalog_snapshot_hash": "snapshot",
                    "prompt_version": "prompt-v1",
                    "binding_schema_version": 4,
                },
            )
        assert kwargs["model_fix_feedback"] == binding_error
        return {
            "claim_type": "deterministic",
            "_path": "accepted.json",
            "data_binding_resolution": {
                "schema_version": 4,
                "prompt_version": "prompt-v1",
                "resolver_method": "deterministic_identity_v1",
                "catalog_snapshot_hash": "snapshot",
                "bindings": [],
            },
        }

    def binding_review(claim, spec, bundle):
        gate_specs.append(spec)
        return None

    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {
            "deterministic": DeterministicExecutor(
                lambda spec, claim: module, "deterministic_regression"
            )
        },
        _deps(
            [],
            fidelity_check=True,
            spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
            binding_review=binding_review,
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert [call["backend"]["backend_index"] for call in calls] == [1]
    assert gate_specs == []
    stage = record["stages"]["P6_spec_generation"]
    assert stage["selected_backend"] is None
    assert stage["attempt_count"] == 1
    rows = record["stages"]["P6_spec_generation_attempts"]
    assert [row["outcome"] for row in rows] == ["binding_invalid"]
    assert rows[0]["failure_code"] == "binding_invalid"


def test_declared_series_coverage_gets_one_same_model_correction():
    calls = []
    mismatch = "declared_series_coverage_mismatch: 1 distinct input identities for 2 required"

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise SpecModelRejected(
                mismatch,
                failure_code="declared_series_coverage_mismatch",
            )
        assert kwargs["backend"]["backend_index"] == 1
        assert kwargs["model_fix_feedback"] == mismatch
        assert kwargs["generation_attempt"] == 2
        assert kwargs["generation_trigger_failure_code"] == "declared_series_coverage_mismatch"
        return {"claim_type": "deterministic", "_path": "accepted.json"}

    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda spec, claim: module, "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1]
    assert record["stages"]["P6_spec_generation"]["attempt_count"] == 2


def test_persistent_declared_series_coverage_failure_never_crosses_backends():
    calls = []
    mismatch = "declared_series_coverage_mismatch: required BTC input is missing"

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if kwargs["backend"]["backend_index"] == 2:
            raise AssertionError("structural failure crossed to a different backend")
        raise SpecModelRejected(
            mismatch, failure_code="declared_series_coverage_mismatch",
        )

    service = ReconstructionService(
        {},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1]
    assert record["stages"]["P6_spec_generation"]["attempt_count"] == 2


def test_ratio_trend_declared_series_anchored_binding_omission_repair_accepts():
    calls = []
    contract = {
        "inputs": ["eth_close", "btc_close"],
        "executable_roles": [],
        "missing_roles": ["input_0", "input_1"],
    }

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise SpecModelRejected(
                "LLM spec lacks required data_bindings list",
                failure_code="data_bindings_incomplete",
                binding_repair_contract=contract,
            )
        assert kwargs["backend"]["backend_index"] == 1
        assert kwargs["binding_repair_contract"] == contract
        feedback = kwargs["model_fix_feedback"]
        assert "inputs [eth_close, btc_close]" in feedback
        assert "input_0, input_1" in feedback
        assert "catalog_key" not in feedback
        assert "declared_series" not in feedback
        return {
            "claim_type": "deterministic",
            "_path": "accepted.json",
            "inputs": ["eth_close", "btc_close"],
            "data_binding_resolution": {
                "declared_series_coverage": {
                    "status": "covered",
                    "required_declared_keys": ["eth_close", "btc_close"],
                    "resolved_input_keys": ["eth_close", "btc_close"],
                    "distinct_input_identities": [
                        "catalog:eth_close", "catalog:btc_close",
                    ],
                },
            },
        }

    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda spec, claim: module, "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )

    claim = _claim()
    claim.data_provenance = {"declared_series": [
        {"identifier": "eth_close", "required": True},
        {"identifier": "btc_close", "required": True},
    ]}
    result = _run(service, claim=claim, record={"stages": {}}, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1]


def test_adx_same_entity_multifield_binding_omission_repair_accepts():
    calls = []
    inputs = ["btc_perp_close", "btc_perp_high", "btc_perp_low"]
    contract = {
        "inputs": inputs,
        "executable_roles": [],
        "missing_roles": ["input_0", "input_1", "input_2"],
    }

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise SpecModelRejected(
                "LLM spec lacks required data_bindings list",
                failure_code="data_bindings_incomplete",
                binding_repair_contract=contract,
            )
        return {
            "claim_type": "deterministic",
            "_path": "adx-accepted.json",
            "inputs": inputs,
            "data_binding_resolution": {
                # This status must remain unchanged: unmarked same-entity
                # declarations are intentionally ambiguous for coverage.
                "declared_series_coverage": {
                    "status": "not_applicable",
                    "required_declared_keys": inputs,
                    "resolved_input_keys": inputs,
                },
                "bindings": [
                    {"role": f"input_{index}", "declared_identifier": key,
                     "catalog_key": key}
                    for index, key in enumerate(inputs)
                ],
            },
        }

    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda spec, claim: module, "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )

    claim = _claim()
    claim.data_provenance = {"declared_series": [
        {"identifier": key} for key in inputs
    ]}
    result = _run(service, claim=claim, record={"stages": {}}, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1]


@pytest.mark.parametrize(
    ("inputs", "required_keys", "resolved_keys"),
    [
        pytest.param(
            ["eth_close", "btc_close"], [], ["eth_close", "btc_close"],
            id="no_declared_series",
        ),
        pytest.param(
            ["eth_close", "btc_close"],
            ["eth_close", "btc_close"], ["btc_open", "eth_close"],
            id="glm_dimension_drift",
        ),
        pytest.param(
            ["btc_close", "btc_high", "btc_low"],
            ["btc_close", "btc_high", "btc_low"], ["btc_close", "btc_high"],
            id="incomplete_multifield_repair",
        ),
    ],
)
def test_unanchored_binding_omission_repair_cannot_become_runnable(
        inputs, required_keys, resolved_keys):
    calls = []
    contract = {
        "inputs": inputs,
        "executable_roles": [],
        "missing_roles": [f"input_{index}" for index in range(len(inputs))],
    }

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise SpecModelRejected(
                "LLM spec lacks required data_bindings list",
                failure_code="data_bindings_incomplete",
                binding_repair_contract=contract,
            )
        return {
            "claim_type": "deterministic",
            "_path": "unanchored.json",
            "inputs": inputs,
            "data_binding_resolution": {
                "declared_series_coverage": {
                    "status": "not_applicable" if len(required_keys) < 2 else "covered",
                    "required_declared_keys": required_keys,
                    "resolved_input_keys": resolved_keys,
                },
                "bindings": [
                    {"role": f"input_{index}", "declared_identifier": key,
                     "catalog_key": resolved_keys[index]
                     if index < len(resolved_keys) else None}
                    for index, key in enumerate(inputs)
                ],
            },
        }

    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("unanchored repair was accepted")
            ), "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )

    claim = _claim()
    if required_keys:
        claim.data_provenance = {
            "declared_series": [{"identifier": key} for key in required_keys]
        }
    result = _run(service, claim=claim, record={"stages": {}}, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1]


def test_first_attempt_without_declared_series_remains_runnable():
    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda spec, claim: module, "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=lambda claim, source, **kwargs: {
                "claim_type": "deterministic",
                "_path": "first-attempt.json",
                "inputs": ["eth_close", "btc_close"],
                "data_binding_resolution": {
                    "declared_series_coverage": {
                        "status": "not_applicable",
                        "required_declared_keys": [],
                    },
                },
            },
        ),
    )

    result = _run(service, record={"stages": {}}, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST


def test_persistent_binding_omission_escalates_once_then_needs_review():
    calls = []
    contract = {
        "inputs": ["eth_close", "btc_close"],
        "executable_roles": [],
        "missing_roles": ["input_0", "input_1"],
    }

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        raise SpecModelRejected(
            "LLM spec lacks required data_bindings list",
            failure_code="data_bindings_incomplete",
            binding_repair_contract=contract,
        )

    service = ReconstructionService(
        {},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1, 2]
    assert record["stages"]["P6_spec_generation"]["attempt_count"] == 3


def test_binding_omission_repair_cannot_drop_an_input_to_become_runnable():
    calls = []
    contract = {
        "inputs": ["eth_close", "btc_close"],
        "executable_roles": [],
        "missing_roles": ["input_0", "input_1"],
    }

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise SpecModelRejected(
                "LLM spec lacks required data_bindings list",
                failure_code="data_bindings_incomplete",
                binding_repair_contract=contract,
            )
        return {"claim_type": "deterministic", "_path": "dropped.json",
                "inputs": ["eth_close"]}

    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("input-dropping repair was accepted")
            ), "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )

    result = _run(service, record={"stages": {}}, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert [call["backend"]["backend_index"] for call in calls] == [1, 1, 2]


def test_non_structural_model_rejection_can_escalate_backends():
    calls = []

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        if kwargs["backend"]["backend_index"] == 1:
            raise SpecModelRejected("malformed response", failure_code="non_object_json")
        return {"claim_type": "deterministic", "_path": "accepted.json"}

    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {"deterministic": DeterministicExecutor(
            lambda spec, claim: module, "deterministic_regression"
        )},
        _deps(
            [], fidelity_check=True, spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )

    result = _run(service, record={"stages": {}}, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert [call["backend"]["backend_index"] for call in calls] == [1, 2]


def test_all_spec_generator_provider_failures_exhaust_to_needs_review():
    """Unavailable providers arrive here as caught model_response_error rejections."""
    calls = []

    def generate(claim, source, **kwargs):
        calls.append(dict(kwargs))
        raise SpecModelRejected(
            "provider unavailable",
            failure_code="model_response_error",
        )

    record = {"stages": {}}
    service = ReconstructionService(
        {},
        _deps(
            [],
            fidelity_check=True,
            spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
        ),
    )

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == "needs_review"
    assert result.decision[1].startswith(
        "all configured module spec generators failed: provider unavailable"
    )
    assert [call["backend"]["backend_index"] for call in calls] == [1, 2, 2]
    stage = record["stages"]["P6_spec_generation"]
    assert stage["attempt_count"] == 3
    assert stage["selected_backend"] is None


def test_fidelity_exhaustion_escalates_and_carries_divergences():
    calls = []
    divergence = ["wrong horizon"]
    fidelity_results = iter([
        {"faithful": False, "confidence": 0.99, "divergences": divergence},
        {"faithful": False, "confidence": 0.99, "divergences": divergence},
        {"faithful": True, "confidence": 0.99, "divergences": []},
    ])

    def generate(claim, source, **kwargs):
        calls.append({
            "backend_index": kwargs["backend"]["backend_index"],
            "prior_divergences": kwargs["prior_divergences"],
        })
        return {"claim_type": "deterministic", "_path": "spec.json"}

    module = SimpleNamespace(__module_id__="deterministic-module")
    service = ReconstructionService(
        {
            "deterministic": DeterministicExecutor(
                lambda spec, claim: module, "deterministic_regression"
            )
        },
        _deps(
            [],
            fidelity_check=True,
            spec_backends=_spec_chain(),
            catalog_snapshot=lambda: {"hash": "snapshot", "entries": []},
            generate_spec=generate,
            assess_spec_fidelity=lambda claim, spec: next(fidelity_results),
        ),
    )
    record = {"stages": {}}

    result = _run(service, record=record, use_llm=True)

    assert result.control is ReconstructionControl.READY_FOR_BACKTEST
    assert calls == [
        {"backend_index": 1, "prior_divergences": None},
        {"backend_index": 1, "prior_divergences": divergence},
        {"backend_index": 2, "prior_divergences": divergence},
    ]
    rows = record["stages"]["P6_spec_generation_attempts"]
    assert [row["outcome"] for row in rows] == [
        "fidelity_rejected",
        "fidelity_rejected",
        "escalated",
        "accepted",
    ]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("kind_review", "needs_kind_review"),
        ("engine_error", "engine_error"),
        ("binding_review", "needs_review"),
        ("needs_data", "needs_data"),
    ],
)
def test_post_proposal_terminals_never_advance_spec_backend(case, expected):
    calls = []

    def generate(claim, source, **kwargs):
        calls.append(kwargs["backend"]["backend_index"])
        if case == "engine_error":
            raise RuntimeError("engine failed")
        return {"claim_type": "novel", "_path": "spec.json"}

    overrides = {
        "spec_backends": _spec_chain(),
        "catalog_snapshot": lambda: {"hash": "snapshot", "entries": []},
        "generate_spec": generate,
    }
    if case == "kind_review":
        overrides["spec_kind_routing"] = lambda claim, spec: {"reason": "wrong kind"}
    elif case == "binding_review":
        overrides["binding_review"] = lambda claim, spec, bundle: {
            "kind": "identity",
            "reason": "review binding",
        }
    elif case == "needs_data":
        overrides["missing_spec_inputs"] = lambda spec, bundle: ["missing"]

    result = _run(
        ReconstructionService({}, _deps([], **overrides)),
        use_llm=True,
    )

    assert result.control is ReconstructionControl.TERMINAL
    assert result.decision[0] == expected
    assert calls == [1]


def test_auto_impl_success_registers_and_pending_write_remains_in_service_scope():
    calls = []
    module = SimpleNamespace(__module_id__="generated")
    registered = []
    service = ReconstructionService(
        {},
        _deps(
            calls,
            auto_implement_modules=True,
            docker_available=lambda: True,
            ensure_docker_image=lambda: True,
            auto_implement=lambda *args, **kwargs: {
                "ok": True,
                "module": module,
                "module_id": "generated",
                "validation": {"sandbox": True},
            },
        ),
    )
    record = {"stages": {}}
    result = _run(service, record=record, register=lambda: registered.append(True))

    assert result.module is module and registered == [True]
    assert record["stages"]["P6"]["auto_implemented"] is True
    assert record["stages"]["P6"]["note"] == (
        "spec auto-implemented + validated on the live bundle; backtesting"
    )

    pending_calls = []
    pending_record = {"stages": {}}
    pending = ReconstructionService({}, _deps(pending_calls))
    result = _run(pending, record=pending_record)
    append = next(entry for entry in pending_calls if entry[0] == "append")
    assert append[1] == "review.jsonl"
    assert append[2] == {
        "type": "module_spec",
        "queued_at": "fixed-time",
        "status": "pending",
        "proposal_id": "claim-1-spec",
        "name": "short claim",
        "claim_id": "claim-1",
        "strategy_class": "novel",
        "spec_path": "spec.json",
        "statement": "A falsifiable claim",
        "meaning": "declared mechanism",
    }
    assert result.decision == (
        "skip",
        "module_unavailable",
        "spec generated; auto-impl declined (auto-impl disabled); awaiting operator",
    )


def test_no_progress_and_result_invariants():
    audit = {"attempts_tried": 2}
    record = {"stages": {}}
    service = ReconstructionService(
        {},
        _deps(
            [],
            auto_implement_modules=True,
            docker_available=lambda: True,
            ensure_docker_image=lambda: True,
            auto_implement=lambda *args, **kwargs: {
                "ok": False,
                "needs_review": True,
                "reason": "no progress",
                "no_progress": audit,
            },
        ),
    )
    result = _run(service, record=record)
    assert result.decision[0:2] == ("needs_review", "no progress")
    assert record["stages"]["P6_auto_impl_no_progress"] is audit
    assert record["stages"]["P6"]["note"] == (
        "ModuleSpec generated; auto-impl no-progress guard -> needs_review"
    )

    with pytest.raises(ValueError, match="requires a module"):
        ReconstructionResult(ReconstructionControl.READY_FOR_BACKTEST)
    with pytest.raises(ValueError, match="requires a decision"):
        ReconstructionResult(ReconstructionControl.TERMINAL)


def test_exhausted_auto_impl_telemetry_reaches_stage_and_review_queue():
    calls = []
    telemetry = {
        "model": "unit-model",
        "provider": "codex",
        "reasoning_effort": "high",
        "attempts": 3,
        "note": "validation",
    }
    record = {"stages": {}}
    service = ReconstructionService(
        {},
        _deps(
            calls,
            auto_implement_modules=True,
            docker_available=lambda: True,
            ensure_docker_image=lambda: True,
            auto_implement=lambda *args, **kwargs: {
                "ok": False,
                "reason": "validation failed after 3 attempts",
                "auto_impl": telemetry,
            },
        ),
    )

    _run(service, record=record)

    assert record["stages"]["P6"]["auto_impl"] == telemetry
    queued = next(entry[2] for entry in calls if entry[0] == "append")
    assert queued["auto_impl"] == telemetry
