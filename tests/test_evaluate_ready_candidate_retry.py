"""OHLC fix-C slice 5: the local one-retry loop in ``_evaluate_ready_candidate``.

These drive the loop directly with fake P7/reconstruction services so the
control-flow guards that funnel into a single terminal ``needs_review`` are
exercised without a full run. The RETRY branches all return before the verdict
service fires, so a stub verdict/committer is enough.

Covered (OHLC fix-C retry, slice 5, §2-§4):
  * one-retry bound: a second RETRY signal is always terminal;
  * the no-retry-if-P7/P8-staged guard;
  * a failed reconstruction becomes exactly one needs_review;
  * the cohort-integrity guard restores + refuses if the retry changed the
    search denominator (Fable's flagged biggest risk);
  * a non-retry decision passes straight through untouched.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from penrose.commons import sha256_json
from penrose.pipeline.run import _ReadyCandidateResult, _evaluate_ready_candidate
from penrose.pipeline.run_services.backtest import (
    SPEC_RECONCILIATION_PROMPT,
    SPEC_RECONCILIATION_SCHEMA_VERSION,
    BacktestControl,
    BacktestResult,
    SpecReconciliationRequest,
    _retry_id_inputs,
    _text_sha256,
)
from penrose.pipeline.run_services.reconstruction import (
    FeedbackReconstructionControl,
    FeedbackReconstructionResult,
)


def _valid_request() -> SpecReconciliationRequest:
    """A schema-valid, deterministically-keyed reconciliation request."""
    evidence = {"undeclared_series": ["equity_spy_high"]}
    evidence_sha = sha256_json(evidence)
    feedback = SPEC_RECONCILIATION_PROMPT
    feedback_sha = _text_sha256(feedback)
    claim_sha, parent_spec_sha, parent_module_sha, catalog_sha = (
        "a" * 64, "b" * 64, "c" * 64, "d" * 64,
    )
    retry_id = sha256_json(_retry_id_inputs(
        schema_version=SPEC_RECONCILIATION_SCHEMA_VERSION,
        ordinal=1,
        claim_sha256=claim_sha,
        parent_spec_sha256=parent_spec_sha,
        parent_module_sha256=parent_module_sha,
        catalog_snapshot_sha256=catalog_sha,
        evidence_sha256=evidence_sha,
        feedback_sha256=feedback_sha,
    ))
    return SpecReconciliationRequest(
        schema_version=SPEC_RECONCILIATION_SCHEMA_VERSION,
        claim_sha256=claim_sha,
        parent_spec_sha256=parent_spec_sha,
        parent_module_sha256=parent_module_sha,
        catalog_snapshot_sha256=catalog_sha,
        evidence=evidence,
        evidence_sha256=evidence_sha,
        feedback_text=feedback,
        feedback_sha256=feedback_sha,
        retry_id=retry_id,
    )


def _retry_result() -> BacktestResult:
    return BacktestResult(
        BacktestControl.RETRY_RECONSTRUCTION,
        provenance={}, synthetic=False,
        reconciliation_request=_valid_request(),
    )


def _terminal_result(decision) -> BacktestResult:
    return BacktestResult(
        BacktestControl.TERMINAL, decision=decision,
        provenance={}, synthetic=False,
    )


class _FakeBacktest:
    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    def execute(self, **kw):
        self.calls.append(kw)
        assert self._results, "backtest_service.execute called too many times"
        return self._results.pop(0)


class _FakeBacktestPassingRecheck(_FakeBacktest):
    def execute(self, **kw):
        result = super().execute(**kw)
        if len(self.calls) == 2:
            access = {
                "runner_observed": [{
                    "requested_name": "equity_spy",
                    "resolved_key": "equity_spy",
                }],
                "declared_resolved": ["equity_spy"],
                "honesty_subset": True,
            }
            kw["record"]["stages"]["P7_series_access"] = access
            sidecar = kw["record"]["stages"]["P7_spec_reconciliation"]
            sidecar["outcome"] = "passed"
            sidecar["retry_p7_access"] = access
            sidecar.pop("refusal_reason", None)
        return result


class _FakeReconstruction:
    def __init__(self, result, *, tamper=None):
        self._result = result
        self._tamper = tamper
        self.calls = 0

    def frozen_catalog_snapshot(self):
        return {}

    def reconstruct_from_feedback_once(self, *, claim, **kw):
        self.calls += 1
        if self._tamper is not None:
            claim.search_cohort_id, claim.search_denominator = self._tamper
        return self._result


def _ready_reconstruction():
    return FeedbackReconstructionResult(
        FeedbackReconstructionControl.READY,
        module=SimpleNamespace(__module_id__="child-mod"),
        spec={"claim_type": "formulaic_signal", "_child": True},
        child_artifacts={
            "revision": 2,
            "spec_path": "/specs/child.yaml",
            "spec_sha256": "e" * 64,
            "module_path": "/modules/child.py",
            "module_sha256": "f" * 64,
        },
    )


def _failed_reconstruction(reason="spec refused"):
    return FeedbackReconstructionResult(
        FeedbackReconstructionControl.FAILED, reason=reason,
    )


def _claim(cohort="cohort-1", denom=8):
    return SimpleNamespace(
        claim_id="src-c1",
        statement="signal predicts return",
        search_cohort_id=cohort,
        search_denominator=denom,
        applicable_strategy_class="",
    )


def _ready(claim, rec, *, spec=None, module=None):
    return {
        "claim": claim,
        "module": module or SimpleNamespace(__module_id__="parent-mod"),
        "rec": rec,
        "claim_i": 0,
        "spec": spec or {"claim_type": "formulaic_signal", "_path": "/x.yaml"},
    }


def _drive(ready, backtest_service, reconstruction, decisions, run_log):
    verdict_stub = SimpleNamespace(evaluate=lambda **kw: pytest.fail(
        "verdict_service must not fire on a RETRY-terminating branch"))
    return _evaluate_ready_candidate(
        ready,
        reconstruction=reconstruction,
        backtest_service=backtest_service,
        verdict_service=verdict_stub,
        artifact_committer=SimpleNamespace(),
        bundle=SimpleNamespace(),
        run_log=run_log,
        append_decision=decisions.append,
        provenance={},
        synthetic=False,
        source=SimpleNamespace(source_id="src"),
        reader=SimpleNamespace(),
        cost_frac=0.0,
        use_llm=False,
        title="Paper",
        claim_n=1,
        source_id="src",
        claim_started=0.0,
        auto_fetch_attempted=set(),
    )


def _fresh_run_log():
    return {"claims": []}


def test_second_retry_signal_is_terminal_needs_review():
    """A retry that itself re-reads a sibling exhausts the one-retry budget."""
    claim = _claim()
    rec = {"stages": {}}
    backtest = _FakeBacktest([_retry_result(), _retry_result()])
    reconstruction = _FakeReconstruction(_ready_reconstruction())
    decisions: list = []

    result = _drive(_ready(claim, rec), backtest, reconstruction, decisions,
                    _fresh_run_log())

    assert isinstance(result, _ReadyCandidateResult)
    assert len(backtest.calls) == 2
    assert backtest.calls[0]["retry_allowed"] is True
    assert backtest.calls[1]["retry_allowed"] is False
    assert reconstruction.calls == 1
    assert len(decisions) == 1
    assert decisions[0].verdict == "needs_review"
    assert "retry exhausted" in decisions[0].rationale


def test_retry_refused_when_a_p7_or_p8_stage_already_exists():
    """The staged guard blocks a retry after any scientific side effect."""
    claim = _claim()
    rec = {"stages": {"P7": {"done": True}}}
    backtest = _FakeBacktest([_retry_result()])
    reconstruction = _FakeReconstruction(_ready_reconstruction())
    decisions: list = []

    result = _drive(_ready(claim, rec), backtest, reconstruction, decisions,
                    _fresh_run_log())

    assert isinstance(result, _ReadyCandidateResult)
    assert len(backtest.calls) == 1
    assert reconstruction.calls == 0
    assert len(decisions) == 1
    assert decisions[0].verdict == "needs_review"
    assert "already existed" in decisions[0].rationale


def test_failed_reconstruction_becomes_one_needs_review():
    claim = _claim()
    rec = {"stages": {}}
    backtest = _FakeBacktest([_retry_result()])
    reconstruction = _FakeReconstruction(_failed_reconstruction("degraded stub"))
    decisions: list = []

    result = _drive(_ready(claim, rec), backtest, reconstruction, decisions,
                    _fresh_run_log())

    assert isinstance(result, _ReadyCandidateResult)
    assert len(backtest.calls) == 1
    assert reconstruction.calls == 1
    assert len(decisions) == 1
    assert decisions[0].verdict == "needs_review"
    assert "reconciliation failed" in decisions[0].rationale
    assert "degraded stub" in decisions[0].rationale


def test_cohort_denominator_tamper_is_restored_and_refused():
    """Fable's biggest risk: the retry must never weaken the DSR denominator."""
    claim = _claim(cohort="cohort-1", denom=8)
    rec = {"stages": {}}
    backtest = _FakeBacktest([_retry_result()])
    # The reconstruction (buggily) mutates the claim's cohort identity.
    reconstruction = _FakeReconstruction(
        _ready_reconstruction(), tamper=("cohort-EVIL", 3))
    decisions: list = []

    result = _drive(_ready(claim, rec), backtest, reconstruction, decisions,
                    _fresh_run_log())

    assert isinstance(result, _ReadyCandidateResult)
    # The guard restores the ORIGINAL family-size denominator + cohort id.
    assert claim.search_cohort_id == "cohort-1"
    assert claim.search_denominator == 8
    assert len(decisions) == 1
    assert decisions[0].verdict == "needs_review"
    assert "search cohort identity changed" in decisions[0].rationale


def test_successful_retry_rebinds_child_module_and_preserves_denominator():
    """A successful reconstruct re-runs P7 on the CHILD module/spec (not the rejected
    parent) with retry_allowed=False, and never touches the family denominator."""
    claim = _claim(cohort="cohort-1", denom=8)
    rec = {"stages": {}}
    parent_module = SimpleNamespace(__module_id__="parent-mod")
    child_module = SimpleNamespace(__module_id__="child-mod")
    child_spec = {"claim_type": "formulaic_signal", "_child": True}
    sentinel = SimpleNamespace(verdict="kill", claim_id="src-c1")
    backtest = _FakeBacktest([_retry_result(), _terminal_result(sentinel)])
    reconstruction = _FakeReconstruction(FeedbackReconstructionResult(
        FeedbackReconstructionControl.READY,
        module=child_module, spec=child_spec,
    ))
    decisions: list = []

    result = _drive(
        _ready(claim, rec, module=parent_module), backtest, reconstruction,
        decisions, _fresh_run_log())

    assert isinstance(result, _ReadyCandidateResult)
    assert reconstruction.calls == 1
    assert len(backtest.calls) == 2
    # First P7 ran the parent (retry allowed); the retry ran the CHILD (retry closed).
    assert backtest.calls[0]["module"] is parent_module
    assert backtest.calls[0]["retry_allowed"] is True
    assert backtest.calls[1]["module"] is child_module
    assert backtest.calls[1]["spec"] is child_spec
    assert backtest.calls[1]["retry_allowed"] is False
    # Exactly one decision, from the child path; the DSR denominator is untouched.
    assert decisions == [sentinel]
    assert claim.search_cohort_id == "cohort-1"
    assert claim.search_denominator == 8


def test_successful_retry_persists_full_passed_sidecar():
    claim = _claim()
    rec = {
        "inputs_requested": ["equity_spy"],
        "stages": {"P6": {"module_id": "parent-mod"}},
    }
    sentinel = SimpleNamespace(verdict="kill", claim_id="src-c1")
    decisions: list = []

    _drive(
        _ready(claim, rec),
        _FakeBacktestPassingRecheck([
            _retry_result(),
            _terminal_result(sentinel),
        ]),
        _FakeReconstruction(_ready_reconstruction()),
        decisions,
        _fresh_run_log(),
    )

    sidecar = rec["stages"]["P7_spec_reconciliation"]
    assert sidecar["outcome"] == "passed"
    assert sidecar["child"] == {
        "revision": 2,
        "spec_path": "/specs/child.yaml",
        "spec_sha256": "e" * 64,
        "module_path": "/modules/child.py",
        "module_sha256": "f" * 64,
    }
    assert sidecar["retry_p7_access"]["honesty_subset"] is True
    assert "refusal_reason" not in sidecar
    assert rec["stages"]["P6_parent_pre_reconciliation"] == {
        "module_id": "parent-mod",
    }
    assert rec["inputs_requested_parent_pre_reconciliation"] == ["equity_spy"]
    assert decisions == [sentinel]


def test_non_retry_terminal_decision_passes_through_untouched():
    """No sibling read -> the loop is a straight passthrough (byte-identical path)."""
    claim = _claim()
    rec = {"stages": {}}
    sentinel = SimpleNamespace(verdict="kill", claim_id="src-c1")
    backtest = _FakeBacktest([_terminal_result(sentinel)])
    reconstruction = _FakeReconstruction(_ready_reconstruction())
    decisions: list = []

    result = _drive(_ready(claim, rec), backtest, reconstruction, decisions,
                    _fresh_run_log())

    assert isinstance(result, _ReadyCandidateResult)
    assert len(backtest.calls) == 1
    assert backtest.calls[0]["retry_allowed"] is True
    assert reconstruction.calls == 0
    assert decisions == [sentinel]


@pytest.mark.parametrize(
    ("failure_outcome", "reason"),
    [
        ("spec_refused", "spec generator returned a degraded stub"),
        ("build_failed", "fresh module build failed"),
    ],
)
def test_failed_retry_persists_full_sidecar_and_attaches_it_to_single_review(
    failure_outcome, reason,
):
    claim = _claim()
    rec = {
        "inputs_requested": ["equity_spy"],
        "stages": {"P6": {"module_id": "parent-mod", "spec_generated": True}},
    }
    failed = FeedbackReconstructionResult(
        FeedbackReconstructionControl.FAILED,
        reason=reason,
        failure_outcome=failure_outcome,
        spec={"_path": "/specs/child.yaml"},
        child_artifacts={
            "revision": 2,
            "spec_path": "/specs/child.yaml",
            "spec_sha256": "e" * 64,
            "module_path": None,
            "module_sha256": None,
        },
    )
    decisions: list = []

    _drive(
        _ready(claim, rec),
        _FakeBacktest([_retry_result()]),
        _FakeReconstruction(failed),
        decisions,
        _fresh_run_log(),
    )

    sidecar = rec["stages"]["P7_spec_reconciliation"]
    assert sidecar == decisions[0].metrics["P7_spec_reconciliation"]
    assert sidecar["outcome"] == failure_outcome
    assert sidecar["retry_id"] == _valid_request().retry_id
    assert sidecar["ordinal"] == sidecar["max"] == 1
    assert sidecar["trigger"] == "undeclared_ohlcv_sibling_read"
    assert sidecar["frozen_claim_sha256"] == "a" * 64
    assert sidecar["catalog_snapshot_sha256"] == "d" * 64
    assert sidecar["parent"] == {
        "spec_path": "/x.yaml",
        "spec_sha256": "b" * 64,
        "module_path": "",
        "module_sha256": "c" * 64,
    }
    assert sidecar["evidence"] == {"undeclared_series": ["equity_spy_high"]}
    assert sidecar["evidence_sha256"] == _valid_request().evidence_sha256
    assert sidecar["feedback"]["text"] == SPEC_RECONCILIATION_PROMPT
    assert sidecar["feedback"]["sha256"] == _valid_request().feedback_sha256
    assert sidecar["child"]["spec_sha256"] == "e" * 64
    assert sidecar["child"]["module_sha256"] is None
    assert sidecar["retry_p7_access"] is None
    assert sidecar["refusal_reason"] == reason
    assert len(decisions) == 1 and decisions[0].verdict == "needs_review"

    # The child validation may replace both live fields, but the accepted parent
    # reconstruction remains recoverable byte-for-byte.
    assert rec["stages"]["P6_parent_pre_reconciliation"] == {
        "module_id": "parent-mod",
        "spec_generated": True,
    }
    assert rec["inputs_requested_parent_pre_reconciliation"] == ["equity_spy"]


def test_retry_access_failure_persists_sidecar_on_the_single_review():
    claim = _claim()
    rec = {"stages": {"P6": {"module_id": "parent-mod"}}}
    decisions: list = []

    _drive(
        _ready(claim, rec),
        _FakeBacktest([_retry_result(), _retry_result()]),
        _FakeReconstruction(_ready_reconstruction()),
        decisions,
        _fresh_run_log(),
    )

    sidecar = rec["stages"]["P7_spec_reconciliation"]
    assert sidecar["outcome"] == "retry_access_failed"
    assert sidecar["refusal_reason"] == "P7 reconciliation retry exhausted"
    assert sidecar == decisions[0].metrics["P7_spec_reconciliation"]
    assert len(decisions) == 1 and decisions[0].verdict == "needs_review"


def test_sidecar_rebuild_is_byte_identical_from_frozen_retry_artifacts():
    from penrose.pipeline.run_services.reconstruction import (
        build_spec_reconciliation_sidecar,
    )

    request = _valid_request()
    result = _ready_reconstruction()
    kwargs = {
        "request": request,
        "parent_spec": {"_path": "/x.yaml"},
        "parent_module": SimpleNamespace(__file__="/modules/parent.py"),
        "result": result,
    }
    first = build_spec_reconciliation_sidecar(**kwargs)
    second = build_spec_reconciliation_sidecar(**kwargs)
    frozen = lambda value: json.dumps(  # noqa: E731 - compact byte assertion
        value, sort_keys=True, separators=(",", ":")
    ).encode()

    assert frozen(first) == frozen(second)
    assert first["child"]["spec_sha256"] == "e" * 64
    assert first["child"]["module_sha256"] == "f" * 64
