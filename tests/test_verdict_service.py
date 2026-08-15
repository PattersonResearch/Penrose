from __future__ import annotations

from types import SimpleNamespace

import pytest

from penrose.pipeline.run_services import (
    VerdictControl,
    VerdictDeps,
    VerdictResult,
    VerdictService,
)


def _decision(verdict="watch", rationale="base", metrics=None):
    return SimpleNamespace(
        verdict=verdict,
        kill_reason=None,
        rationale=rationale,
        metrics=dict(metrics or {}),
    )


class _Lock:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        self.calls.append("lock-enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.calls.append("lock-exit")


class _Bundle:
    def __init__(self, accessed=True):
        self.accessed = accessed

    def accessed_synthetic(self):
        return self.accessed


def _deps(calls, **overrides):
    def p8(claim, backtest, holdout, synthetic, *, module=None, trace=None):
        calls.append(("p8", dict(holdout), synthetic))
        return _decision(metrics={"fidelity_provenance": "base"})

    defaults = dict(
        p8_verdict=p8,
        attach_parameter_fragility=lambda *args: calls.append("fragility") or False,
        attach_frozen_portfolio_battery=lambda *args: calls.append("battery") or False,
        holdout_lock=_Lock(calls),
        consult_holdout=lambda claim, bt, mres, dec, syn, module=None: calls.append("holdout")
        or (dec, {"status": "consulted"}),
        corpus_isolation=lambda claim, reader: calls.append("corpus-isolation")
        or {"nearest": None},
        progress=lambda *args, **kwargs: calls.append(("progress", args, kwargs)),
        short_name=lambda claim: "short claim",
        timed_stage_call=lambda record, stage, fn, *args: calls.append(
            ("timed", stage)
        )
        or fn(*args),
        assess_fidelity=lambda claim, code, spec: {
            "checked": True,
            "verified": True,
            "faithful": True,
            "confidence": 1.0,
            "independent_verifier": True,
        },
        proxy_provisional=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-proxy test attempted a proxy relabel")
        ),
        fidelity_check=False,
        fidelity_kill_confidence=0.9,
    )
    defaults.update(overrides)
    return VerdictDeps(**defaults)


def _evaluate(service, **overrides):
    values = dict(
        claim=SimpleNamespace(claim_id="claim-1"),
        backtest={},
        module_result={"ok": True},
        module=SimpleNamespace(),
        bundle=_Bundle(),
        spec={"claim_type": "formulaic_signal"},
        record={"stages": {}},
        run_log={},
        reader=object(),
        cost_frac=0.001,
        bundle_synthetic=False,
        is_auto=False,
        use_llm=False,
        paper_title="Paper title",
        claim_i=2,
        claim_n=4,
    )
    values.update(overrides)
    return service.evaluate(**values)


def test_provisional_fragility_holdout_and_corpus_order_and_lock_scope():
    calls = []
    verdicts = iter([_decision(), _decision()])

    def p8(claim, backtest, holdout, synthetic, *, module=None, trace=None):
        calls.append(("p8", dict(holdout)))
        return next(verdicts)

    deps = _deps(
        calls,
        p8_verdict=p8,
        attach_parameter_fragility=lambda *args: calls.append("fragility") or True,
    )
    record = {"stages": {}}

    result = _evaluate(VerdictService(deps), record=record)

    assert result.control is VerdictControl.READY_FOR_COMMIT
    assert calls == [
        ("p8", {}),
        "fragility",
        "battery",
        ("p8", {}),
        "lock-enter",
        "holdout",
        "lock-exit",
        "corpus-isolation",
    ]
    assert result.holdout == {"status": "consulted"}
    assert result.decision.metrics["corpus_isolation"] == {"nearest": None}
    assert record["stages"]["holdout"] == {"status": "consulted"}
    assert record["stages"]["P8"] == {
        "verdict": "watch",
        "execution_evidence": "modeled",
        "kill_reason": None,
        "rationale": "base",
    }


@pytest.mark.parametrize("failure", ["p8", "fragility", "holdout", "corpus"])
def test_existing_try_boundary_routes_every_core_exception(failure):
    calls = []

    def maybe_fail(name, value):
        if failure == name:
            raise RuntimeError(f"{name} failed")
        return value

    deps = _deps(
        calls,
        p8_verdict=lambda *args, **kwargs: maybe_fail("p8", _decision()),
        attach_parameter_fragility=lambda *args: maybe_fail("fragility", False),
        consult_holdout=lambda *args, **kwargs: maybe_fail("holdout", (args[3], {})),
        corpus_isolation=lambda *args: maybe_fail("corpus", {}),
    )
    record = {"stages": {}}

    result = _evaluate(VerdictService(deps), record=record)

    assert result.control is VerdictControl.TERMINAL
    assert result.decision is None
    assert isinstance(result.error, RuntimeError)
    assert str(result.error) == f"{failure} failed"
    assert "holdout" not in record["stages"]
    assert "P8" not in record["stages"]


def test_synthetic_selection_uses_bundle_level_only_for_auto_modules():
    ordinary = _evaluate(
        VerdictService(_deps([])),
        bundle=_Bundle(accessed=True),
        bundle_synthetic=False,
        is_auto=False,
    )
    auto = _evaluate(
        VerdictService(_deps([])),
        bundle=_Bundle(accessed=False),
        bundle_synthetic=True,
        is_auto=True,
    )
    assert ordinary.synthetic is True
    assert auto.synthetic is True


def test_fidelity_progress_metadata_and_verified_provenance():
    calls = []
    backtest = {}
    record = {"stages": {}}
    result = _evaluate(
        VerdictService(_deps(calls, fidelity_check=True)),
        use_llm=True,
        backtest=backtest,
        record=record,
    )

    progress = next(call for call in calls if isinstance(call, tuple) and call[0] == "progress")
    assert progress == (
        "progress",
        ("evaluate",),
        {
            "detail": "fidelity check: short claim",
            "paper": "Paper title",
            "claim_i": 2,
            "claim_n": 4,
        },
    )
    fidelity = result.decision.metrics["fidelity"]
    assert backtest["fidelity"] is fidelity
    assert result.decision.metrics["independent_verifier"] is True
    assert result.decision.metrics["fidelity_provenance"] == (
        "base; independent_verifier=true"
    )
    assert result.fidelity_rejection is None


def test_unverified_fidelity_caps_strongest_verdict():
    calls = []
    deps = _deps(
        calls,
        p8_verdict=lambda *args, **kwargs: _decision(
            verdict="research-supported", metrics={"fidelity_provenance": "base"}
        ),
        fidelity_check=True,
        assess_fidelity=lambda *args: {
            "checked": False,
            "verified": False,
            "faithful": True,
            "confidence": 0.5,
            "note": "inconclusive reader",
        },
    )
    result = _evaluate(VerdictService(deps), use_llm=True)
    assert result.decision.verdict == "watch"
    assert result.decision.metrics["fidelity_provenance"] == "unknown"
    assert result.decision.metrics["fidelity_unverified"] is True
    assert result.decision.rationale == (
        "base. FIDELITY UNVERIFIED: inconclusive reader. Strongest verdict withheld."
    )


def test_degraded_fidelity_caps_strongest_verdict_even_if_marked_verified():
    deps = _deps(
        [],
        p8_verdict=lambda *args, **kwargs: _decision(
            verdict="research-supported", metrics={"fidelity_provenance": "base"}
        ),
        fidelity_check=True,
        assess_fidelity=lambda *args: {
            "checked": True,
            "verified": True,
            "faithful": True,
            "confidence": 0.99,
            "note": "fallback response",
            "independent_verifier": True,
            "verifier_degraded": True,
        },
    )

    result = _evaluate(VerdictService(deps), use_llm=True)

    assert result.decision.verdict == "watch"
    assert result.decision.metrics["independent_verifier"] is False
    assert result.decision.metrics["verifier_degraded"] is True
    assert result.decision.metrics["fidelity_unverified"] is True
    assert result.decision.metrics["fidelity"]["verified"] is False
    assert result.decision.metrics["fidelity"]["independent_verifier"] is False
    assert "Strongest verdict withheld" in result.decision.rationale


def test_required_independence_unmet_caps_and_surfaces_metrics():
    deps = _deps(
        [],
        p8_verdict=lambda *args, **kwargs: _decision(
            verdict="research-supported", metrics={"fidelity_provenance": "base"}
        ),
        fidelity_check=True,
        assess_fidelity=lambda *args: {
            "checked": True,
            "verified": True,
            "faithful": True,
            "confidence": 0.99,
            "note": "non-independent response",
            "independent_verifier": True,
            "independence_required_unmet": True,
        },
    )

    result = _evaluate(VerdictService(deps), use_llm=True)

    assert result.decision.verdict == "watch"
    assert result.decision.metrics["independence_required_unmet"] is True
    assert result.decision.metrics["independent_verifier"] is False
    assert result.decision.metrics["fidelity_unverified"] is True
    assert result.decision.metrics["fidelity"]["verified"] is False
    assert result.decision.metrics["fidelity"]["independent_verifier"] is False


def test_required_independence_waiver_is_stamped(monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", True)
    deps = _deps(
        [],
        fidelity_check=True,
        assess_fidelity=lambda *args: {
            "checked": True,
            "verified": True,
            "faithful": True,
            "confidence": 0.99,
            "note": "waived response",
            "independent_verifier": False,
            "independence_required_unmet": False,
        },
    )

    result = _evaluate(VerdictService(deps), use_llm=True)

    assert result.decision.metrics["verifier_independence"] == "waived"
    assert result.decision.metrics["independence_required_unmet"] is False
    assert result.decision.metrics.get("fidelity_unverified") is None


def test_confident_unfaithful_fidelity_returns_rejection_and_downgrades():
    fidelity = {
        "checked": True,
        "verified": False,
        "faithful": False,
        "confidence": 0.95,
        "note": "wrong horizon",
    }
    deps = _deps(
        [],
        p8_verdict=lambda *args, **kwargs: _decision(verdict="watch"),
        fidelity_check=True,
        assess_fidelity=lambda *args: fidelity,
    )
    record = {"stages": {}}
    result = _evaluate(
        VerdictService(deps), use_llm=True, record=record
    )
    assert result.fidelity_rejection is fidelity
    assert result.decision.metrics["original_verdict"] == "watch"
    assert result.decision.metrics["fidelity_suspect"] is True
    assert result.decision.verdict == "cannot_replicate"
    assert result.decision.kill_reason == "unfaithful_module"
    assert "(conf 0.95): wrong horizon" in result.decision.rationale
    assert record["stages"]["P8"]["verdict"] == "cannot_replicate"


def test_fidelity_exception_remains_outside_engine_error_boundary():
    deps = _deps(
        [],
        fidelity_check=True,
        assess_fidelity=lambda *args: (_ for _ in ()).throw(
            RuntimeError("fidelity provider failed")
        ),
    )
    with pytest.raises(RuntimeError, match="fidelity provider failed"):
        _evaluate(VerdictService(deps), use_llm=True)


def test_result_requires_decision():
    with pytest.raises(ValueError, match="ready verdict"):
        VerdictResult(VerdictControl.READY_FOR_COMMIT, None, {}, False)
    with pytest.raises(ValueError, match="terminal verdict"):
        VerdictResult(VerdictControl.TERMINAL, None, {}, False)
