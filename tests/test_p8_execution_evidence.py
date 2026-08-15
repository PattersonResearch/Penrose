from __future__ import annotations

from dataclasses import asdict

import pytest

from penrose import config
from penrose.brain import Claim, Decision, EXECUTION_EVIDENCE_LEVELS
from penrose.pipeline import decisions, stages


def _claim() -> Claim:
    return Claim(
        claim_id="execution-axis-c1",
        statement="A declared strategy survives the statistical gates.",
        mechanism="unit",
        scope="unit",
        horizon="daily",
        source_id="execution-axis",
        source_span="A declared strategy survives the statistical gates.",
        claimed_metric_quote="",
    )


def _survivor_backtest(**changes) -> dict:
    backtest = {
        "psr": 0.99,
        "dsr": 0.99,
        "edge_t": 3.0,
        "n_oos": 1200,
        "n_trials": 3,
        "oos_sharpe": 2.0,
        "bars_per_year": 252.0,
        "three_fold": {
            "folds": [1.2, 1.3, 1.1],
            "consistent": True,
        },
        "capacity_usd": 1_000_000,
        "bootstrap": {},
        "permutation": {},
        "regime": {},
    }
    backtest.update(changes)
    return backtest


_CONFIRMED_HOLDOUT = {"holdout_sharpe": 1.0, "holdout_psr": 0.99}


def test_modeled_execution_caps_statistical_survivor_at_watch(monkeypatch):
    monkeypatch.setattr(config, "COST_PROVENANCE", "modeled")

    decision = stages.p8_verdict(
        _claim(), _survivor_backtest(), _CONFIRMED_HOLDOUT, synthetic=False,
    )

    assert decision.verdict == "watch"
    assert decision.execution_evidence == "modeled"


def test_measured_execution_can_reach_research_supported(monkeypatch):
    monkeypatch.setattr(config, "COST_PROVENANCE", "measured")

    decision = stages.p8_verdict(
        _claim(), _survivor_backtest(), _CONFIRMED_HOLDOUT, synthetic=False,
    )

    assert decision.verdict == "research-supported"
    assert decision.execution_evidence == "measured"


def test_replayed_execution_remains_a_backtest_and_caps_at_watch(monkeypatch):
    monkeypatch.setattr(config, "COST_PROVENANCE", "modeled")

    decision = stages.p8_verdict(
        _claim(),
        _survivor_backtest(execution_evidence="replayed"),
        _CONFIRMED_HOLDOUT,
        synthetic=False,
    )

    assert decision.verdict == "watch"
    assert decision.execution_evidence == "replayed"


def test_verdict_record_keeps_statistical_and_execution_axes_independent():
    claim = _claim()
    decision = Decision(
        decision_id="execution-axis-d1",
        claim_id=claim.claim_id,
        verdict="kill",
        kill_reason="no_oos_edge",
        rationale="The statistical evidence failed.",
    )

    row = decisions._decision_log_row(
        decision,
        claim,
        {"source_id": claim.source_id, "idempotency": {}},
    )

    assert EXECUTION_EVIDENCE_LEVELS == (
        "modeled", "replayed", "prospective", "measured",
    )
    assert asdict(decision)["execution_evidence"] == "modeled"
    assert row["verdict"] == "kill"
    assert row["execution_evidence"] == "modeled"
    assert row["verdict"] != "needs_data"


def test_decision_rejects_unknown_execution_evidence():
    with pytest.raises(ValueError, match="unsupported execution_evidence"):
        Decision(
            decision_id="execution-axis-invalid",
            claim_id="execution-axis-c1",
            verdict="watch",
            kill_reason=None,
            rationale="unit",
            execution_evidence="unknown",
        )
