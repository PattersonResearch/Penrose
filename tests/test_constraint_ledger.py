from __future__ import annotations

from penrose import config, constraint_ledger, corpus, evidence_cards
from penrose.brain import Claim
from penrose.pipeline import decisions, run as runmod, stages

from test_cost_sensitivity_gate import _claim, _survivor_backtest


LOGGED_AT = "2026-07-18T12:00:00+00:00"


def _run_log() -> dict:
    return {"source_id": "unit", "idempotency": {"run_id": "run-1"}, "claims": []}


def test_p4_rejected_infeasible_writes_estimated_constraint(monkeypatch):
    claim = Claim(
        claim_id="p4-infeasible",
        statement="A volatility signal has a stated positive edge.",
        mechanism="",
        scope="",
        horizon="",
        source_id="unit",
        source_span="",
        claimed_metric_quote="",
        expected_edge=0.0004,
    )
    p4 = stages.p4_fee_curve(claim, expected_edge=claim.expected_edge)
    assert p4["killed"] is True
    monkeypatch.setattr(runmod, "_now", lambda: LOGGED_AT)
    monkeypatch.setattr(runmod, "_family", lambda *args, **kwargs: "volatility::crypto")

    decision = decisions._screening_rejection(
        claim,
        "rejected_infeasible",
        p4["reason"],
        p4["note"],
        False,
        {"stages": {"P4": p4}},
        _run_log(),
    )

    rows = constraint_ledger.read_effective()
    assert decision.verdict == "rejected_infeasible"
    assert rows == [{
        "claim_id": "p4-infeasible",
        "family": "volatility::crypto",
        "direction": "positive",
        "breakeven_cost_frac": 0.0004,
        "configured_cost_frac": 0.0008,
        "margin": 0.5,
        "basis": "estimated",
        "cost_model_version": constraint_ledger.cost_model_version(),
        "logged_at": LOGGED_AT,
    }]


def test_cost_cap_writes_measured_constraint_with_decision_timestamp(monkeypatch):
    monkeypatch.setattr(runmod, "_now", lambda: LOGGED_AT)
    decision = stages.p8_verdict(
        _claim("measured-cap"),
        _survivor_backtest(margin=1.2),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
        synthetic=False,
    )
    setattr(decision, "constraint_family", "volatility::crypto")
    decisions._queue_and_log(_claim("measured-cap"), decision, _run_log())

    row = constraint_ledger.read_effective()[0]
    assert decision.verdict == "watch"
    assert row["basis"] == "measured"
    assert row["breakeven_cost_frac"] == 0.0006
    assert row["configured_cost_frac"] == 0.0005
    assert row["margin"] == 1.2
    assert row["logged_at"] == LOGGED_AT
    decision_row = config.DECISIONS_LOG.read_text(encoding="utf-8")
    assert '"evidence_type": "constraint:cost"' in decision_row
    assert f'"logged_at": "{LOGGED_AT}"' in decision_row


def test_measured_supersedes_estimated_for_same_family_direction(tmp_path):
    path = tmp_path / "constraints.jsonl"
    base = {
        "family": "carry::crypto",
        "direction": "positive",
        "configured_cost_frac": 0.0008,
        "cost_model_version": "v1",
    }
    constraint_ledger.append_entry({
        **base,
        "claim_id": "estimated",
        "breakeven_cost_frac": 0.0004,
        "margin": 0.5,
        "basis": "estimated",
        "logged_at": "2026-01-01T00:00:00+00:00",
    }, path=path)
    constraint_ledger.append_entry({
        **base,
        "claim_id": "measured",
        "breakeven_cost_frac": 0.0009,
        "margin": 1.125,
        "basis": "measured",
        "logged_at": "2026-01-02T00:00:00+00:00",
    }, path=path)
    constraint_ledger.append_entry({
        **base,
        "claim_id": "later-estimate",
        "breakeven_cost_frac": 0.0003,
        "margin": 0.375,
        "basis": "estimated",
        "logged_at": "2026-01-03T00:00:00+00:00",
    }, path=path)

    assert [row["claim_id"] for row in constraint_ledger.read_effective(path)] == [
        "measured"
    ]


def test_stale_compares_recorded_cost_to_current_config():
    entry = {"configured_cost_frac": 0.0008}
    assert constraint_ledger.is_stale(entry, {"configured_cost_frac": 0.0008}) is False
    assert constraint_ledger.is_stale(entry, {"configured_cost_frac": 0.0010}) is True


def test_corpus_eligibility_and_principle_build_never_consult_constraint_ledger(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("constraint ledger must not be read by corpus surfaces")

    monkeypatch.setattr(constraint_ledger, "read_effective", forbidden)
    card = {
        "analysis_backed": True,
        "verdict": "kill",
        "synthetic": False,
        "fidelity": {"faithful": True},
    }
    assert evidence_cards.corpus_eligibility(card) == (True, "")

    concepts = [{
        "concept_id": f"c{i}",
        "source_claim_id": f"claim-{i}",
        "evidence_direction": "negative",
        "statement": "record-backed observation",
        "reusable_principle": "record-backed observation",
        "data_provenance": {"strategy_family": "carry", "data_domain": "crypto"},
        "created_at": f"2026-01-0{i + 1}T00:00:00+00:00",
    } for i in range(3)]
    graph = corpus.build(concepts, min_support=3, current_year=2026)
    assert graph["levels"]["family_principle"] == 1
