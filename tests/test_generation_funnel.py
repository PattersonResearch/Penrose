from __future__ import annotations

import json
from pathlib import Path


def _row(claim_id, *, reason="", reconstructable=True, grounded=True,
         duplicate=False, admitted=True):
    return {
        "claim_id": claim_id,
        "raw": {"statement": claim_id},
        "grounded": grounded,
        "duplicate_in_run": duplicate,
        "reconstructable": reconstructable,
        "reconstructable_reason": reason,
        "admitted": admitted,
    }


def _stages(funnel):
    return {stage["stage"]: stage for stage in funnel["stages"]}


def test_generation_funnel_reconciles_first_drop_and_counts():
    from penrose.synthesize import build_generation_funnel

    rows = [
        _row("schema", reason="signal not valid DSL: bad", reconstructable=False, admitted=False),
        _row("capability", reason="capabilities_unavailable: no catalog",
             reconstructable=False, admitted=False),
        _row("duplicate", duplicate=True, admitted=False),
        _row("ungrounded", grounded=False, admitted=False),
        _row("watch"),
        _row("missing-verdict"),
    ]
    funnel = build_generation_funnel(
        {"generation_budget": 6, "candidates_generated": 6}, rows,
        discovery_decisions=[{"claim_id": "watch", "verdict": "watch"}],
        shortlist=[{"claim_id": "watch", "shortlisted": True}],
    )
    stages = _stages(funnel)

    assert funnel["reconciles"] is True
    assert funnel["budget"] == funnel["emitted"] == 6
    assert funnel["admitted"] == 2
    assert funnel["shortlisted"] == 1
    assert [stages[name]["count"] for name in (
        "schema_valid", "capability_valid", "semantically_unique", "reconstructable",
        "admitted", "executed", "discovery_verdict", "confirmation_shortlist",
    )] == [5, 4, 3, 3, 2, 1, 1, 1]

    drops = [drop for stage in funnel["stages"] for drop in stage["drops"]]
    assert {drop["claim_id"] for drop in drops} == {
        "schema", "capability", "duplicate", "ungrounded", "missing-verdict",
    }
    assert len(drops) + funnel["final_survivors"] == funnel["emitted"]
    assert stages["schema_valid"]["drops"] == [
        {"claim_id": "schema", "reason": "signal not valid DSL: bad"}
    ]
    assert stages["capability_valid"]["drops"] == [
        {"claim_id": "capability", "reason": "capabilities_unavailable: no catalog"}
    ]
    assert stages["semantically_unique"]["drops"] == [
        {"claim_id": "duplicate", "reason": "duplicate_in_run"}
    ]
    assert stages["admitted"]["drops"] == [
        {"claim_id": "ungrounded", "reason": "not_grounded"}
    ]
    assert stages["executed"]["drops"] == [
        {"claim_id": "missing-verdict", "reason": "no_discovery_verdict"}
    ]


def test_generation_funnel_zero_yield_reports_earliest_reason():
    from penrose.synthesize import build_generation_funnel

    funnel = build_generation_funnel(
        {"generation_budget": 2, "candidates_generated": 2},
        [_row("bad-1", reason="spec-not-a-dict", reconstructable=False, admitted=False),
         _row("bad-2", reason="spec-not-a-dict", reconstructable=False, admitted=False)],
    )

    assert funnel["zero_yield_stage"] == "schema_valid"
    assert funnel["zero_yield_reason"] == "spec-not-a-dict"


def test_generation_funnel_over_budget_is_explicit():
    from penrose.synthesize import build_generation_funnel

    funnel = build_generation_funnel(
        {"generation_budget": 1, "candidates_generated": 2},
        [_row("c1"), _row("c2")],
    )

    assert funnel["over_budget"] is True
    assert funnel["reconciles"] is False
    assert funnel["emitted"] == 2
    assert funnel["budget"] == 1


def test_generation_funnel_confirmation_is_not_run_by_default():
    from penrose.synthesize import build_generation_funnel

    funnel = build_generation_funnel(
        {"generation_budget": 1, "candidates_generated": 1}, [_row("c1")],
        discovery_decisions=[{"claim_id": "c1", "verdict": "watch"}],
    )
    stages = _stages(funnel)

    assert stages["confirmation_shortlist"]["status"] == "not_run"
    assert stages["confirmation_result"]["status"] == "not_run"
    assert stages["confirmation_shortlist"]["count"] == "not_run"
    assert stages["confirmation_result"]["count"] == "not_run"


def test_dashboard_renders_and_carries_generation_funnel(monkeypatch):
    from dashboard import live_server

    html = Path(live_server.INDEX).read_text()
    assert "renderGenerationFunnel" in html
    assert "zero_yield_stage" in html
    assert "dominant reason" in html
    assert '<th>stage</th>' in html

    funnel = {"stages": [], "zero_yield_stage": "schema_valid"}
    monkeypatch.setattr(
        live_server, "_read_generation_status",
        lambda: {"enabled": False, "runs": [{"run_id": "r1", "funnel": funnel}]},
    )
    live = live_server.build_live()
    assert live["generation"]["runs"][0]["funnel"] == funnel


def test_generation_funnel_is_json_serializable():
    from penrose.synthesize import build_generation_funnel

    funnel = build_generation_funnel(
        {"generation_budget": 1, "candidates_generated": 1}, [_row("c1")])
    json.dumps(funnel)
