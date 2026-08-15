from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from penrose.brain import Decision
from penrose.pipeline import decisions
from penrose.pipeline.run_services import ArtifactCommitDeps, ArtifactCommitter


def _claim():
    return SimpleNamespace(
        claim_id="paper-c1",
        statement="A falsifiable statement",
        mechanism="A declared mechanism",
        data_provenance={"vendor": "fixture"},
        source_type="paper",
        declared_regime="all",
    )


def _decision():
    return SimpleNamespace(
        verdict="watch",
        kill_reason=None,
        metrics={"fidelity": {"verified": True}, "fidelity_provenance": "fixture"},
    )


def _bundle():
    return SimpleNamespace(
        requested_window=("2020-01-01", "2024-12-31"),
        fallback_substitutions=[{"requested": "x", "used": "y"}],
    )


def _deps(calls, *, fail_at=None, concept=None):
    def step(name, value=None):
        calls.append(name)
        if fail_at == name:
            raise RuntimeError(f"{name} failed")
        return value

    return ArtifactCommitDeps(
        visible_inputs=lambda *args, **kwargs: step(
            "visible",
            {"net": "visible-net", "market": "m", "momentum": "mom", "simpler_net": "simple"},
        ),
        analyze_explanations=lambda *args, **kwargs: step("analyze", [{"kind": "market"}]),
        queue_and_log=lambda *args: step("queue"),
        render_chart=lambda *args: step("chart", "chart.svg"),
        stamp_epoch=lambda row: step("stamp") or row.update(epoch_id="epoch-1"),
        append_scientific_jsonl=lambda path, row: step("analysis-append"),
        extract_concept=lambda row, *, use_llm: step(
            "concept", concept if concept is not None else {"concept_id": "concept-1"}
        ),
        data_domain=lambda claim: "crypto",
        short_name=lambda claim: "short claim",
        now=lambda: "2026-07-12T00:00:00+00:00",
        analysis_index="analysis.jsonl",
        visible_frac=0.8,
    )


def _commit(service, **overrides):
    values = dict(
        claim=_claim(),
        decision=_decision(),
        backtest={"dsr": 0.25, "n_trades": 42, "ignored": 99},
        module_result={
            "net": "full-net",
            "bars_per_year": 365,
            "market_returns": "full-market",
            "momentum_proxy": "full-momentum",
            "simpler_net": "full-simple",
            "crisis_windows": ["crisis"],
        },
        bundle=_bundle(),
        record={"stages": {}},
        run_log={"claims": []},
        append_decision=lambda decision: None,
        source_id="paper",
        source_title="Paper title",
        family="trend",
        structured_family="formulaic_signal",
        provenance={"source": "fixture"},
        datasets=["price", "volume"],
        synthetic=False,
        use_llm=True,
    )
    values.update(overrides)
    service.commit(**values)
    return values


def test_commit_preserves_order_arguments_and_analysis_shape():
    calls = []
    captured = {}
    deps = _deps(calls)

    def visible(net, **kwargs):
        captured["visible"] = (net, kwargs)
        calls.append("visible")
        return {"net": "v-net", "market": "v-market", "momentum": "v-momentum", "simpler_net": "v-simple"}

    def analyze(net, bars_per_year, **kwargs):
        captured["analyze"] = (net, bars_per_year, kwargs)
        calls.append("analyze")
        return [{"kind": "simpler"}]

    def append(path, row):
        calls.append("analysis-append")
        captured["path"] = path
        captured["row"] = row

    def append_decision(decision):
        calls.append("decision")
        captured["decision"] = decision

    def concept(row, *, use_llm):
        calls.append("concept")
        captured["concept"] = (row, use_llm)
        return {"concept_id": "concept-9"}

    service = ArtifactCommitter(
        ArtifactCommitDeps(
            **{
                **deps.__dict__,
                "visible_inputs": visible,
                "analyze_explanations": analyze,
                "append_scientific_jsonl": append,
                "extract_concept": concept,
            }
        )
    )
    values = _commit(service, append_decision=append_decision)

    assert calls == [
        "visible",
        "analyze",
        "decision",
        "queue",
        "chart",
        "stamp",
        "analysis-append",
        "concept",
    ]
    assert captured["decision"] is values["decision"]
    assert captured["visible"] == (
        "full-net",
        {
            "market": "full-market",
            "momentum": "full-momentum",
            "simpler_net": "full-simple",
            "visible_frac": 0.8,
        },
    )
    assert captured["analyze"] == (
        "v-net",
        365,
        {
            "market": "v-market",
            "momentum": "v-momentum",
            "crisis_windows": ["crisis"],
            "simpler_net": "v-simple",
        },
    )
    row = captured["row"]
    assert captured["path"] == "analysis.jsonl"
    assert captured["concept"] == (row, True)
    assert row == {
        "claim_id": "paper-c1",
        "source_id": "paper",
        "source_title": "Paper title",
        "statement": "A falsifiable statement",
        "mechanism": "A declared mechanism",
        "verdict": "watch",
        "execution_evidence": "modeled",
        "kill_reason": None,
        "metrics": {
            "dsr": 0.25,
            "psr": None,
            "oos_sharpe": None,
            "n_trades": 42,
            "n_oos": None,
            "three_fold": None,
            "regime": None,
            "capacity_usd": None,
            "edge_t": None,
        },
        "fidelity": {"verified": True},
        "fidelity_provenance": "fixture",
        "competing_explanations": [{"kind": "simpler"}],
        "data_provenance": {
            "vendor": "fixture",
            "data_domain": "crypto",
            "strategy_family": "trend",
            "strategy_family_structured": "formulaic_signal",
            "datasets": ["price", "volume"],
            "periods": [{"start": "2020-01-01", "end": "2024-12-31"}],
            "fallback_substitutions": [{"requested": "x", "used": "y"}],
            "bundle": {"source": "fixture"},
        },
        "source_type": "paper",
        "declared_regime": "all",
        "synthetic": False,
        "chart": "chart.svg",
        "run_at": "2026-07-12T00:00:00+00:00",
        "epoch_id": "epoch-1",
    }
    assert values["record"]["competing_explanations"] == [{"kind": "simpler"}]
    assert values["record"]["concept_id"] == "concept-9"


def test_commit_persists_finalized_n_trials_in_fresh_analysis_record(tmp_path):
    calls = []
    deps = _deps(calls, concept={})
    analysis_path = tmp_path / "analysis.jsonl"

    service = ArtifactCommitter(
        ArtifactCommitDeps(
            **{
                **deps.__dict__,
                "analysis_index": analysis_path,
                "append_scientific_jsonl": decisions._append_scientific_jsonl,
            }
        )
    )

    _commit(
        service,
        backtest={"dsr": 0.25, "n_trials": 37, "n_trades": 42},
    )

    row = json.loads(analysis_path.read_text())
    assert row["metrics"]["n_trials"] == 37


@pytest.mark.parametrize(
    ("fail_at", "expected"),
    [
        ("queue", ["visible", "analyze", "queue"]),
        ("chart", ["visible", "analyze", "queue", "chart"]),
        ("stamp", ["visible", "analyze", "queue", "chart", "stamp"]),
        (
            "analysis-append",
            ["visible", "analyze", "queue", "chart", "stamp", "analysis-append"],
        ),
    ],
)
def test_hard_failure_boundaries_preserve_partial_durability(fail_at, expected):
    calls = []
    record = {"stages": {}}

    with pytest.raises(RuntimeError, match=f"{fail_at} failed"):
        _commit(
            ArtifactCommitter(_deps(calls, fail_at=fail_at)),
            record=record,
            append_decision=lambda decision: calls.append("decision"),
        )

    assert calls == [*expected[:2], "decision", *expected[2:]]
    assert record["competing_explanations"] == [{"kind": "market"}]
    assert "concept_id" not in record
    assert "concept_error" not in record


@pytest.mark.parametrize("fail_at", ["visible", "analyze"])
def test_scientist_depth_is_fail_soft(fail_at):
    calls = []
    record = {"stages": {}}

    _commit(
        ArtifactCommitter(_deps(calls, fail_at=fail_at)),
        record=record,
        append_decision=lambda decision: calls.append("decision"),
    )

    assert record["competing_explanations"] == []
    assert calls.index("decision") < calls.index("queue")
    assert calls[-1] == "concept"


def test_concept_failure_is_bounded_and_fail_soft():
    calls = []
    record = {"stages": {}}

    _commit(
        ArtifactCommitter(_deps(calls, fail_at="concept")),
        record=record,
        append_decision=lambda decision: calls.append("decision"),
    )

    assert calls == [
        "visible",
        "analyze",
        "decision",
        "queue",
        "chart",
        "stamp",
        "analysis-append",
        "concept",
    ]
    assert record["concept_error"] == "RuntimeError: concept failed"
    assert "concept_id" not in record


def test_caller_provided_buffered_writer_receives_same_stamped_object():
    calls = []
    buffered_events = []
    seen = {}
    deps = _deps(calls, concept={})

    def stamp(row):
        calls.append("stamp")
        row["epoch_id"] = "buffered-epoch"
        seen["stamped"] = row

    def buffered_writer(path, row):
        calls.append("analysis-append")
        buffered_events.append((path, row))

    service = ArtifactCommitter(
        ArtifactCommitDeps(
            **{
                **deps.__dict__,
                "stamp_epoch": stamp,
                "append_scientific_jsonl": buffered_writer,
            }
        )
    )
    _commit(service)

    assert len(buffered_events) == 1
    assert buffered_events[0][0] == "analysis.jsonl"
    assert buffered_events[0][1] is seen["stamped"]
    assert buffered_events[0][1]["epoch_id"] == "buffered-epoch"


def _queue_fixture():
    claim = _claim()
    claim.source_id = "paper"
    claim.applicable_strategy_class = "unit"
    decision = Decision(
        decision_id="paper-c1-d1",
        claim_id="paper-c1",
        verdict="watch",
        kill_reason=None,
        rationale="fixture",
    )
    return claim, decision, {"claims": [], "idempotency": {"run_id": "run-1"}}


def test_queue_and_log_decision_append_is_hard(monkeypatch):
    from penrose.pipeline import run as runmod

    calls = []
    claim, decision, run_log = _queue_fixture()
    monkeypatch.setattr(
        decisions,
        "_append_scientific_jsonl",
        lambda *args: calls.append("decision") or (_ for _ in ()).throw(RuntimeError("decision failed")),
    )
    monkeypatch.setattr(runmod, "_append_operational_jsonl", lambda *args: calls.append("review"))

    with pytest.raises(RuntimeError, match="decision failed"):
        decisions._queue_and_log(claim, decision, run_log, {"stages": {}})

    assert calls == ["decision"]
    assert run_log["claims"] == []


def test_queue_and_log_trace_is_soft_but_review_append_is_hard(monkeypatch):
    from penrose.pipeline import run as runmod

    calls = []
    claim, decision, run_log = _queue_fixture()

    def scientific(path, row):
        calls.append("decision" if not calls else "trace")
        if len(calls) == 2:
            raise RuntimeError("trace failed")

    monkeypatch.setattr(decisions, "_append_scientific_jsonl", scientific)
    monkeypatch.setattr(
        runmod,
        "_append_operational_jsonl",
        lambda *args: calls.append("review") or (_ for _ in ()).throw(RuntimeError("review failed")),
    )

    with pytest.raises(RuntimeError, match="review failed"):
        decisions._queue_and_log(claim, decision, run_log, {"stages": {}})

    assert calls == ["decision", "trace", "review"]
    assert run_log["claims"] == []


def test_queue_and_log_appends_run_record_only_after_all_durable_writes(monkeypatch):
    from penrose.pipeline import run as runmod

    calls = []
    claim, decision, run_log = _queue_fixture()
    monkeypatch.setattr(
        decisions, "_append_scientific_jsonl", lambda *args: calls.append("scientific")
    )
    monkeypatch.setattr(
        runmod, "_append_operational_jsonl", lambda *args: calls.append("review")
    )

    decisions._queue_and_log(claim, decision, run_log, {"stages": {}})

    assert calls == ["scientific", "scientific", "review"]
    assert run_log["claims"] == [{"claim_id": "paper-c1", "verdict": "watch"}]
