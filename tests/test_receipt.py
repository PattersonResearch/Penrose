from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pandas as pd

from penrose.brain import Claim, Decision
from penrose.data.contract import DataBundle, Series


def _claim() -> Claim:
    return Claim(
        claim_id="receipt-c1",
        statement="SPY returns predict QQQ returns.",
        mechanism="predictive relation",
        scope="US equities",
        horizon="1 day",
        source_id="receipt-src",
        source_span="Table 1 says SPY predicts QQQ.",
        claimed_metric_quote="t-stat 2.1",
        applicable_strategy_class="predictive_regression",
    )


def _decision() -> Decision:
    return Decision(
        decision_id="receipt-c1-d1",
        claim_id="receipt-c1",
        verdict="kill",
        kill_reason="low_edge_t",
        rationale="deflated statistic fails",
        metrics={"psr": 0.51, "dsr": 0.11, "edge_t": 0.2, "n_oos": 40},
    )


def _spec() -> dict:
    return {
        "_claim_id": "receipt-c1",
        "claim_type": "predictive_regression",
        "inputs": ["us_equity_spy_stooq", "us_equity_qqq_stooq"],
        "predictor": "us_equity_spy_stooq",
        "target": "us_equity_qqq_stooq",
        "binding_provenance": {
            "predictor": {
                "series": "us_equity_spy_stooq",
                "why": "literal SPY binding resolved to shipped Stooq adapter",
                "score": 0.97,
            },
            "target": {
                "series": "us_equity_qqq_stooq",
                "why": "literal QQQ binding resolved to shipped Stooq adapter",
                "score": 0.96,
            },
        },
        "signal_logic": "predictive_regression: no trading overlay",
        "kill_criterion": "deflated predictive statistic fails",
    }


def _bundle() -> DataBundle:
    idx = pd.date_range("2024-01-01", periods=80, freq="D", tz="UTC")
    x = pd.Series([1.0 + i * 0.01 for i in range(len(idx))], index=idx)
    y = pd.Series([2.0 + i * 0.02 + ((i % 5) - 2) * 0.001 for i in range(len(idx))], index=idx)
    return DataBundle(
        series={
            "us_equity_spy_stooq": Series(
                "us_equity_spy_stooq",
                x,
                "stooq-csv:spy.us:close",
                "usd",
            ),
            "us_equity_qqq_stooq": Series(
                "us_equity_qqq_stooq",
                y,
                "stooq-csv:qqq.us:close",
                "usd",
            ),
        },
        requested_window=("2024-01-01", "2024-03-20"),
    )


def _replay_decision(bundle=None):
    from penrose.pipeline import run as runmod

    bundle = bundle or _bundle()
    claim = _claim()
    spec = _spec()
    claim.resolved_claim_type = spec["claim_type"]
    out = runmod.replay_reconstruction_spec(spec, claim, bundle, cost_frac=0.0)
    return out["decision"]


def _open_replay_receipt(tmp_path, monkeypatch, bundle=None):
    from penrose import config, receipt
    from penrose.pipeline import p7_backtest

    bundle = bundle or _bundle()
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(p7_backtest, "LEDGER", tmp_path / "backtest_ledger.tsv")
    dec = _replay_decision(bundle)
    r = receipt.build_receipt(
        claim=_claim(),
        decision=dec,
        spec=_spec(),
        provenance={
            "data_domain": "equities",
            "datasets": ["us_equity_spy_stooq", "us_equity_qqq_stooq"],
        },
        bundle=bundle,
    )
    receipt.write_receipt(r)
    return r


def test_receipt_id_stable_and_reconstruction_sensitive():
    from penrose import receipt

    kwargs = {
        "claim": _claim(),
        "decision": _decision(),
        "rec": {"claim_id": "receipt-c1", "stages": {"P6": {"module_id": "m"}}},
        "spec": _spec(),
        "provenance": {"data_domain": "equities", "datasets": ["us_equity_spy_stooq", "us_equity_qqq_stooq"]},
        "bundle": _bundle(),
    }
    r1 = receipt.build_receipt(**kwargs)
    r2 = receipt.build_receipt(**kwargs)
    assert r1["receipt_id"] == r2["receipt_id"]

    changed = _spec()
    changed["binding_provenance"]["target"]["why"] = "different reconstruction decision"
    r3 = receipt.build_receipt(**{**kwargs, "spec": changed})
    assert r3["receipt_id"] != r1["receipt_id"]


def test_retry_receipt_uses_final_child_spec_and_carries_sidecar(monkeypatch):
    from penrose import receipt

    parent = _spec()
    child = _spec()
    child["artifact_lineage"] = {
        "artifact_revision": 2,
        "retry_ordinal": 1,
        "retry_id": "a" * 64,
        "parent_spec_sha256": "b" * 64,
        "parent_module_sha256": "c" * 64,
        "evidence_sha256": "d" * 64,
        "feedback_sha256": "e" * 64,
        "catalog_snapshot_sha256": "f" * 64,
    }
    child["inputs"] = [*child["inputs"], "us_equity_spy_high"]
    sidecar = {
        "retry_id": "a" * 64,
        "ordinal": 1,
        "max": 1,
        "trigger": "undeclared_ohlcv_sibling_read",
        "outcome": "passed",
    }
    decision = _decision()
    decision.claim_spec = child
    decision.metrics["P7_spec_reconciliation"] = sidecar
    written = []
    monkeypatch.setattr(
        receipt, "write_receipt", lambda value: written.append(value)
    )

    emitted = receipt.emit_receipts_for_run(
        claims=[_claim()],
        decisions=[decision],
        claim_records=[{
            "claim_id": "receipt-c1",
            "stages": {"P7_spec_reconciliation": sidecar},
        }],
        specs={"receipt-c1": parent},
        provenance={
            "data_domain": "equities",
            "datasets": ["us_equity_spy_stooq", "us_equity_qqq_stooq"],
        },
        bundle=_bundle(),
    )

    assert emitted == [written[0]["receipt_id"]]
    reconstruction = written[0]["RECONSTRUCTION"]
    assert reconstruction["runnable_spec"]["artifact_lineage"] == child[
        "artifact_lineage"
    ]
    assert reconstruction["runnable_spec"]["inputs"] == child["inputs"]
    assert reconstruction["p7_spec_reconciliation"] == sidecar


def test_storage_migration_preserves_receipt_bytes_and_sha(tmp_path):
    from penrose import receipt

    fixture = {
        "schema_version": 1,
        "receipt_id": "a" * 64,
        "CLAIM": {"statement": "fixture", "n": 2},
        "signature": None,
    }
    expected = (
        b'{\n  "CLAIM": {\n    "n": 2,\n    "statement": "fixture"\n  },\n'
        b'  "receipt_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",\n'
        b'  "schema_version": 1,\n  "signature": null\n}\n'
    )

    path = receipt.write_receipt(fixture, tmp_path)
    assert path.read_bytes() == expected
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "8307c311c2ac6ec0812fab4eb9c3916b116b4ac00f185bd7ec4aadb61cd239f5"
    )
    # A content-addressed retry does not append a second physical receipt.
    assert receipt.write_receipt(fixture, tmp_path) == path
    assert path.read_bytes() == expected


def test_reproducibility_class_open_gated_private():
    from penrose.receipt import classify_reproducibility

    assert classify_reproducibility(_spec(), {"datasets": ["us_equity_spy_stooq"]}) == "OPEN"
    gated = {"inputs": ["crsp_daily_stock_returns"]}
    assert classify_reproducibility(gated, {"vendors": ["CRSP licensed"]}) == "GATED"
    private = {"inputs": ["my_local_panel"]}
    assert classify_reproducibility(private, {"bundle": {"x": {"source": "local csv"}}}) == "PRIVATE"


def test_d_list_binding_decisions_and_missing_anchor():
    from penrose.receipt import append_missing_decision, d_list_from_spec

    d_list = d_list_from_spec(_spec())
    assert [d["anchor_id"] for d in d_list] == ["D1", "D2"]
    assert all(d["what"] and d["why"] and "confidence" in d for d in d_list)

    appended = append_missing_decision(d_list, "rebalance cadence -> daily", "paper states daily", 0.8)
    assert appended[-1]["anchor_id"] == "D3"
    assert appended[-1]["what"] == "rebalance cadence -> daily"


def test_emit_fail_open_and_does_not_touch_existing_jsonl(monkeypatch, tmp_path):
    from penrose import config, receipt

    traces = tmp_path / "reports" / "traces.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    traces.parent.mkdir(parents=True)
    traces.write_text('{"before":1}\n')
    decisions.write_text('{"before":2}\n')
    before_traces = traces.read_bytes()
    before_decisions = decisions.read_bytes()

    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "TRACES", traces)
    monkeypatch.setattr(config, "DECISIONS_LOG", decisions)
    monkeypatch.setattr(receipt, "build_receipt", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))

    emitted = receipt.emit_receipts_for_run(
        claims=[_claim()],
        decisions=[_decision()],
        claim_records=[{"claim_id": "receipt-c1"}],
        specs={"receipt-c1": _spec()},
    )
    assert emitted == []
    assert traces.read_bytes() == before_traces
    assert decisions.read_bytes() == before_decisions


def test_reproduce_open_and_gated_graceful(monkeypatch, tmp_path, capsys):
    from penrose import cli, config
    from penrose import receipt as receipt_mod
    from penrose.data import client as dataclient

    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    bundle = _bundle()
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda: bundle)
    open_receipt = _open_replay_receipt(tmp_path, monkeypatch, bundle)
    open_path = receipt_mod.receipt_path(open_receipt["receipt_id"])
    assert open_path == tmp_path / "reports" / "receipts" / f"{open_receipt['receipt_id']}.json"

    out = receipt_mod.reproduce_receipt(open_receipt["receipt_id"])
    assert out["status"] == "REPRODUCED"
    assert out["verdict"] == open_receipt["VERDICT"]["verdict"]

    assert cli.main(["reproduce", open_receipt["receipt_id"]]) == 0
    assert "REPRODUCED" in capsys.readouterr().out

    gated = json.loads(json.dumps(open_receipt))
    gated["REPRODUCTION"]["reproducibility_class"] = "GATED"
    gated["receipt_id"] = receipt_mod.sha256_json({
        "CLAIM": gated["CLAIM"],
        "RECONSTRUCTION": gated["RECONSTRUCTION"],
        "data_fingerprint": gated["REPRODUCTION"]["data_fingerprint"],
        "version": gated["REPRODUCTION"]["penrose_version"],
    })
    Path(tmp_path / "reports" / "receipts").mkdir(parents=True, exist_ok=True)
    receipt_mod.write_receipt(gated)
    out = receipt_mod.reproduce_receipt(gated["receipt_id"])
    assert out["status"] == "CANNOT REPRODUCE"
    assert "Traceback" not in out["reason"]


def test_real_run_style_receipt_replay_uses_stored_cost_and_cohort(monkeypatch, tmp_path):
    from penrose import receipt as receipt_mod
    from penrose.data import client as dataclient
    from penrose.pipeline import run as runmod

    bundle = _bundle()
    claim = _claim()
    claim.resolved_claim_type = "predictive_regression"
    claim.search_cohort_id = "receipt-src:p7:registered"
    claim.search_denominator = 7
    cost_frac = 0.0008
    dec = runmod.replay_reconstruction_spec(_spec(), claim, bundle, cost_frac=cost_frac)["decision"]

    monkeypatch.setattr(receipt_mod.config, "REPORTS", tmp_path / "reports")
    r = receipt_mod.build_receipt(
        claim=claim,
        decision=dec,
        spec=_spec(),
        provenance={
            "data_domain": "equities",
            "datasets": ["us_equity_spy_stooq", "us_equity_qqq_stooq"],
        },
        bundle=bundle,
        cost_frac=cost_frac,
    )
    receipt_mod.write_receipt(r)
    assert r["RECONSTRUCTION"]["cost_frac"] == cost_frac
    assert r["RECONSTRUCTION"]["search_cohort_id"] == "receipt-src:p7:registered"
    assert r["RECONSTRUCTION"]["search_denominator"] == 7

    monkeypatch.setattr(dataclient, "fetch_bundle", lambda: bundle)
    original = runmod.replay_reconstruction_spec
    captured = {}

    def capture_replay(spec, replay_claim, replay_bundle, *, cost_frac=0.0, holdout_outcome=None):
        captured["cost_frac"] = cost_frac
        captured["search_cohort_id"] = replay_claim.search_cohort_id
        captured["search_denominator"] = replay_claim.search_denominator
        return original(
            spec, replay_claim, replay_bundle,
            cost_frac=cost_frac, holdout_outcome=holdout_outcome)

    monkeypatch.setattr(runmod, "replay_reconstruction_spec", capture_replay)
    out = receipt_mod.reproduce_receipt(r["receipt_id"], replay=True)

    assert out["status"] == "REPRODUCED"
    assert captured == {
        "cost_frac": cost_frac,
        "search_cohort_id": "receipt-src:p7:registered",
        "search_denominator": 7,
    }


def test_classify_conservative_on_empty_and_unknown_inputs():
    # F1: no declared inputs (e.g. a claim killed before spec-gen) must NOT be stamped OPEN.
    from penrose.receipt import classify_reproducibility

    assert classify_reproducibility({}, {}) == "GATED"
    assert classify_reproducibility(None, None) == "GATED"
    assert classify_reproducibility({"inputs": []}, {}) == "GATED"
    # F3: an input is OPEN only if it RESOLVES to a keyless-open vendor — never because its NAME merely
    # contains an exchange substring (a BYO file named "kraken_export" is not public data).
    assert classify_reproducibility({"inputs": ["kraken_export"]}, {}) == "GATED"
    assert classify_reproducibility({"inputs": ["binance_archive"]}, {}) == "GATED"


def test_reproduce_detects_tampered_verdict(monkeypatch, tmp_path):
    # F2: receipt_id covers CLAIM+RECONSTRUCTION only, so a flipped stored verdict must be caught by the
    # commons-receipt integrity check, not silently reported as REPRODUCED.
    from penrose import config
    from penrose import receipt as receipt_mod

    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    r = receipt_mod.build_receipt(
        claim=_claim(),
        decision=_decision(),
        spec=_spec(),
        provenance={"data_domain": "equities", "datasets": ["us_equity_spy_stooq", "us_equity_qqq_stooq"]},
        bundle=_bundle(),
    )
    receipt_mod.write_receipt(r)
    assert receipt_mod.reproduce_receipt(r["receipt_id"], replay=False)["status"] == "REPRODUCED"

    # tamper the stored verdict only; receipt_id still matches (it does not cover VERDICT)
    path = receipt_mod.receipt_path(r["receipt_id"])
    tampered = json.loads(path.read_text())
    tampered["VERDICT"]["verdict"] = "watch"
    path.write_text(json.dumps(tampered))
    assert receipt_mod.verify_receipt_id(tampered) is True          # content hash still passes
    out = receipt_mod.reproduce_receipt(r["receipt_id"], replay=False)
    assert out["status"] == "MISMATCH"                              # but verdict integrity catches it


def test_replay_unresolvable_data_returns_cannot_reproduce(monkeypatch, tmp_path):
    from penrose import receipt as receipt_mod
    from penrose.data import client as dataclient
    from penrose.data.contract import DataBundle

    r = _open_replay_receipt(tmp_path, monkeypatch)
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda: DataBundle(series={}))

    out = receipt_mod.reproduce_receipt(r["receipt_id"])
    assert out["status"] == "CANNOT REPRODUCE"
    assert out["series"] == ["us_equity_spy_stooq", "us_equity_qqq_stooq"]
    assert "Traceback" not in out["reason"]


def test_replay_detects_hand_edited_stat_mismatch(monkeypatch, tmp_path):
    from penrose import receipt as receipt_mod
    from penrose.data import client as dataclient

    bundle = _bundle()
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda: bundle)
    r = _open_replay_receipt(tmp_path, monkeypatch, bundle)
    path = receipt_mod.receipt_path(r["receipt_id"])
    edited = json.loads(path.read_text())
    edited["VERDICT"]["deflating_stat_block"]["dsr"] = (
        float(edited["VERDICT"]["deflating_stat_block"].get("dsr") or 0.0) + 0.25
    )
    path.write_text(json.dumps(edited))

    out = receipt_mod.reproduce_receipt(r["receipt_id"])
    assert out["status"] == "MISMATCH"
    assert "dsr" in out["diffs"]


def test_reproduce_no_replay_integrity_only(monkeypatch, tmp_path):
    from penrose import cli
    from penrose import receipt as receipt_mod
    from penrose.data import client as dataclient

    r = _open_replay_receipt(tmp_path, monkeypatch)
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda: DataBundle(series={}))

    out = receipt_mod.reproduce_receipt(r["receipt_id"], replay=False)
    assert out["status"] == "REPRODUCED"
    assert cli.main(["reproduce", r["receipt_id"], "--no-replay"]) == 0
