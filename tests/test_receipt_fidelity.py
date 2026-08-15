from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series


def _snapshot_tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    out: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        out[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _claim() -> Claim:
    claim = Claim(
        claim_id="receipt-fidelity-holdout",
        statement="A deterministic predictor forecasts the next monthly target.",
        mechanism="predictive relation",
        scope="unit test",
        horizon="1 month",
        source_id="receipt-fidelity-src",
        source_span="Table 1 reports a predictive relation.",
        claimed_metric_quote="t-stat above 2",
        applicable_strategy_class="predictive_regression",
        search_cohort_id="receipt-fidelity-cohort",
        search_denominator=11,
        sample_period={"start": "2000-01-01", "end": "2010-01-01"},
    )
    claim.resolved_claim_type = "predictive_regression"
    return claim


def _spec() -> dict:
    return {
        "_claim_id": "receipt-fidelity-holdout",
        "claim_type": "predictive_regression",
        "inputs": ["receipt_fidelity_x_stooq", "receipt_fidelity_y_stooq"],
        "predictor": "receipt_fidelity_x_stooq",
        "target": "receipt_fidelity_y_stooq",
        "sample_period": {"start": "2000-01-01", "end": "2010-01-01"},
        "binding_provenance": {
            "predictor": {
                "series": "receipt_fidelity_x_stooq",
                "why": "deterministic Stooq-like test input",
                "score": 1.0,
            },
            "target": {
                "series": "receipt_fidelity_y_stooq",
                "why": "deterministic Stooq-like test input",
                "score": 1.0,
            },
        },
        "signal_logic": "predictive_regression: no trading overlay",
        "kill_criterion": "deflated predictive statistic fails",
    }


def _bundle() -> DataBundle:
    rng = np.random.default_rng(123)
    n = 240
    idx = pd.date_range("2000-01-01", periods=n, freq="MS", tz="UTC")
    x = rng.normal(size=n)
    noise = rng.normal(scale=0.3, size=n)
    y = np.empty(n)
    y[1:] = 0.3 * x[:-1] + noise[1:]
    y[0] = noise[0]
    return DataBundle(
        series={
            "receipt_fidelity_x_stooq": Series(
                "receipt_fidelity_x_stooq",
                pd.Series(x, index=idx),
                "stooq-csv:receipt-fidelity-x",
                "unit",
            ),
            "receipt_fidelity_y_stooq": Series(
                "receipt_fidelity_y_stooq",
                pd.Series(y, index=idx),
                "stooq-csv:receipt-fidelity-y",
                "unit",
            ),
        },
        requested_window=("2000-01-01", "2019-12-01"),
    )


def test_real_receipt_replay_reapplies_cost_cohort_denominator_and_stored_holdout(
    monkeypatch,
    tmp_path,
):
    from penrose import config
    from penrose import receipt as receipt_mod
    from penrose.data import client as dataclient
    from penrose.pipeline import p7_backtest
    from penrose.pipeline import run as runmod

    bundle = _bundle()
    claim = _claim()
    spec = _spec()
    cost_frac = 0.0017
    holdout_outcome = {"holdout_sharpe": 1.0, "holdout_psr": 0.99, "nbars": 48}

    pre = runmod.replay_reconstruction_spec(
        spec, claim, bundle, cost_frac=cost_frac, holdout_outcome={}
    )["decision"]
    final = runmod.replay_reconstruction_spec(
        spec, claim, bundle, cost_frac=cost_frac, holdout_outcome=holdout_outcome
    )["decision"]
    assert pre.verdict == "watch"
    assert final.verdict == "research-supported"

    holdout_dir = tmp_path / ".holdout"
    (holdout_dir / "locks").mkdir(parents=True)
    (holdout_dir / "locks" / "existing.lock").write_text("already burned\n")
    before_holdout = _snapshot_tree(holdout_dir)
    monkeypatch.setattr(config, "HOLDOUT_DIR", holdout_dir)
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda: bundle)

    def reserve_must_not_be_consulted(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("receipt replay must not consult or burn the live holdout reserve")

    monkeypatch.setattr(p7_backtest, "final_holdout_eval", reserve_must_not_be_consulted)

    receipt = receipt_mod.build_receipt(
        claim=claim,
        decision=final,
        rec={"claim_id": claim.claim_id, "stages": {"holdout": holdout_outcome}},
        spec=spec,
        provenance={
            "data_domain": "equities",
            "datasets": ["receipt_fidelity_x_stooq", "receipt_fidelity_y_stooq"],
        },
        bundle=bundle,
        run_log={"cost_frac": cost_frac},
    )
    receipt_mod.write_receipt(receipt)

    reconstruction = receipt["RECONSTRUCTION"]
    assert reconstruction["cost_frac"] == cost_frac
    assert reconstruction["cost_frac_source"] == "run_log.cost_frac"
    assert reconstruction["search_cohort_id"] == "receipt-fidelity-cohort"
    assert reconstruction["search_denominator"] == 11
    assert reconstruction["pre_holdout_verdict"] == "watch"
    assert reconstruction["holdout_consumed"] is True
    assert reconstruction["holdout_outcome"] == holdout_outcome

    out = receipt_mod.replay_receipt(receipt["receipt_id"])

    assert out["status"] == "REPRODUCED"
    assert out["verdict"] == final.verdict
    assert out["stats"]["dsr"] == final.metrics["dsr"]
    assert out["stats"]["edge_t"] == final.metrics["edge_t"]
    assert out["stats"]["holdout"] == holdout_outcome
    assert _snapshot_tree(holdout_dir) == before_holdout


def test_incomplete_receipt_replay_degrades_to_integrity_only(monkeypatch, tmp_path):
    from penrose import config
    from penrose import receipt as receipt_mod
    from penrose.pipeline import run as runmod

    bundle = _bundle()
    claim = _claim()
    spec = _spec()
    final = runmod.replay_reconstruction_spec(
        spec,
        claim,
        bundle,
        cost_frac=0.0017,
        holdout_outcome={"holdout_sharpe": 1.0, "holdout_psr": 0.99, "nbars": 48},
    )["decision"]
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    receipt = receipt_mod.build_receipt(
        claim=claim,
        decision=final,
        spec=spec,
        provenance={"data_domain": "equities"},
        bundle=bundle,
        cost_frac=0.0017,
    )
    del receipt["RECONSTRUCTION"]["holdout_outcome"]
    receipt["receipt_id"] = receipt_mod.sha256_json({
        "CLAIM": receipt["CLAIM"],
        "RECONSTRUCTION": receipt["RECONSTRUCTION"],
        "data_fingerprint": receipt["REPRODUCTION"]["data_fingerprint"],
        "version": receipt["REPRODUCTION"]["penrose_version"],
    })
    receipt_mod.write_receipt(receipt)

    out = receipt_mod.replay_receipt(receipt["receipt_id"])

    assert out["status"] == "REPRODUCED"
    assert out["mode"] == "integrity-only"
    assert "full replay attestation requires receipt fidelity fields" in out["reason"]
