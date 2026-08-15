from __future__ import annotations

import json

import pandas as pd

from penrose import config
from penrose.confirmation import confirm_run
from penrose.data.contract import DataBundle, Series


def _epoch(epoch_id="e1", start="2024-01-01", end="2024-12-31", **extra):
    return {"epoch_id": epoch_id, "start": start, "end": end, **extra}


def _row(claim_id="c1", *, pipeline_spec=True, periods=None):
    row = {
        "claim_id": claim_id,
        "raw_hypothesis_id": f"raw-{claim_id}",
        "raw": {"statement": "candidate", "strategy_class": "x"},
        "admitted": True,
        "data_provenance": {"periods": periods or [
            {"start": "2020-01-01", "end": "2021-01-01"}]},
    }
    if pipeline_spec:
        row["pipeline_spec"] = {
            "claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign",
        }
    return row


def _archive(tmp_path, run_id, rows):
    root = tmp_path / "syntheses" / run_id
    root.mkdir(parents=True)
    for index, row in enumerate(rows, 1):
        if not str(row.get("claim_id", "")).startswith(f"{run_id}-c"):
            row["claim_id"] = f"{run_id}-c{index:03d}"
    # Migration: power fixtures supply the discovery effect; the reserve never estimates its own delta.
    (root / "manifest.json").write_text(json.dumps({
        "status": "complete", "generation_budget": len(rows),
        "candidates_generated": len(rows),
        "dream_run_id": run_id, "synthesis_run_id": run_id,
        "source_type": "synthesized_hypothesis", "artifact_dir": str(root),
        "pipeline_run": {"decisions": [
            {"claim_id": row["claim_id"], "verdict": "watch", "holdout_sharpe": 2.0} for row in rows]},
    }))
    (root / "candidates.normalized.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    from penrose import __version__
    from penrose.synthesize import SHORTLIST_RULE
    (root / "confirmation_shortlist.json").write_text(json.dumps({
        "schema_version": 1, "rule": SHORTLIST_RULE, "engine_version": __version__,
        "run_id": run_id,
        "candidates": [
            {"claim_id": row["claim_id"], "discovery_verdict": "watch",
             "decision_id": None, "shortlisted": True} for row in rows],
        "decision_ids_consulted": [], "derived_post_hoc": False,
        "generated_at": "2026-07-13T00:00:00+00:00",
    }))
    (root / "source.md").write_text("# frozen synthesis")
    return root


def _configure(tmp_path, monkeypatch, rows, epochs, run_id="run-power"):
    root = _archive(tmp_path, run_id, rows)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "reserve", "epochs": epochs,
    })
    return root


def _bundle(start, end, n):
    index = pd.date_range(start, periods=n, freq="D")
    return DataBundle(
        series={"reserve": Series("reserve", pd.Series(range(n), index=index), "reserve", "x")},
        requested_window=(start, end),
    )


def _fake_referee(monkeypatch):
    from penrose.pipeline import confirmation_eval
    called = []

    # Migration: run_source encoded the removed P7 replay; the invariant is a single full-window evaluator call.
    def evaluate(claim, _bundle, _epoch, *, denominator, discovery_decision, context):
        called.append(claim.claim_id)
        return {"status": "confirmed", "executed_spec": claim.data_provenance["formulaic_signal_spec"],
                "search_denominator": denominator, "discovery_sharpe": discovery_decision["holdout_sharpe"]}

    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    return called


def test_unconfigured_reserve_is_cannot_confirm(tmp_path, monkeypatch):
    root = _configure(tmp_path, monkeypatch, [_row()], [], "run-empty-reserve")

    result = confirm_run("run-empty-reserve")

    assert result["status"] == "cannot_confirm"
    assert result["status"] != "refused"
    assert result["adequate_epochs"] == 0
    assert result["candidates"] == 1
    assert not (root / "confirmation_locks").exists()


def test_invalid_declared_observation_floor_refuses_before_reserve_access(tmp_path, monkeypatch):
    for value in (None, 0, -1):
        epoch = _epoch()
        if value is not None:
            epoch["min_effective_obs"] = value
        run_id = f"run-invalid-contract-{value}"
        _configure(tmp_path, monkeypatch, [_row()], [epoch], run_id)

        result = confirm_run(run_id)

        # A declared-thin epoch must be rejected before confirmation fetches or burns it.
        assert result["status"] == "cannot_confirm"


def test_dsr_raw_bar_floor_rejects_a_declared_thin_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DSR_DECISION",
                        {**config.DSR_DECISION, "min_oos_bars": 30})
    root = _configure(tmp_path, monkeypatch, [_row()],
                      [_epoch(min_effective_obs=29)], "run-declared-thin")

    result = confirm_run("run-declared-thin")

    # Declared reserve adequacy is a pre-burn invariant, independent of evaluator HAC power.
    assert result["status"] == "cannot_confirm"


def test_shortlist_may_share_one_adequate_epoch(tmp_path, monkeypatch):
    floor = config.DSR_DECISION["min_oos_bars"]
    rows = [_row("c1"), _row("c2")]
    rows[0]["raw"]["strategy_class"] = "family-a"
    rows[1]["raw"]["strategy_class"] = "family-b"
    root = _configure(
        tmp_path, monkeypatch, rows,
        [_epoch(min_effective_obs=floor)], "run-too-few-epochs")
    from penrose.data import client as dataclient
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end, 1600))
    called = _fake_referee(monkeypatch)

    result = confirm_run("run-too-few-epochs")

    # The reusable reserve ledger replaces the old one-epoch-per-candidate gate.
    assert result["status"] == "complete"
    assert len(called) == 2


def test_measured_thin_bundle_is_underpowered_before_single_use_burn(tmp_path, monkeypatch):
    floor = config.DSR_DECISION["min_oos_bars"]
    root = _configure(tmp_path, monkeypatch, [_row()],
                      [_epoch(min_effective_obs=floor)], "run-measured-thin")
    from penrose.data import client as dataclient
    from penrose.pipeline import confirmation_eval
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end, floor - 1))
    # A raw reserve that is definitely too thin must not be burned merely to report that fact.
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate",
                        lambda claim, *_args, **_kwargs: {"status": "underpowered", "executed_spec": claim.data_provenance["formulaic_signal_spec"], "min_detectable_annual_sharpe": 2.0})

    result = confirm_run("run-measured-thin")

    assert result["status"] == "underpowered"
    assert result["holdout_consumed"] is False
    assert not (root / "confirmation_locks" / "e1.lock").exists()


def test_adequate_declared_and_loaded_epoch_passes_power_gate(tmp_path, monkeypatch):
    floor = config.DSR_DECISION["min_oos_bars"]
    _configure(tmp_path, monkeypatch, [_row()],
               [_epoch(min_effective_obs=floor)], "run-power-pass")
    from penrose.data import client as dataclient
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end, 1600))
    called = _fake_referee(monkeypatch)

    result = confirm_run("run-power-pass")

    assert result["status"] == "complete"
    assert called == ["run-power-pass-c001-confirm-e1"]


def test_firewall_and_frozen_spec_failures_remain_refused(tmp_path, monkeypatch):
    floor = config.DSR_DECISION["min_oos_bars"]
    _configure(
        tmp_path, monkeypatch,
        [_row(periods=[{"start": "2024-01-01", "end": "2024-02-01"}])],
        [_epoch(min_effective_obs=floor)], "run-firewall-refused")
    result = confirm_run("run-firewall-refused")
    assert result["status"] == "refused"

    _configure(tmp_path, monkeypatch, [_row(pipeline_spec=False)],
               [_epoch(min_effective_obs=floor)], "run-spec-refused")
    result = confirm_run("run-spec-refused")
    assert result["status"] == "refused"
    assert result["reason"] == "no_frozen_spec_for_candidate"
