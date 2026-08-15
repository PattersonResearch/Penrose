from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from penrose import config
from penrose.data.contract import DataBundle, Series

# Confirmation confirms discovery survivors only --
# confirm_run() requires a completed discovery run AND a preregistered shortlist (discovery
# verdict == "watch"), never every structurally-admitted candidate.


def _epoch(epoch_id="e1", start="2024-01-01", end="2024-12-31", **extra):
    return {"epoch_id": epoch_id, "start": start, "end": end,
            "min_effective_obs": config.DSR_DECISION["min_oos_bars"], **extra}


def _bundle(start, end, n=1600):
    # Confirmation-ready fixtures need the real pre-burn power floor.
    index = pd.date_range(start, periods=n, freq="D")
    return DataBundle(
        series={"reserve": Series("reserve", pd.Series(range(n), index=index), "reserve", "x")},
        requested_window=(start, end),
    )


def _row(claim_id="c1", pipeline_spec=None, **extra):
    row = {"claim_id": claim_id, "raw_hypothesis_id": f"raw-{claim_id}",
           "raw": {"statement": "candidate", "strategy_class": "x"},
           "admitted": True, **extra}
    row.setdefault("pipeline_spec", pipeline_spec or {
        "claim_type": "formulaic_signal", "signal": "price(sig)",
        "trade_series": "trade", "position_map": "sign"})
    row.setdefault("data_provenance", {
        "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    return row


def _strict_shortlist(run_id, candidates, *, derived_post_hoc=False):
    from penrose import __version__
    from penrose.synthesize import SHORTLIST_RULE
    normalized = []
    for item in candidates:
        item = dict(item)
        item["decision_id"] = None
        normalized.append(item)
    return {
        "schema_version": 1, "rule": SHORTLIST_RULE, "engine_version": __version__,
        "run_id": run_id, "candidates": normalized, "decision_ids_consulted": [],
        "derived_post_hoc": derived_post_hoc,
        "generated_at": "2026-07-13T00:00:00+00:00",
    }


def _archive(tmp_path, run_id, rows, *, status="complete", shortlist=None,
            pipeline_run_decisions=None):
    root = tmp_path / "syntheses" / run_id
    root.mkdir(parents=True)
    mapping = {}
    for index, row in enumerate(rows, 1):
        old_id = row.get("claim_id")
        new_id = (old_id if str(old_id or "").startswith(f"{run_id}-c")
                  else f"{run_id}-c{index:03d}")
        mapping[old_id] = new_id
        row["claim_id"] = new_id
    if shortlist is not None:
        shortlist = json.loads(json.dumps(shortlist))
        for item in shortlist.get("candidates", []):
            item["claim_id"] = mapping.get(item.get("claim_id"), item.get("claim_id"))
        shortlist = _strict_shortlist(
            run_id, shortlist.get("candidates", []),
            derived_post_hoc=bool(shortlist.get("derived_post_hoc", False)))
    if pipeline_run_decisions is not None:
        pipeline_run_decisions = json.loads(json.dumps(pipeline_run_decisions))
        for item in pipeline_run_decisions:
            item["claim_id"] = mapping.get(item.get("claim_id"), item.get("claim_id"))
            if item.get("verdict") == "watch":
                item.setdefault("holdout_sharpe", 2.0)  # A watch fixture must carry a frozen effect.
    elif shortlist is not None:
        # Migration: shortlisted fixtures retain the frozen discovery effect consumed by confirmation power.
        pipeline_run_decisions = [
            {"claim_id": item["claim_id"], "verdict": item["discovery_verdict"], "holdout_sharpe": 2.0}
            for item in shortlist["candidates"]
        ]
    manifest = {"status": status, "generation_budget": max(len(rows), 1),
               "candidates_generated": max(len(rows), 1),
               "dream_run_id": run_id, "synthesis_run_id": run_id,
               "source_type": "synthesized_hypothesis", "artifact_dir": str(root)}
    if pipeline_run_decisions is not None:
        manifest["pipeline_run"] = {"decisions": pipeline_run_decisions}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "candidates.normalized.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    (root / "source.md").write_text("# frozen synthesis (untrusted shared prose)")
    if shortlist is not None:
        (root / "confirmation_shortlist.json").write_text(json.dumps(shortlist))
    return root


def _configure(tmp_path, monkeypatch, *, n_epochs=1):
    from penrose import config
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    # 2024+ windows deliberately do not intersect _row()'s default data_provenance period
    # (2020-01-01..2021-01-01) -- the reserve firewall must never overlap discovery's own data.
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "reserve",
        "epochs": [_epoch(f"e{i}", f"{2024 + i}-01-01", f"{2024 + i}-12-31") for i in range(n_epochs)],
    })


def _fresh_canonical_run(tmp_path, monkeypatch, run_id, *, direction="positive"):
    from penrose import synthesize
    from penrose.pipeline import run as runmod

    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    graph_nodes = [{
        "node_id": "m1",
        "level": "cross_family_mechanism",
        "data_provenance": {
            "periods": [{"start": "2020-01-01", "end": "2021-01-01"}],
            "data_domains": ["test"],
            "datasets": ["edge_series"],
        },
    }]
    monkeypatch.setattr(synthesize, "build_files", lambda: {"nodes": graph_nodes})
    monkeypatch.setattr(
        synthesize, "capability_manifest",
        lambda: {"series": ["edge_series"], "catalog_available": True,
                 "trusted_strategy_classes": [], "cost_provenance": "measured",
                 "minimum_oos_trades": 30},
    )
    spec = {
        "signal": "zscore(edge_series, 20)",
        "trade_series": "edge_series",
        "position_map": "sign",
    }
    if direction is not None:
        spec["expected_direction"] = direction
    raw_candidate = {
        "statement": "candidate one", "mechanism": "m", "scope": "s",
        "horizon": "1d", "falsifier": "mean net return is not in the declared direction",
        "strategy_class": "x", "candidate_class": "testable_now",
        "inspired_by": ["m1"], "spec": spec,
    }
    monkeypatch.setattr(
        synthesize, "generate",
        lambda n, corpus, caps, *, seed: (
            [raw_candidate],
            {"model": "x", "prompt_hash": "h", "generation_seed": seed,
             "in_tokens": 1, "out_tokens": 1, "cost_usd": 0.0},
        ),
    )
    monkeypatch.setattr(
        runmod, "run_source",
        lambda source, **kwargs: {
            "decisions": [{
                "claim_id": kwargs["claims_override"][0].claim_id,
                "verdict": "watch",
                "kill_reason": None,
                "oos_sharpe": 0.7,
            }]
        },
    )
    return synthesize.run_synthesis(n=1, generate_only=False, run_id=run_id)


# --------------------------------------------------------------------------------------------- #
# status gate
# --------------------------------------------------------------------------------------------- #

def test_generated_only_manifest_is_refused(tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    _archive(tmp_path, "run-go", [_row()], status="generated_only")
    _configure(tmp_path, monkeypatch)

    result = confirm_run("run-go")
    assert result["status"] == "refused"
    assert result["reason"] == "confirmation requires a completed discovery run"


def test_no_admitted_candidates_manifest_is_refused(tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    _archive(tmp_path, "run-none", [_row()], status="no_admitted_candidates")
    _configure(tmp_path, monkeypatch)

    result = confirm_run("run-none")
    assert result["status"] == "refused"
    assert result["reason"] == "confirmation requires a completed discovery run"


# --------------------------------------------------------------------------------------------- #
# shortlist gating: discovery-killed candidates never reach confirmation, never consume an epoch
# --------------------------------------------------------------------------------------------- #

def test_admitted_but_discovery_killed_candidate_is_not_shortlisted_and_consumes_no_epoch(
        tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    rows = [_row(claim_id="killed-1"), _row(claim_id="survivor-1")]
    shortlist = {
        "rule": "iff watch", "candidates": [
            {"claim_id": "killed-1", "discovery_verdict": "kill", "decision_id": "d-killed-1",
             "shortlisted": False},
            {"claim_id": "survivor-1", "discovery_verdict": "watch", "decision_id": "d-survivor-1",
             "shortlisted": True},
        ],
    }
    # deliberately configure only ONE epoch: if the killed candidate wrongly consumed a slot,
    # zip() would starve the survivor of its epoch or the "not enough epochs" refusal would fire.
    _archive(tmp_path, "run-mixed", rows, shortlist=shortlist)
    _configure(tmp_path, monkeypatch, n_epochs=1)

    import yaml
    from penrose.data import client as dataclient
    from penrose.pipeline import confirmation_eval

    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end))
    invoked_claim_ids = []

    # Migration: shortlist attestation now reaches the dedicated evaluator, not run_source/P7.
    def fake_evaluate(claim, _bundle, _epoch, **_kwargs):
        invoked_claim_ids.append(claim.claim_id)
        return {"status": "confirmed", "executed_spec": claim.data_provenance["formulaic_signal_spec"]}
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", fake_evaluate)

    result = confirm_run("run-mixed")
    assert result["status"] == "complete", result
    assert len(result["candidate_results"]) == 1
    assert invoked_claim_ids == ["run-mixed-c002-confirm-e0"]  # only the survivor ran


def test_empty_shortlist_is_a_clean_refusal_not_an_error(tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    shortlist = {"rule": "iff watch", "candidates": [
        {"claim_id": "c1", "discovery_verdict": "kill", "decision_id": "d1", "shortlisted": False},
    ]}
    _archive(tmp_path, "run-empty", [_row()], shortlist=shortlist)
    _configure(tmp_path, monkeypatch)

    result = confirm_run("run-empty")
    assert result == {
        "status": "refused", "reason": "no discovery survivors to confirm",
        "holdout_consumed": False,
    }


def test_watch_candidate_is_shortlisted_and_confirms_with_full_original_denominator(
        tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    shortlist = {"rule": "iff watch", "candidates": [
        {"claim_id": "c1", "discovery_verdict": "watch", "decision_id": "d1", "shortlisted": True},
    ]}
    _archive(tmp_path, "run-watch", [_row(claim_id="c1")], shortlist=shortlist)
    _configure(tmp_path, monkeypatch)
    # generation_budget / candidates_generated left at max(len(rows), 1) = 1 by _archive, so the
    # whole_search denominator carried into the confirmation claim is the full original count.

    import yaml
    from penrose.data import client as dataclient
    from penrose.pipeline import confirmation_eval

    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end))
    seen_denominator = {}

    # Migration: denominator is consumed by the full-window evaluator, not a pipeline claim replay.
    def fake_evaluate(claim, _bundle, _epoch, *, denominator, **_kwargs):
        seen_denominator["value"] = denominator
        return {"status": "confirmed", "executed_spec": claim.data_provenance["formulaic_signal_spec"]}
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", fake_evaluate)

    result = confirm_run("run-watch")
    assert result["status"] == "complete"
    assert result["whole_search_denominator"] == 1
    # The predeclared reusable-reserve capacity applies from the first access.
    assert seen_denominator["value"] == 20


@pytest.mark.parametrize("attack", ["foreign_only", "unadmitted", "kill_flipped"])
def test_loaded_shortlist_semantic_attacks_refuse_with_zero_effects(
        tmp_path, monkeypatch, attack):
    from penrose.confirmation import confirm_run
    from penrose.data import client as dataclient

    run_id = f"shortlist-{attack}"
    rows = [_row(claim_id="admitted")]
    if attack == "unadmitted":
        rows.append(_row(claim_id="not-admitted", admitted=False))
    shortlist = {"candidates": [
        {"claim_id": "admitted", "discovery_verdict": "watch",
         "decision_id": None, "shortlisted": True},
    ]}
    decisions = None
    if attack == "kill_flipped":
        decisions = [{"claim_id": "admitted", "verdict": "kill"}]
    root = _archive(
        tmp_path, run_id, rows, shortlist=shortlist,
        pipeline_run_decisions=decisions)
    payload = json.loads((root / "confirmation_shortlist.json").read_text())
    if attack == "foreign_only":
        payload["candidates"][0]["claim_id"] = "foreign-run-c001"
    elif attack == "unadmitted":
        payload["candidates"] = [{
            "claim_id": rows[1]["claim_id"], "discovery_verdict": "watch",
            "decision_id": None, "shortlisted": True,
        }]
    (root / "confirmation_shortlist.json").write_text(json.dumps(payload))
    _configure(tmp_path, monkeypatch)
    fetches = []
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda **kwargs: fetches.append(kwargs))
    before = {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }

    result = confirm_run(run_id)

    after = {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }
    assert result["status"] == "refused"
    assert "confirmation_shortlist.json is invalid" in result["reason"]
    assert fetches == []
    assert after == before
    assert not (root / "confirmation_results").exists()
    assert not (root / "confirmation_locks").exists()
    assert not (root / "confirmation_failures").exists()


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test_shortlist_schema_version_rejects_bool_and_float_aliases_zero_effect(
        tmp_path, monkeypatch, schema_version):
    from penrose.confirmation import confirm_run
    from penrose.data import client as dataclient

    run_id = "shortlist-schema-type"
    root = _archive(tmp_path, run_id, [_row()], shortlist={"candidates": [
        {"claim_id": "c1", "discovery_verdict": "watch",
         "decision_id": None, "shortlisted": True},
    ]})
    path = root / "confirmation_shortlist.json"
    payload = json.loads(path.read_text())
    payload["schema_version"] = schema_version
    path.write_text(json.dumps(payload))
    _configure(tmp_path, monkeypatch)
    fetches = []
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda **kwargs: fetches.append(kwargs))
    before = path.read_bytes()

    result = confirm_run(run_id)

    assert result["status"] == "refused"
    assert "schema_version must be 1" in result["reason"]
    assert fetches == []
    assert path.read_bytes() == before
    assert not (root / "confirmation_results").exists()
    assert not (root / "confirmation_locks").exists()


# --------------------------------------------------------------------------------------------- #
# legacy derivation: complete run, no shortlist file on disk
# --------------------------------------------------------------------------------------------- #

def test_legacy_complete_run_derives_shortlist_and_freezes_it(tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    rows = [_row(claim_id="c1"), _row(claim_id="c2")]
    pipeline_decisions = [
        {"claim_id": "c1", "verdict": "watch", "kill_reason": None},
        {"claim_id": "c2", "verdict": "kill", "kill_reason": "in_sample_only"},
    ]
    root = _archive(tmp_path, "run-legacy", rows, pipeline_run_decisions=pipeline_decisions)
    _configure(tmp_path, monkeypatch)

    shortlist_path = root / "confirmation_shortlist.json"
    assert not shortlist_path.exists()

    import yaml
    from penrose.data import client as dataclient
    from penrose.pipeline import run as runmod

    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end))

    def fake_run(source, **kwargs):
        claim = kwargs["claims_override"][0]
        specs_dir = config.MODULES / "_specs"
        specs_dir.mkdir(parents=True, exist_ok=True)
        (specs_dir / f"{claim.claim_id}.yaml").write_text(
            yaml.safe_dump(claim.data_provenance["formulaic_signal_spec"]))
        return {"decisions": []}
    monkeypatch.setattr(runmod, "run_source", fake_run)

    result = confirm_run("run-legacy")
    assert result["status"] == "complete"
    assert result["pre_registration"] == {
        "status": "derived_post_hoc", "sha256": None}
    assert len(result["candidate_results"]) == 1   # only c1 (watch) confirmed, not c2 (kill)

    assert shortlist_path.exists()
    written = json.loads(shortlist_path.read_text())
    assert written["derived_post_hoc"] is True
    by_claim = {c["claim_id"]: c for c in written["candidates"]}
    assert by_claim["run-legacy-c001"]["shortlisted"] is True
    assert by_claim["run-legacy-c002"]["shortlisted"] is False


def test_legacy_derivation_is_stable_across_two_confirm_attempts(tmp_path, monkeypatch):
    """Second confirm_run call (e.g. after a mid-run failure) must not re-derive a different
    shortlist; the create-once file is revalidated against discovery evidence each time."""
    from penrose.confirmation import _load_or_derive_shortlist

    rows = [_row(claim_id="c1")]
    pipeline_decisions = [{"claim_id": "c1", "verdict": "watch", "kill_reason": None}]
    root = _archive(tmp_path, "run-legacy-2x", rows, pipeline_run_decisions=pipeline_decisions)
    manifest = json.loads((root / "manifest.json").read_text())

    first, err1 = _load_or_derive_shortlist(root, "run-legacy-2x", manifest, rows)
    assert err1 is None
    second, err2 = _load_or_derive_shortlist(root, "run-legacy-2x", manifest, rows)
    assert err2 is None
    assert first == second


def test_legacy_run_with_unrecoverable_verdicts_refuses_naming_what_is_missing(tmp_path, monkeypatch):
    """No shortlist file AND no manifest.pipeline_run.decisions -- never guess."""
    from penrose.confirmation import confirm_run

    _archive(tmp_path, "run-unrecoverable", [_row(claim_id="c1")])  # no pipeline_run_decisions
    _configure(tmp_path, monkeypatch)

    result = confirm_run("run-unrecoverable")
    assert result["status"] == "refused"
    assert "not recoverable" in result["reason"]
    assert "run-unrecoverable-c001" in result["reason"]


# --------------------------------------------------------------------------------------------- #
# fresh discovery completion writes the shortlist artifact (synthesize.run_synthesis)
# --------------------------------------------------------------------------------------------- #

def test_run_synthesis_writes_confirmation_shortlist_at_discovery_completion(tmp_path, monkeypatch):
    from penrose import config, synthesize
    from penrose.pipeline import run as runmod

    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)

    graph_nodes = [{"node_id": "m1", "level": "cross_family_mechanism", "data_provenance": {}}]
    monkeypatch.setattr(synthesize, "build_files", lambda: {"nodes": graph_nodes})
    monkeypatch.setattr(synthesize, "capability_manifest",
                        lambda: {"series": ["edge_series"], "trusted_strategy_classes": [],
                                 "cost_provenance": "measured", "minimum_oos_trades": 30})

    raw_candidate = {
        "statement": "candidate one", "mechanism": "m", "scope": "s", "horizon": "1d",
        "strategy_class": "x", "candidate_class": "testable_now", "inspired_by": ["m1"],
        # W4: executable contract only -- signal/trade_series/position_map.
        "spec": {"signal": "zscore(edge_series, 20)", "trade_series": "edge_series",
                 "position_map": "sign", "expected_direction": "positive"},
    }
    monkeypatch.setattr(
        synthesize, "generate",
        lambda n, corpus, caps, *, seed: ([raw_candidate], {"model": "x", "prompt_hash": "h",
                                                             "generation_seed": seed, "in_tokens": 1,
                                                             "out_tokens": 1, "cost_usd": 0.0}))

    def fake_run_source(source, **kwargs):
        claims = kwargs["claims_override"]
        return {"decisions": [{"claim_id": c.claim_id, "verdict": "watch",
                              "kill_reason": None, "oos_sharpe": 0.7}
                              for c in claims]}
    monkeypatch.setattr(runmod, "run_source", fake_run_source)

    manifest = synthesize.run_synthesis(n=1, generate_only=False, run_id="shortlist-fresh")

    assert manifest["status"] == "complete"
    shortlist_path = Path(manifest["artifact_dir"]) / "confirmation_shortlist.json"
    assert shortlist_path.exists()
    shortlist = json.loads(shortlist_path.read_text())
    assert shortlist["derived_post_hoc"] is False
    assert shortlist["rule"] == synthesize.SHORTLIST_RULE
    assert len(shortlist["candidates"]) == 1
    assert shortlist["candidates"][0]["discovery_verdict"] == "watch"
    assert shortlist["candidates"][0]["shortlisted"] is True
    assert shortlist["candidates"][0]["decision_id"] is None  # no real decisions.jsonl in this test
    pre_registration_path = Path(manifest["artifact_dir"]) / "pre_registration.json"
    assert pre_registration_path.exists()
    pre_registration = json.loads(pre_registration_path.read_text())
    assert pre_registration["candidates"][0]["expected_direction"] == "positive"
    assert pre_registration["candidates"][0]["discovery_effect"] == {
        "field": "oos_sharpe", "value": 0.7}
    assert manifest["pre_registration_sha256"] == hashlib.sha256(
        pre_registration_path.read_bytes()).hexdigest()


def test_post_discovery_spec_edit_refuses_without_slot_mint_or_holdout_consumption(
        tmp_path, monkeypatch):
    from penrose import confirmation
    from penrose.confirmation import confirmation_attempt_summary, confirm_run
    from penrose.data import client as dataclient

    manifest = _fresh_canonical_run(tmp_path, monkeypatch, "canonical-tamper")
    root = Path(manifest["artifact_dir"])
    normalized_path = root / "candidates.normalized.jsonl"
    row = json.loads(normalized_path.read_text())
    row["pipeline_spec"]["signal"] = "price(edge_series)"
    normalized_path.chmod(0o600)
    normalized_path.write_text(json.dumps(row) + "\n")
    _configure(tmp_path, monkeypatch)
    fetches = []
    mints = []
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda **kwargs: fetches.append(kwargs))
    monkeypatch.setattr(
        confirmation, "_mint_confirmation_access",
        lambda *args, **kwargs: mints.append((args, kwargs)),
    )

    result = confirm_run("canonical-tamper")

    assert result["status"] == "refused"
    assert result["reason"] == "pre_registration_divergence"
    assert result["holdout_consumed"] is False
    assert fetches == []
    assert mints == []
    assert confirmation_attempt_summary(
        config.SYNTHESIS_ARCHIVES, _epoch("e0", "2024-01-01", "2024-12-31")
    )["attempts_used"] == 0
    assert not (root / "confirmation_locks").exists()


def test_matching_pre_registration_proceeds_and_ledger_is_anchored_before_mint(
        tmp_path, monkeypatch):
    from penrose import confirmation
    from penrose.confirmation import confirmation_attempt_summary, confirm_run
    from penrose.data import client as dataclient
    from penrose.generation_archive import validate_archive
    from penrose.pipeline import confirmation_eval

    manifest = _fresh_canonical_run(tmp_path, monkeypatch, "canonical-match")
    root = Path(manifest["artifact_dir"])
    _configure(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(
        dataclient, "fetch_bundle",
        lambda start, end, **kwargs: _bundle(start, end, n=9000),
    )
    monkeypatch.setattr(
        confirmation_eval, "confirmation_evaluate",
        lambda claim, bundle, epoch, **kwargs: {
            "status": "confirmed",
            "executed_spec": claim.data_provenance["formulaic_signal_spec"],
            "pre_registered_direction": kwargs["expected_direction"],
            "pre_registration_status": kwargs["pre_registration_status"],
        },
    )
    original_mint = confirmation._mint_confirmation_access
    ledger_seen_at_mint = []

    def mint_after_ledger(reserve, epoch_id):
        summary = confirmation_attempt_summary(
            config.SYNTHESIS_ARCHIVES,
            _epoch(epoch_id, "2024-01-01", "2024-12-31"),
        )
        ledger_seen_at_mint.append(summary["entries"][-1]["frozen"])
        return original_mint(reserve, epoch_id)

    monkeypatch.setattr(confirmation, "_mint_confirmation_access", mint_after_ledger)

    result = confirm_run("canonical-match")

    digest = manifest["pre_registration_sha256"]
    assert result["status"] == "complete", result
    assert result["pre_registration"] == {"status": "canonical", "sha256": digest}
    assert ledger_seen_at_mint[0]["pre_registration_sha256"] == digest
    assert ledger_seen_at_mint[0]["expected_direction"] == "positive"
    archive = validate_archive(
        root,
        run_id="canonical-match",
        source_type="synthesized_hypothesis",
    )
    assert archive.latest_manifest["pre_registration_sha256"] == digest


def test_missing_direction_defaults_to_canonical_positive_at_generation(
        tmp_path, monkeypatch):
    # A formulaic strategy claim's null is "mean_net_return > 0", so an OMITTED direction is
    # frozen as the canonical "positive" default at generation (not refused, not inferred from
    # results). A post-hoc flip is still caught as pre_registration_divergence at confirm time.
    manifest = _fresh_canonical_run(
        tmp_path, monkeypatch, "canonical-missing-direction", direction=None)
    root = Path(manifest["artifact_dir"])

    assert manifest["status"] == "complete"
    prereg_path = root / "pre_registration.json"
    assert prereg_path.exists()
    prereg = json.loads(prereg_path.read_text())
    candidates = prereg.get("candidates") if isinstance(prereg, dict) else prereg
    directions = {
        str(c.get("expected_direction"))
        for c in (candidates or [])
        if isinstance(c, dict) and c.get("expected_direction") is not None
    }
    assert directions, "pre_registration froze no expected_direction"
    assert directions == {"positive"}, directions


def test_invalid_explicit_direction_refuses_canonical_pre_registration_at_generation(
        tmp_path, monkeypatch):
    # An EXPLICIT but non-canonical direction must fail closed (refuse), never be silently
    # reinterpreted to the positive default.
    manifest = _fresh_canonical_run(
        tmp_path, monkeypatch, "canonical-bad-direction", direction="sideways")
    root = Path(manifest["artifact_dir"])

    assert manifest["status"] == "pre_registration_refused"
    assert "expected_direction must explicitly be" in manifest["pre_registration_refusal"]
    assert not (root / "pre_registration.json").exists()


def test_legacy_derivation_refuses_on_manifest_ledger_verdict_divergence(tmp_path, monkeypatch):
    """Audit T-3: the manifest is mutable (_atomic_json); the decisions ledger is append-only.
    A legacy shortlist derivation where the two disagree on a discovery verdict must refuse --
    an edited manifest (e.g. kill -> watch) must not be frozen as the authoritative shortlist."""
    import json as _json
    from penrose.synthesize import build_confirmation_shortlist

    ledger = tmp_path / "decisions.jsonl"
    ledger.write_text(_json.dumps({
        "decision_id": "d-1", "claim_id": "run-c001", "verdict": "kill"}) + "\n")
    rows = [{"claim_id": "run-c001", "admitted": True,
             "pipeline_spec": {"signal": "price(x)", "trade_series": "x",
                               "position_map": "sign"}}]
    tampered_manifest_decisions = [{"claim_id": "run-c001", "verdict": "watch"}]

    import pytest
    with pytest.raises(ValueError, match="discovery verdict mismatch for run-c001"):
        build_confirmation_shortlist(
            "run", rows, tampered_manifest_decisions,
            derived_post_hoc=True, decisions_log_path=ledger)


def _complete_canonical_confirmation(
        tmp_path, monkeypatch, run_id: str, confirmation_status: str):
    from penrose.confirmation import confirm_run
    from penrose.data import client as dataclient
    from penrose.pipeline import confirmation_eval

    manifest = _fresh_canonical_run(tmp_path, monkeypatch, run_id)
    root = Path(manifest["artifact_dir"])
    _configure(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(
        dataclient,
        "fetch_bundle",
        lambda start, end, **kwargs: _bundle(start, end, n=9000),
    )

    def evaluate(claim, _bundle_value, _epoch_value, **kwargs):
        return {
            "status": confirmation_status,
            "dsr": 0.99,
            "psr": 0.995,
            "oos_sharpe": 1.25,
            "executed_spec": claim.data_provenance["formulaic_signal_spec"],
            "pre_registered_direction": kwargs["expected_direction"],
            "pre_registration_status": kwargs["pre_registration_status"],
        }

    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    result = confirm_run(run_id)
    assert result["status"] == "complete", result
    return manifest, root, result


def test_confirmed_candidate_projects_once_without_corpus_authority(tmp_path, monkeypatch):
    from penrose.confirmation import project_graduation
    from penrose.generation_archive import validate_archive

    manifest, root, _result = _complete_canonical_confirmation(
        tmp_path, monkeypatch, "graduation-confirmed", "confirmed"
    )
    graduation_path = root / "graduation.json"
    first_bytes = graduation_path.read_bytes()
    graduation = json.loads(first_bytes)
    candidate = graduation["candidates"][0]
    assert candidate == {
        "claim_id": "graduation-confirmed-c001",
        "confirmation_test_id": candidate["confirmation_test_id"],
        "confirmation_status": "confirmed",
        "disposition": "awaiting_human_p9",
    }

    queue_rows = [
        json.loads(line)
        for line in config.REVIEW_QUEUE.read_text().splitlines()
        if line.strip()
    ]
    assert len(queue_rows) == 1
    proposal = queue_rows[0]
    assert proposal["type"] == "decision"
    assert proposal["proposal_kind"] == "confirmation_graduation"
    assert proposal["verdict"] == "research-supported"
    expected_id = hashlib.sha256(
        (
            manifest["pre_registration_sha256"]
            + candidate["confirmation_test_id"]
        ).encode("utf-8")
    ).hexdigest()
    assert proposal["proposal_id"] == expected_id

    projection = project_graduation("graduation-confirmed")
    assert projection["status"] == "complete"
    assert projection["enqueued"] == 0
    assert graduation_path.read_bytes() == first_bytes
    assert len(config.REVIEW_QUEUE.read_text().splitlines()) == 1
    assert not config.BRAIN_HOME.exists()
    assert not config.BRAINSTORE_DB.exists()

    archive = validate_archive(
        root,
        run_id="graduation-confirmed",
        source_type="synthesized_hypothesis",
    )
    assert archive.latest_manifest["graduation_sha256"] == hashlib.sha256(
        first_bytes
    ).hexdigest()


@pytest.mark.parametrize(
    "confirmation_status",
    ["failed_on_reserve", "refuted_on_reserve", "underpowered"],
)
def test_terminal_non_confirmed_candidates_are_quarantined(
        tmp_path, monkeypatch, confirmation_status):
    _manifest, root, _result = _complete_canonical_confirmation(
        tmp_path,
        monkeypatch,
        f"graduation-{confirmation_status.replace('_', '-')}",
        confirmation_status,
    )
    graduation = json.loads((root / "graduation.json").read_text())
    assert graduation["candidates"][0]["confirmation_status"] == confirmation_status
    assert graduation["candidates"][0]["disposition"] == "not_graduated"
    assert graduation["candidates"][0]["reason"] == confirmation_status
    assert not config.REVIEW_QUEUE.exists()


def test_p9_confirmation_graduation_refuses_tampered_digest_before_client(
        tmp_path, monkeypatch):
    from penrose.pipeline import p9_review

    _manifest, _root, _result = _complete_canonical_confirmation(
        tmp_path, monkeypatch, "graduation-tampered", "confirmed"
    )
    row = json.loads(config.REVIEW_QUEUE.read_text().strip())
    row["pre_registration_sha256"] = "0" * 64
    config.REVIEW_QUEUE.write_text(json.dumps(row) + "\n")
    constructed = []

    class ForbiddenPromotionClient:
        def __init__(self, approved_by):
            constructed.append(approved_by)

    monkeypatch.setattr(p9_review, "PromotionClient", ForbiddenPromotionClient)
    args = type("Args", (), {
        "id": row["proposal_id"],
        "idx": None,
        "approver": "human-unit",
    })()
    with pytest.raises(SystemExit, match="confirmation graduation verification failed"):
        p9_review.cmd_approve(args)

    assert constructed == []
    assert json.loads(config.REVIEW_QUEUE.read_text())["status"] == "pending"
    assert not config.BRAIN_HOME.exists()
    assert not config.BRAINSTORE_DB.exists()


def test_p9_confirmation_graduation_refuses_tampered_frozen_portfolio_capsule(
        tmp_path, monkeypatch):
    from penrose.pipeline import p9_review

    _manifest, _root, _result = _complete_canonical_confirmation(
        tmp_path, monkeypatch, "graduation-capsule-tampered", "confirmed"
    )
    row = json.loads(config.REVIEW_QUEUE.read_text().strip())
    row["frozen_portfolio_confirmation"] = {
        "tier": "preregistered", "holdout": {"start": "1900-01-01", "end": "2999-01-01"},
        "lineage_key": "forged", "execution_evidence": {"forged": True},
    }
    config.REVIEW_QUEUE.write_text(json.dumps(row) + "\n")

    class ForbiddenPromotionClient:
        def __init__(self, _approved_by):
            raise AssertionError("P9 must refuse the doctored capsule before promotion")

    monkeypatch.setattr(p9_review, "PromotionClient", ForbiddenPromotionClient)
    args = type("Args", (), {"id": row["proposal_id"], "idx": None, "approver": "human-unit"})()
    with pytest.raises(SystemExit, match="frozen_portfolio_confirmation"):
        p9_review.cmd_approve(args)


def test_p9_confirmation_graduation_refuses_non_confirmed_authority(
        tmp_path, monkeypatch):
    from penrose.pipeline import p9_review

    _manifest, root, result = _complete_canonical_confirmation(
        tmp_path, monkeypatch, "graduation-not-confirmed", "failed_on_reserve"
    )
    candidate = result["candidate_results"][0]
    preregistration = json.loads((root / "pre_registration.json").read_text())
    frozen = preregistration["candidates"][0]
    pre_sha256 = hashlib.sha256((root / "pre_registration.json").read_bytes()).hexdigest()
    proposal_id = hashlib.sha256(
        (pre_sha256 + candidate["confirmation_test_id"]).encode("utf-8")
    ).hexdigest()
    row = {
        "type": "decision",
        "proposal_kind": "confirmation_graduation",
        "verdict": "research-supported",
        "proposal_id": proposal_id,
        "status": "pending",
        "run_id": "graduation-not-confirmed",
        "claim_id": frozen["claim_id"],
        "confirmation_test_id": candidate["confirmation_test_id"],
        "epoch_id": candidate["epoch_id"],
        "frozen_spec_sha256": frozen["frozen_spec_sha256"],
        "pre_registration_sha256": pre_sha256,
    }
    config.REVIEW_QUEUE.write_text(json.dumps(row) + "\n")
    constructed = []

    class ForbiddenPromotionClient:
        def __init__(self, approved_by):
            constructed.append(approved_by)

    monkeypatch.setattr(p9_review, "PromotionClient", ForbiddenPromotionClient)
    args = type("Args", (), {
        "id": proposal_id,
        "idx": None,
        "approver": "human-unit",
    })()
    with pytest.raises(SystemExit, match="no genuinely confirmed candidate"):
        p9_review.cmd_approve(args)

    assert constructed == []
