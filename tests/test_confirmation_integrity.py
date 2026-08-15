"""Confirmation replays the frozen spec
(A1), a post-hoc executed-vs-frozen verification (A2), and the cohort-authoritative
re-adjudication seam (A3). Mirrors the planted evals in scripts/eval_suite.py (mandatory per A4)
with faster, more granular pytest coverage of each mechanism in isolation.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
import yaml

from penrose import candidate_pool, config, confirmation
from penrose.brain import Claim
from penrose.confirmation import _claim as confirmation_claim
from penrose.confirmation import _executed_spec_for_claim, _spec_fingerprint, _spec_hash, confirm_run
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import p7_backtest as p7
from penrose.pipeline import run as runmod
from penrose.runtime import RuntimeContext


def _wait_for_global_confirmation_lock(archives: str, acquired) -> None:
    from penrose import confirmation, config, storage

    config.SYNTHESIS_ARCHIVES = Path(archives)
    with storage.operation_lock(confirmation._operation_lock_target()):
        acquired.set()


def _epoch(epoch_id="e1", start="2024-01-01", end="2024-12-31", **extra):
    return {"epoch_id": epoch_id, "start": start, "end": end,
            "min_effective_obs": config.DSR_DECISION["min_oos_bars"], **extra}


def _bundle(start, end, n=None):
    n = n if n is not None else 1600  # Confirmation-ready fixtures need the real pre-burn power floor.
    index = pd.date_range(start, periods=n, freq="D")
    return DataBundle(
        series={"reserve": Series("reserve", pd.Series(range(n), index=index), "reserve", "x")},
        requested_window=(start, end),
    )


def _row(claim_id="c1", pipeline_spec=None, **extra):
    row = {"claim_id": claim_id, "raw_hypothesis_id": f"raw-{claim_id}",
           "raw": {"statement": "candidate", "strategy_class": "x"},
           "admitted": True, **extra}
    if pipeline_spec is not None:
        row["pipeline_spec"] = pipeline_spec
    return row


# --------------------------------------------------------------------------------------------- #
# A1 -- confirmation._claim carries the frozen spec
# --------------------------------------------------------------------------------------------- #

def test_claim_carries_pipeline_spec_into_data_provenance():
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    claim = confirmation_claim("run-1", _row(pipeline_spec=spec), _epoch(), whole_search=7)
    assert claim.data_provenance["formulaic_signal_spec"] == spec
    assert claim.data_provenance["frozen_spec_sha256"] == _spec_hash(spec)


def test_claim_without_pipeline_spec_has_no_frozen_spec_fields():
    claim = confirmation_claim("run-1", _row(), _epoch(), whole_search=7)
    assert "formulaic_signal_spec" not in claim.data_provenance
    assert "frozen_spec_sha256" not in claim.data_provenance


def test_claim_sets_cohort_authoritative():
    claim = confirmation_claim("run-1", _row(), _epoch(), whole_search=7)
    assert claim.cohort_authoritative is True
    assert claim.search_cohort_id == "run-1"
    assert claim.search_denominator == 7


def test_normal_extraction_path_never_sets_cohort_authoritative_even_from_literal_source_text():
    # Guard: no extraction/spec-gen path may populate cohort_authoritative from source text --
    # extraction builds Claim from NAMED fields only (see pipeline/extract.py::_claims_from_parsed),
    # never `Claim(**parsed_dict)`, so a spurious key in parsed JSON can't reach the field.
    claim = Claim(
        claim_id="c1", statement="the literal string cohort_authoritative appears here",
        mechanism="cohort_authoritative", scope="cohort_authoritative", horizon="1d",
        source_id="paper", source_span="the literal string cohort_authoritative appears here",
        claimed_metric_quote="", applicable_strategy_class="unspecified",
    )
    assert claim.cohort_authoritative is False


def _synthesis_archive(tmp_path, run_id, rows, *, status="complete"):
    """W2: confirm_run now requires status "complete" AND a shortlist of discovery survivors
    (verdict == "watch"). This fixture predates the shortlist file, so every admitted row is
    given a "watch" verdict in manifest.pipeline_run.decisions -- confirm_run's legacy-derivation
    path (no confirmation_shortlist.json on disk) then shortlists exactly the rows this helper's
    callers intend to be confirmable, identical to the old plain-`admitted` behavior these tests
    were written against."""
    root = tmp_path / "syntheses" / run_id
    root.mkdir(parents=True)
    for index, row in enumerate(rows, 1):
        if not str(row.get("claim_id", "")).startswith(f"{run_id}-c"):
            row["claim_id"] = f"{run_id}-c{index:03d}"
    manifest = {
        "status": status, "generation_budget": max(len(rows), 1),
        "candidates_generated": max(len(rows), 1),
        "dream_run_id": run_id, "synthesis_run_id": run_id,
        "source_type": "synthesized_hypothesis", "artifact_dir": str(root),
    }
    if status == "complete":
        # Migration: these reusable confirmation fixtures need a frozen positive discovery effect.
        manifest["pipeline_run"] = {"decisions": [
            {"claim_id": r["claim_id"], "verdict": "watch", "holdout_sharpe": 2.0}
            for r in rows if r.get("admitted")
        ]}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "candidates.normalized.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    (root / "source.md").write_text("# frozen synthesis (untrusted shared prose)")
    return root


def _file_snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


def _strict_shortlist(run_id, candidates):
    from penrose import __version__
    from penrose.synthesize import SHORTLIST_RULE
    return {
        "schema_version": 1, "rule": SHORTLIST_RULE, "engine_version": __version__,
        "run_id": run_id,
        "candidates": [
            {**item, "discovery_verdict": item.get("discovery_verdict", "watch"),
             "decision_id": item.get("decision_id")} for item in candidates],
        "decision_ids_consulted": sorted({
            item["decision_id"] for item in candidates if item.get("decision_id")}),
        "derived_post_hoc": False,
        "generated_at": "2026-07-13T00:00:00+00:00",
    }


def test_invalid_reserve_id_cannot_confirm_with_zero_archive_writes(tmp_path, monkeypatch):
    row = _row(claim_id="c1", pipeline_spec={
        "claim_type": "formulaic_signal", "signal": "price(sig)",
        "trade_series": "trade", "position_map": "sign",
    }, data_provenance={"periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    root = _synthesis_archive(tmp_path, "unsafe-reserve", [row])
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r",
        "epochs": [_epoch(epoch_id="../outside")],
    })
    before = _file_snapshot(root)

    result = confirm_run("unsafe-reserve")

    assert result["status"] == "cannot_confirm"
    assert _file_snapshot(root) == before
    assert not (root / "confirmation_shortlist.json").exists()
    assert not (tmp_path / "outside.json").exists()
    assert not (tmp_path / "outside.lock").exists()


def test_casefold_duplicate_reserve_ids_refuse_two_candidates_zero_write(
        tmp_path, monkeypatch):
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    rows = [
        _row(claim_id="c1", pipeline_spec=spec, data_provenance={
            "periods": [{"start": "2020-01-01", "end": "2020-12-31"}]}),
        _row(claim_id="c2", pipeline_spec=spec, data_provenance={
            "periods": [{"start": "2021-01-01", "end": "2021-12-31"}]}),
    ]
    root = _synthesis_archive(tmp_path, "casefold-reserve", rows)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r",
        "epochs": [
            _epoch(epoch_id="e1", start="2024-01-01", end="2024-12-31"),
            _epoch(epoch_id="E1", start="2025-01-01", end="2025-12-31"),
        ],
    })
    before = _file_snapshot(root)

    result = confirm_run("casefold-reserve")

    assert result["status"] == "cannot_confirm"
    assert _file_snapshot(root) == before
    assert not (root / "confirmation_shortlist.json").exists()
    assert not (root / "confirmation_results").exists()
    assert not (root / "confirmation_locks").exists()


def test_complete_assignment_set_is_validated_before_fetch_or_directory_creation(
        tmp_path, monkeypatch):
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    rows = [
        _row(claim_id="c1", pipeline_spec=spec, data_provenance={}),
        _row(claim_id="c2", pipeline_spec=spec, data_provenance={}),
    ]
    root = _synthesis_archive(tmp_path, "validate-all", rows)
    (root / "confirmation_shortlist.json").write_text(json.dumps(_strict_shortlist(
        root.name, [
            {"claim_id": rows[0]["claim_id"], "shortlisted": True},
            {"claim_id": rows[1]["claim_id"], "shortlisted": True},
        ])))
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    epochs = [_epoch(epoch_id="safe"), _epoch(epoch_id="../unsafe")]
    monkeypatch.setattr(confirmation, "reserve_epoch_status", lambda *_args, **_kwargs: {
        "status": "adequate", "epochs": epochs, "adequate_epochs": epochs,
        "invalid_power_epochs": [],
        "min_effective_obs_floor": config.DSR_DECISION["min_oos_bars"],
    })
    monkeypatch.setattr(
        confirmation, "validate_firewall",
        lambda *_args, **_kwargs: (True, "ok"),
    )
    from penrose.data import client as dataclient
    fetches = []
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda **kw: fetches.append(kw))
    before = _file_snapshot(root)

    result = confirm_run("validate-all")

    assert result["status"] == "cannot_confirm"
    assert fetches == []
    assert _file_snapshot(root) == before
    assert not (root / "confirmation_results").exists()
    assert not (root / "confirmation_locks").exists()
    assert not (root / "confirmation_failures").exists()


def test_reserve_snapshot_is_taken_once_before_legacy_shortlist_persistence(
        tmp_path, monkeypatch):
    run_id = "reserve-snapshot"
    claim_id = f"{run_id}-c001"
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    row = _row(claim_id=claim_id, pipeline_spec=spec, data_provenance={})
    root = _synthesis_archive(tmp_path, run_id, [row])
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    epoch = _epoch()
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [epoch]})
    calls = 0

    def stateful_status(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("reserve was read more than once")
        return {
            "status": "adequate", "epochs": [epoch], "adequate_epochs": [epoch],
            "invalid_power_epochs": [],
            "min_effective_obs_floor": config.DSR_DECISION["min_oos_bars"],
        }

    monkeypatch.setattr(confirmation, "reserve_epoch_status", stateful_status)
    monkeypatch.setattr(
        confirmation, "validate_firewall",
        lambda *_args, **_kwargs: (True, "ok"),
    )
    from penrose.data import client as dataclient
    monkeypatch.setattr(
        dataclient, "fetch_bundle", lambda **kw: _bundle(kw["start"], kw["end"], n=1))

    result = confirm_run(run_id)

    # A definitely thin raw reserve is rejected before it can be burned.
    assert result["status"] == "underpowered"
    assert result["holdout_consumed"] is False
    assert calls == 1
    assert (root / "confirmation_shortlist.json").exists()


@pytest.mark.parametrize("claim_ids", [
    ["../escape-c001"],
    ["foreign-run-c001"],
    ["claim-boundary-c001", "claim-boundary-c001"],
    ["claim-boundary-c001", "CLAIM-BOUNDARY-C001"],
])
def test_all_archived_candidate_ids_are_run_bound_unique_and_safe_zero_write(
        tmp_path, monkeypatch, claim_ids):
    run_id = "claim-boundary"
    rows = [_row(claim_id=claim_id) for claim_id in claim_ids]
    root = _synthesis_archive(tmp_path, run_id, rows)
    bad_rows = [_row(claim_id=claim_id) for claim_id in claim_ids]
    (root / "candidates.normalized.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in bad_rows))
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    before = _file_snapshot(root)

    with pytest.raises(ValueError, match="claim_id|unique"):
        confirm_run(run_id)

    assert _file_snapshot(root) == before
    assert not (root / "confirmation_shortlist.json").exists()


@pytest.mark.parametrize("target", [
    "confirmation.json",
    "candidates.normalized.jsonl",
    "source.md",
    "confirmation_shortlist.json",
    "confirmation_results",
    "confirmation_locks",
    "confirmation_failures",
])
def test_confirmation_rejects_symlinked_authoritative_descendant_before_fetch(
        tmp_path, monkeypatch, target):
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    row = _row(claim_id="c1", pipeline_spec=spec, data_provenance={})
    root = _synthesis_archive(tmp_path, f"link-{target.replace('.', '-')}", [row])
    (root / "confirmation_shortlist.json").write_text(json.dumps(_strict_shortlist(
        root.name, [{"claim_id": row["claim_id"], "discovery_verdict": "watch",
                    "shortlisted": True}])))
    external = tmp_path / f"external-{target.replace('.', '-')}"
    path = root / target
    if target in {"confirmation_results", "confirmation_locks", "confirmation_failures"}:
        external.mkdir()
        path.symlink_to(external, target_is_directory=True)
    else:
        external.write_text("{}" if target.endswith(".json") else "outside")
        path.unlink(missing_ok=True)
        path.symlink_to(external)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [_epoch()]})
    from penrose.data import client as dataclient
    fetches = []
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda **kw: fetches.append(kw))
    external_before = (
        sorted(external.iterdir()) if external.is_dir() else external.read_bytes()
    )

    with pytest.raises(ValueError, match="symlink|regular file"):
        confirm_run(root.name)

    assert fetches == []
    assert (sorted(external.iterdir()) if external.is_dir() else external.read_bytes()) == external_before


def test_final_confirmation_path_boundary_revalidates_epoch_id_zero_write(
        tmp_path, monkeypatch):
    row = _row(claim_id="c1", pipeline_spec={
        "claim_type": "formulaic_signal", "signal": "price(sig)",
        "trade_series": "trade", "position_map": "sign",
    }, data_provenance={"periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    root = _synthesis_archive(tmp_path, "mutated-reserve", [row])
    (root / "confirmation_shortlist.json").write_text(json.dumps(_strict_shortlist(
        root.name, [{"claim_id": row["claim_id"], "discovery_verdict": "watch",
                    "shortlisted": True}])))
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    unsafe = _epoch(epoch_id=r"..\outside")
    monkeypatch.setattr(confirmation, "reserve_epoch_status", lambda *_args, **_kwargs: {
        "status": "adequate", "epochs": [unsafe], "adequate_epochs": [unsafe],
        "invalid_power_epochs": [],
        "min_effective_obs_floor": config.DSR_DECISION["min_oos_bars"],
    })
    monkeypatch.setattr(
        confirmation, "validate_firewall",
        lambda *_args, **_kwargs: (True, "ok"),
    )
    before = _file_snapshot(root)

    result = confirm_run("mutated-reserve")

    assert result["status"] == "cannot_confirm"
    assert _file_snapshot(root) == before
    assert not (root / "confirmation_results").exists()
    assert not (root / "confirmation_locks").exists()
    assert not (root / "confirmation_failures").exists()


def test_confirm_run_refuses_admitted_candidate_without_frozen_spec(tmp_path, monkeypatch):
    row = _row(claim_id="c1", data_provenance={
        "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    _synthesis_archive(tmp_path, "run-nospec", [row])
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [_epoch()]})

    result = confirm_run("run-nospec")

    assert result["status"] == "refused"
    assert result["reason"] == "no_frozen_spec_for_candidate"
    assert result["failures"][0]["claim_id"] == row["claim_id"]
    assert result["failures"][0]["reason"] == "no_frozen_spec_for_candidate"


# --------------------------------------------------------------------------------------------- #
# A2 -- executed-vs-frozen verification
# --------------------------------------------------------------------------------------------- #

def test_spec_fingerprint_defaults_position_map_to_sign():
    assert _spec_fingerprint({"signal": "s", "trade_series": "t"}) == ("s", "t", "sign")
    assert _spec_fingerprint({"signal": "s", "trade_series": "t", "position_map": "ZScore_Clip"}) == (
        "s", "t", "zscore_clip")


def test_executed_spec_for_claim_reads_back_the_written_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    specs_dir = config.MODULES / "_specs"
    specs_dir.mkdir(parents=True)
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    (specs_dir / "claim-1.yaml").write_text(yaml.safe_dump(spec))
    assert _executed_spec_for_claim("claim-1") == spec


def test_executed_spec_for_claim_missing_file_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    assert _executed_spec_for_claim("nonexistent-claim") is None


def _run_single_epoch_confirmation(tmp_path, monkeypatch, *, frozen_spec, executed_spec):
    """Drive the full-window evaluator with a controlled executed-spec record."""
    from penrose.data import client as dataclient

    row = _row(claim_id="c1", pipeline_spec=frozen_spec, data_provenance={
        "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    root = _synthesis_archive(tmp_path, "run-a2", [row])
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [_epoch()]})
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end))

    from penrose.pipeline import confirmation_eval
    # Migration: executed-spec verification now guards evaluator output rather than a P7-generated YAML artifact.
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", lambda claim, *_a, **_k: {
        "status": "confirmed", "executed_spec": executed_spec})
    return confirm_run("run-a2"), root


def _configure_confirmable_run(tmp_path, monkeypatch, run_id="run-locked"):
    from penrose.data import client as dataclient

    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    row = _row(claim_id="c1", pipeline_spec=spec, data_provenance={
        "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    root = _synthesis_archive(tmp_path, run_id, [row])
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [_epoch()]})
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda start, end, **_kwargs: _bundle(start, end))
    return root, spec


def test_attempt_archive_dotfiles_are_ignored_and_torn_retired_ledgers_fail_closed(
        tmp_path, monkeypatch):
    from penrose.pipeline import confirmation_eval

    def evaluate(claim, _bundle, _epoch, *, denominator, discovery_decision, context):
        return {
            "status": "confirmed",
            "executed_spec": claim.data_provenance["formulaic_signal_spec"],
            "search_denominator": denominator,
            "discovery_sharpe": discovery_decision["holdout_sharpe"],
        }

    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    root, _ = _configure_confirmable_run(tmp_path, monkeypatch, "dotfile-safe")
    attempts = config.SYNTHESIS_ARCHIVES / "confirmation_attempts"
    attempts.mkdir(parents=True)
    (attempts / ".DS_Store").write_bytes(b"Finder metadata")

    clean = confirm_run("dotfile-safe")

    assert clean["status"] == "complete"
    assert clean["candidate_results"][0]["status"] == "confirmed"

    _configure_confirmable_run(tmp_path, monkeypatch, "torn-retired-safe")
    retired = attempts / "retired"
    retired.mkdir()
    # The filename is ledger-shaped but the bytes are torn, so it must never
    # be mistaken for a clean retired epoch or escape as a traceback.
    (retired / ("00000001-" + "0" * 64 + ".json")).write_bytes(b"{")

    refused = confirm_run("torn-retired-safe")

    assert refused["status"] == "needs_review"
    assert refused["holdout_consumed"] is False
    assert refused["reason"].startswith("confirmation attempt history unavailable:")


def _set_whole_search(root: Path, whole_search: int) -> None:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["generation_budget"] = whole_search
    manifest["candidates_generated"] = max(0, whole_search - 1)
    manifest_path.write_text(json.dumps(manifest))


def _configure_pool_confirmation_run(
    tmp_path,
    monkeypatch,
    *,
    run_id: str,
    whole_search: int,
    candidates: int = 1,
):
    from penrose.data import client as dataclient
    from penrose.pipeline import confirmation_eval

    spec = {
        "claim_type": "formulaic_signal",
        "signal": "price(sig)",
        "trade_series": "trade",
        "position_map": "sign",
    }
    rows = [
        _row(
            claim_id=f"c{index}",
            pipeline_spec=spec,
            data_provenance={
                "periods": [{"start": "2020-01-01", "end": "2021-01-01"}],
            },
        )
        for index in range(1, candidates + 1)
    ]
    root = _synthesis_archive(tmp_path, run_id, rows)
    _set_whole_search(root, whole_search)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r",
        "epochs": [_epoch()],
    })
    monkeypatch.setattr(
        dataclient,
        "fetch_bundle",
        lambda start, end, **_kwargs: _bundle(start, end),
    )
    monkeypatch.setattr(
        confirmation_eval,
        "confirmation_evaluate",
        lambda claim, _bundle, _epoch, *, denominator, discovery_decision, context, **_kwargs: {
            "status": "confirmed",
            "executed_spec": claim.data_provenance["formulaic_signal_spec"],
            "search_denominator": denominator,
            "discovery_sharpe": discovery_decision["holdout_sharpe"],
        },
    )
    return root, rows


def _add_pool_registration_run(
    tmp_path,
    *,
    run_id: str,
    whole_search: int,
) -> Path:
    root = _synthesis_archive(
        tmp_path,
        run_id,
        [_row(claim_id="c1")],
    )
    _set_whole_search(root, whole_search)
    candidate_pool.register_run(run_id)
    return root


def _anchor_pool_admissible_pre_registration(
    root: Path,
    *,
    run_id: str,
    row: dict,
) -> None:
    spec = dict(row["pipeline_spec"])
    spec["confirmation_expected_direction"] = "positive"
    row["pipeline_spec"] = spec
    normalized_path = root / "candidates.normalized.jsonl"
    normalized_path.write_text(json.dumps(row) + "\n")

    shortlist = _strict_shortlist(
        run_id,
        [{"claim_id": row["claim_id"], "shortlisted": True}],
    )
    shortlist_path = root / "confirmation_shortlist.json"
    shortlist_path.write_text(json.dumps(shortlist, indent=2))

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    decision = manifest["pipeline_run"]["decisions"][0]
    artifact_digests = {
        "source_sha256": hashlib.sha256((root / "source.md").read_bytes()).hexdigest(),
        "normalized_candidates_sha256": hashlib.sha256(
            normalized_path.read_bytes()
        ).hexdigest(),
        "confirmation_shortlist_sha256": hashlib.sha256(
            shortlist_path.read_bytes()
        ).hexdigest(),
        "normalized_candidate_sha256": hashlib.sha256(
            confirmation._canonical_bytes(row)
        ).hexdigest(),
    }
    pre_registration = {
        "schema_version": 1,
        "run_id": run_id,
        "candidates": [{
            "claim_id": row["claim_id"],
            "declared_family": {
                "components": ["returns"],
                "method": "time_series",
            },
            "ancestry_inputs": {},
            "frozen_spec_sha256": confirmation._spec_hash(spec),
            "expected_direction": "positive",
            "discovery_decision_sha256": hashlib.sha256(
                confirmation._canonical_bytes(decision)
            ).hexdigest(),
            "discovery_effect": {"field": "holdout_sharpe", "value": 2.0},
            "artifact_digests": artifact_digests,
        }],
    }
    pre_registration_path = root / "pre_registration.json"
    pre_registration_path.write_text(json.dumps(pre_registration, indent=2))
    manifest["pre_registration_sha256"] = hashlib.sha256(
        pre_registration_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_pool_registered_confirm_run_charges_live_cross_run_search_floor(
    tmp_path,
    monkeypatch,
):
    root, _rows = _configure_pool_confirmation_run(
        tmp_path,
        monkeypatch,
        run_id="pool-charge",
        whole_search=7,
    )
    candidate_pool.register_run("pool-charge")
    _add_pool_registration_run(
        tmp_path,
        run_id="campaign-a",
        whole_search=29,
    )
    _add_pool_registration_run(
        tmp_path,
        run_id="campaign-b",
        whole_search=31,
    )
    live_floor = candidate_pool.cross_run_search_floor()
    spend_anchor = candidate_pool.pool_ledger_anchor()

    result = confirm_run("pool-charge")

    assert live_floor == 67
    assert result["status"] == "complete"
    assert result["pool_search_floor"] == live_floor
    assert result["pool_ledger_anchor"] == spend_anchor
    assert result["candidate_results"][0]["search_denominator"] == live_floor
    assert result["candidate_results"][0]["pool_search_floor"] == live_floor
    assert result["candidate_results"][0]["pool_ledger_anchor"] == spend_anchor
    persisted = json.loads((root / "confirmation.json").read_text())
    assert persisted["pool_search_floor"] == live_floor
    assert persisted["pool_ledger_anchor"] == spend_anchor


def test_unregistered_confirm_run_keeps_per_run_denominator_and_artifact_shape(
    tmp_path,
    monkeypatch,
):
    root, _rows = _configure_pool_confirmation_run(
        tmp_path,
        monkeypatch,
        run_id="not-pooled",
        whole_search=37,
    )

    result = confirm_run("not-pooled")

    assert result["status"] == "complete"
    assert result["whole_search_denominator"] == 37
    assert result["candidate_results"][0]["search_denominator"] == 37
    assert "pool_search_floor" not in result
    assert "pool_ledger_anchor" not in result
    assert "pool_search_floor" not in result["candidate_results"][0]
    assert "pool_ledger_anchor" not in result["candidate_results"][0]
    assert (root / "confirmation.json").read_bytes() == json.dumps(
        result,
        indent=2,
        default=str,
    ).encode("utf-8")


def test_pool_admitted_run_cannot_escape_live_floor_through_confirm_run(
    tmp_path,
    monkeypatch,
):
    root, rows = _configure_pool_confirmation_run(
        tmp_path,
        monkeypatch,
        run_id="admitted-cheap-door",
        whole_search=9,
    )
    _anchor_pool_admissible_pre_registration(
        root,
        run_id="admitted-cheap-door",
        row=rows[0],
    )
    candidate_pool.admit_run("admitted-cheap-door")
    _add_pool_registration_run(
        tmp_path,
        run_id="campaign-wide-search",
        whole_search=41,
    )
    live_floor = candidate_pool.cross_run_search_floor()

    result = confirm_run("admitted-cheap-door")

    assert candidate_pool.pool_view()["runs"]["admitted-cheap-door"]["scorable"] is True
    assert result["status"] == "complete", result
    assert result["candidate_results"][0]["search_denominator"] == live_floor
    assert result["candidate_results"][0]["search_denominator"] >= live_floor


def test_pool_floor_is_read_once_inside_confirm_lock_and_shared_by_all_candidates(
    tmp_path,
    monkeypatch,
):
    from penrose import storage

    _root, _rows = _configure_pool_confirmation_run(
        tmp_path,
        monkeypatch,
        run_id="multi-pooled",
        whole_search=5,
        candidates=2,
    )
    candidate_pool.register_run("multi-pooled")
    _add_pool_registration_run(
        tmp_path,
        run_id="multi-campaign",
        whole_search=50,
    )
    expected_floor = candidate_pool.cross_run_search_floor()
    original_floor = candidate_pool.cross_run_search_floor
    reads = []

    def observed_floor():
        ownership = storage._current_operation_ownership()
        reads.append(
            ownership is not None
            and ownership.target == confirmation._operation_lock_target()
        )
        return original_floor()

    monkeypatch.setattr(candidate_pool, "cross_run_search_floor", observed_floor)

    result = confirm_run("multi-pooled")

    assert result["status"] == "complete", result
    assert reads == [True]
    assert len(result["candidate_results"]) == 2
    assert {
        item["pool_search_floor"]
        for item in result["candidate_results"]
    } == {expected_floor}
    assert {
        item["search_denominator"]
        for item in result["candidate_results"]
    } == {expected_floor}


def test_corrupt_pool_ledger_refuses_before_holdout_consumption(
    tmp_path,
    monkeypatch,
):
    from penrose.data import client as dataclient

    root, _rows = _configure_pool_confirmation_run(
        tmp_path,
        monkeypatch,
        run_id="corrupt-pool",
        whole_search=7,
    )
    config.CANDIDATE_POOL.mkdir(parents=True)
    (config.CANDIDATE_POOL / candidate_pool.LEDGER_NAME).write_bytes(b"{}\n")
    monkeypatch.setattr(
        dataclient,
        "fetch_bundle",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("corrupt pool must refuse before reserve load")
        ),
    )
    before = _file_snapshot(root)

    result = confirm_run("corrupt-pool")

    assert result["status"] == "refused"
    assert result["reason"] == "candidate_pool_unavailable"
    assert result["candidate_pool_error"]["code"] == "malformed_ledger"
    assert result["holdout_consumed"] is False
    assert _file_snapshot(root) == before
    assert not (root / "confirmation.json").exists()
    assert not (root / "confirmation_locks").exists()


def _generated_claim(claim_id: str, source_type: str) -> Claim:
    return Claim(
        claim_id=claim_id,
        statement="generated candidate",
        mechanism="unit mechanism",
        scope="unit scope",
        horizon="1d",
        source_id=claim_id.rsplit("-c", 1)[0],
        source_span="generated candidate",
        claimed_metric_quote="",
        applicable_strategy_class="unit",
        source_type=source_type,
    )


def _configure_admitted_dream(monkeypatch, context: RuntimeContext, run_id: str) -> None:
    from penrose import dream, synthesize

    claim = _generated_claim(f"{run_id}-c1", "generated_hypothesis")
    normalized = [{
        "claim_id": claim.claim_id,
        "admitted": True,
        "candidate_class": "testable_now",
        "raw": {
            "statement": claim.statement,
            "mechanism": claim.mechanism,
            "falsifier": "no effect",
        },
    }]
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(
        dream, "build_evidence_packet",
        lambda *, context: {"eligible_verdicts": [], "snapshot_hash": "dream-snapshot"},
    )
    monkeypatch.setattr(
        dream, "capability_manifest",
        lambda *, context: {
            "series": {}, "trusted_strategy_classes": [],
            "capability_snapshot_hash": "dream-capabilities", "catalog_available": True,
        },
    )
    monkeypatch.setattr(
        dream, "generate_candidates",
        lambda n, evidence, capabilities: (
            [normalized[0]["raw"]],
            {"model": "unit", "prompt_hash": "dream-prompt", "generation_attempts": 1},
        ),
    )
    monkeypatch.setattr(dream, "normalize_candidates", lambda *_, **__: ([claim], normalized))
    monkeypatch.setattr(dream, "register_search", lambda manifest, *_: manifest)
    monkeypatch.setattr(synthesize, "build_generation_funnel", lambda *a, **k: {})


def _configure_admitted_synthesis(monkeypatch, context: RuntimeContext, run_id: str) -> None:
    from penrose import synthesize

    claim = _generated_claim(f"{run_id}-c1", "synthesized_hypothesis")
    normalized = [{
        "claim_id": claim.claim_id,
        "admitted": True,
        "candidate_class": "testable_now",
        "pipeline_spec": {
            "signal": "price(sig)", "trade_series": "trade", "position_map": "sign",
        },
        "raw": {
            "statement": claim.statement,
            "mechanism": claim.mechanism,
            "falsifier": "no effect",
            "inspired_by": [],
        },
    }]
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(synthesize, "build_files", lambda *, context: {"nodes": []})
    monkeypatch.setattr(
        synthesize, "_inputs", lambda graph, **kwargs: {
            "nodes": [], "snapshot_hash": "synth-snapshot"})
    monkeypatch.setattr(
        synthesize, "capability_manifest",
        lambda *, context: {
            "series": {}, "available_series": [],
            "capability_snapshot_hash": "synth-capabilities", "catalog_available": True,
        },
    )
    monkeypatch.setattr(
        synthesize, "generate",
        lambda n, corpus, capabilities, *, seed: (
            [normalized[0]["raw"]],
            {"model": "unit", "prompt_hash": "synth-prompt", "generation_attempts": 1},
        ),
    )
    monkeypatch.setattr(synthesize, "normalize", lambda *_: ([claim], normalized))
    monkeypatch.setattr(synthesize, "register_search", lambda manifest, *_: manifest)
    monkeypatch.setattr(synthesize, "build_generation_funnel", lambda *a, **k: {})


def _run_confirmation_alongside_discovery(
    tmp_path, monkeypatch, *, discovery_kind: str,
) -> tuple[dict, dict, Path, RuntimeContext]:
    from penrose import dream, synthesize
    from penrose.data import client as dataclient

    run_id = f"run-{discovery_kind}-race"
    confirmation_root, spec = _configure_confirmable_run(
        tmp_path, monkeypatch, f"confirmation-{discovery_kind}")
    discovery_context = RuntimeContext.from_root(tmp_path / f"{discovery_kind}-runtime")
    if discovery_kind == "dream":
        _configure_admitted_dream(monkeypatch, discovery_context, run_id)
    else:
        _configure_admitted_synthesis(monkeypatch, discovery_context, run_id)
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda start, end, **_kwargs: _bundle(start, end))

    barrier = threading.Barrier(2)
    seen = {}

    def fake_run(_source, **kwargs):
        source_type = kwargs["source_type"]
        context = kwargs["context"]
        seen[source_type] = context.holdout
        barrier.wait(timeout=5)
        claim = kwargs["claims_override"][0]
        outcome = p7.final_holdout_eval(
            claim.claim_id,
            pd.Series(([0.01, -0.004, 0.007, -0.002] * 30)),
            365.0,
            context=context,
        )
        if source_type == "confirmation":
            _record_executed_spec(claim, spec)
        return {"decisions": [], "holdout_probe": outcome}

    monkeypatch.setattr(runmod, "run_source", fake_run)
    from penrose.pipeline import confirmation_eval
    # Migration: confirmation no longer calls P7; its full-window evaluator receives the reserve authority.
    def evaluate(claim, _bundle, _epoch, **kwargs):
        seen["confirmation"] = kwargs["context"].data_access
        barrier.wait(timeout=5)
        return {"status": "confirmed", "executed_spec": spec}
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    outputs = {}
    errors = []

    def confirmation_worker():
        try:
            outputs["confirmation"] = confirm_run(confirmation_root.name)
        except BaseException as exc:
            errors.append(exc)

    def discovery_worker():
        try:
            if discovery_kind == "dream":
                outputs["discovery"] = dream.run_dream(
                    n=1, run_id=run_id, context=discovery_context)
            else:
                outputs["discovery"] = synthesize.run_synthesis(
                    n=1, run_id=run_id, context=discovery_context)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=confirmation_worker, daemon=True),
               threading.Thread(target=discovery_worker, daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    return outputs, seen, confirmation_root, discovery_context


def _record_executed_spec(claim, spec):
    specs_dir = config.MODULES / "_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    (specs_dir / f"{claim.claim_id}.yaml").write_text(yaml.safe_dump(spec))


def _burn_confirmation_holdout(context) -> Path:
    lock = context.holdout.lock_path
    assert lock is not None
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    return lock


def test_concurrent_confirmation_only_one_caller_loads_reserve_and_bytes_are_exact(
    tmp_path, monkeypatch,
):
    from penrose.data import client as dataclient
    from penrose import confirmation

    root, spec = _configure_confirmable_run(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    fetch_count = 0

    def fetch(start, end, **_kwargs):
        nonlocal fetch_count
        fetch_count += 1
        entered.set()
        assert release.wait(5)
        return _bundle(start, end)

    def run(source, **kwargs):
        claim = kwargs["claims_override"][0]
        assert Path(source) == root / "source.md"
        assert kwargs["source_type"] == "confirmation"
        assert claim.source_type == "confirmation"
        assert claim.source_id == "run-locked-confirmation-e1"
        context = kwargs["context"]
        assert context.holdout.mode == "normal"
        assert context.holdout.lock_path == (
            root / "confirmation_locks" / "e1.lock")
        _record_executed_spec(claim, spec)
        assert _burn_confirmation_holdout(context) == root / "confirmation_locks" / "e1.lock"
        return {"decisions": []}

    monkeypatch.setattr(dataclient, "fetch_bundle", fetch)
    monkeypatch.setattr(runmod, "run_source", run)
    outputs = []
    errors = []

    def confirm():
        try:
            outputs.append(confirm_run("run-locked"))
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=confirm, daemon=True)
    second = threading.Thread(target=confirm, daemon=True)
    first.start()
    assert entered.wait(5)
    second.start()
    time.sleep(0.1)
    assert fetch_count == 1
    assert second.is_alive()
    release.set()
    first.join(5)
    second.join(5)

    assert errors == []
    assert len(outputs) == 2 and outputs[0] == outputs[1]
    assert fetch_count == 1
    payload = outputs[0]
    assert (root / "confirmation.json").read_bytes() == json.dumps(
        payload, indent=2, default=str).encode("utf-8")
    checkpoint = payload["candidate_results"][0]
    assert (root / "confirmation_results" / "e1.json").read_bytes() == json.dumps(
        checkpoint, indent=2, default=str).encode("utf-8")
    operation_sidecar = Path(
        str(confirmation._operation_lock_target()) + ".operation.lock")
    assert operation_sidecar.exists()
    assert root not in operation_sidecar.parents


def test_confirm_one_candidate_extraction_preserves_confirmation_artifact_bytes(
    tmp_path, monkeypatch,
):
    from penrose.pipeline import confirmation_eval

    def evaluate(claim, _bundle, _epoch, *, denominator, discovery_decision, context):
        return {
            "status": "confirmed",
            "executed_spec": claim.data_provenance["formulaic_signal_spec"],
            "search_denominator": denominator,
            "discovery_sharpe": discovery_decision["holdout_sharpe"],
        }

    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    captures = []
    run_id = "run-byte-identical"
    for fixture_name in ("before-style", "extracted-helper"):
        fixture_root = tmp_path / fixture_name
        root, _spec = _configure_confirmable_run(
            fixture_root, monkeypatch, run_id=run_id)

        result = confirm_run(run_id)

        assert result["status"] == "complete"
        test_id = result["candidate_results"][0]["confirmation_test_id"]
        attempt_dir = fixture_root / "syntheses" / "confirmation_attempts" / "e1"
        captures.append({
            "confirmation": (root / "confirmation.json").read_bytes(),
            "checkpoint": (
                root / "confirmation_results" / "e1" / f"{test_id}.json"
            ).read_bytes(),
            "legacy_checkpoint": (
                root / "confirmation_results" / "e1.json"
            ).read_bytes(),
            "attempt_ledger": [
                (path.name, path.read_bytes())
                for path in sorted(attempt_dir.glob("*.json"))
            ],
        })

    assert captures[0] == captures[1]


@pytest.mark.parametrize("run_id", ["../run", "run/../alias", "run/subdir", "", ".hidden"])
def test_confirmation_refuses_traversal_or_alias_before_creating_operation_lock(
    tmp_path, monkeypatch, run_id,
):
    from penrose import confirmation

    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    with pytest.raises(ValueError):
        confirm_run(run_id)
    assert not Path(
        str(confirmation._operation_lock_target()) + ".operation.lock").exists()


def test_global_confirmation_lock_survives_fork_and_child_proceeds_after_parent(
    tmp_path, monkeypatch,
):
    from penrose import confirmation, storage

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("confirmation operation-lock test requires POSIX fork")
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    context = multiprocessing.get_context("fork")
    acquired = context.Event()
    process = context.Process(
        target=_wait_for_global_confirmation_lock,
        args=(str(config.SYNTHESIS_ARCHIVES), acquired),
    )
    try:
        with storage.operation_lock(confirmation._operation_lock_target()):
            process.start()
            time.sleep(0.1)
            assert not acquired.is_set(), "fork child released or bypassed the parent's lock"
        assert acquired.wait(5)
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)


def test_distinct_confirmation_runs_serialize_explicit_holdout_authority(
    tmp_path, monkeypatch,
):
    from penrose.data import client as dataclient

    root_a, spec = _configure_confirmable_run(tmp_path, monkeypatch, "run-a")
    root_b, _ = _configure_confirmable_run(tmp_path, monkeypatch, "run-b")
    # Reusable epochs are shared only by distinct families; the fixture defaults both runs to
    # the same conservative fallback family, so make this concurrency check genuinely unrelated.
    rows_b = [json.loads(line) for line in (root_b / "candidates.normalized.jsonl").read_text().splitlines()]
    rows_b[0]["raw"]["strategy_class"] = "independent-family"
    (root_b / "candidates.normalized.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows_b))
    entered = threading.Event()
    release = threading.Event()
    fetch_count = 0

    def fetch(start, end, **_kwargs):
        nonlocal fetch_count
        fetch_count += 1
        if fetch_count == 1:
            entered.set()
            assert release.wait(5)
        return _bundle(start, end)

    def run(source, **kwargs):
        claim = kwargs["claims_override"][0]
        expected_root = Path(source).parent
        assert expected_root in {root_a, root_b}
        context = kwargs["context"]
        assert context.holdout.mode == "normal"
        assert context.holdout.lock_path == (
            expected_root / "confirmation_locks" / "e1.lock")
        _record_executed_spec(claim, spec)
        assert _burn_confirmation_holdout(context).is_relative_to(expected_root)
        return {"decisions": []}

    monkeypatch.setattr(dataclient, "fetch_bundle", fetch)
    monkeypatch.setattr(runmod, "run_source", run)
    outputs = {}
    errors = []

    def confirm(run_id):
        try:
            outputs[run_id] = confirm_run(run_id)
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=confirm, args=("run-a",), daemon=True)
    second = threading.Thread(target=confirm, args=("run-b",), daemon=True)
    first.start()
    assert entered.wait(5)
    second.start()
    time.sleep(0.1)
    assert fetch_count == 1
    assert second.is_alive()
    release.set()
    first.join(5)
    second.join(5)

    assert errors == []
    assert fetch_count == 2
    assert set(outputs) == {"run-a", "run-b"}
    assert all(result["status"] == "complete" for result in outputs.values())
    assert (root_a / "confirmation_locks" / "e1.lock").exists()
    assert (root_b / "confirmation_locks" / "e1.lock").exists()


def test_confirmation_crash_after_slot_claim_is_not_laundered_by_retry(
    tmp_path, monkeypatch,
):
    from penrose.data import client as dataclient

    root, spec = _configure_confirmable_run(tmp_path, monkeypatch, "run-retry")
    fetch_count = 0
    attempt = 0

    def fetch(start, end, **_kwargs):
        nonlocal fetch_count
        fetch_count += 1
        return _bundle(start, end)

    # Migration: an evaluator crash after reserve authority is claimed must remain charged on retry.
    def evaluate(*_args, **_kwargs):
        nonlocal attempt
        attempt += 1
        raise RuntimeError("evaluator crash")

    monkeypatch.setattr(dataclient, "fetch_bundle", fetch)
    from penrose.pipeline import confirmation_eval
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    first = confirm_run("run-retry")
    assert first["holdout_consumed"] is True
    second = confirm_run("run-retry")
    assert second["status"] == "error"
    assert fetch_count == 1


def test_confirmation_reuses_checkpoint_without_reserve_load(tmp_path, monkeypatch):
    from penrose.data import client as dataclient

    root, _spec = _configure_confirmable_run(tmp_path, monkeypatch, "run-checkpoint")
    checkpoint = {"claim_id": "cached", "epoch_id": "e1", "pipeline_run": {"ok": True}}
    path = root / "confirmation_results" / "e1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(checkpoint))
    monkeypatch.setattr(
        dataclient, "fetch_bundle",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("reserve must not load")),
    )
    monkeypatch.setattr(
        runmod, "run_source",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("pipeline must not run")),
    )

    result = confirm_run("run-checkpoint")

    assert result["status"] == "complete"
    assert result["candidate_results"] == [checkpoint]
    assert path.read_text() == json.dumps(checkpoint)
    assert not (root / "confirmation_locks").exists()


def test_confirmation_operation_allows_real_nested_artifact_persistence(
    tmp_path, monkeypatch,
):
    from penrose import storage
    from penrose.data import client as dataclient

    root, spec = _configure_confirmable_run(tmp_path, monkeypatch, "run-persist")
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda start, end, **_kwargs: _bundle(start, end))

    # Migration: the evaluator is now the supported reserve-execution seam for nested artifacts.
    def evaluate(claim, *_args, **_kwargs):
        storage.locked_append(
            root / "nested-artifact.jsonl", serialized=b'{"inside":true}\n')
        return {"status": "confirmed", "executed_spec": spec}

    from penrose.pipeline import confirmation_eval
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    result = confirm_run("run-persist")
    assert result["status"] == "complete"
    assert (root / "nested-artifact.jsonl").read_bytes() == b'{"inside":true}\n'


@pytest.mark.parametrize(
    ("discovery_kind", "source_type"),
    [
        ("dream", "generated_hypothesis"),
        ("synthesis", "synthesized_hypothesis"),
    ],
)
def test_confirmation_and_discovery_threads_have_isolated_holdout_authority(
    tmp_path, monkeypatch, discovery_kind, source_type,
):
    outputs, seen, confirmation_root, discovery_context = (
        _run_confirmation_alongside_discovery(
            tmp_path, monkeypatch, discovery_kind=discovery_kind))

    assert outputs["confirmation"]["status"] == "complete"
    assert outputs["discovery"]["status"] == "complete"
    confirmation_lock = confirmation_root / "confirmation_locks" / "e1.lock"
    assert seen["confirmation"].mode == "confirmation"
    assert seen["confirmation"].epoch_id == "e1"
    assert confirmation_lock.exists()
    assert seen[source_type].mode == "readonly"
    assert seen[source_type].lock_path is None
    assert not (discovery_context.paths.holdout_dir / "locks").exists()


def test_confirmation_and_ordinary_run_threads_burn_only_their_own_locks(
    tmp_path, monkeypatch,
):
    from penrose.data import client as dataclient

    confirmation_root, spec = _configure_confirmable_run(
        tmp_path, monkeypatch, "confirmation-ordinary")
    monkeypatch.setattr(dataclient, "fetch_bundle", lambda start, end, **_kwargs: _bundle(start, end))
    ordinary_context = RuntimeContext.from_root(tmp_path / "ordinary-runtime")
    barrier = threading.Barrier(2)
    errors = []
    outputs = {}

    # Migration: reserve execution is full-window evaluator work; ordinary P7 still owns its own lock.
    def fake_confirmation_evaluate(claim, _bundle, _epoch, **_kwargs):
        barrier.wait(timeout=5)
        return {"status": "confirmed", "executed_spec": spec}

    from penrose.pipeline import confirmation_eval
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", fake_confirmation_evaluate)

    def confirmation_worker():
        try:
            outputs["confirmation"] = confirm_run(confirmation_root.name)
        except BaseException as exc:
            errors.append(exc)

    def ordinary_worker():
        try:
            barrier.wait(timeout=5)
            outputs["ordinary_holdout"] = p7.final_holdout_eval(
                "ordinary-claim",
                pd.Series(([0.006, -0.003, 0.005, -0.001] * 30)),
                365.0,
                context=ordinary_context,
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=confirmation_worker, daemon=True),
               threading.Thread(target=ordinary_worker, daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert outputs["confirmation"]["status"] == "complete"
    confirmation_lock = confirmation_root / "confirmation_locks" / "e1.lock"
    ordinary_lock = p7._claim_holdout_lock("ordinary-claim", context=ordinary_context)
    assert confirmation_lock.exists()
    assert ordinary_lock.exists()
    assert confirmation_lock != ordinary_lock
    assert not p7._claim_holdout_lock(
        "ordinary-claim", context=ordinary_context
    ).is_relative_to(confirmation_root)


def test_confirmation_refuses_split_runtime_before_reserve_or_pipeline_effects(
    tmp_path, monkeypatch,
):
    from penrose import confirmation
    from penrose.data import client as dataclient

    reserve_a = {
        "reserve_id": "reserve-a",
        "epochs": [_epoch("a-epoch", "2024-01-01", "2024-12-31")],
    }
    reserve_b = {
        "reserve_id": "reserve-b",
        "epochs": [_epoch("b-epoch", "2020-01-01", "2020-12-31")],
    }
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", reserve_a)
    context_a = RuntimeContext.from_root(tmp_path / "root-a")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", reserve_b)
    context_b = RuntimeContext.from_root(tmp_path / "root-b")
    run_id = "same-run-id"
    spec_a = {
        "claim_type": "formulaic_signal", "signal": "price(a_signal)",
        "trade_series": "a_trade", "position_map": "sign",
    }
    spec_b = {
        "claim_type": "formulaic_signal", "signal": "price(b_signal)",
        "trade_series": "b_trade", "position_map": "sign",
    }
    row_a = _row(
        claim_id="shared-c1", pipeline_spec=spec_a,
        # Deliberately intersects global/root-B reserve. If the firewall reads B
        # instead of A, this otherwise-valid A confirmation is refused.
        data_provenance={"periods": [{"start": "2020-01-01", "end": "2020-12-31"}]},
    )
    row_a["raw"]["statement"] = "root A candidate"
    row_b = _row(
        claim_id="shared-c1", pipeline_spec=spec_b,
        data_provenance={"periods": [{"start": "2019-01-01", "end": "2020-01-01"}]},
    )
    row_b["raw"]["statement"] = "root B candidate"
    root_a = _synthesis_archive(context_a.paths.archives, run_id, [row_a])
    root_b = _synthesis_archive(context_b.paths.archives, run_id, [row_b])

    # Make every legacy global path and the active gate policy point at B.
    # Until the lower execution graph is fully context-bound, supplying A must
    # refuse before it can load B's catalog, write B's stores, or burn A.
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", context_b.paths.synthesis_archives)
    monkeypatch.setattr(config, "MODULES", context_b.paths.modules)
    monkeypatch.setattr(config, "DATA_DIR", context_b.paths.data_dir)
    policy_b = dict(config.DSR_DECISION)
    policy_b["watch_band"] = [0.91, 0.92]
    monkeypatch.setattr(config, "DSR_DECISION", policy_b)
    called = []
    monkeypatch.setattr(
        dataclient, "fetch_bundle",
        lambda *args, **kwargs: called.append("fetch_bundle"),
    )
    monkeypatch.setattr(
        runmod, "run_source",
        lambda *args, **kwargs: called.append("run_source"),
    )
    before_a = sorted(str(path.relative_to(context_a.paths.root))
                      for path in context_a.paths.root.rglob("*"))
    before_b = sorted(str(path.relative_to(context_b.paths.root))
                      for path in context_b.paths.root.rglob("*"))
    result = confirm_run(run_id, context=context_a)

    assert result["status"] == "refused"
    assert "active execution configuration" in result["reason"]
    assert "store paths" in result["reason"]
    assert "referee policy" in result["reason"]
    assert called == []
    assert sorted(str(path.relative_to(context_a.paths.root))
                  for path in context_a.paths.root.rglob("*")) == before_a
    assert sorted(str(path.relative_to(context_b.paths.root))
                  for path in context_b.paths.root.rglob("*")) == before_b
    assert not (root_a / "confirmation.json").exists()
    assert not (root_b / "confirmation.json").exists()
    assert not Path(
        str(confirmation._operation_lock_target(context_a)) + ".operation.lock"
    ).exists()


def test_confirm_run_succeeds_when_executed_spec_matches_frozen_spec(tmp_path, monkeypatch):
    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    result, _ = _run_single_epoch_confirmation(tmp_path, monkeypatch,
                                               frozen_spec=spec, executed_spec=spec)
    assert result["status"] == "complete"


def test_confirm_run_refuses_on_frozen_spec_divergence(tmp_path, monkeypatch):
    frozen = {"claim_type": "formulaic_signal", "signal": "momentum(x, 20)",
              "trade_series": "trade", "position_map": "sign"}
    executed = {"claim_type": "formulaic_signal", "signal": "-zscore(y, 10)",
                "trade_series": "trade", "position_map": "sign"}
    result, _ = _run_single_epoch_confirmation(tmp_path, monkeypatch,
                                               frozen_spec=frozen, executed_spec=executed)
    assert result["status"] == "refused"
    assert result["reason"] == "frozen_spec_divergence"
    assert result["frozen_spec_sha256"] == _spec_hash(frozen)
    assert result["executed_spec_sha256"] == _spec_hash(executed)
    assert result["frozen_spec_sha256"] != result["executed_spec_sha256"]


def test_confirm_run_can_report_execution_failure_without_fabricating_spec(tmp_path, monkeypatch):
    from penrose.data import client as dataclient

    spec = {"claim_type": "formulaic_signal", "signal": "price(sig)",
            "trade_series": "trade", "position_map": "sign"}
    row = _row(claim_id="c1", pipeline_spec=spec, data_provenance={
        "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]})
    _synthesis_archive(tmp_path, "run-a2b", [row])
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [_epoch()]})
    monkeypatch.setattr(dataclient, "fetch_bundle",
                        lambda start, end, **_kwargs: _bundle(start, end))
    from penrose.pipeline import confirmation_eval
    # Migration: no executed spec is an explicit cannot_confirm execution failure, not a fake divergence.
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", lambda *_a, **_k: {
        "status": "cannot_confirm", "reason": "execution unavailable"})

    result = confirm_run("run-a2b")
    assert result["status"] == "complete"
    assert result["candidate_results"][0]["status"] == "cannot_confirm"


# --------------------------------------------------------------------------------------------- #
# A3 -- cohort authority
# --------------------------------------------------------------------------------------------- #

class _Module:
    __strategy_class__ = "unit-a3"
    __module_id__ = "unit-a3"


def _ready(claims):
    return [{"claim": c, "module": _Module()} for c in claims]


def test_cohort_authoritative_claim_keeps_declared_cohort_and_denominator(tmp_path, monkeypatch):
    monkeypatch.setattr(p7, "LEDGER", tmp_path / "ledger.tsv")
    claim = Claim(
        claim_id="confirm-c1", statement="s", mechanism="", scope="", horizon="",
        source_id="src", source_span="", claimed_metric_quote="",
        applicable_strategy_class="unit-a3", source_type="confirmation",
        search_cohort_id="synth-run-42", search_denominator=17,
        cohort_authoritative=True,
    )
    runmod._register_run_cohorts(_ready([claim]), "unit-source")

    assert claim.search_cohort_id == "synth-run-42"
    assert claim.search_denominator == 17
    rows = p7._canonicalize_ledger()
    matched = rows[rows["strategy"] == "confirm-c1"]
    assert len(matched) == 1
    assert str(matched.iloc[0]["search_cohort_id"]) == "synth-run-42"
    assert int(matched.iloc[0]["search_denominator"]) == 17


def test_cohort_authoritative_denominator_cannot_be_shrunk_by_a_later_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(p7, "LEDGER", tmp_path / "ledger.tsv")
    first = Claim(
        claim_id="confirm-c1", statement="s", mechanism="", scope="", horizon="",
        source_id="src", source_span="", claimed_metric_quote="",
        applicable_strategy_class="unit-a3", source_type="confirmation",
        search_cohort_id="synth-run-42", search_denominator=20,
        cohort_authoritative=True,
    )
    runmod._register_run_cohorts(_ready([first]), "unit-source")

    shrink_attempt = Claim(
        claim_id="confirm-c1", statement="s", mechanism="", scope="", horizon="",
        source_id="src", source_span="", claimed_metric_quote="",
        applicable_strategy_class="unit-a3", source_type="confirmation",
        search_cohort_id="synth-run-42", search_denominator=1,
        cohort_authoritative=True,
    )
    runmod._register_run_cohorts(_ready([shrink_attempt]), "unit-source")

    rows = p7._canonicalize_ledger()
    matched = rows[rows["strategy"] == "confirm-c1"]
    assert int(matched.iloc[0]["search_denominator"]) == 20   # monotonic: never shrinks


def test_cohort_authoritative_with_missing_declared_values_falls_back_with_warning(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(p7, "LEDGER", tmp_path / "ledger.tsv")
    claim = Claim(
        claim_id="confirm-c1", statement="s", mechanism="", scope="", horizon="",
        source_id="src", source_span="", claimed_metric_quote="",
        applicable_strategy_class="unit-a3", source_type="confirmation",
        search_cohort_id=None, search_denominator=None,
        cohort_authoritative=True,
    )
    runmod._register_run_cohorts(_ready([claim]), "unit-source")

    # falls back to normal per-run family-size cohort assignment (denominator = 1 claim in family)
    assert claim.search_cohort_id is not None
    assert claim.search_denominator == 1
    assert "cohort_authoritative" in capsys.readouterr().err


def test_non_authoritative_claim_still_gets_overwritten_by_per_run_family_size(tmp_path, monkeypatch):
    monkeypatch.setattr(p7, "LEDGER", tmp_path / "ledger.tsv")
    claims = [
        Claim(
            claim_id=f"paper-c{i}", statement="s", mechanism="", scope="", horizon="",
            source_id="src", source_span="", claimed_metric_quote="",
            applicable_strategy_class="unit-a3", source_type="external_source",
            search_cohort_id="stale-cohort", search_denominator=999,
        )
        for i in range(3)
    ]
    runmod._register_run_cohorts(_ready(claims), "unit-source")
    for c in claims:
        assert c.search_denominator == 3      # per-run family size, NOT the stale 999
        assert c.search_cohort_id != "stale-cohort"
