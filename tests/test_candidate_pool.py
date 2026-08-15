from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from penrose import config
from penrose.candidate_pool import (
    CandidatePoolError,
    admit_run,
    compute_staleness,
    cross_run_search_floor,
    is_registered,
    mark_state,
    pool_view,
    register_run,
    rebuild,
)
from penrose.cli import main
from penrose.generation_archive import create_base_manifest


def _canonical_hash(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _archive_run(
    run_id: str,
    *,
    whole_search: int,
    survivors: int = 1,
    root_base: Path | None = None,
) -> Path:
    base = root_base or config.SYNTHESIS_ARCHIVES
    root = base / run_id
    decisions = [
        {"claim_id": f"{run_id}-c{i + 1}", "verdict": "watch", "oos_sharpe": 0.7 + i / 10}
        for i in range(survivors)
    ]
    manifest = {
        "schema_version": 1,
        "dream_run_id": run_id,
        "synthesis_run_id": run_id,
        "source_type": "synthesized_hypothesis",
        "status": "complete",
        "generation_budget": whole_search,
        "candidates_generated": max(0, whole_search - 1),
        "artifact_dir": str(root),
        "engine_version": "engine-v1",
        "policy_version": "policy-v1",
        "data_vintage": "data-v1",
        "cost_schedule": "cost-v1",
        "pipeline_run": {"decisions": decisions},
    }
    create_base_manifest(
        root,
        manifest,
        run_id=run_id,
        source_type="synthesized_hypothesis",
    )
    shortlist = {
        "run_id": run_id,
        "engine_version": "engine-v1",
        "candidates": [
            {
                "claim_id": decision["claim_id"],
                "discovery_verdict": "watch",
                "decision_id": None,
                "shortlisted": True,
            }
            for decision in decisions
        ],
    }
    pre_registration = {
        "schema_version": 1,
        "run_id": run_id,
        "engine_version": "engine-v1",
        "confirmation_policy": {"version": "policy-v1"},
        "candidates": [
            {
                "claim_id": decision["claim_id"],
                "declared_family": {
                    "components": ["returns"],
                    "method": "time_series",
                },
                "ancestry_inputs": {},
                "discovery_decision_sha256": _canonical_hash(decision),
            }
            for decision in decisions
        ],
    }
    (root / "confirmation_shortlist.json").write_text(json.dumps(shortlist, indent=2))
    (root / "pre_registration.json").write_text(json.dumps(pre_registration, indent=2))
    return root


def test_admit_run_materializes_view_and_staleness_is_deterministic():
    _archive_run("run-a", whole_search=7, survivors=2)

    admission = admit_run("run-a")
    view = pool_view()

    assert admission["admitted_seq"] == 0
    assert len(admission["candidates"]) == 2
    assert view["runs"]["run-a"]["state"] == "fresh"
    assert view["runs"]["run-a"]["whole_search"] == 7
    assert view["cross_run_search_floor"] == 7
    assert compute_staleness(
        "run-a",
        {
            "engine_version": "engine-v1",
            "policy_version": "policy-v1",
            "data_vintage": "data-v1",
            "cost_schedule": "cost-v1",
        },
    ) == "fresh"
    assert compute_staleness("run-a", {"policy_version": "policy-v2"}) == "stale"


def test_readmission_is_idempotent_and_does_not_double_count():
    _archive_run("run-a", whole_search=5)

    first = admit_run("run-a")
    ledger_bytes = (config.CANDIDATE_POOL / "pool_ledger.jsonl").read_bytes()
    second = admit_run("run-a")

    assert second == first
    assert cross_run_search_floor() == 5
    assert (config.CANDIDATE_POOL / "pool_ledger.jsonl").read_bytes() == ledger_bytes


def test_distinct_runs_add_their_whole_search():
    _archive_run("run-a", whole_search=3)
    _archive_run("run-b", whole_search=11)

    admit_run("run-a")
    admit_run("run-b")

    assert cross_run_search_floor() == 14
    assert pool_view()["admission_count"] == 2


def test_register_zero_survivor_run_counts_floor_but_is_not_scorable():
    _archive_run("run-empty", whole_search=9, survivors=0)

    registration = register_run("run-empty")
    view = pool_view()

    assert registration["registered_seq"] == 0
    assert view["cross_run_search_floor"] == 9
    assert view["registration_count"] == 1
    assert view["admission_count"] == 0
    assert view["runs"]["run-empty"]["candidates"] == []
    assert view["runs"]["run-empty"]["scorable"] is False
    assert view["runs"]["run-empty"]["state"] == "registered"
    with pytest.raises(CandidatePoolError) as empty:
        admit_run("run-empty")
    assert empty.value.code == "zero_survivors"
    assert cross_run_search_floor() == 9


def test_register_then_admit_counts_one_run_once():
    _archive_run("run-a", whole_search=12)

    register_run("run-a")
    admission = admit_run("run-a")
    view = pool_view()

    assert admission["whole_search"] == 12
    assert view["cross_run_search_floor"] == 12
    assert view["registration_count"] == 1
    assert view["admission_count"] == 1
    assert view["runs"]["run-a"]["registered_seq"] == 0
    assert view["runs"]["run-a"]["scorable"] is True
    assert len(view["runs"]["run-a"]["candidates"]) == 1


def test_is_registered_accepts_registration_or_admission_and_validates_run_id():
    _archive_run("registered-only", whole_search=3, survivors=0)
    _archive_run("admitted", whole_search=5)

    register_run("registered-only")
    admit_run("admitted")

    assert is_registered("registered-only") is True
    assert is_registered("admitted") is True
    assert is_registered("never-seen") is False
    with pytest.raises(CandidatePoolError) as invalid:
        is_registered("../escape")
    assert invalid.value.code == "invalid_run_id"


def test_registration_admission_whole_search_disagreement_refuses_and_reports_drift():
    root = _archive_run("run-a", whole_search=5)
    register_run("run-a")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["generation_budget"] = 17
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))

    with pytest.raises(CandidatePoolError) as mismatch:
        admit_run("run-a")

    assert mismatch.value.code == "whole_search_mismatch"
    assert cross_run_search_floor() == 5
    assert pool_view()["admission_count"] == 0
    assert rebuild()["drift"] == [{
        "run_id": "run-a",
        "artifact": "synthesis_manifest.whole_search",
        "status": "mismatch",
        "expected_whole_search": 5,
        "actual_whole_search": 17,
    }]


def test_state_transitions_never_reduce_cross_run_search_floor():
    _archive_run("run-a", whole_search=13)
    observed = [cross_run_search_floor()]
    register_run("run-a")
    observed.append(cross_run_search_floor())
    admit_run("run-a")
    observed.append(cross_run_search_floor())

    for state in ("stale", "superseded", "selected", "attempted"):
        mark_state("run-a", state, reason=f"test-{state}")
        observed.append(cross_run_search_floor())

    assert observed == [0, 13, 13, 13, 13, 13, 13]
    assert pool_view()["runs"]["run-a"]["state"] == "attempted"


def test_rebuild_matches_view_and_reports_pre_registration_drift():
    root = _archive_run("run-a", whole_search=4)
    admit_run("run-a")
    expected = pool_view()

    clean = rebuild()
    assert clean == {"view": expected, "drift": []}

    pre_registration = json.loads((root / "pre_registration.json").read_text())
    pre_registration["candidates"][0]["declared_family"]["method"] = "cross_sectional"
    (root / "pre_registration.json").write_text(json.dumps(pre_registration, indent=2))

    drifted = rebuild()
    assert drifted["view"] == expected
    assert drifted["drift"]
    assert {
        (item["artifact"], item["status"])
        for item in drifted["drift"]
    } == {("pre_registration.json", "mismatch")}


def test_admit_refuses_missing_artifacts_and_zero_survivors():
    with pytest.raises(CandidatePoolError, match="manifest is missing or malformed") as missing:
        admit_run("not-there")
    assert missing.value.code == "malformed_manifest"

    _archive_run("run-empty", whole_search=9, survivors=0)
    with pytest.raises(CandidatePoolError, match="zero shortlisted survivors") as empty:
        admit_run("run-empty")
    assert empty.value.code == "zero_survivors"
    assert cross_run_search_floor() == 0


def _deterministic_ledger(base: Path) -> tuple[bytes, int]:
    syntheses = base / "syntheses"
    pool = base / "pool"
    _archive_run("run-a", whole_search=2, root_base=syntheses)
    _archive_run("run-b", whole_search=6, survivors=0, root_base=syntheses)
    old_syntheses = config.SYNTHESIS_ARCHIVES
    old_pool = config.CANDIDATE_POOL
    try:
        config.SYNTHESIS_ARCHIVES = syntheses
        config.CANDIDATE_POOL = pool
        register_run("run-a")
        admit_run("run-a")
        register_run("run-b")
        return (pool / "pool_ledger.jsonl").read_bytes(), cross_run_search_floor()
    finally:
        config.SYNTHESIS_ARCHIVES = old_syntheses
        config.CANDIDATE_POOL = old_pool


def test_same_admissions_produce_identical_ledger_bytes_and_floor(tmp_path):
    first = _deterministic_ledger(tmp_path / "first")
    second = _deterministic_ledger(tmp_path / "second")

    assert first == second


def test_mark_state_refuses_invalid_or_unknown_run():
    with pytest.raises(CandidatePoolError) as unknown:
        mark_state("run-a", "fresh")
    assert unknown.value.code == "run_not_admitted"
    with pytest.raises(CandidatePoolError) as invalid:
        mark_state("run-a", "deleted")
    assert invalid.value.code == "invalid_state"


def test_pool_cli_list_and_rebuild_are_graceful(capsys):
    _archive_run("run-a", whole_search=8)
    assert main(["pool", "admit", "run-a"]) == 0
    assert main(["pool", "list"]) == 0
    assert "cross_run_search_floor=8" in capsys.readouterr().out
    assert main(["pool", "rebuild"]) == 0
    assert "artifact_drift=none" in capsys.readouterr().out
