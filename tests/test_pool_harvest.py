from __future__ import annotations

import copy
import hashlib
import inspect
import json

import pytest

from penrose import candidate_pool, config, confirmation, pool_scorer
from penrose.candidate_pool import CandidatePoolError
from penrose.cli import main
from penrose.corpus import reserve_epoch_status
from penrose.pipeline import confirmation_eval
from test_confirmation_integrity import (
    _add_pool_registration_run,
    _configure_pool_confirmation_run,
    _strict_shortlist,
)


def _configure_harvest_run(
    tmp_path,
    monkeypatch,
    *,
    run_id: str = "harvest-run",
    whole_search: int = 11,
    candidates: int = 1,
    dsr: float = 0.98,
):
    """Adapt the 4b-ii confirmation fixture into a scorer-passable pool run."""
    root, rows = _configure_pool_confirmation_run(
        tmp_path,
        monkeypatch,
        run_id=run_id,
        whole_search=whole_search,
        candidates=candidates,
    )
    for row in rows:
        row["pipeline_spec"] = {
            **row["pipeline_spec"],
            "confirmation_expected_direction": "positive",
            "frequency": "daily",
        }
        row["raw"] = {
            **row["raw"],
            "mechanism": "A persistent risk transfer creates the signal.",
            "inspired_by": ["mechanism-1"],
        }
        row["source_maturity"] = "established"
        row["data_provenance"] = {
            **row["data_provenance"],
            "frequency": "daily",
            "corpus_nodes": ["mechanism-1"],
            "source_maturity": "established",
        }

    normalized_path = root / "candidates.normalized.jsonl"
    normalized_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    decisions = []
    for index, row in enumerate(rows):
        decisions.append(
            {
                "claim_id": row["claim_id"],
                "verdict": "watch",
                "dsr": dsr - index / 100,
                "holdout_sharpe": 3.0,
            }
        )
    manifest["pipeline_run"] = {"decisions": decisions}

    shortlist = _strict_shortlist(
        run_id,
        [
            {
                "claim_id": row["claim_id"],
                "shortlisted": True,
            }
            for row in rows
        ],
    )
    shortlist_path = root / "confirmation_shortlist.json"
    shortlist_path.write_text(json.dumps(shortlist, indent=2), encoding="utf-8")

    common_artifact_digests = {
        "source_sha256": hashlib.sha256(
            (root / "source.md").read_bytes()
        ).hexdigest(),
        "normalized_candidates_sha256": hashlib.sha256(
            normalized_path.read_bytes()
        ).hexdigest(),
        "confirmation_shortlist_sha256": hashlib.sha256(
            shortlist_path.read_bytes()
        ).hexdigest(),
    }
    pre_registration = {
        "schema_version": 1,
        "run_id": run_id,
        "candidates": [
            {
                "claim_id": row["claim_id"],
                "frozen_spec_sha256": confirmation._spec_hash(
                    row["pipeline_spec"]
                ),
                "expected_direction": "positive",
                "execution_contract": {"frequency": "daily"},
                "discovery_decision_sha256": hashlib.sha256(
                    confirmation._canonical_bytes(decision)
                ).hexdigest(),
                "discovery_effect": confirmation_eval.discovery_effect(decision),
                "declared_family": {
                    "components": ["carry"],
                    "method": "single",
                },
                "ancestry_inputs": {"inspired_by": ["mechanism-1"]},
                "artifact_digests": {
                    **common_artifact_digests,
                    "normalized_candidate_sha256": hashlib.sha256(
                        confirmation._canonical_bytes(row)
                    ).hexdigest(),
                },
            }
            for row, decision in zip(rows, decisions)
        ],
    }
    pre_registration_path = root / "pre_registration.json"
    pre_registration_path.write_text(
        json.dumps(pre_registration, indent=2),
        encoding="utf-8",
    )
    manifest["pre_registration_sha256"] = hashlib.sha256(
        pre_registration_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    raw_epoch = {
        "epoch_id": "harvest-epoch",
        "start": "2024-01-01",
        "end": "2028-12-31",
        "min_effective_obs": 2_000,
        "max_tests": 5,
    }
    monkeypatch.setattr(
        config,
        "CONFIRMATION_RESERVE",
        {"reserve_id": "harvest-fixture", "epochs": [raw_epoch]},
    )
    status = reserve_epoch_status(config.CONFIRMATION_RESERVE)
    assert status["status"] == "adequate"
    epoch = status["adequate_epochs"][0]

    candidate_pool.admit_run(run_id)
    return root, rows, epoch


def _receipt_path(harvest_id: str):
    return (
        config.CANDIDATE_POOL
        / candidate_pool.HARVESTS_DIR
        / f"{harvest_id}.json"
    )


def _mint_counter(monkeypatch):
    calls = []
    original = confirmation._mint_confirmation_access

    def counted(reserve, epoch_id):
        calls.append(epoch_id)
        return original(reserve, epoch_id)

    monkeypatch.setattr(confirmation, "_mint_confirmation_access", counted)
    return calls


def _crash_first_harvest_result_write(monkeypatch):
    original = candidate_pool.write_harvest_result
    calls = []

    def crash_after_checkpoint(harvest_id, result):
        calls.append(harvest_id)
        raise CandidatePoolError(
            "simulated_result_publish_crash",
            "simulated crash after the candidate checkpoint was published",
        )

    monkeypatch.setattr(
        candidate_pool,
        "write_harvest_result",
        crash_after_checkpoint,
    )
    return original, calls


def test_write_harvest_receipt_freezes_campaign_floor_deterministically_and_idempotently(
    tmp_path,
    monkeypatch,
):
    _root, _rows, epoch = _configure_harvest_run(tmp_path, monkeypatch)
    _add_pool_registration_run(
        tmp_path,
        run_id="harvest-campaign-history",
        whole_search=29,
    )
    live_floor = candidate_pool.cross_run_search_floor()

    first = candidate_pool.write_harvest_receipt(
        epoch,
        approver="  reserve-chair  ",
        slot_budget=2,
    )
    path = _receipt_path(first["harvest_id"])
    immutable_bytes = path.read_bytes()
    second = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
        slot_budget=2,
    )

    assert first["abstained"] is False
    assert first["harvest_id"] == second["harvest_id"]
    assert first["receipt"] == second["receipt"]
    assert path.read_bytes() == immutable_bytes
    assert candidate_pool.load_harvest_receipt(first["harvest_id"]) == first["receipt"]
    assert first["harvest_id"] == hashlib.sha256(
        candidate_pool._canonical_bytes(
            {
                key: value
                for key, value in first["receipt"].items()
                if key != "harvest_id"
            }
        )
    ).hexdigest()
    assert candidate_pool.harvest_receipt_sha256(first["harvest_id"]) == hashlib.sha256(
        immutable_bytes
    ).hexdigest()
    receipt = first["receipt"]
    assert set(receipt) == {
        "schema_version",
        "harvest_id",
        "selected",
        "pool_snapshot",
        "pool_ledger_sha256",
        "frozen_cross_run_search_floor",
        "scorer_version",
        "selected_candidate_evidence",
        "scored_table",
        "scored_table_sha256",
        "engine_version",
        "policy_version",
        "config_digests",
        "epoch",
        "operator_authorization",
        "book_snapshot",
        "diversity",
    }
    assert receipt["frozen_cross_run_search_floor"] == sum(
        item["whole_search"] for item in receipt["pool_snapshot"]
    )
    assert receipt["frozen_cross_run_search_floor"] == live_floor
    assert receipt["operator_authorization"] == {
        "approver": "reserve-chair",
        "slot_budget": 2,
    }
    assert receipt["book_snapshot"] is None
    assert receipt["diversity"] is None


@pytest.mark.parametrize(
    "mutated_field",
    ["approver", "scored_table", "config_digest", "scorer_policy"],
)
def test_full_receipt_binding_refuses_any_in_place_mutation_before_spend(
    tmp_path,
    monkeypatch,
    mutated_field,
):
    root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id=f"harvest-binding-{mutated_field}",
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    tampered = copy.deepcopy(frozen["receipt"])
    if mutated_field == "approver":
        tampered["operator_authorization"]["approver"] = "forged-chair"
    elif mutated_field == "scored_table":
        tampered["scored_table"][0]["rank_key"] += 0.01
    elif mutated_field == "config_digest":
        tampered["config_digests"]["gate_config_sha256"] = "0" * 64
    else:
        tampered["epoch"]["scorer_policy"]["min_dsr"] = 0.0
    _receipt_path(frozen["harvest_id"]).write_bytes(
        candidate_pool._canonical_bytes(tampered) + b"\n"
    )
    mint_calls = _mint_counter(monkeypatch)

    with pytest.raises(CandidatePoolError) as exc:
        candidate_pool.load_harvest_receipt(frozen["harvest_id"])
    result = confirmation.confirm_harvest(frozen["harvest_id"])

    assert exc.value.code == "harvest_id_binding_mismatch"
    assert result["status"] == "refused"
    assert result["reason"] == "harvest_id_binding_mismatch"
    assert result["holdout_consumed"] is False
    assert mint_calls == []
    assert candidate_pool.load_harvest_result(frozen["harvest_id"]) is None
    assert not (root / "confirmation_locks").exists()


def test_write_harvest_receipt_abstains_without_writing_a_receipt(
    tmp_path,
    monkeypatch,
):
    _root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-abstains",
        dsr=0.10,
    )

    result = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )

    assert result == {"abstained": True, "recommendation": None}
    harvest_dir = config.CANDIDATE_POOL / candidate_pool.HARVESTS_DIR
    assert not harvest_dir.exists()


def test_confirm_harvest_confirms_only_selected_candidate_and_charges_live_campaign_floor(
    tmp_path,
    monkeypatch,
):
    root, rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-one-of-two",
        whole_search=13,
        candidates=2,
    )
    _add_pool_registration_run(
        tmp_path,
        run_id="harvest-wide-campaign",
        whole_search=37,
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    selected_id = frozen["receipt"]["selected"]["claim_id"]
    other_id = next(row["claim_id"] for row in rows if row["claim_id"] != selected_id)
    live_floor = candidate_pool.cross_run_search_floor()
    spend_anchor = candidate_pool.pool_ledger_anchor()
    ledger_raw = (config.CANDIDATE_POOL / candidate_pool.LEDGER_NAME).read_bytes()
    assert spend_anchor == {
        "pool_ledger_sha256": hashlib.sha256(ledger_raw).hexdigest(),
        "record_count": len(ledger_raw.splitlines()),
    }

    result = confirmation.confirm_harvest(frozen["harvest_id"])

    assert result["status"] == "complete", result
    assert result["candidate_result"]["status"] == "confirmed"
    # The confirmation Claim id is the per-epoch composite `{claim_id}-confirm-{epoch_id}`
    # (shared _confirm_one_candidate behavior); the receipt selection stays the raw id.
    assert result["selected"]["claim_id"] == selected_id
    assert result["candidate_result"]["claim_id"].startswith(f"{selected_id}-confirm-")
    assert result["candidate_result"]["search_denominator"] == live_floor
    assert result["candidate_result"]["pool_search_floor"] == live_floor
    assert result["live_cross_run_search_floor"] == live_floor
    assert result["pool_ledger_anchor"] == spend_anchor
    assert result["candidate_result"]["pool_ledger_anchor"] == spend_anchor
    assert other_id not in json.dumps(result, sort_keys=True)
    assert not (root / "confirmation.json").exists()
    assert candidate_pool.load_harvest_result(frozen["harvest_id"]) == result
    result_files = list(
        (config.CANDIDATE_POOL / candidate_pool.HARVESTS_DIR).glob("*.result.json")
    )
    assert result_files == [
        config.CANDIDATE_POOL
        / candidate_pool.HARVESTS_DIR
        / f"{frozen['harvest_id']}.result.json"
    ]
    assert candidate_pool.pool_view()["runs"][root.name]["state"] == "attempted"
    confirmed_claim_ids = {
        json.loads(path.read_text(encoding="utf-8")).get("claim_id")
        for path in (root / "confirmation_results").rglob("*.json")
    }
    assert confirmed_claim_ids
    assert all(cid.startswith(f"{selected_id}-confirm-") for cid in confirmed_claim_ids)
    assert not any(cid.startswith(f"{other_id}-confirm-") for cid in confirmed_claim_ids)


@pytest.mark.parametrize(
    ("failure_mode", "expected_code"),
    [
        ("regate", "harvest_regate_failed"),
        ("prefix", "pool_snapshot_not_prefix"),
        ("floor", "live_floor_below_frozen_floor"),
    ],
)
def test_confirm_harvest_refuses_before_mint_when_frozen_authority_no_longer_matches(
    tmp_path,
    monkeypatch,
    failure_mode,
    expected_code,
):
    root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id=f"harvest-refusal-{failure_mode}",
    )
    _add_pool_registration_run(
        tmp_path,
        run_id=f"campaign-refusal-{failure_mode}",
        whole_search=17,
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    mint_calls = _mint_counter(monkeypatch)

    if failure_mode == "regate":
        monkeypatch.setattr(
            pool_scorer,
            "hard_gate_candidate",
            lambda *args, **kwargs: {
                "passed": False,
                "gates": {
                    "epoch_lineage_eligibility": {
                        "passed": False,
                        "reason": "fresh_spend_ineligible",
                    }
                },
            },
        )
    else:
        live_view = candidate_pool.pool_view()
        tampered = copy.deepcopy(live_view)
        if failure_mode == "prefix":
            tampered["runs"] = dict(reversed(list(tampered["runs"].items())))
        else:
            tampered["cross_run_search_floor"] -= 1
        monkeypatch.setattr(
            candidate_pool,
            "pool_view",
            lambda: copy.deepcopy(tampered),
        )

    result = confirmation.confirm_harvest(frozen["harvest_id"])

    assert result["status"] == "refused"
    assert result["reason"] == expected_code
    assert result["holdout_consumed"] is False
    assert mint_calls == []
    assert candidate_pool.load_harvest_result(frozen["harvest_id"]) is None
    assert not (root / "confirmation_locks").exists()
    attempts = config.SYNTHESIS_ARCHIVES / "confirmation_attempts"
    assert not attempts.exists() or list(attempts.rglob("*.json")) == []


def test_confirm_harvest_is_idempotent_without_a_second_mint_or_burn(
    tmp_path,
    monkeypatch,
):
    root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-idempotent",
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    mint_calls = _mint_counter(monkeypatch)

    first = confirmation.confirm_harvest(frozen["harvest_id"])
    first_result_bytes = (
        config.CANDIDATE_POOL
        / candidate_pool.HARVESTS_DIR
        / f"{frozen['harvest_id']}.result.json"
    ).read_bytes()
    first_lock_bytes = {
        path.relative_to(root): path.read_bytes()
        for path in (root / "confirmation_locks").rglob("*")
        if path.is_file()
    }
    second = confirmation.confirm_harvest(frozen["harvest_id"])

    assert first["status"] == "complete", first
    assert second == first
    assert mint_calls == ["harvest-epoch"]
    assert (
        config.CANDIDATE_POOL
        / candidate_pool.HARVESTS_DIR
        / f"{frozen['harvest_id']}.result.json"
    ).read_bytes() == first_result_bytes
    assert {
        path.relative_to(root): path.read_bytes()
        for path in (root / "confirmation_locks").rglob("*")
        if path.is_file()
    } == first_lock_bytes


def test_confirm_harvest_resumes_checkpoint_after_result_publish_crash_without_second_mint(
    tmp_path,
    monkeypatch,
):
    root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-resume-checkpoint",
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    mint_calls = _mint_counter(monkeypatch)
    original_write, publish_calls = _crash_first_harvest_result_write(monkeypatch)

    crashed = confirmation.confirm_harvest(frozen["harvest_id"])

    assert crashed["status"] == "refused"
    assert crashed["reason"] == "simulated_result_publish_crash"
    assert mint_calls == ["harvest-epoch"]
    assert publish_calls == [frozen["harvest_id"]]
    assert candidate_pool.load_harvest_result(frozen["harvest_id"]) is None
    assert list((root / "confirmation_results").rglob("*.json"))
    assert candidate_pool.pool_view()["runs"][root.name]["state"] == "fresh"

    monkeypatch.setattr(candidate_pool, "write_harvest_result", original_write)
    resumed = confirmation.confirm_harvest(frozen["harvest_id"])

    assert resumed["status"] == "complete", resumed
    assert resumed["candidate_result"]["status"] == "confirmed"
    assert resumed["holdout_consumed"] is True
    assert mint_calls == ["harvest-epoch"]
    assert candidate_pool.load_harvest_result(frozen["harvest_id"]) == resumed
    assert candidate_pool.pool_view()["runs"][root.name]["state"] == "attempted"


def test_confirm_harvest_does_not_regate_an_already_burned_checkpoint(
    tmp_path,
    monkeypatch,
):
    _root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-resume-skips-regate",
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    mint_calls = _mint_counter(monkeypatch)
    original_write, _publish_calls = _crash_first_harvest_result_write(monkeypatch)

    crashed = confirmation.confirm_harvest(frozen["harvest_id"])
    assert crashed["reason"] == "simulated_result_publish_crash"
    assert mint_calls == ["harvest-epoch"]

    monkeypatch.setattr(candidate_pool, "write_harvest_result", original_write)

    def fail_if_regated(*args, **kwargs):
        raise AssertionError("an already-burned checkpoint must not be re-gated")

    monkeypatch.setattr(pool_scorer, "hard_gate_candidate", fail_if_regated)
    resumed = confirmation.confirm_harvest(frozen["harvest_id"])

    assert resumed["status"] == "complete", resumed
    assert resumed["holdout_consumed"] is True
    assert mint_calls == ["harvest-epoch"]


def test_confirm_harvest_existing_result_repairs_lost_attempted_marker(
    tmp_path,
    monkeypatch,
):
    root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-repair-marker",
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    mint_calls = _mint_counter(monkeypatch)

    first = confirmation.confirm_harvest(frozen["harvest_id"])
    assert first["status"] == "complete", first
    assert candidate_pool.pool_view()["runs"][root.name]["state"] == "attempted"

    ledger_path = config.CANDIDATE_POOL / candidate_pool.LEDGER_NAME
    ledger_lines = ledger_path.read_bytes().splitlines(keepends=True)
    lost_marker = json.loads(ledger_lines[-1])
    assert lost_marker["kind"] == "state"
    assert lost_marker["run_id"] == root.name
    assert lost_marker["state"] == "attempted"
    assert lost_marker["reason"] == frozen["harvest_id"]
    ledger_path.write_bytes(b"".join(ledger_lines[:-1]))
    assert candidate_pool.pool_view()["runs"][root.name]["state"] == "fresh"

    resumed = confirmation.confirm_harvest(frozen["harvest_id"])

    assert resumed == first
    assert mint_calls == ["harvest-epoch"]
    repaired = candidate_pool.pool_view()["runs"][root.name]
    assert repaired["state"] == "attempted"
    assert repaired["state_reason"] == frozen["harvest_id"]


def test_confirm_harvest_structurally_uses_shared_candidate_core_as_the_single_mint(
    tmp_path,
    monkeypatch,
):
    _root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-single-mint",
    )
    frozen = candidate_pool.write_harvest_receipt(
        epoch,
        approver="reserve-chair",
    )
    mint_calls = _mint_counter(monkeypatch)
    harvest_source = inspect.getsource(confirmation._confirm_harvest_locked)

    result = confirmation.confirm_harvest(frozen["harvest_id"])

    assert result["status"] == "complete", result
    assert mint_calls == ["harvest-epoch"]
    assert "_confirm_one_candidate(" in harvest_source
    assert "_mint_confirmation_access" not in harvest_source
    assert "HoldoutBurnCapability" not in harvest_source


def test_harvest_requires_explicit_approver_in_api_and_cli(
    tmp_path,
    monkeypatch,
    capsys,
):
    _root, _rows, epoch = _configure_harvest_run(
        tmp_path,
        monkeypatch,
        run_id="harvest-approver",
    )

    for approver in ("", "   ", None):
        with pytest.raises(CandidatePoolError) as exc:
            candidate_pool.write_harvest_receipt(epoch, approver=approver)
        assert exc.value.code == "approver_required"

    with pytest.raises(SystemExit) as cli_exit:
        main(["pool", "harvest", "--epoch", epoch["epoch_id"]])

    assert cli_exit.value.code == 2
    assert "--approver" in capsys.readouterr().err
