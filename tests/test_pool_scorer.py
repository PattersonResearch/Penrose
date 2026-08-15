from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from penrose import config
from penrose.candidate_pool import admit_run
from penrose.cli import CONFIRM_BEST_BANNER, main
from penrose.data.contract import DataBundle, Series
from penrose.generation_archive import append_manifest_state, create_base_manifest
from penrose.pool_scorer import score_pool


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    ).encode()


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, indent=2).encode()


def _epoch(**overrides) -> dict:
    return {
        "epoch_id": "epoch-shadow",
        "start": "2025-01-01",
        "end": "2025-12-31",
        "min_effective_obs": 2_000,
        "max_tests": 5,
        **overrides,
    }


def _archive_candidate(
    run_id: str,
    *,
    dsr: float = 0.98,
    sharpe: float = 3.0,
    grounded: bool = True,
    parent: str | None = None,
    grounding_quality: float | None = None,
    series_name: str = "edge_series",
    claim_type: str = "formulaic_signal",
    period_start: str = "2020-01-01",
    period_end: str = "2021-12-31",
    admit: bool = True,
) -> str:
    root = config.SYNTHESIS_ARCHIVES / run_id
    root.mkdir(parents=True)
    claim_id = f"{run_id}-c001"
    spec = {
        "claim_type": claim_type,
        "signal": f"price({series_name})",
        "trade_series": series_name,
        "position_map": "sign",
        "confirmation_expected_direction": "positive",
        "frequency": "daily",
    }
    provenance = {
        "periods": [{"start": period_start, "end": period_end}],
        "frequency": "daily",
        "corpus_nodes": ["mechanism-1"] if grounded else [],
        "source_maturity": "established",
    }
    if parent is not None:
        provenance["parent_claim_id"] = parent
    row = {
        "claim_id": claim_id,
        "raw_hypothesis_id": f"{run_id}-raw-001",
        "raw": {
            "statement": "A declared mechanism predicts positive net returns.",
            "mechanism": "A persistent risk transfer creates the signal.",
            "inspired_by": ["mechanism-1"] if grounded else [],
        },
        "admitted": True,
        "source_maturity": "established",
        "pipeline_spec": spec,
        "data_provenance": provenance,
    }
    if grounding_quality is not None:
        row["grounding_quality"] = grounding_quality
    normalized_raw = json.dumps(row, separators=(",", ":")).encode() + b"\n"
    (root / "candidates.normalized.jsonl").write_bytes(normalized_raw)
    source_raw = b"# frozen synthesis\n"
    (root / "source.md").write_bytes(source_raw)

    decision = {
        "claim_id": claim_id,
        "verdict": "watch",
        "dsr": dsr,
        "oos_sharpe": sharpe,
    }
    shortlist = {
        "run_id": run_id,
        "candidates": [
            {
                "claim_id": claim_id,
                "discovery_verdict": "watch",
                "decision_id": None,
                "shortlisted": True,
            }
        ],
    }
    shortlist_raw = _json_bytes(shortlist)
    (root / "confirmation_shortlist.json").write_bytes(shortlist_raw)
    ancestry = {
        "inspired_by": ["mechanism-1"] if grounded else [],
        "corpus_nodes": ["mechanism-1"] if grounded else [],
    }
    if parent is not None:
        ancestry["parent_claim_id"] = [parent]
    frozen = {
        "claim_id": claim_id,
        "frozen_spec_sha256": _canonical_hash(spec),
        "expected_direction": "positive",
        "execution_contract": {"frequency": "daily"},
        "discovery_decision_sha256": _canonical_hash(decision),
        "discovery_effect": {"field": "oos_sharpe", "value": sharpe},
        "declared_family": {"components": ["carry"], "method": "single"},
        "ancestry_inputs": ancestry,
        "artifact_digests": {
            "source_sha256": hashlib.sha256(source_raw).hexdigest(),
            "normalized_candidates_sha256": hashlib.sha256(normalized_raw).hexdigest(),
            "confirmation_shortlist_sha256": hashlib.sha256(shortlist_raw).hexdigest(),
            "normalized_candidate_sha256": _canonical_hash(row),
        },
    }
    pre_registration = {
        "schema_version": 1,
        "run_id": run_id,
        "candidates": [frozen],
    }
    pre_registration_raw = _json_bytes(pre_registration)
    (root / "pre_registration.json").write_bytes(pre_registration_raw)

    manifest = {
        "schema_version": 1,
        "dream_run_id": run_id,
        "synthesis_run_id": run_id,
        "source_type": "synthesized_hypothesis",
        "status": "complete",
        "generation_budget": 10,
        "candidates_generated": 10,
        "artifact_dir": str(root),
        "engine_version": "engine-v1",
        "policy_version": "policy-v1",
        "data_vintage": "data-v1",
        "cost_schedule": "cost-v1",
        "pre_registration_sha256": hashlib.sha256(pre_registration_raw).hexdigest(),
        "pipeline_run": {"decisions": [decision]},
    }
    create_base_manifest(
        root,
        manifest,
        run_id=run_id,
        source_type="synthesized_hypothesis",
    )
    if admit:
        admit_run(run_id)
    return claim_id


def _archive_confirmed_book_member(
    run_id: str,
    *,
    epoch_id: str,
    series_name: str = "edge_series",
    claim_type: str = "formulaic_signal",
) -> str:
    claim_id = _archive_candidate(
        run_id,
        series_name=series_name,
        claim_type=claim_type,
        admit=False,
    )
    root = config.SYNTHESIS_ARCHIVES / run_id
    pre_registration_raw = (root / "pre_registration.json").read_bytes()
    graduation = {
        "schema_version": 1,
        "run_id": run_id,
        "confirmation_sha256": "c" * 64,
        "pre_registration_sha256": hashlib.sha256(pre_registration_raw).hexdigest(),
        "candidates": [
            {
                "claim_id": claim_id,
                "confirmation_test_id": "d" * 64,
                "confirmation_status": "confirmed",
                "disposition": "awaiting_human_p9",
            }
        ],
    }
    graduation_raw = _json_bytes(graduation)
    (root / "graduation.json").write_bytes(graduation_raw)
    manifest = json.loads((root / "manifest.json").read_text())
    append_manifest_state(
        root,
        {
            **manifest,
            "graduation_sha256": hashlib.sha256(graduation_raw).hexdigest(),
            "graduation_schema_version": 1,
        },
        run_id=run_id,
        source_type="synthesized_hypothesis",
    )
    frozen = json.loads(pre_registration_raw)["candidates"][0]
    approval = {
        "type": "decision",
        "proposal_kind": "confirmation_graduation",
        "verdict": "research-supported",
        "status": "approved",
        "run_id": run_id,
        "claim_id": claim_id,
        "epoch_id": epoch_id,
        "pre_registration_sha256": hashlib.sha256(pre_registration_raw).hexdigest(),
        "frozen_spec_sha256": frozen["frozen_spec_sha256"],
    }
    config.REVIEW_QUEUE.parent.mkdir(parents=True, exist_ok=True)
    with config.REVIEW_QUEUE.open("ab") as handle:
        handle.write(json.dumps(approval).encode() + b"\n")
    return claim_id


def _discovery_bundle(
    start: str = "2020-01-01",
    end: str = "2021-12-31",
    *,
    short_bars: int = 50,
) -> DataBundle:
    index = pd.date_range(start, end, freq="D", tz="UTC")
    steps = np.arange(len(index), dtype=float)
    edge_returns = 0.001 + 0.01 * np.sin(2.0 * np.pi * steps / 17.0)
    other_returns = 0.001 + 0.01 * np.cos(2.0 * np.pi * steps / 23.0)
    edge = pd.Series(
        100.0 * np.cumprod(1.0 + edge_returns),
        index=index,
    )
    other = pd.Series(
        80.0 * np.cumprod(1.0 + other_returns),
        index=index,
    )
    short = edge.iloc[:short_bars].copy()
    return DataBundle(
        series={
            "edge_series": Series("edge_series", edge, "fixture", "price"),
            "other_series": Series("other_series", other, "fixture", "price"),
            "short_series": Series("short_series", short, "fixture", "price"),
        },
        requested_window=(start, end),
        data_access_mode="development",
    )


def _fixture_discovery_loader(monkeypatch):
    from penrose.data import client as dataclient

    calls = []

    def fetch_bundle(start, end, *, access):
        calls.append({"start": start, "end": end, "access": access})
        return _discovery_bundle(start, end)

    monkeypatch.setattr(dataclient, "fetch_bundle", fetch_bundle)
    return calls


def _failed_gates(item: dict) -> set[str]:
    return {name for name, gate in item["gates"].items() if not gate["passed"]}


def _write_scheduled_attempt(epoch_id: str, lineage_id: str) -> None:
    payload = _json_bytes(
        {
            "confirmation_test_id": "a" * 64,
            "family_key": "carry::single",
            "lineage_id": lineage_id,
            "epoch_id": epoch_id,
            "result_status": "scheduled",
        }
    )
    directory = config.SYNTHESIS_ARCHIVES / "confirmation_attempts" / epoch_id
    directory.mkdir(parents=True)
    (directory / f"00000001-{hashlib.sha256(payload).hexdigest()}.json").write_bytes(
        payload
    )


def test_well_powered_grounded_candidate_passes_and_is_recommended():
    claim_id = _archive_candidate("run-good")

    report = score_pool(_epoch())

    assert report["abstained"] is False
    assert report["recommendation"]["claim_id"] == claim_id
    assert report["ranked"][0]["passed"] is True
    assert _failed_gates(report["scored"][0]) == set()


def test_underpowered_candidate_fails_only_confirmability_and_is_excluded():
    claim_id = _archive_candidate("run-thin", sharpe=0.8)

    report = score_pool(_epoch())
    item = next(row for row in report["scored"] if row["claim_id"] == claim_id)

    assert _failed_gates(item) == {"confirmability_power"}
    assert (
        item["gates"]["confirmability_power"]["reason"]
        == "required_n_exceeds_confirmability_headroom"
    )
    assert report["ranked"] == []


def test_candidate_without_grounding_fails_grounding_presence():
    claim_id = _archive_candidate("run-ungrounded", grounded=False)

    report = score_pool(_epoch())
    item = next(row for row in report["scored"] if row["claim_id"] == claim_id)

    assert _failed_gates(item) == {"grounding_presence"}
    assert item["gates"]["grounding_presence"]["reason"] == "grounding_provenance_missing"


def test_already_attempted_lineage_fails_eligibility_and_duplicate():
    claim_id = _archive_candidate("run-attempted")
    _write_scheduled_attempt(_epoch()["epoch_id"], claim_id)

    report = score_pool(_epoch())
    item = next(row for row in report["scored"] if row["claim_id"] == claim_id)

    assert _failed_gates(item) == {
        "epoch_lineage_eligibility",
        "lineage_non_duplicate",
    }
    assert (
        item["gates"]["epoch_lineage_eligibility"]["reason"]
        == "lineage_already_attempted_or_selected"
    )


def test_abstention_floor_returns_no_recommendation_and_cli_exits_zero(
    monkeypatch, capsys
):
    _archive_candidate("run-abstain")
    epoch = _epoch(
        power_contract_epoch={
            "min_discovery_dsr": 0.90,
            "abstention_floor": 10.0,
        }
    )
    monkeypatch.setattr(
        config,
        "CONFIRMATION_RESERVE",
        {"reserve_id": "fixture", "epochs": [epoch]},
    )

    report = score_pool(epoch)
    assert report["ranked"]
    assert report["abstained"] is True
    assert report["recommendation"] is None

    assert main(["confirm-best"]) == 0
    output = capsys.readouterr().out
    assert CONFIRM_BEST_BANNER in output
    assert "ABSTAIN" in output
    assert "recommendation=None" in output


def test_high_soft_score_does_not_rescue_failed_hard_gate():
    _archive_candidate(
        "run-hard-fail",
        dsr=0.999,
        sharpe=6.0,
        grounded=False,
        grounding_quality=1.0,
    )
    _archive_candidate("run-pass", dsr=0.91, sharpe=3.0, grounding_quality=0.0)

    report = score_pool(_epoch())
    failed = next(row for row in report["scored"] if row["run_id"] == "run-hard-fail")

    assert failed["score"]["excess_discovery_dsr"] > 0
    assert failed["score"]["power_margin"] > 0
    assert failed["score"]["grounding_quality"] == 1.0
    assert failed["score"]["marginal_diversity"] == 0.0
    assert failed["passed"] is False
    assert failed["rank_key"] is None
    assert all(row["run_id"] != "run-hard-fail" for row in report["ranked"])
    assert report["recommendation"]["run_id"] == "run-pass"


def test_score_pool_and_cli_are_structurally_reserve_inert(
    monkeypatch, capsys
):
    _archive_candidate("run-inert")
    epoch = _epoch()
    monkeypatch.setattr(
        config,
        "CONFIRMATION_RESERVE",
        {"reserve_id": "fixture", "epochs": [epoch]},
    )

    from penrose import confirmation, data_access
    from penrose.data import client as dataclient

    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run scorer reached reserve-spend authority")

    monkeypatch.setattr(data_access, "_mint_confirmation_access", forbidden)
    monkeypatch.setattr(confirmation, "_mint_confirmation_access", forbidden)
    monkeypatch.setattr(confirmation, "_append_attempt", forbidden)
    monkeypatch.setattr(confirmation, "confirm_run", forbidden)
    monkeypatch.setattr(dataclient, "fetch_bundle", forbidden)

    assert score_pool(epoch)["recommendation"]["run_id"] == "run-inert"
    assert main(["confirm-best"]) == 0
    output = capsys.readouterr().out
    assert CONFIRM_BEST_BANNER in output
    assert "RECOMMENDATION" in output
    assert "penrose confirm " not in output


def test_identical_inputs_produce_identical_ranking_and_report():
    _archive_candidate("run-b", dsr=0.97, sharpe=3.2)
    _archive_candidate("run-a", dsr=0.97, sharpe=3.2)

    first = score_pool(_epoch())
    second = score_pool(_epoch())

    assert first == second
    assert [item["claim_id"] for item in first["ranked"]] == [
        "run-a-c001",
        "run-b-c001",
    ]


def test_cli_no_configured_epoch_is_a_graceful_error(monkeypatch, capsys):
    monkeypatch.setattr(
        config,
        "CONFIRMATION_RESERVE",
        {"reserve_id": "unconfigured", "epochs": []},
    )

    assert main(["confirm-best"]) == 2
    output = capsys.readouterr().out
    assert CONFIRM_BEST_BANNER in output
    assert "no confirmation epochs are configured" in output


def test_empty_confirmed_book_is_neutral_zero_and_preserves_pre_slice_ranking(
    monkeypatch,
):
    _archive_candidate("run-empty-b", dsr=0.97, sharpe=3.2)
    _archive_candidate("run-empty-a", dsr=0.97, sharpe=3.2)

    from penrose.data import client as dataclient

    def forbidden(*_args, **_kwargs):
        raise AssertionError("empty confirmed book must not load discovery data")

    monkeypatch.setattr(dataclient, "fetch_bundle", forbidden)
    report = score_pool(_epoch())

    assert [row["claim_id"] for row in report["ranked"]] == [
        "run-empty-a-c001",
        "run-empty-b-c001",
    ]
    for row in report["scored"]:
        score = row["score"]
        assert score["marginal_diversity"] == 0.0
        assert row["max_correlated_book_member"] is None
        assert row["rank_key"] == round(
            score["excess_discovery_dsr"]
            + score["normalized_power_margin"]
            + score["grounding_quality"],
            12,
        )


def test_disjoint_book_replay_softly_ranks_uncorrelated_above_correlated_and_never_gates(
    monkeypatch,
):
    book_claim_id = _archive_confirmed_book_member(
        "book-prior",
        epoch_id="epoch-prior",
        series_name="edge_series",
    )
    duplicate_id = _archive_candidate(
        "run-duplicate-ish",
        series_name="edge_series",
    )
    diverse_id = _archive_candidate(
        "run-diverse",
        series_name="other_series",
    )
    failed_id = _archive_candidate(
        "run-diversity-hard-fail",
        grounded=False,
        grounding_quality=1.0,
        series_name="other_series",
    )
    calls = _fixture_discovery_loader(monkeypatch)

    report = score_pool(_epoch())
    duplicate = next(row for row in report["scored"] if row["claim_id"] == duplicate_id)
    diverse = next(row for row in report["scored"] if row["claim_id"] == diverse_id)
    failed = next(row for row in report["scored"] if row["claim_id"] == failed_id)

    assert duplicate["passed"] is True
    assert duplicate["score"]["marginal_diversity"] < 0.01
    assert duplicate["max_correlated_book_member"]["claim_id"] == book_claim_id
    assert duplicate["max_correlated_book_member"]["abs_correlation"] > 0.99
    assert diverse["passed"] is True
    assert diverse["score"]["marginal_diversity"] > 0.90
    assert report["ranked"][0]["claim_id"] == diverse_id
    assert duplicate["claim_id"] in {row["claim_id"] for row in report["ranked"]}
    assert failed["passed"] is False
    assert failed["rank_key"] is None
    assert failed["score"]["marginal_diversity"] == 0.0
    assert len(calls) == 2
    assert report["recommendation"]["max_correlated_book_member"]["claim_id"] == (
        book_claim_id
    )


def test_less_than_sixty_overlapping_bars_is_unknown_with_zero_credit(monkeypatch):
    _archive_confirmed_book_member(
        "book-short",
        epoch_id="epoch-prior",
        series_name="short_series",
    )
    claim_id = _archive_candidate("run-short-overlap", series_name="edge_series")
    _fixture_discovery_loader(monkeypatch)

    report = score_pool(_epoch())
    row = next(item for item in report["scored"] if item["claim_id"] == claim_id)

    assert row["passed"] is True
    assert row["score"]["marginal_diversity"] == 0.0
    assert row["max_correlated_book_member"] is None


def test_same_epoch_confirmed_member_is_excluded_before_replay(monkeypatch):
    _archive_confirmed_book_member(
        "book-same-epoch",
        epoch_id=_epoch()["epoch_id"],
    )
    claim_id = _archive_candidate("run-same-epoch")

    from penrose.data import client as dataclient

    def forbidden(*_args, **_kwargs):
        raise AssertionError("same-epoch book member must be excluded before replay")

    monkeypatch.setattr(dataclient, "fetch_bundle", forbidden)
    report = score_pool(_epoch())
    row = next(item for item in report["scored"] if item["claim_id"] == claim_id)

    assert row["score"]["marginal_diversity"] == 0.0
    assert row["max_correlated_book_member"] is None


def test_diversity_replay_is_development_only_and_never_mints_reserve(
    monkeypatch,
):
    epoch = _epoch()
    monkeypatch.setattr(
        config,
        "CONFIRMATION_RESERVE",
        {"reserve_id": "fixture", "epochs": [epoch]},
    )
    _archive_confirmed_book_member(
        "book-reserve-inert",
        epoch_id="epoch-prior",
    )
    claim_id = _archive_candidate("run-reserve-inert")
    calls = _fixture_discovery_loader(monkeypatch)

    from penrose import confirmation, data_access

    def forbidden(*_args, **_kwargs):
        raise AssertionError("diversity replay reached reserve mint authority")

    monkeypatch.setattr(data_access, "_mint_confirmation_access", forbidden)
    monkeypatch.setattr(confirmation, "_mint_confirmation_access", forbidden)
    report = score_pool(epoch)
    row = next(item for item in report["scored"] if item["claim_id"] == claim_id)

    assert row["passed"] is True
    assert len(calls) == 1
    assert calls[0]["start"] == "2020-01-01"
    assert calls[0]["end"] == "2021-12-31"
    assert calls[0]["access"].mode == "development"
    assert calls[0]["access"].epoch_id is None


def test_nonformulaic_or_unloadable_book_member_degrades_to_zero(monkeypatch):
    _archive_confirmed_book_member(
        "book-nonformulaic",
        epoch_id="epoch-prior",
        claim_type="predictive_regression",
    )
    claim_id = _archive_candidate("run-graceful-diversity")
    _fixture_discovery_loader(monkeypatch)

    report = score_pool(_epoch())
    row = next(item for item in report["scored"] if item["claim_id"] == claim_id)
    assert row["passed"] is True
    assert row["score"]["marginal_diversity"] == 0.0
    assert row["max_correlated_book_member"] is None

    from penrose.data import client as dataclient

    monkeypatch.setattr(
        dataclient,
        "fetch_bundle",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("fixture discovery loader unavailable")
        ),
    )
    second = score_pool(_epoch())
    second_row = next(
        item for item in second["scored"] if item["claim_id"] == claim_id
    )
    assert second_row["passed"] is True
    assert second_row["score"]["marginal_diversity"] == 0.0
