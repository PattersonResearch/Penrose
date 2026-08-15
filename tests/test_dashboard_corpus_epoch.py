"""Dashboard projections for corpus-epoch operations and provenance labels."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "dashboard" / "index.html"


def _isolate_dashboard(tmp_path, monkeypatch):
    from dashboard import live_server

    dash = tmp_path / "dashboard"
    reports = tmp_path / "reports"
    dash.mkdir()
    reports.mkdir()
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))
    monkeypatch.setattr(live_server, "HERE", str(dash))
    monkeypatch.setattr(live_server, "LIVE_JSON", str(dash / "live.json"))
    monkeypatch.setattr(live_server, "REPORTS_DIR", str(reports))
    monkeypatch.setattr(live_server, "REPLAY_PROGRESS_JSON", str(reports / "replay.json"))
    monkeypatch.setattr(live_server, "CAPTURE_FRESHNESS_JSON", str(reports / "capture.json"))
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setattr(live_server, "REVIEW_QUEUE", str(tmp_path / "review_queue.jsonl"))
    monkeypatch.setattr(live_server, "DREAM_RUNS", str(tmp_path / "dream.jsonl"))
    monkeypatch.setattr(live_server, "SYNTHESIS_RUNS", str(tmp_path / "synth.jsonl"))
    monkeypatch.setattr(live_server, "CORPUS_JSON", str(dash / "corpus.json"))
    monkeypatch.setattr(live_server, "_active_corpus_epoch_id", lambda: "epoch-test")
    monkeypatch.setattr(
        live_server,
        "_views",
        SimpleNamespace(
            active_review_queue=lambda: [],
            active_review_count=lambda: 0,
            active_data_requests=lambda: [],
        ),
    )
    return live_server, dash, reports


def _write_report(reports, identities):
    run_dir = reports / "corpus_epoch_rebuild" / "epoch-test"
    run_dir.mkdir(parents=True)
    report = {
        "prior_epoch": "epoch-old",
        "target_epoch": "epoch-test",
        "fresh_start_accepted": False,
        "projected_replay_coverage": {
            "structured": 7, "rescorable": 1, "unrescorable": 6,
            "rescorable_fraction": 1 / 7,
        },
        "actual_replay_coverage": {
            "structured": 7, "replayed": 1, "unrescorable": 6,
            "replayed_fraction": 1 / 7,
        },
        "engine_sha": "engine-test",
        "catalog_fingerprint": "catalog-test",
        "capability_snapshot_hash": "capability-test",
        "inventory_hash": "inventory-test",
        "replay": {
            "coverage": {"structured": 4, "source_only": 2, "spec_missing": 1},
            "counts": {"attempted": 7, "replayed": 6, "needs_data": 1},
            "reconcile": {"reconciled": 6},
            "per_identity": identities,
        },
        "eligibility": {
            "eligible_total": 4,
            "excluded_total": 3,
            "excluded_by_reason": {"synthetic": 2, "missing_spec": 1},
        },
        "old_vs_new_counts": {
            "decisions_physical": {"old": 8, "new": 9, "delta": 1},
        },
        "carry_forward_data_requests": [{"request_id": "request-1"}],
        "recovered_claims": [{"claim_id": "claim-recovered"}],
        "demoted_claims": [{"claim_id": "claim-demoted"}],
        "verification": {"reconciled": True, "checks": {"counts": True}},
        "stage_status": {"preflight": "complete", "rebuild": "complete"},
    }
    (run_dir / "migration_report.json").write_text(json.dumps(report) + "\n")
    (run_dir / "manifest.json").write_text(json.dumps({
        "created_at": "2026-07-15T12:00:00+00:00",
        "stages": {
            "preflight": {"status": "complete"},
            "activate": {"status": "complete"},
            "replay": {"status": "complete"},
            "rebuild": {"status": "complete"},
            "verify": {"status": "pending"},
        },
    }) + "\n")


def test_build_live_exposes_bounded_epoch_migration_state(tmp_path, monkeypatch):
    live_server, dash, reports = _isolate_dashboard(tmp_path, monkeypatch)
    identities = {
        f"identity-{i}": {
            "claim_id": f"claim-{i}", "status": "replayed",
            "reason": "ok", "verdict": "watch",
        }
        for i in range(205)
    }
    _write_report(reports, identities)
    (dash / "corpus.json").write_text(json.dumps({
        "corpus_epoch_id": "epoch-test", "nodes": [], "edges": [],
    }) + "\n")
    (dash / "connections.json").write_text(json.dumps({
        "corpus_epoch_id": "epoch-test", "stats": {"n_records": 0},
    }) + "\n")

    live = live_server.build_live()
    state = live["corpus_epoch_state"]

    assert state["active_epoch"] == "epoch-test"
    assert state["created_at"] == "2026-07-15T12:00:00+00:00"
    assert state["lineage"]["display"] == "epoch-old -> epoch-test"
    assert state["fresh_start_accepted"] is False
    assert state["projected_replay_coverage"]["rescorable"] == 1
    assert state["actual_replay_coverage"]["replayed"] == 1
    assert state["rebuilt"] is True
    assert state["eligibility"]["eligible_total"] == 4
    assert state["eligibility"]["excluded_total"] == 3
    assert state["replay"]["coverage"]["structured"] == 4
    assert state["replay"]["counts"]["replayed"] == 6
    assert state["replay"]["reconcile"]["reconciled"] == 6
    assert len(state["replay"]["per_identity"]) == 200
    assert state["replay"]["per_identity_total"] == 205
    assert state["replay"]["per_identity_truncated"] is True
    assert state["carry_forward_count"] == 1
    assert state["recovered_count"] == 1
    assert state["demoted_count"] == 1
    assert state["verification"]["reconciled"] is True
    assert state["stage_status"]["verify"] == "pending"
    assert live["corpus_status"]["corpus_epoch_id"] == "epoch-test"
    assert live["connections"]["corpus_epoch_id"] == "epoch-test"
    assert live["connections"]["source_file"] == "dashboard/connections.json"


def test_build_live_reports_no_epoch_rebuild_without_migration_report(tmp_path, monkeypatch):
    live_server, _dash, _reports = _isolate_dashboard(tmp_path, monkeypatch)

    state = live_server.build_live()["corpus_epoch_state"]

    assert state == {
        "active_epoch": "epoch-test",
        "rebuilt": False,
        "note": "no epoch rebuild has been run",
    }


def test_build_live_fails_soft_for_corrupt_epoch_files(tmp_path, monkeypatch):
    live_server, _dash, reports = _isolate_dashboard(tmp_path, monkeypatch)
    run_dir = reports / "corpus_epoch_rebuild" / "epoch-test"
    run_dir.mkdir(parents=True)
    (run_dir / "migration_report.json").write_text("not-json\n")

    live = live_server.build_live()

    assert isinstance(live, dict)
    assert live["corpus_epoch_state"]["active_epoch"] == "epoch-test"
    assert live["corpus_epoch_state"]["rebuilt"] is False
    assert live["corpus_epoch_state"]["note"] == "epoch migration report unavailable"


def test_build_live_projects_confirmation_reserve_capacity(tmp_path, monkeypatch):
    live_server, _dash, _reports = _isolate_dashboard(tmp_path, monkeypatch)
    monkeypatch.setattr(live_server, "_reserve_epoch_status", lambda: {
        "status": "adequate",
        "epochs": [
            {"epoch_id": "blind-1", "start": "2025-01-01", "end": "2025-06-30",
             "min_effective_obs": 80},
            {"epoch_id": "blind-2", "start": "2025-07-01", "end": "2025-12-31",
             "min_effective_obs": 20},
        ],
        "adequate_epochs": [
            {"epoch_id": "blind-1", "start": "2025-01-01", "end": "2025-06-30",
             "min_effective_obs": 80},
        ],
    })
    checkpoints = tmp_path / "confirmation_results"
    checkpoints.mkdir()
    (checkpoints / "blind-1.json").write_text("{}\n")

    reserve = live_server.build_live()["reserve"]

    assert reserve == {
        "status": "adequate",
        "epochs": [
            {"epoch_id": "blind-1", "start": "2025-01-01", "end": "2025-06-30",
             "min_effective_obs": 80, "adequate": True, "consumed": True},
            {"epoch_id": "blind-2", "start": "2025-07-01", "end": "2025-12-31",
             "min_effective_obs": 20, "adequate": False, "consumed": False},
        ],
        "counts": {"held": 2, "consumed": 1, "available": 0},
    }


def test_build_live_reserve_projection_fails_open(tmp_path, monkeypatch):
    live_server, _dash, _reports = _isolate_dashboard(tmp_path, monkeypatch)

    def unavailable():
        raise RuntimeError("reserve unavailable")

    monkeypatch.setattr(live_server, "_reserve_epoch_status", unavailable)

    assert live_server.build_live()["reserve"] == {
        "status": "unconfigured",
        "epochs": [],
        "counts": {"held": 0, "consumed": 0, "available": 0},
    }


def test_dashboard_renders_epoch_workspace_and_reconciled_provenance_labels():
    html = INDEX.read_text(encoding="utf-8")

    assert 'id="screen-corpus-epoch"' in html
    assert "{key:'corpus-epoch', title:'Evidence'" in html
    assert "function renderCorpusEpoch()" in html
    assert "DATA.corpus_epoch_state" in html
    assert "no epoch rebuild yet" in html
    assert "function epochProvenance(view, fallbackSource, refreshHint)" in html
    assert "source <code>" in html
    assert "corpus_epoch_id" in html
    # Provenance is now a plain-English footer (was a loud "LEGACY" badge): still shows the
    # legacy-vs-rebuilt distinction and the data lineage, just in honest, reader-facing wording.
    assert "Built from the legacy corpus" in html
    assert "Built from rebuilt corpus epoch " in html
    assert "renderCandidates()" in html
    assert "renderConnections()" in html
    assert "if(state.rebuilt!==true)" in html
    assert "Epoch lineage" in html
    assert "projected replay coverage" in html
    assert "actual replay coverage" in html
    assert "fresh start accepted" in html
    assert "Confirmation reserve" in html
    assert "What is an epoch?" in html
    assert "Audit & migration detail" in html
    assert "REPRODUCIBLE" in html
