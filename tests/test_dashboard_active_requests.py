"""Regression tests for the dashboard's canonical active data-request view."""
from __future__ import annotations

import json
import re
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
    monkeypatch.setattr(live_server, "_active_corpus_epoch_id", lambda: None)
    return live_server, dash


def test_blocker_surfaces_read_active_requests_not_raw_history():
    html = INDEX.read_text(encoding="utf-8")

    assert "active_data_requests: []," in html
    assert "active_data_requests: _lv.active_data_requests || PLACEHOLDER.active_data_requests" in html
    # Invariant (not exact layout): the blocker count and the request list both
    # derive from the CANONICAL active view, tolerant of whitespace/refactors.
    assert re.search(r"dataReqCount\s*=\s*\(DATA\.active_data_requests\s*\|\|\s*\[\]\)\.length", html)
    assert re.search(r"reqs\s*=\s*\(DATA\.active_data_requests\s*\|\|\s*\[\]\)", html)
    # The security-relevant invariant: raw history is NEVER read for active blockers.
    assert "DATA.data_requests" not in html

    # The data-request renderer still surfaces the claim + missing-series fields
    # (only its source array + card/modal variable name changed; behaviour preserved).
    assert re.search(r"\b(?:r|row)\.claim_id\b", html)
    assert re.search(r"\b(?:r|row)\.missing_series\b", html)


def test_build_live_keeps_raw_history_separate_from_active_requests(tmp_path, monkeypatch):
    live_server, dash = _isolate_dashboard(tmp_path, monkeypatch)
    raw_history = [
        {"claim_id": "junk-1", "missing_series": ["the"]},
        {"claim_id": "junk-2", "missing_series": ["unit", "backtest"]},
        {"claim_id": "junk-3", "missing_series": ["saw"]},
    ]
    active = [{"claim_id": "claim-live", "missing_series": ["btc_perp_close_1d"]}]
    (dash / "live.json").write_text(json.dumps({"data_requests": raw_history}) + "\n")
    monkeypatch.setattr(
        live_server,
        "_views",
        SimpleNamespace(active_data_requests=lambda: active, active_review_count=lambda: 0),
    )
    monkeypatch.setattr(live_server, "_START_PID", 4242)
    monkeypatch.setattr(live_server, "_START_SHA", "start-sha")
    monkeypatch.setattr(live_server, "_STARTED_AT", "2026-01-01T00:00:00Z")
    monkeypatch.setattr(live_server, "_git_head_sha", lambda: "start-sha")

    live = live_server.build_live()

    assert live["data_requests"] == raw_history
    assert live["active_data_requests"] == active
    assert len(live["active_data_requests"]) == 1
    assert len(live["active_data_requests"]) != len(live["data_requests"])
    assert live["server_meta"]["engine_sha_at_start"] == "start-sha"
