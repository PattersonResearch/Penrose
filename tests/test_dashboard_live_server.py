"""Deterministic tests for the dashboard's read-only state projections."""
from __future__ import annotations

import json
import errno
from datetime import datetime, timezone
from pathlib import Path


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_finite_json_sanitizes_non_finite_floats_for_strict_json():
    """/live.json and the embedded blob must be STRICT-JSON valid. Python's json.dumps
    emits bare NaN/Infinity by default — valid JS but rejected by the browser's
    fetch().json(), which silently broke the live activity/status poll. _finite_json must
    map non-finite floats to null so json.loads (strict) round-trips the payload."""
    from dashboard import live_server

    payload = {
        "progress": {"running": True, "psr": float("nan")},
        "metrics": {"sharpe": float("inf"), "dd": float("-inf"), "ok": 1.5},
        "rows": [{"x": float("nan")}, {"x": 2.0}],
    }
    cleaned = live_server._finite_json(payload)
    # Strict JSON: allow_nan=False must NOT raise, and json.loads must accept the output.
    text = json.dumps(cleaned, allow_nan=False)
    back = json.loads(text)
    assert back["progress"]["running"] is True
    assert back["progress"]["psr"] is None
    assert back["metrics"]["sharpe"] is None
    assert back["metrics"]["dd"] is None
    assert back["metrics"]["ok"] == 1.5
    assert back["rows"][0]["x"] is None
    assert back["rows"][1]["x"] == 2.0


def test_progress_surfaces_stale_as_idle_and_fresh_as_running(tmp_path, monkeypatch):
    from dashboard import live_server

    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    progress = dashboard / "progress.json"
    monkeypatch.setattr(live_server, "HERE", str(dashboard))

    def served_progress():
        bodies = []
        handler = object.__new__(live_server.Handler)
        handler.path = "/progress.json"
        handler._authorize_origin = lambda: True
        handler._serve = lambda body, *_args, **_kwargs: bodies.append(json.loads(body))
        handler.do_GET()
        return bodies[0]

    progress.write_text(json.dumps({
        "running": True,
        "stage": "evaluate",
        "updated_at": "2000-01-01T00:00:00+00:00",
    }))
    stale_live = live_server.build_live()["progress"]
    assert stale_live["running"] is False
    assert stale_live["stale"] is True
    assert served_progress()["running"] is False

    progress.write_text(json.dumps({
        "running": True,
        "stage": "evaluate",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }))
    assert live_server.build_live()["progress"]["running"] is True
    assert served_progress()["running"] is True


def test_oversize_inbox_pdf_preview_returns_413(tmp_path, monkeypatch):
    from dashboard import live_server

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "large.pdf").write_bytes(
        b"x" * (live_server.INBOX_PREVIEW_MAX_BYTES + 1))
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))

    handler = object.__new__(live_server.Handler)
    handler.path = "/inbox-file/large.pdf"
    handler.command = "GET"
    handler._authorize_origin = lambda: True
    errors = []
    handler.send_error = lambda status, message: errors.append((status, message))
    handler._serve = lambda *args, **kwargs: errors.append((200, "served"))

    handler.do_GET()

    assert errors == [(413, "inbox file exceeds preview size limit")]


def test_invalid_utf8_report_returns_404(tmp_path, monkeypatch):
    from dashboard import live_server

    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "invalid.md").write_bytes(b"valid prefix\xffinvalid utf-8")
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))

    handler = object.__new__(live_server.Handler)
    handler.path = "/report/invalid"
    handler.command = "GET"
    handler._authorize_origin = lambda: True
    responses = []
    handler.send_error = lambda status, message: responses.append((status, message))
    handler._serve = lambda *args, **kwargs: responses.append((200, "served"))

    handler.do_GET()

    assert responses == [(404, "report not found")]


def test_dashboard_modal_cleanup_and_poll_ownership_guards_are_present():
    index = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text()

    assert "URL.revokeObjectURL(RAW_RECORD_URL)" in index
    assert "if(modal.id==='decision-modal')revokeRawRecordUrl()" in index
    assert "window.__lastPend=(DATA.review_queue||[])" in index
    assert "window.__lastPend||0" not in index
    assert "const mayRenderTerminal = !LIVE_RENDER_STATE.fastSeen" in index
    assert "else if(wasRunning && refreshLiveNow)" in index


def test_decision_archive_separates_current_from_history(tmp_path, monkeypatch):
    from dashboard import live_server

    path = tmp_path / "decisions.jsonl"
    _jsonl(path, [
        {"decision_id": "d1", "claim_id": "c1", "verdict": "kill",
         "kill_reason": "no_oos_edge", "logged_at": "2026-01-01T00:00:00Z"},
        {"decision_id": "d1", "claim_id": "c1", "verdict": "underpowered",
         "kill_reason": "below_detection_floor", "logged_at": "2026-02-01T00:00:00Z"},
        {"decision_id": "d2", "claim_id": "c2", "verdict": "kill",
         "kill_reason": "in_sample_only", "logged_at": "2026-03-01T00:00:00Z"},
        {"type": "supersession_marker", "decision_id": "d2", "claim_id": "c2",
         "verdict": "superseded", "prior_verdict": "kill"},
    ])
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(path))

    archive = live_server._read_decision_archive()
    summary = archive["summary"]
    assert summary["physical_rows"] == 4
    assert summary["decision_versions"] == 3
    assert summary["live_decisions"] == 1
    assert summary["historical_versions"] == 2
    assert summary["supersession_markers"] == 1
    assert summary["verdicts"] == {"underpowered": 1}

    by_row = {item["row_no"]: item for item in archive["items"]}
    assert by_row[1]["current"] is False
    assert by_row[2]["current"] is True
    assert by_row[3]["current"] is False


def test_decision_archive_compacts_metrics_and_skips_bad_rows(tmp_path, monkeypatch):
    from dashboard import live_server

    path = tmp_path / "decisions.jsonl"
    path.write_text(
        "not-json\n"
        + json.dumps({
            "decision_id": "d1", "source_id": "paperA", "verdict": "kill",
            "reproduction": {"parameters": {"claim": {
                "statement": "A trend-following signal survives the declared check.",
            }}},
            "metrics": {"dsr": 0.1, "resolution": {"more_oos_bars_needed": 50},
                        "large_internal_blob": list(range(100))},
        }) + "\n"
    )
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(path))
    calls = {"count": 0}

    def _titles():
        calls["count"] += 1
        return {"paperA": "Strategy six: Slow trend following, long and short"}

    monkeypatch.setattr(live_server._views, "source_display_titles", _titles)

    archive = live_server._read_decision_archive()
    assert calls["count"] == 1
    assert archive["summary"]["physical_rows"] == 1
    assert archive["items"][0]["metrics"] == {
        "dsr": 0.1, "resolution": {"more_oos_bars_needed": 50}}
    assert archive["items"][0]["statement"] == (
        "A trend-following signal survives the declared check."
    )
    assert archive["items"][0]["source_title"] == (
        "Strategy six: Slow trend following, long and short"
    )


def test_compact_decision_display_enrichment_is_fail_soft():
    from dashboard import live_server

    compact = live_server._compact_decision(
        {"source_id": "paperA", "reproduction": {"parameters": []}},
        current=True,
        row_no=1,
        title_map=[],
    )

    assert compact["statement"] == ""
    assert compact["source_title"] == ""


def test_recent_kill_cards_clamp_statement_and_show_source_label():
    index = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text()
    recent_kills = index[
        index.index("function overviewRecentKillsHtml()"):
        index.index("function overviewPrinciplesHtml()")
    ]

    assert "-webkit-line-clamp:2" in recent_kills
    assert "title=\"'+esc(title)+'\"" in recent_kills
    assert "from '+esc(sourceTitle)" in recent_kills


def test_recent_runs_include_bounded_per_claim_summaries(tmp_path, monkeypatch):
    from dashboard import live_server

    decisions = []
    claims = []
    for index in range(14):
        claim_id = f"human-source-c{index + 1}"
        decisions.append({
            "claim_id": claim_id,
            "decision_id": f"decision-{index + 1}",
            "verdict": "watch" if index else "kill",
            **({"claim_statement": "Decision-owned human statement."} if index == 0 else {}),
        })
        claims.append({
            "claim_id": claim_id,
            "statement": ("<script>alert('x')</script> " if index == 0 else "")
                         + ("A deliberately long human claim. " * 30),
        })
    _jsonl(tmp_path / "runs.jsonl", [{
        "source_id": "human-source",
        "source_title": "A Human Source Title",
        "run_at": "2026-07-15T00:00:00Z",
        "claims_extracted": len(claims),
        "claims": claims,
        "decisions": decisions,
    }])
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))

    recent = live_server._read_recent_runs()

    assert len(recent) == 1
    assert recent[0]["title"] == "A Human Source Title"
    assert recent[0]["claims"] == 14
    assert len(recent[0]["claims_list"]) == 12
    first = recent[0]["claims_list"][0]
    assert first == {
        "claim_id": "human-source-c1",
        "decision_id": "decision-1",
        "verdict": "kill",
        "statement": "Decision-owned human statement.",
    }
    assert set(recent[0]["claims_list"][1]) == {
        "claim_id", "decision_id", "verdict", "statement"}
    assert len(recent[0]["claims_list"][1]["statement"]) <= 280
    assert recent[0]["claims_list"][1]["statement"].endswith("…")


def test_analysis_reports_keep_newest_record_per_claim(tmp_path, monkeypatch):
    from dashboard import live_server

    reports = tmp_path / "reports"
    reports.mkdir()
    _jsonl(reports / "analysis_index.jsonl", [
        {"claim_id": "claim-1", "verdict": "kill"},
        {"claim_id": "claim-2", "verdict": "watch"},
        {"claim_id": "claim-1", "verdict": "research-supported",
         "chart": "claim-1-new.png"},
        {"verdict": "underpowered"},
    ])
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))
    monkeypatch.setattr(live_server, "_enrich_claim_rows", lambda rows: rows)

    rows = live_server._read_analysis_reports()

    assert rows == [
        {"verdict": "underpowered"},
        {"claim_id": "claim-1", "verdict": "research-supported",
         "chart": "claim-1-new.png"},
        {"claim_id": "claim-2", "verdict": "watch"},
    ]


def test_corpus_status_exposes_synthesis_readiness(tmp_path, monkeypatch):
    from dashboard import live_server

    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({
        "generated_at": "2026-01-01T00:00:00Z",
        "nodes": [
            {"level": "observation"},
            {"level": "family_principle"},
            {"level": "cross_family_mechanism"},
        ],
        "edges": [{"source": "a", "target": "b"}],
    }))
    monkeypatch.setattr(live_server, "CORPUS_JSON", str(path))

    status = live_server._read_corpus_status()
    assert status["status"] == "ready"
    assert status["synthesis_nodes"] == 2
    assert status["levels"] == {
        "cross_family_mechanism": 1, "family_principle": 1, "observation": 1}


def test_claim_display_context_is_recovered_from_frozen_spec(tmp_path, monkeypatch):
    from dashboard import live_server

    decisions = tmp_path / "decisions.jsonl"
    _jsonl(decisions, [{
        "claim_id": "paper-7-c3",
        "source_id": "paper-7",
        "verdict": "needs_review",
        "executable_frozen_spec": {
            "claim_statement": "Inflation surprises predict lower five-day volatility.",
        },
    }])
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(decisions))

    rows = live_server._enrich_claim_rows([{
        "claim_id": "paper-7-c3",
        "statement": "paper-7-c3",
    }])

    assert rows[0]["statement"] == (
        "Inflation surprises predict lower five-day volatility."
    )
    assert rows[0]["source_id"] == "paper-7"


def test_claim_kind_prefers_persisted_decision_and_falls_back_only_for_reports(
    tmp_path, monkeypatch,
):
    from dashboard import live_server

    decisions = tmp_path / "decisions.jsonl"
    _jsonl(decisions, [
        {
            "claim_id": "persisted-kind",
            "verdict": "needs_review",
            "claim_kind": "relationship",
            "claim_type": "trading_strategy",
        },
        {
            "claim_id": "legacy-kind",
            "verdict": "needs_review",
            "claim_type": "descriptive_statistical",
        },
    ])
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(decisions))

    rows = live_server._enrich_claim_rows([
        {"claim_id": "persisted-kind", "verdict": "needs_review"},
        {"claim_id": "legacy-kind", "verdict": "needs_review"},
        {"claim_id": "persisted-kind", "missing_series": ["series_a"]},
    ])

    assert rows[0]["claim_kind"] == "relationship"
    assert rows[1]["claim_kind"] == "relationship"
    assert "claim_kind" not in rows[2]


def test_generation_status_aggregates_both_generators(tmp_path, monkeypatch):
    from dashboard import live_server

    dream = tmp_path / "dream_runs.jsonl"
    synth = tmp_path / "synthesis_runs.jsonl"
    _jsonl(dream, [{
        "dream_run_id": "dream-1", "status": "complete", "generation_budget": 4,
        "candidates_generated": 4, "candidates_admitted": 1,
        "completed_at": "2026-01-01T00:00:00Z",
    }])
    _jsonl(synth, [{
        "synthesis_run_id": "synth-1", "status": "failed", "generation_budget": 3,
        "candidates_generated": 0, "candidates_admitted": 0,
        "completed_at": "2026-02-01T00:00:00Z", "error": "no eligible nodes",
    }])
    monkeypatch.setattr(live_server, "DREAM_RUNS", str(dream))
    monkeypatch.setattr(live_server, "SYNTHESIS_RUNS", str(synth))
    monkeypatch.setenv("PENROSE_GENERATIVE_LAYER", "1")

    status = live_server._read_generation_status()
    assert status["enabled"] is True
    assert status["total_runs"] == 2
    assert status["budget"] == 7
    assert status["generated"] == 4
    assert status["admitted"] == 1
    assert status["runs"][0]["run_id"] == "synth-1"


def test_generation_status_uses_latest_lifecycle_snapshot_without_duplicate_totals(
    tmp_path, monkeypatch,
):
    from dashboard import live_server

    dream = tmp_path / "dream_runs.jsonl"
    synth = tmp_path / "synthesis_runs.jsonl"
    _jsonl(dream, [
        {"dream_run_id": "dream-1", "status": "registered", "generation_budget": 9},
        {"dream_run_id": "dream-1", "status": "failed", "generation_budget": 9,
         "candidates_generated": 2},
        {"dream_run_id": "dream-1", "status": "complete", "generation_budget": 9,
         "candidates_generated": 7, "candidates_admitted": 3},
        {"dream_run_id": "legacy-one-row", "status": "complete", "generation_budget": 2,
         "candidates_generated": 2, "candidates_admitted": 1},
    ])
    _jsonl(synth, [
        {"synthesis_run_id": "synth-1", "status": "registered", "generation_budget": 4},
        {"synthesis_run_id": "synth-1", "status": "complete", "generation_budget": 4,
         "candidates_generated": 3, "candidates_admitted": 2},
    ])
    monkeypatch.setattr(live_server, "DREAM_RUNS", str(dream))
    monkeypatch.setattr(live_server, "SYNTHESIS_RUNS", str(synth))

    status = live_server._read_generation_status()

    assert status["total_runs"] == 3
    assert status["budget"] == 15
    assert status["generated"] == 12
    assert status["admitted"] == 6
    assert status["statuses"] == {"complete": 3}
    assert {(row["kind"], row["run_id"]) for row in status["runs"]} == {
        ("dream", "dream-1"), ("dream", "legacy-one-row"), ("synthesis", "synth-1")}


def test_main_explains_port_collision_without_starting_refresh(monkeypatch, capsys):
    from dashboard import live_server

    monkeypatch.setattr(live_server, "build_html", lambda: b"ok")
    monkeypatch.setattr(
        live_server, "ThreadingHTTPServer",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError(errno.EADDRINUSE, "Address already in use")),
    )

    assert live_server.main() == 2
    output = capsys.readouterr().out
    assert "already in use" in output
    assert "PENROSE_PORT=" in output


def test_dashboard_live_set_matches_canonical_decisions_io(tmp_path, monkeypatch):
    """Drift guard: the dashboard's live/dead projection is OWNED by penrose.decisions_io
    On a corpus with a supersession, the dashboard's
    current set must equal latest_live_decisions() exactly -- if this fails, the dashboard has
    re-grown its own semantics."""
    import json as _json
    from dashboard import live_server
    from penrose.decisions_io import latest_live_decisions

    rows = [
        {"decision_id": "d-1", "claim_id": "c-1", "verdict": "kill"},
        {"decision_id": "d-2", "claim_id": "c-2", "verdict": "watch"},
        {"decision_id": "d-1", "claim_id": "c-1", "verdict": "superseded"},
        {"decision_id": "d-3", "claim_id": "c-3", "verdict": "kill"},
        {"decision_id": "d-3", "claim_id": "c-3", "verdict": "underpowered"},
    ]
    path = tmp_path / "decisions.jsonl"
    path.write_text("".join(_json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(path))

    archive = live_server._read_decision_archive()
    dashboard_live = {(x["decision_id"], x["verdict"])
                      for x in archive["items"] if x["current"]}
    canonical_live = {(r["decision_id"], r["verdict"]) for r in latest_live_decisions(path)}
    assert dashboard_live == canonical_live
    assert dashboard_live == {("d-2", "watch"), ("d-3", "underpowered")}
    assert archive["summary"]["live_decisions"] == 2
