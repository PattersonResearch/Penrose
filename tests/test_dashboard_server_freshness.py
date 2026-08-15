"""Deterministic tests for the dashboard's server-code freshness (server_meta) block.

A dashboard process started before a code edit keeps running the old Python; the
server_meta block surfaces that drift so operators know a restart is needed. These
tests monkeypatch the start-SHA capture and the current-SHA reader (module state)."""
from __future__ import annotations

from pathlib import Path


INDEX = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"


def _isolate(tmp_path, monkeypatch):
    """Point every path constant at an empty tmp_path so build_live() is deterministic
    regardless of the host repo's on-disk state."""
    from dashboard import live_server

    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))
    monkeypatch.setattr(live_server, "HERE", str(tmp_path))
    monkeypatch.setattr(live_server, "LIVE_JSON", str(tmp_path / "live.json"))
    monkeypatch.setattr(live_server, "REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(live_server, "REPLAY_PROGRESS_JSON", str(tmp_path / "replay.json"))
    monkeypatch.setattr(live_server, "CAPTURE_FRESHNESS_JSON", str(tmp_path / "capture.json"))
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setattr(live_server, "REVIEW_QUEUE", str(tmp_path / "review_queue.jsonl"))
    monkeypatch.setattr(live_server, "DREAM_RUNS", str(tmp_path / "dream.jsonl"))
    monkeypatch.setattr(live_server, "SYNTHESIS_RUNS", str(tmp_path / "synth.jsonl"))
    monkeypatch.setattr(live_server, "CORPUS_JSON", str(tmp_path / "corpus.json"))
    monkeypatch.setattr(live_server, "_views", None)
    monkeypatch.setattr(live_server, "_active_corpus_epoch_id", None)
    return live_server


def test_server_meta_present_with_pid_started_at_and_start_sha(tmp_path, monkeypatch):
    live_server = _isolate(tmp_path, monkeypatch)
    monkeypatch.setattr(live_server, "_START_PID", 4242)
    monkeypatch.setattr(live_server, "_START_SHA", "deadbeef")
    monkeypatch.setattr(live_server, "_STARTED_AT", "2026-01-01T00:00:00Z")
    monkeypatch.setattr(live_server, "_git_head_sha", lambda: "deadbeef")

    meta = live_server.build_live()["server_meta"]

    assert meta["pid"] == 4242
    assert meta["started_at"] == "2026-01-01T00:00:00Z"
    assert meta["engine_sha_at_start"] == "deadbeef"
    assert meta["engine_sha_now"] == "deadbeef"
    assert meta["stale_code"] is False
    assert "stale_warning" not in meta


def test_server_meta_stale_when_start_sha_differs_from_current(tmp_path, monkeypatch):
    live_server = _isolate(tmp_path, monkeypatch)
    monkeypatch.setattr(live_server, "_START_PID", 99)
    monkeypatch.setattr(live_server, "_START_SHA", "start-sha")
    monkeypatch.setattr(live_server, "_STARTED_AT", "2026-01-01T00:00:00Z")
    monkeypatch.setattr(live_server, "_git_head_sha", lambda: "moved-on")

    meta = live_server.build_live()["server_meta"]

    assert meta["engine_sha_at_start"] == "start-sha"
    assert meta["engine_sha_now"] == "moved-on"
    assert meta["stale_code"] is True
    assert "stale_warning" in meta
    assert "start-sha" in meta["stale_warning"]
    assert "moved-on" in meta["stale_warning"]
    assert "Restart" in meta["stale_warning"]


def test_server_meta_fails_soft_when_git_unavailable(tmp_path, monkeypatch):
    """If the git reader blows up, build_live must not crash and fields must default."""
    live_server = _isolate(tmp_path, monkeypatch)

    def _boom():
        raise RuntimeError("git exploded")

    monkeypatch.setattr(live_server, "_START_PID", 7)
    monkeypatch.setattr(live_server, "_START_SHA", "start-sha")
    monkeypatch.setattr(live_server, "_STARTED_AT", "2026-01-01T00:00:00Z")
    monkeypatch.setattr(live_server, "_git_head_sha", _boom)

    live = live_server.build_live()
    assert isinstance(live, dict)

    meta = live["server_meta"]
    assert meta["pid"] == 7
    assert meta["engine_sha_at_start"] == "start-sha"
    assert meta["engine_sha_now"] == "unknown"
    assert meta["stale_code"] is False
    assert "stale_warning" not in meta


def test_dashboard_renders_freshness_states_and_fails_soft_when_missing():
    html = INDEX.read_text(encoding="utf-8")

    assert '<div id="server-freshness" aria-live="polite"></div>' in html
    assert "server_meta: {pid:null, engine_sha_at_start:\"unknown\", started_at:\"unknown\", stale_code:false}" in html
    assert "server_meta:      _lv.server_meta      || PLACEHOLDER.server_meta" in html
    assert "function renderServerFreshness()" in html
    assert "if(!meta || typeof meta!=='object' || Array.isArray(meta)) return '';" in html
    assert "if(meta.stale_code===true)" in html
    assert "SERVER RUNNING OLD PYTHON - RESTART REQUIRED" in html
    assert "esc(warning)" in html
    assert "Server is running old Python code. Restart the dashboard." in html
    freshness = html.split("function renderServerFreshness(){", 1)[1].split(
        "function renderEngineMeta(){", 1,
    )[0]
    assert "meta.pid" not in freshness
    assert "meta.started_at" not in freshness
    assert "engine_sha_at_start" not in freshness
    assert "return '';" in freshness

    engine_meta = html.split("function renderEngineMeta(){", 1)[1].split(
        "/* metric stat-block", 1,
    )[0]
    assert "meta.engine_sha_at_start" in engine_meta
    assert "meta.pid" in engine_meta
    assert "meta.started_at" in engine_meta
    assert 'class="engine-meta"' in engine_meta
    health = html.split("function renderHealth(){", 1)[1].split(
        "/* ============================ render: Overview", 1,
    )[0]
    assert "renderEngineMeta()" in health
