from __future__ import annotations

import json
from pathlib import Path

# The canonical latest-live decision reader,
# `penrose.decisions_io.latest_live_decisions`, and its adoption by `learning.py` (the
# default of `load_decision_records`) and `trace.py` (`load_trace_rows`'s dedup).


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def _row(decision_id: str, verdict: str, **extra) -> dict:
    row = {"decision_id": decision_id, "claim_id": f"{decision_id}-claim", "verdict": verdict,
           "logged_at": "2026-01-01T00:00:00Z"}
    row.update(extra)
    return row


def test_marker_last_excludes_identity(tmp_path):
    """decision_id reused by a later supersession marker (verdict=superseded) -> identity dropped."""
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    _write_jsonl(path, [
        _row("d1", "kill", kill_reason="in_sample_only"),
        _row("d1", "superseded", type="supersession_marker"),
    ])
    assert latest_live_decisions(path) == []


def test_marker_then_newer_row_keeps_identity_live(tmp_path):
    """A fresh re-verdict row appended AFTER a supersession marker for the same decision_id
    makes the identity live again (append order wins; the marker is not sticky-dead)."""
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    _write_jsonl(path, [
        _row("d1", "kill", kill_reason="in_sample_only"),
        _row("d1", "superseded", type="supersession_marker"),
        _row("d1", "watch"),
    ])
    out = latest_live_decisions(path)
    assert len(out) == 1
    assert out[0]["verdict"] == "watch"


def test_multiple_identities_each_keep_only_their_own_latest_row(tmp_path):
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    _write_jsonl(path, [
        _row("d1", "kill", kill_reason="in_sample_only"),
        _row("d2", "kill", kill_reason="in_sample_only"),
        _row("d1", "superseded", type="supersession_marker"),  # d1 dies
        _row("d3", "watch"),
    ])
    out = latest_live_decisions(path)
    assert {r["decision_id"] for r in out} == {"d2", "d3"}


def test_falls_back_to_claim_id_when_decision_id_absent(tmp_path):
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    _write_jsonl(path, [
        {"claim_id": "legacy-claim-1", "verdict": "kill", "kill_reason": "in_sample_only"},
        {"claim_id": "legacy-claim-1", "verdict": "superseded", "type": "supersession_marker"},
    ])
    assert latest_live_decisions(path) == []


def test_corrupt_line_tolerance_keeps_valid_rows(tmp_path):
    """One corrupt/unparseable line must not discard the rest of the corpus (fail-open, CR2-1 posture)."""
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    path.write_text(
        json.dumps(_row("d1", "kill", kill_reason="in_sample_only"), sort_keys=True) + "\n"
        "{not valid json\n"
        "[1, 2, 3]\n"  # valid JSON, but not a dict -- must be skipped too
        + json.dumps(_row("d2", "watch"), sort_keys=True) + "\n"
    )
    out = latest_live_decisions(path)
    assert {r["decision_id"] for r in out} == {"d1", "d2"}


def test_missing_file_returns_empty(tmp_path):
    from penrose.decisions_io import latest_live_decisions

    assert latest_live_decisions(tmp_path / "does_not_exist.jsonl") == []


def test_rows_without_any_identity_are_skipped(tmp_path):
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    _write_jsonl(path, [{"verdict": "kill"}, _row("d1", "watch")])
    out = latest_live_decisions(path)
    assert len(out) == 1
    assert out[0]["decision_id"] == "d1"


def test_default_path_is_config_decisions_log(tmp_path, monkeypatch):
    from penrose import config
    from penrose.decisions_io import latest_live_decisions

    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(config, "DECISIONS_LOG", path)
    _write_jsonl(path, [_row("d1", "watch")])
    assert len(latest_live_decisions()) == 1


def test_learning_load_decision_records_defaults_to_latest_live(tmp_path, monkeypatch):
    """learning.load_decision_records must not resurrect superseded rows as live Records by default."""
    from penrose import config
    from penrose.learning import load_decision_records

    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(config, "ANALYSIS_INDEX", tmp_path / "reports" / "analysis_index.jsonl")
    _write_jsonl(path, [
        _row("d1", "kill", kill_reason="in_sample_only"),
        _row("d1", "superseded", type="supersession_marker"),
        _row("d2", "kill", kill_reason="in_sample_only"),
    ])
    records = load_decision_records(decisions_path=path)
    assert {r.id for r in records} == {"d2"}


def test_learning_load_decision_records_include_superseded_escape_hatch(tmp_path, monkeypatch):
    """The explicit escape hatch still exposes full history for an archival caller that needs it."""
    from penrose import config
    from penrose.learning import load_decision_records

    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(config, "ANALYSIS_INDEX", tmp_path / "reports" / "analysis_index.jsonl")
    _write_jsonl(path, [
        _row("d1", "kill", kill_reason="in_sample_only"),
        _row("d1", "superseded", type="supersession_marker"),
        _row("d2", "kill", kill_reason="in_sample_only"),
    ])
    records = load_decision_records(decisions_path=path, include_superseded=True)
    assert len(records) == 3  # both d1 physical rows + d2, raw full-history view


def test_trace_load_trace_rows_uses_canonical_dedup(tmp_path):
    """trace.py's load_trace_rows must share the exact same identity/liveness semantics as
    the canonical utility (regression guard for the W1 refactor away from its own bespoke dedup)."""
    from penrose.trace import load_trace_rows

    decisions = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions, [
        _row("d1", "kill", kill_reason="in_sample_only"),
        _row("d1", "superseded", type="supersession_marker"),
        _row("d2", "watch"),
    ])
    rows, loaded_from = load_trace_rows(tmp_path / "no_traces.jsonl", decisions)
    assert loaded_from == str(decisions)
    assert len(rows) == 1
    assert rows[0]["claim_id"] == "d2-claim"
