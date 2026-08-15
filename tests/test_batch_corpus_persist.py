import json
from pathlib import Path

from penrose.pipeline import decisions


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _claim(claim_id: str, source_id: str | None = None):
    from penrose.brain import Claim

    return Claim(
        claim_id=claim_id,
        statement=f"batch claim {claim_id}",
        mechanism="unit",
        scope="unit",
        horizon="1d",
        source_id=source_id or claim_id,
        source_span="",
        claimed_metric_quote="",
        applicable_strategy_class="unit_strategy",
    )


def _decision(claim_id: str, verdict: str = "kill"):
    from penrose.brain import Decision

    return Decision(
        decision_id=f"{claim_id}-d1",
        claim_id=claim_id,
        verdict=verdict,
        kill_reason="no_oos_edge" if verdict == "kill" else None,
        rationale=f"{verdict} rationale",
        metrics={"dsr": 0.1, "psr": 0.2},
        revisit_at=None,
    )


def _isolate(tmp_path, monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "PRINCIPLES_LOG", tmp_path / "principles.jsonl")
    config.PRINCIPLES_LOG.write_text("approved sentinel\n")


def _record_two(run_id: str):
    from penrose import corpus_record

    claims = [_claim("batch_claim_1"), _claim("batch_claim_2")]
    for claim in claims:
        corpus_record.record_batch_decision(
            claim,
            _decision(claim.claim_id),
            {"dsr": 0.1, "psr": 0.2, "n_trials": 2, "oos_sharpe": -0.1},
            source_id=claim.claim_id,
            run_id=run_id,
            family="unit_family",
            search_denominator=2,
        )


def test_tiny_batch_writes_two_run_source_schema_records(tmp_path, monkeypatch):
    from penrose import config

    _isolate(tmp_path, monkeypatch)
    _record_two("batch-run-1")

    rows = _read_rows(config.DECISIONS_LOG)
    assert len(rows) == 2
    required = {
        "decision_id",
        "claim_id",
        "verdict",
        "kill_reason",
        "rationale",
        "metrics",
        "revisit_at",
        "verified_by_human",
        "source_id",
        "run_id",
        "logged_at",
        "strategy_class",
        "strategy_family",
    }
    for row in rows:
        assert required <= set(row)
        assert row["source_id"] == row["claim_id"]
        assert row["run_id"] == "batch-run-1"
        assert row["strategy_class"] == "unit_strategy"
        assert isinstance(row["strategy_family"], dict)
        assert row["metrics"]["batch_family"] == "unit_family"
        assert row["metrics"]["search_denominator"] == 2


def test_rerunning_same_batch_supersedes_prior_live_records(tmp_path, monkeypatch):
    from penrose import config, corpus_record

    _isolate(tmp_path, monkeypatch)
    _record_two("batch-run-1")
    _record_two("batch-run-2")

    rows = _read_rows(config.DECISIONS_LOG)
    markers = [r for r in rows if r.get("type") == "supersession_marker"]
    # append-then-supersede (run_source order): run-2's row is the latest for each id, so the run's own
    # row trips the skip and NO redundant marker is emitted — 4 rows (2 per run), 0 markers. run-1's rows
    # are implicitly superseded by run-2's newer same-id rows (latest-per-id wins).
    assert len(rows) == 4
    assert len(markers) == 0
    latest = {}
    for row in rows:
        latest[row["decision_id"]] = row
    live = [r for r in latest.values() if r.get("verdict") != "superseded"]
    assert len(live) == 2
    assert {r["run_id"] for r in live} == {"batch-run-2"}
    assert corpus_record.has_live_decision("batch_claim_1") is True
    assert corpus_record.has_live_decision("batch_claim_2") is True


def test_skip_adjudicated_ignores_superseded_only_rows(tmp_path, monkeypatch):
    from penrose import config, corpus_record
    from penrose.pipeline import run as runmod

    _isolate(tmp_path, monkeypatch)
    claim = _claim("batch_claim_1")
    corpus_record.record_batch_decision(
        claim,
        _decision(claim.claim_id),
        {},
        source_id=claim.claim_id,
        run_id="batch-run-1",
        family="unit_family",
        search_denominator=1,
    )
    assert corpus_record.has_live_decision("batch_claim_1") is True
    decisions._supersede_decision_rows("batch_claim_1", "batch-run-2")
    rows = _read_rows(config.DECISIONS_LOG)
    assert rows[-1]["verdict"] == "superseded"
    assert corpus_record.has_live_decision("batch_claim_1") is False


def test_persist_fail_open_does_not_crash_or_touch_approved_brain(tmp_path, monkeypatch, capsys):
    from penrose import config, corpus_record
    from penrose.pipeline import run as runmod

    _isolate(tmp_path, monkeypatch)

    def explode(*_args, **_kwargs):
        raise OSError("forced write error")

    monkeypatch.setattr(decisions, "_append_scientific_jsonl", explode)
    ok = corpus_record.record_batch_decision(
        _claim("batch_claim_1"),
        _decision("batch_claim_1"),
        {},
        source_id="batch_claim_1",
        run_id="batch-run-1",
        family="unit_family",
        search_denominator=1,
    )

    captured = capsys.readouterr()
    assert ok is False
    assert "forced write error" in captured.err
    assert not config.DECISIONS_LOG.exists()
    assert config.PRINCIPLES_LOG.read_text() == "approved sentinel\n"


def test_load_trace_rows_dedups_rerun_batch_claims(tmp_path, monkeypatch):
    # MEDIUM regression: append-then-supersede emits no markers, so a batch re-run leaves 2 physical rows
    # per claim. The triage/verdicts/dashboard reader must dedup latest-per-decision_id, not double-count.
    from penrose import config
    from penrose.trace import load_trace_rows

    _isolate(tmp_path, monkeypatch)
    _record_two("batch-run-1")
    _record_two("batch-run-2")  # 4 physical rows, 0 markers

    assert len(_read_rows(config.DECISIONS_LOG)) == 4
    rows, _src = load_trace_rows(tmp_path / "no_traces.jsonl", config.DECISIONS_LOG)
    assert len(rows) == 2  # deduped to one live row per claim, not 4
