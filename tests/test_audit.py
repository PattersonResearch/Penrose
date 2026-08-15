import json
import uuid


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_envelope_is_seq_zero(tmp_path):
    from penrose.audit import AuditLog

    path = tmp_path / "audit.jsonl"
    log = AuditLog("run-1", "cli", path)
    log.envelope("0.8.0", "fp", {}, {"seed": 0}, {"os": "test"}, "OPEN")
    row = _rows(path)[0]
    assert row["seq"] == 0
    assert row["event"] == "reproduction_envelope"
    assert row["prev_hash"] == "0" * 64


def test_chain_link_tamper_detection(tmp_path):
    from penrose.audit import AuditLog, verify_events

    path = tmp_path / "audit.jsonl"
    log = AuditLog("run-1", "cli", path)
    log.envelope("0.8.0", "fp", {}, {}, {}, "OPEN")
    log.stage("P1", "exit", detail={"ok": True})
    log.stage("P2", "exit", detail={"ok": True})
    rows = _rows(path)
    rows[1]["detail"]["ok"] = False
    ok, seq = verify_events(rows)
    assert ok is False
    assert seq == 1


def test_hashes_deterministic_across_wall_clock_and_duration(tmp_path):
    from penrose.audit import AuditLog

    path1 = tmp_path / "a.jsonl"
    path2 = tmp_path / "b.jsonl"
    a = AuditLog("same-run", "cli", path1)
    b = AuditLog("same-run", "cli", path2)
    envelope = ("0.8.0", "fp", {"source": "s"}, {"seed": 0}, {"os": "test"}, "OPEN")
    a.envelope(*envelope)
    b.envelope(*envelope)
    a.stage("P1", "exit", outputs={"b": 2, "a": 1}, duration_ms=1, detail={"x": "y"})
    b.stage("P1", "exit", outputs={"a": 1, "b": 2}, duration_ms=999, detail={"x": "y"})
    hashes1 = [row["hash"] for row in _rows(path1)]
    hashes2 = [row["hash"] for row in _rows(path2)]
    assert hashes1 == hashes2


def test_stage_fail_open_for_nonserializable_and_internal_error(tmp_path, monkeypatch):
    from penrose import audit

    path = tmp_path / "audit.jsonl"
    log = audit.AuditLog("run-1", "cli", path)
    log.stage("P1", "exit", detail={"object": object()})
    assert _rows(path)[0]["detail"]["object"].startswith("<object object")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(audit, "_append_jsonl", boom)
    log.stage("P2", "exit", detail={"still": "does not raise"})


def test_canonical_json_digest_stable_under_key_reordering():
    from penrose.audit import canonical_json_digest

    assert canonical_json_digest({"b": 2, "a": {"d": 4, "c": 3}}) == canonical_json_digest(
        {"a": {"c": 3, "d": 4}, "b": 2}
    )


def test_audit_summary_verifies_and_aggregates(tmp_path, monkeypatch):
    from penrose import config
    from penrose.audit import AuditLog
    from penrose.views import audit_summary

    monkeypatch.setattr(config, "AUDIT", tmp_path / "audit")
    path = config.AUDIT / "run-1.jsonl"
    log = AuditLog("run-1", "cli", path)
    log.envelope("0.8.0", "fp", {}, {}, {"os": "test"}, "OPEN")
    log.stage("P1", "exit", duration_ms=10, detail={"ok": True})
    log.stage("P1", "exit", duration_ms=15, detail={"ok": True})
    log.stage("gate", "gate_outcome", detail={"gate": "deflation", "verdict": "kill"})

    summary = audit_summary("run-1")
    assert summary["chain_ok"] is True
    assert summary["chain_broken_seq"] is None
    assert summary["stage_timings"]["P1"] == 25
    assert summary["gate_outcomes"]["deflation"] == 1
    assert summary["envelope"]["version"] == "0.8.0"


def test_audit_summary_uses_volatile_timestamps_without_changing_chain(tmp_path, monkeypatch):
    from penrose import audit, config
    from penrose.audit import AuditLog, verify_events
    from penrose.views import audit_summary

    monkeypatch.setattr(config, "AUDIT", tmp_path / "audit")
    timestamps = iter([
        "2026-01-01T00:00:00+00:00",  # envelope
        "2026-01-01T00:00:01+00:00",  # P1 enter
        "2026-01-01T00:00:02.250+00:00",  # P1 exit
        "2026-01-01T00:00:03+00:00",  # P2 enter (unpaired)
        "2026-01-01T00:00:04+00:00",  # gate outcome
    ])
    monkeypatch.setattr(audit, "_now", lambda: next(timestamps))
    path = config.AUDIT / "run-volatile.jsonl"
    log = AuditLog("run-volatile", "cli", path)
    log.envelope("0.8.0", "fp", {}, {}, {"os": "test"}, "OPEN")
    log.stage("P1", "enter")
    log.stage("P1", "exit")
    log.stage("P2", "enter")
    log.stage("gate", "gate_outcome", detail={"gate": "deflation", "verdict": "kill"})

    rows = _rows(path)
    assert verify_events(rows) == (True, None)
    summary = audit_summary("run-volatile")
    assert summary["chain_ok"] is True
    assert summary["stage_timings"]["P1"] == 1250.0
    assert summary["stage_timings"]["P2"] == "n/a"
    assert summary["gate_outcomes"]["deflation"] == 1


def test_audit_summary_prefers_real_duration_without_hashing_it(tmp_path, monkeypatch):
    from penrose import audit, config
    from penrose.audit import AuditLog, event_hash, verify_events
    from penrose.views import audit_summary

    monkeypatch.setattr(config, "AUDIT", tmp_path / "audit")
    path = config.AUDIT / "run-real-duration.jsonl"
    log = AuditLog("run-real-duration", "cli", path)
    log.envelope("0.8.0", "fp", {}, {}, {"os": "test"}, "OPEN")
    log.stage("P6", "enter")
    log.stage("P6", "exit", duration_ms=2500.0)

    rows = _rows(path)
    assert verify_events(rows) == (True, None)
    exit_row = rows[-1]
    equivalent = dict(exit_row)
    equivalent["duration_ms"] = 1.0
    equivalent["ts"] = "2099-01-01T00:00:00+00:00"
    equivalent["_volatile"] = {"ts": equivalent["ts"], "duration_ms": 1.0}
    assert event_hash(exit_row) == event_hash(equivalent)
    assert audit.event_hash(exit_row) == exit_row["hash"]
    assert audit_summary("run-real-duration")["stage_timings"]["P6"] == 2500.0


def _isolate_run_paths(base, monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "DECISIONS_LOG", base / "decisions.jsonl")
    monkeypatch.setattr(config, "REVIEW_QUEUE", base / "review_queue.jsonl")
    monkeypatch.setattr(config, "DATA_REQUESTS", base / "data_requests.jsonl")
    monkeypatch.setattr(config, "PROCESSED_PAPERS", base / "processed_papers.json")
    monkeypatch.setattr(config, "REPORTS", base / "reports")
    monkeypatch.setattr(config, "AUDIT", base / "reports" / "audit")
    monkeypatch.setattr(config, "TRACES", base / "reports" / "traces.jsonl")
    monkeypatch.setattr(config, "LIVE_JSON", base / "dashboard" / "live.json")
    monkeypatch.setattr(config, "PROGRESS_JSON", base / "dashboard" / "progress.json")
    monkeypatch.setattr(config, "ARCHIVES", base / "archives")
    monkeypatch.setattr(config, "LLM_CACHE_DIR", base / ".llm_cache")
    monkeypatch.setattr(config, "RUNS_LOG", base / "runs.jsonl")
    monkeypatch.setattr(config, "FAILED_PAPERS", base / "failed_papers.jsonl")
    monkeypatch.setattr(config, "MODULES", base / "modules")
    monkeypatch.setattr(config, "AUTO_MODULES", base / "modules" / "_auto")
    monkeypatch.setattr(config, "FIDELITY_CHECK", False)
    (base / "modules").mkdir(parents=True, exist_ok=True)


class _UUID:
    hex = "abc123"


def _run_zero_claim_source(base, monkeypatch, *, audit_enabled):
    from penrose.pipeline import run as runmod

    _isolate_run_paths(base, monkeypatch)
    monkeypatch.setattr(runmod.uuid, "uuid4", lambda: _UUID())
    monkeypatch.setattr(runmod, "_now", lambda: "2026-01-01T00:00:00+00:00")
    if not audit_enabled:
        monkeypatch.setattr(runmod, "_finalize_audit_run", lambda *a, **k: None)
    paper = base / "paper.md"
    paper.write_text("Tiny staged source.")
    out = runmod.run_source(paper, use_llm=False, claims_override=[], force=True)
    return out


def test_run_source_audit_is_additive_for_trace_and_decision_logs(tmp_path, monkeypatch):
    from penrose import config

    baseline = tmp_path / "baseline"
    audited = tmp_path / "audited"

    _run_zero_claim_source(baseline, monkeypatch, audit_enabled=False)
    baseline_decisions = (config.DECISIONS_LOG.read_bytes()
                          if config.DECISIONS_LOG.exists() else b"")
    baseline_traces = (config.TRACES.read_bytes() if config.TRACES.exists() else b"")

    monkeypatch.undo()
    out = _run_zero_claim_source(audited, monkeypatch, audit_enabled=True)
    audited_decisions = config.DECISIONS_LOG.read_bytes() if config.DECISIONS_LOG.exists() else b""
    audited_traces = config.TRACES.read_bytes() if config.TRACES.exists() else b""

    assert audited_decisions == baseline_decisions
    assert audited_traces == baseline_traces
    assert out["audit_head_hash"]
    assert out["audit_path"]
    assert (config.AUDIT / f"{out['idempotency']['run_id']}.jsonl").exists()


def test_verify_events_treats_non_dict_row_as_broken_not_crash():
    # A tampered/truncated/foreign valid-JSON line (e.g. a bare list) must read as a broken chain,
    # never raise. Regression for the GLM-audit BUG A (audit_summary crashed on `list.get`).
    from penrose.audit import AuditLog, verify_events

    import tempfile, os
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    p = d / "run.jsonl"
    log = AuditLog("run", "cli", p)
    log.envelope("0.8.0", "fp", {}, {}, {"os": "t"}, "OPEN")
    log.stage("P1", "exit", detail={"ok": True})
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    rows.append([1, 2, 3])  # non-dict foreign row
    ok, seq = verify_events(rows)
    assert ok is False and seq == 2


def test_audit_summary_does_not_crash_on_non_dict_row(tmp_path, monkeypatch):
    from penrose import config, views
    from penrose.audit import AuditLog

    monkeypatch.setattr(config, "AUDIT", tmp_path)
    p = tmp_path / "runX.jsonl"
    log = AuditLog("runX", "cli", p)
    log.envelope("0.8.0", "fp", {}, {}, {"os": "t"}, "OPEN")
    log.stage("P1", "exit", detail={"ok": True})
    with p.open("a") as f:
        f.write(json.dumps([1, 2, 3]) + "\n")  # tampered non-dict row
    out = views.audit_summary("runX")            # must not raise
    assert out["status"] == "ok"
    assert out["chain_ok"] is False
    assert out["malformed_rows"] == 1


def test_set_in_detail_hashes_deterministically():
    # A set's iteration order is process-dependent; _bounded must sort it so the content hash is
    # reproducible. Regression for GLM-audit BUG B (set leaked into the hash).
    from penrose.audit import _bounded, canonical_json_digest

    a = _bounded({"tags": {"z", "a", "m", "q"}})
    b = _bounded({"tags": {"q", "m", "a", "z"}})
    assert canonical_json_digest(a) == canonical_json_digest(b)
    assert a["tags"] == ["a", "m", "q", "z"]


def test_storage_migration_preserves_audit_fixture_bytes_and_chain(tmp_path, monkeypatch):
    from penrose import audit
    from penrose.audit import AuditLog, verify_events

    path = tmp_path / "audit.jsonl"
    timestamps = iter([
        "2026-01-01T00:00:00.000+00:00",
        "2026-01-01T00:00:01.000+00:00",
        "2026-01-01T00:00:02.000+00:00",
    ])
    monkeypatch.setattr(audit, "_now", lambda: next(timestamps))

    log = AuditLog("fixture-run", "tester", path)
    log.envelope(
        "0.8.0", "fp", {"source": "fixture"}, {"seed": 7}, {"os": "test"}, "OPEN"
    )
    log.stage("P1", "enter", inputs={"b": 2, "a": 1}, detail={"ok": True})
    log.stage("P1", "exit", outputs={"value": 3}, duration_ms=12.5, detail={"note": "fixture"})

    expected = (
        b'{"seq": 0, "run_id": "fixture-run", "ts": "2026-01-01T00:00:00.000+00:00", '
        b'"prev_hash": "0000000000000000000000000000000000000000000000000000000000000000", '
        b'"hash": "bbd0abe3469904f24e396bb99899976d85892873fe676bb6b50eaa545c03ada9", '
        b'"principal": "tester", "stage": "P0", "event": "reproduction_envelope", '
        b'"inputs_digest": null, "outputs_digest": null, "duration_ms": null, '
        b'"detail": {"config_fingerprint": "fp", "data_sources": {"source": "fixture"}, '
        b'"platform": {"os": "test"}, "reproducibility_class": "OPEN", "seeds": {"seed": 7}, '
        b'"version": "0.8.0"}, "_volatile": {"ts": "2026-01-01T00:00:00.000+00:00", '
        b'"duration_ms": null}}\n'
        b'{"seq": 1, "run_id": "fixture-run", "ts": "2026-01-01T00:00:01.000+00:00", '
        b'"prev_hash": "bbd0abe3469904f24e396bb99899976d85892873fe676bb6b50eaa545c03ada9", '
        b'"hash": "c437bd3dbebd4f140abedd72e9a17e93df54d204150539de35f839a0e9a75176", '
        b'"principal": "tester", "stage": "P1", "event": "enter", '
        b'"inputs_digest": "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777", '
        b'"outputs_digest": null, "duration_ms": null, "detail": {"ok": true}, '
        b'"_volatile": {"ts": "2026-01-01T00:00:01.000+00:00", "duration_ms": null}}\n'
        b'{"seq": 2, "run_id": "fixture-run", "ts": "2026-01-01T00:00:02.000+00:00", '
        b'"prev_hash": "c437bd3dbebd4f140abedd72e9a17e93df54d204150539de35f839a0e9a75176", '
        b'"hash": "f8e0810ce6543423b4c2275092b6e2b38125d3e6370e212a7b33e505a5b09715", '
        b'"principal": "tester", "stage": "P1", "event": "exit", "inputs_digest": null, '
        b'"outputs_digest": "d428e15b36ff064e22b6f8db60bd7a59bcfc07a04ccd0f15d9a96dc060c72e3c", '
        b'"duration_ms": 12.5, "detail": {"note": "fixture"}, "_volatile": '
        b'{"ts": "2026-01-01T00:00:02.000+00:00", "duration_ms": 12.5}}\n'
    )
    assert path.read_bytes() == expected
    rows = _rows(path)
    assert [row["hash"] for row in rows] == [
        "bbd0abe3469904f24e396bb99899976d85892873fe676bb6b50eaa545c03ada9",
        "c437bd3dbebd4f140abedd72e9a17e93df54d204150539de35f839a0e9a75176",
        "f8e0810ce6543423b4c2275092b6e2b38125d3e6370e212a7b33e505a5b09715",
    ]
    assert verify_events(rows) == (True, None)


def test_audit_storage_crash_leaves_only_recoverable_tail(tmp_path, monkeypatch):
    from penrose import audit, storage
    from penrose.audit import AuditLog, verify_events

    path = tmp_path / "audit.jsonl"
    timestamps = iter([
        "2026-01-01T00:00:00.000+00:00",
        "2026-01-01T00:00:01.000+00:00",
    ])
    monkeypatch.setattr(audit, "_now", lambda: next(timestamps))
    log = AuditLog("crash-run", "tester", path)
    log.stage("P1", "enter", detail={"ok": True})
    prefix = path.read_bytes()

    real_open = storage.Path.open

    class PartialWriter:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, payload):
            self.stream.write(payload[: max(1, len(payload) // 2)])
            self.stream.flush()
            raise OSError("injected crash during append")

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def crash_open(target, mode="r", *args, **kwargs):
        stream = real_open(target, mode, *args, **kwargs)
        if target == path and mode == "ab":
            return PartialWriter(stream)
        return stream

    monkeypatch.setattr(storage.Path, "open", crash_open)
    log.stage("P1", "exit", detail={"ok": True})

    assert path.read_bytes().startswith(prefix)
    rows, reports = storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)
    assert len(rows) == 1
    assert len(reports) == 1 and reports[0].kind == "torn_tail"
    assert verify_events(rows) == (True, None)
