"""Append-only lifecycle journal characterization for Dream and synthesis."""
from __future__ import annotations

import json
import multiprocessing
import time
from pathlib import Path

import pytest

from penrose import config, storage
from penrose.dream import _upsert_run_summary
from penrose.failures import ArtifactWriteFailure
from penrose.synthesize import _upsert_synthesis_summary


def _append_dream_process(path: str, worker: int) -> None:
    config.DREAM_RUNS = Path(path)
    for index in range(10):
        _upsert_run_summary({
            "dream_run_id": f"worker-{worker}-{index}",
            "status": "complete",
            "generation_budget": 1,
        })


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_lifecycle_transitions_preserve_exact_legacy_prefix(tmp_path, monkeypatch, kind):
    path = tmp_path / f"{kind}_runs.jsonl"
    id_key = "dream_run_id" if kind == "dream" else "synthesis_run_id"
    prefix = b'{"legacy": "untouched"}\n'
    path.write_bytes(prefix)
    if kind == "dream":
        monkeypatch.setattr(config, "DREAM_RUNS", path)
        writer = _upsert_run_summary
    else:
        monkeypatch.setattr(config, "SYNTHESIS_RUNS", path)
        writer = _upsert_synthesis_summary
    snapshots = [
        {id_key: "run-1", "status": "registered", "generation_budget": 5},
        {id_key: "run-1", "status": "failed", "generation_budget": 5, "error": "retry"},
        {id_key: "run-1", "status": "registered", "generation_budget": 5, "retry": 1},
        {id_key: "run-1", "status": "complete", "generation_budget": 5,
         "candidates_generated": 4},
    ]
    for snapshot in snapshots:
        writer(snapshot)
    expected = prefix + b"".join(
        (json.dumps(snapshot, default=str) + "\n").encode("utf-8")
        for snapshot in snapshots
    )
    assert path.read_bytes() == expected
    assert path.read_bytes().startswith(prefix)


def test_lifecycle_process_writers_append_complete_rows(tmp_path, monkeypatch):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("lifecycle process test requires POSIX fork")
    path = tmp_path / "dream_runs.jsonl"
    monkeypatch.setattr(config, "DREAM_RUNS", path)
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(target=_append_dream_process, args=(str(path), worker))
        for worker in (1, 2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 15
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        assert [process.exitcode for process in processes] == [0, 0]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 20
    assert {row["dream_run_id"] for row in rows} == {
        f"worker-{worker}-{index}" for worker in (1, 2) for index in range(10)}


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_lifecycle_strict_tail_refuses_without_mutation(tmp_path, monkeypatch, kind):
    path = tmp_path / f"{kind}_runs.jsonl"
    original = b'{"complete":1}\n{"torn":'
    path.write_bytes(original)
    if kind == "dream":
        monkeypatch.setattr(config, "DREAM_RUNS", path)
        writer = _upsert_run_summary
        payload = {"dream_run_id": "run-1", "status": "complete"}
    else:
        monkeypatch.setattr(config, "SYNTHESIS_RUNS", path)
        writer = _upsert_synthesis_summary
        payload = {"synthesis_run_id": "run-1", "status": "complete"}
    with pytest.raises(ArtifactWriteFailure):
        writer(payload)
    assert path.read_bytes() == original


def test_commit_uncertain_retry_appends_duplicate_snapshot_for_latest_reader(
    tmp_path, monkeypatch,
):
    from dashboard import live_server

    path = tmp_path / "dream_runs.jsonl"
    monkeypatch.setattr(config, "DREAM_RUNS", path)
    payload = {"dream_run_id": "run-1", "status": "complete", "generation_budget": 3}
    real_fsync = storage.os.fsync
    failed = False

    def fail_once(fd):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("injected durability failure after append")
        return real_fsync(fd)

    monkeypatch.setattr(storage.os, "fsync", fail_once)
    with pytest.raises(ArtifactWriteFailure):
        _upsert_run_summary(payload)
    _upsert_run_summary(payload)
    physical = [json.loads(line) for line in path.read_text().splitlines()]
    assert physical == [payload, payload]

    monkeypatch.setattr(live_server, "DREAM_RUNS", str(path))
    monkeypatch.setattr(live_server, "SYNTHESIS_RUNS", str(tmp_path / "missing.jsonl"))
    status = live_server._read_generation_status()
    assert status["total_runs"] == 1
    assert status["budget"] == 3
    assert status["statuses"] == {"complete": 1}
