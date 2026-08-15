"""Process-safety regressions for the pipeline's shared JSONL append helper."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import time
from pathlib import Path

import pytest

from penrose.pipeline import decisions


def _append_worker(path: str, worker_id: int, count: int, start_event) -> None:
    from penrose import config
    from penrose.pipeline import run as runmod

    config.DECISIONS_LOG = Path(path)
    start_event.wait()
    for line_no in range(count):
        decisions._append_scientific_jsonl(
            config.DECISIONS_LOG,
            {"kind": "append", "worker": worker_id, "line": line_no,
             "payload": "process-safe"},
        )


def _supersede_worker(path: str, start_event) -> None:
    from penrose import config
    from penrose.pipeline import run as runmod

    config.DECISIONS_LOG = Path(path)
    start_event.wait()
    decisions._supersede_decision_rows("source", "superseding-run")


def _slow_append_worker(path: str, ready_event, start_event) -> None:
    from penrose import config
    from penrose.pipeline import run as runmod

    config.DECISIONS_LOG = Path(path)
    ready_event.set()
    start_event.wait()
    for line_no in range(5_000):
        runmod._append_operational_jsonl(
            config.DECISIONS_LOG,
            {"kind": "crash-test", "line": line_no, "payload": "x" * 128},
        )
        time.sleep(0.0002)


def _run_workers(ctx, workers) -> None:
    start_event = ctx.Event()
    processes = [ctx.Process(target=target, args=(*args, start_event))
                 for target, args in workers]
    for process in processes:
        process.start()
    start_event.set()
    for process in processes:
        process.join(30)
        if process.is_alive():
            process.kill()
            process.join(5)
            pytest.fail(f"worker {process.pid} did not finish")
        assert process.exitcode == 0, f"worker exited with {process.exitcode}"


def _read_json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def test_concurrent_process_appends_are_complete_json_lines(tmp_path, monkeypatch):
    from penrose import config

    path = tmp_path / "artifacts" / "decisions.jsonl"
    monkeypatch.setattr(config, "DECISIONS_LOG", path)
    process_count = 6
    lines_per_process = 40
    ctx = mp.get_context("spawn")

    _run_workers(
        ctx,
        [(_append_worker, (str(config.DECISIONS_LOG), worker_id, lines_per_process))
         for worker_id in range(process_count)],
    )

    rows = _read_json_lines(path)
    assert len(rows) == process_count * lines_per_process
    assert len({(row["worker"], row["line"]) for row in rows}) == len(rows)
    assert path.with_name(path.name + ".lock").exists()


def test_append_and_supersede_processes_share_the_jsonl_lock(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import run as runmod

    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(config, "DECISIONS_LOG", path)
    decisions._append_scientific_jsonl(
        config.DECISIONS_LOG,
        {"decision_id": "source-c1-d1", "claim_id": "source-c1", "source_id": "source",
         "run_id": "old-run", "verdict": "kill"},
    )

    ctx = mp.get_context("spawn")
    start_event = ctx.Event()
    appender = ctx.Process(
        target=_append_worker,
        args=(str(config.DECISIONS_LOG), 1, 60, start_event),
    )
    superseder = ctx.Process(
        target=_supersede_worker,
        args=(str(config.DECISIONS_LOG), start_event),
    )
    appender.start()
    superseder.start()
    start_event.set()
    for process in (appender, superseder):
        process.join(30)
        if process.is_alive():
            process.kill()
            process.join(5)
            pytest.fail(f"worker {process.pid} did not finish")
        assert process.exitcode == 0, f"worker exited with {process.exitcode}"

    rows = _read_json_lines(path)
    assert sum(row.get("kind") == "append" for row in rows) == 60
    assert sum(row.get("type") == "supersession_marker" for row in rows) == 1


def test_killed_writer_only_leaves_complete_lines_or_one_trailing_partial_line(tmp_path, monkeypatch):
    from penrose import config

    path = tmp_path / "runs.jsonl"
    monkeypatch.setattr(config, "RUNS_LOG", path)
    ctx = mp.get_context("spawn")
    ready_event = ctx.Event()
    start_event = ctx.Event()
    process = ctx.Process(
        target=_slow_append_worker,
        args=(str(config.RUNS_LOG), ready_event, start_event),
    )
    process.start()
    assert ready_event.wait(10)
    start_event.set()
    time.sleep(0.1)
    if process.is_alive():
        os.kill(process.pid, signal.SIGKILL)
    process.join(10)
    assert not process.is_alive()

    complete_lines = path.read_bytes().splitlines(keepends=True) if path.exists() else []
    for index, line in enumerate(complete_lines):
        if not line.endswith(b"\n"):
            assert index == len(complete_lines) - 1
            continue
        json.loads(line.decode("utf-8"))


def test_deferred_jsonl_events_flush_through_process_safe_append(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import run as runmod

    path = tmp_path / "deferred" / "review_queue.jsonl"
    monkeypatch.setattr(config, "REVIEW_QUEUE", path)
    row = {"type": "deferred", "status": "pending"}

    with runmod._defer_jsonl_events() as events:
        runmod._append_operational_jsonl(config.REVIEW_QUEUE, row)
        assert not path.exists()
        assert events == [(path, row)]

    runmod._emit_jsonl_events(events)
    assert _read_json_lines(path) == [row]
