"""W5.2 operational append migration parity and failure coverage."""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import pytest


def _legacy_line(row: dict) -> bytes:
    """The exact pre-W5 operational JSONL serialization."""
    return (json.dumps(row, default=str) + "\n").encode("utf-8")


def _operational_worker(path: str, worker: int) -> None:
    from penrose.pipeline import run as runmod

    for index in range(30):
        runmod._append_operational_jsonl(
            Path(path), {"worker": worker, "index": index, "value": 1.0}
        )


def test_operational_appender_bytes_match_the_old_path(tmp_path: Path) -> None:
    from penrose.pipeline import run as runmod

    rows = [
        {"z": 1.0, "a": "café", "nested": {"b": 2, "a": 1}},
        {"sequence": 7, "missing": None, "items": [3, 2.5, "x"]},
    ]
    old_path = tmp_path / "old" / "review_queue.jsonl"
    new_path = tmp_path / "new" / "review_queue.jsonl"

    old_path.parent.mkdir()
    with old_path.open("ab") as stream:
        for row in rows:
            stream.write(_legacy_line(row))
    for row in rows:
        runmod._append_operational_jsonl(new_path, row)

    assert new_path.read_bytes() == old_path.read_bytes()
    assert new_path.read_bytes().splitlines() == [
        _legacy_line(row).rstrip(b"\n") for row in rows
    ]


def test_locked_append_failure_before_line_write_preserves_prior_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from penrose import storage

    path = tmp_path / "runs.jsonl"
    prior = _legacy_line({"prior": 1})
    path.write_bytes(prior)
    real_open = Path.open

    def fail_artifact_open(self: Path, mode: str = "r", *args, **kwargs):
        if self == path and mode == "ab":
            raise KeyboardInterrupt()
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_artifact_open)
    with pytest.raises(KeyboardInterrupt):
        storage.locked_append(path, serialized=_legacy_line({"new": 2}))

    assert path.read_bytes() == prior


def test_two_operational_writers_preserve_rows_without_interleaving(tmp_path: Path) -> None:
    path = tmp_path / "data_requests.jsonl"
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("process-lock test requires a POSIX fork start method")
    context = mp.get_context("fork")
    processes = [
        context.Process(target=_operational_worker, args=(str(path), worker))
        for worker in (1, 2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)
        assert process.exitcode == 0

    raw_lines = path.read_bytes().splitlines(keepends=True)
    assert all(line.endswith(b"\n") for line in raw_lines)
    rows = [json.loads(line) for line in raw_lines]
    assert len(rows) == 60
    assert {(row["worker"], row["index"]) for row in rows} == {
        (worker, index) for worker in (1, 2) for index in range(30)
    }
