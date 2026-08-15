"""Byte-for-byte equivalence for the W5.5 scientific-ledger migration.

The final persistence wave moved the scientific-ledger writers (decisions and the
other JSONL scientific stores served by ``_append_scientific_jsonl``) from an
ad-hoc ``open("a").write(...)`` onto ``penrose.storage.locked_append``.  The move
is only legitimate if it is byte-identical: a single differing byte in a
scientific record is a failure.  These tests pin that contract so a future change
to the shared writer cannot silently re-serialize a scientific row.
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import pytest

from penrose import storage
from penrose.failures import ArtifactWriteFailure
from penrose.pipeline import decisions


def _legacy_scientific_bytes(records: list[dict]) -> bytes:
    """The pre-W5 serialization the migrated writer must reproduce exactly."""
    return b"".join(
        (json.dumps(obj, default=str) + "\n").encode("utf-8") for obj in records
    )


FIXTURE_RECORDS = [
    {"id": "dec-1", "verdict": "cannot_replicate", "score": 0.5, "z": None},
    # key order is preserved (NOT sorted): a legacy row with descending keys.
    {"z": 1, "m": "µ non-ascii ✓", "a": [3, 2, 1]},
    {"id": "dec-3", "nested": {"b": 2, "a": 1}, "float": 1.0},
    {"id": "dec-4", "legacy_nan": math.nan},
]


def test_scientific_writer_is_byte_identical_to_legacy(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    for rec in FIXTURE_RECORDS:
        decisions._append_scientific_jsonl(path, rec)
    assert path.read_bytes() == _legacy_scientific_bytes(FIXTURE_RECORDS)


def test_scientific_writer_does_not_sort_keys(tmp_path: Path) -> None:
    # storage.stable_dumps sorts keys; the scientific writer must NOT, or existing
    # decision rows would change bytes. Guard the two representations stay distinct.
    rec = {"z": 1, "a": 2}
    path = tmp_path / "d.jsonl"
    decisions._append_scientific_jsonl(path, rec)
    written = path.read_text(encoding="utf-8").strip()
    assert written == json.dumps(rec, default=str)
    assert written != storage.stable_dumps(rec)  # stable_dumps would emit {"a":2,"z":1}


def test_append_preserves_prior_bytes_as_exact_prefix(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    decisions._append_scientific_jsonl(path, FIXTURE_RECORDS[0])
    after_first = path.read_bytes()
    decisions._append_scientific_jsonl(path, FIXTURE_RECORDS[1])
    after_second = path.read_bytes()
    # The first row's bytes are an exact, untouched prefix of the grown file.
    assert after_second.startswith(after_first)
    assert after_second[len(after_first):] == _legacy_scientific_bytes(
        [FIXTURE_RECORDS[1]]
    )


def test_crash_mid_write_leaves_recoverable_prefix(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    for rec in FIXTURE_RECORDS:
        decisions._append_scientific_jsonl(path, rec)
    clean = path.read_bytes()
    # Simulate a crash that left a torn final line appended after the clean rows.
    with path.open("ab") as fh:
        fh.write(b'{"id": "dec-4", "verd')  # no newline: torn tail
    rows, reports = storage.read_jsonl(path, policy=storage.DERIVED_FAIL_OPEN)
    # Every complete scientific row remains readable; the torn tail is reported
    # and dropped, and the clean prefix is byte-for-byte intact.
    assert [r["id"] for r in rows if "id" in r] == ["dec-1", "dec-3", "dec-4"]
    assert any(getattr(rep, "kind", None) == "torn_tail" for rep in reports)
    assert path.read_bytes().startswith(clean)


def test_scientific_writer_refuses_torn_tail_without_mutation(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    original = b'{"id": "old"}\n{"secret": "must-not-leak"'
    path.write_bytes(original)
    with pytest.raises(storage.ArtifactWriteFailure):
        decisions._append_scientific_jsonl(path, {"id": "new"})
    assert path.read_bytes() == original


def test_scientific_writer_separates_complete_non_newline_tail(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    original = b'{"id": "old"}'
    path.write_bytes(original)
    decisions._append_scientific_jsonl(path, {"id": "new"})
    assert path.read_bytes() == original + b'\n{"id": "new"}\n'


def test_scientific_writer_retains_raw_oserror_in_private_cause_after_committed_append(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "decisions.jsonl"
    failure = OSError("directory fsync failed")

    def fail_directory_fsync(_parent):
        raise failure

    monkeypatch.setattr(storage, "_directory_fsync", fail_directory_fsync)
    with pytest.raises(ArtifactWriteFailure) as caught:
        decisions._append_scientific_jsonl(path, {"id": "committed"})
    assert caught.value.cause is failure
    assert caught.value.__cause__ is failure
    assert "directory fsync failed" not in caught.value.operator_message
    assert str(tmp_path) not in caught.value.operator_message
    assert path.read_bytes() == b'{"id": "committed"}\n'


@pytest.mark.parametrize("phase", ["acquire", "release"])
def test_supersession_lock_preserves_raw_acquire_and_release_errors(
    tmp_path: Path, monkeypatch, phase: str
) -> None:
    path = tmp_path / "decisions.jsonl"
    failure = OSError(f"{phase} failed")

    @contextmanager
    def failing_lock(_path):
        if phase == "acquire":
            raise storage.ArtifactWriteFailure(cause=failure)
        yield
        raise storage.ArtifactWriteFailure(cause=failure)

    monkeypatch.setattr(storage, "artifact_lock", failing_lock)
    with pytest.raises(OSError) as caught:
        with decisions._legacy_scientific_artifact_lock(path):
            pass
    assert caught.value is failure
    assert caught.value.__suppress_context__ is True


def test_locked_append_serialized_writes_exact_bytes(tmp_path: Path) -> None:
    path = tmp_path / "ledger.tsv"
    storage.locked_append(path, serialized=b"a\tb\tc\n")
    storage.locked_append(path, serialized="d\te\tf\n")
    assert path.read_bytes() == b"a\tb\tc\nd\te\tf\n"


def test_locked_append_rejects_mixed_arguments(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        storage.locked_append(tmp_path / "x", row={"a": 1}, serialized=b"x\n")
