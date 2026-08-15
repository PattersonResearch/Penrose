from __future__ import annotations

import errno
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import threading
import tracemalloc

import pytest

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

from penrose import generation_archive as archive
from penrose import storage
from penrose.failures import ArtifactWriteFailure, EngineInvariantError


RUN_ID = "run-safe-1"
SOURCE_TYPE = "generated_hypothesis"


def _manifest(root: Path, *, status: str = "registered", run_id: str = RUN_ID) -> dict:
    return {
        "schema_version": 1,
        "dream_run_id": run_id,
        "source_type": SOURCE_TYPE,
        "status": status,
        "generation_budget": 3,
        "candidates_generated": 0 if status == "registered" else 3,
        "artifact_dir": str(root),
    }


def _create(root: Path) -> dict:
    manifest = _manifest(root)
    archive.create_base_manifest(
        root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE)
    return manifest


def _state_paths(root: Path) -> list[Path]:
    return sorted((root / "manifest_states").glob("????????-*.json"))


def _state_payload(value: dict) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
            default=str,
        )
        + "\n"
    ).encode("utf-8")


def _replace_state(root: Path, path: Path, value: dict) -> Path:
    payload = _state_payload(value)
    digest = hashlib.sha256(payload).hexdigest()
    sequence = int(value["sequence"])
    replacement = path.with_name(f"{sequence:08d}-{digest}.json")
    path.unlink()
    replacement.write_bytes(payload)
    slot = root / "manifest_states" / "_slots" / f"{sequence:08d}.sha256"
    slot.write_bytes((digest + "\n").encode("ascii"))
    return replacement


def _append_in_process(root: str, manifest: dict, results) -> None:
    try:
        view = archive.append_manifest_state(
            root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
        results.put(("ok", view.sequence, view.latest_manifest["status"]))
    except BaseException as exc:  # pragma: no cover - asserted in parent process
        results.put(("error", type(exc).__name__, str(exc)))


def test_base_manifest_is_create_once_with_exact_legacy_bytes(tmp_path):
    root = tmp_path / RUN_ID
    manifest = _manifest(root)
    expected = json.dumps(manifest, indent=2, default=str).encode("utf-8")

    first = archive.create_base_manifest(
        root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE)
    second = archive.create_base_manifest(
        root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE)

    assert first == second
    assert first.sequence == 0
    assert (root / "manifest.json").read_bytes() == expected
    changed = dict(manifest, status="different")
    with pytest.raises(EngineInvariantError):
        archive.create_base_manifest(
            root, changed, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert (root / "manifest.json").read_bytes() == expected


def test_states_are_full_contiguous_hash_linked_snapshots_and_base_is_frozen(tmp_path):
    root = tmp_path / RUN_ID
    base = _create(root)
    base_bytes = (root / "manifest.json").read_bytes()
    generated = dict(base, status="generated", candidates_generated=3)
    complete = dict(generated, status="complete", candidates_admitted=1)

    first = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)
    second = archive.append_manifest_state(
        root, complete, run_id=RUN_ID, source_type=SOURCE_TYPE)

    paths = _state_paths(root)
    assert [path.name[:8] for path in paths] == ["00000001", "00000002"]
    first_raw, second_raw = (path.read_bytes() for path in paths)
    first_state, second_state = (json.loads(raw) for raw in (first_raw, second_raw))
    base_hash = hashlib.sha256(base_bytes).hexdigest()
    first_hash = hashlib.sha256(first_raw).hexdigest()
    assert first_state == {
        "schema_version": 1,
        "sequence": 1,
        "previous_state_sha256": base_hash,
        "base_manifest_sha256": base_hash,
        "manifest": generated,
    }
    assert second_state["sequence"] == 2
    assert second_state["previous_state_sha256"] == first_hash
    assert second_state["base_manifest_sha256"] == base_hash
    assert second_state["manifest"] == complete
    assert first.sequence == 1 and second.sequence == 2
    assert second.latest_manifest == complete
    assert archive.load_latest_manifest(
        root, run_id=RUN_ID, source_type=SOURCE_TYPE) == complete
    assert (root / "manifest.json").read_bytes() == base_bytes


def test_exact_state_retry_creates_no_new_snapshot(tmp_path):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)

    first = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)
    state_bytes = _state_paths(root)[0].read_bytes()
    second = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)

    assert second == first
    assert len(_state_paths(root)) == 1
    assert _state_paths(root)[0].read_bytes() == state_bytes


def test_legacy_manifest_without_states_is_readable_and_frozen(tmp_path):
    root = tmp_path / RUN_ID
    root.mkdir()
    base = _manifest(root)
    legacy_bytes = (json.dumps(base, separators=(", ", ": ")) + "\n").encode()
    (root / "manifest.json").write_bytes(legacy_bytes)

    view = archive.validate_archive(
        root, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert view.sequence == 0
    assert view.latest_manifest == base
    assert view.base_manifest_sha256 == hashlib.sha256(legacy_bytes).hexdigest()

    generated = dict(base, status="generated", candidates_generated=3)
    archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)
    state = json.loads(_state_paths(root)[0].read_bytes())
    assert state["base_manifest_sha256"] == hashlib.sha256(legacy_bytes).hexdigest()
    assert (root / "manifest.json").read_bytes() == legacy_bytes


def test_pending_sequence_claim_recovers_by_exact_retry(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)
    real_create = storage.immutable_create_at
    failed = False

    def fail_state(parent_fd, name, payload, **kwargs):
        nonlocal failed
        path = Path(kwargs["audit_path"])
        if (
            path.parent.name == "manifest_states"
            and path.suffix == ".json"
            and not failed
        ):
            failed = True
            raise ArtifactWriteFailure("planted state publication failure")
        return real_create(parent_fd, name, payload, **kwargs)

    monkeypatch.setattr(storage, "immutable_create_at", fail_state)
    with pytest.raises(ArtifactWriteFailure):
        archive.append_manifest_state(
            root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert not _state_paths(root)
    assert list((root / "manifest_states" / "_slots").glob("*.sha256"))

    monkeypatch.setattr(storage, "immutable_create_at", real_create)
    recovered = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert recovered.sequence == 1
    assert recovered.latest_manifest == generated


@pytest.mark.parametrize("publication", ["slot", "state"])
def test_commit_uncertainty_recovers_when_publication_succeeds_then_raises(
    tmp_path, monkeypatch, publication
):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)
    real_create = storage.immutable_create_at
    raised = False

    def publish_then_raise(parent_fd, name, payload, **kwargs):
        nonlocal raised
        target = Path(kwargs["audit_path"])
        is_slot = target.suffix == ".sha256"
        is_state = target.suffix == ".json" and "manifest_states" in target.parts
        selected = (publication == "slot" and is_slot) or (
            publication == "state" and is_state
        )
        if not raised and selected:
            raised = True
            real_create(parent_fd, name, payload, **kwargs)
            raise ArtifactWriteFailure(f"planted {publication} commit uncertainty")
        return real_create(parent_fd, name, payload, **kwargs)

    monkeypatch.setattr(storage, "immutable_create_at", publish_then_raise)
    with pytest.raises(ArtifactWriteFailure, match="commit uncertainty"):
        archive.append_manifest_state(
            root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
        )

    monkeypatch.setattr(storage, "immutable_create_at", real_create)
    recovered = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
    )
    assert recovered.sequence == 1
    assert recovered.latest_manifest == generated
    assert len(_state_paths(root)) == 1


def test_state_directory_fsync_uncertainty_is_reasserted_by_exact_retry(
    tmp_path, monkeypatch
):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)
    states_dir = root / "manifest_states"
    real_fsync = storage._fsync_directory_descriptor
    state_directory_calls = 0

    def fail_first_state_directory_fsync(parent_fd):
        nonlocal state_directory_calls
        opened = os.fstat(parent_fd)
        named = states_dir.stat()
        if (
            _state_paths(root)
            and (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino)
        ):
            state_directory_calls += 1
            if state_directory_calls == 1:
                raise OSError(errno.EIO, "planted state-directory fsync uncertainty")
        return real_fsync(parent_fd)

    monkeypatch.setattr(
        storage, "_fsync_directory_descriptor", fail_first_state_directory_fsync
    )
    with pytest.raises(ArtifactWriteFailure):
        archive.append_manifest_state(
            root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    assert len(_state_paths(root)) == 1

    recovered = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
    )
    assert recovered.sequence == 1
    assert recovered.latest_manifest == generated
    assert state_directory_calls >= 2


def test_concurrent_different_states_cannot_fork_one_sequence(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    base = _create(root)
    left = dict(base, status="left")
    right = dict(base, status="right")
    barrier = threading.Barrier(2)

    def synchronize_slot():
        barrier.wait(timeout=5)

    monkeypatch.setattr(archive, "_before_pending_claim", synchronize_slot)
    results = []
    errors = []

    def append(value):
        try:
            results.append(archive.append_manifest_state(
                root, value, run_id=RUN_ID, source_type=SOURCE_TYPE))
        except BaseException as exc:  # pragma: no cover - assertion aid
            errors.append(exc)

    threads = [threading.Thread(target=append, args=(value,)) for value in (left, right)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert all(not thread.is_alive() for thread in threads)
    assert len(results) == 1
    assert len(errors) == 1 and isinstance(errors[0], EngineInvariantError), (
        getattr(errors[0], "audit_detail", None),
        repr(getattr(errors[0], "cause", None)),
    )
    assert len(_state_paths(root)) == 1
    view = archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert view.sequence == 1


def test_different_processes_cannot_publish_divergent_state_for_one_sequence(
    tmp_path, monkeypatch
):
    try:
        context = multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - non-POSIX platform
        pytest.skip("requires fork to inherit the deterministic publication barrier")
    root = tmp_path / RUN_ID
    base = _create(root)
    barrier = context.Barrier(2)

    def synchronize_claim():
        barrier.wait(timeout=10)

    monkeypatch.setattr(archive, "_before_pending_claim", synchronize_claim)
    results = context.Queue()
    processes = [
        context.Process(
            target=_append_in_process,
            args=(str(root), dict(base, status=status), results),
        )
        for status in ("left-process", "right-process")
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)

    assert all(not process.is_alive() for process in processes)
    assert all(process.exitcode == 0 for process in processes)
    outcomes = [results.get(timeout=2) for _ in processes]
    assert [item[0] for item in outcomes].count("ok") == 1
    errors = [item for item in outcomes if item[0] == "error"]
    assert len(errors) == 1 and errors[0][1] == "EngineInvariantError"
    assert len(_state_paths(root)) == 1
    assert archive.validate_archive(
        root, run_id=RUN_ID, source_type=SOURCE_TYPE
    ).sequence == 1


def test_state_publication_keeps_validated_archive_root_descriptor(
    tmp_path, monkeypatch
):
    root = tmp_path / RUN_ID
    base = _create(root)
    displaced = tmp_path / "displaced-run"

    def swap_named_root():
        root.rename(displaced)
        root.mkdir()

    monkeypatch.setattr(archive, "_before_sequence_claim", swap_named_root)
    with pytest.raises(EngineInvariantError):
        archive.append_manifest_state(
            root,
            dict(base, status="generated", candidates_generated=3),
            run_id=RUN_ID,
            source_type=SOURCE_TYPE,
        )

    assert not (root / "manifest_states").exists()
    assert len(_state_paths(displaced)) == 1


def test_exact_retry_fresh_validates_named_root_after_descriptor_swap(
    tmp_path, monkeypatch
):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)
    archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
    )
    displaced = tmp_path / "displaced-exact-run"
    real_create = storage.immutable_create_at
    swapped = False

    def swap_during_reassert(parent_fd, name, payload, **kwargs):
        nonlocal swapped
        if not swapped and name.endswith(".json"):
            swapped = True
            root.rename(displaced)
            root.mkdir()
        return real_create(parent_fd, name, payload, **kwargs)

    monkeypatch.setattr(storage, "immutable_create_at", swap_during_reassert)
    with pytest.raises(EngineInvariantError):
        archive.append_manifest_state(
            root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
        )

    assert not (root / "manifest_states").exists()
    assert len(_state_paths(displaced)) == 1


def test_fresh_validation_refuses_valid_older_archive_root_swap(
    tmp_path, monkeypatch
):
    root = tmp_path / RUN_ID
    base = _create(root)
    replacement = tmp_path / "replacement-base-only"
    replacement.mkdir()
    (replacement / "manifest.json").write_bytes((root / "manifest.json").read_bytes())
    displaced = tmp_path / "displaced-generated-run"
    real_validate = archive.validate_archive
    swapped = False

    def swap_before_fresh_validation(*args, **kwargs):
        nonlocal swapped
        if kwargs.get("_snapshot") is None and not swapped:
            swapped = True
            root.rename(displaced)
            replacement.rename(root)
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(archive, "validate_archive", swap_before_fresh_validation)
    with pytest.raises(
        EngineInvariantError, match="no longer contains the requested lifecycle commit"
    ):
        archive.append_manifest_state(
            root,
            dict(base, status="generated", candidates_generated=3),
            run_id=RUN_ID,
            source_type=SOURCE_TYPE,
        )

    assert archive.validate_archive(
        root, run_id=RUN_ID, source_type=SOURCE_TYPE
    ).sequence == 0
    assert len(_state_paths(displaced)) == 1


@pytest.mark.parametrize(
    ("status", "timestamp"),
    [
        ("generated", "generated_at"),
        ("search_registered", "search_registered_at"),
        ("complete", "completed_at"),
        ("generated_only", "completed_at"),
        ("no_admitted_candidates", "completed_at"),
        ("failed", "completed_at"),
    ],
)
def test_pending_journal_recovers_exact_payload_across_timestamp_recompute(
    tmp_path, monkeypatch, status, timestamp
):
    root = tmp_path / RUN_ID
    base = _create(root)
    frozen = dict(
        base,
        status=status,
        candidates_generated=3,
        **{timestamp: "2026-01-01T00:00:00+00:00"},
    )

    def crash_after_pending():
        raise KeyboardInterrupt("planted crash after pending journal")

    monkeypatch.setattr(archive, "_before_sequence_claim", crash_after_pending)
    with pytest.raises(KeyboardInterrupt):
        archive.append_manifest_state(
            root, frozen, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    assert list((root / "manifest_states" / "_pending").glob("*.json"))
    assert not list((root / "manifest_states" / "_slots").glob("*.sha256"))

    monkeypatch.setattr(archive, "_before_sequence_claim", lambda: None)
    recomputed = dict(frozen, **{timestamp: "2026-01-02T00:00:00+00:00"})
    recovered = archive.append_manifest_state(
        root, recomputed, run_id=RUN_ID, source_type=SOURCE_TYPE
    )

    assert recovered.latest_manifest == frozen
    assert recovered.sequence == 1


def test_slot_then_crash_recovers_from_pending_payload(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    base = _create(root)
    frozen = dict(
        base,
        status="generated",
        candidates_generated=3,
        generated_at="2026-01-01T00:00:00+00:00",
    )
    real_publish = archive._publish_at
    crashed = False

    def crash_before_state(root_fd, archive_root, components, name, payload):
        nonlocal crashed
        if components == ("manifest_states",) and name.endswith(".json") and not crashed:
            crashed = True
            raise KeyboardInterrupt("planted crash after slot before state")
        return real_publish(root_fd, archive_root, components, name, payload)

    monkeypatch.setattr(archive, "_publish_at", crash_before_state)
    with pytest.raises(KeyboardInterrupt):
        archive.append_manifest_state(
            root, frozen, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    assert list((root / "manifest_states" / "_pending").glob("*.json"))
    assert list((root / "manifest_states" / "_slots").glob("*.sha256"))
    assert not _state_paths(root)

    monkeypatch.setattr(archive, "_publish_at", real_publish)
    recovered = archive.append_manifest_state(
        root,
        dict(frozen, generated_at="2026-01-02T00:00:00+00:00"),
        run_id=RUN_ID,
        source_type=SOURCE_TYPE,
    )
    assert recovered.latest_manifest == frozen
    assert recovered.sequence == 1


@pytest.mark.parametrize("corruption", ["malformed", "ambiguous", "slot_mismatch"])
def test_pending_journal_corruption_or_ambiguity_fails_closed(
    tmp_path, monkeypatch, corruption
):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)

    def crash_after_pending():
        raise KeyboardInterrupt("leave pending journal")

    monkeypatch.setattr(archive, "_before_sequence_claim", crash_after_pending)
    with pytest.raises(KeyboardInterrupt):
        archive.append_manifest_state(
            root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    pending = root / "manifest_states" / "_pending" / "00000001.json"
    if corruption == "malformed":
        pending.write_bytes(b'{"schema_version":')
    elif corruption == "ambiguous":
        extra = root / "manifest_states" / "_pending" / "00000002.json"
        extra.write_bytes(pending.read_bytes())
    else:
        slots = root / "manifest_states" / "_slots"
        slots.mkdir()
        (slots / "00000001.sha256").write_text("f" * 64 + "\n")

    with pytest.raises(EngineInvariantError):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


def test_state_limit_refuses_before_any_archive_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "MAX_STATE_FILES", 1)
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)
    archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
    )

    def snapshot() -> dict[str, bytes]:
        return {
            str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }

    before = snapshot()
    exact = archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
    )
    assert exact.sequence == 1
    assert snapshot() == before

    with pytest.raises(EngineInvariantError, match="state limit"):
        archive.append_manifest_state(
            root,
            dict(generated, status="complete", completed_at="later"),
            run_id=RUN_ID,
            source_type=SOURCE_TYPE,
        )
    assert snapshot() == before


def test_state_limit_still_allows_last_in_bound_pending_recovery(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(archive, "MAX_STATE_FILES", 1)
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(
        base,
        status="generated",
        candidates_generated=3,
        generated_at="frozen",
    )

    def crash_after_pending():
        raise KeyboardInterrupt("last in-bound pending state")

    monkeypatch.setattr(archive, "_before_sequence_claim", crash_after_pending)
    with pytest.raises(KeyboardInterrupt):
        archive.append_manifest_state(
            root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    monkeypatch.setattr(archive, "_before_sequence_claim", lambda: None)

    recovered = archive.append_manifest_state(
        root,
        dict(generated, generated_at="recomputed"),
        run_id=RUN_ID,
        source_type=SOURCE_TYPE,
    )
    assert recovered.sequence == 1
    assert recovered.latest_manifest == generated


def test_validation_rejects_pending_state_beyond_state_limit(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated", candidates_generated=3)
    archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE
    )

    def crash_after_pending():
        raise KeyboardInterrupt("pending state above later configured limit")

    monkeypatch.setattr(archive, "_before_sequence_claim", crash_after_pending)
    with pytest.raises(KeyboardInterrupt):
        archive.append_manifest_state(
            root,
            dict(generated, status="complete", completed_at="frozen"),
            run_id=RUN_ID,
            source_type=SOURCE_TYPE,
        )

    monkeypatch.setattr(archive, "MAX_STATE_FILES", 1)
    with pytest.raises(EngineInvariantError, match="exceeds.*state limit"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


def test_validation_streams_many_large_completed_pending_states(tmp_path):
    root = tmp_path / RUN_ID
    base = _create(root)
    states = root / "manifest_states"
    slots = states / "_slots"
    pending = states / "_pending"
    slots.mkdir(parents=True)
    pending.mkdir()
    previous = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    padding = "x" * (256 * 1024)
    for sequence in range(1, 33):
        manifest = dict(
            base,
            status=f"streamed-{sequence}",
            candidates_generated=3,
            padding=padding,
        )
        state = {
            "schema_version": archive.STATE_SCHEMA_VERSION,
            "sequence": sequence,
            "previous_state_sha256": previous,
            "base_manifest_sha256": hashlib.sha256(
                (root / "manifest.json").read_bytes()
            ).hexdigest(),
            "manifest": manifest,
        }
        payload = archive._state_bytes(state)
        digest = hashlib.sha256(payload).hexdigest()
        (states / f"{sequence:08d}-{digest}.json").write_bytes(payload)
        (pending / f"{sequence:08d}.json").write_bytes(payload)
        (slots / f"{sequence:08d}.sha256").write_text(digest + "\n")
        previous = digest

    del manifest, state, payload, padding
    gc.collect()
    tracemalloc.start()
    try:
        view = archive.validate_archive(
            root, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert view.sequence == 32
    # Validation may retain the latest payload and one current comparison, but
    # must not accumulate both full state histories in memory.
    assert peak < 8 * 1024 * 1024


@pytest.mark.parametrize("corruption", ["gap", "fork", "filename_hash"])
def test_validate_rejects_sequence_gap_fork_and_filename_hash(tmp_path, corruption):
    root = tmp_path / RUN_ID
    base = _create(root)
    generated = dict(base, status="generated")
    archive.append_manifest_state(
        root, generated, run_id=RUN_ID, source_type=SOURCE_TYPE)
    original = _state_paths(root)[0]
    original_payload = original.read_bytes()
    original_state = json.loads(original_payload)

    if corruption == "gap":
        original_state["sequence"] = 2
        _replace_state(root, original, original_state)
    elif corruption == "fork":
        forked = dict(original_state)
        forked["manifest"] = dict(generated, status="forked")
        fork_payload = _state_payload(forked)
        fork_digest = hashlib.sha256(fork_payload).hexdigest()
        fork_path = original.with_name(f"00000001-{fork_digest}.json")
        fork_path.write_bytes(fork_payload)
        hashes = sorted((original.name.split("-")[1][:-5], fork_digest))
        (root / "manifest_states" / "_slots" / "00000001.sha256").write_bytes(
            (hashes[0] + "\n").encode("ascii"))
    else:
        original.rename(original.with_name(f"00000001-{'0' * 64}.json"))

    with pytest.raises(EngineInvariantError):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


@pytest.mark.parametrize("field", ["previous_state_sha256", "base_manifest_sha256"])
def test_validate_rejects_predecessor_and_base_anchor_mismatch(tmp_path, field):
    root = tmp_path / RUN_ID
    base = _create(root)
    archive.append_manifest_state(
        root, dict(base, status="generated"), run_id=RUN_ID, source_type=SOURCE_TYPE)
    original = _state_paths(root)[0]
    state = json.loads(original.read_bytes())
    state[field] = "f" * 64
    _replace_state(root, original, state)

    with pytest.raises(EngineInvariantError):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


@pytest.mark.parametrize("field", ["dream_run_id", "source_type", "artifact_dir"])
def test_authoritative_binding_rejects_mismatch_before_write(tmp_path, field):
    root = tmp_path / RUN_ID
    manifest = _manifest(root)
    manifest[field] = {
        "dream_run_id": "other-run",
        "source_type": "synthesized_hypothesis",
        "artifact_dir": str(tmp_path / "other"),
    }[field]

    with pytest.raises(ValueError):
        archive.create_base_manifest(
            root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert not root.exists()


def test_injected_run_id_validator_avoids_import_cycle_and_remains_authoritative(tmp_path):
    root = tmp_path / "custom:run"
    manifest = _manifest(root, run_id="custom:run")
    seen = []

    def validator(value):
        seen.append(value)
        if value != "custom:run":
            raise ValueError("wrong")
        return value

    view = archive.create_base_manifest(
        root,
        manifest,
        run_id="custom:run",
        source_type=SOURCE_TYPE,
        run_id_validator=validator,
    )
    assert view.sequence == 0
    assert seen


def test_reads_are_regular_file_only_and_bounded(tmp_path):
    root = tmp_path / RUN_ID
    root.mkdir()
    victim = tmp_path / "victim.json"
    victim.write_text(json.dumps(_manifest(root)))
    (root / "manifest.json").symlink_to(victim)
    with pytest.raises(EngineInvariantError, match="regular file"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)

    (root / "manifest.json").unlink()
    (root / "manifest.json").write_bytes(b"{" + b" " * 512 + b"}")
    with pytest.raises(EngineInvariantError, match="bounded read limit"):
        archive.validate_archive(
            root, run_id=RUN_ID, source_type=SOURCE_TYPE, max_bytes=64)


def test_validation_rejects_same_inode_mutation_after_read(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    _create(root)
    base_path = root / "manifest.json"
    original = base_path.read_bytes()
    original_inode = base_path.stat().st_ino

    def mutate_held_file():
        changed = original.replace(b'"registered"', b'"REGISTERED"')
        assert len(changed) == len(original)
        with base_path.open("r+b") as stream:
            stream.write(changed)
            stream.flush()
            os.fsync(stream.fileno())
        assert base_path.stat().st_ino == original_inode

    monkeypatch.setattr(archive, "_before_snapshot_revalidation", mutate_held_file)
    with pytest.raises(EngineInvariantError, match="changed during validation"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


def test_validation_rejects_archive_root_replacement_after_read(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    _create(root)
    displaced = tmp_path / f"{RUN_ID}-displaced"

    def replace_root():
        root.rename(displaced)
        root.mkdir()
        (root / "manifest.json").write_bytes(
            (displaced / "manifest.json").read_bytes()
        )

    monkeypatch.setattr(archive, "_before_snapshot_revalidation", replace_root)
    with pytest.raises(EngineInvariantError, match="changed during validation"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


@pytest.mark.parametrize(
    "malformation",
    [
        "duplicate_key",
        "nan",
        "infinity",
        "negative_infinity",
        "invalid_utf8",
        "nonobject",
        "excessive_depth",
    ],
)
def test_strict_json_rejects_noncanonical_or_structurally_unsafe_inputs(
    tmp_path, malformation
):
    root = tmp_path / RUN_ID
    root.mkdir()
    manifest = _manifest(root)
    if malformation == "nonobject":
        payload = b"[]"
    elif malformation == "invalid_utf8":
        payload = json.dumps(manifest).encode()[:-1] + b'\xff}'
    elif malformation == "excessive_depth":
        nested: object = 1
        for _ in range(archive.MAX_JSON_DEPTH + 1):
            nested = [nested]
        payload = json.dumps(dict(manifest, nested=nested)).encode()
    else:
        payload = json.dumps(manifest).encode()
        if malformation == "duplicate_key":
            payload = payload[:-1] + b', "status": "duplicate"}'
        elif malformation == "nan":
            payload = payload.replace(b'"generation_budget": 3', b'"generation_budget": NaN')
        elif malformation == "infinity":
            payload = payload.replace(b'"generation_budget": 3', b'"generation_budget": Infinity')
        else:
            payload = payload.replace(
                b'"generation_budget": 3', b'"generation_budget": -Infinity'
            )
    (root / "manifest.json").write_bytes(payload)

    with pytest.raises(EngineInvariantError):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


@pytest.mark.parametrize("unsafe", [float("nan"), float("inf"), float("-inf")])
def test_create_rejects_nonfinite_json_before_publishing(tmp_path, unsafe):
    root = tmp_path / RUN_ID
    manifest = dict(_manifest(root), unsafe=unsafe)

    with pytest.raises(EngineInvariantError, match="invalid JSON"):
        archive.create_base_manifest(
            root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    assert not root.exists()


@pytest.mark.parametrize("depth", [archive.MAX_JSON_DEPTH + 1, 2_000])
def test_append_rejects_excessive_or_recursive_depth_before_claim(
    tmp_path, depth
):
    root = tmp_path / RUN_ID
    base = _create(root)
    nested: object = 1
    for _ in range(depth):
        nested = [nested]
    manifest = dict(base, status="deep", nested=nested)

    with pytest.raises(EngineInvariantError):
        archive.append_manifest_state(
            root, manifest, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    assert not (root / "manifest_states").exists()


def test_broken_or_symlinked_state_directory_fails_closed(tmp_path):
    root = tmp_path / RUN_ID
    _create(root)
    (root / "manifest_states").symlink_to(tmp_path / "missing-states")

    with pytest.raises(EngineInvariantError, match="must be a directory"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


def test_sequence_claim_without_pending_state_is_rejected(tmp_path):
    root = tmp_path / RUN_ID
    base = _create(root)
    slots = root / "manifest_states" / "_slots"
    slots.mkdir(parents=True)
    (slots / "00000001.sha256").write_text("a" * 64 + "\n")
    with pytest.raises(EngineInvariantError, match="no recoverable pending state"):
        archive.load_latest_manifest(
            root, run_id=RUN_ID, source_type=SOURCE_TYPE)

    (slots / "00000002.sha256").write_text("b" * 64 + "\n")
    with pytest.raises(EngineInvariantError, match="gap or fork"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


@pytest.mark.parametrize("kind", ["state", "slot"])
def test_malformed_state_or_slot_filename_is_rejected(tmp_path, kind):
    root = tmp_path / RUN_ID
    _create(root)
    if kind == "state":
        path = root / "manifest_states" / "not-a-state.json"
    else:
        path = root / "manifest_states" / "_slots" / "not-a-slot.sha256"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")

    with pytest.raises(EngineInvariantError, match="filename is malformed"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


def test_state_size_is_checked_before_sequence_claim_publication(tmp_path):
    root = tmp_path / RUN_ID
    base = _create(root)
    limit = len((root / "manifest.json").read_bytes()) + 8
    oversized = dict(base, status="generated", detail="x" * 1024)

    with pytest.raises(EngineInvariantError, match="exceeds the bounded read limit"):
        archive.append_manifest_state(
            root,
            oversized,
            run_id=RUN_ID,
            source_type=SOURCE_TYPE,
            max_bytes=limit,
        )
    assert not (root / "manifest_states").exists()


@pytest.mark.parametrize("limit", [0, -1, True, archive.MAX_MANIFEST_BYTES + 1])
def test_read_limit_cannot_disable_the_bound(tmp_path, limit):
    root = tmp_path / RUN_ID
    _create(root)
    with pytest.raises(ValueError, match="max_bytes"):
        archive.validate_archive(
            root, run_id=RUN_ID, source_type=SOURCE_TYPE, max_bytes=limit)


def test_state_count_is_bounded(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    base = _create(root)
    archive.append_manifest_state(
        root, dict(base, status="one"), run_id=RUN_ID, source_type=SOURCE_TYPE)
    archive.append_manifest_state(
        root, dict(base, status="two"), run_id=RUN_ID, source_type=SOURCE_TYPE)
    monkeypatch.setattr(archive, "MAX_STATE_FILES", 1)

    with pytest.raises(EngineInvariantError, match="too many"):
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)


def test_directory_enumeration_stops_at_bounded_limit_plus_one(tmp_path, monkeypatch):
    root = tmp_path / RUN_ID
    _create(root)
    states = root / "manifest_states"
    states.mkdir()
    monkeypatch.setattr(archive, "MAX_STATE_FILES", 1)
    for index in range(19):
        (states / f"ignored-{index:02d}.txt").write_text("x")

    with pytest.raises(EngineInvariantError, match="bounded entry limit") as caught:
        archive.validate_archive(root, run_id=RUN_ID, source_type=SOURCE_TYPE)
    assert caught.value.audit_detail["entries"] == 19


def test_long_chain_validation_stays_within_bounded_file_descriptor_budget(tmp_path):
    if resource is None or not Path("/dev/fd").is_dir():  # pragma: no cover
        pytest.skip("requires a process file-descriptor inventory")
    root = tmp_path / RUN_ID
    base = _create(root)
    for sequence in range(1, 33):
        archive.append_manifest_state(
            root,
            dict(base, status=f"state-{sequence}"),
            run_id=RUN_ID,
            source_type=SOURCE_TYPE,
        )

    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    open_count = len(os.listdir("/dev/fd"))
    constrained_soft = open_count + 12
    if original[0] != resource.RLIM_INFINITY and constrained_soft >= original[0]:
        pytest.skip("process already has a tighter descriptor limit than this test can set")
    if original[1] != resource.RLIM_INFINITY and constrained_soft > original[1]:
        pytest.skip("hard descriptor limit is too low for deterministic setup")
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (constrained_soft, original[1]))
        view = archive.validate_archive(
            root, run_id=RUN_ID, source_type=SOURCE_TYPE
        )
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, original)

    assert view.sequence == 32
