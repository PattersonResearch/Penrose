"""Fault-injection coverage for the additive storage foundation API."""
from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import multiprocessing
import os
import select
import signal
import threading
import time
from pathlib import Path

import pytest

import penrose.storage as storage
from penrose.failures import ArtifactWriteFailure, EngineInvariantError


def _append_from_process(path: str, worker: int) -> None:
    for index in range(30):
        storage.locked_append(path, {"worker": worker, "index": index})


def _integrity_append_from_process(path: str, worker: int) -> None:
    for index in range(12):
        payload = f'{{"worker": {worker}, "index": {index}}}\n'.encode()
        storage.locked_append(
            path,
            serialized=payload,
            require_clean_jsonl_tail=True,
        )


def _wait_for_artifact_lock(path: str, acquired) -> None:
    with storage.artifact_lock(path):
        acquired.set()


def _immutable_create_from_process(path: str, payload: bytes, start, results) -> None:
    start.wait(10)
    try:
        created = storage.immutable_create(path, payload)
    except BaseException as exc:
        results.put((type(exc).__name__, None))
    else:
        results.put(("ok", created))


def _immutable_create_at_from_process(parent_fd, name, payload, start, results) -> None:
    start.wait(10)
    try:
        created = storage.immutable_create_at(parent_fd, name, payload)
    except BaseException as exc:
        results.put((type(exc).__name__, None))
    else:
        results.put(("ok", created))


def _crash_immutable_at_before_publication(parent_fd: int, name: str) -> None:
    def crash_link(_source, _target, **_kwargs):
        os._exit(74)

    storage.os.link = crash_link
    storage.immutable_create_at(parent_fd, name, b"complete")


def _crash_immutable_at_after_publication(parent_fd: int, name: str) -> None:
    real_link = storage.os.link

    def publish_then_crash(source, target, **kwargs):
        real_link(source, target, **kwargs)
        os._exit(75)

    storage.os.link = publish_then_crash
    storage.immutable_create_at(parent_fd, name, b"complete")


def _crash_immutable_before_publication(path: str) -> None:
    def crash_link(_source, _target, **_kwargs):
        os._exit(73)

    storage.os.link = crash_link
    storage.immutable_create(path, b"complete")


def _wait_for_operation_lock(path: str, acquired) -> None:
    with storage.operation_lock(path):
        acquired.set()


def _own_lock_then_exit(path: str, ready, exit_now) -> None:
    with storage.artifact_lock(path):
        ready.set()
        if not exit_now.wait(10):
            os._exit(2)
        os._exit(0)


def _own_operation_then_exit(path: str, ready, exit_now) -> None:
    with storage.operation_lock(path):
        ready.set()
        if not exit_now.wait(10):
            os._exit(2)
        os._exit(0)


def _hold_raw_sidecar_flock(lock_path: str, ready, release) -> None:
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    storage.fcntl.flock(fd, storage.fcntl.LOCK_EX)
    ready.set()
    if not release.wait(10):
        os._exit(2)
    storage.fcntl.flock(fd, storage.fcntl.LOCK_UN)
    os.close(fd)


def _wait_child(pid: int, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        waited_pid, status = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            return status
        time.sleep(0.01)
    os.kill(pid, signal.SIGKILL)
    _, status = os.waitpid(pid, 0)
    pytest.fail(f"fork child {pid} did not exit; killed with status {status}")


def _real_signal_transition_scenario(
    path: str, result_fd: int, *, force_failure_after_fork: bool = False
) -> None:
    """Run the fatal-signal-risk regression outside the pytest parent."""
    grandchild_read, grandchild_write = os.pipe()
    grandchild_pid: list[int] = []
    handler_seen = False
    interrupted = False
    grandchild_reaped = False
    previous_hook = storage._after_sidecar_pending
    previous_handler = signal.getsignal(signal.SIGUSR1)
    previous_term_handler = signal.getsignal(signal.SIGTERM)
    report = b"error:scenario-incomplete"

    def timeout_handler(_signum, _frame) -> None:
        raise TimeoutError("supervisor requested scenario cleanup")

    def signal_handler(_signum, _frame) -> None:
        nonlocal handler_seen
        handler_seen = True
        pending = tuple(storage._PENDING_FDS)
        if len(pending) != 1:
            raise AssertionError("signal ran before descriptor became pending")
        inherited_fd = pending[0]
        pid = os.fork()
        if pid == 0:
            try:
                os.close(grandchild_read)
                os.close(result_fd)
                try:
                    os.fstat(inherited_fd)
                except OSError as exc:
                    outcome = b"closed" if exc.errno == errno.EBADF else b"wrong"
                else:
                    outcome = b"leaked"
                os.write(grandchild_write, outcome)
                os._exit(0)
            except BaseException:
                os._exit(9)
        grandchild_pid.append(pid)
        raise KeyboardInterrupt()

    def queue_signal_while_masked() -> None:
        os.kill(os.getpid(), signal.SIGUSR1)

    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1})
        signal.signal(signal.SIGUSR1, signal_handler)
        signal.signal(signal.SIGTERM, timeout_handler)
        storage._after_sidecar_pending = queue_signal_while_masked
        try:
            with storage.artifact_lock(path):
                # Delivery may occur just after the transition mask is restored
                # on macOS.  pause keeps the supervised child at a safe point.
                signal.pause()
                raise AssertionError("SIGUSR1 handler did not interrupt the scope")
        except KeyboardInterrupt:
            interrupted = True

        if not handler_seen or not interrupted or len(grandchild_pid) != 1:
            raise AssertionError("signal/fork/interrupt evidence was incomplete")
        if storage._PENDING_FDS or storage._current_ownership() is not None:
            raise AssertionError("signal interruption left storage ownership")
        if force_failure_after_fork:
            raise AssertionError("forced failure after nested fork")

        readable, _, _ = select.select([grandchild_read], [], [], 5)
        if not readable or os.read(grandchild_read, 32) != b"closed":
            raise AssertionError("fork child retained the pending descriptor")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            waited_pid, status = os.waitpid(grandchild_pid[0], os.WNOHANG)
            if waited_pid == grandchild_pid[0]:
                grandchild_reaped = True
                break
            time.sleep(0.01)
        else:
            os.kill(grandchild_pid[0], signal.SIGKILL)
            os.waitpid(grandchild_pid[0], 0)
            grandchild_reaped = True
            raise AssertionError("nested fork child did not exit")
        if os.waitstatus_to_exitcode(status) != 0:
            raise AssertionError("nested fork child failed")

        storage._after_sidecar_pending = previous_hook
        with storage.artifact_lock(path):
            pass
        report = b"ok"
    except BaseException as exc:
        report = f"error:{type(exc).__name__}:{exc}".encode("utf-8")[:512]
    finally:
        storage._after_sidecar_pending = previous_hook
        if grandchild_pid and not grandchild_reaped:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    waited_pid, _ = os.waitpid(grandchild_pid[0], os.WNOHANG)
                except ChildProcessError:
                    grandchild_reaped = True
                    break
                if waited_pid == grandchild_pid[0]:
                    grandchild_reaped = True
                    break
                time.sleep(0.01)
            if not grandchild_reaped:
                try:
                    os.kill(grandchild_pid[0], signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    os.waitpid(grandchild_pid[0], 0)
                except ChildProcessError:
                    pass
                grandchild_reaped = True
        if grandchild_pid and grandchild_reaped and report != b"ok":
            report += b":nested-cleaned"
        # Never restore SIG_DFL while a late SIGUSR1 could still be pending in
        # this supervised child.  It exits immediately with the signal blocked.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1, signal.SIGTERM})
        signal.signal(signal.SIGUSR1, previous_handler)
        signal.signal(signal.SIGTERM, previous_term_handler)
        for fd in (grandchild_read, grandchild_write):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.write(result_fd, report)
        finally:
            os.close(result_fd)
        os._exit(0 if report == b"ok" else 1)


def _supervise_real_signal_transition(
    path: Path, *, force_failure_after_fork: bool = False
) -> tuple[bytes, int]:
    result_read, result_write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(result_read)
        _real_signal_transition_scenario(
            str(path),
            result_write,
            force_failure_after_fork=force_failure_after_fork,
        )

    os.close(result_write)
    readable, _, _ = select.select([result_read], [], [], 10)
    if not readable:
        # Request cooperative cleanup first so the supervisor's finally block
        # reaps its nested child.  SIGKILL remains only a last-resort bound.
        os.kill(pid, signal.SIGTERM)
        readable, _, _ = select.select([result_read], [], [], 3)
    report = os.read(result_read, 512) if readable else b"error:timeout-no-report"
    os.close(result_read)
    status = _wait_child(pid, timeout=3)
    return report, status


class _InjectedLockAbort(BaseException):
    pass


def test_stable_dumps_is_compact_sorted_utf8_and_rejects_nonfinite() -> None:
    assert storage.stable_dumps({"z": 1, "a": "café"}) == '{"a":"caf\\u00e9","z":1}'
    assert storage.stable_dumps({"values": {3, 1, 2}}) == '{"values":[1,2,3]}'
    with pytest.raises(ValueError):
        storage.stable_dumps({"bad": float("nan")})
    with pytest.raises(ValueError):
        storage.stable_dumps({"bad": float("inf")})


def test_locked_append_preserves_jsonl_bytes_and_flushes(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    storage.locked_append(path, {"b": 2, "a": 1})
    storage.locked_append(path, rows=[{"n": 1}, {"n": 2}])
    assert path.read_bytes() == b'{"a":1,"b":2}\n{"n":1}\n{"n":2}\n'
    rows, reports = storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)
    assert rows == [{"a": 1, "b": 2}, {"n": 1}, {"n": 2}]
    assert reports == []
    assert path.with_name(path.name + ".lock").exists()


def test_integrity_append_preserves_clean_bytes_and_supports_nested_lock(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scientific.jsonl"
    original = b'{"id": "old"}\n'
    path.write_bytes(original)
    with storage.artifact_lock(path):
        storage.locked_append(
            path,
            serialized=b'{"id": "new"}\n',
            require_clean_jsonl_tail=True,
        )
    assert path.read_bytes() == original + b'{"id": "new"}\n'


@pytest.mark.parametrize(
    "tail",
    [
        b'{"id": "complete"}',
        b'42',
        b'{"value": NaN}',
    ],
    ids=["object", "scalar", "legacy-nan"],
)
def test_integrity_append_separates_a_complete_non_newline_tail(
    tmp_path: Path, tail: bytes
) -> None:
    path = tmp_path / "complete-tail.jsonl"
    path.write_bytes(tail)
    storage.locked_append(
        path,
        serialized=b'{"id": "next"}\n',
        require_clean_jsonl_tail=True,
    )
    assert path.read_bytes() == tail + b'\n{"id": "next"}\n'


def test_integrity_append_accepts_valid_tail_larger_than_scan_chunk(
    tmp_path: Path,
) -> None:
    path = tmp_path / "large-complete-tail.jsonl"
    tail = json.dumps({"value": "x" * (192 * 1024)}).encode("utf-8")
    path.write_bytes(tail)
    storage.locked_append(
        path,
        serialized=b'{"id": "next"}\n',
        require_clean_jsonl_tail=True,
    )
    assert path.read_bytes() == tail + b'\n{"id": "next"}\n'


def test_integrity_append_scans_only_complete_final_row_after_newline(
    tmp_path: Path,
) -> None:
    path = tmp_path / "complete-final-row.jsonl"
    original = b'{"id": "first"}\n{"id": "complete"}'
    path.write_bytes(original)
    storage.locked_append(
        path,
        serialized=b'{"id": "next"}\n',
        require_clean_jsonl_tail=True,
    )
    assert path.read_bytes() == original + b'\n{"id": "next"}\n'


def test_integrity_append_refuses_torn_tail_without_mutation(tmp_path: Path) -> None:
    path = tmp_path / "torn-tail.jsonl"
    secret = "PENROSE_LLM_API_KEY=must-not-leak"
    original = b'{"id": "complete"}\n{"id":' + secret.encode("utf-8")
    path.write_bytes(original)
    with pytest.raises(ArtifactWriteFailure) as caught:
        storage.locked_append(
            path,
            serialized=b'{"id": "must-survive"}\n',
            require_clean_jsonl_tail=True,
        )
    assert path.read_bytes() == original
    assert caught.value.audit_detail["operation"] == "locked_append"
    assert "invalid final row" in str(caught.value.cause)
    assert secret not in str(caught.value)
    assert secret not in str(caught.value.audit_detail)
    assert secret not in str(caught.value.cause)


def test_integrity_append_ignores_corrupt_middle_when_tail_is_clean(
    tmp_path: Path,
) -> None:
    path = tmp_path / "corrupt-middle.jsonl"
    original = b'{"id": "first"}\nnot-json\n{"id": "last"}\n'
    path.write_bytes(original)
    storage.locked_append(
        path,
        serialized=b'{"id": "next"}\n',
        require_clean_jsonl_tail=True,
    )
    assert path.read_bytes() == original + b'{"id": "next"}\n'


def test_integrity_append_requires_newline_framing_before_filesystem_io(
    tmp_path: Path,
) -> None:
    path = tmp_path / "never-created.jsonl"
    with pytest.raises(ValueError, match="newline-terminated"):
        storage.locked_append(
            path,
            serialized=b'{"id": "missing-newline"}',
            require_clean_jsonl_tail=True,
        )
    assert not path.exists()
    assert not Path(str(path) + ".lock").exists()


def test_default_append_retains_legacy_torn_tail_concatenation(tmp_path: Path) -> None:
    path = tmp_path / "legacy-tail.jsonl"
    path.write_bytes(b'{"torn":')
    storage.locked_append(path, serialized=b'{"id": "next"}\n')
    assert path.read_bytes() == b'{"torn":{"id": "next"}\n'


def test_integrity_append_serializes_processes_after_non_newline_tail(
    tmp_path: Path,
) -> None:
    path = tmp_path / "process-integrity.jsonl"
    path.write_bytes(b'{"seed": true}')
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(target=_integrity_append_from_process, args=(str(path), worker))
        for worker in range(4)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(15)
        assert [process.exitcode for process in processes] == [0] * len(processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(3)
            if process.is_alive():
                process.kill()
                process.join(1)

    rows, reports = storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)
    assert reports == []
    assert len(rows) == 1 + (4 * 12)
    assert rows[0] == {"seed": True}
    observed = {(row["worker"], row["index"]) for row in rows[1:]}
    assert observed == {(worker, index) for worker in range(4) for index in range(12)}


def test_atomic_replace_crash_before_rename_leaves_original_and_cleans_orphan(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.json"
    path.write_bytes(b"old\n")
    orphan = tmp_path / ".snapshot.json.crashed.tmp"
    orphan.write_bytes(b"new but never renamed\n")

    # Simulate a process dying after temp creation but before os.replace.
    assert path.read_bytes() == b"old\n"
    assert orphan.exists()
    storage.cleanup_orphaned_temps(path)
    assert path.read_bytes() == b"old\n"
    assert not orphan.exists()

    storage.atomic_replace(path, b"new\n")

    assert path.read_bytes() == b"new\n"
    assert list(tmp_path.glob(".snapshot.json.*.tmp")) == []


def test_atomic_replace_failure_before_rename_preserves_original(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(b"original")

    def fail_replace(_source, _destination):
        raise PermissionError("injected rename failure")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(ArtifactWriteFailure) as caught:
        storage.atomic_replace(path, b"replacement")

    assert path.read_bytes() == b"original"
    assert isinstance(caught.value.cause, PermissionError)
    assert not list(tmp_path.glob(".artifact.json.*.tmp"))


def test_atomic_replace_after_rename_has_new_content(tmp_path: Path) -> None:
    path = tmp_path / "durable.json"
    path.write_bytes(b"before")
    storage.atomic_replace(path, b"after")
    assert path.read_bytes() == b"after"


def test_immutable_create_publishes_exact_bytes_and_retries_idempotently(
    tmp_path: Path,
) -> None:
    path = tmp_path / "immutable.json"
    assert storage.immutable_create(path, b'{"value":1}\n') is True
    assert path.read_bytes() == b'{"value":1}\n'
    assert storage.immutable_create(path, b'{"value":1}\n') is False
    assert path.read_bytes() == b'{"value":1}\n'
    assert not list(tmp_path.glob(".immutable.json.*.penrose-storage-tmp.lock"))


def test_immutable_create_reenters_an_existing_artifact_lock(tmp_path: Path) -> None:
    path = tmp_path / "immutable.json"
    with storage.artifact_lock(path):
        assert storage.immutable_create(path, b"payload") is True
        assert storage.immutable_create(path, b"payload") is False
    assert path.read_bytes() == b"payload"

    with storage.artifact_lock(tmp_path / "other-artifact"):
        with pytest.raises(EngineInvariantError):
            storage.immutable_create(tmp_path / "different-target", b"payload")


def test_immutable_create_canonical_parent_alias_and_empty_payload(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    alias_parent = tmp_path / "alias"
    alias_parent.symlink_to(real_parent, target_is_directory=True)

    assert storage.immutable_create(alias_parent / "empty.bin", b"") is True
    assert storage.immutable_create(real_parent / "empty.bin", b"") is False
    assert (real_parent / "empty.bin").read_bytes() == b""


def test_immutable_create_refuses_different_existing_bytes_without_mutation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "immutable.json"
    path.write_bytes(b"first")
    with pytest.raises(EngineInvariantError):
        storage.immutable_create(path, b"second")
    assert path.read_bytes() == b"first"


def test_immutable_create_failure_before_publication_leaves_no_final(
    tmp_path: Path, monkeypatch,
) -> None:
    path = tmp_path / "immutable.json"

    def fail_link(_source, _target, **_kwargs):
        raise PermissionError("injected no-clobber publication failure")

    monkeypatch.setattr(storage.os, "link", fail_link)
    with pytest.raises(ArtifactWriteFailure) as caught:
        storage.immutable_create(path, b"payload")
    assert isinstance(caught.value.cause, PermissionError)
    assert not path.exists()
    assert not list(tmp_path.glob(".immutable.json.*.penrose-storage-tmp.lock"))


def test_immutable_create_postpublication_failure_is_commit_uncertain(
    tmp_path: Path, monkeypatch,
) -> None:
    path = tmp_path / "immutable.json"
    real_fsync = storage._directory_fsync
    calls = 0

    def fail_directory_once(directory):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("injected directory fsync failure")
        return real_fsync(directory)

    monkeypatch.setattr(storage, "_directory_fsync", fail_directory_once)
    with pytest.raises(ArtifactWriteFailure):
        storage.immutable_create(path, b"committed")
    assert path.read_bytes() == b"committed"
    assert not list(tmp_path.glob(".immutable.json.*.penrose-storage-tmp.lock"))

    assert storage.immutable_create(path, b"committed") is False


def test_immutable_create_rejects_artifact_and_sidecar_symlinks(
    tmp_path: Path,
) -> None:
    victim = tmp_path / "victim"
    victim.write_bytes(b"victim")
    artifact = tmp_path / "artifact"
    artifact.symlink_to(victim)
    with pytest.raises(ArtifactWriteFailure):
        storage.immutable_create(artifact, b"replacement")

    sidecar_target = tmp_path / "sidecar-target"
    Path(str(sidecar_target) + ".lock").symlink_to(victim)
    with pytest.raises(ArtifactWriteFailure):
        storage.immutable_create(sidecar_target, b"replacement")
    assert victim.read_bytes() == b"victim"


@pytest.mark.parametrize(
    ("payloads", "expected_results"),
    [
        ((b"same", b"same"), {("ok", True), ("ok", False)}),
        ((b"first", b"second"), {("ok", True), ("EngineInvariantError", None)}),
    ],
)
def test_immutable_create_process_races_are_linearizable(
    tmp_path: Path, payloads, expected_results,
) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("immutable-create process test requires POSIX fork")
    context = multiprocessing.get_context("fork")
    path = tmp_path / "immutable.bin"
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(
            target=_immutable_create_from_process,
            args=(str(path), payload, start, results),
        )
        for payload in payloads
    ]
    for process in processes:
        process.start()
    start.set()
    observed = {results.get(timeout=10) for _process in processes}
    for process in processes:
        process.join(10)
        assert process.exitcode == 0

    assert observed == expected_results
    assert path.read_bytes() in set(payloads)
    assert not list(tmp_path.glob(".immutable.bin.*.penrose-storage-tmp.lock"))


def test_immutable_create_cleans_only_target_orphan_temps(tmp_path: Path) -> None:
    path = tmp_path / "immutable.json"
    orphan = tmp_path / ".immutable.json.crashed.penrose-storage-tmp.lock"
    unrelated = tmp_path / ".other.json.crashed.tmp"
    orphan.write_bytes(b"partial")
    unrelated.write_bytes(b"keep")

    assert storage.immutable_create(path, b"complete") is True

    assert not orphan.exists()
    assert unrelated.read_bytes() == b"keep"
    assert path.read_bytes() == b"complete"


def test_immutable_create_abrupt_crash_temp_is_advisory_and_retry_cleans_it(
    tmp_path: Path,
) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("immutable-create crash test requires POSIX fork")
    from penrose import protected_state

    context = multiprocessing.get_context("fork")
    path = tmp_path / "immutable.json"
    process = context.Process(
        target=_crash_immutable_before_publication, args=(str(path),)
    )
    process.start()
    process.join(10)
    assert process.exitcode == 73
    assert not path.exists()
    orphans = list(tmp_path.glob(".immutable.json.*.penrose-storage-tmp.lock"))
    assert len(orphans) == 1
    assert protected_state._cas_entries(tmp_path) == []

    assert storage.immutable_create(path, b"complete") is True
    assert not orphans[0].exists()
    assert protected_state._cas_entries(tmp_path) == [{
        "relative_path": "immutable.json",
        "byte_length": len(b"complete"),
        "sha256": hashlib.sha256(b"complete").hexdigest(),
    }]


def test_immutable_create_retry_repeats_parent_fsync_after_commit_uncertainty(
    tmp_path: Path, monkeypatch,
) -> None:
    path = tmp_path / "immutable.json"
    real_fsync = storage._directory_fsync
    calls = 0

    def fail_once(directory):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("first fsync uncertain")
        return real_fsync(directory)

    monkeypatch.setattr(storage, "_directory_fsync", fail_once)
    with pytest.raises(ArtifactWriteFailure):
        storage.immutable_create(path, b"committed")
    assert path.read_bytes() == b"committed"
    assert storage.immutable_create(path, b"committed") is False
    assert calls == 2


def test_immutable_create_cleanup_failure_preserves_primary_commit_error(
    tmp_path: Path, monkeypatch,
) -> None:
    path = tmp_path / "immutable.json"
    real_unlink = storage.os.unlink

    def fail_directory(_directory):
        raise OSError("primary directory fsync failure")

    def fail_temp_unlink(candidate):
        if str(candidate).endswith(".penrose-storage-tmp.lock"):
            raise PermissionError("secondary cleanup failure")
        return real_unlink(candidate)

    monkeypatch.setattr(storage, "_directory_fsync", fail_directory)
    monkeypatch.setattr(storage.os, "unlink", fail_temp_unlink)
    with pytest.raises(ArtifactWriteFailure) as caught:
        storage.immutable_create(path, b"committed")

    assert isinstance(caught.value.cause, OSError)
    assert "primary directory fsync failure" in str(caught.value.cause)
    assert path.read_bytes() == b"committed"


def test_immutable_create_at_is_descriptor_relative_and_exact(tmp_path: Path) -> None:
    unrelated = tmp_path / ".artifact.json.not-owned.penrose-storage-tmp.lock"
    unrelated.write_bytes(b"keep")
    active = tmp_path / (
        f".artifact.json.{os.getpid()}-{'a' * 32}.penrose-storage-tmp.lock"
    )
    active.write_bytes(b"active-writer")
    parent_fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        assert storage.immutable_create_at(parent_fd, "artifact.json", b"exact") is True
        assert storage.immutable_create_at(parent_fd, "artifact.json", b"exact") is False
        with pytest.raises(EngineInvariantError):
            storage.immutable_create_at(parent_fd, "artifact.json", b"different")
        for unsafe in ("", ".", "..", "child/name", "\x00"):
            with pytest.raises(ArtifactWriteFailure):
                storage.immutable_create_at(parent_fd, unsafe, b"payload")
    finally:
        os.close(parent_fd)
    assert (tmp_path / "artifact.json").read_bytes() == b"exact"
    assert unrelated.read_bytes() == b"keep"
    assert active.read_bytes() == b"active-writer"


def test_immutable_create_at_retry_reasserts_parent_fsync(tmp_path: Path, monkeypatch) -> None:
    parent_fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    real_fsync = storage._fsync_directory_descriptor
    calls = 0

    def fail_once(fd):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("commit uncertain")
        return real_fsync(fd)

    monkeypatch.setattr(storage, "_fsync_directory_descriptor", fail_once)
    try:
        with pytest.raises(ArtifactWriteFailure):
            storage.immutable_create_at(parent_fd, "artifact.json", b"committed")
        assert (tmp_path / "artifact.json").read_bytes() == b"committed"
        assert storage.immutable_create_at(parent_fd, "artifact.json", b"committed") is False
    finally:
        os.close(parent_fd)
    assert calls == 2


@pytest.mark.parametrize(
    ("payloads", "expected"),
    [
        ((b"same", b"same"), {("ok", True), ("ok", False)}),
        ((b"left", b"right"), {("ok", True), ("EngineInvariantError", None)}),
    ],
)
def test_immutable_create_at_process_races_are_linearizable(
    tmp_path: Path, payloads, expected,
) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("descriptor-relative process test requires POSIX fork")
    context = multiprocessing.get_context("fork")
    parent_fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(
            target=_immutable_create_at_from_process,
            args=(parent_fd, "artifact.bin", payload, start, results),
        )
        for payload in payloads
    ]
    try:
        for process in processes:
            process.start()
        start.set()
        observed = {results.get(timeout=10) for _ in processes}
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
    finally:
        os.close(parent_fd)
    assert observed == expected
    assert (tmp_path / "artifact.bin").read_bytes() in set(payloads)


def test_immutable_create_at_crash_exposes_no_partial_final(tmp_path: Path) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("descriptor-relative crash test requires POSIX fork")
    context = multiprocessing.get_context("fork")
    parent_fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    process = context.Process(
        target=_crash_immutable_at_before_publication,
        args=(parent_fd, "artifact.bin"),
    )
    process.start()
    process.join(10)
    assert process.exitcode == 74
    assert not (tmp_path / "artifact.bin").exists()
    assert len(list(tmp_path.glob(".artifact.bin.*.penrose-storage-tmp.lock"))) == 1
    try:
        assert storage.immutable_create_at(parent_fd, "artifact.bin", b"complete") is True
    finally:
        os.close(parent_fd)
    assert (tmp_path / "artifact.bin").read_bytes() == b"complete"
    assert not list(tmp_path.glob(".artifact.bin.*.penrose-storage-tmp.lock"))


def test_immutable_create_at_retry_cleans_postpublication_crash_temp(
    tmp_path: Path,
) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("descriptor-relative crash test requires POSIX fork")
    context = multiprocessing.get_context("fork")
    parent_fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    process = context.Process(
        target=_crash_immutable_at_after_publication,
        args=(parent_fd, "artifact.bin"),
    )
    process.start()
    process.join(10)
    assert process.exitcode == 75
    assert (tmp_path / "artifact.bin").read_bytes() == b"complete"
    assert len(list(tmp_path.glob(".artifact.bin.*.penrose-storage-tmp.lock"))) == 1
    try:
        assert storage.immutable_create_at(parent_fd, "artifact.bin", b"complete") is False
    finally:
        os.close(parent_fd)
    assert not list(tmp_path.glob(".artifact.bin.*.penrose-storage-tmp.lock"))


def test_immutable_create_at_cleanup_does_not_replace_primary_error(
    tmp_path: Path, monkeypatch,
) -> None:
    parent_fd = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    real_unlink = storage.os.unlink

    def fail_link(*_args, **_kwargs):
        raise PermissionError("primary publication failure")

    def fail_unlink(name, **kwargs):
        if str(name).endswith(".penrose-storage-tmp.lock"):
            raise OSError("secondary cleanup failure")
        return real_unlink(name, **kwargs)

    monkeypatch.setattr(storage.os, "link", fail_link)
    monkeypatch.setattr(storage.os, "unlink", fail_unlink)
    try:
        with pytest.raises(ArtifactWriteFailure) as caught:
            storage.immutable_create_at(parent_fd, "artifact.bin", b"payload")
    finally:
        os.close(parent_fd)
    assert isinstance(caught.value.cause, PermissionError)


def test_concurrent_process_appends_have_no_interleaved_rows(tmp_path: Path) -> None:
    path = tmp_path / "concurrent.jsonl"
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("process-lock test requires the tested POSIX fork start method")
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(target=_append_from_process, args=(str(path), worker))
        for worker in (1, 2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)
        assert process.exitcode == 0

    rows, reports = storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)
    assert reports == []
    assert len(rows) == 60
    assert {(row["worker"], row["index"]) for row in rows} == {
        (worker, index) for worker in (1, 2) for index in range(30)
    }


def test_partial_final_line_is_torn_tail_not_a_strict_failure(tmp_path: Path) -> None:
    path = tmp_path / "tail.jsonl"
    path.write_bytes(b'{"row":1}\n{"row":2}\n{"row":')

    rows, reports = storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)

    assert rows == [{"row": 1}, {"row": 2}]
    assert len(reports) == 1
    assert reports[0].kind == "torn_tail"
    assert reports[0].row_number == 3
    assert reports[0].recoverable is True
    assert path.read_bytes().endswith(b'{"row":')


def test_corrupt_middle_is_strict_failure_with_private_location(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.jsonl"
    path.write_bytes(b'{"row":1}\n{not-json}\n{"row":3}\n')

    with pytest.raises(EngineInvariantError) as caught:
        storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)

    failure = caught.value
    assert failure.audit_detail["path"] == str(path)
    assert failure.audit_detail["row_number"] == 2
    assert "not-json" not in str(failure.audit_detail)
    assert str(path) not in str(failure)
    assert path.read_bytes() == b'{"row":1}\n{not-json}\n{"row":3}\n'


def test_fail_open_skips_corrupt_middle_and_reports_without_repair(tmp_path: Path) -> None:
    path = tmp_path / "derived.jsonl"
    original = b'{"row":1}\n{not-json}\n{"row":3}\n'
    path.write_bytes(original)

    rows, reports = storage.read_jsonl(path, policy=storage.DERIVED_FAIL_OPEN)

    assert rows == [{"row": 1}, {"row": 3}]
    assert len(reports) == 1
    assert reports[0].kind == "corrupt_middle"
    assert reports[0].recoverable is False
    assert path.read_bytes() == original


def test_lock_contention_serializes_second_writer(tmp_path: Path) -> None:
    path = tmp_path / "contended.jsonl"
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def hold_lock() -> None:
        with storage.artifact_lock(path):
            entered.set()
            assert release.wait(5)

    def append_after_lock() -> None:
        storage.locked_append(path, {"writer": 2})
        finished.set()

    holder = threading.Thread(target=hold_lock, daemon=True)
    writer = threading.Thread(target=append_after_lock, daemon=True)
    holder.start()
    assert entered.wait(5)
    writer.start()
    time.sleep(0.1)
    assert not finished.is_set()
    release.set()
    holder.join(5)
    writer.join(5)
    assert finished.is_set()
    storage.locked_append(path, {"writer": 1})
    rows, reports = storage.read_jsonl(path, policy=storage.INTEGRITY_STRICT)
    assert reports == []
    assert [row["writer"] for row in rows] == [2, 1]


def test_artifact_lock_reentrant_append_replace_uses_one_sidecar_open_and_flock(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "reentrant.jsonl"
    real_open = storage._OS_OPEN
    real_flock = storage.fcntl.flock
    counts = {"sidecar_open": 0, "lock": 0, "unlock": 0}

    def counted_open(candidate, flags, mode=0o777):
        if os.fspath(candidate) == str(path) + ".lock":
            counts["sidecar_open"] += 1
        return real_open(candidate, flags, mode)

    def counted_flock(fd, operation):
        if operation == storage.fcntl.LOCK_EX:
            counts["lock"] += 1
        elif operation == storage.fcntl.LOCK_UN:
            counts["unlock"] += 1
        return real_flock(fd, operation)

    monkeypatch.setattr(storage, "_OS_OPEN", counted_open)
    monkeypatch.setattr(storage.fcntl, "flock", counted_flock)
    failure: list[BaseException] = []

    def exercise() -> None:
        try:
            with storage.artifact_lock(path) as yielded:
                assert yielded is None
                storage.locked_append(path, {"first": True})
                storage.atomic_replace(path, b'{"replacement":true}\n')
        except BaseException as exc:  # surfaced in the joining test thread
            failure.append(exc)

    worker = threading.Thread(target=exercise, daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive(), "same-thread lock reentry deadlocked"
    assert failure == []
    assert counts == {"sidecar_open": 1, "lock": 1, "unlock": 1}
    assert path.read_bytes() == b'{"replacement":true}\n'


def test_symlink_parent_alias_reenters_same_canonical_lock_without_deadlock(
    tmp_path: Path, monkeypatch
) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    alias_parent = tmp_path / "alias"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    real_path = real_parent / "artifact.jsonl"
    alias_path = alias_parent / "artifact.jsonl"
    real_flock = storage.fcntl.flock
    exclusive_count = 0

    def counted_flock(fd, operation):
        nonlocal exclusive_count
        if operation == storage.fcntl.LOCK_EX:
            exclusive_count += 1
        return real_flock(fd, operation)

    monkeypatch.setattr(storage.fcntl, "flock", counted_flock)
    completed = threading.Event()

    def exercise() -> None:
        with storage.artifact_lock(alias_path):
            storage.locked_append(real_path, {"alias": True})
        completed.set()

    worker = threading.Thread(target=exercise, daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive(), "canonical parent-alias reentry deadlocked"
    assert completed.is_set()
    assert exclusive_count == 1
    assert real_path.read_bytes() == b'{"alias":true}\n'


def test_second_process_blocks_on_flock_then_proceeds(tmp_path: Path) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("process-lock test requires POSIX fork")
    path = tmp_path / "process-contention.jsonl"
    context = multiprocessing.get_context("fork")
    acquired = context.Event()

    process = context.Process(
        target=_wait_for_artifact_lock, args=(str(path), acquired), daemon=True
    )
    try:
        with storage.artifact_lock(path):
            process.start()
            assert not acquired.wait(0.25)

        assert acquired.wait(5)
        process.join(5)
        assert not process.is_alive(), "process contender deadlocked"
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)


@pytest.mark.parametrize("window", ["after-open", "after-flock"])
def test_fork_gate_covers_pending_and_pre_registration_descriptor_windows(
    tmp_path: Path, monkeypatch, window: str
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("fork-window test requires POSIX fork")
    path = tmp_path / f"fork-window-{window}.jsonl"
    window_entered = threading.Event()
    continue_acquisition = threading.Event()
    owner_ready = threading.Event()
    release_owner = threading.Event()
    owner_errors: list[BaseException] = []
    opened_fd: list[int] = []

    real_open_sidecar = storage._open_sidecar
    real_flock = storage.fcntl.flock

    if window == "after-open":
        def paused_open(target, lock_path):
            fd = real_open_sidecar(target, lock_path)
            opened_fd.append(fd)
            window_entered.set()
            assert continue_acquisition.wait(5)
            return fd

        monkeypatch.setattr(storage, "_open_sidecar", paused_open)
    else:
        paused = False

        def paused_flock(fd, operation):
            nonlocal paused
            result = real_flock(fd, operation)
            if operation == storage.fcntl.LOCK_EX and not paused:
                paused = True
                opened_fd.append(fd)
                window_entered.set()
                assert continue_acquisition.wait(5)
            return result

        monkeypatch.setattr(storage.fcntl, "flock", paused_flock)

    def own_lock() -> None:
        try:
            with storage.artifact_lock(path):
                owner_ready.set()
                assert release_owner.wait(5)
        except BaseException as exc:
            owner_errors.append(exc)

    owner = threading.Thread(target=own_lock, daemon=True)
    owner.start()
    assert window_entered.wait(5)
    assert len(opened_fd) == 1

    child_read, child_write = os.pipe()
    timer = threading.Timer(0.2, continue_acquisition.set)
    timer.start()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - parent asserts the child observation
        try:
            os.close(child_read)
            try:
                os.fstat(opened_fd[0])
            except OSError as exc:
                result = b"closed" if exc.errno == errno.EBADF else b"wrong-error"
            else:
                result = b"leaked"
            os.write(child_write, result)
            os._exit(0)
        except BaseException:
            os._exit(4)

    os.close(child_write)
    timer.join(2)
    assert time.monotonic() - started >= 0.15
    assert owner_ready.wait(5)
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable, "fork child did not report descriptor state"
    assert os.read(child_read, 32) == b"closed"
    os.close(child_read)

    acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), acquired), daemon=True
    )
    contender.start()
    assert not acquired.wait(0.25), "child cleanup released the parent lock"
    release_owner.set()
    owner.join(5)
    contender.join(5)
    assert not owner.is_alive(), "owner deadlocked after fork window"
    assert not contender.is_alive(), "contender deadlocked after owner release"
    assert acquired.is_set()
    assert owner_errors == []

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        waited_pid, status = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            break
        time.sleep(0.01)
    else:
        os.kill(pid, signal.SIGKILL)
        waited_pid, status = os.waitpid(pid, 0)
        pytest.fail("fork-window child did not exit")
    assert os.waitstatus_to_exitcode(status) == 0


def test_same_thread_fork_from_pending_transition_is_reentrant_and_closes_child_fd(
    tmp_path: Path, monkeypatch
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("same-thread fork test requires POSIX fork")
    path = tmp_path / "same-thread-fork.jsonl"
    child_read, child_write = os.pipe()
    child_pid: list[int] = []
    hook_calls = 0

    def fork_while_gate_is_held() -> None:
        nonlocal hook_calls
        hook_calls += 1
        assert hook_calls == 1
        pending = tuple(storage._PENDING_FDS)
        assert len(pending) == 1
        inherited_fd = pending[0]
        pid = os.fork()
        if pid == 0:  # pragma: no cover - parent verifies the child report
            try:
                os.close(child_read)
                try:
                    os.fstat(inherited_fd)
                except OSError as exc:
                    result = b"closed" if exc.errno == errno.EBADF else b"wrong"
                else:
                    result = b"leaked"
                os.write(child_write, result)
                os._exit(0)
            except BaseException:
                os._exit(5)
        child_pid.append(pid)

    monkeypatch.setattr(storage, "_after_sidecar_pending", fork_while_gate_is_held)
    with storage.artifact_lock(path):
        assert child_pid, "same-thread fork hook did not return to the parent"
    os.close(child_write)
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable, "same-thread fork child did not report"
    assert os.read(child_read, 32) == b"closed"
    os.close(child_read)
    status = _wait_child(child_pid[0])
    assert os.waitstatus_to_exitcode(status) == 0


def test_real_signal_fork_and_interrupt_is_deferred_until_fd_is_pending(
    tmp_path: Path,
) -> None:
    if not hasattr(os, "fork") or not hasattr(signal, "SIGUSR1"):
        pytest.skip("signal/fork transition test requires POSIX SIGUSR1")
    path = tmp_path / "signal-transition.jsonl"
    report, status = _supervise_real_signal_transition(path)
    assert os.waitstatus_to_exitcode(status) == 0, report.decode(
        "utf-8", errors="replace"
    )
    assert report == b"ok"


def test_supervised_signal_failure_reaps_nested_child(tmp_path: Path) -> None:
    if not hasattr(os, "fork") or not hasattr(signal, "SIGUSR1"):
        pytest.skip("signal/fork cleanup test requires POSIX SIGUSR1")
    report, status = _supervise_real_signal_transition(
        tmp_path / "signal-forced-failure.jsonl",
        force_failure_after_fork=True,
    )
    assert os.waitstatus_to_exitcode(status) == 1
    assert b"forced failure after nested fork" in report
    assert report.endswith(b":nested-cleaned")


def test_transition_mask_targets_python_handlers_not_synchronous_fatal_signals() -> None:
    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("signal-mask classification test requires SIGUSR1")

    def installed_handler(_signum, _frame) -> None:
        pass

    previous_handler = signal.signal(signal.SIGUSR1, installed_handler)
    try:
        blocked = storage._signals_with_python_handlers()
        assert signal.SIGUSR1 in blocked
        assert (signal.SIGINT in blocked) is callable(signal.getsignal(signal.SIGINT))
        available_fatal = {
            getattr(signal, name)
            for name in ("SIGBUS", "SIGFPE", "SIGILL", "SIGSEGV", "SIGSYS", "SIGTRAP")
            if hasattr(signal, name)
        }
        assert blocked.isdisjoint(available_fatal)
    finally:
        signal.signal(signal.SIGUSR1, previous_handler)


def test_blocking_flock_does_not_block_unrelated_fork(
    tmp_path: Path, monkeypatch
) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("blocking-flock fork test requires POSIX fork")
    path = tmp_path / "externally-held.jsonl"
    sidecar = Path(str(path) + ".lock")
    context = multiprocessing.get_context("fork")
    holder_ready = context.Event()
    release_holder = context.Event()
    holder = context.Process(
        target=_hold_raw_sidecar_flock,
        args=(str(sidecar), holder_ready, release_holder),
        daemon=True,
    )
    holder.start()
    assert holder_ready.wait(5)

    real_flock = storage.fcntl.flock
    waiting_in_flock = threading.Event()
    pending_fd: list[int] = []

    def observe_blocking_flock(fd, operation):
        if operation == storage.fcntl.LOCK_EX and not waiting_in_flock.is_set():
            pending_fd.append(fd)
            waiting_in_flock.set()
        return real_flock(fd, operation)

    monkeypatch.setattr(storage.fcntl, "flock", observe_blocking_flock)
    acquired = threading.Event()
    waiter_errors: list[BaseException] = []

    def wait_for_external_holder() -> None:
        try:
            with storage.artifact_lock(path):
                acquired.set()
        except BaseException as exc:
            waiter_errors.append(exc)

    waiter = threading.Thread(target=wait_for_external_holder, daemon=True)
    waiter.start()
    assert waiting_in_flock.wait(5)
    assert not acquired.is_set()

    child_read, child_write = os.pipe()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - parent verifies the child report
        try:
            os.close(child_read)
            try:
                os.fstat(pending_fd[0])
            except OSError as exc:
                result = b"closed" if exc.errno == errno.EBADF else b"wrong"
            else:
                result = b"leaked"
            os.write(child_write, result)
            os._exit(0)
        except BaseException:
            os._exit(6)
    elapsed = time.monotonic() - started
    os.close(child_write)
    assert elapsed < 2.0, "fork waited behind another thread's blocking flock"
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable
    assert os.read(child_read, 32) == b"closed"
    os.close(child_read)
    assert os.waitstatus_to_exitcode(_wait_child(pid)) == 0
    assert not acquired.is_set(), "fork incorrectly released the external flock"

    release_holder.set()
    holder.join(5)
    assert not holder.is_alive()
    assert holder.exitcode == 0
    waiter.join(5)
    assert not waiter.is_alive()
    assert acquired.is_set()
    assert waiter_errors == []


def test_fork_during_release_waits_for_close_and_inherits_no_untracked_fd(
    tmp_path: Path, monkeypatch
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("release-transition fork test requires POSIX fork")
    path = tmp_path / "release-transition.jsonl"
    release_body = threading.Event()
    transition_entered = threading.Event()
    continue_release = threading.Event()
    owner_ready = threading.Event()
    owner_fd: list[int] = []
    owner_errors: list[BaseException] = []
    paused = False

    def pause_release() -> None:
        nonlocal paused
        if not paused:
            paused = True
            transition_entered.set()
            assert continue_release.wait(5)

    monkeypatch.setattr(storage, "_before_release_close", pause_release)

    def own_then_release() -> None:
        try:
            with storage.artifact_lock(path):
                ownership = storage._current_ownership()
                assert ownership is not None
                owner_fd.append(ownership.fd)
                owner_ready.set()
                assert release_body.wait(5)
        except BaseException as exc:
            owner_errors.append(exc)

    owner = threading.Thread(target=own_then_release, daemon=True)
    owner.start()
    assert owner_ready.wait(5)
    child_read, child_write = os.pipe()
    release_body.set()
    assert transition_entered.wait(5)

    timer = threading.Timer(0.2, continue_release.set)
    timer.start()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - parent verifies the child report
        try:
            os.close(child_read)
            try:
                os.fstat(owner_fd[0])
            except OSError as exc:
                result = b"closed" if exc.errno == errno.EBADF else b"wrong"
            else:
                result = b"leaked"
            os.write(child_write, result)
            os._exit(0)
        except BaseException:
            os._exit(7)
    elapsed = time.monotonic() - started
    os.close(child_write)
    timer.join(2)
    assert 0.15 <= elapsed < 2.0
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable
    assert os.read(child_read, 32) == b"closed"
    os.close(child_read)
    assert os.waitstatus_to_exitcode(_wait_child(pid)) == 0
    owner.join(5)
    assert not owner.is_alive()
    assert owner_errors == []


def test_fork_child_unwinds_inherited_scope_without_unlocking_parent(
    tmp_path: Path,
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("fork ownership test requires POSIX fork")
    path = tmp_path / "fork-reset.jsonl"
    child_ready_read, child_ready_write = os.pipe()
    child_exit_read, child_exit_write = os.pipe()
    context = storage.artifact_lock(path)
    context.__enter__()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - assertions are made by the parent
        try:
            os.close(child_ready_read)
            os.close(child_exit_write)
            # This exits a lexical context acquired by the parent.  The child
            # callback has already closed/reset inherited ownership, so exit
            # must be a no-op rather than LOCK_UN.
            context.__exit__(None, None, None)
            os.write(child_ready_write, b"1")
            os.read(child_exit_read, 1)
            os._exit(0)
        except BaseException:
            os._exit(3)

    os.close(child_ready_write)
    os.close(child_exit_read)
    contender_acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), contender_acquired),
        daemon=True,
    )
    waited_pid = 0
    status = 0
    try:
        readable, _, _ = select.select([child_ready_read], [], [], 5)
        assert readable, "fork child did not unwind inherited scope"
        assert os.read(child_ready_read, 1) == b"1"
        contender.start()
        assert not contender_acquired.wait(0.25)
        os.write(child_exit_write, b"1")
    finally:
        context.__exit__(None, None, None)
        os.close(child_ready_read)
        os.close(child_exit_write)
        if contender.ident is not None:
            contender.join(5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            waited_pid, status = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                break
            time.sleep(0.01)
        if waited_pid != pid:
            os.kill(pid, signal.SIGKILL)
            waited_pid, status = os.waitpid(pid, 0)

    assert not contender.is_alive(), "thread contender deadlocked"
    assert contender_acquired.is_set()
    assert waited_pid == pid
    assert os.waitstatus_to_exitcode(status) == 0


def test_owner_process_os_exit_releases_flock(tmp_path: Path) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("process-lock test requires POSIX fork")
    path = tmp_path / "owner-exit.jsonl"
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    exit_now = context.Event()
    owner = context.Process(
        target=_own_lock_then_exit,
        args=(str(path), ready, exit_now),
        daemon=True,
    )
    acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), acquired), daemon=True
    )
    try:
        owner.start()
        assert ready.wait(5)
        contender.start()
        assert not acquired.wait(0.25)
        exit_now.set()
        owner.join(5)
        assert not owner.is_alive(), "owner process ignored os._exit trigger"
        assert owner.exitcode == 0
        assert acquired.wait(5)
        contender.join(5)
        assert not contender.is_alive(), "lock survived owner os._exit"
    finally:
        if owner.is_alive():
            owner.terminate()
            owner.join(5)


@pytest.mark.parametrize(
    "abort",
    [
        _InjectedLockAbort("abort"),
        KeyboardInterrupt(),
        SystemExit(7),
        asyncio.CancelledError(),
    ],
    ids=[
        "custom-base-exception",
        "keyboard-interrupt",
        "system-exit",
        "asyncio-cancelled-error",
    ],
)
def test_base_exception_paths_release_lock(tmp_path: Path, abort: BaseException) -> None:
    path = tmp_path / "base-exception.jsonl"
    with pytest.raises(type(abort)):
        with storage.artifact_lock(path):
            raise abort

    acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), acquired), daemon=True
    )
    contender.start()
    contender.join(5)
    assert not contender.is_alive()
    assert acquired.is_set()


def test_generator_close_releases_lock(tmp_path: Path) -> None:
    path = tmp_path / "generator-close.jsonl"

    def held_scope():
        with storage.artifact_lock(path):
            yield None

    generator = held_scope()
    assert next(generator) is None
    generator.close()

    acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), acquired), daemon=True
    )
    contender.start()
    contender.join(5)
    assert not contender.is_alive()
    assert acquired.is_set()


def test_base_exception_during_flock_acquisition_releases_local_state(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "acquisition-abort.jsonl"
    real_flock = storage.fcntl.flock
    injected = False

    def abort_once(fd, operation):
        nonlocal injected
        if operation == storage.fcntl.LOCK_EX and not injected:
            injected = True
            raise _InjectedLockAbort("acquisition interrupted")
        return real_flock(fd, operation)

    monkeypatch.setattr(storage.fcntl, "flock", abort_once)
    with pytest.raises(_InjectedLockAbort):
        with storage.artifact_lock(path):
            pytest.fail("interrupted acquisition must not yield")

    acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), acquired), daemon=True
    )
    contender.start()
    contender.join(5)
    assert not contender.is_alive()
    assert acquired.is_set()


def test_body_oserror_propagates_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "body-oserror.jsonl"
    body_error = OSError("body failure, not acquisition")
    with pytest.raises(OSError) as caught:
        with storage.artifact_lock(path):
            raise body_error
    assert caught.value is body_error


def test_cleanup_failure_never_masks_active_body_exception(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "body-and-cleanup-failure.jsonl"
    real_flock = storage.fcntl.flock
    failed = False

    def fail_first_unlock(fd, operation):
        nonlocal failed
        if operation == storage.fcntl.LOCK_UN and not failed:
            failed = True
            raise OSError("injected unlock failure")
        return real_flock(fd, operation)

    monkeypatch.setattr(storage.fcntl, "flock", fail_first_unlock)
    body_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt) as caught:
        with storage.artifact_lock(path):
            raise body_error
    assert caught.value is body_error
    with storage.artifact_lock(path):
        pass


def test_cleanup_oserror_without_body_is_typed_release_failure(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "cleanup-failure.jsonl"
    real_flock = storage.fcntl.flock
    failed = False

    def fail_first_unlock(fd, operation):
        nonlocal failed
        if operation == storage.fcntl.LOCK_UN and not failed:
            failed = True
            raise OSError("injected unlock failure")
        return real_flock(fd, operation)

    monkeypatch.setattr(storage.fcntl, "flock", fail_first_unlock)
    with pytest.raises(ArtifactWriteFailure) as caught:
        with storage.artifact_lock(path):
            pass
    assert caught.value.audit_detail["operation"] == "lock_release"
    assert isinstance(caught.value.cause, OSError)


def test_close_then_raise_does_not_leave_reusable_fd_pending(
    tmp_path: Path, monkeypatch
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("descriptor-reuse test requires POSIX fork")
    path = tmp_path / "close-then-raise.jsonl"
    real_close = storage.os.close
    owner_fd: list[int] = []
    injected = False

    def close_then_raise(fd):
        nonlocal injected
        if owner_fd and fd == owner_fd[0] and not injected:
            injected = True
            real_close(fd)
            raise OSError(errno.EIO, "close reported failure after closing")
        return real_close(fd)

    monkeypatch.setattr(storage.os, "close", close_then_raise)
    with pytest.raises(ArtifactWriteFailure):
        with storage.artifact_lock(path):
            ownership = storage._current_ownership()
            assert ownership is not None
            owner_fd.append(ownership.fd)
    assert injected
    assert owner_fd[0] not in storage._PENDING_FDS

    reused_fd = os.open(os.devnull, os.O_RDONLY)
    assert reused_fd == owner_fd[0]
    child_read, child_write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - parent verifies the child report
        try:
            os.close(child_read)
            try:
                os.fstat(reused_fd)
            except OSError:
                result = b"closed"
            else:
                result = b"open"
            os.write(child_write, result)
            os._exit(0)
        except BaseException:
            os._exit(8)
    os.close(child_write)
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable
    assert os.read(child_read, 32) == b"open"
    os.close(child_read)
    assert os.waitstatus_to_exitcode(_wait_child(pid)) == 0
    os.close(reused_fd)


def test_acquisition_validation_error_survives_close_failure(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "validation-close-failure.jsonl"
    validation_error = OSError(errno.ESTALE, "injected validation failure")
    close_error = OSError(errno.EIO, "injected close failure")
    real_validate = storage._validate_open_endpoint
    real_close = storage.os.close
    sidecar_fd: list[int] = []
    validation_calls = 0

    def fail_validation(fd, endpoint, *, role, target):
        nonlocal validation_calls
        validation_calls += 1
        if role == "sidecar" and validation_calls == 1:
            sidecar_fd.append(fd)
            raise validation_error
        return real_validate(fd, endpoint, role=role, target=target)

    def fail_sidecar_close(fd):
        if sidecar_fd and fd == sidecar_fd[0]:
            raise close_error
        return real_close(fd)

    monkeypatch.setattr(storage, "_validate_open_endpoint", fail_validation)
    monkeypatch.setattr(storage.os, "close", fail_sidecar_close)
    try:
        with pytest.raises(ArtifactWriteFailure) as caught:
            with storage.artifact_lock(path):
                pytest.fail("failed validation must not yield")
        assert caught.value.cause is validation_error
        assert caught.value.cause is not close_error
    finally:
        if sidecar_fd:
            real_close(sidecar_fd[0])
            storage._PENDING_FDS.discard(sidecar_fd[0])


def test_post_local_acquire_interruption_releases_local_lock(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "post-local-acquire.jsonl"
    injected = False

    def interrupt_once():
        nonlocal injected
        if not injected:
            injected = True
            raise _InjectedLockAbort("after local acquire")

    monkeypatch.setattr(storage, "_after_local_lock_acquired", interrupt_once)
    with pytest.raises(_InjectedLockAbort):
        with storage.artifact_lock(path):
            pytest.fail("interrupted local acquisition must not yield")

    acquired = threading.Event()
    contender = threading.Thread(
        target=lambda: _wait_for_artifact_lock(str(path), acquired), daemon=True
    )
    contender.start()
    contender.join(5)
    assert not contender.is_alive(), "local lock leaked after interruption"
    assert acquired.is_set()


def test_nested_depth_interruption_restores_prior_depth(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "nested-depth-interruption.jsonl"
    injected = False

    def interrupt_once():
        nonlocal injected
        if not injected:
            injected = True
            raise _InjectedLockAbort("after depth increment")

    with storage.artifact_lock(path):
        ownership = storage._current_ownership()
        assert ownership is not None and ownership.depth == 1
        monkeypatch.setattr(
            storage, "_after_reentrant_depth_increment", interrupt_once
        )
        with pytest.raises(_InjectedLockAbort):
            with storage.artifact_lock(path):
                pytest.fail("interrupted nested acquisition must not yield")
        assert ownership.depth == 1
        with storage.artifact_lock(path):
            assert ownership.depth == 2
        assert ownership.depth == 1


def test_nested_different_artifact_fails_immediately(tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    with storage.artifact_lock(first):
        started = time.monotonic()
        with pytest.raises(EngineInvariantError):
            with storage.artifact_lock(second):
                pytest.fail("different-artifact nesting must never acquire")
        assert time.monotonic() - started < 0.5
    assert not Path(str(second) + ".lock").exists()


def test_artifact_and_sidecar_symlinks_fail_before_mutation(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"victim")
    artifact_link = tmp_path / "artifact.jsonl"
    artifact_link.symlink_to(victim)

    with pytest.raises(ArtifactWriteFailure):
        storage.locked_append(artifact_link, {"must": "not write"})
    assert victim.read_bytes() == b"victim"
    assert artifact_link.is_symlink()
    assert not Path(str(artifact_link) + ".lock").exists()

    artifact = tmp_path / "ordinary.jsonl"
    artifact.write_bytes(b"original\n")
    sidecar = Path(str(artifact) + ".lock")
    sidecar.symlink_to(victim)
    with pytest.raises(ArtifactWriteFailure):
        storage.locked_append(artifact, {"must": "not append"})
    assert artifact.read_bytes() == b"original\n"
    assert victim.read_bytes() == b"victim"
    assert sidecar.is_symlink()


def test_append_swap_at_open_cannot_write_symlink_victim(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "append-swap.jsonl"
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"victim")
    real_open = storage.Path.open
    swapped = False

    def swap_then_open(target, mode="r", *args, **kwargs):
        nonlocal swapped
        if target == path and mode == "ab" and not swapped:
            swapped = True
            target.unlink(missing_ok=True)
            target.symlink_to(victim)
        return real_open(target, mode, *args, **kwargs)

    monkeypatch.setattr(storage.Path, "open", swap_then_open)
    with pytest.raises(ArtifactWriteFailure):
        storage.locked_append(path, {"must": "not append"})
    assert swapped
    assert victim.read_bytes() == b"victim"
    assert path.is_symlink()


def test_sidecar_substitution_after_flock_fails_before_yield(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "sidecar-substitution.jsonl"
    sidecar = Path(str(path) + ".lock")
    replacement = tmp_path / "replacement.lock"
    replacement.write_bytes(b"replacement")
    real_flock = storage.fcntl.flock
    substituted = False

    def substitute_after_flock(fd, operation):
        nonlocal substituted
        result = real_flock(fd, operation)
        if operation == storage.fcntl.LOCK_EX and not substituted:
            substituted = True
            os.replace(replacement, sidecar)
        return result

    monkeypatch.setattr(storage.fcntl, "flock", substitute_after_flock)
    with pytest.raises(ArtifactWriteFailure) as caught:
        with storage.artifact_lock(path):
            pytest.fail("substituted sidecar must fail before yield")
    assert substituted
    assert isinstance(caught.value.cause, OSError)
    assert caught.value.cause.errno == errno.ESTALE
    assert sidecar.read_bytes() == b"replacement"


def test_stale_pid_state_is_discarded_and_sidecar_persists(tmp_path: Path) -> None:
    path = tmp_path / "stale-state.jsonl"
    stale_fd = os.open(os.devnull, os.O_RDONLY)
    stale = storage._LockOwnership(
        pid=os.getpid() + 1,
        thread_id=threading.get_ident(),
        key="stale-key",
        target=path,
        lock_path=Path(str(path) + ".lock"),
        local_lock=threading.Lock(),
        fd=stale_fd,
    )
    storage._LOCK_STATE.ownership = stale

    with storage.artifact_lock(path):
        assert storage._current_ownership() is not stale
    with pytest.raises(OSError):
        os.fstat(stale_fd)

    sidecar = Path(str(path) + ".lock")
    first_inode = sidecar.stat().st_ino
    with storage.artifact_lock(path):
        pass
    assert sidecar.exists()
    assert sidecar.stat().st_ino == first_inode


def test_token_like_kwargs_fail_before_filesystem_io(tmp_path: Path, monkeypatch) -> None:
    def forbidden_canonicalization(_path):
        raise AssertionError("filesystem/canonicalization must not be reached")

    monkeypatch.setattr(storage, "_canonical_artifact_path", forbidden_canonicalization)
    with pytest.raises(TypeError):
        with storage.artifact_lock(tmp_path / "never-created", token=object()):
            pass
    assert list(tmp_path.iterdir()) == []


def test_hash_helpers_are_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "one.txt"
    path.write_bytes(b"hello")
    assert storage.file_sha256(path) == hashlib.sha256(b"hello").hexdigest()
    assert storage.tree_sha256(tmp_path) == storage.tree_hash(tmp_path)
    first = storage.tree_sha256(tmp_path)
    path.write_bytes(b"hello again")
    assert storage.tree_sha256(tmp_path) != first


def test_operation_lock_allows_nested_different_artifact_writes(tmp_path: Path) -> None:
    operation = tmp_path / "operation"
    appended = tmp_path / "a.jsonl"
    replaced = tmp_path / "b.json"
    with storage.operation_lock(operation):
        storage.locked_append(appended, serialized=b'{"row":1}\n')
        storage.atomic_replace(replaced, b'{"value":2}')
    assert appended.read_bytes() == b'{"row":1}\n'
    assert replaced.read_bytes() == b'{"value":2}'


def test_operation_lock_is_part_of_the_public_storage_export() -> None:
    namespace: dict[str, object] = {}
    exec("from penrose.storage import *", namespace)
    assert "operation_lock" in storage.__all__
    assert namespace["operation_lock"] is storage.operation_lock


def test_operation_lock_rejects_reentry_nesting_reverse_order_and_capability(
    tmp_path: Path,
) -> None:
    operation = tmp_path / "operation"
    with storage.operation_lock(operation):
        with pytest.raises(EngineInvariantError):
            with storage.operation_lock(operation):
                pass
        with pytest.raises(EngineInvariantError):
            with storage.operation_lock(tmp_path / "other-operation"):
                pass
    with storage.artifact_lock(tmp_path / "artifact"):
        with pytest.raises(EngineInvariantError):
            with storage.operation_lock(operation):
                pass
    with pytest.raises(TypeError):
        with storage.operation_lock(operation, token=object()):
            pass


def test_operation_lock_blocks_thread_and_forked_process_then_releases(tmp_path: Path) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("operation-lock process test requires POSIX fork")
    path = tmp_path / "operation"
    thread_acquired = threading.Event()
    thread = threading.Thread(
        target=_wait_for_operation_lock, args=(str(path), thread_acquired), daemon=True)
    with storage.operation_lock(path):
        thread.start()
        time.sleep(0.1)
        assert not thread_acquired.is_set()
    thread.join(5)
    assert thread_acquired.is_set()
    assert not thread.is_alive()

    context = multiprocessing.get_context("fork")
    acquired = context.Event()
    process = context.Process(target=_wait_for_operation_lock, args=(str(path), acquired))
    try:
        with storage.operation_lock(path):
            process.start()
            time.sleep(0.1)
            assert not acquired.is_set()
        assert acquired.wait(5)
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)


def test_operation_lock_control_flow_and_transition_failures_release(
    tmp_path: Path, monkeypatch,
) -> None:
    path = tmp_path / "operation"
    with pytest.raises(KeyboardInterrupt):
        with storage.operation_lock(path):
            raise KeyboardInterrupt()
    with storage.operation_lock(path):
        pass

    def abort_acquire():
        raise _InjectedLockAbort("operation acquire interrupted")

    monkeypatch.setattr(storage, "_after_sidecar_pending", abort_acquire)
    with pytest.raises(_InjectedLockAbort):
        with storage.operation_lock(path):
            pass
    monkeypatch.setattr(storage, "_after_sidecar_pending", lambda: None)
    with storage.operation_lock(path):
        pass

    failed = False

    def abort_release_once():
        nonlocal failed
        if not failed:
            failed = True
            raise _InjectedLockAbort("operation release interrupted")

    monkeypatch.setattr(storage, "_before_release_close", abort_release_once)
    with pytest.raises(_InjectedLockAbort):
        with storage.operation_lock(path):
            pass
    monkeypatch.setattr(storage, "_before_release_close", lambda: None)
    with storage.operation_lock(path):
        pass


def test_operation_lock_canonical_alias_and_symlinks(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    alias_parent = tmp_path / "alias"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    real = real_parent / "operation"
    alias = alias_parent / "operation"
    with storage.operation_lock(real):
        with pytest.raises(EngineInvariantError):
            with storage.operation_lock(alias):
                pass

    victim = tmp_path / "victim"
    victim.write_bytes(b"victim")
    target_link = tmp_path / "target-link"
    target_link.symlink_to(victim)
    with pytest.raises(ArtifactWriteFailure):
        with storage.operation_lock(target_link):
            pass
    sidecar_target = tmp_path / "sidecar-target"
    sidecar = Path(str(sidecar_target) + ".operation.lock")
    sidecar.symlink_to(victim)
    with pytest.raises(ArtifactWriteFailure):
        with storage.operation_lock(sidecar_target):
            pass
    assert victim.read_bytes() == b"victim"


@pytest.mark.parametrize(
    "abort",
    [
        _InjectedLockAbort("abort"),
        KeyboardInterrupt(),
        SystemExit(7),
        GeneratorExit(),
        asyncio.CancelledError(),
    ],
    ids=[
        "custom-base-exception", "keyboard-interrupt", "system-exit",
        "generator-exit", "asyncio-cancelled-error",
    ],
)
def test_operation_lock_base_exception_paths_release(
    tmp_path: Path, abort: BaseException,
) -> None:
    path = tmp_path / "operation-base-exception"
    with pytest.raises(type(abort)):
        with storage.operation_lock(path):
            raise abort
    with storage.operation_lock(path):
        pass


def test_operation_lock_generator_close_releases(tmp_path: Path) -> None:
    path = tmp_path / "operation-generator-close"

    def held_scope():
        with storage.operation_lock(path):
            yield None

    generator = held_scope()
    assert next(generator) is None
    generator.close()
    with storage.operation_lock(path):
        pass


def test_operation_lock_fork_from_pending_transition_closes_child_fd(
    tmp_path: Path, monkeypatch,
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("operation pending-transition test requires POSIX fork")
    path = tmp_path / "operation-pending-fork"
    child_read, child_write = os.pipe()
    child_pid: list[int] = []

    def fork_pending() -> None:
        pending = tuple(storage._PENDING_FDS)
        assert len(pending) == 1
        inherited_fd = pending[0]
        pid = os.fork()
        if pid == 0:  # pragma: no cover - parent verifies report
            try:
                os.close(child_read)
                try:
                    os.fstat(inherited_fd)
                except OSError as exc:
                    result = b"closed" if exc.errno == errno.EBADF else b"wrong"
                else:
                    result = b"leaked"
                os.write(child_write, result)
                os._exit(0)
            except BaseException:
                os._exit(11)
        child_pid.append(pid)

    monkeypatch.setattr(storage, "_after_sidecar_pending", fork_pending)
    with storage.operation_lock(path):
        assert child_pid
    os.close(child_write)
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable
    assert os.read(child_read, 32) == b"closed"
    os.close(child_read)
    assert os.waitstatus_to_exitcode(_wait_child(child_pid[0])) == 0


def test_operation_lock_fork_child_unwinds_without_unlocking_parent(
    tmp_path: Path,
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("operation ownership test requires POSIX fork")
    path = tmp_path / "operation-fork-unwind"
    child_ready_read, child_ready_write = os.pipe()
    child_exit_read, child_exit_write = os.pipe()
    context = storage.operation_lock(path)
    context.__enter__()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - parent verifies behavior
        try:
            os.close(child_ready_read)
            os.close(child_exit_write)
            context.__exit__(None, None, None)
            os.write(child_ready_write, b"1")
            os.read(child_exit_read, 1)
            os._exit(0)
        except BaseException:
            os._exit(12)

    os.close(child_ready_write)
    os.close(child_exit_read)
    acquired = threading.Event()
    contender = threading.Thread(
        target=_wait_for_operation_lock, args=(str(path), acquired), daemon=True)
    try:
        readable, _, _ = select.select([child_ready_read], [], [], 5)
        assert readable
        assert os.read(child_ready_read, 1) == b"1"
        contender.start()
        assert not acquired.wait(0.25), "child unwind released the parent operation lock"
        os.write(child_exit_write, b"1")
    finally:
        context.__exit__(None, None, None)
        os.close(child_ready_read)
        os.close(child_exit_write)
        if contender.ident is not None:
            contender.join(5)
    assert acquired.is_set()
    assert os.waitstatus_to_exitcode(_wait_child(pid)) == 0


def test_operation_lock_owner_os_exit_releases_flock(tmp_path: Path) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("operation owner-exit test requires POSIX fork")
    path = tmp_path / "operation-owner-exit"
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    exit_now = context.Event()
    owner = context.Process(
        target=_own_operation_then_exit,
        args=(str(path), ready, exit_now),
        daemon=True,
    )
    acquired = threading.Event()
    contender = threading.Thread(
        target=_wait_for_operation_lock, args=(str(path), acquired), daemon=True)
    try:
        owner.start()
        assert ready.wait(5)
        contender.start()
        assert not acquired.wait(0.25)
        exit_now.set()
        owner.join(5)
        assert owner.exitcode == 0
        assert acquired.wait(5)
        contender.join(5)
        assert not contender.is_alive()
    finally:
        if owner.is_alive():
            owner.terminate()
            owner.join(5)


def test_operation_lock_fork_during_release_inherits_no_descriptor(
    tmp_path: Path, monkeypatch,
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("operation release-transition test requires POSIX fork")
    path = tmp_path / "operation-release-fork"
    release_body = threading.Event()
    transition_entered = threading.Event()
    continue_release = threading.Event()
    owner_ready = threading.Event()
    owner_fd: list[int] = []
    owner_errors: list[BaseException] = []
    paused = False

    def pause_release() -> None:
        nonlocal paused
        if not paused:
            paused = True
            transition_entered.set()
            assert continue_release.wait(5)

    monkeypatch.setattr(storage, "_before_release_close", pause_release)

    def own_then_release() -> None:
        try:
            with storage.operation_lock(path):
                ownership = storage._current_operation_ownership()
                assert ownership is not None
                owner_fd.append(ownership.fd)
                owner_ready.set()
                assert release_body.wait(5)
        except BaseException as exc:
            owner_errors.append(exc)

    owner = threading.Thread(target=own_then_release, daemon=True)
    owner.start()
    assert owner_ready.wait(5)
    child_read, child_write = os.pipe()
    release_body.set()
    assert transition_entered.wait(5)
    timer = threading.Timer(0.2, continue_release.set)
    timer.start()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - parent verifies report
        try:
            os.close(child_read)
            try:
                os.fstat(owner_fd[0])
            except OSError as exc:
                result = b"closed" if exc.errno == errno.EBADF else b"wrong"
            else:
                result = b"leaked"
            os.write(child_write, result)
            os._exit(0)
        except BaseException:
            os._exit(13)
    elapsed = time.monotonic() - started
    os.close(child_write)
    timer.join(2)
    assert 0.15 <= elapsed < 2.0
    readable, _, _ = select.select([child_read], [], [], 5)
    assert readable
    assert os.read(child_read, 32) == b"closed"
    os.close(child_read)
    assert os.waitstatus_to_exitcode(_wait_child(pid)) == 0
    owner.join(5)
    assert not owner.is_alive()
    assert owner_errors == []
