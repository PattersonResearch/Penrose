"""Small, explicit persistence primitives used by Penrose artifact writers.

Scientific and derived stores migrate here only after their byte, failure, and
concurrency contracts are characterized. JSONL writes use the repository's
``path + ".lock"`` sidecar convention and a trailing newline per physical row.

Locking guarantees are intentionally narrow: on POSIX systems this module uses
``fcntl.flock`` on the sidecar file, plus a process-local lock for threads in the
same process.  The lock is advisory, so every cooperating writer must use it.
Those semantics have been tested on the development POSIX platform only.  Windows
locking, filesystem durability, and cross-platform atomicity are not claimed or
tested here; callers must not infer equivalent guarantees there.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import signal
import stat
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

from .failures import ArtifactWriteFailure, EngineInvariantError

try:  # POSIX-only implementation; keep the wheel importable elsewhere.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX hosts
    fcntl = None  # type: ignore[assignment]


INTEGRITY_STRICT = "integrity_strict"
DERIVED_FAIL_OPEN = "derived_fail_open"
# Lowercase aliases mirror the work-order vocabulary for callers that prefer
# policy names over constants while the uppercase names remain canonical.
integrity_strict = INTEGRITY_STRICT
derived_fail_open = DERIVED_FAIL_OPEN

_MISSING = object()
_UNSUPPORTED_DIRECTORY_FSYNC = frozenset(
    {errno.EINVAL, errno.ENOTSUP, errno.ENOSYS, errno.EBADF}
)
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_ACTIVE_LOCKS: dict[tuple[int, int, str], "_LockOwnership"] = {}
_PENDING_FDS: set[int] = set()
_FORK_GATE = threading.RLock()
_LOCK_STATE = threading.local()
_OPERATION_LOCK_STATE = threading.local()
# Capture the kernel-open boundary once.  Async Python signal handlers are
# deferred around its use, so a successful return cannot be replaced by a
# post-open Python callback before the descriptor is registered pending.
_OS_OPEN = os.open
_SYNCHRONOUS_FATAL_SIGNALS = frozenset(
    candidate
    for name in ("SIGBUS", "SIGFPE", "SIGILL", "SIGSEGV", "SIGSYS", "SIGTRAP")
    if (candidate := getattr(signal, name, None)) is not None
)


def _signals_with_python_handlers() -> set[signal.Signals | int]:
    """Return async signals that can invoke Python code in this process."""
    handled: set[signal.Signals | int] = set()
    for candidate in signal.valid_signals():
        if candidate in _SYNCHRONOUS_FATAL_SIGNALS:
            continue
        try:
            disposition = signal.getsignal(candidate)
        except (OSError, ValueError):
            continue
        if callable(disposition):
            handled.add(candidate)
    return handled


@contextmanager
def _defer_async_signal_handlers() -> Iterator[None]:
    """Prevent a Python signal handler from forking inside fd bookkeeping."""
    if not hasattr(signal, "pthread_sigmask"):
        yield
        return
    blocked = _signals_with_python_handlers()
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


class _LockOwnership:
    """One process/thread's outermost ownership of an artifact sidecar."""

    __slots__ = (
        "pid",
        "thread_id",
        "key",
        "target",
        "lock_path",
        "local_lock",
        "fd",
        "depth",
    )

    def __init__(
        self,
        *,
        pid: int,
        thread_id: int,
        key: str,
        target: Path,
        lock_path: Path,
        local_lock: threading.Lock,
        fd: int,
    ) -> None:
        self.pid = pid
        self.thread_id = thread_id
        self.key = key
        self.target = target
        self.lock_path = lock_path
        self.local_lock = local_lock
        self.fd = fd
        self.depth = 1


def _before_fork() -> None:
    """Keep fork outside every descriptor registration/transition window."""
    _FORK_GATE.acquire()


def _after_fork_parent() -> None:
    _FORK_GATE.release()


def _after_fork_child() -> None:
    """Discard inherited lock state without unlocking the parent's flock."""
    global _THREAD_LOCKS, _THREAD_LOCKS_GUARD
    global _ACTIVE_LOCKS, _PENDING_FDS
    global _FORK_GATE, _LOCK_STATE, _OPERATION_LOCK_STATE

    # Closing a fork-inherited descriptor in the child drops only the child's
    # reference to the shared open-file description.  Deliberately do not call
    # LOCK_UN: that could release the parent's still-live flock.
    inherited_fds = set(_PENDING_FDS)
    inherited_fds.update(ownership.fd for ownership in _ACTIVE_LOCKS.values())
    for fd in inherited_fds:
        try:
            os.close(fd)
        except OSError:
            pass
    # Inherited threading locks may reflect threads that do not exist in the
    # child.  Replacing, rather than acquiring, their guards is mandatory.
    _THREAD_LOCKS = {}
    _THREAD_LOCKS_GUARD = threading.Lock()
    _ACTIVE_LOCKS = {}
    _PENDING_FDS = set()
    _FORK_GATE = threading.RLock()
    _LOCK_STATE = threading.local()
    _OPERATION_LOCK_STATE = threading.local()


if hasattr(os, "register_at_fork"):  # pragma: no branch - true on supported POSIX
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


class CorruptionReport:
    """Safe information about one skipped or recoverable JSONL row.

    The report deliberately contains no raw row bytes, since an artifact row may
    contain credentials or source material.  ``path`` and ``row_number`` are
    suitable for private audit logs; they are not intended as UI text.
    """

    __slots__ = ("path", "row_number", "kind", "message", "recoverable")

    def __init__(
        self,
        path: str,
        row_number: int,
        kind: str,
        message: str,
        recoverable: bool,
    ) -> None:
        self.path = path
        self.row_number = row_number
        self.kind = kind
        self.message = message
        self.recoverable = recoverable

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "row_number": self.row_number,
            "kind": self.kind,
            "message": self.message,
            "recoverable": self.recoverable,
        }

    def __repr__(self) -> str:
        return (
            "CorruptionReport("
            f"path={self.path!r}, row_number={self.row_number!r}, "
            f"kind={self.kind!r}, message={self.message!r}, "
            f"recoverable={self.recoverable!r})"
        )


def _canonicalize(value: Any) -> Any:
    """Normalize common non-JSON values without making ordering nondeterministic."""
    if is_dataclass(value) and not isinstance(value, type):
        return _canonicalize(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_canonicalize(item) for item in value]
        return sorted(normalized, key=lambda item: repr(item))
    if isinstance(value, (Path, datetime, date)):
        return str(value)
    # Keep this dependency-free while handling scalar objects such as numpy
    # values if a caller passes them.  json.dumps still enforces finite floats.
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _canonicalize(item())
        except Exception:  # noqa: BLE001 - fall through to JSON's default hook
            pass
    return value


def stable_dumps(obj: Any) -> str:
    """Return deterministic compact JSON matching Penrose canonical artifacts.

    Keys are sorted, separators are compact, strings are encoded using the
    standard JSON/UTF-8 representation used by existing decisions and receipts,
    and non-finite floats raise instead of silently emitting non-standard JSON.
    Unsupported values retain the existing ``default=str`` convention.
    """
    return json.dumps(
        _canonicalize(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    )


def _policy_name(policy: str) -> str:
    value = getattr(policy, "value", policy)
    if value not in {INTEGRITY_STRICT, DERIVED_FAIL_OPEN}:
        raise ValueError(f"unknown JSONL read policy: {value!r}")
    return str(value)


def _corruption(
    path: Path,
    row_number: int,
    kind: str,
    exc: BaseException,
    *,
    recoverable: bool,
) -> CorruptionReport:
    # JSONDecodeError text contains only a parser position/message, never the row.
    return CorruptionReport(
        str(path), row_number, kind, f"{type(exc).__name__}: {exc}", recoverable
    )


def read_jsonl(
    path: str | Path,
    *,
    policy: str = INTEGRITY_STRICT,
) -> tuple[list[Any], list[CorruptionReport]]:
    """Read JSONL as ``(rows, reports)`` under an explicit corruption policy.

    A missing file is represented by ``([], [])``.  A malformed final line with
    no trailing newline is a recoverable torn tail under both policies: prior
    rows are returned and a ``torn_tail`` report is emitted.  A malformed line
    that is newline-terminated is a corrupt middle row.  Strict reads raise
    ``EngineInvariantError`` for that case, retaining path and physical row only
    in the failure's private ``audit_detail``.  Fail-open reads skip it and
    return the remaining rows plus its report.  No policy rewrites the file.
    """
    policy_name = _policy_name(policy)
    target = Path(path)
    if not target.exists():
        return [], []

    try:
        data = target.read_bytes()
    except OSError as exc:
        raise EngineInvariantError(
            "Unable to read a JSONL artifact",
            audit_detail={"path": str(target), "operation": "read_jsonl", "error": repr(exc)},
            cause=exc,
        ) from exc

    rows: list[Any] = []
    reports: list[CorruptionReport] = []
    for row_number, raw_line in enumerate(data.splitlines(keepends=True), start=1):
        terminated = raw_line.endswith(b"\n")
        body = raw_line[:-1] if terminated else raw_line
        if body.endswith(b"\r"):
            body = body[:-1]
        if not body.strip():
            continue
        try:
            text = body.decode("utf-8")
            rows.append(json.loads(text))
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            kind = "corrupt_middle" if terminated else "torn_tail"
            report = _corruption(
                target,
                row_number,
                kind,
                exc,
                recoverable=not terminated,
            )
            if kind == "corrupt_middle" and policy_name == INTEGRITY_STRICT:
                raise EngineInvariantError(
                    "A JSONL artifact contains a corrupt row",
                    audit_detail={
                        "path": str(target),
                        "row_number": row_number,
                        "kind": kind,
                        "error": report.message,
                    },
                    cause=exc,
                ) from exc
            reports.append(report)
    return rows, reports


def _thread_lock(key: str) -> threading.Lock:
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


def _canonical_artifact_path(path: str | Path) -> Path:
    """Resolve parent aliases while preserving the final artifact component."""
    try:
        lexical = Path(os.path.abspath(os.fspath(path)))
        return lexical.parent.resolve(strict=False) / lexical.name
    except (OSError, RuntimeError) as exc:
        raise ArtifactWriteFailure(
            "Unable to resolve an artifact path safely",
            audit_detail={
                "path": os.fspath(path),
                "operation": "lock_canonicalization",
                "error": repr(exc),
            },
            cause=exc,
        ) from exc


def _reject_symlink(path: Path, *, role: str, target: Path) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ArtifactWriteFailure(
            "Unable to validate an artifact lock endpoint",
            audit_detail={
                "path": str(target),
                "endpoint": str(path),
                "role": role,
                "operation": "lock_validation",
                "error": repr(exc),
            },
            cause=exc,
        ) from exc
    if stat.S_ISLNK(metadata.st_mode):
        raise ArtifactWriteFailure(
            "Artifact and lock sidecars must not be symbolic links",
            audit_detail={
                "path": str(target),
                "endpoint": str(path),
                "role": role,
                "operation": "lock_validation",
            },
        )


def _validate_lock_endpoints(target: Path, lock_path: Path) -> None:
    _reject_symlink(target, role="artifact", target=target)
    _reject_symlink(lock_path, role="sidecar", target=target)


def _current_ownership() -> _LockOwnership | None:
    ownership = getattr(_LOCK_STATE, "ownership", None)
    if ownership is None:
        return None
    pid = os.getpid()
    thread_id = threading.get_ident()
    if ownership.pid == pid and ownership.thread_id == thread_id:
        return ownership

    # This is a defensive fallback for hosts where a fork callback did not run.
    # Never issue LOCK_UN for a descriptor inherited from a different PID.
    if ownership.pid != pid:
        try:
            os.close(ownership.fd)
        except OSError:
            pass
        _ACTIVE_LOCKS.pop(
            (ownership.pid, ownership.thread_id, ownership.key), None
        )
    try:
        del _LOCK_STATE.ownership
    except AttributeError:
        pass
    return None


def _current_operation_ownership() -> _LockOwnership | None:
    ownership = getattr(_OPERATION_LOCK_STATE, "ownership", None)
    if ownership is None:
        return None
    pid = os.getpid()
    thread_id = threading.get_ident()
    if ownership.pid == pid and ownership.thread_id == thread_id:
        return ownership
    if ownership.pid != pid:
        try:
            os.close(ownership.fd)
        except OSError:
            pass
        _ACTIVE_LOCKS.pop(
            (ownership.pid, ownership.thread_id, ownership.key), None
        )
    try:
        del _OPERATION_LOCK_STATE.ownership
    except AttributeError:
        pass
    return None


def _validate_open_endpoint(
    fd: int, endpoint: Path, *, role: str, target: Path
) -> None:
    descriptor_metadata = os.fstat(fd)
    endpoint_metadata = endpoint.lstat()
    if not stat.S_ISREG(descriptor_metadata.st_mode):
        raise OSError(errno.EINVAL, f"{role} endpoint is not a regular file")
    if stat.S_ISLNK(endpoint_metadata.st_mode):
        raise OSError(errno.ELOOP, f"{role} endpoint is a symbolic link")
    if not stat.S_ISREG(endpoint_metadata.st_mode):
        raise OSError(errno.EINVAL, f"{role} path is not a regular file")
    if (
        descriptor_metadata.st_dev,
        descriptor_metadata.st_ino,
    ) != (endpoint_metadata.st_dev, endpoint_metadata.st_ino):
        raise OSError(errno.ESTALE, f"{role} endpoint changed during acquisition")


def _open_sidecar(target: Path, lock_path: Path) -> int:
    flags = os.O_RDWR | os.O_CREAT
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = _OS_OPEN(str(lock_path), flags, 0o600)
    _PENDING_FDS.add(fd)
    return fd


def _after_reentrant_depth_increment() -> None:
    """Fault-injection checkpoint for the depth-restoration invariant."""


def _after_local_lock_acquired() -> None:
    """Fault-injection checkpoint for lexical local-lock ownership."""


def _after_sidecar_pending() -> None:
    """Fault-injection checkpoint inside the open -> pending transition."""


def _before_release_close() -> None:
    """Fault-injection checkpoint inside the active -> close transition."""


def _release_outer_lock(
    *,
    ownership: _LockOwnership | None,
    fd: int | None,
    flock_held: bool,
    pid: int,
    thread_id: int,
    key: str,
    lock_state: threading.local,
) -> BaseException | None:
    """Release every outer-lock resource and return, rather than raise, failure."""
    first_error: BaseException | None = None
    cleanup_completed = False

    # An interrupt while waiting for the fork gate is remembered but cannot be
    # allowed to abandon an owned flock.  Once inside the lexical gate, all
    # individual cleanup operations are best-effort and the transition is
    # marked complete before the gate is released.
    while not cleanup_completed:
        try:
            with _FORK_GATE:
                with _defer_async_signal_handlers():
                    # Keep the descriptor visible to the child callback through
                    # the active -> release transition and successful close.
                    if fd is not None:
                        _PENDING_FDS.add(fd)
                    if ownership is not None:
                        if getattr(lock_state, "ownership", None) is ownership:
                            try:
                                del lock_state.ownership
                            except BaseException as exc:
                                if first_error is None:
                                    first_error = exc
                        _ACTIVE_LOCKS.pop((pid, thread_id, key), None)

                    _before_release_close()
                    if flock_held and fd is not None:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc
                    if fd is not None:
                        before_close: os.stat_result | None = None
                        try:
                            before_close = os.fstat(fd)
                        except OSError:
                            pass
                        try:
                            os.close(fd)
                        except BaseException as exc:
                            if first_error is None:
                                first_error = exc
                            # POSIX close errors are ambiguous across hosts: the
                            # numeric descriptor may already be gone.  Never
                            # retain a closed/reused number as artifact state.
                            try:
                                after_close = os.fstat(fd)
                            except OSError as probe:
                                if probe.errno == errno.EBADF:
                                    _PENDING_FDS.discard(fd)
                            else:
                                if before_close is not None and (
                                    before_close.st_dev,
                                    before_close.st_ino,
                                ) != (after_close.st_dev, after_close.st_ino):
                                    _PENDING_FDS.discard(fd)
                        else:
                            _PENDING_FDS.discard(fd)
                    cleanup_completed = True
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    return first_error


def _raise_lock_failure(
    exc: BaseException, *, target: Path, lock_path: Path, operation: str
) -> None:
    if isinstance(exc, (ArtifactWriteFailure, EngineInvariantError)):
        raise exc
    if isinstance(exc, OSError):
        domain = "operation" if operation.startswith("operation_lock") else "artifact"
        action = "release" if operation.endswith("release") else "acquire"
        message = f"Unable to {action} an {domain} lock"
        raise ArtifactWriteFailure(
            message,
            audit_detail={
                "path": str(target),
                "lock_path": str(lock_path),
                "operation": operation,
                "error": repr(exc),
            },
            cause=exc,
        ) from exc
    raise exc


@contextmanager
def artifact_lock(path: str | Path) -> Iterator[None]:
    """Synchronously hold the persistent advisory sidecar lock for ``path``.

    Reentry is capability-free: only the same PID and thread may reenter the
    same canonical artifact, and nesting a different artifact is rejected to
    avoid lock-order deadlocks.  The context yields ``None``.  It never exposes
    a token or accepts a caller assertion that a lock is already held.
    """
    if os.name != "posix" or fcntl is None:
        raise ArtifactWriteFailure(
            "POSIX advisory locking is required for this storage primitive",
            audit_detail={"path": str(path), "operation": "lock", "platform": os.name},
        )
    target = _canonical_artifact_path(path)
    key = str(target)
    lock_path = Path(key + ".lock")
    pid = os.getpid()
    thread_id = threading.get_ident()

    existing = _current_ownership()
    if existing is not None:
        if existing.key != key:
            raise EngineInvariantError(
                "Nested artifact locks must refer to the same canonical artifact",
                audit_detail={
                    "operation": "artifact_lock",
                    "held_path": str(existing.target),
                    "requested_path": str(target),
                },
            )
        prior_depth = existing.depth
        try:
            existing.depth = prior_depth + 1
            _after_reentrant_depth_increment()
            yield None
        finally:
            # A fork can occur while the nested context is live.  Its child
            # must not mutate the parent's inherited ownership object.
            if (
                os.getpid() == pid
                and threading.get_ident() == thread_id
                and _current_ownership() is existing
            ):
                existing.depth = prior_depth
        return

    local_lock = _thread_lock(key)
    fd: int | None = None
    flock_held = False
    ownership: _LockOwnership | None = None

    # Lexical acquisition makes the local lock exception-safe even if an
    # interrupt lands immediately after the built-in acquire succeeds.
    with local_lock:
        _after_local_lock_acquired()
        try:
            # Check before and after directory creation so an already-present
            # link is rejected without artifact writes.
            _validate_lock_endpoints(target, lock_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            _validate_lock_endpoints(target, lock_path)

            # The fork gate protects only descriptor bookkeeping.  The fd is
            # pending before the gate opens again and remains so throughout
            # validation and the potentially blocking flock call.
            with _FORK_GATE:
                with _defer_async_signal_handlers():
                    _validate_lock_endpoints(target, lock_path)
                    fd = _open_sidecar(target, lock_path)
                    _after_sidecar_pending()

            _validate_open_endpoint(
                fd, lock_path, role="sidecar", target=target
            )
            fcntl.flock(fd, fcntl.LOCK_EX)
            flock_held = True
            _validate_open_endpoint(
                fd, lock_path, role="sidecar", target=target
            )
            _validate_lock_endpoints(target, lock_path)

            # Publish active ownership before removing pending visibility, so
            # an at-fork child always sees the descriptor in at least one set.
            with _FORK_GATE:
                with _defer_async_signal_handlers():
                    ownership = _LockOwnership(
                        pid=pid,
                        thread_id=thread_id,
                        key=key,
                        target=target,
                        lock_path=lock_path,
                        local_lock=local_lock,
                        fd=fd,
                    )
                    _LOCK_STATE.ownership = ownership
                    _ACTIVE_LOCKS[(pid, thread_id, key)] = ownership
                    _PENDING_FDS.discard(fd)
        except BaseException as exc:
            _release_outer_lock(
                ownership=ownership,
                fd=fd,
                flock_held=flock_held,
                pid=pid,
                thread_id=thread_id,
                key=key,
                lock_state=_LOCK_STATE,
            )
            _raise_lock_failure(
                exc, target=target, lock_path=lock_path, operation="lock_acquire"
            )

        try:
            yield None
        except BaseException:
            # Cleanup failures must never replace active control flow or a body
            # exception, including an OSError raised by the caller.
            if os.getpid() == pid and threading.get_ident() == thread_id:
                _release_outer_lock(
                    ownership=ownership,
                    fd=fd,
                    flock_held=flock_held,
                    pid=pid,
                    thread_id=thread_id,
                    key=key,
                    lock_state=_LOCK_STATE,
                )
            raise
        else:
            if os.getpid() != pid or threading.get_ident() != thread_id:
                return
            invariant_error: EngineInvariantError | None = None
            if ownership.depth != 1:
                invariant_error = EngineInvariantError(
                    "An artifact lock context exited with unbalanced reentry depth",
                    audit_detail={
                        "operation": "artifact_lock_release",
                        "path": str(target),
                        "depth": ownership.depth,
                    },
                )
            release_error = _release_outer_lock(
                ownership=ownership,
                fd=fd,
                flock_held=flock_held,
                pid=pid,
                thread_id=thread_id,
                key=key,
                lock_state=_LOCK_STATE,
            )
            if invariant_error is not None:
                raise invariant_error
            if release_error is not None:
                _raise_lock_failure(
                    release_error,
                    target=target,
                    lock_path=lock_path,
                    operation="lock_release",
                )


@contextmanager
def operation_lock(path: str | Path) -> Iterator[None]:
    """Hold a non-reentrant outer operation lock across multiple artifacts.

    This domain is intentionally separate from ``artifact_lock``. One operation
    may write any number of ordinary artifacts through ``locked_append`` or
    ``atomic_replace`` while it remains held. Operation locks cannot nest or
    reenter, and acquiring one from inside an artifact lock fails immediately.
    """
    if os.name != "posix" or fcntl is None:
        raise ArtifactWriteFailure(
            "POSIX advisory locking is required for this storage primitive",
            audit_detail={"path": str(path), "operation": "operation_lock", "platform": os.name},
        )
    target = _canonical_artifact_path(path)
    canonical = str(target)
    key = f"operation:{canonical}"
    lock_path = Path(canonical + ".operation.lock")
    pid = os.getpid()
    thread_id = threading.get_ident()

    if _current_operation_ownership() is not None:
        raise EngineInvariantError(
            "Operation locks cannot reenter or nest",
            audit_detail={"operation": "operation_lock", "requested_path": canonical},
        )
    if _current_ownership() is not None:
        raise EngineInvariantError(
            "Operation locks must be acquired before artifact locks",
            audit_detail={"operation": "operation_lock", "requested_path": canonical},
        )

    local_lock = _thread_lock(key)
    fd: int | None = None
    flock_held = False
    ownership: _LockOwnership | None = None
    with local_lock:
        _after_local_lock_acquired()
        try:
            _validate_lock_endpoints(target, lock_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            _validate_lock_endpoints(target, lock_path)
            with _FORK_GATE:
                with _defer_async_signal_handlers():
                    _validate_lock_endpoints(target, lock_path)
                    fd = _open_sidecar(target, lock_path)
                    _after_sidecar_pending()

            _validate_open_endpoint(
                fd, lock_path, role="operation sidecar", target=target
            )
            fcntl.flock(fd, fcntl.LOCK_EX)
            flock_held = True
            _validate_open_endpoint(
                fd, lock_path, role="operation sidecar", target=target
            )
            _validate_lock_endpoints(target, lock_path)

            with _FORK_GATE:
                with _defer_async_signal_handlers():
                    ownership = _LockOwnership(
                        pid=pid,
                        thread_id=thread_id,
                        key=key,
                        target=target,
                        lock_path=lock_path,
                        local_lock=local_lock,
                        fd=fd,
                    )
                    _OPERATION_LOCK_STATE.ownership = ownership
                    _ACTIVE_LOCKS[(pid, thread_id, key)] = ownership
                    _PENDING_FDS.discard(fd)
        except BaseException as exc:
            _release_outer_lock(
                ownership=ownership,
                fd=fd,
                flock_held=flock_held,
                pid=pid,
                thread_id=thread_id,
                key=key,
                lock_state=_OPERATION_LOCK_STATE,
            )
            _raise_lock_failure(
                exc,
                target=target,
                lock_path=lock_path,
                operation="operation_lock_acquire",
            )

        try:
            yield None
        except BaseException:
            if os.getpid() == pid and threading.get_ident() == thread_id:
                _release_outer_lock(
                    ownership=ownership,
                    fd=fd,
                    flock_held=flock_held,
                    pid=pid,
                    thread_id=thread_id,
                    key=key,
                    lock_state=_OPERATION_LOCK_STATE,
                )
            raise
        else:
            if os.getpid() != pid or threading.get_ident() != thread_id:
                return
            release_error = _release_outer_lock(
                ownership=ownership,
                fd=fd,
                flock_held=flock_held,
                pid=pid,
                thread_id=thread_id,
                key=key,
                lock_state=_OPERATION_LOCK_STATE,
            )
            if release_error is not None:
                _raise_lock_failure(
                    release_error,
                    target=target,
                    lock_path=lock_path,
                    operation="operation_lock_release",
                )


@contextmanager
def _advisory_lock(path: Path) -> Iterator[None]:
    """Private compatibility spelling for the public artifact lock."""
    with artifact_lock(path):
        yield None


def _directory_fsync(directory: Path) -> None:
    """Durably flush a directory when the host filesystem exposes that operation."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(directory), flags)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIRECTORY_FSYNC:
            return
        raise
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED_DIRECTORY_FSYNC:
                raise
    finally:
        os.close(fd)


def _temporary_patterns(path: Path) -> tuple[str, ...]:
    # Both forms cover the conventions used by existing Penrose helpers while
    # keeping cleanup scoped to this target basename.
    return (
        f".{path.name}.*.tmp",
        f"{path.name}.*.tmp",
        f".{path.name}.tmp",
        f"{path.name}.tmp",
        f".{path.name}.*.penrose-storage-tmp.lock",
    )


def _cleanup_orphaned_temps(path: Path) -> list[Path]:
    removed: list[Path] = []
    if not path.parent.exists():
        return removed
    candidates: set[Path] = set()
    for pattern in _temporary_patterns(path):
        candidates.update(path.parent.glob(pattern))
    for candidate in sorted(candidates, key=lambda item: item.name):
        if candidate.is_file() and not candidate.is_symlink():
            candidate.unlink()
            removed.append(candidate)
    return removed


def cleanup_orphaned_temps(path: str | Path) -> list[Path]:
    """Remove only known sibling temp artifacts for ``path`` under its lock."""
    target = _canonical_artifact_path(path)
    if not target.parent.exists():
        return []
    with _advisory_lock(target):
        return _cleanup_orphaned_temps(target)


def _write_failure(operation: str, path: Path, exc: BaseException) -> ArtifactWriteFailure:
    return ArtifactWriteFailure(
        "A storage operation failed",
        audit_detail={"path": str(path), "operation": operation, "error": repr(exc)},
        cause=exc,
    )


def locked_append(
    path: str | Path,
    row: Any = _MISSING,
    *,
    rows: Any = _MISSING,
    serialized: bytes | bytearray | memoryview | str = _MISSING,
    require_clean_jsonl_tail: bool = False,
) -> None:
    """Append one row or a batch of JSONL rows under the sidecar advisory lock.

    The serialized payload is written as complete newline-delimited bytes while
    the lock is held, then the artifact is flushed and fsynced.  A crash during a
    write can leave only a final partial line; ``read_jsonl`` explicitly reports
    and recovers that tail.  Existing bytes are never rewritten by this helper.

    ``serialized`` is explicit support for behavior-preserving migrations: a
    caller with an established JSON representation can retain its key order,
    separators, escaping, numeric representation, and trailing newline while
    moving only the locking/write operation behind this shared primitive.

    ``require_clean_jsonl_tail`` is an explicit integrity mode for scientific
    ledgers.  Before writing, it requires the existing artifact to be empty,
    newline-terminated, or to end in one complete JSON value.  A complete
    non-newline tail is preserved byte-for-byte and separated from the new
    payload with one newline.  An invalid/torn tail fails without changing any
    existing artifact bytes.  The default deliberately retains the historical
    append behavior for callers that have not opted into this stronger contract.
    """
    if serialized is not _MISSING:
        if row is not _MISSING or rows is not _MISSING:
            raise TypeError("pass serialized payload or row/rows, not both")
        payload = _coerce_bytes(serialized)
    else:
        if row is not _MISSING and rows is not _MISSING:
            raise TypeError("pass either row or rows, not both")
        value = row if row is not _MISSING else rows
        if value is _MISSING:
            raise TypeError("locked_append requires row, rows, or serialized")
        if isinstance(value, (Mapping, str, bytes, bytearray)) or value is None:
            values = [value]
        else:
            try:
                values = list(value)
            except TypeError:
                values = [value]
        payload = b"".join((stable_dumps(item) + "\n").encode("utf-8") for item in values)
    if require_clean_jsonl_tail and (not payload or not payload.endswith(b"\n")):
        raise ValueError(
            "require_clean_jsonl_tail requires a non-empty newline-terminated payload"
        )
    target = _canonical_artifact_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _advisory_lock(target):
            _reject_symlink(target, role="artifact", target=target)
            mode = "a+b" if require_clean_jsonl_tail else "ab"
            with target.open(mode) as artifact:
                _validate_open_endpoint(
                    artifact.fileno(), target, role="artifact", target=target
                )
                delimiter = (
                    _clean_jsonl_tail_delimiter(artifact)
                    if require_clean_jsonl_tail
                    else b""
                )
                artifact.write(delimiter + payload)
                artifact.flush()
                os.fsync(artifact.fileno())
            _directory_fsync(target.parent)
    except ArtifactWriteFailure:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise _write_failure("locked_append", target, exc) from exc


def _clean_jsonl_tail_delimiter(artifact: Any) -> bytes:
    """Validate only the final physical row and return its required delimiter.

    The stream is opened in append/update mode, so writes remain kernel-forced
    to EOF.  Validation happens before the first write and scans backwards only
    as far as the final newline.  Prior rows are intentionally not reinterpreted:
    this boundary prevents a clean tail from being fused with a new record while
    leaving whole-file corruption reporting to ``read_jsonl``.
    """
    artifact.seek(0, os.SEEK_END)
    position = artifact.tell()
    if position == 0:
        return b""

    artifact.seek(position - 1)
    if artifact.read(1) == b"\n":
        return b""

    suffix_chunks: list[bytes] = []
    chunk_size = 64 * 1024
    while position:
        start = max(0, position - chunk_size)
        artifact.seek(start)
        chunk = artifact.read(position - start)
        newline = chunk.rfind(b"\n")
        if newline >= 0:
            tail = b"".join(
                [chunk[newline + 1 :], *reversed(suffix_chunks)]
            )
            break
        suffix_chunks.append(chunk)
        position = start
    if position == 0:
        tail = b"".join(reversed(suffix_chunks))

    try:
        text = tail.decode("utf-8")
        # Match the legacy writer/reader dialect: json.dumps permits NaN and
        # Infinity by default, and json.loads accepts those same constants.
        json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        # Do not include tail bytes or decoded source material in the public or
        # audit-facing error.  The caller gets a typed failure from locked_append.
        raise ValueError("existing JSONL artifact has an invalid final row") from exc
    return b"\n"


def _coerce_bytes(data: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError("atomic_replace data must be str or bytes-like")


def atomic_replace(path: str | Path, data: bytes | bytearray | memoryview | str) -> None:
    """Durably replace ``path`` using a fsynced sibling temp and ``os.replace``.

    The old file remains untouched if temp creation, writing, or pre-rename fsync
    fails.  Orphaned sibling temps from an interrupted prior operation are
    removed while holding the same lock.  After ``os.replace`` succeeds the new
    bytes are the live version even if a later directory-fsync operation reports
    an error; callers receive a typed write failure in that unusual case.
    """
    target = _canonical_artifact_path(path)
    payload = _coerce_bytes(data)
    temporary: str | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _advisory_lock(target):
            _cleanup_orphaned_temps(target)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
            )
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                _reject_symlink(target, role="artifact", target=target)
                os.replace(temporary, target)
                temporary = None
                _directory_fsync(target.parent)
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
    except ArtifactWriteFailure:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise _write_failure("atomic_replace", target, exc) from exc


def immutable_create(
    path: str | Path, data: bytes | bytearray | memoryview | str
) -> bool:
    """Durably publish a create-once artifact without exposing partial bytes.

    The payload is written and fsynced through a sibling temporary file, then
    linked into the final pathname with no replacement semantics.  An existing
    artifact is accepted only when its exact bytes match, making retries
    idempotent.  Different existing bytes fail closed.  ``True`` means this call
    published the final name; ``False`` means the exact artifact already existed.

    A failure before publication leaves no final artifact.  Once the link is
    created, the final bytes are live even if the following directory fsync
    reports a commit-uncertain failure to the caller.
    """
    target = _canonical_artifact_path(path)
    payload = _coerce_bytes(data)
    temporary: str | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _advisory_lock(target):
            _reject_symlink(target, role="artifact", target=target)
            if target.exists():
                if target.read_bytes() == payload:
                    # This may be a retry after publication succeeded but the
                    # directory fsync reported failure. Repeating the fsync is
                    # what resolves that commit-uncertain state durably.
                    _directory_fsync(target.parent)
                    _cleanup_orphaned_temps(target)
                    return False
                raise EngineInvariantError(
                    "An immutable artifact already exists with different bytes",
                    audit_detail={
                        "path": str(target),
                        "operation": "immutable_create",
                    },
                )

            _cleanup_orphaned_temps(target)

            fd, temporary = tempfile.mkstemp(
                prefix=f".{target.name}.",
                suffix=".penrose-storage-tmp.lock",
                dir=str(target.parent),
            )
            body_failed = False
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                _reject_symlink(target, role="artifact", target=target)
                try:
                    os.link(temporary, target, follow_symlinks=False)
                except FileExistsError:
                    _reject_symlink(target, role="artifact", target=target)
                    if target.read_bytes() == payload:
                        _directory_fsync(target.parent)
                        return False
                    raise EngineInvariantError(
                        "An immutable artifact already exists with different bytes",
                        audit_detail={
                            "path": str(target),
                            "operation": "immutable_create",
                        },
                    )
                _directory_fsync(target.parent)
                return True
            except BaseException:
                body_failed = True
                raise
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
                    except BaseException:
                        # Never replace a mismatch, publication failure, or
                        # commit-uncertain durability error with cleanup noise.
                        # If the body succeeded, cleanup failure remains the
                        # operation's primary failure and is wrapped below.
                        if not body_failed:
                            raise
    except (ArtifactWriteFailure, EngineInvariantError):
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise _write_failure("immutable_create", target, exc) from exc


def _safe_artifact_basename(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or os.path.basename(name) != name
        or "/" in name
        or (os.altsep is not None and os.altsep in name)
        or "\x00" in name
    ):
        raise ValueError("artifact name must be one safe basename")
    return name


def _fsync_directory_descriptor(parent_fd: int) -> None:
    try:
        os.fsync(parent_fd)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED_DIRECTORY_FSYNC:
            raise


def _read_exact_at(parent_fd: int, name: str, payload: bytes) -> bool:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        before = os.fstat(fd)
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(before.st_mode)
            or not stat.S_ISREG(named.st_mode)
            or (before.st_dev, before.st_ino) != (named.st_dev, named.st_ino)
        ):
            raise OSError(errno.EINVAL, "immutable artifact is not one regular file")
        chunks: list[bytes] = []
        remaining = len(payload) + 1
        while remaining:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(fd)
        named_after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
        )
        if identity(before) != identity(after) or identity(before) != identity(named_after):
            raise OSError(errno.ESTALE, "immutable artifact changed during reconciliation")
        return b"".join(chunks) == payload and before.st_size == len(payload)
    finally:
        os.close(fd)


def _cleanup_immutable_temps_at(parent_fd: int, basename: str) -> int:
    """Remove bounded, exact dead-owner temps for ``basename`` only."""
    pattern = re.compile(
        rf"^\.{re.escape(basename)}\.(?P<pid>[1-9][0-9]*)-"
        r"[0-9a-f]{32}\.penrose-storage-tmp\.lock$"
    )
    removed = 0
    with os.scandir(parent_fd) as entries:
        for count, entry in enumerate(entries, start=1):
            if count > 10_000:
                raise OSError(errno.E2BIG, "immutable artifact directory is too large")
            match = pattern.fullmatch(entry.name)
            if match is None:
                continue
            owner = int(match.group("pid"))
            try:
                os.kill(owner, 0)
            except ProcessLookupError:
                pass
            except (PermissionError, OSError):
                continue
            else:
                continue
            metadata = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(metadata.st_mode):
                raise OSError(
                    errno.EINVAL,
                    "immutable artifact temporary endpoint is not a regular file",
                )
            os.unlink(entry.name, dir_fd=parent_fd)
            removed += 1
    if removed:
        _fsync_directory_descriptor(parent_fd)
    return removed


def immutable_create_at(
    parent_fd: int,
    name: str,
    data: bytes | bytearray | memoryview | str,
    *,
    audit_path: str | Path | None = None,
) -> bool:
    """Publish a create-once basename relative to one held directory descriptor.

    No pathname component is resolved after the caller establishes ``parent_fd``.
    The temporary file, no-replace link, exact retry read, parent-directory fsync,
    and cleanup are all descriptor-relative.  The caller owns concurrency for the
    surrounding operation; publication itself remains linearizable through the
    kernel's no-replace hard-link boundary.
    """
    display = Path(audit_path) if audit_path is not None else Path(f"<fd:{parent_fd}>") / str(name)
    temporary: str | None = None
    temp_fd = -1
    body_failed = False
    try:
        basename = _safe_artifact_basename(name)
        payload = _coerce_bytes(data)
        parent = os.fstat(parent_fd)
        if not stat.S_ISDIR(parent.st_mode):
            raise OSError(errno.ENOTDIR, "immutable artifact parent is not a directory")

        _cleanup_immutable_temps_at(parent_fd, basename)
        try:
            exact = _read_exact_at(parent_fd, basename, payload)
        except FileNotFoundError:
            exact = None
        if exact is True:
            _fsync_directory_descriptor(parent_fd)
            return False
        if exact is False:
            raise EngineInvariantError(
                "An immutable artifact already exists with different bytes",
                audit_detail={"path": str(display), "operation": "immutable_create_at"},
            )

        temporary = (
            f".{basename}.{os.getpid()}-{uuid.uuid4().hex}"
            ".penrose-storage-tmp.lock"
        )
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        temp_fd = os.open(temporary, flags, 0o600, dir_fd=parent_fd)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            count = os.write(temp_fd, view[written:])
            if count <= 0:
                raise OSError(errno.EIO, "immutable artifact write made no progress")
            written += count
        os.fsync(temp_fd)
        closing_fd = temp_fd
        temp_fd = -1
        os.close(closing_fd)
        try:
            os.link(
                temporary,
                basename,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            if not _read_exact_at(parent_fd, basename, payload):
                raise EngineInvariantError(
                    "An immutable artifact already exists with different bytes",
                    audit_detail={
                        "path": str(display),
                        "operation": "immutable_create_at",
                    },
                )
            os.unlink(temporary, dir_fd=parent_fd)
            temporary = None
            _fsync_directory_descriptor(parent_fd)
            return False
        os.unlink(temporary, dir_fd=parent_fd)
        temporary = None
        _fsync_directory_descriptor(parent_fd)
        return True
    except (ArtifactWriteFailure, EngineInvariantError):
        body_failed = True
        raise
    except (OSError, ValueError, TypeError) as exc:
        body_failed = True
        raise _write_failure("immutable_create_at", display, exc) from exc
    except BaseException:
        body_failed = True
        raise
    finally:
        cleanup_error: BaseException | None = None
        if temp_fd >= 0:
            try:
                os.close(temp_fd)
            except BaseException as exc:
                cleanup_error = exc
        if temporary is not None:
            try:
                os.unlink(temporary, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        if cleanup_error is not None and not body_failed:
            if isinstance(cleanup_error, OSError):
                raise _write_failure("immutable_create_at", display, cleanup_error) from cleanup_error
            raise cleanup_error


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a file's exact bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: str | Path) -> str:
    """Return a deterministic ``tree-sha256:`` digest without following links."""
    root = Path(path)
    digest = hashlib.sha256()

    def visit(current: Path, relative: str = "") -> None:
        for child in sorted(current.iterdir(), key=lambda item: item.name):
            if child.name.endswith(".lock"):
                continue
            child_relative = f"{relative}/{child.name}" if relative else child.name
            if child.is_symlink():
                record = f"L {child_relative}"
                child_digest = hashlib.sha256(os.readlink(child).encode("utf-8")).hexdigest()
            elif child.is_dir():
                record = f"D {child_relative}"
                child_digest = ""
                digest.update((record + " " + child_digest + "\n").encode("utf-8"))
                visit(child, child_relative)
                continue
            elif child.is_file():
                child_digest = file_sha256(child)
                record = f"F {child_relative} {child.stat().st_size}"
            else:
                record = f"U {child_relative}"
                child_digest = "unsupported"
            digest.update((record + " " + child_digest + "\n").encode("utf-8"))

    if root.is_dir():
        visit(root)
    elif root.is_file():
        digest.update(f"F {root.name} {root.stat().st_size} ".encode("utf-8"))
        digest.update(file_sha256(root).encode("ascii"))
        digest.update(b"\n")
    else:
        raise FileNotFoundError(root)
    return f"tree-sha256:{digest.hexdigest()}"


def tree_hash(path: str | Path) -> str:
    """Compatibility spelling for :func:`tree_sha256`."""
    return tree_sha256(path)


__all__ = [
    "INTEGRITY_STRICT",
    "DERIVED_FAIL_OPEN",
    "integrity_strict",
    "derived_fail_open",
    "CorruptionReport",
    "read_jsonl",
    "artifact_lock",
    "operation_lock",
    "locked_append",
    "atomic_replace",
    "immutable_create",
    "immutable_create_at",
    "stable_dumps",
    "file_sha256",
    "tree_sha256",
    "tree_hash",
    "cleanup_orphaned_temps",
]
