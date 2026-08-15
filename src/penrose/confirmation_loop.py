"""Thin, resumable orchestration for discovery and opt-in confirmation runs.

This module deliberately owns no confirmation logic.  Discovery is delegated to
``run_synthesis``; confirmation crosses a fresh-interpreter boundary carrying
only a run id; graduation receives only that same run id.  Confirmation output
is terminal/reporting state and is never an input to a later synthesis call.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from . import candidate_pool, config, storage
from .data_access import reserve_manifest_hash
from .dream import _validate_run_id

try:  # Penrose's durable storage contract is POSIX-only too.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms fail gracefully below
    fcntl = None  # type: ignore[assignment]


SCHEMA_VERSION = 1
DISCOVERY_ONLY_MESSAGE = "confirmation skipped by policy (discovery-only)"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")


def _new_loop_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"loop-{stamp}-{uuid.uuid4().hex[:8]}"


def _iteration_run_id(loop_id: str, iteration: int) -> str:
    suffix = f"-i{iteration:03d}"
    if len(loop_id) + len(suffix) <= 96:
        return _validate_run_id(loop_id + suffix)
    digest = hashlib.sha256(loop_id.encode("utf-8")).hexdigest()[:10]
    return _validate_run_id(f"{loop_id[:78]}-{digest}{suffix}")


def _loops_root() -> Path:
    return config.SYNTHESIS_ARCHIVES.parent / "confirmation_loops"


@contextmanager
def _loop_lock(path: Path):
    if os.name != "posix" or fcntl is None:
        raise RuntimeError("the confirmation loop requires POSIX advisory locking")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the operation-wide driver lock distinct from storage.locked_append's
    # per-artifact ``.lock`` sidecar; the latter is acquired for each event.
    lock_path = Path(str(path) + ".driver.lock")
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _load_events(path: Path, loop_id: str) -> list[dict]:
    rows, reports = storage.read_jsonl(path)
    if reports:
        raise ValueError("confirmation loop manifest has a torn final event")
    events: list[dict] = []
    previous = None
    for sequence, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError("confirmation loop manifest event must be an object")
        supplied_hash = row.get("event_sha256")
        payload = {key: value for key, value in row.items() if key != "event_sha256"}
        expected_hash = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
        if (
            row.get("schema_version") != SCHEMA_VERSION
            or row.get("loop_id") != loop_id
            or row.get("sequence") != sequence
            or row.get("previous_event_sha256") != previous
            or supplied_hash != expected_hash
        ):
            raise ValueError("confirmation loop manifest hash chain is invalid")
        events.append(row)
        previous = supplied_hash
    return events


def _append_event(
    path: Path,
    events: list[dict],
    loop_id: str,
    phase: str,
    status: str,
    *,
    iteration: int | None = None,
    run_id: str | None = None,
    detail: dict | None = None,
) -> dict:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "loop_id": loop_id,
        "sequence": len(events) + 1,
        "previous_event_sha256": (
            events[-1]["event_sha256"] if events else None
        ),
        "phase": phase,
        "status": status,
    }
    if iteration is not None:
        payload["iteration"] = iteration
    if run_id is not None:
        payload["run_id"] = run_id
    if detail:
        payload["detail"] = detail
    event = {
        **payload,
        "event_sha256": hashlib.sha256(_canonical_bytes(payload)).hexdigest(),
    }
    storage.locked_append(path, row=event, require_clean_jsonl_tail=True)
    events.append(event)
    return event


def _last_event(
    events: list[dict],
    *,
    phase: str,
    iteration: int | None = None,
) -> dict | None:
    return next(
        (
            event
            for event in reversed(events)
            if event.get("phase") == phase
            and (iteration is None or event.get("iteration") == iteration)
        ),
        None,
    )


def _confirmation_slots(run_id: str) -> int:
    """Return the immutable batch size without selecting or reordering candidates."""
    path = config.SYNTHESIS_ARCHIVES / run_id / "confirmation_shortlist.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"confirmation shortlist cannot be read for slot accounting: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(value, dict) or value.get("run_id") != run_id:
        raise ValueError("confirmation shortlist identity does not match its run")
    candidates = value.get("candidates")
    if not isinstance(candidates, list) or any(
        not isinstance(candidate, dict) for candidate in candidates
    ):
        raise ValueError("confirmation shortlist candidates must be a list of objects")
    return sum(candidate.get("shortlisted") is True for candidate in candidates)


def _run_confirm_worker(run_id: str) -> dict:
    """Invoke confirmation in a fresh interpreter with only ``run_id`` as data."""
    completed = subprocess.run(
        [sys.executable, "-m", "penrose.cli", "confirm", run_id],
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout.strip()
    try:
        payload = json.loads(output)
    except (json.JSONDecodeError, TypeError):
        payload = {
            "status": "confirm_subprocess_failed",
            "reason": (
                f"confirm subprocess exited {completed.returncode} without one valid JSON result"
            ),
        }
    if not isinstance(payload, dict):
        payload = {
            "status": "confirm_subprocess_failed",
            "reason": "confirm subprocess returned a non-object JSON result",
        }
    return {"returncode": completed.returncode, "payload": payload}


def _project_graduation(run_id: str) -> dict:
    from .confirmation import project_graduation

    return project_graduation(run_id)


def _summary(
    *,
    loop_id: str,
    manifest_path: Path,
    events: list[dict],
    status: str,
    message: str,
    terminal: dict | None = None,
) -> dict:
    registered = _last_event(events, phase="loop")
    completed = {
        event["iteration"]
        for event in events
        if event.get("phase") == "iteration" and event.get("status") == "complete"
    }
    run_ids = [
        event["run_id"]
        for event in events
        if event.get("phase") == "iteration" and event.get("status") == "registered"
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "loop_id": loop_id,
        "status": status,
        "message": message,
        "manifest": str(manifest_path),
        "iterations_requested": (
            (registered or {}).get("detail", {}).get("iterations", 0)
        ),
        "iterations_completed": len(completed),
        "run_ids": run_ids,
        **({"terminal": terminal} if terminal is not None else {}),
    }


def run_confirmation_loop(
    *,
    n: int | None = None,
    iterations: int | None = None,
    max_confirm_slots: int = 0,
    confirm: bool = False,
    loop_id: str | None = None,
    resume: bool = False,
) -> dict:
    """Run discovery, optionally chaining confirmation and graduation."""
    loop_id = _validate_run_id(loop_id or _new_loop_id())
    if max_confirm_slots < 0:
        raise ValueError("max_confirm_slots must be non-negative")
    confirmation_enabled = confirm and max_confirm_slots >= 1
    loop_root = _loops_root() / loop_id
    manifest_path = loop_root / "loop_manifest.jsonl"
    events: list[dict] = []
    active_phase = "loop"
    active_iteration: int | None = None
    active_run_id: str | None = None

    if resume and not manifest_path.is_file():
        return _summary(
            loop_id=loop_id,
            manifest_path=manifest_path,
            events=events,
            status="failed",
            message=f"confirmation loop {loop_id} has no durable manifest to resume",
            terminal={
                "status": "failed",
                "reason": f"confirmation loop {loop_id} has no durable manifest to resume",
            },
        )

    try:
        with _loop_lock(manifest_path):
            if loop_root.exists() and (loop_root.is_symlink() or not loop_root.is_dir()):
                raise ValueError("confirmation loop root must be a real directory")
            loop_root.mkdir(parents=True, exist_ok=True)
            events = _load_events(manifest_path, loop_id)

            registered = _last_event(events, phase="loop")
            if registered is None:
                resolved_n = 1 if n is None else n
                resolved_iterations = 1 if iterations is None else iterations
                if not 1 <= resolved_n <= 100:
                    raise ValueError("n must be between 1 and 100")
                if resolved_iterations < 1:
                    raise ValueError("iterations must be at least 1")
                registration_detail = {
                    "n": resolved_n,
                    "iterations": resolved_iterations,
                }
                if confirmation_enabled:
                    registration_detail["reserve_manifest_hash"] = reserve_manifest_hash(
                        config.CONFIRMATION_RESERVE
                    )
                registered = _append_event(
                    manifest_path,
                    events,
                    loop_id,
                    "loop",
                    "registered",
                    detail=registration_detail,
                )
            else:
                resolved_n = int(registered["detail"]["n"])
                resolved_iterations = int(registered["detail"]["iterations"])
                if n is not None and n != resolved_n:
                    raise ValueError("resume n differs from the registered loop budget")
                if iterations is not None and iterations != resolved_iterations:
                    raise ValueError(
                        "resume iterations differs from the registered loop budget"
                    )

            existing_terminal = _last_event(events, phase="loop_terminal")
            if existing_terminal is not None:
                return _summary(
                    loop_id=loop_id,
                    manifest_path=manifest_path,
                    events=events,
                    status=existing_terminal["status"],
                    message=existing_terminal.get("detail", {}).get(
                        "message", "confirmation loop is terminal"
                    ),
                    terminal=existing_terminal.get("detail", {}).get("result"),
                )
            if len({
                event["iteration"]
                for event in events
                if event.get("phase") == "iteration"
                and event.get("status") == "complete"
            }) >= resolved_iterations:
                return _summary(
                    loop_id=loop_id,
                    manifest_path=manifest_path,
                    events=events,
                    status="complete",
                    message="confirmation loop already complete",
                )

            invocation_detail = {"max_confirm_slots": max_confirm_slots}
            if not confirmation_enabled:
                invocation_detail["confirmation_enabled"] = False
            _append_event(
                manifest_path,
                events,
                loop_id,
                "invocation",
                "started",
                detail=invocation_detail,
            )
            slots_committed = 0
            registered_reserve_hash = None
            if confirmation_enabled:
                registered_reserve_hash = registered["detail"].get(
                    "reserve_manifest_hash"
                )
                if registered_reserve_hash is None:
                    reserve_snapshot = _last_event(
                        events, phase="reserve_manifest"
                    )
                    if reserve_snapshot is None:
                        active_phase = "reserve_manifest"
                        registered_reserve_hash = reserve_manifest_hash(
                            config.CONFIRMATION_RESERVE
                        )
                        reserve_snapshot = _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "reserve_manifest",
                            "registered",
                            detail={
                                "reserve_manifest_hash": registered_reserve_hash
                            },
                        )
                    registered_reserve_hash = reserve_snapshot["detail"][
                        "reserve_manifest_hash"
                    ]

            for iteration in range(1, resolved_iterations + 1):
                active_iteration = iteration
                iteration_event = _last_event(
                    events, phase="iteration", iteration=iteration
                )
                if iteration_event is not None and iteration_event["status"] == "complete":
                    continue
                if confirmation_enabled and slots_committed >= max_confirm_slots:
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "invocation",
                        "max_confirm_slots_reached",
                        detail={
                            "message": (
                                f"stopped after committing {slots_committed} of "
                                f"{max_confirm_slots} confirmation slots"
                            )
                        },
                    )
                    return _summary(
                        loop_id=loop_id,
                        manifest_path=manifest_path,
                        events=events,
                        status="max_confirm_slots_reached",
                        message=(
                            f"stopped after {slots_committed} confirmation slot(s); "
                            "resume explicitly to continue"
                        ),
                    )
                if (
                    confirmation_enabled
                    and reserve_manifest_hash(config.CONFIRMATION_RESERVE)
                    != registered_reserve_hash
                ):
                    terminal = {
                        "status": "reserve_manifest_hash_mismatch",
                        "reason": (
                            "confirmation reserve changed after loop registration; "
                            "HALT without reconfiguration or rotation"
                        ),
                    }
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "loop_terminal",
                        terminal["status"],
                        iteration=iteration,
                        detail={"message": terminal["reason"], "result": terminal},
                    )
                    return _summary(
                        loop_id=loop_id,
                        manifest_path=manifest_path,
                        events=events,
                        status=terminal["status"],
                        message=terminal["reason"],
                        terminal=terminal,
                    )

                registered_iteration = next(
                    (
                        event
                        for event in events
                        if event.get("phase") == "iteration"
                        and event.get("iteration") == iteration
                        and event.get("status") == "registered"
                    ),
                    None,
                )
                if registered_iteration is None:
                    active_run_id = _iteration_run_id(loop_id, iteration)
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "iteration",
                        "registered",
                        iteration=iteration,
                        run_id=active_run_id,
                    )
                else:
                    active_run_id = registered_iteration["run_id"]

                synthesis_complete = _last_event(
                    events, phase="synthesis", iteration=iteration
                )
                if (
                    synthesis_complete is None
                    or synthesis_complete.get("status") != "complete"
                ):
                    active_phase = "synthesis"
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "synthesis",
                        "started",
                        iteration=iteration,
                        run_id=active_run_id,
                    )
                    from .synthesize import run_synthesis

                    synthesis = run_synthesis(
                        n=resolved_n,
                        generate_only=False,
                        run_id=active_run_id,
                    )
                    synthesis_status = str(synthesis.get("status", "failed"))
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "synthesis",
                        synthesis_status,
                        iteration=iteration,
                        run_id=active_run_id,
                    )
                    if synthesis_status != "complete":
                        terminal = {
                            "status": synthesis_status,
                            "reason": str(
                                synthesis.get("pre_registration_refusal")
                                or synthesis.get("error")
                                or "synthesis did not produce a completed discovery run"
                            ),
                        }
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "loop_terminal",
                            "synthesis_refused",
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={"message": terminal["reason"], "result": terminal},
                        )
                        return _summary(
                            loop_id=loop_id,
                            manifest_path=manifest_path,
                            events=events,
                            status="synthesis_refused",
                            message=terminal["reason"],
                            terminal=terminal,
                        )

                active_phase = "candidate_pool"
                candidate_pool.register_run(active_run_id)
                try:
                    candidate_pool.admit_run(active_run_id)
                except candidate_pool.CandidatePoolError as exc:
                    if exc.code != "zero_survivors":
                        raise

                if not confirmation_enabled:
                    confirmation_skipped = _last_event(
                        events, phase="confirmation", iteration=iteration
                    )
                    if (
                        confirmation_skipped is None
                        or confirmation_skipped.get("status") != "skipped_by_policy"
                    ):
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "confirmation",
                            "skipped_by_policy",
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={"message": DISCOVERY_ONLY_MESSAGE},
                        )
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "iteration",
                        "complete",
                        iteration=iteration,
                        run_id=active_run_id,
                        detail={"message": DISCOVERY_ONLY_MESSAGE},
                    )
                    continue

                confirmation_terminal = _last_event(
                    events, phase="confirmation_terminal", iteration=iteration
                )
                if confirmation_terminal is not None:
                    terminal = confirmation_terminal.get("detail", {}).get("result", {})
                    return _summary(
                        loop_id=loop_id,
                        manifest_path=manifest_path,
                        events=events,
                        status=str(confirmation_terminal["status"]),
                        message=str(
                            terminal.get("reason")
                            or "confirmation refused this run"
                        ),
                        terminal=terminal,
                    )

                confirmation_complete = _last_event(
                    events, phase="confirmation", iteration=iteration
                )
                if (
                    confirmation_complete is None
                    or confirmation_complete.get("status") != "complete"
                ):
                    active_phase = "confirmation"
                    slots_needed = _confirmation_slots(active_run_id)
                    if slots_needed == 0:
                        terminal = {
                            "status": "refused",
                            "reason": "no discovery survivors to confirm",
                        }
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "confirmation_terminal",
                            terminal["status"],
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={"result": terminal},
                        )
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "loop_terminal",
                            terminal["status"],
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={"message": terminal["reason"], "result": terminal},
                        )
                        return _summary(
                            loop_id=loop_id,
                            manifest_path=manifest_path,
                            events=events,
                            status=terminal["status"],
                            message=terminal["reason"],
                            terminal=terminal,
                        )
                    if slots_committed + slots_needed > max_confirm_slots:
                        message = (
                            f"immutable shortlist requires {slots_needed} confirmation slots, "
                            f"but only {max_confirm_slots - slots_committed} remain in this invocation"
                        )
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "invocation",
                            "max_confirm_slots_reached",
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={"message": message},
                        )
                        return _summary(
                            loop_id=loop_id,
                            manifest_path=manifest_path,
                            events=events,
                            status="max_confirm_slots_reached",
                            message=message,
                        )

                    slots_committed += slots_needed
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "confirmation",
                        "started",
                        iteration=iteration,
                        run_id=active_run_id,
                        detail={"slots_committed": slots_needed},
                    )
                    worker = _run_confirm_worker(active_run_id)
                    payload = worker["payload"]
                    worker_status = str(payload.get("status", "confirm_subprocess_failed"))
                    if worker["returncode"] != 0 or worker_status != "complete":
                        terminal = dict(payload)
                        terminal.setdefault(
                            "reason",
                            f"confirm subprocess exited {worker['returncode']}",
                        )
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "confirmation_terminal",
                            worker_status,
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={
                                "returncode": worker["returncode"],
                                "result": terminal,
                            },
                        )
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "loop_terminal",
                            worker_status,
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={
                                "message": str(terminal["reason"]),
                                "result": terminal,
                            },
                        )
                        return _summary(
                            loop_id=loop_id,
                            manifest_path=manifest_path,
                            events=events,
                            status=worker_status,
                            message=str(terminal["reason"]),
                            terminal=terminal,
                        )
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "confirmation",
                        "complete",
                        iteration=iteration,
                        run_id=active_run_id,
                        detail={"returncode": worker["returncode"]},
                    )

                    if (
                        reserve_manifest_hash(config.CONFIRMATION_RESERVE)
                        != registered_reserve_hash
                    ):
                        terminal = {
                            "status": "reserve_manifest_hash_mismatch",
                            "reason": (
                                "confirmation reserve changed while confirmation ran; "
                                "HALT without reconfiguration or rotation"
                            ),
                        }
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "loop_terminal",
                            terminal["status"],
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={"message": terminal["reason"], "result": terminal},
                        )
                        return _summary(
                            loop_id=loop_id,
                            manifest_path=manifest_path,
                            events=events,
                            status=terminal["status"],
                            message=terminal["reason"],
                            terminal=terminal,
                        )

                graduation_complete = _last_event(
                    events, phase="graduation", iteration=iteration
                )
                if (
                    graduation_complete is None
                    or graduation_complete.get("status") != "complete"
                ):
                    active_phase = "graduation"
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "graduation",
                        "started",
                        iteration=iteration,
                        run_id=active_run_id,
                    )
                    graduation = _project_graduation(active_run_id)
                    graduation_status = str(graduation.get("status", "refused"))
                    _append_event(
                        manifest_path,
                        events,
                        loop_id,
                        "graduation",
                        graduation_status,
                        iteration=iteration,
                        run_id=active_run_id,
                    )
                    if graduation_status != "complete":
                        terminal = dict(graduation)
                        terminal.setdefault("reason", "graduation projection refused")
                        _append_event(
                            manifest_path,
                            events,
                            loop_id,
                            "loop_terminal",
                            "graduation_refused",
                            iteration=iteration,
                            run_id=active_run_id,
                            detail={
                                "message": str(terminal["reason"]),
                                "result": terminal,
                            },
                        )
                        return _summary(
                            loop_id=loop_id,
                            manifest_path=manifest_path,
                            events=events,
                            status="graduation_refused",
                            message=str(terminal["reason"]),
                            terminal=terminal,
                        )

                _append_event(
                    manifest_path,
                    events,
                    loop_id,
                    "iteration",
                    "complete",
                    iteration=iteration,
                    run_id=active_run_id,
                )

            _append_event(
                manifest_path,
                events,
                loop_id,
                "loop_terminal",
                "complete",
                detail={
                    "message": (
                        "confirmation loop complete"
                        if confirmation_enabled
                        else "discovery-only loop complete"
                    )
                },
            )
            return _summary(
                loop_id=loop_id,
                manifest_path=manifest_path,
                events=events,
                status="complete",
                message=(
                    "confirmation loop complete"
                    if confirmation_enabled
                    else "discovery-only loop complete"
                ),
            )
    except Exception as exc:  # noqa: BLE001 - durable outer state-machine failure boundary
        reason = f"{type(exc).__name__}: {exc}"
        try:
            if loop_root.exists() and loop_root.is_dir() and not loop_root.is_symlink():
                events = _load_events(manifest_path, loop_id)
                _append_event(
                    manifest_path,
                    events,
                    loop_id,
                    active_phase,
                    "error",
                    iteration=active_iteration,
                    run_id=active_run_id,
                    detail={"reason": reason},
                )
        except (OSError, RuntimeError, TypeError, ValueError):
            pass
        return _summary(
            loop_id=loop_id,
            manifest_path=manifest_path,
            events=events,
            status="failed",
            message=reason,
            terminal={"status": "failed", "reason": reason},
        )


__all__ = ["run_confirmation_loop"]
