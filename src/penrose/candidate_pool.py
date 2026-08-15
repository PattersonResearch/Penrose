"""Durable, append-only operational index of cross-run discovery survivors.

The pool is deliberately outside every synthesis run and contains references plus
canonical hashes only.  It is not confirmation authority; registered search breadth
is nevertheless a mandatory floor for confirmation multiplicity.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import __version__, config, storage
from .failures import PenroseFailure
from .generation_archive import default_run_id_validator, load_latest_manifest
from .strategy_family import family_key as canonical_family_key


LEDGER_NAME = "pool_ledger.jsonl"
HARVEST_SCHEMA_VERSION = 1
HARVESTS_DIR = "harvests"
POOL_STATES = frozenset({"fresh", "stale", "superseded", "selected", "attempted"})
_EPOCH_FIELDS = ("engine_version", "policy_version", "data_vintage", "cost_schedule")
_PARENT_FIELDS = ("generation_parent", "parent_claim_id", "parent_id", "parent")


class CandidatePoolError(ValueError):
    """Expected candidate-pool refusal with a stable machine-readable code."""

    def __init__(self, code: str, message: str, *, run_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.run_id = run_id

    def as_dict(self) -> dict:
        payload = {"status": "refused", "code": self.code, "message": str(self)}
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        return payload


def _ledger_path() -> Path:
    return config.CANDIDATE_POOL / LEDGER_NAME


def _harvest_path(harvest_id: str, *, result: bool = False) -> Path:
    suffix = ".result.json" if result else ".json"
    return config.CANDIDATE_POOL / HARVESTS_DIR / f"{harvest_id}{suffix}"


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise CandidatePoolError(
            "non_canonical_artifact",
            f"candidate-pool input cannot be canonicalized: {type(exc).__name__}: {exc}",
        ) from exc


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _strict_json(raw: bytes, *, label: str) -> Any:
    def reject_constant(token: str):
        raise ValueError(f"non-standard JSON constant {token}")

    def reject_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key {key!r}")
            out[key] = value
        return out

    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CandidatePoolError(
            "malformed_json",
            f"{label} is malformed: {type(exc).__name__}: {exc}",
        ) from exc


def _read_json_object(path: Path, *, label: str, run_id: str) -> dict:
    try:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path.name)
        raw = path.read_bytes()
    except (OSError, FileNotFoundError) as exc:
        raise CandidatePoolError(
            "missing_artifact",
            f"cannot admit {run_id!r}: required {label} is missing or unreadable",
            run_id=run_id,
        ) from exc
    value = _strict_json(raw, label=label)
    if not isinstance(value, dict):
        raise CandidatePoolError(
            "malformed_artifact",
            f"cannot admit {run_id!r}: {label} must contain a JSON object",
            run_id=run_id,
        )
    return value


def _load_manifest(root: Path, run_id: str, *, action: str = "admit") -> dict:
    try:
        return load_latest_manifest(
            root,
            run_id=run_id,
            source_type="synthesized_hypothesis",
        )
    except (PenroseFailure, OSError, ValueError, TypeError, RecursionError) as exc:
        raise CandidatePoolError(
            "malformed_manifest",
            f"cannot {action} {run_id!r}: synthesis manifest is missing or malformed",
            run_id=run_id,
        ) from exc


def _validated_run_id(run_id: str) -> str:
    try:
        return default_run_id_validator(run_id)
    except ValueError as exc:
        raise CandidatePoolError("invalid_run_id", str(exc)) from exc


def _nonnegative_manifest_int(
    manifest: dict,
    field: str,
    run_id: str,
    *,
    action: str = "admit",
) -> int:
    try:
        value = int(manifest.get(field, 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise CandidatePoolError(
            "malformed_manifest",
            f"cannot {action} {run_id!r}: manifest {field} must be a non-negative integer",
            run_id=run_id,
        ) from exc
    if value < 0:
        raise CandidatePoolError(
            "malformed_manifest",
            f"cannot {action} {run_id!r}: manifest {field} must be a non-negative integer",
            run_id=run_id,
        )
    return value


def _whole_search(manifest: dict, run_id: str, *, action: str) -> int:
    generation_budget = _nonnegative_manifest_int(
        manifest,
        "generation_budget",
        run_id,
        action=action,
    )
    candidates_generated = _nonnegative_manifest_int(
        manifest,
        "candidates_generated",
        run_id,
        action=action,
    )
    return max(generation_budget, candidates_generated)


def _one_by_claim(rows: Any, *, label: str, run_id: str) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise CandidatePoolError(
            "malformed_artifact",
            f"cannot admit {run_id!r}: {label} must be a list",
            run_id=run_id,
        )
    out: dict[str, dict] = {}
    for row in rows:
        claim_id = row.get("claim_id") if isinstance(row, dict) else None
        if not isinstance(claim_id, str) or not claim_id or claim_id in out:
            raise CandidatePoolError(
                "malformed_artifact",
                f"cannot admit {run_id!r}: {label} has invalid or duplicate claim identities",
                run_id=run_id,
            )
        out[claim_id] = row
    return out


def _parent_id(pre_registered: dict) -> str | None:
    ancestry = pre_registered.get("ancestry_inputs")
    if not isinstance(ancestry, dict):
        return None
    for field in _PARENT_FIELDS:
        values = ancestry.get(field)
        if not isinstance(values, list):
            values = [values]
        for value in values:
            if isinstance(value, str) and value.strip():
                return value.strip()[:512]
    return None


def _candidate_family_key(pre_registered: dict) -> str:
    declared = pre_registered.get("declared_family")
    key = canonical_family_key(declared) if isinstance(declared, dict) else ""
    return key or "unspecified::single"


def _known_lineages(records: list[dict]) -> dict[str, str]:
    known: dict[str, str] = {}
    for record in records:
        if record.get("kind") != "admission":
            continue
        for candidate in record["candidates"]:
            known[candidate["claim_id"]] = candidate["lineage_id"]
    return known


def _epoch_value(manifest: dict, pre_registration: dict, shortlist: dict, field: str) -> Any:
    aliases = {
        "engine_version": ("engine_version",),
        "policy_version": ("policy_version", "confirmation_policy_version"),
        "data_vintage": ("data_vintage", "data_vintage_id"),
        "cost_schedule": ("cost_schedule", "cost_schedule_version"),
    }[field]
    for key in aliases:
        if key in manifest:
            return manifest[key]
    if field == "engine_version":
        return pre_registration.get(field, shortlist.get(field))
    if field == "policy_version":
        policy = pre_registration.get("confirmation_policy")
        if isinstance(policy, dict):
            return policy.get("version")
    return None


def _reserve_manifest_hash(manifest: dict, pre_registration: dict) -> str | None:
    target = (
        manifest.get("target_epoch")
        or manifest.get("target_epoch_id")
        or manifest.get("confirmation_target_epoch")
    )
    if target in (None, ""):
        return None
    candidates = [manifest.get("reserve_manifest_hash")]
    if isinstance(target, dict):
        candidates.append(target.get("reserve_manifest_hash"))
    reserve = pre_registration.get("reserve_manifest")
    if isinstance(reserve, dict):
        candidates.append(reserve.get("sha256"))
    for value in candidates:
        if isinstance(value, str) and value:
            return value
    return None


def _registration_from_artifacts(run_id: str, *, registered_seq: int) -> dict:
    root = config.SYNTHESIS_ARCHIVES / run_id
    manifest = _load_manifest(root, run_id, action="register")
    return {
        "kind": "registration",
        "run_id": run_id,
        "registered_seq": registered_seq,
        "whole_search": _whole_search(manifest, run_id, action="register"),
        "epoch_compat": {
            field: _epoch_value(manifest, {}, {}, field)
            for field in _EPOCH_FIELDS
        },
    }


def _admission_from_artifacts(
    run_id: str,
    *,
    admitted_seq: int,
    records: list[dict],
) -> dict:
    root = config.SYNTHESIS_ARCHIVES / run_id
    manifest = _load_manifest(root, run_id)
    shortlist = _read_json_object(
        root / "confirmation_shortlist.json",
        label="confirmation_shortlist.json",
        run_id=run_id,
    )
    pre_registration = _read_json_object(
        root / "pre_registration.json",
        label="pre_registration.json",
        run_id=run_id,
    )
    if shortlist.get("run_id") != run_id or pre_registration.get("run_id") != run_id:
        raise CandidatePoolError(
            "artifact_identity_mismatch",
            f"cannot admit {run_id!r}: shortlist or pre-registration names another run",
            run_id=run_id,
        )

    shortlist_rows = _one_by_claim(
        shortlist.get("candidates"),
        label="confirmation_shortlist.json candidates",
        run_id=run_id,
    )
    survivor_ids = [
        row["claim_id"]
        for row in shortlist.get("candidates", [])
        if isinstance(row, dict) and row.get("shortlisted") is True
    ]
    if not survivor_ids:
        raise CandidatePoolError(
            "zero_survivors",
            f"cannot admit {run_id!r}: discovery run has zero shortlisted survivors",
            run_id=run_id,
        )
    if len(survivor_ids) != len(set(survivor_ids)):
        raise CandidatePoolError(
            "malformed_artifact",
            f"cannot admit {run_id!r}: shortlist repeats a survivor",
            run_id=run_id,
        )

    pre_registered = _one_by_claim(
        pre_registration.get("candidates"),
        label="pre_registration.json candidates",
        run_id=run_id,
    )
    if set(pre_registered) != set(survivor_ids):
        raise CandidatePoolError(
            "artifact_identity_mismatch",
            f"cannot admit {run_id!r}: pre-registration does not exactly cover survivors",
            run_id=run_id,
        )
    decisions = _one_by_claim(
        (manifest.get("pipeline_run") or {}).get("decisions")
        if isinstance(manifest.get("pipeline_run"), dict)
        else None,
        label="manifest.pipeline_run.decisions",
        run_id=run_id,
    )

    pre_registration_sha256 = _sha256_json(pre_registration)
    known_lineages = _known_lineages(records)
    candidates = []
    for claim_id in survivor_ids:
        decision = decisions.get(claim_id)
        if not isinstance(decision, dict):
            raise CandidatePoolError(
                "missing_decision",
                f"cannot admit {run_id!r}: discovery decision is missing for {claim_id}",
                run_id=run_id,
            )
        decision_sha256 = _sha256_json(decision)
        frozen_hash = pre_registered[claim_id].get("discovery_decision_sha256")
        if frozen_hash is not None and frozen_hash != decision_sha256:
            raise CandidatePoolError(
                "artifact_hash_mismatch",
                f"cannot admit {run_id!r}: discovery decision diverges for {claim_id}",
                run_id=run_id,
            )
        parent = _parent_id(pre_registered[claim_id])
        lineage_id = known_lineages.get(parent, parent) if parent else claim_id
        candidate = {
            "claim_id": claim_id,
            "lineage_id": lineage_id,
            "family_key": _candidate_family_key(pre_registered[claim_id]),
            "pre_registration_sha256": pre_registration_sha256,
            "decision_sha256": decision_sha256,
        }
        candidates.append(candidate)
        known_lineages[claim_id] = lineage_id

    epoch_compat = {
        field: _epoch_value(manifest, pre_registration, shortlist, field)
        for field in _EPOCH_FIELDS
    }
    admission = {
        "kind": "admission",
        "run_id": run_id,
        "admitted_seq": admitted_seq,
        "whole_search": _whole_search(manifest, run_id, action="admit"),
        "candidates": candidates,
        "epoch_compat": epoch_compat,
    }
    reserve_hash = _reserve_manifest_hash(manifest, pre_registration)
    if reserve_hash is not None:
        admission["reserve_manifest_hash"] = reserve_hash
    return admission


def _validate_candidate(candidate: Any, *, line_number: int) -> None:
    expected = {
        "claim_id",
        "lineage_id",
        "family_key",
        "pre_registration_sha256",
        "decision_sha256",
    }
    if not isinstance(candidate, dict) or set(candidate) != expected:
        raise CandidatePoolError(
            "malformed_ledger",
            f"candidate-pool ledger line {line_number} has an invalid candidate record",
        )
    if any(not isinstance(candidate[field], str) or not candidate[field] for field in expected):
        raise CandidatePoolError(
            "malformed_ledger",
            f"candidate-pool ledger line {line_number} has empty candidate fields",
        )


def _read_ledger(raw: bytes | None = None) -> list[dict]:
    if raw is None:
        path = _ledger_path()
        try:
            if not path.exists():
                return []
            if path.is_symlink() or not path.is_file():
                raise OSError("ledger is not a regular file")
            raw = path.read_bytes()
        except OSError as exc:
            raise CandidatePoolError(
                "ledger_unreadable", "candidate-pool ledger is unreadable"
            ) from exc
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise CandidatePoolError(
            "malformed_ledger", "candidate-pool ledger has a torn final record"
        )

    records: list[dict] = []
    registered_runs: set[str] = set()
    admitted_runs: set[str] = set()
    floor_whole_search: dict[str, int] = {}
    registration_count = 0
    admission_count = 0
    for line_number, line in enumerate(raw.splitlines(), 1):
        value = _strict_json(line, label=f"candidate-pool ledger line {line_number}")
        if not isinstance(value, dict):
            raise CandidatePoolError(
                "malformed_ledger",
                f"candidate-pool ledger line {line_number} must be an object",
            )
        kind = value.get("kind")
        if kind == "registration":
            required = {
                "kind",
                "run_id",
                "registered_seq",
                "whole_search",
                "epoch_compat",
            }
            run_id = value.get("run_id")
            if (
                set(value) != required
                or not isinstance(run_id, str)
                or run_id in registered_runs
                or run_id in admitted_runs
                or type(value.get("registered_seq")) is not int
                or value["registered_seq"] != registration_count
                or type(value.get("whole_search")) is not int
                or value["whole_search"] < 0
                or not isinstance(value.get("epoch_compat"), dict)
                or set(value["epoch_compat"]) != set(_EPOCH_FIELDS)
            ):
                raise CandidatePoolError(
                    "malformed_ledger",
                    f"candidate-pool ledger line {line_number} violates registration invariants",
                )
            registered_runs.add(run_id)
            floor_whole_search[run_id] = value["whole_search"]
            registration_count += 1
        elif kind == "admission":
            required = {
                "kind",
                "run_id",
                "admitted_seq",
                "whole_search",
                "candidates",
                "epoch_compat",
            }
            if set(value) not in (required, required | {"reserve_manifest_hash"}):
                raise CandidatePoolError(
                    "malformed_ledger",
                    f"candidate-pool ledger line {line_number} has invalid admission fields",
                )
            run_id = value.get("run_id")
            if (
                not isinstance(run_id, str)
                or run_id in admitted_runs
                or type(value.get("admitted_seq")) is not int
                or value["admitted_seq"] != admission_count
                or type(value.get("whole_search")) is not int
                or value["whole_search"] < 0
                or not isinstance(value.get("candidates"), list)
                or not value["candidates"]
                or not isinstance(value.get("epoch_compat"), dict)
                or set(value["epoch_compat"]) != set(_EPOCH_FIELDS)
                or (
                    "reserve_manifest_hash" in value
                    and (
                        not isinstance(value["reserve_manifest_hash"], str)
                        or not value["reserve_manifest_hash"]
                    )
                )
            ):
                raise CandidatePoolError(
                    "malformed_ledger",
                    f"candidate-pool ledger line {line_number} violates admission invariants",
                )
            for candidate in value["candidates"]:
                _validate_candidate(candidate, line_number=line_number)
            claim_ids = [item["claim_id"] for item in value["candidates"]]
            if len(claim_ids) != len(set(claim_ids)):
                raise CandidatePoolError(
                    "malformed_ledger",
                    f"candidate-pool ledger line {line_number} repeats a candidate",
                )
            if (
                run_id in floor_whole_search
                and floor_whole_search[run_id] != value["whole_search"]
            ):
                raise CandidatePoolError(
                    "whole_search_mismatch",
                    (
                        f"candidate-pool ledger line {line_number} disagrees with "
                        f"{run_id!r} registration whole_search"
                    ),
                    run_id=run_id,
                )
            floor_whole_search.setdefault(run_id, value["whole_search"])
            admitted_runs.add(run_id)
            admission_count += 1
        elif kind == "state":
            expected = {"kind", "run_id", "state", "seq", "reason"}
            if (
                set(value) != expected
                or value.get("run_id") not in admitted_runs
                or value.get("state") not in POOL_STATES
                or type(value.get("seq")) is not int
                or value["seq"] != len(records)
                or (
                    value.get("reason") is not None
                    and not isinstance(value.get("reason"), str)
                )
            ):
                raise CandidatePoolError(
                    "malformed_ledger",
                    f"candidate-pool ledger line {line_number} violates state invariants",
                )
        else:
            raise CandidatePoolError(
                "malformed_ledger",
                f"candidate-pool ledger line {line_number} has unknown record kind",
            )
        records.append(value)
    return records


def _append_record(record: dict) -> None:
    storage.locked_append(
        _ledger_path(),
        serialized=_canonical_bytes(record) + b"\n",
        require_clean_jsonl_tail=True,
    )


def _fold(records: list[dict]) -> dict:
    runs: dict[str, dict] = {}
    contributions: dict[str, int] = {}
    registration_count = 0
    admission_count = 0
    for record in records:
        run_id = record["run_id"]
        if record["kind"] in {"registration", "admission"}:
            prior = contributions.get(run_id)
            if prior is not None and prior != record["whole_search"]:
                raise CandidatePoolError(
                    "whole_search_mismatch",
                    (
                        f"candidate-pool records disagree on whole_search for "
                        f"{run_id!r}"
                    ),
                    run_id=run_id,
                )
            contributions.setdefault(run_id, record["whole_search"])
        if record["kind"] == "registration":
            registration_count += 1
            runs[run_id] = {
                key: value for key, value in record.items() if key != "kind"
            }
            runs[run_id].update(
                admitted_seq=None,
                candidates=[],
                scorable=False,
                state="registered",
                state_seq=None,
                state_reason=None,
            )
        elif record["kind"] == "admission":
            admission_count += 1
            registered_seq = runs.get(run_id, {}).get("registered_seq")
            runs[run_id] = {
                key: value for key, value in record.items() if key != "kind"
            }
            runs[run_id].update(
                registered_seq=registered_seq,
                scorable=True,
                state="fresh",
                state_seq=None,
                state_reason=None,
            )
        else:
            runs[run_id].update(
                state=record["state"],
                state_seq=record["seq"],
                state_reason=record["reason"],
            )
    return {
        "runs": runs,
        "cross_run_search_floor": sum(contributions.values()),
        "registration_count": registration_count,
        "admission_count": admission_count,
    }


def register_run(run_id: str) -> dict:
    """Register one completed discovery run's search breadth, idempotently."""
    run_id = _validated_run_id(run_id)
    path = _ledger_path()
    with storage.operation_lock(path):
        records = _read_ledger()
        for record in records:
            if (
                record["kind"] in {"registration", "admission"}
                and record["run_id"] == run_id
            ):
                return record
        registered_seq = sum(
            record["kind"] == "registration" for record in records
        )
        registration = _registration_from_artifacts(
            run_id,
            registered_seq=registered_seq,
        )
        _append_record(registration)
        return registration


def admit_run(run_id: str) -> dict:
    """Admit one run's discovery survivors, idempotently."""
    run_id = _validated_run_id(run_id)
    path = _ledger_path()
    with storage.operation_lock(path):
        records = _read_ledger()
        for record in records:
            if record["kind"] == "admission" and record["run_id"] == run_id:
                return record
        admitted_seq = sum(record["kind"] == "admission" for record in records)
        admission = _admission_from_artifacts(
            run_id,
            admitted_seq=admitted_seq,
            records=records,
        )
        floor_record = next(
            (
                record
                for record in records
                if record["kind"] in {"registration", "admission"}
                and record["run_id"] == run_id
            ),
            None,
        )
        if (
            floor_record is not None
            and floor_record["whole_search"] != admission["whole_search"]
        ):
            raise CandidatePoolError(
                "whole_search_mismatch",
                (
                    f"cannot admit {run_id!r}: registration whole_search "
                    f"{floor_record['whole_search']} disagrees with current manifest "
                    f"{admission['whole_search']}"
                ),
                run_id=run_id,
            )
        _append_record(admission)
        return admission


def mark_state(run_id: str, state: str, reason: str | None = None) -> dict:
    """Append a deterministic state transition for an admitted run."""
    run_id = _validated_run_id(run_id)
    if state not in POOL_STATES:
        raise CandidatePoolError(
            "invalid_state",
            f"candidate-pool state must be one of {sorted(POOL_STATES)}",
            run_id=run_id,
        )
    if reason is not None and not isinstance(reason, str):
        raise CandidatePoolError(
            "invalid_reason", "candidate-pool state reason must be text or null", run_id=run_id
        )
    path = _ledger_path()
    with storage.operation_lock(path):
        records = _read_ledger()
        if not any(
            record["kind"] == "admission" and record["run_id"] == run_id
            for record in records
        ):
            raise CandidatePoolError(
                "run_not_admitted",
                f"cannot mark {run_id!r}: run has not been admitted to the candidate pool",
                run_id=run_id,
            )
        record = {
            "kind": "state",
            "run_id": run_id,
            "state": state,
            "seq": len(records),
            "reason": reason,
        }
        _append_record(record)
        return record


def pool_view() -> dict:
    """Materialize the current pool solely by folding the append-only ledger."""
    return _fold(_read_ledger())


def is_registered(run_id: str) -> bool:
    """Return whether a run has a registration or admission record in the ledger."""
    run_id = _validated_run_id(run_id)
    return run_id in pool_view()["runs"]


def cross_run_search_floor() -> int:
    """Sum search breadth once per registered or admitted run, independent of state."""
    return pool_view()["cross_run_search_floor"]


def _ledger_raw_bytes() -> bytes:
    path = _ledger_path()
    try:
        if not path.exists():
            return b""
        if path.is_symlink() or not path.is_file():
            raise OSError("ledger is not a regular file")
        return path.read_bytes()
    except OSError as exc:
        raise CandidatePoolError(
            "ledger_unreadable", "candidate-pool ledger is unreadable"
        ) from exc


def pool_ledger_anchor() -> dict:
    """Return the exact ledger-byte digest and its validated record count."""
    raw = _ledger_raw_bytes()
    records = _read_ledger(raw)
    return {
        "pool_ledger_sha256": hashlib.sha256(raw).hexdigest(),
        "record_count": len(records),
    }


def _validated_harvest_id(harvest_id: Any) -> str:
    if (
        not isinstance(harvest_id, str)
        or len(harvest_id) != 64
        or any(character not in "0123456789abcdef" for character in harvest_id)
    ):
        raise CandidatePoolError(
            "invalid_harvest_id",
            "harvest_id must be a lowercase 64-character sha256 digest",
        )
    return harvest_id


def _read_harvest_artifact(path: Path, *, label: str) -> tuple[dict, bytes]:
    try:
        if path.is_symlink() or not path.is_file():
            raise OSError(f"{label} is not a regular file")
        raw = path.read_bytes()
    except OSError as exc:
        raise CandidatePoolError(
            "missing_harvest_artifact", f"{label} is missing or unreadable"
        ) from exc
    value = _strict_json(raw, label=label)
    if not isinstance(value, dict):
        raise CandidatePoolError(
            "malformed_harvest_artifact", f"{label} must contain a JSON object"
        )
    return value, raw


def _validate_harvest_receipt(receipt: dict, harvest_id: str) -> None:
    required = {
        "schema_version",
        "harvest_id",
        "selected",
        "pool_snapshot",
        "pool_ledger_sha256",
        "frozen_cross_run_search_floor",
        "scorer_version",
        "selected_candidate_evidence",
        "scored_table",
        "scored_table_sha256",
        "engine_version",
        "policy_version",
        "config_digests",
        "epoch",
        "operator_authorization",
        "book_snapshot",
        "diversity",
    }
    if set(receipt) != required or receipt.get("schema_version") != HARVEST_SCHEMA_VERSION:
        raise CandidatePoolError(
            "malformed_harvest_receipt",
            "harvest receipt does not match schema_version 1",
        )
    if receipt.get("harvest_id") != harvest_id:
        raise CandidatePoolError(
            "harvest_id_mismatch", "harvest receipt filename and identity disagree"
        )
    selected = receipt.get("selected")
    if (
        not isinstance(selected, dict)
        or set(selected) != {"run_id", "claim_id", "lineage_id"}
        or any(not isinstance(value, str) or not value for value in selected.values())
    ):
        raise CandidatePoolError(
            "malformed_harvest_receipt", "harvest receipt selected identity is invalid"
        )
    snapshot = receipt.get("pool_snapshot")
    if not isinstance(snapshot, list):
        raise CandidatePoolError(
            "malformed_harvest_receipt", "harvest pool_snapshot must be an ordered list"
        )
    seen_runs = set()
    frozen_floor = 0
    for item in snapshot:
        if (
            not isinstance(item, dict)
            or set(item) != {"run_id", "whole_search"}
            or not isinstance(item.get("run_id"), str)
            or not item["run_id"]
            or item["run_id"] in seen_runs
            or type(item.get("whole_search")) is not int
            or item["whole_search"] < 0
        ):
            raise CandidatePoolError(
                "malformed_harvest_receipt",
                "harvest pool_snapshot contains an invalid or duplicate run",
            )
        seen_runs.add(item["run_id"])
        frozen_floor += item["whole_search"]
    if receipt.get("frozen_cross_run_search_floor") != frozen_floor:
        raise CandidatePoolError(
            "harvest_floor_mismatch",
            "harvest frozen floor does not equal the recomputed pool_snapshot sum",
        )
    ledger_sha256 = receipt.get("pool_ledger_sha256")
    if (
        not isinstance(ledger_sha256, str)
        or len(ledger_sha256) != 64
        or any(character not in "0123456789abcdef" for character in ledger_sha256)
    ):
        raise CandidatePoolError(
            "malformed_harvest_receipt", "harvest pool ledger digest is invalid"
        )
    expected_id = _sha256_json(
        {key: value for key, value in receipt.items() if key != "harvest_id"}
    )
    if expected_id != harvest_id:
        raise CandidatePoolError(
            "harvest_id_binding_mismatch",
            "harvest_id does not bind the full canonical receipt body",
        )
    scorer_version = receipt.get("scorer_version")
    epoch = receipt.get("epoch")
    if (
        not isinstance(scorer_version, str)
        or not scorer_version
        or not isinstance(epoch, dict)
        or set(epoch) != {"epoch_id", "policy", "scorer_policy"}
        or not isinstance(epoch.get("epoch_id"), str)
        or not epoch["epoch_id"]
        or not isinstance(epoch.get("policy"), dict)
        or not isinstance(epoch.get("scorer_policy"), dict)
    ):
        raise CandidatePoolError(
            "malformed_harvest_receipt", "harvest scorer or epoch policy is invalid"
        )
    scored_table = receipt.get("scored_table")
    if (
        not isinstance(scored_table, list)
        or receipt.get("scored_table_sha256") != _sha256_json(scored_table)
    ):
        raise CandidatePoolError(
            "scored_table_mismatch",
            "harvest scored table digest does not match its frozen rows",
        )
    selected_rows = [
        row
        for row in scored_table
        if isinstance(row, dict)
        and all(row.get(field) == selected[field] for field in selected)
    ]
    if len(selected_rows) != 1 or selected_rows[0].get("passed") is not True:
        raise CandidatePoolError(
            "selected_candidate_mismatch",
            "harvest selected candidate is not one unique hard-gate passer",
        )
    evidence = receipt.get("selected_candidate_evidence")
    expected_evidence = {
        "gates": selected_rows[0].get("gates"),
        "score": selected_rows[0].get("score"),
        "rank_key": selected_rows[0].get("rank_key"),
    }
    if evidence != expected_evidence:
        raise CandidatePoolError(
            "selected_candidate_mismatch",
            "harvest selected candidate evidence differs from the scored table",
        )
    ranked = sorted(
        (row for row in scored_table if isinstance(row, dict) and row.get("passed") is True),
        key=lambda row: (-row["rank_key"], row["claim_id"], row["run_id"]),
    )
    if not ranked or any(ranked[0].get(field) != selected[field] for field in selected):
        raise CandidatePoolError(
            "selected_candidate_mismatch",
            "harvest selected candidate is not the frozen scored-table maximum",
        )
    authorization = receipt.get("operator_authorization")
    if (
        not isinstance(authorization, dict)
        or set(authorization) != {"approver", "slot_budget"}
        or not isinstance(authorization.get("approver"), str)
        or not authorization["approver"].strip()
        or type(authorization.get("slot_budget")) is not int
        or authorization["slot_budget"] < 1
    ):
        raise CandidatePoolError(
            "unauthorized_harvest", "harvest receipt lacks valid operator authorization"
        )
    if receipt.get("book_snapshot") is not None or receipt.get("diversity") is not None:
        raise CandidatePoolError(
            "unsupported_harvest_extension",
            "schema_version 1 requires nullable slice-5 fields to remain null",
        )
def write_harvest_receipt(
    epoch: Mapping[str, Any],
    *,
    approver: str,
    slot_budget: int = 1,
) -> dict:
    """Freeze one authorized pool recommendation without touching the reserve."""
    if not isinstance(approver, str) or not approver.strip():
        raise CandidatePoolError(
            "approver_required", "an explicit non-empty approver is required"
        )
    if type(slot_budget) is not int or slot_budget < 1:
        raise CandidatePoolError(
            "invalid_slot_budget", "slot_budget must be a positive integer"
        )

    from .commons import config_hash
    from .pipeline.confirmation_eval import CONFIRMATION_POLICY_VERSION
    from .pool_scorer import PoolScorerError, score_pool, validate_epoch

    try:
        frozen_epoch = validate_epoch(epoch)
    except PoolScorerError as exc:
        raise CandidatePoolError("invalid_epoch", str(exc)) from exc

    with storage.operation_lock(_ledger_path()):
        try:
            report = score_pool(frozen_epoch)
        except PoolScorerError as exc:
            raise CandidatePoolError("pool_scoring_failed", str(exc)) from exc
        if report["abstained"]:
            return {"abstained": True, "recommendation": None}

        view = pool_view()
        ledger_raw = _ledger_raw_bytes()
        pool_snapshot = [
            {"run_id": run_id, "whole_search": run["whole_search"]}
            for run_id, run in view["runs"].items()
        ]
        frozen_floor = sum(item["whole_search"] for item in pool_snapshot)
        live_floor = cross_run_search_floor()
        if frozen_floor != view["cross_run_search_floor"] or frozen_floor != live_floor:
            raise CandidatePoolError(
                "harvest_floor_mismatch",
                "candidate-pool floor changed while freezing the harvest",
            )

        recommendation = report["recommendation"]
        selected = {
            field: recommendation[field]
            for field in ("run_id", "claim_id", "lineage_id")
        }
        selected_row = next(
            (
                row
                for row in report["scored"]
                if all(row.get(field) == selected[field] for field in selected)
            ),
            None,
        )
        if selected_row is None or selected_row.get("passed") is not True:
            raise CandidatePoolError(
                "selected_candidate_mismatch",
                "pool scorer recommendation is absent from its scored table",
            )
        selected_run = view["runs"].get(selected["run_id"], {})
        epoch_compat = selected_run.get("epoch_compat", {})
        pool_ledger_sha256 = hashlib.sha256(ledger_raw).hexdigest()
        receipt_body = {
            "schema_version": HARVEST_SCHEMA_VERSION,
            "selected": selected,
            "pool_snapshot": pool_snapshot,
            "pool_ledger_sha256": pool_ledger_sha256,
            "frozen_cross_run_search_floor": frozen_floor,
            "scorer_version": report["scorer_version"],
            "selected_candidate_evidence": {
                "gates": selected_row["gates"],
                "score": selected_row["score"],
                "rank_key": selected_row["rank_key"],
            },
            "scored_table": report["scored"],
            "scored_table_sha256": _sha256_json(report["scored"]),
            "engine_version": epoch_compat.get("engine_version") or __version__,
            "policy_version": (
                epoch_compat.get("policy_version") or CONFIRMATION_POLICY_VERSION
            ),
            "config_digests": {
                "gate_config_sha256": config_hash(),
                "execution_cost_schedule_sha256": _sha256_json(
                    getattr(config, "EXECUTION_COST_SCHEDULE", {})
                ),
            },
            "epoch": {
                "epoch_id": report["epoch_id"],
                "policy": {
                    key: value
                    for key, value in frozen_epoch.items()
                    if key != "epoch_id"
                },
                "scorer_policy": report["policy"],
            },
            "operator_authorization": {
                "approver": approver.strip(),
                "slot_budget": slot_budget,
            },
            "book_snapshot": None,
            "diversity": None,
        }
        harvest_id = _sha256_json(receipt_body)
        receipt = {**receipt_body, "harvest_id": harvest_id}
        _validate_harvest_receipt(receipt, harvest_id)
        payload = _canonical_bytes(receipt) + b"\n"
        try:
            storage.immutable_create(_harvest_path(harvest_id), payload)
        except (PenroseFailure, OSError, ValueError, TypeError) as exc:
            raise CandidatePoolError(
                "harvest_write_failed",
                f"immutable harvest receipt could not be written: {type(exc).__name__}: {exc}",
            ) from exc
        return {
            "abstained": False,
            "recommendation": recommendation,
            "harvest_id": harvest_id,
            "receipt": receipt,
        }


def load_harvest_receipt(harvest_id: str) -> dict:
    """Load and fully verify one immutable harvest receipt."""
    harvest_id = _validated_harvest_id(harvest_id)
    receipt, _raw = _read_harvest_artifact(
        _harvest_path(harvest_id), label=f"harvest receipt {harvest_id}"
    )
    _validate_harvest_receipt(receipt, harvest_id)
    return receipt


def harvest_receipt_sha256(harvest_id: str) -> str:
    """Return the digest of the exact immutable receipt bytes."""
    harvest_id = _validated_harvest_id(harvest_id)
    _receipt, raw = _read_harvest_artifact(
        _harvest_path(harvest_id), label=f"harvest receipt {harvest_id}"
    )
    return hashlib.sha256(raw).hexdigest()


def load_harvest_result(harvest_id: str) -> dict | None:
    """Return an existing harvest-keyed result, or ``None`` when unconsumed."""
    harvest_id = _validated_harvest_id(harvest_id)
    path = _harvest_path(harvest_id, result=True)
    if not path.exists():
        return None
    result, _raw = _read_harvest_artifact(
        path, label=f"harvest result {harvest_id}"
    )
    if result.get("harvest_id") != harvest_id:
        raise CandidatePoolError(
            "harvest_result_mismatch", "harvest result identity does not match its filename"
        )
    return result


def write_harvest_result(harvest_id: str, result: dict) -> dict:
    """Publish a candidate-level result immutably and idempotently."""
    harvest_id = _validated_harvest_id(harvest_id)
    if not isinstance(result, dict) or result.get("harvest_id") != harvest_id:
        raise CandidatePoolError(
            "harvest_result_mismatch", "harvest result must carry its harvest_id"
        )
    payload = _canonical_bytes(result) + b"\n"
    try:
        storage.immutable_create(_harvest_path(harvest_id, result=True), payload)
    except (PenroseFailure, OSError, ValueError, TypeError) as exc:
        raise CandidatePoolError(
            "harvest_result_write_failed",
            f"immutable harvest result could not be written: {type(exc).__name__}: {exc}",
        ) from exc
    return result


def _drift(
    admission: dict,
    *,
    artifact: str,
    status: str,
    expected: str,
    actual: str | None = None,
) -> list[dict]:
    out = []
    for candidate in admission["candidates"]:
        item = {
            "run_id": admission["run_id"],
            "claim_id": candidate["claim_id"],
            "artifact": artifact,
            "status": status,
            "expected_sha256": candidate[expected],
        }
        if actual is not None:
            item["actual_sha256"] = actual
        out.append(item)
    return out


def _verify_admission(admission: dict) -> list[dict]:
    run_id = admission["run_id"]
    root = config.SYNTHESIS_ARCHIVES / run_id
    drift: list[dict] = []
    prereg_path = root / "pre_registration.json"
    try:
        if prereg_path.is_symlink() or not prereg_path.is_file():
            raise FileNotFoundError(prereg_path.name)
        prereg_value = _strict_json(
            prereg_path.read_bytes(), label=f"{run_id}/pre_registration.json"
        )
        if not isinstance(prereg_value, dict):
            raise ValueError("pre-registration is not an object")
        actual_prereg = _sha256_json(prereg_value)
    except (OSError, FileNotFoundError):
        drift.extend(
            _drift(
                admission,
                artifact="pre_registration.json",
                status="missing",
                expected="pre_registration_sha256",
            )
        )
    except (CandidatePoolError, ValueError):
        drift.extend(
            _drift(
                admission,
                artifact="pre_registration.json",
                status="malformed",
                expected="pre_registration_sha256",
            )
        )
    else:
        for candidate in admission["candidates"]:
            if candidate["pre_registration_sha256"] != actual_prereg:
                drift.append(
                    {
                        "run_id": run_id,
                        "claim_id": candidate["claim_id"],
                        "artifact": "pre_registration.json",
                        "status": "mismatch",
                        "expected_sha256": candidate["pre_registration_sha256"],
                        "actual_sha256": actual_prereg,
                    }
                )

    try:
        manifest = _load_manifest(root, run_id)
    except CandidatePoolError:
        drift.extend(
            _drift(
                admission,
                artifact="synthesis_manifest.pipeline_run.decisions",
                status="missing_or_malformed",
                expected="decision_sha256",
            )
        )
        return drift
    pipeline_run = manifest.get("pipeline_run")
    try:
        decisions = _one_by_claim(
            pipeline_run.get("decisions") if isinstance(pipeline_run, dict) else None,
            label="manifest.pipeline_run.decisions",
            run_id=run_id,
        )
    except CandidatePoolError:
        drift.extend(
            _drift(
                admission,
                artifact="synthesis_manifest.pipeline_run.decisions",
                status="missing_or_malformed",
                expected="decision_sha256",
            )
        )
        return drift
    for candidate in admission["candidates"]:
        decision = decisions.get(candidate["claim_id"])
        if decision is None:
            drift.append(
                {
                    "run_id": run_id,
                    "claim_id": candidate["claim_id"],
                    "artifact": "synthesis_manifest.pipeline_run.decisions",
                    "status": "missing",
                    "expected_sha256": candidate["decision_sha256"],
                }
            )
            continue
        actual = _sha256_json(decision)
        if actual != candidate["decision_sha256"]:
            drift.append(
                {
                    "run_id": run_id,
                    "claim_id": candidate["claim_id"],
                    "artifact": "synthesis_manifest.pipeline_run.decisions",
                    "status": "mismatch",
                    "expected_sha256": candidate["decision_sha256"],
                    "actual_sha256": actual,
                }
            )
    return drift


def _verify_whole_search(record: dict) -> list[dict]:
    run_id = record["run_id"]
    try:
        manifest = _load_manifest(
            config.SYNTHESIS_ARCHIVES / run_id,
            run_id,
            action="rebuild",
        )
        actual = _whole_search(manifest, run_id, action="rebuild")
    except CandidatePoolError:
        return [{
            "run_id": run_id,
            "artifact": "synthesis_manifest.whole_search",
            "status": "missing_or_malformed",
            "expected_whole_search": record["whole_search"],
        }]
    if actual == record["whole_search"]:
        return []
    return [{
        "run_id": run_id,
        "artifact": "synthesis_manifest.whole_search",
        "status": "mismatch",
        "expected_whole_search": record["whole_search"],
        "actual_whole_search": actual,
    }]


def rebuild() -> dict:
    """Rebuild the view from raw history and report authority-artifact drift."""
    records = _read_ledger()
    drift = []
    whole_search_verified: set[str] = set()
    for record in records:
        if (
            record["kind"] in {"registration", "admission"}
            and record["run_id"] not in whole_search_verified
        ):
            drift.extend(_verify_whole_search(record))
            whole_search_verified.add(record["run_id"])
        if record["kind"] == "admission":
            drift.extend(_verify_admission(record))
    return {"view": _fold(records), "drift": drift}


def _policy_values(current_policy: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = current_policy.get("epoch_compat")
    return nested if isinstance(nested, Mapping) else current_policy


def _string_set(value: Any, *, field: str) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        values = [value]
    else:
        try:
            values = list(value)
        except TypeError as exc:
            raise CandidatePoolError(
                "invalid_policy", f"current_policy.{field} must be a string collection"
            ) from exc
    if any(not isinstance(item, str) for item in values):
        raise CandidatePoolError(
            "invalid_policy", f"current_policy.{field} must contain only strings"
        )
    return set(values)


def compute_staleness(run_id: str, current_policy: Mapping[str, Any]) -> str:
    """Compute deterministic epoch/lineage compatibility without recording it.

    ``current_policy`` may provide epoch fields directly or under ``epoch_compat``.
    Optional lineage controls are ``superseded_run_ids``, ``superseded_lineages``,
    ``compatible_lineages``, and a ``lineage_compatibility`` mapping whose values
    are ``fresh``, ``stale``, or ``superseded`` (booleans map to fresh/stale).
    """
    run_id = _validated_run_id(run_id)
    if not isinstance(current_policy, Mapping):
        raise CandidatePoolError(
            "invalid_policy", "current_policy must be a mapping", run_id=run_id
        )
    run = pool_view()["runs"].get(run_id)
    if run is None or not run.get("scorable"):
        raise CandidatePoolError(
            "run_not_admitted",
            f"cannot compute staleness for {run_id!r}: run is not admitted",
            run_id=run_id,
        )

    superseded_runs = _string_set(
        current_policy.get("superseded_run_ids"), field="superseded_run_ids"
    )
    if superseded_runs is not None and run_id in superseded_runs:
        return "superseded"
    lineages = {candidate["lineage_id"] for candidate in run["candidates"]}
    superseded_lineages = _string_set(
        current_policy.get("superseded_lineages"), field="superseded_lineages"
    )
    if superseded_lineages is not None and lineages & superseded_lineages:
        return "superseded"

    compatibility = current_policy.get("lineage_compatibility")
    if compatibility is not None and not isinstance(compatibility, Mapping):
        raise CandidatePoolError(
            "invalid_policy", "current_policy.lineage_compatibility must be a mapping"
        )
    if isinstance(compatibility, Mapping):
        for lineage_id in sorted(lineages):
            status = compatibility.get(lineage_id, "fresh")
            if status == "superseded":
                return "superseded"
            if status is False or status in {"stale", "incompatible"}:
                return "stale"
            if status is not True and status not in {"fresh", None}:
                raise CandidatePoolError(
                    "invalid_policy",
                    "lineage compatibility values must be fresh, stale, superseded, or boolean",
                )
    compatible_lineages = _string_set(
        current_policy.get("compatible_lineages"), field="compatible_lineages"
    )
    if compatible_lineages is not None and not lineages <= compatible_lineages:
        return "stale"

    expected = _policy_values(current_policy)
    for field in _EPOCH_FIELDS:
        if field in expected and _canonical_bytes(expected[field]) != _canonical_bytes(
            run["epoch_compat"].get(field)
        ):
            return "stale"
    return "fresh"


__all__ = [
    "CandidatePoolError",
    "HARVEST_SCHEMA_VERSION",
    "HARVESTS_DIR",
    "POOL_STATES",
    "register_run",
    "admit_run",
    "mark_state",
    "pool_view",
    "pool_ledger_anchor",
    "is_registered",
    "cross_run_search_floor",
    "harvest_receipt_sha256",
    "load_harvest_receipt",
    "load_harvest_result",
    "rebuild",
    "compute_staleness",
    "write_harvest_receipt",
    "write_harvest_result",
]
