"""Dry-run priority scoring for cross-run confirmation candidates.

Hard gates remain artifact-only and reserve-inert.  After every hard gate passes,
the soft diversity feature may load only the candidate's development/discovery
window and replay frozen formulaic specs.  This module has no import path to
confirmation capabilities, confirmation execution, or attempt-ledger writers.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from . import candidate_pool, config
from .data import client as dataclient
from .data.contract import Series
from .data_access import DataAccessAuthority, reseal_authorized_datetimes
from .corpus import (
    DEFAULT_CONFIRMATION_EPOCH_MAX_TESTS,
    provenance_checkable,
    reserve_intersects,
    validate_reserve_epoch_id,
)
from .data.granularity import infer_bars_per_year
from .pipeline.confirmation_eval import (
    canonical_expected_direction,
    discovery_effect,
    power_contract,
)
from .pipeline.execution_cost import resolve_execution_cost_frac
from .pipeline.formulaic_signal import build_module
from .strategy_family import normalize_strategy_family


DEFAULT_MIN_DISCOVERY_DSR = 0.90
DEFAULT_ABSTENTION_FLOOR = 0.0
MIN_DIVERSITY_OVERLAP = 60
SCORER_VERSION = "shadow-priority-v2"

LOG = logging.getLogger(__name__)

_ATTEMPT_NAME = re.compile(r"^(?P<sequence>[0-9]{8})-(?P<digest>[0-9a-f]{64})\.json$")
_ATTEMPT_STATUSES = frozenset(
    {"scheduled", "complete", "refused", "underpowered", "error"}
)
_FREQUENCY_FIELDS = ("frequency", "freq", "sampling_frequency", "granularity")
_GROUNDING_FIELDS = (
    "inspired_by",
    "corpus_nodes",
    "generation_parent",
    "parent_claim_id",
    "parent_id",
    "parent",
)
_MATURITY_QUALITY = {"established": 1.0, "provisional": 0.5, "seed": 0.0}
_DIVERSITY_ERRORS = (
    AttributeError,
    ImportError,
    IndexError,
    KeyError,
    OSError,
    RecursionError,
    RuntimeError,
    TypeError,
    UnicodeError,
    ValueError,
    ArithmeticError,
)


class PoolScorerError(ValueError):
    """Expected dry-run scoring refusal."""


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _read_regular_bytes(path: Path, *, label: str) -> bytes:
    try:
        if path.is_symlink() or not path.is_file():
            raise OSError(f"{label} is not a regular file")
        return path.read_bytes()
    except OSError as exc:
        raise PoolScorerError(f"{label} is missing or unreadable") from exc


def _strict_json(raw: bytes, *, label: str) -> Any:
    def reject_constant(token: str):
        raise ValueError(f"non-standard JSON constant {token}")

    def reject_duplicates(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key {key!r}")
            value[key] = item
        return value

    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise PoolScorerError(f"{label} is malformed") from exc


def _read_json_object(path: Path, *, label: str) -> tuple[dict, bytes]:
    raw = _read_regular_bytes(path, label=label)
    value = _strict_json(raw, label=label)
    if not isinstance(value, dict):
        raise PoolScorerError(f"{label} must contain a JSON object")
    return value, raw


def _read_jsonl_objects(path: Path, *, label: str) -> tuple[list[dict], bytes]:
    raw = _read_regular_bytes(path, label=label)
    if raw and not raw.endswith(b"\n"):
        raise PoolScorerError(f"{label} has a torn final record")
    rows = []
    for line_number, line in enumerate(raw.splitlines(), 1):
        value = _strict_json(line, label=f"{label} line {line_number}")
        if not isinstance(value, dict):
            raise PoolScorerError(f"{label} line {line_number} must contain an object")
        rows.append(value)
    return rows, raw


def _one_by_claim(rows: Any, *, label: str) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise PoolScorerError(f"{label} must be a list")
    out: dict[str, dict] = {}
    for row in rows:
        claim_id = row.get("claim_id") if isinstance(row, dict) else None
        if not isinstance(claim_id, str) or not claim_id or claim_id in out:
            raise PoolScorerError(f"{label} has invalid or duplicate claim identities")
        out[claim_id] = row
    return out


def _validated_epoch(epoch: Mapping[str, Any]) -> dict:
    if not isinstance(epoch, Mapping):
        raise PoolScorerError("epoch must be a mapping")
    try:
        epoch_id = validate_reserve_epoch_id(epoch.get("epoch_id"))
    except ValueError as exc:
        raise PoolScorerError(str(exc)) from exc
    start = epoch.get("start")
    end = epoch.get("end")
    if not isinstance(start, str) or not start or not isinstance(end, str) or not end:
        raise PoolScorerError(f"epoch {epoch_id!r} requires declared start and end")
    if start > end:
        raise PoolScorerError(f"epoch {epoch_id!r} start must be on or before end")
    min_effective_obs = epoch.get("min_effective_obs")
    if (
        isinstance(min_effective_obs, bool)
        or not isinstance(min_effective_obs, int)
        or min_effective_obs <= 0
    ):
        raise PoolScorerError(
            f"epoch {epoch_id!r} requires a positive integer min_effective_obs"
        )
    max_tests = epoch.get("max_tests", DEFAULT_CONFIRMATION_EPOCH_MAX_TESTS)
    if isinstance(max_tests, bool) or not isinstance(max_tests, int) or max_tests <= 0:
        raise PoolScorerError(f"epoch {epoch_id!r} requires a positive integer max_tests")
    policy = epoch.get("power_contract_epoch")
    if policy is not None and not isinstance(policy, Mapping):
        raise PoolScorerError(f"epoch {epoch_id!r} power_contract_epoch must be a mapping")
    return {**dict(epoch), "epoch_id": epoch_id, "max_tests": max_tests}


def validate_epoch(epoch: Mapping[str, Any]) -> dict:
    """Return the scorer's canonical frozen epoch policy."""
    return _validated_epoch(epoch)


def _attempt_entries(epoch_id: str) -> list[dict]:
    """Read and verify the append-only attempt history without creating or writing it."""
    directory = config.SYNTHESIS_ARCHIVES / "confirmation_attempts" / epoch_id
    if not directory.exists():
        return []
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise OSError("attempt history is not a directory")
        found = []
        with os.scandir(directory) as entries:
            for number, entry in enumerate(entries, 1):
                if number > 20_016:
                    raise PoolScorerError("confirmation attempt directory is too large")
                match = _ATTEMPT_NAME.fullmatch(entry.name)
                if match is None:
                    if Path(entry.name).suffix == ".json":
                        raise PoolScorerError(
                            "confirmation attempt filename is malformed"
                        )
                    continue
                metadata = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(metadata.st_mode):
                    raise PoolScorerError(
                        "confirmation attempt must be a regular file"
                    )
                raw = _read_regular_bytes(
                    directory / entry.name,
                    label=f"confirmation attempt {entry.name}",
                )
                digest = hashlib.sha256(raw).hexdigest()
                if digest != match.group("digest"):
                    raise PoolScorerError(
                        "confirmation attempt hash does not match its bytes"
                    )
                value = _strict_json(raw, label=f"confirmation attempt {entry.name}")
                required = {
                    "confirmation_test_id",
                    "family_key",
                    "lineage_id",
                    "epoch_id",
                    "result_status",
                }
                if (
                    not isinstance(value, dict)
                    or not required <= set(value)
                    or value.get("epoch_id") != epoch_id
                    or value.get("result_status") not in _ATTEMPT_STATUSES
                    or not isinstance(value.get("lineage_id"), str)
                    or not value["lineage_id"]
                ):
                    raise PoolScorerError(
                        "confirmation attempt has an invalid identity or status"
                    )
                found.append((int(match.group("sequence")), digest, value))
    except OSError as exc:
        raise PoolScorerError("confirmation attempt history is unreadable") from exc
    found.sort(key=lambda item: (item[0], item[1]))
    if any(sequence != expected for expected, (sequence, _digest, _value) in enumerate(found, 1)):
        raise PoolScorerError("confirmation attempt history has a gap or fork")
    return [value for _sequence, _digest, value in found]


def epoch_open_status(epoch: Mapping[str, Any]) -> dict:
    """Return read-only epoch capacity and lineage history for CLI selection."""
    validated = _validated_epoch(epoch)
    entries = _attempt_entries(validated["epoch_id"])
    scheduled_lineages = {
        item["lineage_id"]
        for item in entries
        if item.get("result_status") == "scheduled"
    }
    all_lineages = {item["lineage_id"] for item in entries}
    return {
        "epoch": validated,
        "open": len(scheduled_lineages) < validated["max_tests"],
        "scheduled_lineages": sorted(scheduled_lineages),
        "attempted_lineages": sorted(all_lineages),
        "remaining_slots": max(0, validated["max_tests"] - len(scheduled_lineages)),
    }


def _candidate_artifacts(run_id: str, candidate: dict) -> dict:
    root = config.SYNTHESIS_ARCHIVES / run_id
    try:
        manifest = candidate_pool._load_manifest(root, run_id)
    except candidate_pool.CandidatePoolError as exc:
        raise PoolScorerError(str(exc)) from exc
    if manifest.get("source_type") != "synthesized_hypothesis":
        raise PoolScorerError("manifest source_type is not confirmation-eligible")

    preregistration, preregistration_raw = _read_json_object(
        root / "pre_registration.json",
        label=f"{run_id}/pre_registration.json",
    )
    if _canonical_sha256(preregistration) != candidate.get("pre_registration_sha256"):
        raise PoolScorerError("pre-registration digest differs from the pool reference")
    anchored_preregistration = manifest.get("pre_registration_sha256")
    if (
        not isinstance(anchored_preregistration, str)
        or hashlib.sha256(preregistration_raw).hexdigest() != anchored_preregistration
    ):
        raise PoolScorerError("pre-registration bytes differ from the manifest anchor")
    if (
        preregistration.get("schema_version") != 1
        or preregistration.get("run_id") != run_id
    ):
        raise PoolScorerError("pre-registration identity does not match the run")
    preregistered = _one_by_claim(
        preregistration.get("candidates"),
        label=f"{run_id}/pre_registration.json candidates",
    )
    claim_id = candidate["claim_id"]
    frozen = preregistered.get(claim_id)
    if frozen is None:
        raise PoolScorerError("candidate is absent from pre-registration")

    pipeline_run = manifest.get("pipeline_run")
    decisions = _one_by_claim(
        pipeline_run.get("decisions") if isinstance(pipeline_run, dict) else None,
        label=f"{run_id}/manifest.pipeline_run.decisions",
    )
    decision = decisions.get(claim_id)
    if decision is None:
        raise PoolScorerError("candidate discovery decision is missing")
    decision_sha256 = _canonical_sha256(decision)
    if decision_sha256 != candidate.get("decision_sha256"):
        raise PoolScorerError("discovery decision digest differs from the pool reference")
    if decision_sha256 != frozen.get("discovery_decision_sha256"):
        raise PoolScorerError("discovery decision digest differs from pre-registration")

    shortlist, shortlist_raw = _read_json_object(
        root / "confirmation_shortlist.json",
        label=f"{run_id}/confirmation_shortlist.json",
    )
    shortlisted = _one_by_claim(
        shortlist.get("candidates"),
        label=f"{run_id}/confirmation_shortlist.json candidates",
    ).get(claim_id)
    if not isinstance(shortlisted, dict) or shortlisted.get("shortlisted") is not True:
        raise PoolScorerError("candidate is not a frozen discovery survivor")

    rows, normalized_raw = _read_jsonl_objects(
        root / "candidates.normalized.jsonl",
        label=f"{run_id}/candidates.normalized.jsonl",
    )
    row = _one_by_claim(
        rows, label=f"{run_id}/candidates.normalized.jsonl"
    ).get(claim_id)
    if row is None:
        raise PoolScorerError("normalized candidate is missing")
    spec = row.get("pipeline_spec")
    if not isinstance(spec, dict):
        raise PoolScorerError("frozen pipeline_spec is missing")
    if _canonical_sha256(spec) != frozen.get("frozen_spec_sha256"):
        raise PoolScorerError("frozen pipeline_spec digest differs from pre-registration")

    try:
        frozen_direction = canonical_expected_direction(frozen.get("expected_direction"))
        spec_direction = canonical_expected_direction(
            spec.get("confirmation_expected_direction")
        )
    except ValueError as exc:
        raise PoolScorerError(str(exc)) from exc
    if frozen_direction != spec_direction:
        raise PoolScorerError("expected direction differs from the frozen pipeline_spec")
    if discovery_effect(decision) != frozen.get("discovery_effect"):
        raise PoolScorerError("frozen discovery effect differs from the discovery decision")

    source_raw = _read_regular_bytes(root / "source.md", label=f"{run_id}/source.md")
    artifact_digests = frozen.get("artifact_digests")
    expected_artifacts = {
        "source_sha256": hashlib.sha256(source_raw).hexdigest(),
        "normalized_candidates_sha256": hashlib.sha256(normalized_raw).hexdigest(),
        "confirmation_shortlist_sha256": hashlib.sha256(shortlist_raw).hexdigest(),
        "normalized_candidate_sha256": _canonical_sha256(row),
    }
    if not isinstance(artifact_digests, dict) or any(
        artifact_digests.get(name) != digest
        for name, digest in expected_artifacts.items()
    ):
        raise PoolScorerError("frozen source or candidate artifact digest diverged")

    return {
        "root": root,
        "manifest": manifest,
        "pre_registration": frozen,
        "decision": decision,
        "row": row,
        "spec": spec,
        "direction": frozen_direction,
    }


def _approved_graduation_rows() -> dict[tuple[str, str], dict]:
    """Return human-approved confirmation-graduation queue rows, fail-soft."""
    if not config.REVIEW_QUEUE.exists():
        return {}
    try:
        rows, _raw = _read_jsonl_objects(
            config.REVIEW_QUEUE,
            label="review_queue.jsonl",
        )
    except _DIVERSITY_ERRORS as exc:
        LOG.warning("marginal-diversity book skipped unreadable review queue: %s", exc)
        return {}

    approved: dict[tuple[str, str], dict] = {}
    for row in rows:
        run_id = row.get("run_id")
        claim_id = row.get("claim_id")
        if (
            row.get("proposal_kind") != "confirmation_graduation"
            or row.get("verdict") != "research-supported"
            or row.get("status") != "approved"
            or not isinstance(run_id, str)
            or not run_id
            or not isinstance(claim_id, str)
            or not claim_id
        ):
            continue
        approved.setdefault((run_id, claim_id), row)
    return approved


def _graduation_record_is_approved(
    record: Mapping[str, Any],
    approval: Mapping[str, Any] | None,
) -> bool:
    if approval is not None:
        return True
    # Forward-compatible support for a later graduation schema that persists
    # the human P9 disposition into the immutable graduation projection itself.
    disposition = str(
        record.get("p9_status") or record.get("disposition") or record.get("status") or ""
    ).strip().lower()
    return (
        record.get("verdict") == "research-supported"
        and disposition in {"approved", "graduated", "p9_approved"}
    )


def _book_member_artifacts(
    root: Path,
    *,
    run_id: str,
    claim_id: str,
    epoch_id: str,
    graduation: Mapping[str, Any],
    graduation_raw: bytes,
    approval: Mapping[str, Any] | None,
) -> dict:
    """Load one confirmed member from frozen run artifacts."""
    try:
        manifest = candidate_pool._load_manifest(root, run_id, action="score diversity")
    except candidate_pool.CandidatePoolError as exc:
        raise PoolScorerError(str(exc)) from exc
    if manifest.get("source_type") != "synthesized_hypothesis":
        raise PoolScorerError("confirmed member source_type is not formulaic-eligible")
    graduation_digest = hashlib.sha256(graduation_raw).hexdigest()
    if manifest.get("graduation_sha256") != graduation_digest:
        raise PoolScorerError("graduation bytes differ from the immutable manifest anchor")

    preregistration, preregistration_raw = _read_json_object(
        root / "pre_registration.json",
        label=f"{run_id}/pre_registration.json",
    )
    preregistration_digest = hashlib.sha256(preregistration_raw).hexdigest()
    if (
        graduation.get("pre_registration_sha256") != preregistration_digest
        or manifest.get("pre_registration_sha256") != preregistration_digest
    ):
        raise PoolScorerError("confirmed member pre-registration anchor diverged")
    if (
        preregistration.get("schema_version") != 1
        or preregistration.get("run_id") != run_id
    ):
        raise PoolScorerError("confirmed member pre-registration identity diverged")
    preregistered = _one_by_claim(
        preregistration.get("candidates"),
        label=f"{run_id}/pre_registration.json candidates",
    )
    frozen = preregistered.get(claim_id)
    if frozen is None:
        raise PoolScorerError("confirmed member is absent from pre-registration")

    rows, normalized_raw = _read_jsonl_objects(
        root / "candidates.normalized.jsonl",
        label=f"{run_id}/candidates.normalized.jsonl",
    )
    row = _one_by_claim(
        rows,
        label=f"{run_id}/candidates.normalized.jsonl",
    ).get(claim_id)
    if row is None:
        raise PoolScorerError("confirmed member normalized candidate is missing")
    embedded_spec = frozen.get("pipeline_spec")
    spec = embedded_spec if isinstance(embedded_spec, dict) else row.get("pipeline_spec")
    if not isinstance(spec, dict):
        raise PoolScorerError("confirmed member frozen pipeline_spec is missing")
    if _canonical_sha256(spec) != frozen.get("frozen_spec_sha256"):
        raise PoolScorerError("confirmed member frozen pipeline_spec digest diverged")

    artifact_digests = frozen.get("artifact_digests")
    if not isinstance(artifact_digests, Mapping):
        raise PoolScorerError("confirmed member artifact digests are missing")
    if artifact_digests.get("normalized_candidates_sha256") != hashlib.sha256(
        normalized_raw
    ).hexdigest():
        raise PoolScorerError("confirmed member normalized artifact digest diverged")
    if artifact_digests.get("normalized_candidate_sha256") != _canonical_sha256(row):
        raise PoolScorerError("confirmed member candidate digest diverged")

    if approval is not None:
        for field, actual in (
            ("pre_registration_sha256", preregistration_digest),
            ("frozen_spec_sha256", frozen.get("frozen_spec_sha256")),
        ):
            declared = approval.get(field)
            if declared is not None and declared != actual:
                raise PoolScorerError(
                    f"approved graduation {field} differs from frozen artifacts"
                )
        declared_epoch = approval.get("epoch_id")
        if declared_epoch is not None and declared_epoch != epoch_id:
            raise PoolScorerError("approved graduation epoch differs from book member")

    return {
        "run_id": run_id,
        "claim_id": claim_id,
        "epoch_id": epoch_id,
        "pre_registration_sha256": preregistration_digest,
        "frozen_spec_sha256": frozen.get("frozen_spec_sha256"),
        "row": row,
        "spec": spec,
    }


def _confirmed_book_snapshot(target_epoch_id: str) -> dict:
    """Freeze P9-approved members from epochs disjoint from the target epoch."""
    approved = _approved_graduation_rows()
    members: list[dict] = []
    archives = config.SYNTHESIS_ARCHIVES
    if not archives.exists():
        return {"members": [], "sha256": _canonical_sha256([])}
    try:
        roots = sorted(
            (
                Path(entry.path)
                for entry in os.scandir(archives)
                if entry.is_dir(follow_symlinks=False)
            ),
            key=lambda path: path.name,
        )
    except OSError as exc:
        LOG.warning("marginal-diversity confirmed-book scan failed: %s", exc)
        return {"members": [], "sha256": _canonical_sha256([])}

    for root in roots:
        graduation_path = root / "graduation.json"
        if not graduation_path.exists():
            continue
        run_id = root.name
        try:
            graduation, graduation_raw = _read_json_object(
                graduation_path,
                label=f"{run_id}/graduation.json",
            )
            if graduation.get("run_id") != run_id:
                raise PoolScorerError("graduation run identity diverged")
            records = graduation.get("candidates")
            if not isinstance(records, list):
                raise PoolScorerError("graduation candidates must be a list")
        except _DIVERSITY_ERRORS as exc:
            LOG.warning(
                "marginal-diversity skipped malformed confirmed run %s: %s",
                run_id,
                exc,
            )
            continue
        for record in records:
            try:
                if not isinstance(record, Mapping):
                    raise PoolScorerError("graduation candidate is malformed")
                claim_id = record.get("claim_id")
                if not isinstance(claim_id, str) or not claim_id:
                    raise PoolScorerError("graduation candidate identity is malformed")
                approval = approved.get((run_id, claim_id))
                if not _graduation_record_is_approved(record, approval):
                    continue
                if (
                    record.get("confirmation_status") not in (None, "confirmed")
                    or record.get("disposition") == "not_graduated"
                ):
                    continue
                epoch_id = (
                    approval.get("epoch_id")
                    if approval is not None
                    else record.get("epoch_id")
                    or record.get("confirmation_epoch_id")
                )
                if not isinstance(epoch_id, str) or not epoch_id:
                    raise PoolScorerError("confirmed member epoch_id is missing")
                if epoch_id == target_epoch_id:
                    continue
                members.append(
                    _book_member_artifacts(
                        root,
                        run_id=run_id,
                        claim_id=claim_id,
                        epoch_id=epoch_id,
                        graduation=graduation,
                        graduation_raw=graduation_raw,
                        approval=approval,
                    )
                )
            except _DIVERSITY_ERRORS as exc:
                LOG.warning(
                    "marginal-diversity skipped malformed confirmed member %s/%s: %s",
                    run_id,
                    (
                        record.get("claim_id")
                        if isinstance(record, Mapping)
                        else "unknown"
                    ),
                    exc,
                )

    members.sort(key=lambda item: (item["epoch_id"], item["claim_id"], item["run_id"]))
    identity = [
        {
            "run_id": item["run_id"],
            "claim_id": item["claim_id"],
            "epoch_id": item["epoch_id"],
            "pre_registration_sha256": item["pre_registration_sha256"],
            "frozen_spec_sha256": item["frozen_spec_sha256"],
        }
        for item in members
    ]
    return {"members": members, "sha256": _canonical_sha256(identity)}


def _discovery_periods(provenance: Any) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not isinstance(provenance, Mapping):
        raise PoolScorerError("candidate discovery provenance is missing")
    raw_periods = provenance.get("periods")
    if not isinstance(raw_periods, list) or not raw_periods:
        raise PoolScorerError("candidate discovery periods are missing")
    periods = []
    for raw in raw_periods:
        if not isinstance(raw, Mapping):
            raise PoolScorerError("candidate discovery period is malformed")
        start = pd.Timestamp(raw.get("start"), tz="UTC")
        end = pd.Timestamp(raw.get("end"), tz="UTC")
        if start > end:
            raise PoolScorerError("candidate discovery period is reversed")
        periods.append((start, end))
    return sorted(set(periods), key=lambda item: (item[0], item[1]))


def _restrict_to_discovery_periods(bundle: Any, periods) -> Any:
    restricted = {}
    series_map = getattr(bundle, "series", {})
    items = (
        dict.items(series_map)
        if isinstance(series_map, dict)
        else series_map.items()
    )
    for name, item in items:
        data = getattr(item, "data", None)
        if not isinstance(item, Series) or not isinstance(data, pd.Series):
            restricted[name] = item
            continue
        index = data.index
        if not isinstance(index, pd.DatetimeIndex):
            raise PoolScorerError(f"discovery series {name!r} has no DatetimeIndex")
        normalized = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
        mask = np.zeros(len(normalized), dtype=bool)
        for start, end in periods:
            mask |= np.asarray((normalized >= start) & (normalized <= end))
        sliced = data.copy()
        if not normalized.equals(index):
            sliced.index = normalized
        restricted[name] = replace(item, data=sliced.loc[mask].copy())
    bundle.series = restricted
    return bundle


def _replay_claim(row: Mapping[str, Any], spec: Mapping[str, Any]) -> SimpleNamespace:
    raw = row.get("raw") if isinstance(row.get("raw"), Mapping) else {}
    return SimpleNamespace(
        claim_id=str(row.get("claim_id") or "unknown"),
        statement=str(raw.get("statement") or ""),
        mechanism=str(raw.get("mechanism") or ""),
        applicable_strategy_class=str(
            spec.get("strategy_class") or raw.get("strategy_class") or "formulaic_signal"
        ),
        data_provenance=dict(row.get("data_provenance") or {}),
    )


def _replay_net(
    bundle: Any,
    *,
    row: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> pd.Series | None:
    if spec.get("claim_type") != "formulaic_signal":
        return None
    claim = _replay_claim(row, spec)
    cost_frac, _provenance = resolve_execution_cost_frac(claim)
    result = build_module(dict(spec), claim).run(bundle, claim, cost_frac)
    net = result.get("net") if isinstance(result, Mapping) and result.get("ok") is True else None
    if not isinstance(net, pd.Series) or not isinstance(net.index, pd.DatetimeIndex):
        return None
    clean = pd.to_numeric(net, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = clean[~clean.index.duplicated(keep="first")].sort_index().dropna()
    return clean if not clean.empty else None


def _marginal_diversity(artifacts: dict, book_snapshot: Mapping[str, Any]) -> dict:
    """Replay one gate-passing candidate against a frozen disjoint-epoch book."""
    zero = {
        "marginal_diversity": 0.0,
        "max_correlated_book_member": None,
    }
    members = book_snapshot.get("members")
    if not isinstance(members, list) or not members:
        return zero
    provenance = artifacts["row"].get("data_provenance")
    try:
        if reserve_intersects(
            provenance if isinstance(provenance, dict) else {},
            config.CONFIRMATION_RESERVE,
        ):
            return zero
        periods = _discovery_periods(provenance)
        start = periods[0][0].date().isoformat()
        end = max(period[1] for period in periods).date().isoformat()
        authority = DataAccessAuthority.development()
        bundle = dataclient.fetch_bundle(start=start, end=end, access=authority)
        if getattr(bundle, "data_access_mode", None) != "development":
            raise PoolScorerError("diversity replay did not receive a development bundle")
        if tuple(map(str, getattr(bundle, "requested_window", ()))) != (start, end):
            raise PoolScorerError("diversity loader returned the wrong discovery window")
        for name, item in getattr(bundle, "series", {}).items():
            data = getattr(item, "data", None)
            if isinstance(data, pd.Series):
                reseal_authorized_datetimes(
                    data.index,
                    authority,
                    label=f"diversity discovery series {name!r}",
                )
        bundle = _restrict_to_discovery_periods(bundle, periods)
        candidate_net = _replay_net(
            bundle,
            row=artifacts["row"],
            spec=artifacts["spec"],
        )
        if candidate_net is None:
            return zero
    except _DIVERSITY_ERRORS as exc:
        LOG.warning(
            "marginal-diversity candidate replay failed for %s: %s",
            artifacts["row"].get("claim_id"),
            exc,
        )
        return zero

    measured = []
    for member in members:
        try:
            book_net = _replay_net(
                bundle,
                row=member["row"],
                spec=member["spec"],
            )
            if book_net is None:
                continue
            aligned = pd.concat(
                [candidate_net.rename("candidate"), book_net.rename("book")],
                axis=1,
                join="inner",
            ).replace([np.inf, -np.inf], np.nan).dropna()
            if len(aligned) < MIN_DIVERSITY_OVERLAP:
                continue
            correlation = _finite(aligned["candidate"].corr(aligned["book"]))
            if correlation is None:
                continue
            measured.append(
                {
                    "run_id": member["run_id"],
                    "claim_id": member["claim_id"],
                    "epoch_id": member["epoch_id"],
                    "abs_correlation": min(1.0, abs(correlation)),
                    "overlap_bars": int(len(aligned)),
                }
            )
        except _DIVERSITY_ERRORS as exc:
            LOG.warning(
                "marginal-diversity replay skipped book member %s: %s",
                member.get("claim_id") if isinstance(member, Mapping) else "unknown",
                exc,
            )
    if not measured:
        return zero
    # ``members`` and therefore ``measured`` are already stable-sorted; max()
    # retains the first item on an exact correlation tie.
    maximum = max(measured, key=lambda item: item["abs_correlation"])
    return {
        "marginal_diversity": round(
            max(0.0, min(1.0, 1.0 - maximum["abs_correlation"])),
            12,
        ),
        "max_correlated_book_member": maximum,
    }


def _discovery_dsr(decision: Mapping[str, Any]) -> float | None:
    direct = _finite(decision.get("dsr"))
    if direct is not None:
        return direct
    metrics = decision.get("metrics")
    return _finite(metrics.get("dsr")) if isinstance(metrics, Mapping) else None


def _direction_value(direction: str) -> int | None:
    if direction == "positive":
        return 1
    if direction == "negative":
        return -1
    return None


def _frequency_values(value: Any, *, depth: int = 0) -> list[str]:
    if depth > 8:
        return []
    frequencies: list[str] = []
    if isinstance(value, Mapping):
        for field in _FREQUENCY_FIELDS:
            raw = value.get(field)
            if isinstance(raw, str) and raw.strip():
                frequencies.append(raw.strip().lower())
        for child in value.values():
            frequencies.extend(_frequency_values(child, depth=depth + 1))
    elif isinstance(value, (list, tuple)):
        for child in value:
            frequencies.extend(_frequency_values(child, depth=depth + 1))
    return frequencies


def _frequency_index(value: str) -> pd.DatetimeIndex | None:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "annual": "YS",
        "yearly": "YS",
        "1y": "YS",
        "monthly": "MS",
        "month": "MS",
        "1m": "MS",
        "weekly": "7D",
        "week": "7D",
        "1w": "7D",
        "daily": "D",
        "day": "D",
        "1d": "D",
        "business_daily": "B",
        "trading_daily": "B",
        "hourly": "h",
        "hour": "h",
        "1h": "h",
    }
    frequency = aliases.get(normalized, value)
    try:
        return pd.date_range("2020-01-01", periods=4, freq=frequency)
    except (TypeError, ValueError, OverflowError):
        return None


def _declared_bars_per_year(frozen: dict, row: dict, spec: dict) -> float | None:
    frequencies = _frequency_values(
        [frozen.get("execution_contract"), spec, row.get("data_provenance")]
    )
    rounded_bars = set()
    for frequency in frequencies:
        index = _frequency_index(frequency)
        inferred = infer_bars_per_year(index) if index is not None else None
        if inferred is not None:
            rounded_bars.add(round(float(inferred), 12))
    if len(rounded_bars) != 1:
        return None
    return next(iter(rounded_bars))


def _executor_error(spec: Any) -> str | None:
    if not isinstance(spec, dict):
        return "frozen pipeline_spec is missing"
    if spec.get("claim_type") != "formulaic_signal":
        return "pipeline_spec claim_type is not formulaic_signal"
    for field in ("signal", "trade_series"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            return f"pipeline_spec {field} is missing"
    position_map = spec.get("position_map", "sign")
    if (
        not isinstance(position_map, str)
        or position_map.strip().lower() not in {"sign", "zscore_clip"}
    ):
        return "pipeline_spec position_map is unsupported"
    return None


def _grounding_refs(ancestry: Any) -> tuple[list[str], str | None]:
    if not isinstance(ancestry, Mapping):
        return [], "ancestry_inputs is not a mapping"
    refs = []
    for field in _GROUNDING_FIELDS:
        value = ancestry.get(field)
        if value in (None, "", []):
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        if not values or any(not isinstance(item, str) or not item.strip() for item in values):
            return [], f"ancestry_inputs.{field} is malformed"
        refs.extend(item.strip() for item in values)
    return sorted(set(refs)), None


def _grounding_quality(frozen: dict, row: dict) -> float:
    ancestry = frozen.get("ancestry_inputs")
    for container in (
        frozen,
        ancestry if isinstance(ancestry, Mapping) else {},
        row,
        row.get("raw") if isinstance(row.get("raw"), Mapping) else {},
    ):
        quality = _finite(container.get("grounding_quality"))
        if quality is not None and 0.0 <= quality <= 1.0:
            return quality
    maturity = row.get("source_maturity")
    if not isinstance(maturity, str):
        provenance = row.get("data_provenance")
        maturity = (
            provenance.get("source_maturity")
            if isinstance(provenance, Mapping)
            else None
        )
    return _MATURITY_QUALITY.get(str(maturity or "").strip().lower(), 0.0)


def _gate(passed: bool, reason: str, **details: Any) -> dict:
    return {"passed": bool(passed), "reason": reason, **details}


def _resolved_threshold(
    explicit: float | None,
    epoch: Mapping[str, Any],
    field: str,
    default: float,
) -> float:
    policy = epoch.get("power_contract_epoch")
    policy_value = policy.get(field) if isinstance(policy, Mapping) else None
    chosen = explicit if explicit is not None else policy_value
    value = _finite(default if chosen is None else chosen)
    if value is None:
        raise PoolScorerError(f"{field} must be finite")
    return value


def hard_gate_candidate(
    epoch,
    *,
    run_id: str,
    claim_id: str,
    expected_lineage_id: str | None = None,
    confirmability_headroom: float = 0.8,
) -> dict:
    """Re-check one frozen candidate's integrity and live eligibility without ranking.

    This is the spend-time seam for an already-frozen pool recommendation.  It
    deliberately does not compute discovery soft features, scores, rank keys, or
    compare the candidate with any peer.
    """
    validated_epoch = _validated_epoch(epoch)
    headroom = _finite(confirmability_headroom)
    if headroom is None or not 0.0 < headroom <= 1.0:
        raise PoolScorerError("confirmability_headroom must be in (0, 1]")

    try:
        rebuilt = candidate_pool.rebuild()
    except candidate_pool.CandidatePoolError as exc:
        raise PoolScorerError(str(exc)) from exc
    view = rebuilt["view"]
    run = view["runs"].get(run_id)
    if not isinstance(run, dict) or not run.get("scorable"):
        raise PoolScorerError(
            f"selected run {run_id!r} is not admitted and scorable"
        )
    matches = [
        candidate
        for candidate in run.get("candidates", [])
        if candidate.get("claim_id") == claim_id
    ]
    if len(matches) != 1:
        raise PoolScorerError(
            f"selected candidate {claim_id!r} is absent or duplicated in run {run_id!r}"
        )
    candidate = matches[0]
    lineage_id = candidate["lineage_id"]
    if expected_lineage_id is not None and lineage_id != expected_lineage_id:
        raise PoolScorerError("selected candidate lineage differs from the harvest receipt")

    drifted = {
        (item.get("run_id"), item.get("claim_id"))
        for item in rebuilt.get("drift", [])
    }
    gates: dict[str, dict] = {}
    artifacts = None
    integrity_reason = "ok"
    integrity_detail = None
    if (run_id, claim_id) in drifted:
        integrity_reason = "artifact_drift"
    else:
        try:
            artifacts = _candidate_artifacts(run_id, candidate)
        except (
            PoolScorerError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            UnicodeError,
        ) as exc:
            integrity_reason = "canonical_prereg_integrity_failed"
            integrity_detail = (
                str(exc)[:500] or "canonical pre-registration cannot be verified"
            )
    gates["canonical_prereg_integrity"] = _gate(
        artifacts is not None,
        integrity_reason,
        detail=integrity_detail,
    )

    decision = artifacts["decision"] if artifacts is not None else {}
    frozen = artifacts["pre_registration"] if artifacts is not None else {}
    row = artifacts["row"] if artifacts is not None else {}
    spec = artifacts["spec"] if artifacts is not None else {}
    direction = artifacts["direction"] if artifacts is not None else None
    bars_per_year = (
        _declared_bars_per_year(frozen, row, spec)
        if artifacts is not None
        else None
    )
    contract = None
    if bars_per_year is not None and direction is not None:
        try:
            contract = power_contract(
                decision,
                bars_per_year,
                _direction_value(direction),
                validated_epoch,
            )
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            contract = None
    required_n = contract.get("required_n") if isinstance(contract, dict) else None
    limit = headroom * validated_epoch["min_effective_obs"]
    confirmability_passed = isinstance(required_n, int) and required_n <= limit
    gates["confirmability_power"] = _gate(
        confirmability_passed,
        (
            "ok"
            if confirmability_passed
            else (
                "confirmability_indeterminate"
                if required_n is None
                else "required_n_exceeds_confirmability_headroom"
            )
        ),
        required_n=required_n,
        max_required_n=limit,
        bars_per_year=bars_per_year,
        power_contract=contract,
    )

    epoch_status = epoch_open_status(validated_epoch)
    attempted_lineages = set(epoch_status["attempted_lineages"])
    state_used_lineages = {
        item["lineage_id"]
        for pool_run in view["runs"].values()
        if pool_run.get("state") in {"selected", "attempted"}
        for item in pool_run.get("candidates", [])
    }
    eligibility_failures = []
    if run.get("state") != "fresh":
        eligibility_failures.append("pool_state_not_fresh")
    if not epoch_status["open"]:
        eligibility_failures.append("epoch_exhausted")
    if lineage_id in attempted_lineages | state_used_lineages:
        eligibility_failures.append("lineage_already_attempted_or_selected")
    if direction not in {"positive", "negative", "two_sided"}:
        eligibility_failures.append("expected_direction_not_explicit")
    executor_error = _executor_error(spec)
    if executor_error is not None:
        eligibility_failures.append("unsupported_executor")
    manifest = artifacts.get("manifest", {}) if artifacts is not None else {}
    if manifest.get("source_type") != "synthesized_hypothesis":
        eligibility_failures.append("source_type_not_confirmation_eligible")
    provenance = row.get("data_provenance")
    try:
        firewall_ok = (
            isinstance(provenance, dict)
            and provenance_checkable(
                provenance, {"epochs": [validated_epoch]}, require_power=False
            )
            and not reserve_intersects(provenance, {"epochs": [validated_epoch]})
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        firewall_ok = False
    if not firewall_ok:
        eligibility_failures.append("confirmation_firewall_ineligible")
    gates["epoch_lineage_eligibility"] = _gate(
        not eligibility_failures,
        eligibility_failures[0] if eligibility_failures else "ok",
        failures=eligibility_failures,
        remaining_slots=epoch_status["remaining_slots"],
        executor_detail=executor_error,
    )

    normalized_family = normalize_strategy_family(frozen.get("declared_family"))
    refs, grounding_error = _grounding_refs(frozen.get("ancestry_inputs"))
    grounding_failures = []
    if normalized_family is None:
        grounding_failures.append("declared_family_missing_or_invalid")
    if grounding_error is not None:
        grounding_failures.append("grounding_provenance_malformed")
    elif not refs:
        grounding_failures.append("grounding_provenance_missing")
    gates["grounding_presence"] = _gate(
        not grounding_failures,
        grounding_failures[0] if grounding_failures else "ok",
        failures=grounding_failures,
        family=normalized_family,
        ancestry_refs=refs,
    )
    return {
        "run_id": run_id,
        "claim_id": claim_id,
        "lineage_id": lineage_id,
        "passed": all(item["passed"] for item in gates.values()),
        "gates": gates,
    }


def score_pool(
    epoch,
    *,
    min_discovery_dsr=None,
    confirmability_headroom=0.8,
    abstention_floor=None,
) -> dict:
    """Gate, rank, and optionally recommend one fresh pooled candidate.

    The result is advisory only.  This function has no code path that can mint
    confirmation authority, load reserve observations, execute confirmation, or
    append to an attempt ledger.
    """
    validated_epoch = _validated_epoch(epoch)
    minimum_dsr = _resolved_threshold(
        min_discovery_dsr,
        validated_epoch,
        "min_discovery_dsr",
        DEFAULT_MIN_DISCOVERY_DSR,
    )
    abstain_below = _resolved_threshold(
        abstention_floor,
        validated_epoch,
        "abstention_floor",
        DEFAULT_ABSTENTION_FLOOR,
    )
    headroom = _finite(confirmability_headroom)
    if headroom is None or not 0.0 < headroom <= 1.0:
        raise PoolScorerError("confirmability_headroom must be in (0, 1]")

    try:
        rebuilt = candidate_pool.rebuild()
    except candidate_pool.CandidatePoolError as exc:
        raise PoolScorerError(str(exc)) from exc
    view = rebuilt["view"]
    book_snapshot = _confirmed_book_snapshot(validated_epoch["epoch_id"])
    drifted = {
        (item.get("run_id"), item.get("claim_id"))
        for item in rebuilt.get("drift", [])
    }
    epoch_status = epoch_open_status(validated_epoch)
    attempted_lineages = set(epoch_status["attempted_lineages"])
    state_used_lineages = {
        candidate["lineage_id"]
        for run in view["runs"].values()
        if run.get("state") in {"selected", "attempted"}
        for candidate in run.get("candidates", [])
    }
    unavailable_lineages = attempted_lineages | state_used_lineages
    limit = headroom * validated_epoch["min_effective_obs"]

    scored = []
    for run_id, run in view["runs"].items():
        if run.get("state") != "fresh":
            continue
        for candidate in run.get("candidates", []):
            claim_id = candidate["claim_id"]
            lineage_id = candidate["lineage_id"]
            gates: dict[str, dict] = {}
            artifacts = None
            integrity_reason = "ok"
            integrity_detail = None
            if (run_id, claim_id) in drifted:
                integrity_reason = "artifact_drift"
            else:
                try:
                    artifacts = _candidate_artifacts(run_id, candidate)
                except (
                    PoolScorerError,
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    RecursionError,
                    UnicodeError,
                ) as exc:
                    integrity_reason = "canonical_prereg_integrity_failed"
                    integrity_detail = (
                        str(exc)[:500]
                        or "canonical pre-registration cannot be verified"
                    )
            gates["canonical_prereg_integrity"] = _gate(
                artifacts is not None,
                integrity_reason,
                detail=integrity_detail,
            )

            decision = artifacts["decision"] if artifacts is not None else {}
            frozen = artifacts["pre_registration"] if artifacts is not None else {}
            row = artifacts["row"] if artifacts is not None else {}
            spec = artifacts["spec"] if artifacts is not None else {}
            direction = artifacts["direction"] if artifacts is not None else None
            dsr = _discovery_dsr(decision)
            effect = discovery_effect(decision) if isinstance(decision, dict) else None
            positive_effect = (
                isinstance(effect, dict)
                and (_finite(effect.get("value")) or 0.0) > 0.0
            )
            if dsr is None:
                evidence_reason = "discovery_dsr_indeterminate"
            elif not positive_effect:
                evidence_reason = "no_positive_frozen_discovery_effect"
            elif dsr < minimum_dsr:
                evidence_reason = "discovery_dsr_below_floor"
            else:
                evidence_reason = "ok"
            evidence_passed = (
                dsr is not None and positive_effect and dsr >= minimum_dsr
            )
            gates["discovery_evidence_floor"] = _gate(
                evidence_passed,
                evidence_reason,
                discovery_dsr=dsr,
                min_discovery_dsr=minimum_dsr,
            )

            bars_per_year = (
                _declared_bars_per_year(frozen, row, spec)
                if artifacts is not None
                else None
            )
            contract = None
            if bars_per_year is not None and direction is not None:
                try:
                    contract = power_contract(
                        decision,
                        bars_per_year,
                        _direction_value(direction),
                        validated_epoch,
                    )
                except (TypeError, ValueError, OverflowError, ZeroDivisionError):
                    contract = None
            required_n = (
                contract.get("required_n") if isinstance(contract, dict) else None
            )
            confirmability_passed = (
                isinstance(required_n, int) and required_n <= limit
            )
            confirmability_reason = (
                "ok"
                if confirmability_passed
                else (
                    "confirmability_indeterminate"
                    if required_n is None
                    else "required_n_exceeds_confirmability_headroom"
                )
            )
            gates["confirmability_power"] = _gate(
                confirmability_passed,
                confirmability_reason,
                required_n=required_n,
                max_required_n=limit,
                bars_per_year=bars_per_year,
                power_contract=contract,
            )

            eligibility_failures = []
            if not epoch_status["open"]:
                eligibility_failures.append("epoch_exhausted")
            if lineage_id in unavailable_lineages:
                eligibility_failures.append("lineage_already_attempted_or_selected")
            if direction not in {"positive", "negative", "two_sided"}:
                eligibility_failures.append("expected_direction_not_explicit")
            executor_error = _executor_error(spec)
            if executor_error is not None:
                eligibility_failures.append("unsupported_executor")
            manifest = artifacts.get("manifest", {}) if artifacts is not None else {}
            if manifest.get("source_type") != "synthesized_hypothesis":
                eligibility_failures.append("source_type_not_confirmation_eligible")
            provenance = row.get("data_provenance")
            try:
                firewall_ok = (
                    isinstance(provenance, dict)
                    and provenance_checkable(
                        provenance, {"epochs": [validated_epoch]}, require_power=False
                    )
                    and not reserve_intersects(
                        provenance, {"epochs": [validated_epoch]}
                    )
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                firewall_ok = False
            if not firewall_ok:
                eligibility_failures.append("confirmation_firewall_ineligible")
            gates["epoch_lineage_eligibility"] = _gate(
                not eligibility_failures,
                eligibility_failures[0] if eligibility_failures else "ok",
                failures=eligibility_failures,
                remaining_slots=epoch_status["remaining_slots"],
                executor_detail=executor_error,
            )

            family = frozen.get("declared_family")
            normalized_family = normalize_strategy_family(family)
            refs, grounding_error = _grounding_refs(
                frozen.get("ancestry_inputs")
            )
            grounding_failures = []
            if normalized_family is None:
                grounding_failures.append("declared_family_missing_or_invalid")
            if grounding_error is not None:
                grounding_failures.append("grounding_provenance_malformed")
            elif not refs:
                grounding_failures.append("grounding_provenance_missing")
            gates["grounding_presence"] = _gate(
                not grounding_failures,
                grounding_failures[0] if grounding_failures else "ok",
                failures=grounding_failures,
                family=normalized_family,
                ancestry_refs=refs,
            )

            duplicate = lineage_id in unavailable_lineages
            gates["lineage_non_duplicate"] = _gate(
                not duplicate,
                "lineage_already_confirmed_or_attempted" if duplicate else "ok",
            )

            passed = all(item["passed"] for item in gates.values())
            excess_dsr = (
                max(0.0, dsr - minimum_dsr)
                if dsr is not None
                else None
            )
            power_margin = (
                limit - required_n if isinstance(required_n, int) else None
            )
            quality = _grounding_quality(frozen, row) if artifacts is not None else 0.0
            normalized_power_margin = (
                max(0.0, power_margin) / max(1.0, limit)
                if power_margin is not None
                else None
            )
            diversity = (
                _marginal_diversity(artifacts, book_snapshot)
                if passed and artifacts is not None
                else {
                    "marginal_diversity": 0.0,
                    "max_correlated_book_member": None,
                }
            )
            score = {
                "excess_discovery_dsr": excess_dsr,
                "power_margin": power_margin,
                "grounding_quality": quality,
                "normalized_power_margin": normalized_power_margin,
                "marginal_diversity": diversity["marginal_diversity"],
                "weights": {
                    "excess_discovery_dsr": 1.0,
                    "normalized_power_margin": 1.0,
                    "grounding_quality": 1.0,
                    "marginal_diversity": 1.0,
                },
            }
            rank_key = (
                round(
                    excess_dsr
                    + normalized_power_margin
                    + quality
                    + diversity["marginal_diversity"],
                    12,
                )
                if passed
                and excess_dsr is not None
                and normalized_power_margin is not None
                else None
            )
            scored.append(
                {
                    "claim_id": claim_id,
                    "run_id": run_id,
                    "lineage_id": lineage_id,
                    "gates": gates,
                    "passed": passed,
                    "score": score,
                    "max_correlated_book_member": diversity[
                        "max_correlated_book_member"
                    ],
                    "rank_key": rank_key,
                }
            )

    ranked = sorted(
        (item for item in scored if item["passed"]),
        key=lambda item: (-item["rank_key"], item["claim_id"], item["run_id"]),
    )
    recommendation = None
    if ranked and ranked[0]["rank_key"] >= abstain_below:
        top = ranked[0]
        recommendation = {
            "claim_id": top["claim_id"],
            "run_id": top["run_id"],
            "lineage_id": top["lineage_id"],
            "score": top["score"],
            "max_correlated_book_member": top["max_correlated_book_member"],
            "rank_key": top["rank_key"],
        }
    return {
        "epoch_id": validated_epoch["epoch_id"],
        "scorer_version": SCORER_VERSION,
        "policy": {
            "min_discovery_dsr": minimum_dsr,
            "confirmability_headroom": headroom,
            "abstention_floor": abstain_below,
        },
        "confirmed_book_snapshot_sha256": book_snapshot["sha256"],
        "scored": scored,
        "ranked": ranked,
        "abstained": recommendation is None,
        "recommendation": recommendation,
    }


__all__ = [
    "DEFAULT_ABSTENTION_FLOOR",
    "DEFAULT_MIN_DISCOVERY_DSR",
    "PoolScorerError",
    "SCORER_VERSION",
    "epoch_open_status",
    "hard_gate_candidate",
    "score_pool",
    "validate_epoch",
]
