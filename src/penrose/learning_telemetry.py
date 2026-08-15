"""Advisory grounding-exposure telemetry and closed-loop calibration schema.

Authoritative exposure events are content-addressed immutable records derived from frozen
generation artifacts.  The dashboard telemetry file is a disposable projection.  Neither this
module nor either store is imported by grounding selection, candidate ranking, admission, or
verdict code.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import storage
from .decisions_io import latest_live_decisions
from .runtime import RuntimeContext


LOG = logging.getLogger(__name__)
EVENT_SCHEMA_VERSION = 1
TELEMETRY_SCHEMA_VERSION = 1
ARM_SCHEMA_VERSION = 1
CALIBRATION_SCHEMA_VERSION = 1
CALIBRATION_MIN_GROUP_N = 100
EXPOSURE_STAGES = ("retrieved", "cited", "grounded", "tested")
ARM_TYPES = frozenset({"grounded", "ungrounded_control", "lexical_control"})
TESTED_VERDICTS = frozenset({"kill", "underpowered", "watch", "research-supported"})
SURVIVOR_VERDICTS = frozenset({"watch", "research-supported"})


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _content_hash(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def create_arm_registration(
    *,
    experiment_id: str,
    arm_id: str,
    arm_type: str,
    paired_run_id: str | None = None,
) -> dict[str, Any]:
    """Create a registration-only arm tag; it deliberately changes no generation behavior."""
    registration = {
        "schema_version": ARM_SCHEMA_VERSION,
        "experiment_id": str(experiment_id).strip(),
        "arm_id": str(arm_id).strip(),
        "arm_type": str(arm_type).strip(),
        "paired_run_id": str(paired_run_id).strip() if paired_run_id else None,
        "execution_mode": "registration_only",
        "candidate_population": [],
        "candidate_denominator": None,
        "population_sha256": None,
        "measurement_status": "not_run",
    }
    return validate_arm_registration(registration)


def validate_arm_registration(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize the shadow/paired-arm schema without executing a treatment."""
    if not isinstance(value, Mapping):
        raise ValueError("calibration arm registration must be an object")
    if value.get("schema_version") != ARM_SCHEMA_VERSION:
        raise ValueError(f"calibration arm schema_version must be {ARM_SCHEMA_VERSION}")
    experiment_id = str(value.get("experiment_id") or "").strip()
    arm_id = str(value.get("arm_id") or "").strip()
    arm_type = str(value.get("arm_type") or "").strip()
    if not experiment_id or not arm_id:
        raise ValueError("calibration arm experiment_id and arm_id are required")
    if arm_type not in ARM_TYPES:
        raise ValueError(
            "calibration arm_type must be grounded, ungrounded_control, or lexical_control"
        )
    if value.get("execution_mode") != "registration_only":
        raise ValueError("calibration arm execution_mode must remain registration_only")
    population_value = value.get("candidate_population")
    if not isinstance(population_value, list):
        raise ValueError("calibration arm candidate_population must be a list")
    population = sorted({str(item).strip() for item in population_value if str(item).strip()})
    if len(population) != len(population_value):
        raise ValueError("calibration arm candidate_population must contain unique non-empty ids")
    denominator = value.get("candidate_denominator")
    if denominator is not None and (
        isinstance(denominator, bool)
        or not isinstance(denominator, int)
        or denominator < len(population)
    ):
        raise ValueError("calibration arm denominator must cover the full candidate population")
    expected_hash = (
        _content_hash({"candidate_population": population, "candidate_denominator": denominator})
        if denominator is not None
        else None
    )
    if value.get("population_sha256") not in {None, expected_hash}:
        raise ValueError("calibration arm population_sha256 does not match its population")
    return {
        "schema_version": ARM_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "arm_id": arm_id,
        "arm_type": arm_type,
        "paired_run_id": (
            str(value.get("paired_run_id")).strip() if value.get("paired_run_id") else None
        ),
        "execution_mode": "registration_only",
        "candidate_population": population,
        "candidate_denominator": denominator,
        "population_sha256": expected_hash,
        "measurement_status": "not_run",
    }


def register_arm_population(
    registration: Mapping[str, Any],
    *,
    candidate_ids: Iterable[str],
    denominator: int,
) -> dict[str, Any]:
    """Freeze the complete emitted population and preregistered denominator for one arm."""
    normalized = validate_arm_registration(registration)
    population = sorted({str(candidate_id).strip() for candidate_id in candidate_ids})
    if any(not candidate_id for candidate_id in population):
        raise ValueError("calibration arm candidate ids must be non-empty")
    if normalized["candidate_denominator"] is not None:
        proposed = dict(normalized)
        if (
            normalized["candidate_population"] != population
            or normalized["candidate_denominator"] != denominator
        ):
            raise ValueError("calibration arm population is already registered differently")
        return proposed
    proposed = dict(normalized)
    proposed["candidate_population"] = population
    proposed["candidate_denominator"] = denominator
    proposed["population_sha256"] = _content_hash(
        {"candidate_population": population, "candidate_denominator": denominator}
    )
    return validate_arm_registration(proposed)


def register_manifest_arm_population(
    manifest: Mapping[str, Any],
    normalized_rows: Sequence[Mapping[str, Any]],
    *,
    denominator: int,
) -> dict[str, Any]:
    """Populate an optional arm registration while leaving all search behavior untouched."""
    out = dict(manifest)
    registration = out.get("calibration_arm")
    if registration is None:
        return out
    out["calibration_arm"] = register_arm_population(
        registration,
        candidate_ids=(str(row.get("claim_id") or "") for row in normalized_rows),
        denominator=denominator,
    )
    return out


def _principle_catalog(
    manifest: Mapping[str, Any],
    principle_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    metadata: dict[str, Mapping[str, Any]] = {}
    for row in principle_rows:
        principle_id = str(row.get("principle_id") or row.get("node_id") or "").strip()
        if principle_id:
            metadata[principle_id] = row
    principle_ids = list(manifest.get("grounding_principle_ids") or [])
    version_ids = list(manifest.get("grounding_principle_version_ids") or [])
    out: list[dict[str, Any]] = []
    for index, raw_id in enumerate(principle_ids):
        principle_id = str(raw_id).strip()
        if not principle_id:
            continue
        row = metadata.get(principle_id) or {}
        version_id = (
            str(version_ids[index]).strip()
            if index < len(version_ids) and str(version_ids[index]).strip()
            else str(row.get("principle_version_id") or "").strip()
        )
        if not version_id:
            continue
        out.append(
            {
                "principle_id": principle_id,
                "principle_version_id": version_id,
                "principle_kill_reason": row.get("kill_reason"),
            }
        )
    return out


def _raw_citations(row: Mapping[str, Any]) -> set[str]:
    raw = row.get("raw") if isinstance(row.get("raw"), Mapping) else {}
    citations = raw.get("inspired_by") if isinstance(raw, Mapping) else []
    if not isinstance(citations, list):
        return set()
    return {str(value).strip() for value in citations if str(value).strip()}


def _grounded_refs(row: Mapping[str, Any]) -> set[str]:
    refs: set[str] = set()
    for field in ("grounded_principle_ids",):
        value = row.get(field)
        if isinstance(value, list):
            refs.update(str(item).strip() for item in value if str(item).strip())
    maturities = row.get("source_maturities")
    if isinstance(maturities, Mapping):
        refs.update(str(item).strip() for item in maturities if str(item).strip())
    provenance = row.get("data_provenance")
    if isinstance(provenance, Mapping) and isinstance(provenance.get("corpus_nodes"), list):
        refs.update(
            str(item).strip()
            for item in provenance["corpus_nodes"]
            if str(item).strip()
        )
    return refs


def _event(base: Mapping[str, Any], stage: str, decision_id: str | None = None) -> dict[str, Any]:
    payload = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "event_type": "grounding_exposure",
        **base,
        "stage": stage,
    }
    if decision_id:
        payload["decision_id"] = decision_id
    return {"event_id": f"grounding-exposure-{_content_hash(payload)}", **payload}


def derive_exposure_events(
    *,
    manifest: Mapping[str, Any],
    normalized_rows: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]] = (),
    principle_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Derive the monotone retrieved→cited→grounded→tested funnel without model calls."""
    run_id = str(
        manifest.get("synthesis_run_id") or manifest.get("dream_run_id") or ""
    ).strip()
    source_type = str(manifest.get("source_type") or "").strip()
    if not run_id or not source_type:
        raise ValueError("generation manifest has no stable run identity")
    principles = _principle_catalog(manifest, principle_rows)
    decision_by_claim = {
        str(row.get("claim_id")): row
        for row in decisions
        if isinstance(row, Mapping)
        and row.get("claim_id")
        and row.get("verdict") in TESTED_VERDICTS
    }
    events: list[dict[str, Any]] = []
    for row in normalized_rows:
        claim_id = str(row.get("claim_id") or "").strip()
        candidate_id = str(row.get("raw_hypothesis_id") or claim_id).strip()
        if not claim_id or not candidate_id:
            continue
        citations = _raw_citations(row)
        grounded_refs = _grounded_refs(row)
        decision = decision_by_claim.get(claim_id)
        for principle in principles:
            principle_id = principle["principle_id"]
            base = {
                "run_id": run_id,
                "source_type": source_type,
                "candidate_id": candidate_id,
                "claim_id": claim_id,
                "principle_id": principle_id,
                "principle_version_id": principle["principle_version_id"],
                "principle_kill_reason": principle.get("principle_kill_reason"),
                "corpus_evidence_root": manifest.get("corpus_evidence_root"),
                "connections_snapshot_id": manifest.get("connections_snapshot_id"),
            }
            events.append(_event(base, "retrieved"))
            cited = principle_id in citations
            if not cited:
                continue
            events.append(_event(base, "cited"))
            grounded = principle_id in grounded_refs
            if not grounded:
                continue
            events.append(_event(base, "grounded"))
            if bool(row.get("admitted")) and decision is not None:
                events.append(
                    _event(
                        base,
                        "tested",
                        str(decision.get("decision_id") or decision.get("claim_id") or ""),
                    )
                )
    return sorted(events, key=lambda row: row["event_id"])


def write_exposure_events(
    events: Iterable[Mapping[str, Any]],
    *,
    events_dir: str | Path,
) -> dict[str, int]:
    """Publish immutable content-addressed events, verifying idempotent retries byte-for-byte."""
    root = Path(events_dir)
    root.mkdir(parents=True, exist_ok=True)
    created = reused = 0
    for event_value in sorted(events, key=lambda row: str(row.get("event_id") or "")):
        event = dict(event_value)
        event_id = str(event.get("event_id") or "")
        unsigned = dict(event)
        unsigned.pop("event_id", None)
        expected_id = f"grounding-exposure-{_content_hash(unsigned)}"
        if event_id != expected_id:
            raise ValueError("grounding exposure event_id does not match its content")
        payload = _canonical_bytes(event)
        path = root / f"{event_id}.json"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(path, flags, 0o600)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError("existing grounding exposure event bytes do not match")
            reused += 1
            continue
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                path.unlink()
            except OSError:
                pass
            raise
        created += 1
    return {"created": created, "reused": reused}


def read_exposure_events(events_dir: str | Path) -> list[dict[str, Any]]:
    """Read valid event files deterministically; malformed operational rows fail soft."""
    root = Path(events_dir)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("grounding-exposure-*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                continue
            event_id = str(value.get("event_id") or "")
            unsigned = dict(value)
            unsigned.pop("event_id", None)
            if path.stem != event_id or event_id != f"grounding-exposure-{_content_hash(unsigned)}":
                continue
            if value.get("stage") not in EXPOSURE_STAGES:
                continue
            out.append(value)
        except (OSError, UnicodeError, ValueError, TypeError):
            continue
    return out


def build_telemetry_projection(
    events: Sequence[Mapping[str, Any]],
    *,
    principles: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Count distinct candidate exposures per immutable principle version."""
    identities: dict[tuple[str, str], dict[str, Any]] = {}
    for row in principles:
        principle_id = str(row.get("principle_id") or row.get("node_id") or "").strip()
        version_id = str(row.get("principle_version_id") or "").strip()
        if principle_id and version_id:
            identities[(principle_id, version_id)] = {
                "principle_id": principle_id,
                "principle_version_id": version_id,
                "kill_reason": row.get("kill_reason"),
            }
    counted: dict[tuple[str, str], dict[str, set[str]]] = {}
    event_ids: set[str] = set()
    for event in events:
        event_id = str(event.get("event_id") or "")
        stage = str(event.get("stage") or "")
        principle_id = str(event.get("principle_id") or "")
        version_id = str(event.get("principle_version_id") or "")
        candidate_key = "\0".join(
            (str(event.get("run_id") or ""), str(event.get("candidate_id") or ""))
        )
        if (
            not event_id
            or event_id in event_ids
            or stage not in EXPOSURE_STAGES
            or not principle_id
            or not version_id
            or candidate_key == "\0"
        ):
            continue
        event_ids.add(event_id)
        key = (principle_id, version_id)
        identities.setdefault(
            key,
            {
                "principle_id": principle_id,
                "principle_version_id": version_id,
                "kill_reason": event.get("principle_kill_reason"),
            },
        )
        counted.setdefault(key, {name: set() for name in EXPOSURE_STAGES})[stage].add(
            candidate_key
        )
    rows: list[dict[str, Any]] = []
    for key in sorted(identities):
        counts = counted.get(key, {name: set() for name in EXPOSURE_STAGES})
        row = {
            **identities[key],
            **{stage: len(counts[stage]) for stage in EXPOSURE_STAGES},
        }
        row["never_retrieved"] = row["retrieved"] == 0
        row["retrieved_but_never_grounded"] = row["retrieved"] > 0 and row["grounded"] == 0
        rows.append(row)
    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "advisory_only": True,
        "prohibited_uses": [
            "generation_retrieval_or_ranking",
            "principle_truth_or_confidence",
            "automatic_archival",
            "survivor_optimization",
        ],
        "event_count": len(event_ids),
        "principles": rows,
        "diagnostics": {
            "never_retrieved": [
                {
                    "principle_id": row["principle_id"],
                    "principle_version_id": row["principle_version_id"],
                }
                for row in rows
                if row["never_retrieved"]
            ],
            "retrieved_but_never_grounded": [
                {
                    "principle_id": row["principle_id"],
                    "principle_version_id": row["principle_version_id"],
                }
                for row in rows
                if row["retrieved_but_never_grounded"]
            ],
        },
    }


def _snapshot_principles(context: RuntimeContext) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    paths = sorted(context.paths.connections_snapshots.glob("*.json"))
    if context.paths.connections_json.exists():
        paths.append(context.paths.connections_json)
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            continue
        candidates = payload.get("principles") if isinstance(payload, dict) else None
        if not isinstance(candidates, list):
            continue
        for row in candidates:
            if not isinstance(row, dict):
                continue
            key = (
                str(row.get("principle_id") or ""),
                str(row.get("principle_version_id") or ""),
            )
            if all(key):
                rows[key] = row
    return [rows[key] for key in sorted(rows)]


def rebuild_telemetry_projection(
    *,
    context: RuntimeContext | None = None,
) -> dict[str, Any]:
    """Regenerate and atomically replace the disposable telemetry view."""
    context = context or RuntimeContext.from_config()
    projection = build_telemetry_projection(
        read_exposure_events(context.paths.grounding_exposure_events),
        principles=_snapshot_principles(context),
    )
    storage.atomic_replace(
        context.paths.grounding_telemetry,
        json.dumps(projection, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return projection


def record_generation_exposures(
    *,
    manifest: Mapping[str, Any],
    normalized_rows: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]] = (),
    principle_rows: Sequence[Mapping[str, Any]] = (),
    context: RuntimeContext | None = None,
) -> dict[str, int] | None:
    """Advisory lifecycle seam: derive, publish, and project; never block generation."""
    try:
        context = context or RuntimeContext.from_config()
        events = derive_exposure_events(
            manifest=manifest,
            normalized_rows=normalized_rows,
            decisions=decisions,
            principle_rows=principle_rows,
        )
        result = write_exposure_events(
            events,
            events_dir=context.paths.grounding_exposure_events,
        )
        rebuild_telemetry_projection(context=context)
        return result
    except Exception as exc:  # noqa: BLE001 - observability may never gate generation
        LOG.warning("grounding exposure telemetry unavailable (%s)", type(exc).__name__)
        return None


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    out: list[dict[str, Any]] = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def derive_archived_exposure_events(
    *,
    context: RuntimeContext | None = None,
) -> dict[str, int]:
    """Backfill idempotent events from frozen generation archives and latest-live verdicts.

    This is an explicit regeneration seam, not an automatic generation input.  It never deletes
    an event and cannot change a run manifest or decision.
    """
    from .generation_archive import load_latest_manifest

    context = context or RuntimeContext.from_config()
    decisions = latest_live_decisions(context.paths.decisions_log)
    derived: list[dict[str, Any]] = []
    scanned = skipped = 0
    archive_kinds = (
        (context.paths.dream_archives, "generated_hypothesis", "evidence.json"),
        (context.paths.synthesis_archives, "synthesized_hypothesis", "corpus.json"),
    )
    for archive_root, source_type, grounding_name in archive_kinds:
        if not archive_root.is_dir():
            continue
        for run_root in sorted(archive_root.iterdir(), key=lambda path: path.name):
            if not run_root.is_dir() or not (run_root / "manifest.json").is_file():
                continue
            try:
                manifest = load_latest_manifest(
                    run_root,
                    run_id=run_root.name,
                    source_type=source_type,
                )
                normalized = _read_jsonl_objects(run_root / "candidates.normalized.jsonl")
                grounding = _read_json_object(run_root / grounding_name) or {}
                if source_type == "generated_hypothesis":
                    connections = grounding.get("connections")
                    principle_rows = (
                        connections.get("principles") or []
                        if isinstance(connections, Mapping)
                        else []
                    )
                else:
                    principle_rows = [
                        row
                        for row in (grounding.get("nodes") or [])
                        if isinstance(row, dict) and row.get("principle_version_id")
                    ]
                derived.extend(
                    derive_exposure_events(
                        manifest=manifest,
                        normalized_rows=normalized,
                        decisions=decisions,
                        principle_rows=principle_rows,
                    )
                )
                scanned += 1
            except Exception:  # noqa: BLE001 - one damaged archive must not hide the others
                skipped += 1
    written = write_exposure_events(
        derived,
        events_dir=context.paths.grounding_exposure_events,
    )
    rebuild_telemetry_projection(context=context)
    return {
        "runs_scanned": scanned,
        "runs_skipped": skipped,
        "events_derived": len(derived),
        **written,
    }


def learning_calibration(
    *,
    events: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    min_group_n: int = CALIBRATION_MIN_GROUP_N,
) -> dict[str, Any]:
    """Compare kill-reason recurrence for cited vs non-cited tested candidates.

    The comparison set for P is every latest-live tested candidate from a run/candidate pair
    where P was retrieved.  This fixes an explicit same-opportunity denominator and does not
    rank principles or candidates.
    """
    if isinstance(min_group_n, bool) or not isinstance(min_group_n, int) or min_group_n < 1:
        raise ValueError("learning calibration minimum group n must be a positive integer")
    live_by_claim = {
        str(row.get("claim_id")): row
        for row in decisions
        if isinstance(row, Mapping)
        and row.get("claim_id")
        and row.get("verdict") in TESTED_VERDICTS
    }
    opportunities: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    cited: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    kill_reasons: dict[tuple[str, str], set[str]] = {}
    for event in events:
        key = (
            str(event.get("principle_id") or ""),
            str(event.get("principle_version_id") or ""),
        )
        candidate = (
            str(event.get("run_id") or ""),
            str(event.get("candidate_id") or ""),
            str(event.get("claim_id") or ""),
        )
        if not all(key) or not all(candidate):
            continue
        if event.get("stage") == "retrieved":
            opportunities.setdefault(key, set()).add(candidate)
        elif event.get("stage") == "cited":
            cited.setdefault(key, set()).add(candidate)
        reason = event.get("principle_kill_reason")
        if reason:
            kill_reasons.setdefault(key, set()).add(str(reason))
    results: list[dict[str, Any]] = []
    for key in sorted(opportunities):
        reasons = sorted(kill_reasons.get(key, set()))
        reason = reasons[0] if len(reasons) == 1 else None
        population = {
            candidate for candidate in opportunities[key] if candidate[2] in live_by_claim
        }
        cited_group = population & cited.get(key, set())
        control_group = population - cited_group

        def group(candidates: set[tuple[str, str, str]]) -> dict[str, Any]:
            rows = [live_by_claim[candidate[2]] for candidate in sorted(candidates)]
            recurrences = sum(
                reason is not None and row.get("kill_reason") == reason for row in rows
            )
            survivors = sum(row.get("verdict") in SURVIVOR_VERDICTS for row in rows)
            denominator = len(rows)
            return {
                "denominator": denominator,
                "kill_reason_recurrences": recurrences,
                "kill_reason_recurrence_rate": (
                    recurrences / denominator if denominator else None
                ),
                "survival_safety_diagnostic": {
                    "label": "safety diagnostic only; not an optimization target",
                    "survivors": survivors,
                    "denominator": denominator,
                    "rate": survivors / denominator if denominator else None,
                },
            }

        cited_result = group(cited_group)
        control_result = group(control_group)
        enough = (
            reason is not None
            and cited_result["denominator"] >= min_group_n
            and control_result["denominator"] >= min_group_n
        )
        result = {
            "principle_id": key[0],
            "principle_version_id": key[1],
            "principle_kill_reason": reason,
            "comparable_population": {
                "definition": (
                    "latest-live tested candidates from the same retrieval-opportunity runs"
                ),
                "denominator": len(population),
            },
            "cited": cited_result,
            "not_cited": control_result,
            "minimum_group_n": min_group_n,
            "status": "ok" if enough else "insufficient_data",
            "result": None,
        }
        if enough:
            result["result"] = (
                "lower_recurrence"
                if cited_result["kill_reason_recurrence_rate"]
                < control_result["kill_reason_recurrence_rate"]
                else "not_lower_recurrence"
            )
        results.append(result)
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "status": "empty" if not results else "ok",
        "advisory_only": True,
        "measurement_status": "schema_and_read_only_query_only",
        "minimum_group_n": min_group_n,
        "survival_rate_policy": "safety diagnostic only; never rank or optimize on it",
        "principles": results,
    }


def learning_calibration_from_context(
    *,
    context: RuntimeContext | None = None,
) -> dict[str, Any]:
    context = context or RuntimeContext.from_config()
    return learning_calibration(
        events=read_exposure_events(context.paths.grounding_exposure_events),
        decisions=latest_live_decisions(context.paths.decisions_log),
    )


__all__ = [
    "ARM_TYPES",
    "CALIBRATION_MIN_GROUP_N",
    "EXPOSURE_STAGES",
    "build_telemetry_projection",
    "create_arm_registration",
    "derive_exposure_events",
    "derive_archived_exposure_events",
    "learning_calibration",
    "learning_calibration_from_context",
    "read_exposure_events",
    "rebuild_telemetry_projection",
    "record_generation_exposures",
    "register_arm_population",
    "register_manifest_arm_population",
    "validate_arm_registration",
    "write_exposure_events",
]
