"""Independent confirmation firewall for frozen synthesized candidates.

Frozen candidates may share a configured reserve epoch only through the durable attempt ledger
below.  The reserve bundle is loaded only here and is scored by the dedicated full-window
confirmation evaluator, never by the development P3-P9 split.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from . import candidate_pool, config, storage
from .brain import Claim
from .corpus import (configured_reserve_epochs, provenance_checkable,
                     reserve_epoch_status, reserve_intersects,
                     validate_reserve_epoch_id)
from .dream import (_load_run_manifest, _read_jsonl, _read_run_bytes,
                    _append_run_manifest, _immutable_run_create, _read_run_json,
                    _run_artifact_exists, _run_parent_fd,
                    _validate_run_id, _write_immutable)
from .data_access import _mint_confirmation_access
from .failures import ArtifactWriteFailure, EngineInvariantError, PenroseFailure
from .runtime import RuntimeContext
from .strategy_family import declared_strategy_family, family_key


_FP_LINEAGE_JACCARD = 0.8
_FP_FREEZE_LEDGER = "frozen_portfolio_freezes.jsonl"
_FP_LINEAGE_LEDGER = "frozen_portfolio_lineages.jsonl"
_FP_FREEZE_CLOCK_SKEW = timedelta(minutes=5)


class ConfirmationAttemptHistoryError(ValueError):
    """An attempt ledger cannot be read safely enough to spend a reserve."""


def _fp_ledger_path(archives: Path, name: str) -> Path:
    return archives / name


def _read_hash_chain(path: Path, *, label: str) -> list[dict]:
    """Read a tiny append-only hash chain, refusing torn or rewritten tails."""
    if not path.exists():
        return []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{label} is unreadable") from exc
    if not raw.endswith(b"\n"):
        raise ValueError(f"{label} has a torn final record")
    previous = None
    records = []
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{label} record {number} is malformed") from exc
        if not isinstance(row, dict) or set(row) != {"entry", "previous_sha256", "sha256"}:
            raise ValueError(f"{label} record {number} has an invalid envelope")
        if row["previous_sha256"] != previous:
            raise ValueError(f"{label} record {number} forks the hash chain")
        expected = hashlib.sha256(_canonical_bytes({
            "entry": row["entry"], "previous_sha256": previous,
        })).hexdigest()
        if row["sha256"] != expected:
            raise ValueError(f"{label} record {number} has an invalid hash")
        records.append(row["entry"])
        previous = expected
    return records


def _append_hash_chain(archives: Path, name: str, entry: dict) -> dict:
    """Append one canonical entry and return its durable receipt envelope."""
    path = _fp_ledger_path(archives, name)
    with storage.operation_lock(path):
        existing = _read_hash_chain(path, label=name)
        previous = None
        if existing:
            # Rebuild only the final digest; records are validated above and the
            # ledger is deliberately small, operator-facing archival state.
            raw = path.read_bytes().splitlines()[-1]
            previous = json.loads(raw.decode("utf-8"))["sha256"]
        envelope = {"entry": entry, "previous_sha256": previous}
        envelope["sha256"] = hashlib.sha256(_canonical_bytes(envelope)).hexdigest()
        storage.locked_append(path, serialized=_canonical_bytes(envelope) + b"\n",
                              require_clean_jsonl_tail=True)
    return envelope


def frozen_portfolio_freeze_registry_path(archives: Path | None = None) -> Path:
    return _fp_ledger_path(config.SYNTHESIS_ARCHIVES if archives is None else archives, _FP_FREEZE_LEDGER)


def _engine_freeze_instant(entries: list[dict], *, now: datetime | None = None) -> str:
    """Return an engine-owned, chain-monotone UTC instant.

    A claimant must never be able to back-date a tier-1 registration.  If a
    clock rolls backwards, advancing one second from the durable chain tail is
    deliberately more conservative than trusting the clock.
    """
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    latest = None
    for entry in entries:
        value = entry.get("registered_at") if isinstance(entry, dict) else None
        if not isinstance(value, str):
            raise ValueError("freeze registry entry is missing registered_at")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError as exc:
            raise ValueError("freeze registry entry has an invalid registered_at") from exc
        latest = max(latest, parsed) if latest is not None else parsed
    if latest is not None and latest > current + _FP_FREEZE_CLOCK_SKEW:
        raise ValueError("freeze registry clock is implausibly ahead of the engine clock")
    if latest is not None and current <= latest:
        current = latest + timedelta(seconds=1)
    return current.isoformat().replace("+00:00", "Z")


def register_frozen_portfolio_freeze(spec: dict, *, archives: Path | None = None) -> dict:
    """Validate and append a tier-1 freeze receipt without touching a reserve."""
    from .pipeline.frozen_portfolio import (
        FrozenPortfolioError, canonical_spec, frozen_portfolio_lineage_key,
        frozen_spec_hash,
    )
    archives = config.SYNTHESIS_ARCHIVES if archives is None else archives
    try:
        canonical = canonical_spec(spec)
    except FrozenPortfolioError as exc:
        raise ValueError(f"invalid frozen portfolio declaration: {exc}") from exc
    if canonical.get("schema_version") != 2:
        raise ValueError("fp-freeze requires a schema_version 2 declaration")
    freeze = canonical["freeze"]
    if freeze["evidence_tier"] != "preregistered" or freeze["holdout"] is None:
        raise ValueError("fp-freeze requires preregistered evidence with a declared holdout")
    existing = _read_hash_chain(_fp_ledger_path(archives, _FP_FREEZE_LEDGER),
                                label=_FP_FREEZE_LEDGER)
    instant = _engine_freeze_instant(existing)
    entry = {
        "lineage_key": frozen_portfolio_lineage_key(canonical),
        "frozen_spec_hash": frozen_spec_hash(canonical),
        "registered_at": instant,
        "evidence_tier": freeze["evidence_tier"],
        "holdout": freeze["holdout"],
    }
    envelope = _append_hash_chain(archives, _FP_FREEZE_LEDGER, entry)
    return {**entry, "receipt_id": envelope["sha256"], "registry": str(frozen_portfolio_freeze_registry_path(archives))}


def _frozen_lineage_record(spec: dict) -> dict:
    from .pipeline.frozen_portfolio import canonical_spec, frozen_portfolio_lineage_key
    canonical = canonical_spec(spec)
    return {
        "lineage_key": frozen_portfolio_lineage_key(canonical),
        "catalog_keys": sorted({leg["catalog_key"] for leg in canonical["legs"]}),
    }


def resolve_frozen_portfolio_lineage(
    archives: Path, spec: dict, *, persist: bool = True,
) -> tuple[str | None, str | None]:
    """Resolve a merge-only semantic lineage; ambiguous overlap fails closed.

    Existing records are never edited or split.  The connected component of
    Jaccard-near catalogue sets is the durable broader lineage; a new candidate
    that independently matches two unrelated components is deliberately sent
    to review rather than choosing the more convenient ancestry.
    """
    try:
        current = _frozen_lineage_record(spec)
        records = _read_hash_chain(_fp_ledger_path(archives, _FP_LINEAGE_LEDGER),
                                   label=_FP_LINEAGE_LEDGER)
    except (OSError, ValueError) as exc:  # confirmation admission boundary
        return None, f"frozen portfolio lineage registry is unavailable: {type(exc).__name__}: {exc}"
    known = [row for row in records if isinstance(row, dict) and {
        "lineage_key", "catalog_keys"} <= set(row)]
    current_keys = set(current["catalog_keys"])
    matches = []
    for row in known:
        keys = set(row["catalog_keys"])
        ratio = len(current_keys & keys) / len(current_keys | keys) if current_keys | keys else 1.0
        if ratio >= _FP_LINEAGE_JACCARD:
            matches.append(row)
    matched_keys = sorted({str(row.get("canonical_lineage_key") or row["lineage_key"])
                           for row in matches})
    # Two distinct near matches with different catalog sets have no mechanically
    # defensible parent.  Do not silently join them on an operator submission.
    if len(matched_keys) > 1 and len({tuple(row["catalog_keys"]) for row in matches}) > 1:
        return None, "ambiguous frozen portfolio ancestry requires human review"
    # First registered compatible ancestry wins.  A later cosmetic key must
    # inherit that already-burned root, never replace it merely because its
    # digest sorts earlier.
    canonical = (sorted({str(row.get("canonical_lineage_key") or row["lineage_key"])
                         for row in matches})[0]
                 if matches else current["lineage_key"])
    if persist and not any(row.get("lineage_key") == current["lineage_key"] for row in known):
        _append_hash_chain(archives, _FP_LINEAGE_LEDGER, {
            **current, "canonical_lineage_key": canonical,
        })
    return canonical, None

def _operation_lock_target(context: RuntimeContext | None = None) -> Path:
    """Stable target in the selected runtime's synthesis archive namespace."""
    archives = (
        context.paths.synthesis_archives
        if context is not None
        else config.SYNTHESIS_ARCHIVES
    )
    return archives / ".confirmation-operation"


def _json_artifact_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def _write_immutable_json(root: Path, path: Path, payload: dict) -> None:
    _immutable_run_create(root, path, _json_artifact_bytes(payload))


def _read_immutable_json(root: Path, path: Path) -> dict:
    raw = _read_run_bytes(root, path)
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("confirmation JSON artifact must contain an object")
    _immutable_run_create(root, path, raw)
    return value


_FAILURE_ATTEMPT = re.compile(
    r"^(?P<sequence>[0-9]{8})-(?P<digest>[0-9a-f]{64})\.json$"
)

_ATTEMPT = re.compile(r"^(?P<sequence>[0-9]{8})-(?P<digest>[0-9a-f]{64})\.json$")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _reserve_manifest_hash(reserve: dict) -> str:
    # Slice 5 is a behavior-preserving layer. Its opt-in switch controls only a
    # separate shadow transcript and must not perturb the legacy confirmation
    # test identity, checkpoint names, attempt ledger, or denominator. The
    # substantive reserve declaration remains fully bound as before.
    legacy_reserve = copy.deepcopy(reserve)
    epochs = legacy_reserve.get("epochs") if isinstance(legacy_reserve, dict) else None
    if isinstance(epochs, list):
        for epoch in epochs:
            if isinstance(epoch, dict):
                epoch.pop("adaptive_holdout_shadow", None)
    return hashlib.sha256(_canonical_bytes(legacy_reserve)).hexdigest()


def _confirmation_family_key(row: dict) -> str:
    """Return a stable, conservative family identity before reserve authority exists."""
    raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
    provenance = row.get("data_provenance") if isinstance(row.get("data_provenance"), dict) else {}
    spec = row.get("pipeline_spec") if isinstance(row.get("pipeline_spec"), dict) else {}
    declared = (spec.get("strategy_family") or row.get("strategy_family")
                or raw.get("strategy_family") or provenance.get("strategy_family")
                or provenance.get("family"))
    # A tiny object is enough for the established family inference.  It keeps the fallback
    # deterministic without pretending an unlabelled candidate is independent.
    candidate = type("FrozenCandidate", (), {
        "applicable_strategy_class": raw.get("strategy_class", "unspecified"),
        "statement": raw.get("statement", ""), "mechanism": raw.get("mechanism", ""),
        "source_span": raw.get("statement", ""), "claimed_metric_quote": "",
    })()
    return family_key(declared_strategy_family(candidate, raw=declared)) or "unspecified::single"


def _declared_parent(row: dict) -> str | None:
    """The single declared generation-ancestry reference on a candidate, if any.

    A row-provided ``lineage_id`` is deliberately NOT consulted: §4 requires lineage to be
    derived from provenance, never an operator-chosen label a researcher could set to fabricate
    a fresh independent lineage.  Ancestry is named only by pointing at a parent.
    """
    provenance = row.get("data_provenance") if isinstance(row.get("data_provenance"), dict) else {}
    raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
    for container in (provenance, row, raw):
        for key in ("generation_parent", "parent_claim_id", "parent_id", "parent"):
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:512]
    return None


def _lineage_registry_path(archives: Path, node_id: str) -> Path:
    digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()
    return archives / "lineage_registry" / f"{digest}.json"


def _register_lineage(archives: Path, node_id: str, parent_id: str | None) -> None:
    """Durably record ``node_id -> parent_id`` once, immutably (first freeze wins)."""
    path = _lineage_registry_path(archives, node_id)
    if _run_artifact_exists(archives, path):
        return
    # ``_immutable_run_create`` is create-or-verify-identical; a frozen claim always names the
    # same parent, so a repeat is a no-op.  Registration happens under the confirm_run operation
    # lock, so there is no concurrent writer.
    _immutable_run_create(archives, path,
                          _json_artifact_bytes({"node_id": node_id, "parent_id": parent_id}))


def _registered_parent(archives: Path, node_id: str) -> str | None:
    path = _lineage_registry_path(archives, node_id)
    if not _run_artifact_exists(archives, path):
        return None
    record = json.loads(_read_run_bytes(archives, path).decode("utf-8"))
    parent = record.get("parent_id")
    return parent if isinstance(parent, str) and parent.strip() else None


def _register_lineage_row(archives: Path, row: dict) -> None:
    claim_id = row.get("claim_id")
    if isinstance(claim_id, str) and claim_id.strip():
        _register_lineage(archives, claim_id.strip()[:512], _declared_parent(row))


def _canonical_lineage_id(archives: Path, row: dict, family: str) -> str:
    """Resolve a candidate to its canonical lineage ROOT id.

    A root (no declared parent) is its own lineage, keyed by its frozen ``claim_id`` — NOT the
    family, so unrelated strategies in one family stay distinct lineages while a descendant chain
    collapses onto its root.  A descendant is walked up its declared parent references (resolved
    through the persistent registry) to the topmost known ancestor; that root id is the lineage.
    Both an honest parent->child chain and a bare family relabel therefore land on the same
    lineage, closing the one-strategy-splits-into-two-tests hole (§4).  Resolution can only merge
    (over-broaden) a lineage, never split one.
    """
    claim_id = row.get("claim_id")
    if not isinstance(claim_id, str) or not claim_id.strip():
        # No stable identity to anchor a lineage; over-merge onto the coarser family is safe.
        return family
    claim_id = claim_id.strip()[:512]
    parent = _declared_parent(row)
    _register_lineage(archives, claim_id, parent)
    if parent is None:
        return claim_id
    # Walk to the topmost known ancestor.  An ancestor that never entered confirmation has no
    # registry record; we stop there and key on it, so a later root freeze of that same ancestor
    # converges (its own root is itself).  ``seen`` guards against a malformed cycle.
    root = parent
    seen = {claim_id}
    while root not in seen:
        seen.add(root)
        grandparent = _registered_parent(archives, root)
        if grandparent is None:
            break
        root = grandparent
    return root


def _confirmation_test_identity(
    archives: Path,
    row: dict,
    epoch: dict,
    reserve: dict,
    *,
    pre_registration_sha256: str | None = None,
    expected_direction: str | None = None,
) -> dict:
    """Freeze the test identity before claiming the reserve slot."""
    spec = row.get("pipeline_spec") if isinstance(row.get("pipeline_spec"), dict) else {}
    raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
    family = _confirmation_family_key(row)
    pipeline_spec = row.get("pipeline_spec") if isinstance(row.get("pipeline_spec"), dict) else {}
    if pipeline_spec.get("claim_type") == "frozen_portfolio":
        lineage, lineage_error = resolve_frozen_portfolio_lineage(archives, pipeline_spec)
        # Identity is never permitted to fall back to claim id for a frozen
        # portfolio.  The caller turns this into a clean needs_review refusal
        # before it schedules or mints access.
        lineage = lineage or f"needs-review:{hashlib.sha256((lineage_error or '').encode()).hexdigest()}"
    else:
        lineage = _canonical_lineage_id(archives, row, family)
    frozen = {
        "candidate_hash": hashlib.sha256(_canonical_bytes({
            "claim_id": row.get("claim_id"), "raw_hypothesis_id": row.get("raw_hypothesis_id"),
            "raw": raw, "data_provenance": row.get("data_provenance") or {},
        })).hexdigest(),
        "spec_hash": _spec_hash(spec),
        "module_hash": row.get("module_hash") or row.get("executable_hash") or spec.get("module_hash"),
        "params": spec.get("params", raw.get("params")),
        "estimand": spec.get("estimand", raw.get("estimand")),
        "direction": spec.get("direction", raw.get("direction")),
        "statistic": spec.get("statistic", raw.get("statistic")),
        "horizon": spec.get("horizon", raw.get("horizon")),
        "costs": spec.get("costs", raw.get("costs")),
        "data_aliases": spec.get("data_aliases", raw.get("data_aliases")),
        "transforms": spec.get("transforms", raw.get("transforms")),
        "runtime_version": row.get("runtime_version") or spec.get("runtime_version"),
        "reserve_manifest_hash": _reserve_manifest_hash(reserve),
        "epoch_id": epoch["epoch_id"], "family_key": family, "lineage_id": lineage,
    }
    if pipeline_spec.get("claim_type") == "frozen_portfolio":
        freeze = pipeline_spec.get("freeze") if isinstance(pipeline_spec.get("freeze"), dict) else {}
        frozen["frozen_portfolio"] = {
            "frozen_spec_hash": pipeline_spec.get("frozen_spec_hash"),
            "holdout": copy.deepcopy(freeze.get("holdout")),
            "evidence_tier": freeze.get("evidence_tier"),
        }
    if pre_registration_sha256 is not None:
        frozen["pre_registration_sha256"] = pre_registration_sha256
        frozen["expected_direction"] = expected_direction
        frozen["pre_registration_status"] = "canonical"
    return {"confirmation_test_id": hashlib.sha256(_canonical_bytes(frozen)).hexdigest(),
            "family_key": family, "lineage_id": lineage, "frozen": frozen,
            "lineage_error": lineage_error if pipeline_spec.get("claim_type") == "frozen_portfolio" else None}


def _strict_attempt(raw: bytes, epoch_id: str) -> dict:
    # Keep parser rules equivalent to failure attempts without coupling their status schema.
    def reject_constant(token: str):
        raise ValueError(f"non-standard JSON constant {token}")
    def reject_duplicates(pairs):
        out = {}
        for key, item in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON object key {key!r}")
            out[key] = item
        return out
    try:
        value = json.loads(raw.decode("utf-8", errors="strict"), parse_constant=reject_constant,
                           object_pairs_hook=reject_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError("confirmation attempt contains invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("confirmation attempt must contain a JSON object")
    required = {"confirmation_test_id", "family_key", "lineage_id", "epoch_id", "result_status"}
    if not required <= set(value) or value.get("epoch_id") != epoch_id:
        raise ValueError("confirmation attempt has the wrong identity")
    if value["result_status"] not in {"scheduled", "complete", "refused", "underpowered", "error"}:
        raise ValueError("confirmation attempt has invalid result_status")
    return value


def _attempt_entries(archives: Path, epoch_id: str, *, create: bool) -> list[tuple[int, str, Path, bytes, dict]]:
    directory = archives / "confirmation_attempts" / epoch_id
    probe = directory / "probe"
    found = []
    try:
        with _run_parent_fd(archives, probe, create_parents=create) as (parent_fd, _):
            with os.scandir(parent_fd) as entries:
                for number, entry in enumerate(entries, 1):
                    if number > 20_016:
                        raise ConfirmationAttemptHistoryError("confirmation attempt directory is too large")
                    match = _ATTEMPT.fullmatch(entry.name)
                    if match is None:
                        if Path(entry.name).suffix == ".json":
                            raise ConfirmationAttemptHistoryError("confirmation attempt filename is malformed")
                        continue
                    try:
                        metadata = entry.stat(follow_symlinks=False)
                    except OSError as exc:
                        raise ConfirmationAttemptHistoryError(
                            "confirmation attempt is unreadable") from exc
                    if not stat.S_ISREG(metadata.st_mode):
                        raise ConfirmationAttemptHistoryError("confirmation attempt must be a regular file")
                    path = directory / entry.name
                    try:
                        raw = _read_run_bytes(archives, path)
                    except OSError as exc:
                        raise ConfirmationAttemptHistoryError(
                            "confirmation attempt is unreadable") from exc
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != match.group("digest"):
                        raise ConfirmationAttemptHistoryError(
                            "confirmation attempt hash does not match bytes")
                    try:
                        parsed = _strict_attempt(raw, epoch_id)
                    except ValueError as exc:
                        raise ConfirmationAttemptHistoryError(
                            "confirmation attempt is torn or invalid") from exc
                    found.append((int(match.group("sequence")), digest, path, raw, parsed))
    except FileNotFoundError:
        if not create:
            return []
        raise
    except OSError as exc:
        raise ConfirmationAttemptHistoryError(
            "confirmation attempt directory is unavailable") from exc
    found.sort(key=lambda item: (item[0], item[1]))
    for expected, item in enumerate(found, 1):
        if item[0] != expected:
            raise ConfirmationAttemptHistoryError("confirmation attempt history has a gap or fork")
    return found


def _append_attempt(archives: Path, epoch_id: str, entry: dict) -> Path:
    found = _attempt_entries(archives, epoch_id, create=True)
    payload = _json_artifact_bytes(entry)
    if found and found[-1][3] == payload:
        _immutable_run_create(archives, found[-1][2], payload)
        return found[-1][2]
    path = archives / "confirmation_attempts" / epoch_id / (
        f"{len(found) + 1:08d}-{hashlib.sha256(payload).hexdigest()}.json")
    _immutable_run_create(archives, path, payload)
    return path


def confirmation_attempt_summary(archives: Path, epoch: dict) -> dict:
    """Authoritative ledger summary; only scheduled entries charge reserve capacity.

    Capacity and the multiple-testing denominator are charged PER DISTINCT PROBE (lineage), not
    per mechanism family.  A mechanism (e.g. ``momentum::single``) run across many assets is many
    distinct lineages: each is an independent shot at the same blind window and each must raise the
    bar and consume a slot.  Counting distinct family LABELS instead would let one mechanism buy N
    cross-asset lottery tickets for the price of one (Fable+Sol, 2026-07-21).  ``max_tests`` is the
    pre-declared breadth budget B: how many probes may ever face this window before it closes.
    ``distinct_families_charged`` is retained as reporting metadata only.
    """
    entries = _attempt_entries(archives, epoch["epoch_id"], create=False)
    scheduled = [entry for *_ignored, entry in entries if entry["result_status"] == "scheduled"]
    families = {entry["family_key"] for entry in scheduled}
    lineages = {entry["lineage_id"] for entry in scheduled}
    budget = int(epoch.get("max_tests", 20))
    return {"entries": [entry for *_ignored, entry in entries], "attempts_used": len(scheduled),
            "distinct_families_charged": len(families), "distinct_lineages_charged": len(lineages),
            "remaining_slots": max(0, budget - len(lineages)), "max_tests": budget,
            "open": len(lineages) < budget}


def _attempt_epoch_ids(archives: Path, configured_epochs: list[dict]) -> list[str]:
    """Return every durable attempt namespace, including retired reserve epochs."""
    ids = {str(epoch["epoch_id"]) for epoch in configured_epochs if isinstance(epoch, dict)
           and isinstance(epoch.get("epoch_id"), str)}
    directory = archives / "confirmation_attempts"
    try:
        if directory.exists():
            for child in directory.iterdir():
                # Finder metadata and interrupted writes are not epoch ledgers.
                if child.name.startswith(".") or not child.is_dir():
                    continue
                ids.add(child.name)
    except OSError as exc:
        raise ConfirmationAttemptHistoryError(
            "confirmation attempt directories are unavailable") from exc
    return sorted(ids)


def _all_attempt_entries(
    archives: Path, configured_epochs: list[dict], *, reserve: dict | None = None,
) -> list[dict]:
    """Return attempt history for one pool, retaining its retired epochs.

    Before a partition exists the legacy no-reserve call deliberately reads all
    namespaces.  A configured frozen partition filters the B3 on-disk scan by
    the reserve manifest bound into every attempt identity, so a distinct
    frozen epoch namespace cannot deflate the main reserve (or vice versa).
    """
    entries: list[dict] = []
    for epoch_id in _attempt_epoch_ids(archives, configured_epochs):
        entries.extend(entry for *_ignored, entry in _attempt_entries(archives, epoch_id, create=False))
    if reserve is not None:
        manifest_hash = _reserve_manifest_hash(reserve)
        entries = [entry for entry in entries
                   if ((entry.get("frozen") or {}).get("reserve_manifest_hash")
                       == manifest_hash)]
    return entries


def _claim_confirmation_attempt(
    archives: Path, epoch: dict, identity: dict, whole_search: int,
    *, known_epochs: list[dict], pool_search_floor: int = 0,
    denominator_context: dict | None = None, attempt_reserve: dict | None = None,
) -> tuple[dict | None, dict]:
    """Durably schedule exactly one frozen test before its capability is minted."""
    summary = confirmation_attempt_summary(archives, epoch)
    test_id, family, lineage = (identity["confirmation_test_id"], identity["family_key"],
                                identity["lineage_id"])
    existing = [entry for entry in summary["entries"] if entry["confirmation_test_id"] == test_id]
    if existing:
        return None, {"status": "idempotent", "entry": existing[-1], "summary": summary}
    if any(entry["lineage_id"] == lineage for entry in summary["entries"]):
        return None, {"status": "lineage_already_tested_on_epoch", "summary": summary}
    if not summary["open"]:
        return None, {"status": "reserve_epoch_exhausted", "summary": summary}
    entry = {"confirmation_test_id": test_id, "family_key": family, "lineage_id": lineage,
             "epoch_id": epoch["epoch_id"], "result_status": "scheduled",
             "frozen": identity["frozen"]}
    if denominator_context is not None:
        entry["denominator_context"] = copy.deepcopy(denominator_context)
    _append_attempt(archives, epoch["epoch_id"], entry)
    after = confirmation_attempt_summary(archives, epoch)
    # A descendant inherits every already-authorized test in its lineage across the configured
    # vintages.  The exact same-lineage/same-epoch rule above is the hard burn; this cumulative
    # floor is additional monotone deflation for lineage exploration over fresh epochs.
    lineage_denominator = len({
        entry["confirmation_test_id"]
        for entry in _all_attempt_entries(archives, known_epochs, reserve=attempt_reserve)
        if entry["result_status"] == "scheduled" and entry["lineage_id"] == lineage
    })
    # Charge per distinct PROBE on this window: distinct_lineages_charged grows with every
    # asset-instantiation of a mechanism, so N momentum-across-N-assets probes raise the bar N-fold
    # rather than sharing one family slot.  The declared capacity B (max_tests) applies from the
    # first test; discovery and cross-window lineage floors are folded in.  Family is metadata, not
    # a denominator term (Fable+Sol, 2026-07-21).
    denominator = max(
        int(whole_search),
        int(pool_search_floor),
        after["distinct_lineages_charged"],
        int(epoch.get("max_tests", 20)),
        max(1, lineage_denominator),
    )
    return entry, {"status": "scheduled", "summary": after,
                   "search_denominator": denominator}


def _prospective_confirmation_denominator(
    archives: Path, epoch: dict, identity: dict, whole_search: int, *, known_epochs: list[dict],
    pool_search_floor: int = 0, attempt_reserve: dict | None = None,
) -> int:
    """Return the denominator a new scheduled probe would carry, without scheduling it."""
    summary = confirmation_attempt_summary(archives, epoch)
    prospective_lineages = {entry["lineage_id"] for entry in summary["entries"]
                             if entry["result_status"] == "scheduled"}
    prospective_lineages.add(identity["lineage_id"])
    lineage_tests = {
        entry["confirmation_test_id"]
        for entry in _all_attempt_entries(archives, known_epochs, reserve=attempt_reserve)
        if entry["result_status"] == "scheduled" and entry["lineage_id"] == identity["lineage_id"]
    }
    lineage_tests.add(identity["confirmation_test_id"])
    return max(
        int(whole_search),
        int(pool_search_floor),
        len(prospective_lineages),
        int(epoch.get("max_tests", 20)),
        len(lineage_tests),
    )


def _finish_confirmation_attempt(archives: Path, epoch_id: str, scheduled: dict, status: str) -> None:
    _append_attempt(archives, epoch_id, {**scheduled, "result_status": status})


def _strict_failure_attempt(raw: bytes, path: Path, epoch_id: str) -> dict:
    def reject_constant(token: str):
        raise ValueError(f"non-standard JSON constant {token}")

    def reject_duplicates(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON object key {key!r}")
            value[key] = item
        return value

    try:
        value = json.loads(
            raw.decode("utf-8", errors="strict"),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError("confirmation failure attempt contains invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("confirmation failure attempt must contain a JSON object")
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > 64:
            raise ValueError("confirmation failure attempt exceeds the depth limit")
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    if value.get("status") != "refused":
        raise ValueError("confirmation failure attempt has the wrong status identity")
    if value.get("epoch_id") != epoch_id:
        raise ValueError("confirmation failure attempt has the wrong epoch identity")
    return value


def _failure_attempts(
    root: Path, epoch_id: str, *, create: bool
) -> list[tuple[int, str, Path, bytes]]:
    directory = root / "confirmation_failures" / epoch_id
    probe = directory / "probe"
    found: list[tuple[int, str, Path, bytes]] = []
    try:
        with _run_parent_fd(
            root, probe, create_parents=create
        ) as (parent_fd, _):
            with os.scandir(parent_fd) as entries:
                for entry_number, entry in enumerate(entries, start=1):
                    if entry_number > 20_016:
                        raise ValueError("confirmation failure directory is too large")
                    match = _FAILURE_ATTEMPT.fullmatch(entry.name)
                    if match is None:
                        if Path(entry.name).suffix == ".json":
                            raise ValueError(
                                "confirmation failure attempt filename is malformed"
                            )
                        continue
                    metadata = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(metadata.st_mode):
                        raise ValueError(
                            "confirmation failure attempt must be a regular file"
                        )
                    path = directory / entry.name
                    raw = _read_run_bytes(root, path)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != match.group("digest"):
                        raise ValueError(
                            "confirmation failure attempt hash does not match bytes"
                        )
                    _strict_failure_attempt(raw, path, epoch_id)
                    found.append(
                        (int(match.group("sequence")), digest, path, raw)
                    )
                    if len(found) > 10_000:
                        raise ValueError(
                            "confirmation failure attempt history is too large"
                        )
    except FileNotFoundError:
        if not create:
            return []
        raise
    found.sort(key=lambda item: (item[0], item[1]))
    for expected, item in enumerate(found, start=1):
        if item[0] != expected:
            raise ValueError("confirmation failure attempt history has a gap or fork")
    return found


def _reconcile_failure_attempts(root: Path, epoch_id: str) -> None:
    found = _failure_attempts(root, epoch_id, create=False)
    if found:
        _immutable_run_create(root, found[-1][2], found[-1][3])


def _write_failure_attempt(root: Path, epoch_id: str, failure: dict) -> Path:
    """Append one immutable failure attempt, reconciling exact uncertain retries.

    Legacy ``confirmation_failures/<epoch>.json`` files remain untouched and
    readable as historical artifacts. New writes use the additive directory
    ``confirmation_failures/<epoch>/NNNNNNNN-<sha256>.json``. If the latest
    attempt has the same exact bytes, it is reasserted through immutable_create
    instead of allocating a duplicate sequence after commit uncertainty.
    """
    directory = root / "confirmation_failures" / epoch_id
    found = _failure_attempts(root, epoch_id, create=True)

    payload = _json_artifact_bytes(failure)
    if found and found[-1][3] == payload:
        _immutable_run_create(root, found[-1][2], payload)
        return found[-1][2]
    sequence = len(found) + 1
    digest = hashlib.sha256(payload).hexdigest()
    path = directory / f"{sequence:08d}-{digest}.json"
    _immutable_run_create(root, path, payload)
    return path


def _context_compatibility_refusal(context: RuntimeContext) -> str | None:
    """Refuse a split-brain confirmation runtime until execution is fully contextual.

    Confirmation's archive and holdout authority are context-owned, but several
    lower pipeline services still resolve data, output stores, and scientific
    gate policy through the legacy process-global configuration.  Accepting a
    context with different base paths or policy would therefore let one run
    load/adjudicate under one runtime while burning another runtime's reserve.

    A per-operation :class:`HoldoutAccess` override is intentionally excluded:
    it is the capability confirmation supplies to the otherwise-compatible
    execution runtime.  Full multi-root scientific execution remains deferred
    until every downstream service consumes ``RuntimeContext`` directly.
    """
    active = RuntimeContext.from_config()
    mismatches = []
    if context.paths != active.paths:
        mismatches.append("store paths")
    if context.policy.values != active.policy.values:
        mismatches.append("referee policy")
    if not mismatches:
        return None
    return (
        "confirmation runtime differs from the active execution configuration "
        f"({', '.join(mismatches)}); refusing before reserve access until "
        "multi-root scientific execution is fully context-bound"
    )


def _spec_hash(spec: dict) -> str:
    """Stable content hash over a ModuleSpec, used to name-and-shame a frozen/executed mismatch
    without dumping either spec's full body into a log line."""
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _spec_fingerprint(spec: dict) -> tuple:
    """The three fields that define what actually got EXECUTED: signal formula, traded series,
    and how the signal maps to a position. Matches spec_gen._embedded_formulaic_signal_spec's own
    reconstruction of these fields (position_map defaults to "sign")."""
    return (
        str(spec.get("signal", "")).strip(),
        str(spec.get("trade_series", "")).strip(),
        str(spec.get("position_map") or "sign").strip().lower(),
    )


def _frozen_pipeline_spec_error(spec: object) -> str | None:
    """Return a pre-mint structural failure for a strict replayable spec.

    Formulaic validation below is deliberately left byte-for-byte in its
    original branch.  Frozen portfolios are admitted only by their canonical
    declaration; no prose or model reconstruction seam is reachable here.
    """
    if not isinstance(spec, dict):
        return "pipeline_spec must be an object"
    if spec.get("claim_type") == "frozen_portfolio":
        try:
            from .pipeline.frozen_portfolio import (
                FrozenPortfolioError, canonical_spec, frozen_spec_hash,
            )
            canonical = canonical_spec(spec)
        except FrozenPortfolioError as exc:
            return f"frozen_portfolio pipeline_spec is invalid: {exc}"
        if spec.get("frozen_spec_hash") != frozen_spec_hash(canonical):
            return "frozen_portfolio pipeline_spec frozen_spec_hash mismatch"
        return None
    required = ("claim_type", "signal", "trade_series")
    missing = [field for field in required if field not in spec]
    if missing:
        return f"pipeline_spec is missing required field(s): {', '.join(missing)}"
    if spec.get("claim_type") != "formulaic_signal":
        return "pipeline_spec claim_type must be formulaic_signal"
    signal = spec.get("signal")
    trade_series = spec.get("trade_series")
    if not isinstance(signal, str) or not signal.strip():
        return "pipeline_spec signal must be a non-empty string"
    if not isinstance(trade_series, str) or not trade_series.strip():
        return "pipeline_spec trade_series must be a non-empty string"
    position_map = spec.get("position_map", "sign")
    if not isinstance(position_map, str) or position_map.strip().lower() not in {
            "sign", "zscore_clip"}:
        return "pipeline_spec position_map must be sign or zscore_clip"
    return None


def _executed_spec_for_claim(
    claim_id: str, *, context: RuntimeContext | None = None,
) -> dict | None:
    """Read back the ACTUALLY-EXECUTED ModuleSpec for a claim from the durable, independent
    record `spec_gen.generate_spec()` writes for every claim it processes (formulaic or not):
    `modules/_specs/<claim_id>.yaml`. This is A2's belt over A1's suspenders -- A1 makes the
    frozen spec the ONLY spec `generate_spec` can produce for a confirmation claim (no LLM
    re-extraction path is reachable), so under the current code these two are the same object by
    construction; A2 re-derives the executed spec independently and re-compares, so a future
    change that reopens the re-extraction path can't silently diverge unnoticed."""
    modules = context.paths.modules if context is not None else config.MODULES
    path = modules / "_specs" / f"{claim_id}.yaml"
    if not path.exists():
        return None
    try:
        loaded = yaml.safe_load(path.read_text())
    except Exception:  # noqa: BLE001 -- an unreadable spec file is a verification failure, not a crash
        return None
    return loaded if isinstance(loaded, dict) else None


def _thaw_reserve(value: object) -> dict:
    def thaw(value):
        if isinstance(value, Mapping):
            return {str(key): thaw(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [thaw(item) for item in value]
        return value

    reserve = thaw(value)
    return reserve if isinstance(reserve, dict) else {}


def _reserve_partition_error(context: RuntimeContext | None = None) -> str | None:
    """Reject an active frozen pool that could alias the main burn namespace."""
    main = _thaw_reserve(
        context.policy.get("CONFIRMATION_RESERVE", {})
        if context is not None else config.CONFIRMATION_RESERVE)
    frozen = _thaw_reserve(
        context.policy.get("FROZEN_PORTFOLIO_RESERVE", {})
        if context is not None else config.FROZEN_PORTFOLIO_RESERVE)
    frozen_epochs = frozen.get("epochs")
    if not isinstance(frozen_epochs, list) or not frozen_epochs:
        return None
    main_id, frozen_id = main.get("reserve_id"), frozen.get("reserve_id")
    if (not isinstance(main_id, str) or not main_id
            or not isinstance(frozen_id, str) or not frozen_id):
        return "frozen portfolio reserve partition requires non-empty distinct reserve_id values"
    if main_id.casefold() == frozen_id.casefold():
        return "frozen portfolio reserve partition shares reserve_id with CONFIRMATION_RESERVE"
    main_epochs = main.get("epochs") if isinstance(main.get("epochs"), list) else []
    main_ids = {item.get("epoch_id").casefold() for item in main_epochs
                if isinstance(item, dict) and isinstance(item.get("epoch_id"), str)}
    frozen_ids = {item.get("epoch_id").casefold() for item in frozen_epochs
                  if isinstance(item, dict) and isinstance(item.get("epoch_id"), str)}
    if main_ids & frozen_ids:
        return "frozen portfolio reserve partition shares epoch_id with CONFIRMATION_RESERVE"
    for frozen_epoch in frozen_epochs:
        if not isinstance(frozen_epoch, dict) or not all(
                key in frozen_epoch for key in ("start", "end")):
            continue
        for main_epoch in main_epochs:
            if (isinstance(main_epoch, dict)
                    and all(key in main_epoch for key in ("start", "end"))
                    and _windows_overlap(frozen_epoch, main_epoch)):
                return (
                    "frozen portfolio reserve partition overlaps "
                    "CONFIRMATION_RESERVE date windows: "
                    f"{frozen_epoch.get('epoch_id')} vs {main_epoch.get('epoch_id')}"
                )
    return None


def _frozen_reserve_partition_active(context: RuntimeContext | None = None) -> bool:
    frozen = _thaw_reserve(
        context.policy.get("FROZEN_PORTFOLIO_RESERVE", {})
        if context is not None else config.FROZEN_PORTFOLIO_RESERVE)
    return isinstance(frozen.get("epochs"), list) and bool(frozen["epochs"])


def _confirmation_reserve(
    context: RuntimeContext | None = None, *, claim_type: str | None = None,
) -> dict:
    """Return the claim's plain-data reserve snapshot.

    The formulaic/default call path deliberately remains the main reserve.  A
    frozen portfolio can opt into its separate pool only after the caller has
    rejected any aliasing partition configuration.
    """
    if claim_type == "frozen_portfolio" and _frozen_reserve_partition_active(context):
        source = (context.policy.get("FROZEN_PORTFOLIO_RESERVE", {})
                  if context is not None else config.FROZEN_PORTFOLIO_RESERVE)
    else:
        source = (context.policy.get("CONFIRMATION_RESERVE", {})
                  if context is not None else config.CONFIRMATION_RESERVE)
    return _thaw_reserve(source)


def validate_firewall(
    candidate: dict,
    epoch: dict | None = None,
    *,
    reserve: dict | None = None,
    min_effective_obs_floor: int | None = None,
) -> tuple[bool, str]:
    reserve = _confirmation_reserve() if reserve is None else reserve
    epochs = [epoch] if epoch is not None else configured_reserve_epochs(
        reserve, min_effective_obs_floor=min_effective_obs_floor)
    if not epochs:
        return False, (
            "`generate specs` needs a confirmation reserve: corpus-derived specs must be confirmed "
            "on data the generator never saw, so declare distinct blind epochs in "
            "PENROSE_CONFIRMATION_RESERVE (each with a unique epoch_id + non-overlapping start/end "
            "+ adequate min_effective_obs). Run `penrose generate` to see readiness. If you just "
            "want testable hypotheses the referee routes, use `penrose generate claims`."
        )
    provenance = candidate.get("data_provenance") or {}
    if not provenance_checkable(provenance, {"epochs": epochs},
                                require_power=epoch is None):
        return False, "refused: candidate provenance is incomplete for reserve comparison"
    for item in epochs:
        if reserve_intersects(provenance, {"epochs": [item]}):
            return False, (
                f"refused: candidate/corpus provenance intersects confirmation epoch "
                f"{item.get('epoch_id')}")
    return True, "ok"


def _load(
    run_id: str, *, context: RuntimeContext | None = None,
) -> tuple[Path, dict, list[dict]]:
    run_id = _validate_run_id(run_id)
    archives = (
        context.paths.synthesis_archives
        if context is not None
        else config.SYNTHESIS_ARCHIVES
    )
    root = archives / run_id
    if not _run_artifact_exists(root, root / "manifest.json"):
        raise FileNotFoundError(
            f"synthesis run not found: '{run_id}'. No registered run with that id "
            f"(looked in {root}). List runs under {archives} or "
            "create one first with `penrose generate specs`.")
    manifest = _load_run_manifest(root, run_id, "synthesized_hypothesis")
    rows = _read_jsonl(root / "candidates.normalized.jsonl", root=root)
    _validate_archived_claim_ids(run_id, rows)
    return root, manifest, rows


def _validate_archived_claim_ids(run_id: str, rows: list[dict]) -> None:
    """Require normalized candidates to retain their deterministic run-bound IDs."""
    pattern = re.compile(rf"{re.escape(run_id)}-c[0-9]{{1,6}}")
    claim_ids = []
    for row in rows:
        claim_id = row.get("claim_id") if isinstance(row, dict) else None
        if (not isinstance(claim_id, str) or len(claim_id) > 160
                or pattern.fullmatch(claim_id) is None):
            raise ValueError("archived normalized candidate has an unsafe or foreign claim_id")
        claim_ids.append(claim_id)
    if (len(set(claim_ids)) != len(claim_ids)
            or len({claim_id.casefold() for claim_id in claim_ids}) != len(claim_ids)):
        raise ValueError("archived normalized candidate claim_ids are not unique")


def _claim(
    run_id: str,
    row: dict,
    epoch: dict,
    whole_search: int,
    *,
    confirmation_denominator: int | None = None,
    reserve: dict | None = None,
    context: RuntimeContext | None = None,
) -> Claim:
    raw = row.get("raw") or {}
    # A1: carry the archived, FROZEN pipeline_spec into the confirmation claim so
    # spec_gen._embedded_formulaic_signal_spec (keyed on data_provenance["formulaic_signal_spec"])
    # replays it verbatim instead of re-extracting a strategy from the shared source.md prose.
    pipeline_spec = row.get("pipeline_spec")
    reserve = _confirmation_reserve(context) if reserve is None else reserve
    data_provenance = {
        "confirmation_reserve_id": reserve.get("reserve_id"),
        "confirmation_epoch_id": epoch["epoch_id"],
        "periods": [{"start": epoch["start"], "end": epoch["end"]}],
        "data_domains": epoch.get("data_domains", []),
        "datasets": epoch.get("datasets", []),
        "discovery_search_denominator": whole_search,
        "confirmation_search_denominator": confirmation_denominator or whole_search,
    }
    if pipeline_spec is not None:
        if pipeline_spec.get("claim_type") == "frozen_portfolio":
            # This is a strict dispatch, not a fallback.  The dedicated
            # executor receives only the original hash-bound declaration.
            data_provenance["frozen_portfolio_spec"] = pipeline_spec
            data_provenance["execution"] = copy.deepcopy(
                pipeline_spec.get("costs", {}).get("execution", {})
            )
        else:
            data_provenance["formulaic_signal_spec"] = pipeline_spec
        data_provenance["frozen_spec_sha256"] = _spec_hash(pipeline_spec)
    return Claim(
        claim_id=f"{row['claim_id']}-confirm-{epoch['epoch_id']}",
        statement=str(raw.get("statement", "")),
        mechanism=str(raw.get("mechanism", "")),
        scope=str(raw.get("scope", "")),
        horizon=str(raw.get("horizon", "")),
        source_id=f"{run_id}-confirmation-{epoch['epoch_id']}",
        source_span=str(raw.get("statement", "")),
        claimed_metric_quote="",
        applicable_strategy_class=str(raw.get("strategy_class", "synthesized-family")),
        source_type="confirmation",
        search_cohort_id=run_id,
        search_denominator=confirmation_denominator or whole_search,
        raw_hypothesis_id=row.get("raw_hypothesis_id"),
        data_provenance=data_provenance,
        # A3: confirmation is the authoritative re-adjudication seam -- it declared its own
        # search_cohort_id/search_denominator above (the monotone confirmation floor, never less
        # than the whole-search count), and pipeline/run.py::_register_run_cohorts must not
        # overwrite them.
        cohort_authoritative=True,
    )


def _load_or_derive_shortlist(root: Path, run_id: str, manifest: dict, rows: list[dict]) -> tuple[dict | None, str | None]:
    """Load the frozen `confirmation_shortlist.json` written at discovery completion (W2). For a
    LEGACY run (status complete, no shortlist file -- discovery predates this work order), derive
    the shortlist deterministically from the archived discovery outcomes at first confirm
    attempt, write it immutably (`derived_post_hoc: true`), then proceed. Never guess: if the
    discovery verdict for an admitted candidate is not recoverable from the archive, refuse and
    name exactly what's missing rather than silently treating it as not-shortlisted or shortlisted.

    Returns (shortlist, None) on success, or (None, refusal_reason) on failure.
    """
    path = root / "confirmation_shortlist.json"
    if _run_artifact_exists(root, path):
        try:
            shortlist = _read_run_json(root, path)
        except Exception as e:  # noqa: BLE001 -- a corrupt artifact is a refusal, not a crash
            return None, f"confirmation_shortlist.json is unreadable: {type(e).__name__}: {e}"
        try:
            _validate_loaded_shortlist(shortlist, run_id, manifest, rows)
        except ValueError as e:
            return None, f"confirmation_shortlist.json is invalid: {e}"
        _immutable_run_create(root, path, _read_run_bytes(root, path))
        return shortlist, None

    from .synthesize import build_confirmation_shortlist, missing_admitted_verdicts

    discovery_decisions = list((manifest.get("pipeline_run") or {}).get("decisions") or [])
    missing = missing_admitted_verdicts(rows, discovery_decisions)
    if missing:
        return None, (
            "legacy run has no confirmation_shortlist.json and discovery outcomes are not "
            "recoverable from the archive for admitted claim(s) "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''} (manifest.pipeline_run.decisions "
            "missing/incomplete); refusing rather than guess")

    try:
        shortlist = build_confirmation_shortlist(
            run_id, rows, discovery_decisions, derived_post_hoc=True)
    except ValueError as e:
        # Audit T-3: manifest-vs-ledger divergence -- never freeze a shortlist from records
        # that disagree; the operator resolves which record is honest first.
        return None, str(e)
    try:
        _validate_loaded_shortlist(shortlist, run_id, manifest, rows)
    except ValueError as e:
        return None, f"derived confirmation shortlist is invalid: {e}"
    _write_immutable(path, json.dumps(shortlist, indent=2, default=str), root=root)
    return shortlist, None


def _validate_loaded_shortlist(
        shortlist: dict, run_id: str, manifest: dict, rows: list[dict]) -> None:
    """Recompute shortlist semantics; the stored artifact is never authority."""
    from .synthesize import SHORTLIST_RULE, build_confirmation_shortlist

    required = {
        "schema_version", "rule", "engine_version", "run_id", "candidates",
        "decision_ids_consulted", "derived_post_hoc", "generated_at",
    }
    if set(shortlist) != required:
        raise ValueError("schema fields do not exactly match the confirmation shortlist contract")
    if type(shortlist.get("schema_version")) is not int or shortlist["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    if shortlist.get("run_id") != run_id or shortlist.get("rule") != SHORTLIST_RULE:
        raise ValueError("run_id or fixed shortlist rule does not match this synthesis run")
    if (not isinstance(shortlist.get("engine_version"), str)
            or not shortlist["engine_version"]
            or not isinstance(shortlist.get("generated_at"), str)
            or not shortlist["generated_at"]
            or type(shortlist.get("derived_post_hoc")) is not bool):
        raise ValueError("shortlist provenance fields have invalid types")
    consulted = shortlist.get("decision_ids_consulted")
    if (not isinstance(consulted, list)
            or any(not isinstance(item, str) or not item for item in consulted)
            or consulted != sorted(set(consulted))):
        raise ValueError("decision_ids_consulted must be a sorted unique string list")

    admitted_ids = [row["claim_id"] for row in rows if row.get("admitted") is True]
    candidates = shortlist.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != len(admitted_ids):
        raise ValueError("candidate coverage must exactly match all admitted normalized rows")
    candidate_ids = []
    candidate_fields = {"claim_id", "discovery_verdict", "decision_id", "shortlisted"}
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != candidate_fields:
            raise ValueError("candidate rows do not match the strict shortlist schema")
        claim_id = candidate.get("claim_id")
        if (not isinstance(claim_id, str)
                or not isinstance(candidate.get("discovery_verdict"), str)
                or type(candidate.get("shortlisted")) is not bool
                or (candidate.get("decision_id") is not None
                    and (not isinstance(candidate.get("decision_id"), str)
                         or not candidate.get("decision_id")))):
            raise ValueError("candidate row fields have invalid types")
        candidate_ids.append(claim_id)
    if (candidate_ids != admitted_ids or len(set(candidate_ids)) != len(candidate_ids)
            or len({item.casefold() for item in candidate_ids}) != len(candidate_ids)):
        raise ValueError("candidate IDs must uniquely cover admitted rows in normalized order")

    pipeline_run = manifest.get("pipeline_run")
    if not isinstance(pipeline_run, dict) or not isinstance(pipeline_run.get("decisions"), list):
        raise ValueError("manifest.pipeline_run.decisions must be a list")
    discovery_decisions = list(pipeline_run["decisions"])
    admitted_set = set(admitted_ids)
    relevant = [item for item in discovery_decisions
                if isinstance(item, dict) and item.get("claim_id") in admitted_set]
    decision_ids = [item.get("claim_id") for item in relevant]
    if (len(relevant) != len(admitted_ids) or len(set(decision_ids)) != len(decision_ids)
            or set(decision_ids) != admitted_set):
        raise ValueError("archived discovery decisions do not cover admitted candidates exactly once")
    expected = build_confirmation_shortlist(
        run_id, rows, discovery_decisions,
        derived_post_hoc=shortlist["derived_post_hoc"],
    )
    if candidates != expected["candidates"]:
        raise ValueError("stored candidates diverge from recomputed discovery watch verdicts")
    if consulted != expected["decision_ids_consulted"]:
        raise ValueError("stored decision ledger references diverge from recomputed evidence")


def _pre_registration_divergence(detail: str, *, claim_id: str | None = None) -> dict:
    failure = {"reason": "pre_registration_divergence", "detail": detail}
    if claim_id is not None:
        failure["claim_id"] = claim_id
    return failure


def _load_and_verify_pre_registration(
    root: Path,
    run_id: str,
    manifest: dict,
    rows: list[dict],
    shortlist: dict,
) -> tuple[dict[str, dict], str, str | None, list[dict]]:
    """Verify the discovery-time contract without consulting reserve state."""
    path = root / "pre_registration.json"
    anchored = manifest.get("pre_registration_sha256")
    exists = _run_artifact_exists(root, path)
    if not exists and anchored is None:
        return {}, "derived_post_hoc", None, []
    if not exists:
        return {}, "canonical", None, [
            _pre_registration_divergence(
                "the manifest anchors pre_registration.json but the artifact is missing"
            )
        ]
    if not isinstance(anchored, str) or re.fullmatch(r"[0-9a-f]{64}", anchored) is None:
        return {}, "canonical", None, [
            _pre_registration_divergence(
                "pre_registration.json exists without a valid hash-linked manifest anchor"
            )
        ]
    try:
        raw = _read_run_bytes(root, path)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != anchored:
            return {}, "canonical", anchored, [
                _pre_registration_divergence(
                    "pre_registration.json bytes do not match the hash-linked manifest anchor"
                )
            ]
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("artifact must contain an object")
        _immutable_run_create(root, path, raw)
    except Exception as exc:  # noqa: BLE001 -- refusal boundary, never a traceback
        return {}, "canonical", anchored, [
            _pre_registration_divergence(
                f"pre_registration.json is unreadable: {type(exc).__name__}: {exc}"
            )
        ]
    if payload.get("schema_version") != 1 or payload.get("run_id") != run_id:
        return {}, "canonical", anchored, [
            _pre_registration_divergence(
                "pre-registration schema_version or run_id does not match this run"
            )
        ]

    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return {}, "canonical", anchored, [
            _pre_registration_divergence("pre-registration candidates must be a list")
        ]
    by_claim: dict[str, dict] = {}
    for item in candidates:
        claim_id = item.get("claim_id") if isinstance(item, dict) else None
        if not isinstance(claim_id, str) or claim_id in by_claim:
            return {}, "canonical", anchored, [
                _pre_registration_divergence(
                    "pre-registration candidate identities are invalid or duplicated"
                )
            ]
        by_claim[claim_id] = item

    shortlisted_ids = {
        item.get("claim_id")
        for item in shortlist.get("candidates", [])
        if isinstance(item, dict) and item.get("shortlisted") is True
    }
    if set(by_claim) != shortlisted_ids:
        return by_claim, "canonical", anchored, [
            _pre_registration_divergence(
                "pre-registration candidates do not exactly cover the frozen shortlist"
            )
        ]

    actual_artifacts = {}
    for name, artifact_path in (
        ("source_sha256", root / "source.md"),
        ("normalized_candidates_sha256", root / "candidates.normalized.jsonl"),
        ("confirmation_shortlist_sha256", root / "confirmation_shortlist.json"),
    ):
        try:
            actual_artifacts[name] = hashlib.sha256(
                _read_run_bytes(root, artifact_path)
            ).hexdigest()
        except Exception as exc:  # noqa: BLE001
            return by_claim, "canonical", anchored, [
                _pre_registration_divergence(
                    f"{artifact_path.name} cannot be verified: {type(exc).__name__}: {exc}"
                )
            ]

    from .pipeline import confirmation_eval

    decisions = {
        item.get("claim_id"): item
        for item in list((manifest.get("pipeline_run") or {}).get("decisions") or [])
        if isinstance(item, dict) and item.get("claim_id") in shortlisted_ids
    }
    failures = []
    for row in rows:
        claim_id = row.get("claim_id")
        if claim_id not in shortlisted_ids:
            continue
        frozen = by_claim[claim_id]
        spec = row.get("pipeline_spec")
        if not isinstance(spec, dict) or _spec_hash(spec) != frozen.get("frozen_spec_sha256"):
            failures.append(_pre_registration_divergence(
                "candidate pipeline_spec digest differs from discovery-time pre-registration",
                claim_id=claim_id,
            ))
            continue
        try:
            if spec.get("claim_type") == "frozen_portfolio":
                row_direction = frozen_direction = "positive"
            else:
                row_direction = confirmation_eval.canonical_expected_direction(
                    spec.get("confirmation_expected_direction")
                )
                frozen_direction = confirmation_eval.canonical_expected_direction(
                    frozen.get("expected_direction")
                )
        except ValueError as exc:
            failures.append(_pre_registration_divergence(
                f"expected direction is missing or ambiguous: {exc}", claim_id=claim_id
            ))
            continue
        if row_direction != frozen_direction:
            failures.append(_pre_registration_divergence(
                "candidate expected direction differs from discovery-time pre-registration",
                claim_id=claim_id,
            ))
            continue
        decision = decisions.get(claim_id)
        if not isinstance(decision, dict):
            failures.append(_pre_registration_divergence(
                "archived discovery decision is missing", claim_id=claim_id
            ))
            continue
        if hashlib.sha256(_canonical_bytes(decision)).hexdigest() != frozen.get(
                "discovery_decision_sha256"):
            failures.append(_pre_registration_divergence(
                "discovery decision digest differs from discovery-time pre-registration",
                claim_id=claim_id,
            ))
            continue
        if confirmation_eval.discovery_effect(decision) != frozen.get("discovery_effect"):
            failures.append(_pre_registration_divergence(
                "discovery effect field or value differs from discovery-time pre-registration",
                claim_id=claim_id,
            ))
            continue
        digests = frozen.get("artifact_digests")
        if not isinstance(digests, dict) or any(
                digests.get(name) != digest for name, digest in actual_artifacts.items()):
            failures.append(_pre_registration_divergence(
                "source, normalized-candidate, or shortlist artifact digest diverged",
                claim_id=claim_id,
            ))
            continue
        if digests.get("normalized_candidate_sha256") != hashlib.sha256(
                _canonical_bytes(row)).hexdigest():
            failures.append(_pre_registration_divergence(
                "normalized candidate digest differs from discovery-time pre-registration",
                claim_id=claim_id,
            ))
    return by_claim, "canonical", anchored, failures


def _restrict_bundle(bundle, epoch: dict):
    """Enforce an optional dataset-level reserve allowlist in addition to the time window."""
    allowed = set(map(str, epoch.get("datasets") or []))
    if not allowed:
        return bundle
    series_items = (
        dict.items(bundle.series)
        if isinstance(bundle.series, dict)
        else bundle.series.items()
    )
    bundle.series = {k: v for k, v in series_items if k in allowed}
    return bundle


def _usable_observations(bundle) -> int:
    """Conservatively count rows available across the restricted confirmation bundle."""
    counts = []
    series_map = getattr(bundle, "series", {}) or {}
    series_values = (
        dict.values(series_map) if isinstance(series_map, dict) else series_map.values()
    )
    for item in series_values:
        if getattr(item, "available", True) is False:
            continue
        data = getattr(item, "data", None)
        if data is None:
            counts.append(0)
            continue
        try:
            counts.append(max(0, int(data.dropna().shape[0])))
        except (AttributeError, TypeError, ValueError):
            try:
                counts.append(max(0, len(data)))
            except TypeError:
                counts.append(0)
    return min(counts, default=0)


def _reserve_bars_per_year(bundle) -> float:
    """A conservative, non-executing cadence bound for the pre-burn raw-N gate."""
    from .data.granularity import infer_bars_per_year

    inferred = []
    series_map = getattr(bundle, "series", {}) or {}
    values = dict.values(series_map) if isinstance(series_map, dict) else series_map.values()
    for item in values:
        value = infer_bars_per_year(getattr(item, "data", None))
        if value is not None:
            inferred.append(float(value))
    # Formulaic execution derives cadence from the same reserve index.  Unknown cadence gets
    # the conventional daily upper bound, which can only make the pre-burn gate stricter.
    return max(inferred, default=365.25)


_GRADUATION_NON_ELIGIBLE = frozenset({
    "cannot_confirm",
    "failed_on_reserve",
    "inconclusive",
    "refuted_on_reserve",
    "underpowered",
    "refused",
    "unattempted",
})
_GRADUATION_READ_ERRORS = (
    ArtifactWriteFailure,
    EngineInvariantError,
    FileNotFoundError,
    IsADirectoryError,
    KeyError,
    NotADirectoryError,
    OSError,
    RecursionError,
    TypeError,
    UnicodeError,
    ValueError,
)


def _graduation_refusal(reason: str) -> dict:
    return {"status": "refused", "reason": reason}


def _graduation_inputs(
    root: Path,
    run_id: str,
    manifest: dict,
    rows: list[dict],
) -> tuple[dict | None, bytes | None, dict[str, dict], str | None, str | None]:
    """Load only the terminal aggregate and the canonical discovery-time contract."""
    confirmation_path = root / "confirmation.json"
    if not _run_artifact_exists(root, confirmation_path):
        return None, None, {}, None, "terminal confirmation.json is missing"
    try:
        confirmation_raw = _read_run_bytes(root, confirmation_path)
        confirmation = json.loads(confirmation_raw.decode("utf-8"))
        if not isinstance(confirmation, dict):
            raise ValueError("confirmation aggregate must contain an object")
        _immutable_run_create(root, confirmation_path, confirmation_raw)
    except _GRADUATION_READ_ERRORS as exc:
        return None, None, {}, None, (
            f"terminal confirmation.json is unreadable: {type(exc).__name__}: {exc}"
        )
    if confirmation.get("status") != "complete":
        return None, None, {}, None, "confirmation.json is not a terminal complete aggregate"
    if not isinstance(confirmation.get("candidate_results"), list):
        return None, None, {}, None, "confirmation.json candidate_results must be a list"

    shortlist_path = root / "confirmation_shortlist.json"
    try:
        shortlist = _read_run_json(root, shortlist_path)
        _validate_loaded_shortlist(shortlist, run_id, manifest, rows)
    except _GRADUATION_READ_ERRORS as exc:
        return None, None, {}, None, (
            f"confirmation shortlist cannot be verified: {type(exc).__name__}: {exc}"
        )
    (pre_registered, pre_status, pre_sha256, failures) = (
        _load_and_verify_pre_registration(root, run_id, manifest, rows, shortlist)
    )
    if pre_status != "canonical" or pre_sha256 is None:
        return None, None, {}, None, "canonical pre_registration.json is missing"
    if failures:
        detail = failures[0].get("detail", "pre-registration verification failed")
        return None, None, {}, None, f"pre_registration.json cannot be verified: {detail}"
    result_claim_ids = []
    for item in confirmation["candidate_results"]:
        confirmation_claim_id = item.get("claim_id") if isinstance(item, dict) else None
        epoch_id = item.get("epoch_id") if isinstance(item, dict) else None
        if not isinstance(confirmation_claim_id, str) or not isinstance(epoch_id, str):
            return None, None, {}, None, "confirmation.json contains a malformed candidate result"
        matches = [
            claim_id for claim_id in pre_registered
            if confirmation_claim_id == f"{claim_id}-confirm-{epoch_id}"
        ]
        if len(matches) != 1:
            return None, None, {}, None, "confirmation.json contains a foreign candidate result"
        result_claim_ids.append(matches[0])
    if len(set(result_claim_ids)) != len(result_claim_ids):
        return None, None, {}, None, "confirmation.json contains duplicate candidate results"
    if not set(result_claim_ids) <= set(pre_registered):
        return None, None, {}, None, "confirmation.json contains a foreign candidate result"
    return confirmation, confirmation_raw, pre_registered, pre_sha256, None


def _attempt_and_burn_references(
    archives: Path,
    root: Path,
    epoch_id: str,
    confirmation_test_id: str,
) -> tuple[dict | None, dict | None, str | None]:
    """Resolve ledger and burn pointers without consulting a candidate checkpoint."""
    try:
        entries = _attempt_entries(archives, epoch_id, create=False)
    except _GRADUATION_READ_ERRORS as exc:
        return None, None, f"attempt ledger is unreadable: {type(exc).__name__}: {exc}"
    matching = [
        (sequence, digest, path, entry)
        for sequence, digest, path, _raw, entry in entries
        if entry.get("confirmation_test_id") == confirmation_test_id
    ]
    scheduled = next((item for item in matching if item[3].get("result_status") == "scheduled"), None)
    terminal = next(
        (item for item in reversed(matching) if item[3].get("result_status") != "scheduled"),
        None,
    )
    if scheduled is None or terminal is None:
        return None, None, "attempt ledger lacks scheduled and terminal records"
    attempt_reference = {
        "scheduled": {
            "sequence": scheduled[0],
            "path": str(scheduled[2]),
            "sha256": scheduled[1],
        },
        "terminal": {
            "sequence": terminal[0],
            "path": str(terminal[2]),
            "sha256": terminal[1],
            "result_status": terminal[3].get("result_status"),
        },
    }

    burn_paths = (
        root / "confirmation_locks" / epoch_id / f"{confirmation_test_id}.lock",
        root / "confirmation_locks" / f"{epoch_id}.lock",
    )
    burn_path = next((path for path in burn_paths if _run_artifact_exists(root, path)), None)
    if burn_path is None:
        return attempt_reference, None, "confirmation burn record is missing"
    try:
        burn_sha256 = hashlib.sha256(_read_run_bytes(root, burn_path)).hexdigest()
    except _GRADUATION_READ_ERRORS as exc:
        return attempt_reference, None, (
            f"confirmation burn record is unreadable: {type(exc).__name__}: {exc}"
        )
    return attempt_reference, {
        "path": str(burn_path),
        "sha256": burn_sha256,
    }, None


def _graduation_candidate_records(
    root: Path,
    confirmation: dict,
    pre_registered: dict[str, dict],
    pre_registration_sha256: str,
    *,
    archives: Path,
) -> tuple[list[dict], list[dict]]:
    results_by_claim: dict[str, dict] = {}
    for item in confirmation["candidate_results"]:
        confirmation_claim_id = item.get("claim_id") if isinstance(item, dict) else None
        epoch_id = item.get("epoch_id") if isinstance(item, dict) else None
        matches = [
            claim_id for claim_id in pre_registered
            if confirmation_claim_id == f"{claim_id}-confirm-{epoch_id}"
        ]
        if len(matches) != 1:
            continue
        results_by_claim[matches[0]] = item

    records = []
    proposals = []
    confirmation_sha256 = hashlib.sha256(
        _read_run_bytes(root, root / "confirmation.json")
    ).hexdigest()
    for claim_id, frozen in pre_registered.items():
        result = results_by_claim.get(claim_id)
        status = "unattempted"
        test_id = None
        epoch_id = None
        confirmation_record = {}
        reason = "unattempted"
        attempt_reference = None
        burn_reference = None
        if isinstance(result, dict):
            status = result.get("status")
            test_id = result.get("confirmation_test_id")
            epoch_id = result.get("epoch_id")
            confirmation_record = (
                result.get("confirmation_record")
                if isinstance(result.get("confirmation_record"), dict)
                else {}
            )
            reason = str(status or "malformed_confirmation_status")

        valid_identity = (
            isinstance(test_id, str)
            and re.fullmatch(r"[0-9a-f]{64}", test_id) is not None
            and isinstance(epoch_id, str)
        )
        ledger_error = None
        if valid_identity:
            attempt_reference, burn_reference, ledger_error = _attempt_and_burn_references(
                archives, root, epoch_id, test_id
            )
        elif result is not None:
            ledger_error = "terminal confirmation identity is malformed"

        nested_status = confirmation_record.get("status")
        frozen_spec_sha256 = frozen.get("frozen_spec_sha256")
        scheduled_frozen = {}
        if isinstance(attempt_reference, dict):
            scheduled_path = Path(attempt_reference["scheduled"]["path"])
            try:
                scheduled_entry = _read_run_json(archives, scheduled_path)
                scheduled_frozen = (
                    scheduled_entry.get("frozen")
                    if isinstance(scheduled_entry.get("frozen"), dict)
                    else {}
                )
            except _GRADUATION_READ_ERRORS as exc:
                ledger_error = f"scheduled attempt cannot be verified: {type(exc).__name__}: {exc}"
        scheduled_fp = (scheduled_frozen.get("frozen_portfolio")
                        if isinstance(scheduled_frozen.get("frozen_portfolio"), dict)
                        else None)
        is_frozen_portfolio = scheduled_fp is not None
        ledger_matches = (
            ledger_error is None
            and isinstance(attempt_reference, dict)
            and scheduled_frozen.get("spec_hash") == frozen_spec_sha256
            and scheduled_frozen.get("pre_registration_sha256") == pre_registration_sha256
            and attempt_reference["terminal"].get("result_status") == "complete"
        )
        confirmation_matches = (
            isinstance(result, dict)
            and isinstance(result.get("pre_registration"), dict)
            and result["pre_registration"].get("status") == "canonical"
            and result["pre_registration"].get("sha256") == pre_registration_sha256
            and result.get("discovery_verdict_hash")
            == frozen.get("discovery_decision_sha256")
        )
        if is_frozen_portfolio:
            verification = scheduled_fp.get("verification")
            executed_portfolio = confirmation_record.get("executed_spec")
            executed_portfolio = executed_portfolio if isinstance(executed_portfolio, dict) else {}
            fp_integrity = (
                isinstance(verification, dict)
                and verification.get("tier") in {"preregistered", "public_source", "research_ledger"}
                and isinstance(verification.get("holdout"), dict)
                and isinstance(verification.get("lineage_key"), str)
                and isinstance(scheduled_fp.get("frozen_spec_hash"), str)
                and executed_portfolio.get("frozen_spec_hash")
                == scheduled_fp.get("frozen_spec_hash")
            )
            ledger_matches = ledger_matches and (
                scheduled_fp.get("frozen_spec_hash")
                == executed_portfolio.get("frozen_spec_hash")
            )
            confirmation_matches = confirmation_matches and fp_integrity
        else:
            fp_integrity = True
        eligible = (
            status == "confirmed"
            and nested_status == "confirmed"
            and ledger_matches
            and confirmation_matches
            and burn_reference is not None
            and fp_integrity
        )
        record = {
            "claim_id": claim_id,
            "confirmation_test_id": test_id,
            "confirmation_status": status,
            "disposition": "awaiting_human_p9" if eligible else "not_graduated",
        }
        if not eligible:
            if status == "confirmed" and nested_status != "confirmed":
                reason = "confirmation aggregate and record status diverge"
            elif status == "confirmed" and ledger_error:
                reason = ledger_error
            elif status == "confirmed" and not ledger_matches:
                reason = "confirmation attempt does not match frozen pre-registration"
            elif status == "confirmed" and not fp_integrity:
                reason = "frozen portfolio confirmation lacks verified tier/holdout integrity"
            elif status == "confirmed" and not confirmation_matches:
                reason = "confirmation result does not match frozen pre-registration"
            elif status not in _GRADUATION_NON_ELIGIBLE:
                reason = f"non-eligible confirmation status: {status}"
            record["reason"] = reason
        records.append(record)
        if not eligible:
            continue

        proposal_id = hashlib.sha256(
            (pre_registration_sha256 + test_id).encode("utf-8")
        ).hexdigest()
        proposals.append({
            "type": "decision",
            "proposal_kind": "confirmation_graduation",
            "verdict": "research-supported",
            "proposal_id": proposal_id,
            "status": "pending",
            "run_id": confirmation.get("run_id") or root.name,
            "claim_id": claim_id,
            "confirmation_test_id": test_id,
            "epoch_id": epoch_id,
            "dsr": confirmation_record.get("dsr"),
            "psr": confirmation_record.get("psr"),
            "oos_sharpe": confirmation_record.get("oos_sharpe"),
            "pre_registered_direction": frozen.get("expected_direction"),
            "frozen_spec_sha256": frozen_spec_sha256,
            "pre_registration_sha256": pre_registration_sha256,
            "confirmation_json": str(root / "confirmation.json"),
            "confirmation_sha256": confirmation_sha256,
            "discovery_decision_sha256": frozen.get("discovery_decision_sha256"),
            "attempt_reference": attempt_reference,
            "burn_reference": burn_reference,
            "frozen_portfolio_confirmation": (
                {
                    "tier": scheduled_fp["verification"]["tier"],
                    "holdout": scheduled_fp["verification"]["holdout"],
                    "lineage_key": scheduled_fp["verification"]["lineage_key"],
                    "frozen_spec_hash": scheduled_fp["frozen_spec_hash"],
                    "execution_evidence": confirmation_record.get("execution_evidence"),
                } if is_frozen_portfolio else None
            ),
        })
    return records, proposals


def _existing_proposal_ids(path: Path) -> set[str] | None:
    if not path.exists():
        return set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return None
    proposal_ids = set()
    for line in lines:
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            continue
        if isinstance(row, dict) and isinstance(row.get("proposal_id"), str):
            proposal_ids.add(row["proposal_id"])
    return proposal_ids


def _project_graduation_locked(
    root: Path,
    run_id: str,
    manifest: dict,
    rows: list[dict],
    *,
    context: RuntimeContext,
) -> dict:
    confirmation, confirmation_raw, pre_registered, pre_sha256, refusal = (
        _graduation_inputs(root, run_id, manifest, rows)
    )
    if refusal is not None or confirmation is None or confirmation_raw is None or pre_sha256 is None:
        return _graduation_refusal(refusal or "graduation inputs are unavailable")
    try:
        records, proposals = _graduation_candidate_records(
            root,
            confirmation,
            pre_registered,
            pre_sha256,
            archives=context.paths.synthesis_archives,
        )
        graduation = {
            "schema_version": 1,
            "run_id": run_id,
            "confirmation_sha256": hashlib.sha256(confirmation_raw).hexdigest(),
            "pre_registration_sha256": pre_sha256,
            "candidates": records,
        }
        graduation_path = root / "graduation.json"
        graduation_bytes = _json_artifact_bytes(graduation)
        _immutable_run_create(root, graduation_path, graduation_bytes)
        graduation_sha256 = hashlib.sha256(graduation_bytes).hexdigest()
        latest_manifest = _load_run_manifest(root, run_id, "synthesized_hypothesis")
        anchored_manifest = {
            **latest_manifest,
            "graduation_sha256": graduation_sha256,
            "graduation_schema_version": 1,
        }
        _append_run_manifest(anchored_manifest)
    except _GRADUATION_READ_ERRORS as exc:
        return _graduation_refusal(
            f"graduation artifact could not be projected: {type(exc).__name__}: {exc}"
        )

    existing = _existing_proposal_ids(config.REVIEW_QUEUE)
    if existing is None:
        return _graduation_refusal("graduation queue cannot be read safely")
    enqueued = 0
    queued_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        for proposal in proposals:
            if proposal["proposal_id"] in existing:
                continue
            storage.locked_append(
                config.REVIEW_QUEUE,
                serialized=(
                    json.dumps({**proposal, "queued_at": queued_at}, default=str) + "\n"
                ).encode("utf-8"),
            )
            existing.add(proposal["proposal_id"])
            enqueued += 1
    except _GRADUATION_READ_ERRORS as exc:
        return _graduation_refusal(
            f"graduation queue projection failed: {type(exc).__name__}: {exc}"
        )
    return {
        "status": "complete",
        "graduation_json": str(root / "graduation.json"),
        "graduation_sha256": graduation_sha256,
        "eligible": len(proposals),
        "enqueued": enqueued,
    }


def project_graduation(
    run_id: str,
    *,
    context: RuntimeContext | None = None,
) -> dict:
    """Project a terminal confirmation aggregate toward the human-only P9 gate."""
    try:
        validated_run_id = _validate_run_id(run_id)
        context = context or RuntimeContext.from_config()
        with storage.operation_lock(_operation_lock_target(context)):
            root, manifest, rows = _load(validated_run_id, context=context)
            return _project_graduation_locked(
                root, validated_run_id, manifest, rows, context=context
            )
    except _GRADUATION_READ_ERRORS as exc:
        return _graduation_refusal(
            f"graduation projection refused: {type(exc).__name__}: {exc}"
        )


def verify_confirmation_graduation(
    queue_row: dict,
    *,
    context: RuntimeContext | None = None,
) -> tuple[dict | None, str | None]:
    """Reconstruct one P9 proposal from immutable authority, never from queue claims."""
    if not isinstance(queue_row, dict):
        return None, "review row must contain an object"
    run_id = queue_row.get("run_id")
    try:
        validated_run_id = _validate_run_id(run_id)
        context = context or RuntimeContext.from_config()
        root, manifest, rows = _load(validated_run_id, context=context)
        confirmation, _raw, pre_registered, pre_sha256, refusal = _graduation_inputs(
            root, validated_run_id, manifest, rows
        )
        if refusal is not None or confirmation is None or pre_sha256 is None:
            return None, refusal or "graduation authority is unavailable"
        _records, proposals = _graduation_candidate_records(
            root,
            confirmation,
            pre_registered,
            pre_sha256,
            archives=context.paths.synthesis_archives,
        )
    except _GRADUATION_READ_ERRORS as exc:
        return None, f"graduation authority cannot be verified: {type(exc).__name__}: {exc}"

    proposal_id = queue_row.get("proposal_id")
    authoritative = next(
        (proposal for proposal in proposals if proposal.get("proposal_id") == proposal_id),
        None,
    )
    if authoritative is None:
        return None, "no genuinely confirmed candidate matches this graduation proposal"
    referenced_fields = (
        "type",
        "proposal_kind",
        "verdict",
        "proposal_id",
        "run_id",
        "claim_id",
        "confirmation_test_id",
        "epoch_id",
        "dsr",
        "psr",
        "oos_sharpe",
        "pre_registered_direction",
        "frozen_spec_sha256",
        "pre_registration_sha256",
        "confirmation_json",
        "confirmation_sha256",
        "discovery_decision_sha256",
        "attempt_reference",
        "burn_reference",
        "frozen_portfolio_confirmation",
    )
    mismatches = [
        field for field in referenced_fields
        if queue_row.get(field) != authoritative.get(field)
    ]
    if mismatches:
        return None, (
            "review row diverges from immutable confirmation authority: "
            + ", ".join(mismatches)
        )
    return authoritative, None


def confirm_run(run_id: str, *, context: RuntimeContext | None = None) -> dict:
    validated_run_id = _validate_run_id(run_id)
    context = context or RuntimeContext.from_config()
    partition_error = _reserve_partition_error(context)
    if partition_error is not None:
        return {"status": "needs_review", "reason": partition_error,
                "holdout_consumed": False}
    refusal = _context_compatibility_refusal(context)
    if refusal is not None:
        return {"status": "refused", "reason": refusal}
    # Confirmation persistence is a multi-artifact operation. The stable
    # target's sidecar lives outside every run directory and is safe before a
    # run directory exists; holdout authority itself is explicit per run.
    try:
        with storage.operation_lock(_operation_lock_target(context)):
            return _confirm_run_locked(validated_run_id, context=context)
    except ConfirmationAttemptHistoryError as exc:
        return {
            "status": "needs_review",
            "reason": f"confirmation attempt history unavailable: {exc}",
            "holdout_consumed": False,
        }


def _harvest_refusal(code: str, message: str, **details) -> dict:
    return {
        "status": "refused",
        "reason": code,
        "message": message,
        "holdout_consumed": False,
        **details,
    }


def _fresh_harvest_marker(result: dict, live_view: dict) -> str | None:
    """Return the completed harvest's run only while its pool annotation is fresh."""
    if result.get("status") != "complete":
        return None
    selected = result.get("selected")
    runs = live_view.get("runs")
    if not isinstance(selected, dict) or not isinstance(runs, dict):
        return None
    run_id = selected.get("run_id")
    run = runs.get(run_id)
    if not isinstance(run_id, str) or not isinstance(run, dict):
        return None
    return run_id if run.get("state") == "fresh" else None


def confirm_harvest(
    harvest_id: str,
    *,
    context: RuntimeContext | None = None,
) -> dict:
    """Confirm exactly the one candidate frozen by an authorized harvest receipt."""
    context = context or RuntimeContext.from_config()
    partition_error = _reserve_partition_error(context)
    if partition_error is not None:
        return {"status": "needs_review", "reason": partition_error,
                "holdout_consumed": False}
    refusal = _context_compatibility_refusal(context)
    if refusal is not None:
        return _harvest_refusal("runtime_incompatible", refusal)
    try:
        with storage.operation_lock(_operation_lock_target(context)):
            result = _confirm_harvest_locked(
                harvest_id,
                context=context,
            )
    except candidate_pool.CandidatePoolError as exc:
        return _harvest_refusal(
            exc.code,
            str(exc),
            candidate_pool_error=exc.as_dict(),
        )
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        UnicodeError,
        PenroseFailure,
    ) as exc:
        return _harvest_refusal(
            "harvest_integrity_error",
            f"harvest confirmation refused safely: {type(exc).__name__}: {exc}",
        )
    # The pool state marker acquires the pool's own operation lock, which cannot nest
    # inside confirm_harvest's confirmation operation lock; mark after releasing it. This
    # is a best-effort pool annotation — the immutable harvest result + attempt ledger are
    # the authority, so a marker failure never invalidates a completed spend.
    mark_attempted_run_id = result.pop("_mark_attempted_run_id", None)
    if mark_attempted_run_id:
        try:
            candidate_pool.mark_state(
                mark_attempted_run_id, "attempted", reason=harvest_id
            )
        except (
            candidate_pool.CandidatePoolError,
            ArtifactWriteFailure,
            EngineInvariantError,
            PenroseFailure,
            OSError,
        ) as exc:
            # The immutable harvest result + attempt ledger are the authority; a failed
            # pool annotation after a durable spend must never escape as a raw traceback.
            result["pool_state_marker_warning"] = f"{type(exc).__name__}: {exc}"[:300]
    return result


_ADAPTIVE_SHADOW_EPOCH_KEYS = frozenset({
    "adaptive_max_queries",
    "adaptive_max_disagreements",
    "adaptive_noise_sigma",
    "adaptive_holdout_verdict_bearing",
})


def _adaptive_shadow_config(epoch: dict) -> dict | None:
    """Return an explicitly configured Slice-5 shadow policy, if any."""
    declared = epoch.get("adaptive_holdout_shadow")
    verdict_declared = epoch.get("adaptive_holdout_verdict_bearing")
    verdict_enabled = (
        verdict_declared is True
        or (
            isinstance(verdict_declared, Mapping)
            and verdict_declared.get("enabled") is True
        )
    )
    if declared is False and not verdict_enabled:
        return None
    if isinstance(declared, Mapping):
        if declared.get("enabled", True) is False and not verdict_enabled:
            return None
        return dict(declared)
    if declared is True or any(key in epoch for key in _ADAPTIVE_SHADOW_EPOCH_KEYS):
        return {}
    return None


def _adaptive_shadow_frozen_field(
    discovery_decision: dict,
    frozen_spec: dict,
    field: str,
):
    """Read one compiler input only from hash-frozen discovery artifacts."""
    metrics = (
        discovery_decision.get("metrics")
        if isinstance(discovery_decision.get("metrics"), Mapping)
        else {}
    )
    for container in (discovery_decision, metrics, frozen_spec):
        adaptive = (
            container.get("adaptive_holdout")
            if isinstance(container, Mapping)
            and isinstance(container.get("adaptive_holdout"), Mapping)
            else {}
        )
        if field in adaptive:
            return adaptive[field]
        if field in container:
            return container[field]
    raise ValueError(
        f"frozen discovery artifacts do not declare adaptive_holdout.{field}"
    )


def _adaptive_shadow_noise_sigma(epoch: dict, shadow_config: dict) -> float:
    for container in (shadow_config, epoch):
        for key in ("sigma", "noise_sigma", "adaptive_noise_sigma"):
            if key in container:
                value = float(container[key])
                if value > 0 and value < float("inf"):
                    return value
                raise ValueError("adaptive holdout noise sigma must be finite and positive")
    raise ValueError("adaptive holdout shadow requires a pre-declared noise sigma")


def _adaptive_shadow_agreement(receipt_status: str, one_shot_status: str) -> bool | None:
    if receipt_status == "budget_exhausted":
        return None
    if receipt_status == "underpowered":
        return one_shot_status == "underpowered"
    shadow_supports = receipt_status == "consistent_with_reserve"
    one_shot_supports = one_shot_status == "confirmed"
    return shadow_supports == one_shot_supports


def _adaptive_shadow_log_path(
    root: Path, epoch_id: str, confirmation_test_id: str
) -> Path:
    safe_epoch = validate_reserve_epoch_id(epoch_id)
    if not re.fullmatch(r"[0-9a-f]{64}", confirmation_test_id):
        raise ValueError("confirmation test identity is unsafe for a shadow log")
    return (
        root
        / "adaptive_holdout_shadow"
        / safe_epoch
        / f"{confirmation_test_id}.json"
    )


def _adaptive_shadow_unavailable(exc: Exception) -> dict:
    code = getattr(exc, "code", None)
    reason = str(code) if isinstance(code, str) and code else type(exc).__name__
    return {
        "adaptive_holdout_shadow": {
            "mode": "shadow",
            "status": "shadow_unavailable",
            "reason": reason[:160],
            "would_have_agreed_with_one_shot_verdict": None,
        }
    }


def _adaptive_holdout_shadow_observer(
    *,
    root: Path,
    epoch: dict,
    discovery_decision: dict,
    frozen_spec: dict,
    direction: int | None,
    confirmation_test_id: str,
    minimum_independent_N: int,
):
    """Build the Slice-5 shadow / Slice-6 gated callback.

    The callback receives the already-executed reserve net-return series, so the
    strategy is not run a second time and Thresholdout remains the shadow's only
    scalar reserve-statistic read. Only a prevalidated iid/cluster contract may
    return a verdict-bearing post-processing result; every other class retains
    the Slice-5 one-shot result byte-for-byte.
    """
    shadow_config = _adaptive_shadow_config(epoch)
    if shadow_config is None:
        return None
    from .pipeline import adaptive_holdout

    eligibility = adaptive_holdout.verdict_bearing_eligibility(
        frozen_spec,
        epoch,
        minimum_independent_N=minimum_independent_N,
    )
    path = _adaptive_shadow_log_path(
        root, epoch["epoch_id"], confirmation_test_id
    )

    def observe(
        reserve_net,
        one_shot_evaluation: dict,
        execution: dict | None = None,
        finite_mask=None,
    ) -> dict:
        try:
            import math

            import pandas as pd

            if direction not in {-1, 1}:
                raise ValueError(
                    "daily-return Thresholdout requires a one-sided frozen direction"
                )
            discovery_returns = _adaptive_shadow_frozen_field(
                discovery_decision,
                frozen_spec,
                "discovery_net_returns",
            )
            declared_horizon = _adaptive_shadow_frozen_field(
                discovery_decision,
                frozen_spec,
                "declared_horizon_bars",
            )
            theta_star = _adaptive_shadow_frozen_field(
                discovery_decision,
                frozen_spec,
                "theta_star",
            )
            epoch_policy = {**epoch, **shadow_config}
            if eligibility.verdict_bearing:
                contract = adaptive_holdout.compile_independent_query_contract(
                    statistic_kind="return_sharpe_equiv",
                    discovery_decision=discovery_decision,
                    discovery_net_returns=discovery_returns,
                    direction=direction,
                    theta_star=theta_star,
                    epoch_policy=epoch_policy,
                    independence_contract=eligibility.contract,
                )
                cluster_ids = None
                if eligibility.contract.independence_class == "independent_clusters":
                    metadata = execution if isinstance(execution, Mapping) else {}
                    raw_cluster_ids = (
                        metadata.get("adaptive_cluster_ids")
                        or metadata.get("confirmation_cluster_ids")
                        or metadata.get("cluster_ids")
                    )
                    if raw_cluster_ids is not None and finite_mask is not None:
                        raw_cluster_ids = tuple(raw_cluster_ids)
                        if len(raw_cluster_ids) != len(finite_mask):
                            raise adaptive_holdout.AdaptiveHoldoutRefusal(
                                "cluster_alignment_mismatch",
                                "reserve cluster identifiers do not align with executed returns",
                            )
                        cluster_ids = tuple(
                            identifier
                            for identifier, finite
                            in zip(raw_cluster_ids, finite_mask)
                            if bool(finite)
                        )
                unit_values = adaptive_holdout.independent_unit_values(
                    reserve_net.to_numpy(dtype=float),
                    eligibility.contract,
                    cluster_ids=cluster_ids,
                )

                def reserve_statistic() -> float:
                    bounded = (
                        contract.bounded_block([value])[0]
                        for value in unit_values
                    )
                    return math.fsum(bounded) / eligibility.contract.independent_unit_count

            else:
                contract = adaptive_holdout.compile_query_contract(
                    statistic_kind="return_sharpe_equiv",
                    discovery_decision=discovery_decision,
                    discovery_net_returns=discovery_returns,
                    declared_horizon_bars=declared_horizon,
                    direction=direction,
                    theta_star=theta_star,
                    epoch_policy=epoch_policy,
                )
                if not isinstance(reserve_net.index, pd.DatetimeIndex):
                    raise ValueError(
                        "adaptive holdout reserve returns require a DatetimeIndex"
                    )
                plan = adaptive_holdout.build_block_plan(
                    reserve_net.index,
                    contract.block_length,
                    contract.gap,
                )

                # This callable is the sole raw scalar channel. No caller
                # computes, stores, formats, or logs the bounded reserve statistic.
                def reserve_statistic() -> float:
                    block_values = (
                        contract.bounded_block(
                            reserve_net.iloc[list(block)].to_numpy(dtype=float)
                        )[0]
                        for block in plan.retained_blocks
                    )
                    return math.fsum(block_values) / plan.N

            ledger = adaptive_holdout.load_budget_ledger(epoch["epoch_id"])
            secret = adaptive_holdout.load_or_mint_vintage_secret(epoch["epoch_id"])
            noise_sigma = _adaptive_shadow_noise_sigma(epoch, shadow_config)
            noise = adaptive_holdout.HmacLaplaceNoise(
                secret=secret,
                epoch_id=epoch["epoch_id"],
                sigma=noise_sigma,
            )
            receipt = adaptive_holdout.thresholdout_query(
                contract,
                reserve_statistic,
                ledger,
                noise=noise,
            )
            if eligibility.verdict_bearing:
                return adaptive_holdout.postprocess_released_transcript(
                    one_shot_evaluation,
                    contract,
                    receipt,
                    noise_sigma=noise_sigma,
                    beta_v=ledger.beta_v,
                )
            if receipt.status == "budget_exhausted":
                shadow = {
                    "mode": "shadow",
                    "status": "shadow_unavailable",
                    "reason": "budget_exhausted",
                    "released_receipt": receipt.to_dict(),
                    "would_have_agreed_with_one_shot_verdict": None,
                }
            else:
                shadow = {
                    "mode": "shadow",
                    "status": receipt.status,
                    "released_receipt": receipt.to_dict(),
                    "would_have_agreed_with_one_shot_verdict": (
                        _adaptive_shadow_agreement(
                            receipt.status,
                            str(one_shot_evaluation.get("status", "")),
                        )
                    ),
                }
            payload = {"adaptive_holdout_shadow": shadow}
        except Exception as exc:  # noqa: BLE001 - Slice 5's observe-only failure boundary
            payload = _adaptive_shadow_unavailable(exc)

        try:
            _write_immutable_json(root, path, payload)
        except (
            ArtifactWriteFailure,
            EngineInvariantError,
            OSError,
            OverflowError,
            RecursionError,
            TypeError,
            ValueError,
        ):
            # Shadow observability may be unavailable, but it is never authority
            # over the already-computed one-shot confirmation result.
            return one_shot_evaluation
        return one_shot_evaluation

    return observe


def _windows_overlap(left: dict, right: dict) -> bool:
    return str(left["start"]) <= str(right["end"]) and str(right["start"]) <= str(left["end"])


def _window_intersection(left: dict, right: dict) -> dict:
    if not _windows_overlap(left, right):
        raise ValueError("windows do not overlap")
    return {"start": max(str(left["start"]), str(right["start"])),
            "end": min(str(left["end"]), str(right["end"]))}


def _fp_scan_paths(archives: Path) -> list[Path]:
    """All immutable local evidence which can record an FP execution."""
    paths: set[Path] = set()
    try:
        paths.update(path for path in archives.rglob("*") if path.is_file())
    except OSError as exc:
        raise ValueError("frozen portfolio archive scan is unavailable") from exc
    for path in (Path(config.DECISIONS_LOG), Path(config.TRACES)):
        if path.exists():
            paths.add(path)
    specs = Path(config.MODULES) / "_specs"
    if specs.exists():
        try:
            paths.update(path for path in specs.rglob("*") if path.is_file())
        except OSError as exc:
            raise ValueError("frozen portfolio spec shelf is unavailable") from exc
    return sorted(paths, key=str)


def _load_fp_scan_values(path: Path) -> list[object]:
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if path.suffix in {".yaml", ".yml"}:
            return [yaml.safe_load(text)]
        if path.suffix == ".json":
            return [json.loads(text)]
    except (OSError, UnicodeError, json.JSONDecodeError, yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"contamination artifact is unreadable or invalid: {path}") from exc
    return []


def _fp_candidate_specs(value: dict) -> list[tuple[dict, dict | None]]:
    """Return every declared/resolved frozen spec and its observed execution window."""
    candidates = []
    for key in ("pipeline_spec", "frozen_portfolio_spec", "executed_spec", "decision_spec", "spec",
                "claim_spec", "executable_frozen_spec"):
        candidate = value.get(key)
        if isinstance(candidate, dict):
            observed = value.get("observed_window") or value.get("window")
            candidates.append((candidate, observed if isinstance(observed, dict) else None))
    # A shelf document is itself the declaration, rather than an envelope
    # containing a declaration under one of the keys above.
    if value.get("claim_type") == "frozen_portfolio":
        observed = value.get("observed_window") or value.get("window")
        candidates.append((value, observed if isinstance(observed, dict) else None))
    frozen = value.get("frozen")
    if isinstance(frozen, dict):
        fp = frozen.get("frozen_portfolio")
        if isinstance(fp, dict):
            candidate = fp.get("executed_spec") or fp.get("pipeline_spec")
            observed = fp.get("observed_window") or fp.get("holdout")
            if isinstance(candidate, dict):
                candidates.append((candidate, observed if isinstance(observed, dict) else None))
    return candidates


def _frozen_portfolio_contamination_scan(archives: Path, spec: dict, holdout: dict) -> list[str]:
    """Find prior local archive observations of the merged semantic lineage.

    The scan is deliberately conservative: unreadable artifacts do not produce
    a false clean result, and every resolved pipeline spec found in immutable
    JSON/JSONL archive material is considered an adjudication candidate.
    """
    lineage, error = resolve_frozen_portfolio_lineage(archives, spec, persist=False)
    if error or lineage is None:
        raise ValueError(error or "lineage is unavailable")
    found: set[str] = set()
    for path in _fp_scan_paths(archives):
        if not path.is_file() or path.name in {_FP_FREEZE_LEDGER, _FP_LINEAGE_LEDGER}:
            continue
        if path.suffix not in {".json", ".jsonl", ".yaml", ".yml"}:
            continue
        values = _load_fp_scan_values(path)
        stack = list(values)
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                for candidate, observed in _fp_candidate_specs(value):
                    if candidate.get("claim_type") != "frozen_portfolio":
                        continue
                    candidate_lineage, candidate_error = resolve_frozen_portfolio_lineage(
                        archives, candidate, persist=False)
                    if candidate_error:
                        raise ValueError(f"cannot resolve frozen portfolio lineage in {path}: {candidate_error}")
                    window = observed or candidate.get("data_cutoff")
                    if (candidate_lineage == lineage and isinstance(window, dict)
                            and {"start", "end"} <= set(window)
                            and _windows_overlap(window, holdout)):
                        found.add(str(path))
                stack.extend(value.values())
            elif isinstance(value, list):
                stack.extend(value)
    return sorted(found)


def _verified_research_ledger_count(archives: Path, canonical: dict) -> int:
    """Resolve the committed ledger by digest and return its exact enumeration breadth."""
    digest = canonical["selection_lineage"].get("ledger_hash")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("research ledger hash is invalid")
    matches = []
    for root in (archives, Path(config.REPORTS), Path(config.MODULES) / "_specs"):
        if not root.exists():
            continue
        try:
            for path in root.rglob("*"):
                if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                    matches.append(path)
        except OSError as exc:
            raise ValueError("research ledger cannot be read") from exc
    if len(matches) != 1:
        raise ValueError("research ledger hash does not resolve to one local artifact")
    values = _load_fp_scan_values(matches[0])
    if len(values) != 1:
        count = len(values)
    elif isinstance(values[0], list):
        count = len(values[0])
    elif isinstance(values[0], dict) and isinstance(values[0].get("entries"), list):
        count = len(values[0]["entries"])
    else:
        raise ValueError("research ledger has no verifiable enumeration")
    if count < 1:
        raise ValueError("research ledger enumeration is empty")
    return count


def _frozen_portfolio_observed_window_is_burned(
    entries: list[dict], lineage_id: str, observed_window: dict,
) -> bool:
    """Whether a semantic lineage has already accessed overlapping scored bars."""
    for prior in entries:
        fp = ((prior.get("frozen") or {}).get("frozen_portfolio") or {})
        verification = fp.get("verification") if isinstance(fp, dict) else {}
        prior_observed = (verification.get("observed_window") if isinstance(verification, dict) else None)
        # Pre-Phase-2 records did not carry the observed intersection.  The
        # committed declaration is a deliberately broader conservative burn.
        prior_observed = prior_observed or fp.get("holdout")
        if (prior.get("result_status") == "scheduled"
                and prior.get("lineage_id") == lineage_id
                and isinstance(prior_observed, dict)
                and _windows_overlap(prior_observed, observed_window)):
            return True
    return False


def _frozen_portfolio_confirmation_admission(
    archives: Path, row: dict, discovery_decision: dict, epoch: dict,
) -> tuple[dict | None, dict | None]:
    """Verify the opt-in chronology contract before an attempt is scheduled."""
    spec = row.get("pipeline_spec")
    if not isinstance(spec, dict) or spec.get("claim_type") != "frozen_portfolio":
        return None, None
    try:
        from .pipeline.frozen_portfolio import (
            canonical_spec, frozen_portfolio_lineage_key, frozen_spec_hash,
        )
        canonical = canonical_spec(spec)
    except (ValueError, TypeError) as exc:
        return None, {"status": "needs_review", "reason": f"invalid frozen portfolio declaration: {exc}", "holdout_consumed": False}
    if canonical.get("schema_version") != 2 or spec.get("frozen_spec_hash") != frozen_spec_hash(canonical):
        return None, {"status": "needs_review", "reason": "frozen portfolio requires schema-v2 matching frozen_spec_hash", "holdout_consumed": False}
    freeze = canonical["freeze"]
    tier = freeze["evidence_tier"]
    holdout = freeze.get("holdout")
    if tier == "unknown" or holdout is None:
        return None, {"status": "needs_review", "reason": "tier-unknown frozen portfolio is not confirmation-admissible", "holdout_consumed": False}
    cap = (discovery_decision.get("metrics") or {}).get("frozen_portfolio_cap") or {}
    if cap.get("would_be_verdict") not in {"watch", "research-supported"}:
        return None, {"status": "needs_review", "reason": "development frozen portfolio is not a would-be survivor", "holdout_consumed": False}
    if canonical["data_cutoff"]["end"] > holdout["start"]:
        return None, {"status": "needs_review", "reason": "data cutoff overlaps committed holdout", "holdout_consumed": False}
    if str(epoch["start"]) < str(holdout["start"]):
        return None, {"status": "needs_review", "reason": "reserve epoch precedes the committed holdout", "holdout_consumed": False}
    if not _windows_overlap(holdout, {"start": epoch["start"], "end": epoch["end"]}):
        return None, {"status": "needs_review", "reason": "configured reserve epoch does not match frozen holdout window", "holdout_consumed": False}
    observed_window = _window_intersection(holdout, epoch)
    lineage, lineage_error = resolve_frozen_portfolio_lineage(archives, canonical)
    if lineage_error or lineage is None:
        return None, {"status": "needs_review", "reason": lineage_error or "frozen portfolio lineage is unavailable", "holdout_consumed": False}
    # The contamination scan applies to EVERY evidence tier.  A prior
    # dev/discovery execution over the committed holdout contaminates the blind
    # bars regardless of how the claimant registered the freeze: a preregistered
    # receipt proves freeze TIMING, not that Penrose never scored these exact
    # bars in development.  Running the scan first (before the tier-1 registry
    # check) keeps the refusal unconditional and fail-closed for all tiers.
    try:
        contaminated = _frozen_portfolio_contamination_scan(archives, canonical, holdout)
    except (OSError, ValueError) as exc:
        return None, {"status": "needs_review", "reason": f"contamination scan unavailable: {type(exc).__name__}: {exc}", "holdout_consumed": False}
    if contaminated:
        return None, {"status": "holdout_contaminated_by_prior_runs", "reason": "holdout_contaminated_by_prior_runs", "run_ids": contaminated, "holdout_consumed": False}
    if tier == "preregistered":
        try:
            entries = _read_hash_chain(_fp_ledger_path(archives, _FP_FREEZE_LEDGER), label=_FP_FREEZE_LEDGER)
        except (OSError, ValueError) as exc:
            return None, {"status": "needs_review", "reason": f"freeze registry unavailable: {type(exc).__name__}: {exc}", "holdout_consumed": False}
        # fp-freeze commits the declaration's raw, cosmetic-invariant lineage
        # key.  The confirmation ledger may later resolve that key to an older
        # semantic root, but that must not invalidate a legitimate receipt.
        raw_lineage = frozen_portfolio_lineage_key(canonical)
        matching = [entry for entry in entries if entry.get("lineage_key") == raw_lineage
                    and entry.get("frozen_spec_hash") == spec.get("frozen_spec_hash")]
        try:
            registered = [datetime.fromisoformat(str(entry["registered_at"]).replace("Z", "+00:00"))
                          .astimezone(timezone.utc) for entry in matching]
            epoch_start = datetime.fromisoformat(str(epoch["start"]) + "T00:00:00+00:00")
        except (KeyError, ValueError):
            return None, {"status": "needs_review", "reason": "freeze registry entry has an invalid registered_at", "holdout_consumed": False}
        if not matching or min(registered) > epoch_start:
            return None, {"status": "needs_review", "reason": "tier-1 freeze registry does not predate reserve epoch", "holdout_consumed": False}
    try:
        tier3_ledger_count = (_verified_research_ledger_count(archives, canonical)
                              if tier == "research_ledger" else 0)
    except ValueError as exc:
        return None, {"status": "needs_review", "reason": f"research ledger unavailable: {exc}", "holdout_consumed": False}
    return {"tier": tier, "holdout": holdout, "observed_window": observed_window,
            "lineage_key": lineage, "tier3_ledger_count": tier3_ledger_count}, None


def _confirm_one_candidate(
    *,
    archives: Path,
    root: Path,
    run_id: str,
    manifest: dict,
    row: dict,
    epoch: dict,
    path_set: dict,
    reserve: dict,
    whole_search: int,
    epochs: list[dict],
    pre_registered_by_claim: dict,
    pre_registration_status: str,
    pre_registration_sha256: str,
    context: RuntimeContext,
    pool_search_floor: int = 0,
    pool_ledger_anchor: dict | None = None,
    denominator_context: dict | None = None,
) -> tuple[bool, dict]:
    from .data import client as dataclient
    from .pipeline import confirmation_eval

    epoch_id = epoch["epoch_id"]
    checkpoint = path_set["checkpoint"]
    legacy_checkpoint = path_set["legacy_checkpoint"]
    lock = path_set["lock"]
    source = root / "source.md"
    discovery_decision = next((decision for decision in
                               (manifest.get("pipeline_run", {}).get("decisions", []) or [])
                               if decision.get("claim_id") == row.get("claim_id")),
                              {"claim_id": row.get("claim_id"), "verdict": "unknown"})
    admission, admission_refusal = _frozen_portfolio_confirmation_admission(
        archives, row, discovery_decision, epoch,
    )
    if admission_refusal is not None:
        return True, {**admission_refusal, "epoch_id": epoch_id}
    frozen_registration = pre_registered_by_claim.get(row.get("claim_id"), {})
    expected_direction = frozen_registration.get("expected_direction")
    identity = _confirmation_test_identity(
        archives,
        row,
        epoch,
        reserve,
        pre_registration_sha256=pre_registration_sha256,
        expected_direction=expected_direction,
    )
    if identity.get("lineage_error"):
        return True, {"status": "needs_review", "reason": identity["lineage_error"],
                      "epoch_id": epoch_id, "holdout_consumed": False}
    if admission is not None:
        identity["frozen"]["frozen_portfolio"]["verification"] = copy.deepcopy(admission)
    # Pool-scope the multiplicity DENOMINATOR to the frozen pool ONLY for a
    # frozen_portfolio candidate (``admission is not None``) under an active
    # partition, so a cross-pool shared lineage cannot deflate the frozen floor.
    # The non-frozen/formulaic path always passes reserve=None, so switching the
    # partition on never changes a formulaic verdict (byte-identical).  The
    # single-use no-reopen guard above is deliberately NOT scoped by this value.
    attempt_reserve = (
        reserve if (admission is not None and _frozen_reserve_partition_active(context))
        else None
    )
    summary = confirmation_attempt_summary(archives, epoch)
    existing = [entry for entry in summary["entries"]
                if entry["confirmation_test_id"] == identity["confirmation_test_id"]]
    if existing:
        terminal = existing[-1]
        return True, {"status": terminal.get("result_status", "scheduled"),
                      "reason": "confirmation test already has a durable ledger entry",
                      "confirmation_test_id": identity["confirmation_test_id"],
                      "epoch_id": epoch_id, "holdout_consumed": False}
    if any(entry["lineage_id"] == identity["lineage_id"] for entry in summary["entries"]):
        return True, {"status": "lineage_already_tested_on_epoch", "epoch_id": epoch_id,
                      "confirmation_test_id": identity["confirmation_test_id"],
                      "ledger": summary, "holdout_consumed": False}
    if admission is not None:
        try:
            # SINGLE-USE is a global property: read the FULL cross-vintage attempt
            # history (reserve=None), never the manifest-hash-filtered view.  A
            # reserve rotation changes the whole-reserve manifest, so a filtered
            # read would drop a prior-vintage burn and silently REOPEN an already
            # spent lineage x holdout.  Only frozen_portfolio entries carry an
            # observed_window, and there is a single frozen pool, so an unfiltered
            # scan sees exactly that pool's entire history and never false-matches
            # a main-reserve entry.
            prior_entries = _all_attempt_entries(archives, epochs, reserve=None)
        except (OSError, ValueError) as exc:
            return True, {"status": "needs_review", "reason": f"attempt history unavailable: {type(exc).__name__}: {exc}",
                          "epoch_id": epoch_id, "holdout_consumed": False}
        if _frozen_portfolio_observed_window_is_burned(
                prior_entries, identity["lineage_id"], admission["observed_window"]):
            return True, {"status": "lineage_already_tested_on_epoch", "epoch_id": epoch_id,
                          "confirmation_test_id": identity["confirmation_test_id"],
                          "holdout_consumed": False}
    if not summary["open"]:
        return True, {"status": "reserve_epoch_exhausted", "epoch_id": epoch_id,
                      "confirmation_test_id": identity["confirmation_test_id"],
                      "ledger": summary, "holdout_consumed": False}
    denominator = _prospective_confirmation_denominator(
        archives,
        epoch,
        identity,
        whole_search,
        known_epochs=epochs,
        pool_search_floor=pool_search_floor,
        attempt_reserve=attempt_reserve,
    )
    if admission is not None:
        denominator = max(denominator, int(admission["tier3_ledger_count"]))
    if denominator < 2:
        return True, {"status": "cannot_confirm",
                      "reason": "deflation denominator too small to carry multiplicity",
                      "epoch_id": epoch_id, "holdout_consumed": False}
    if confirmation_eval._discovery_sharpe(discovery_decision) is None or (
            confirmation_eval._discovery_sharpe(discovery_decision) <= 0):
        return True, {"status": "cannot_confirm",
                      "reason": "not confirmation-ready: no frozen positive discovery effect; may be retried",
                      "epoch_id": epoch_id, "holdout_consumed": False}
    claim = _claim(
        run_id, row, epoch, whole_search,
        confirmation_denominator=denominator, reserve=reserve, context=context)
    # Revalidate the frozen source before the first reserve boundary.
    if not _run_artifact_exists(root, source):
        return True, {"status": "refused", "reason": f"frozen synthesis source missing: {source}",
                      "holdout_consumed": False}
    # The immutable attempt is the authority boundary and carries the
    # discovery-time pre-registration anchor. It must exist before the
    # first capability capable of reading reserve data is minted.
    scheduled, claim_state = _claim_confirmation_attempt(
        archives,
        epoch,
        identity,
        whole_search,
        known_epochs=epochs,
        pool_search_floor=pool_search_floor,
        denominator_context=denominator_context,
        attempt_reserve=attempt_reserve,
    )
    if scheduled is None:
        return True, {"status": claim_state["status"], "epoch_id": epoch_id,
                      "confirmation_test_id": identity["confirmation_test_id"],
                      "ledger": claim_state.get("summary"), "holdout_consumed": False}
    # This is the sole confirmation-capability mint site.  It follows all
    # frozen-source/spec admission checks above, and the capability serves
    # only this assigned reserve epoch.
    try:
        confirmation_access = _mint_confirmation_access(reserve, epoch_id)
    except Exception as e:
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
        return True, {"status": "refused", "reason":
                      f"confirmation epoch {epoch_id} could not mint reserve access before holdout "
                      f"consumption and may be retried: {type(e).__name__}: {e}",
                      "holdout_consumed": False}
    # This is the data firewall: confirmation explicitly loads a held-aside time window and
    # injects that bundle into the Referee. Discovery's default bundle is never fetched here.
    try:
        bundle = dataclient.fetch_bundle(
            start=epoch["start"], end=epoch["end"], access=confirmation_access)
    except Exception as e:  # fail-soft, but never substitute discovery data
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
        return True, {"status": "refused", "reason":
                      f"confirmation epoch {epoch['epoch_id']} could not load before holdout "
                      f"consumption and may be retried: {type(e).__name__}: {e}",
                      "holdout_consumed": False}
    if tuple(map(str, getattr(bundle, "requested_window", ()))) != (
            epoch["start"], epoch["end"]):
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
        return True, {"status": "refused", "reason":
                      f"confirmation loader returned wrong window for {epoch['epoch_id']} before "
                      "holdout consumption and may be retried", "holdout_consumed": False}
    try:
        bundle = _restrict_bundle(bundle, epoch)
    except Exception as e:
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
        return True, {"status": "refused", "reason":
                      f"confirmation epoch {epoch_id} returned an invalid reserve bundle before "
                      f"holdout consumption and may be retried: {type(e).__name__}: {e}",
                      "holdout_consumed": False}
    if epoch.get("datasets") and not bundle.series:
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "underpowered")
        return True, {"status": "underpowered", "reason":
                      f"confirmation epoch {epoch['epoch_id']} loaded none of its reserved datasets",
                      "epoch_id": epoch_id, "holdout_consumed": False}
    try:
        if admission is not None:
            # A frozen portfolio's claim is the already checked development
            # survivor, whose sign must remain positive on the OOS window.
            direction = 1
        elif pre_registration_status == "canonical":
            direction = confirmation_eval._direction(expected_direction)
        else:
            legacy_spec = claim.data_provenance["formulaic_signal_spec"]
            legacy_value = (
                legacy_spec.get("confirmation_expected_direction")
                or legacy_spec.get("pre_registered_direction")
                or legacy_spec.get("expected_direction")
                or legacy_spec.get("direction")
            )
            direction = (
                confirmation_eval._direction(legacy_value)
                if legacy_value is not None else None
            )
        contract = confirmation_eval.power_contract(
            discovery_decision, _reserve_bars_per_year(bundle), direction, epoch)
    except (TypeError, ValueError) as e:
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
        return True, {"status": "refused", "reason":
                      f"confirmation power contract unavailable before holdout consumption and may be retried: "
                      f"{type(e).__name__}: {e}", "holdout_consumed": False}
    observed = _usable_observations(bundle)
    required = max(contract["min_raw_bars"], contract["required_n"])
    if observed < required:
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "underpowered")
        return True, {"status": "underpowered", "reason":
                      f"confirmation epoch {epoch_id} is underpowered before burn: observed {observed} "
                      f"usable observations < required {required}", "epoch_id": epoch_id,
                      "observed": observed, "required": required, "holdout_consumed": False}
    # Readiness and the raw-N power floor now justify the destructive burn.
    if _run_artifact_exists(root, lock):
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
        return True, {"status": "refused",
                      "reason": f"confirmation test {identity['confirmation_test_id']} already has a lock",
                      "holdout_consumed": False}
    # Preserve old per-epoch lock paths for the first migrated test in a run.  Subsequent
    # shared-epoch tests receive test-id paths and cannot collide.
    if not _run_artifact_exists(root, path_set["legacy_lock"]):
        lock = path_set["legacy_lock"]
    confirmation_context = context.with_data_access(confirmation_access)
    with _run_parent_fd(root, lock, create_parents=True) as (parent_fd, filename):
        from .pipeline.p7_backtest import HoldoutBurnCapability
        burn_capability = HoldoutBurnCapability(parent_fd, filename)
        if not burn_capability.claim(
                f"confirmation_test_id={identity['confirmation_test_id']} evaluation=in-progress"):
            _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
            return True, {"status": "refused",
                          "reason": "confirmation reserve already burned", "epoch_id": epoch_id,
                          "holdout_consumed": False}
        try:
            evaluation_kwargs = {
                "denominator": claim.search_denominator,
                "discovery_decision": discovery_decision,
                "context": confirmation_context,
            }
            shadow_observer = None if admission is not None else _adaptive_holdout_shadow_observer(
                root=root,
                epoch=epoch,
                discovery_decision=discovery_decision,
                frozen_spec=claim.data_provenance["formulaic_signal_spec"],
                direction=direction,
                confirmation_test_id=identity["confirmation_test_id"],
                minimum_independent_N=required,
            )
            if shadow_observer is not None:
                evaluation_kwargs["_adaptive_shadow_observer"] = shadow_observer
            if pre_registration_status == "canonical":
                evaluation_kwargs.update({
                    "expected_direction": expected_direction,
                    "pre_registration_status": pre_registration_status,
                })
            if admission is not None:
                evaluation_kwargs.update({
                    "expected_direction": "positive",
                    "pre_registration_status": "frozen_portfolio",
                    "frozen_portfolio_window": admission["observed_window"],
                })
            evaluation = confirmation_eval.confirmation_evaluate(
                claim, bundle, epoch, **evaluation_kwargs)
            burn_capability.finalize(f"confirmation_test_id={identity['confirmation_test_id']} "
                                     f"status={evaluation.get('status', 'cannot_confirm')}\n")
        except Exception as e:
            consumed = burn_capability.is_burned()
            failure = {
                "status": "refused",
                "reason": (
                    f"confirmation epoch {epoch['epoch_id']} failed after its holdout "
                    "was consumed; rotate the reserve"
                    if consumed else
                    f"confirmation epoch {epoch['epoch_id']} failed before holdout "
                    "consumption and may be retried"
                ),
                "epoch_id": epoch["epoch_id"],
                "holdout_consumed": consumed,
                "error": f"{type(e).__name__}: {e}"[:500],
            }
            _write_failure_attempt(root, epoch_id, failure)
            _finish_confirmation_attempt(archives, epoch_id, scheduled, "error")
            return True, failure
        holdout_consumed = burn_capability.is_burned()

    # The evaluator exposes the precise input it executed; a completed mismatched run must
    # fail closed rather than silently attest a different strategy.
    frozen_spec = row.get("pipeline_spec") or {}
    executed_spec = evaluation.get("executed_spec")
    if (executed_spec is not None
            and _spec_hash(executed_spec) != _spec_hash(frozen_spec)):
        failure = {
            "status": "refused",
            "reason": "frozen_spec_divergence",
            "epoch_id": epoch["epoch_id"],
            "claim_id": claim.claim_id,
            "frozen_spec_sha256": _spec_hash(frozen_spec),
            "executed_spec_sha256": (_spec_hash(executed_spec)
                                     if executed_spec is not None else None),
            "holdout_consumed": holdout_consumed,
        }
        _write_failure_attempt(root, epoch_id, failure)
        _finish_confirmation_attempt(archives, epoch_id, scheduled, "refused")
        return True, failure

    scored_window = admission["observed_window"] if admission is not None else {
        "start": epoch["start"], "end": epoch["end"]}
    item = {"claim_id": claim.claim_id, "epoch_id": epoch["epoch_id"],
            "window": [scored_window["start"], scored_window["end"]],
            "datasets": epoch.get("datasets", []),
            "status": evaluation.get("status", "cannot_confirm"),
            "confirmation_record": evaluation,
            "discovery_verdict": discovery_decision.get("verdict"),
            "discovery_verdict_hash": hashlib.sha256(
                _canonical_bytes(discovery_decision)).hexdigest(),
            "confirmation_test_id": identity["confirmation_test_id"],
            "search_denominator": claim.search_denominator,
            "pre_registration": {
                "status": pre_registration_status,
                "sha256": pre_registration_sha256,
            }}
    if pool_search_floor > 0:
        item["pool_search_floor"] = pool_search_floor
        if pool_ledger_anchor is not None:
            item["pool_ledger_anchor"] = copy.deepcopy(pool_ledger_anchor)
    _write_immutable_json(root, checkpoint, item)
    if not _run_artifact_exists(root, legacy_checkpoint):
        _write_immutable_json(root, legacy_checkpoint, item)
    _finish_confirmation_attempt(
        archives, epoch_id, scheduled,
        "underpowered" if evaluation.get("status") == "underpowered" else "complete")
    return False, item


def _confirm_harvest_locked(
    harvest_id: str,
    *,
    context: RuntimeContext,
) -> dict:
    from .pool_scorer import (
        PoolScorerError,
        hard_gate_candidate,
        validate_epoch,
    )

    receipt = candidate_pool.load_harvest_receipt(harvest_id)
    existing_result = candidate_pool.load_harvest_result(harvest_id)
    if existing_result is not None:
        live_view = (
            candidate_pool.pool_view()
            if existing_result.get("status") == "complete"
            else {}
        )
        return {
            **existing_result,
            "_mark_attempted_run_id": _fresh_harvest_marker(
                existing_result, live_view
            ),
        }

    selected = receipt["selected"]
    run_id = selected["run_id"]
    claim_id = selected["claim_id"]
    frozen_floor = receipt["frozen_cross_run_search_floor"]
    receipt_epoch = validate_epoch({
        "epoch_id": receipt["epoch"]["epoch_id"],
        **receipt["epoch"]["policy"],
    })

    # Snapshot the monotone live floor once under the same global confirmation
    # operation lock used by confirm_run.  A concurrent pool append between the
    # two read-only pool folds is a refusal, never a smaller or mixed charge.
    live_floor = candidate_pool.cross_run_search_floor()
    live_view = candidate_pool.pool_view()
    if live_view["cross_run_search_floor"] != live_floor:
        return _harvest_refusal(
            "candidate_pool_changed_during_entry",
            "candidate-pool floor changed while entering harvest confirmation",
        )
    frozen_prefix = [
        (item["run_id"], item["whole_search"])
        for item in receipt["pool_snapshot"]
    ]
    live_ordered = [
        (current_run_id, run["whole_search"])
        for current_run_id, run in live_view["runs"].items()
    ]
    if live_ordered[:len(frozen_prefix)] != frozen_prefix:
        return _harvest_refusal(
            "pool_snapshot_not_prefix",
            "harvest pool_snapshot is not a prefix of the live append-only pool",
            frozen_pool_snapshot=receipt["pool_snapshot"],
        )
    if frozen_floor > live_floor:
        return _harvest_refusal(
            "live_floor_below_frozen_floor",
            "live cross-run search floor is below the harvest's frozen floor",
            frozen_cross_run_search_floor=frozen_floor,
            live_cross_run_search_floor=live_floor,
        )
    pool_ledger_anchor = candidate_pool.pool_ledger_anchor()

    root, manifest, rows = _load(run_id, context=context)
    if manifest.get("status") != "complete":
        return _harvest_refusal(
            "discovery_run_incomplete",
            "harvest confirmation requires a completed discovery run",
        )
    selected_rows = [row for row in rows if row.get("claim_id") == claim_id]
    if len(selected_rows) != 1:
        return _harvest_refusal(
            "selected_candidate_missing",
            "selected candidate is absent or duplicated in the frozen run",
        )
    row = selected_rows[0]

    claim_type = ((row.get("pipeline_spec") or {}).get("claim_type")
                  if isinstance(row.get("pipeline_spec"), dict) else None)
    reserve = copy.deepcopy(_confirmation_reserve(context, claim_type=claim_type))
    power_floor = context.policy.DSR_DECISION.get("min_oos_bars")
    reserve_status = copy.deepcopy(
        reserve_epoch_status(
            reserve,
            min_effective_obs_floor=power_floor,
        )
    )
    for field in ("epochs", "adequate_epochs"):
        snapshot_ids = []
        try:
            for epoch in list(reserve_status.get(field) or []):
                snapshot_ids.append(validate_reserve_epoch_id(epoch.get("epoch_id")))
        except (AttributeError, ValueError):
            reserve_status["status"] = "invalid"
        if len({epoch_id.casefold() for epoch_id in snapshot_ids}) != len(snapshot_ids):
            reserve_status["status"] = "invalid"
    if reserve_status.get("status") == "invalid":
        return _harvest_refusal(
            "invalid_confirmation_reserve",
            "confirmation reserve has no valid independent epochs configured",
        )
    if reserve_status.get("status") != "adequate":
        return _harvest_refusal(
            "confirmation_reserve_unavailable",
            "confirmation reserve does not contain an adequate epoch for this harvest",
            reserve_status=reserve_status.get("status"),
        )
    epochs = list(reserve_status["adequate_epochs"])
    epoch_matches = [
        validate_epoch(epoch)
        for epoch in epochs
        if epoch.get("epoch_id") == receipt_epoch["epoch_id"]
    ]
    if len(epoch_matches) != 1:
        return _harvest_refusal(
            "harvest_epoch_unavailable",
            "the harvest's frozen confirmation epoch is not configured and adequate",
            epoch_id=receipt_epoch["epoch_id"],
        )
    epoch = epoch_matches[0]
    if _canonical_bytes(epoch) != _canonical_bytes(receipt_epoch):
        return _harvest_refusal(
            "harvest_epoch_policy_drift",
            "the configured confirmation epoch differs from the frozen harvest policy",
            epoch_id=receipt_epoch["epoch_id"],
        )

    shortlist, shortlist_refusal = _load_or_derive_shortlist(
        root,
        run_id,
        manifest,
        rows,
    )
    if shortlist_refusal is not None:
        return _harvest_refusal(
            "shortlist_integrity_failed",
            shortlist_refusal,
        )
    shortlisted_ids = {
        item["claim_id"]
        for item in shortlist.get("candidates", [])
        if item.get("shortlisted") is True
    }
    if claim_id not in shortlisted_ids:
        return _harvest_refusal(
            "selected_candidate_not_shortlisted",
            "selected candidate is not a frozen discovery survivor",
        )
    (
        pre_registered_by_claim,
        pre_registration_status,
        pre_registration_sha256,
        pre_registration_failures,
    ) = _load_and_verify_pre_registration(
        root,
        run_id,
        manifest,
        rows,
        shortlist,
    )
    if pre_registration_failures:
        return _harvest_refusal(
            "pre_registration_divergence",
            "selected run's pre-registration cannot be verified",
            failures=pre_registration_failures,
        )
    if (
        pre_registration_status != "canonical"
        or not isinstance(pre_registration_sha256, str)
    ):
        return _harvest_refusal(
            "canonical_pre_registration_required",
            "pooled harvest requires a canonical hash-anchored pre-registration",
        )

    archives = context.paths.synthesis_archives
    _register_lineage_row(archives, row)
    family = _confirmation_family_key(row)
    lineage_id = _canonical_lineage_id(archives, row, family)
    if lineage_id != selected["lineage_id"]:
        return _harvest_refusal(
            "selected_lineage_mismatch",
            "selected candidate's canonical confirmation lineage differs from the receipt",
            selected_lineage_id=selected["lineage_id"],
            canonical_lineage_id=lineage_id,
        )
    try:
        epoch_id = validate_reserve_epoch_id(epoch.get("epoch_id"))
    except ValueError:
        return _harvest_refusal(
            "unsafe_epoch_id",
            "confirmation reserve contains an unsafe epoch identifier",
        )
    epoch = {**epoch, "epoch_id": epoch_id}

    source = root / "source.md"
    if not _run_artifact_exists(root, source):
        return _harvest_refusal(
            "frozen_source_missing",
            "frozen synthesis source is missing",
        )
    provenance = row.get("data_provenance") or {}
    firewall_ok, firewall_reason = validate_firewall(
        {"data_provenance": provenance},
        epoch,
        reserve=reserve,
        min_effective_obs_floor=power_floor,
    )
    if not firewall_ok:
        return _harvest_refusal(
            "confirmation_firewall_rejected",
            firewall_reason,
            claim_id=claim_id,
            epoch_id=epoch_id,
        )
    spec_error = _frozen_pipeline_spec_error(row.get("pipeline_spec"))
    if spec_error is not None:
        return _harvest_refusal(
            "malformed_frozen_spec_for_candidate",
            spec_error,
            claim_id=claim_id,
        )

    try:
        whole_search = max(
            int(manifest.get("generation_budget", 0)),
            int(manifest.get("candidates_generated", 0)),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return _harvest_refusal(
            "malformed_search_denominator",
            f"run whole-search denominator is invalid: {type(exc).__name__}: {exc}",
        )
    identity = _confirmation_test_identity(
        archives,
        row,
        epoch,
        reserve,
        pre_registration_sha256=pre_registration_sha256,
        expected_direction=pre_registered_by_claim[claim_id].get(
            "expected_direction"
        ),
    )
    path_set = {
        "checkpoint": (
            root
            / "confirmation_results"
            / epoch_id
            / f"{identity['confirmation_test_id']}.json"
        ),
        "legacy_checkpoint": root / "confirmation_results" / f"{epoch_id}.json",
        "lock": (
            root
            / "confirmation_locks"
            / epoch_id
            / f"{identity['confirmation_test_id']}.lock"
        ),
        "legacy_lock": root / "confirmation_locks" / f"{epoch_id}.lock",
        "legacy_failure": root / "confirmation_failures" / f"{epoch_id}.json",
        "failure_probe": root / "confirmation_failures" / epoch_id / "probe",
    }
    for path in path_set.values():
        _run_artifact_exists(root, path)
    _reconcile_failure_attempts(root, epoch_id)

    receipt_sha256 = candidate_pool.harvest_receipt_sha256(harvest_id)
    denominator_context = {
        "kind": "candidate_pool_harvest",
        "harvest_id": harvest_id,
        "harvest_receipt_sha256": receipt_sha256,
        "frozen_cross_run_search_floor": frozen_floor,
        "live_cross_run_search_floor": live_floor,
        "pool_ledger_anchor": pool_ledger_anchor,
    }
    checkpoint = path_set["checkpoint"]
    resumed_from_checkpoint = _run_artifact_exists(root, checkpoint)
    if resumed_from_checkpoint:
        is_terminal = False
        candidate_result = _read_immutable_json(root, checkpoint)
    else:
        try:
            # The receipt's scorer_policy is fully hash-bound audit provenance, not live
            # spend authority. Use the same trusted default that write_harvest_receipt's
            # score_pool used to produce the recommendation. This eligibility re-gate
            # applies only to a genuinely fresh spend; an immutable checkpoint proves
            # this candidate's holdout was already burned and must be resumed without
            # self-rejection.
            regate = hard_gate_candidate(
                receipt_epoch,
                run_id=run_id,
                claim_id=claim_id,
                expected_lineage_id=selected["lineage_id"],
            )
        except PoolScorerError as exc:
            return _harvest_refusal(
                "harvest_regate_failed",
                f"selected candidate integrity/eligibility could not be re-verified: {exc}",
            )
        if not regate["passed"]:
            return _harvest_refusal(
                "harvest_regate_failed",
                "selected candidate no longer passes deterministic integrity/eligibility gates",
                gates=regate["gates"],
            )
        is_terminal, candidate_result = _confirm_one_candidate(
            archives=archives,
            root=root,
            run_id=run_id,
            manifest=manifest,
            row=row,
            epoch=epoch,
            path_set=path_set,
            reserve=reserve,
            whole_search=whole_search,
            epochs=epochs,
            pre_registered_by_claim=pre_registered_by_claim,
            pre_registration_status=pre_registration_status,
            pre_registration_sha256=pre_registration_sha256,
            context=context,
            pool_search_floor=live_floor,
            pool_ledger_anchor=pool_ledger_anchor,
            denominator_context=denominator_context,
        )

    recorded_pool_ledger_anchor = candidate_result.get(
        "pool_ledger_anchor", pool_ledger_anchor
    )
    result = {
        "schema_version": 1,
        "harvest_id": harvest_id,
        "harvest_receipt_sha256": receipt_sha256,
        "selected": selected,
        "status": (
            candidate_result.get("status", "refused")
            if is_terminal
            else "complete"
        ),
        "holdout_consumed": (
            bool(candidate_result.get("holdout_consumed", False))
            if is_terminal
            else True
        ),
        "frozen_cross_run_search_floor": frozen_floor,
        "live_cross_run_search_floor": live_floor,
        "pool_ledger_anchor": recorded_pool_ledger_anchor,
        "candidate_result": candidate_result,
    }
    candidate_pool.write_harvest_result(harvest_id, result)
    # Defer the pool state marker to the caller: mark_state acquires the pool operation
    # lock, which cannot nest inside the confirmation operation lock held here.
    return {
        **result,
        "_mark_attempted_run_id": (
            _fresh_harvest_marker(
                result,
                (
                    candidate_pool.pool_view()
                    if resumed_from_checkpoint
                    else live_view
                ),
            )
            if not is_terminal
            else None
        ),
    }


def _confirm_run_locked(run_id: str, *, context: RuntimeContext) -> dict:
    root, manifest, rows = _load(run_id, context=context)
    result_path = root / "confirmation.json"
    if _run_artifact_exists(root, result_path):
        payload = _read_immutable_json(root, result_path)
        if payload.get("status") == "complete":
            _project_graduation_locked(root, run_id, manifest, rows, context=context)
        return payload
    # W2: confirmation confirms DISCOVERY SURVIVORS only. `generated_only` (candidates were
    # never even run through discovery) and `no_admitted_candidates` are explicitly refused here
    # -- a generated_only run reaching this point used to consume one reserve epoch per admitted
    # candidate regardless of whether discovery had ever adjudicated it, including discovery
    # kills and data failures.
    if manifest.get("status") != "complete":
        return {"status": "refused", "reason": "confirmation requires a completed discovery run",
                "holdout_consumed": False}

    # A pool-registered run has exposed its candidates to cross-run selection, so its confirmation
    # must pay for the whole campaign's search, not just this run's breadth. Snapshot the monotone
    # floor ONCE at confirmation entry, under confirm_run's operation lock, and charge that same
    # value to every candidate in this call. Entry-time (not per-burn) is correct and deliberate:
    # the candidate was frozen before confirm_run began, so the floor at entry already bounds the
    # multiplicity that produced it; a registration landing mid-confirm could not have informed the
    # selection, and re-reading per burn would give sibling candidates race-dependent denominators
    # and break replay determinism. The floor is monotone, so entry-time is a conservative charge.
    try:
        pool_search_floor = (
            candidate_pool.cross_run_search_floor()
            if candidate_pool.is_registered(run_id)
            else 0
        )
        pool_ledger_anchor = (
            candidate_pool.pool_ledger_anchor()
            if pool_search_floor > 0
            else None
        )
    except candidate_pool.CandidatePoolError as exc:
        return {
            "status": "refused",
            "reason": "candidate_pool_unavailable",
            "candidate_pool_error": exc.as_dict(),
            "holdout_consumed": False,
        }

    # Freeze the operator reserve once. No later stateful config read can change
    # the assignment set after shortlist persistence or another side effect.
    reserve_snapshot = copy.deepcopy(_confirmation_reserve(context))
    frozen_reserve_snapshot = copy.deepcopy(
        _confirmation_reserve(context, claim_type="frozen_portfolio"))
    power_floor = context.policy.DSR_DECISION.get("min_oos_bars")
    reserve_status = copy.deepcopy(reserve_epoch_status(
        reserve_snapshot, min_effective_obs_floor=power_floor))
    reserve = reserve_snapshot
    reserve_id = reserve_snapshot.get("reserve_id") if isinstance(reserve_snapshot, dict) else None
    for field in ("epochs", "adequate_epochs"):
        snapshot_ids = []
        try:
            for epoch in list(reserve_status.get(field) or []):
                snapshot_ids.append(validate_reserve_epoch_id(epoch.get("epoch_id")))
        except (AttributeError, ValueError):
            reserve_status["status"] = "invalid"
        if len({epoch_id.casefold() for epoch_id in snapshot_ids}) != len(snapshot_ids):
            reserve_status["status"] = "invalid"

    # Preserve the old zero-write refusal for an invalid main reserve unless
    # this archive contains only frozen portfolios that are eligible to use an
    # active, separately validated partition.
    frozen_only_partitioned = (
        _frozen_reserve_partition_active(context)
        and bool(rows)
        and all(isinstance(row.get("pipeline_spec"), dict)
                and row["pipeline_spec"].get("claim_type") == "frozen_portfolio"
                for row in rows)
    )
    if reserve_status["status"] == "invalid" and not frozen_only_partitioned:
        return {
            "status": "cannot_confirm",
            "reason": "confirmation reserve has no valid independent epochs configured",
            "candidates": 0,
            "adequate_epochs": 0,
            "epochs": 0,
            "holdout_consumed": False,
        }

    shortlist, refusal = _load_or_derive_shortlist(root, run_id, manifest, rows)
    if refusal is not None:
        return {"status": "refused", "reason": refusal, "holdout_consumed": False}

    shortlisted_ids = {c["claim_id"] for c in shortlist.get("candidates", []) if c.get("shortlisted")}
    if not shortlisted_ids:
        return {"status": "refused", "reason": "no discovery survivors to confirm", "holdout_consumed": False}

    # Candidate set is SHORTLISTED discovery survivors only, not every structurally-admitted
    # candidate -- an admitted-but-discovery-killed candidate consumes no reserve epoch.
    admitted = [r for r in rows if r.get("claim_id") in shortlisted_ids]
    (pre_registered_by_claim, pre_registration_status,
     pre_registration_sha256, pre_registration_failures) = (
        _load_and_verify_pre_registration(root, run_id, manifest, rows, shortlist)
    )
    if pre_registration_failures:
        return {
            "status": "refused",
            "reason": "pre_registration_divergence",
            "failures": pre_registration_failures,
            "holdout_consumed": False,
        }
    has_main_candidates = any(
        not (isinstance(row.get("pipeline_spec"), dict)
             and row["pipeline_spec"].get("claim_type") == "frozen_portfolio")
        for row in admitted
    )
    has_frozen_candidates = any(
        isinstance(row.get("pipeline_spec"), dict)
        and row["pipeline_spec"].get("claim_type") == "frozen_portfolio"
        for row in admitted
    )
    frozen_partition_active = _frozen_reserve_partition_active(context)
    epochs = reserve_status["adequate_epochs"]
    # Preserve the legacy main-pool readiness path byte-for-byte for every
    # formulaic claim.  A frozen-only run may instead be served by its opt-in
    # partition, so it must not be rejected merely because the unused main pool
    # is unavailable.
    if (has_main_candidates or (has_frozen_candidates and not frozen_partition_active)
            ) and reserve_status["status"] != "adequate":
        floor = reserve_status["min_effective_obs_floor"]
        if reserve_status["status"] == "unconfigured":
            reason = (
                "`generate specs` needs a confirmation reserve: corpus-derived specs must be "
                "confirmed on data the generator never saw, so declare distinct blind epochs in "
                "PENROSE_CONFIRMATION_RESERVE (each with a unique epoch_id + non-overlapping "
                "start/end + adequate min_effective_obs). Run `penrose generate` to see readiness. "
                "If you just want testable hypotheses the referee routes, use `penrose generate "
                "claims`."
            )
        elif reserve_status["status"] == "inadequate":
            reason = ("no adequate confirmation epoch configured; each epoch needs "
                      f"min_effective_obs >= {floor}")
        else:
            reason = "confirmation reserve has no valid independent epochs configured"
        return {
            "status": "cannot_confirm",
            "reason": reason,
            "candidates": len(admitted),
            "adequate_epochs": len(epochs),
            "epochs": len(epochs),
            "holdout_consumed": False,
        }

    frozen_reserve = reserve
    frozen_epochs = epochs
    if has_frozen_candidates and frozen_partition_active:
        frozen_reserve = frozen_reserve_snapshot
        frozen_status = copy.deepcopy(reserve_epoch_status(
            frozen_reserve, min_effective_obs_floor=power_floor))
        for field in ("epochs", "adequate_epochs"):
            frozen_ids = []
            try:
                for frozen_epoch in list(frozen_status.get(field) or []):
                    frozen_ids.append(validate_reserve_epoch_id(frozen_epoch.get("epoch_id")))
            except (AttributeError, ValueError):
                frozen_status["status"] = "invalid"
            if len({epoch_id.casefold() for epoch_id in frozen_ids}) != len(frozen_ids):
                frozen_status["status"] = "invalid"
        if frozen_status["status"] != "adequate":
            return {
                "status": "cannot_confirm",
                "reason": "frozen portfolio confirmation reserve has no valid independent epochs configured",
                "candidates": len(admitted),
                "adequate_epochs": len(frozen_status["adequate_epochs"]),
                "epochs": len(frozen_status["epochs"]),
                "holdout_consumed": False,
            }
        frozen_epochs = frozen_status["adequate_epochs"]
    # Validate and freeze the COMPLETE assignment set before a firewall check,
    # data fetch, directory creation, semantic burn, or checkpoint read/write.
    # Downstream code consumes only these copied, validated epoch objects.
    assignments = []
    validated_ids = []
    archives = context.paths.synthesis_archives
    # Register the whole batch's ancestry before resolving any lineage, so a child that appears
    # before its parent in this run still resolves to the shared root (intra-batch order can never
    # split one strategy into two lineages).  Registration is idempotent and lock-serialized.
    for row in admitted:
        _register_lineage_row(archives, row)
    for row in admitted:
        family = _confirmation_family_key(row)
        pipeline_spec = row.get("pipeline_spec") if isinstance(row.get("pipeline_spec"), dict) else {}
        is_frozen_portfolio = pipeline_spec.get("claim_type") == "frozen_portfolio"
        row_reserve = frozen_reserve if is_frozen_portfolio else reserve
        row_epochs = frozen_epochs if is_frozen_portfolio else epochs
        if is_frozen_portfolio:
            lineage, lineage_error = resolve_frozen_portfolio_lineage(archives, pipeline_spec)
            if lineage_error or lineage is None:
                return {"status": "needs_review", "reason": lineage_error or "frozen portfolio lineage is unavailable",
                        "holdout_consumed": False}
        else:
            lineage = _canonical_lineage_id(archives, row, family)
        # Prefer the first still-open vintage the lineage has not seen.  Unrelated families share
        # a vintage; a descendant is routed only to genuinely different reserve data.
        selected = None
        for candidate_epoch in row_epochs:
            summary = confirmation_attempt_summary(archives, candidate_epoch)
            if summary["open"] and not any(
                    entry["lineage_id"] == lineage for entry in summary["entries"]):
                selected = candidate_epoch
                break
        epoch = selected or row_epochs[0]
        try:
            epoch_id = validate_reserve_epoch_id(epoch.get("epoch_id"))
        except ValueError:
            return {
                "status": "cannot_confirm",
                "reason": "confirmation reserve contains an unsafe epoch identifier",
                "epoch_id": None,
                "holdout_consumed": False,
            }
        validated_ids.append(epoch_id)
        assignments.append((row, {**epoch, "epoch_id": epoch_id}, row_reserve, row_epochs))

    source = root / "source.md"
    if not _run_artifact_exists(root, source):
        return {"status": "refused", "reason": f"frozen synthesis source missing: {source}",
                "holdout_consumed": False}

    paths = []
    for row, epoch, row_reserve, _row_epochs in assignments:
        epoch_id = epoch["epoch_id"]
        frozen_registration = pre_registered_by_claim.get(row.get("claim_id"), {})
        identity = _confirmation_test_identity(
            archives,
            row,
            epoch,
            row_reserve,
            pre_registration_sha256=pre_registration_sha256,
            expected_direction=frozen_registration.get("expected_direction"),
        )
        paths.append({
            "checkpoint": root / "confirmation_results" / epoch_id / f"{identity['confirmation_test_id']}.json",
            "legacy_checkpoint": root / "confirmation_results" / f"{epoch_id}.json",
            "lock": root / "confirmation_locks" / epoch_id / f"{identity['confirmation_test_id']}.lock",
            "legacy_lock": root / "confirmation_locks" / f"{epoch_id}.lock",
            "legacy_failure": root / "confirmation_failures" / f"{epoch_id}.json",
            "failure_probe": (
                root / "confirmation_failures" / epoch_id / "probe"
            ),
        })
    # This pass is also a no-follow validation of every authoritative descendant
    # parent before the first external fetch. Missing parents are allowed.
    for path_set in paths:
        for path in path_set.values():
            _run_artifact_exists(root, path)

    failures = []
    for row, epoch, row_reserve, _row_epochs in assignments:
        provenance = row.get("data_provenance") or {}
        ok, reason = validate_firewall(
            {"data_provenance": provenance},
            epoch,
            reserve=row_reserve,
            min_effective_obs_floor=power_floor,
        )
        if not ok:
            failures.append({"claim_id": row.get("claim_id"), "epoch_id": epoch["epoch_id"],
                             "reason": reason})
    if failures:
        return {"status": "refused",
                "reason": "confirmation firewall rejected candidate provenance",
                "failures": failures, "holdout_consumed": False}

    # A1: an admitted candidate without a frozen pipeline_spec cannot be confirmed by replaying a
    # frozen spec, and MUST NOT silently fall back to re-extracting a strategy from the shared,
    # multi-candidate source.md prose -- that re-extraction-from-prose path is exactly the
    # confirmation-does-not-confirm-the-frozen-implementation bug this order fixes. Refuse those
    # epochs explicitly, naming which candidate, rather than let confirm_run guess.
    spec_failures = [
        {"claim_id": row.get("claim_id"), "epoch_id": epoch["epoch_id"],
         "reason": "no_frozen_spec_for_candidate"}
        for row, epoch, _row_reserve, _row_epochs in assignments
        if not row.get("pipeline_spec")
    ]
    if spec_failures:
        return {"status": "refused",
                "reason": "no_frozen_spec_for_candidate",
                "failures": spec_failures, "holdout_consumed": False}

    # Structural validation remains mandatory after the canonical digest check:
    # a matching but malformed object must not reach the capability mint.
    spec_failures = [
        {"claim_id": row.get("claim_id"), "epoch_id": epoch["epoch_id"],
         "reason": "malformed_frozen_spec_for_candidate", "detail": error}
        for row, epoch, _row_reserve, _row_epochs in assignments
        if (error := _frozen_pipeline_spec_error(row.get("pipeline_spec"))) is not None
    ]
    if spec_failures:
        return {"status": "refused",
                "reason": "malformed_frozen_spec_for_candidate",
                "failures": spec_failures, "holdout_consumed": False}

    whole_search = max(int(manifest.get("generation_budget", 0)),
                       int(manifest.get("candidates_generated", 0)))

    results = []
    for (row, epoch, row_reserve, row_epochs), path_set in zip(assignments, paths):
        epoch_id = epoch["epoch_id"]
        checkpoint = path_set["checkpoint"]
        legacy_checkpoint = path_set["legacy_checkpoint"]
        _reconcile_failure_attempts(root, epoch_id)
        if _run_artifact_exists(root, checkpoint):
            results.append(_read_immutable_json(root, checkpoint))
            continue
        # Migration bridge: historic single-candidate checkpoints predate the global ledger and
        # remain a completed exact retry, never a reason to touch the reserve again.
        if (_run_artifact_exists(root, legacy_checkpoint)
                and not confirmation_attempt_summary(archives, epoch)["entries"]):
            results.append(_read_immutable_json(root, legacy_checkpoint))
            continue
        is_terminal, payload = _confirm_one_candidate(
            archives=archives,
            root=root,
            run_id=run_id,
            manifest=manifest,
            row=row,
            epoch=epoch,
            path_set=path_set,
            reserve=row_reserve,
            whole_search=whole_search,
            epochs=row_epochs,
            pre_registered_by_claim=pre_registered_by_claim,
            pre_registration_status=pre_registration_status,
            pre_registration_sha256=pre_registration_sha256,
            context=context,
            pool_search_floor=pool_search_floor,
            pool_ledger_anchor=pool_ledger_anchor,
            denominator_context=(
                {
                    "kind": "candidate_pool_run",
                    "pool_search_floor": pool_search_floor,
                    "pool_ledger_anchor": pool_ledger_anchor,
                }
                if pool_search_floor > 0
                else None
            ),
        )
        if is_terminal:
            # A single lineage that has exhausted every configured reserve vintage must not
            # block the run's OTHER confirmable candidates. Record it as unattempted and
            # continue. EVERY other terminal -- integrity, security, power, denominator,
            # firewall -- remains an unchanged hard whole-run refusal (return here).
            if payload.get("status") == "reserve_epoch_exhausted":
                results.append({
                    **payload,
                    "claim_id": row.get("claim_id"),
                    "unattempted": True,
                })
                continue
            return payload
        results.append(payload)

    unattempted = [
        item.get("claim_id")
        for item in results
        if isinstance(item, dict) and item.get("unattempted")
    ]
    if unattempted:
        # Do NOT freeze an immutable run-level confirmation.json while candidates remain
        # unattempted: the per-candidate checkpoints already durably record every confirmed
        # candidate, so a re-run after a new reserve vintage is minted resumes those from
        # cache and re-attempts only the exhausted lineages. Writing "complete" here would
        # permanently short-circuit that resume. Graduation is likewise deferred until the
        # run resolves fully.
        confirmed = [
            item for item in results
            if isinstance(item, dict) and not item.get("unattempted")
        ]
        if not confirmed:
            # No candidate could be attempted -- every lineage exhausted its vintages. Preserve
            # the verbatim whole-run exhaustion terminal unchanged from before this hardening
            # (only the mixed some-confirmed/some-exhausted case below is new).
            first = next(item for item in results if item.get("unattempted"))
            terminal = {
                key: value for key, value in first.items()
                if key not in ("unattempted", "claim_id")
            }
            terminal["candidate_results"] = results
            terminal["unattempted"] = unattempted
            return terminal
        partial = {
            "status": "partial",
            "reason": (
                "some candidate lineages have exhausted every configured reserve vintage; "
                "re-run after minting a new reserve vintage to attempt them"
            ),
            "reserve_id": reserve_id,
            "whole_search_denominator": whole_search,
            "pre_registration": {
                "status": pre_registration_status,
                "sha256": pre_registration_sha256,
            },
            "candidate_results": results,
            "unattempted": unattempted,
        }
        if pool_search_floor > 0:
            partial["pool_search_floor"] = pool_search_floor
            partial["pool_ledger_anchor"] = pool_ledger_anchor
        return partial

    payload = {
        "status": "complete",
        "reserve_id": reserve_id,
        "whole_search_denominator": whole_search,
        "pre_registration": {
            "status": pre_registration_status,
            "sha256": pre_registration_sha256,
        },
        "candidate_results": results,
    }
    if pool_search_floor > 0:
        payload["pool_search_floor"] = pool_search_floor
        payload["pool_ledger_anchor"] = pool_ledger_anchor
    _write_immutable_json(root, result_path, payload)
    _project_graduation_locked(root, run_id, manifest, rows, context=context)
    return payload
