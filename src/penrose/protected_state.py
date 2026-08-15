"""Stable, metadata-only snapshots of Penrose's protected runtime state.

This module is deliberately a small package boundary: it reads ``penrose.config``
and the filesystem only.  It does not import repository scripts or the dashboard,
and it never reads rows from a protected store into the manifest.  A manifest records
only relative paths, existence, sizes, hashes, and the W0 classification.

The snapshot is a characterization tool, not a persistence layer.  Missing stores
are represented as ``exists=False`` and do not raise.  The fixed snapshot output
file is omitted from directory hashes only when it is the directory being hashed;
otherwise a manifest would hash itself and could never be stable across rewrites.
That self-reference exception is separate from the only recursive-store exclusions:
lock files and the three explicitly documented derived cache names below.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from . import config


SCIENTIFIC_APPEND_ONLY = "scientific_append_only"
SCIENTIFIC_REPLACE_GUARDED = "scientific_replace_guarded"
OPERATIONAL_APPEND_ONLY = "operational_append_only"
DERIVED_PROJECTION = "derived_projection"
EPHEMERAL = "ephemeral"

CLASSIFICATIONS = frozenset({
    SCIENTIFIC_APPEND_ONLY,
    SCIENTIFIC_REPLACE_GUARDED,
    OPERATIONAL_APPEND_ONLY,
    DERIVED_PROJECTION,
    EPHEMERAL,
})


class InvariantType(str, Enum):
    """The hard W0 property appropriate for a store's contents."""

    BYTE_INVARIANT = "BYTE_INVARIANT"
    APPEND_ONLY_CHAIN = "APPEND_ONLY_CHAIN"
    CAS_SUPERSET = "CAS_SUPERSET"
    DERIVED = "DERIVED"


BLOCKING_INVARIANTS = frozenset({
    InvariantType.BYTE_INVARIANT,
    InvariantType.APPEND_ONLY_CHAIN,
    InvariantType.CAS_SUPERSET,
})

# These are the only recursive-store exclusions.  Keep this list explicit: a new
# ignore here changes what a protected hash means and therefore needs a new wave.
LOCK_FILE_GLOB = "*.lock"
DERIVED_CACHE_NAMES = (".llm_cache", "__pycache__", ".embed_cache")
MANIFEST_EXCLUSIONS = {
    "lock_files": LOCK_FILE_GLOB,
    "derived_caches": DERIVED_CACHE_NAMES,
}

DEFAULT_SNAPSHOT_RELATIVE = "reports/protected_state/protected_state_manifest.json"
DEFAULT_SNAPSHOT_DIR_RELATIVE = "reports/protected_state"
SEMANTIC_BURN_STORE_RELATIVE = "semantic_burn_records/"
SEMANTIC_BURN_PATTERNS = (
    ".holdout/locks/*.lock",
    ".holdout_burned",
    ".holdout_burned.<claim-slug>.<16-lower-hex>.lock",
    "archives/syntheses/*/confirmation_locks/*.lock",
)
# Burn records are tiny and live at three bounded directory depths.  Refuse an
# anomalous tree instead of recursively walking attacker-controlled state or
# silently taking an incomplete snapshot.
MAX_SEMANTIC_BURN_DIRECTORY_ENTRIES = 100_000
MAX_SEMANTIC_BURN_VISITS = 100_000
MAX_SEMANTIC_BURN_FILE_BYTES = 1 << 20
LEGACY_CLAIM_BURN_RE = re.compile(
    r"^\.holdout_burned\."
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,77}[A-Za-z0-9])?"
    r"|[A-Za-z0-9][A-Za-z0-9_.-]{79})\."
    r"[0-9a-f]{16}\.lock$"
)
SCHEMA_VERSION = 2


class ProtectedStateError(ValueError):
    """A malformed protected-state definition or baseline."""


@dataclass(frozen=True)
class StoreRule:
    """Classification and expected filesystem shape for one store."""

    classification: str
    rationale: str
    kind: str
    invariant: InvariantType

    def __post_init__(self) -> None:
        if self.classification not in CLASSIFICATIONS:
            raise ValueError(f"unknown protected-state classification: {self.classification}")
        if self.kind not in {"file", "dir"}:
            raise ValueError(f"unknown protected-state kind: {self.kind}")
        if not isinstance(self.invariant, InvariantType):
            raise ValueError(f"unknown protected-state invariant: {self.invariant}")


def _default_invariant(classification: str) -> InvariantType:
    if classification in {DERIVED_PROJECTION, EPHEMERAL}:
        return InvariantType.DERIVED
    if classification == SCIENTIFIC_REPLACE_GUARDED:
        return InvariantType.BYTE_INVARIANT
    return InvariantType.APPEND_ONLY_CHAIN


def _file(
    classification: str,
    rationale: str,
    invariant: InvariantType | None = None,
) -> StoreRule:
    return StoreRule(classification, rationale, "file", invariant or _default_invariant(classification))


def _dir(
    classification: str,
    rationale: str,
    invariant: InvariantType | None = None,
) -> StoreRule:
    return StoreRule(classification, rationale, "dir", invariant or _default_invariant(classification))


# Classification is keyed by config attribute rather than by an absolute path.
# This is the completeness tripwire: a new Path-valued config store must be added
# here (with a one-line rationale) before it can enter a manifest.
CONFIG_STORE_RULES: Mapping[str, StoreRule] = {
    "BRAIN_HOME": _dir(DERIVED_PROJECTION, "Derived legacy learning projection rebuilt from protected records."),
    "BRAINSTORE_DB": _file(DERIVED_PROJECTION, "Derived native learning database rebuilt from protected records."),
    "LLM_CACHE_DIR": _dir(DERIVED_PROJECTION, "Language-model response cache is a regenerable derived projection."),
    "ARCHIVES": _dir(SCIENTIFIC_APPEND_ONLY, "Immutable source and adjudication archives preserve scientific inputs.", InvariantType.CAS_SUPERSET),
    "DREAM_ARCHIVES": _dir(SCIENTIFIC_APPEND_ONLY, "Frozen generated candidates are scientific discovery records.", InvariantType.CAS_SUPERSET),
    "INBOX": _dir(SCIENTIFIC_APPEND_ONLY, "Operator-submitted claims remain preserved source inputs.", InvariantType.BYTE_INVARIANT),
    "REPORTS": _dir(DERIVED_PROJECTION, "Generated reports are projections of protected run state."),
    "AUDIT": _dir(SCIENTIFIC_APPEND_ONLY, "Hash-chained audit events are append-only scientific records."),
    "RECEIPTS": _dir(SCIENTIFIC_APPEND_ONLY, "Content-addressed reconstruction receipts preserve adjudication evidence.", InvariantType.BYTE_INVARIANT),
    "REPRODUCTION_INPUTS": _dir(SCIENTIFIC_APPEND_ONLY, "Content-addressed canonical runtime inputs preserve adjudication evidence.", InvariantType.CAS_SUPERSET),
    "DATA_CACHE": _dir(EPHEMERAL, "Local data cache is reproducible and can be discarded."),
    "HOLDOUT_DIR": _dir(SCIENTIFIC_REPLACE_GUARDED, "Single-use confirmation and burn state may change only through guarded operations."),
    "DECISIONS_LOG": _file(SCIENTIFIC_APPEND_ONLY, "Decision history is append-only and carries the scientific verdict record.", InvariantType.BYTE_INVARIANT),
    "PRINCIPLES_LOG": _file(SCIENTIFIC_APPEND_ONLY, "Human-approved corpus principles are append-only scientific knowledge."),
    "PRINCIPLES_PROPOSED": _file(DERIVED_PROJECTION, "Unapproved principle proposals are regenerable projections."),
    "PROPOSALS_LOG": _file(DERIVED_PROJECTION, "Proposal alias points at the same regenerable projection."),
    "REVIEW_QUEUE": _file(OPERATIONAL_APPEND_ONLY, "P9 review work is an append-only operator queue."),
    "DATA_REQUESTS": _file(OPERATIONAL_APPEND_ONLY, "Missing-data requests are an append-only operator queue."),
    "PROCESSED_PAPERS": _file(OPERATIONAL_APPEND_ONLY, "Processed-source cursor is an append-only operational ledger.", InvariantType.BYTE_INVARIANT),
    "DREAM_RUNS": _file(OPERATIONAL_APPEND_ONLY, "Generator lifecycle records are append-only operational run logs."),
    "RUNS_LOG": _file(OPERATIONAL_APPEND_ONLY, "Pipeline run records are append-only operational run logs."),
    "CORPUS_EPOCH_MANIFEST": _file(SCIENTIFIC_REPLACE_GUARDED, "Active corpus epoch changes only through guarded epoch tooling."),
    "FAILED_PAPERS": _file(OPERATIONAL_APPEND_ONLY, "Ingestion failures are append-only operational diagnostics."),
    "PROGRESS_JSON": _file(DERIVED_PROJECTION, "Dashboard progress is a regenerable live projection."),
    "ANALYSIS_INDEX": _file(DERIVED_PROJECTION, "Analysis index is a regenerable report projection."),
    "TRACES": _file(DERIVED_PROJECTION, "Per-claim traces are regenerable observability projections."),
    "FIDELITY_REJECTIONS": _file(DERIVED_PROJECTION, "Fidelity rejection view is derived from adjudication state."),
    "CONSTRAINT_LEDGER": _file(SCIENTIFIC_APPEND_ONLY, "Cost-feasibility constraints are append-only and non-evidential."),
    "CONCEPTS": _file(DERIVED_PROJECTION, "Concept rows are a regenerable corpus projection."),
    "CORPUS_GRAPH": _file(DERIVED_PROJECTION, "Corpus graph is rebuilt from protected evidence cards."),
    "CORPUS_JSON": _file(DERIVED_PROJECTION, "Dashboard corpus JSON is a regenerable view."),
    "SOURCE_TITLE_OVERLAY": _file(
        DERIVED_PROJECTION, "Presentation-only source title backfill is a regenerable dashboard view."),
    "CONNECTIONS_SNAPSHOTS": _dir(
        SCIENTIFIC_APPEND_ONLY,
        "Content-addressed advisory connection snapshots are append-only recovery records.",
        InvariantType.CAS_SUPERSET,
    ),
    "GROUNDING_EXPOSURE_EVENTS": _dir(
        SCIENTIFIC_APPEND_ONLY,
        "Content-addressed grounding exposure events preserve generation observability.",
        InvariantType.CAS_SUPERSET,
    ),
    "GROUNDING_TELEMETRY": _file(
        DERIVED_PROJECTION,
        "Grounding funnel counts are a regenerable observability projection.",
    ),
    "SYNTHESIS_ARCHIVES": _dir(SCIENTIFIC_APPEND_ONLY, "Frozen synthesis candidates and receipts preserve discovery evidence.", InvariantType.CAS_SUPERSET),
    "ADAPTIVE_HOLDOUT_LEDGERS": _dir(
        SCIENTIFIC_APPEND_ONLY,
        "Per-vintage adaptive-holdout budget events are an append-only scientific ledger.",
        InvariantType.APPEND_ONLY_CHAIN,
    ),
    "CANDIDATE_POOL": _dir(SCIENTIFIC_APPEND_ONLY, "Cross-run pool admissions fix the confirmation search-denominator population and only ever append.", InvariantType.APPEND_ONLY_CHAIN),
    "SYNTHESIS_RUNS": _file(OPERATIONAL_APPEND_ONLY, "Synthesis lifecycle records are append-only operational run logs."),
    "LIVE_JSON": _file(DERIVED_PROJECTION, "Dashboard live JSON is a regenerable status view."),
    "AUTO_MODULES": _dir(DERIVED_PROJECTION, "Untrusted generated modules are a rebuildable implementation projection."),
}


# These Path-valued config attributes are intentionally not protected stores.  The
# cache is excluded above; the others are code/data roots or an external tool path.
CONFIG_NON_STORE_PATH_ATTRS: Mapping[str, str] = {
    "ROOT": "repository anchor, not a runtime store",
    "MODULES": "reviewed source-code registry, not runtime state",
    "DATA_DIR": "external catalog input, not a Penrose runtime store",
    "PMA_VENV_PY": "external analysis-interpreter reference, never a writable store",
    "ADAPTIVE_HOLDOUT_SECRETS": (
        "ephemeral local credential store; secret bytes and hashes must never "
        "enter a shareable protected-state manifest"
    ),
}


# Paths introduced by corpus-epoch and replay tooling but not exposed as config
# attributes.  All are relative to the configured runtime root.
EXTRA_STORE_RULES: Mapping[str, StoreRule] = {
    "backtest_ledger.tsv": _file(SCIENTIFIC_APPEND_ONLY, "Trial and denominator history is append-only scientific state.", InvariantType.BYTE_INVARIANT),
    "inbox_offdomain": _dir(OPERATIONAL_APPEND_ONLY, "Off-domain submissions are an append-only routing record.", InvariantType.BYTE_INVARIANT),
    "reset_archive": _dir(SCIENTIFIC_APPEND_ONLY, "Epoch reset archives are recovery records and never discarded automatically.", InvariantType.CAS_SUPERSET),
    "run_archive": _dir(SCIENTIFIC_APPEND_ONLY, "Run snapshots preserve reproducibility evidence.", InvariantType.CAS_SUPERSET),
    "modules/_specs": _dir(DERIVED_PROJECTION, "Generated module specifications are regenerable reconstruction projections."),
    "reports/replay_inventory.jsonl": _file(SCIENTIFIC_APPEND_ONLY, "Replay inventory fixes the historical cohort and denominator population.", InvariantType.APPEND_ONLY_CHAIN),
    "reports/rescore_replay_manifest.json": _file(SCIENTIFIC_APPEND_ONLY, "Replay manifest records a guarded corpus re-adjudication.", InvariantType.BYTE_INVARIANT),
    "reports/rescore_replay_checkpoints": _dir(SCIENTIFIC_APPEND_ONLY, "Replay checkpoints preserve resumable scientific work.", InvariantType.BYTE_INVARIANT),
    "reports/rescore_replay_journal.jsonl": _file(SCIENTIFIC_APPEND_ONLY, "Replay journal is append-only scientific audit state.", InvariantType.APPEND_ONLY_CHAIN),
    "reports/corpus_epoch_rebuild": _dir(SCIENTIFIC_APPEND_ONLY, "Epoch migration reports preserve guarded corpus operations.", InvariantType.BYTE_INVARIANT),
    "reports/charts": _dir(DERIVED_PROJECTION, "Rendered report charts are regenerable analysis projections."),
    "reports/data_unlock_matrix.jsonl": _file(DERIVED_PROJECTION, "Data-unlock matrix is a regenerable analysis projection."),
    "reports/wq_alpha_regen_report.json": _file(DERIVED_PROJECTION, "Regeneration report is a derived analysis projection."),
    "reports/proposals.jsonl": _file(DERIVED_PROJECTION, "Legacy proposal view is a regenerable projection."),
    "reports/dashboard.pid.json": _file(DERIVED_PROJECTION, "Dashboard process metadata is a regenerable operational view."),
}


SEMANTIC_BURN_RULE = _dir(
    SCIENTIFIC_APPEND_ONLY,
    "Single-use confirmation burn records remain immutable after first observation.",
    InvariantType.CAS_SUPERSET,
)


def _validate_rule_map(rules: Mapping[str, StoreRule]) -> None:
    for name, rule in rules.items():
        if not isinstance(name, str) or not name:
            raise ProtectedStateError("protected-state rule has an empty name")
        if rule.classification not in CLASSIFICATIONS:
            raise ProtectedStateError(f"unclassified protected-state rule: {name}")


def unclassified_config_path_attrs() -> list[str]:
    """Return Path-valued config attributes lacking a W0 store decision.

    The result is intentionally strict.  A future Path-valued config setting must
    be explicitly classified or explicitly documented as non-store state.
    """
    _validate_rule_map(CONFIG_STORE_RULES)
    missing = []
    for name, value in sorted(vars(config).items()):
        if name.startswith("_") or not isinstance(value, Path):
            continue
        if name not in CONFIG_STORE_RULES and name not in CONFIG_NON_STORE_PATH_ATTRS:
            missing.append(name)
    return missing


def _rooted_path(path: Path, configured_root: Path, target_root: Path) -> tuple[str | None, Path | None]:
    """Return a private-safe relative path and its target-root realization."""
    try:
        relative = path.resolve(strict=False).relative_to(configured_root.resolve(strict=False))
    except (OSError, ValueError):
        return None, None
    rel = relative.as_posix()
    return rel, target_root / relative


def _canonical_relative(relative: str, kind: str) -> str:
    normalized = str(PurePosixPath(relative.replace("\\", "/")))
    if normalized == ".":
        normalized = ""
    if kind == "dir" and normalized and not normalized.endswith("/"):
        return normalized + "/"
    return normalized


def _path_is_excluded(name: str) -> bool:
    return fnmatch.fnmatchcase(name, LOCK_FILE_GLOB) or name in DERIVED_CACHE_NAMES


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists() or path.is_symlink()
    except OSError:
        return False


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    length = 0
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                length += len(chunk)
                digest.update(chunk)
        return length, digest.hexdigest()
    except OSError as exc:
        return 0, f"unavailable:{type(exc).__name__}"


def _stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


class _SemanticTraversalError(RuntimeError):
    def __init__(self, marker: str):
        super().__init__(marker)
        self.marker = marker


@dataclass
class _VisitBudget:
    used: int = 0

    def observe(self) -> None:
        self.used += 1
        if self.used > MAX_SEMANTIC_BURN_VISITS:
            raise _SemanticTraversalError("unavailable:visit-limit")


@dataclass
class _HeldDirectory:
    fd: int
    relative: str
    identity: tuple[int, int, int, int, int, int]
    parent: "_HeldDirectory | None" = None
    name: str | None = None


@dataclass(frozen=True)
class _ObservedFile:
    parent: _HeldDirectory
    name: str
    identity: tuple[int, int, int, int, int, int]


class _SemanticDirectoryTree:
    """A no-follow descriptor tree anchored to one held runtime root."""

    def __init__(self, root: Path, root_handle: _HeldDirectory):
        self.root = root
        self.root_handle = root_handle
        self.handles = [root_handle]
        self.files: list[_ObservedFile] = []

    @classmethod
    def open(cls, root: Path) -> "_SemanticDirectoryTree | None":
        required_flags = ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")
        if (
            any(not hasattr(os, name) for name in required_flags)
            or os.open not in os.supports_dir_fd
            or os.stat not in os.supports_dir_fd
            or os.stat not in os.supports_follow_symlinks
            or os.scandir not in os.supports_fd
        ):
            raise _SemanticTraversalError("unavailable:descriptor-safety-unsupported")
        try:
            before = root.lstat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise _SemanticTraversalError(f"unavailable:{type(exc).__name__}") from exc
        if stat.S_ISLNK(before.st_mode):
            raise _SemanticTraversalError("unavailable:symlink")
        if not stat.S_ISDIR(before.st_mode):
            raise _SemanticTraversalError("unavailable:unsupported-file-type")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor: int | None = None
        try:
            descriptor = os.open(root, flags)
            opened = os.fstat(descriptor)
        except OSError as exc:
            if descriptor is not None:
                os.close(descriptor)
            raise _SemanticTraversalError(f"unavailable:{type(exc).__name__}") from exc
        if _stat_identity(before) != _stat_identity(opened):
            os.close(descriptor)
            raise _SemanticTraversalError("unavailable:root-changed-during-open")
        return cls(root, _HeldDirectory(
            fd=descriptor,
            relative=".",
            identity=_stat_identity(opened),
        ))

    def open_child(
        self,
        parent: _HeldDirectory,
        name: str,
        relative: str,
        *,
        budget: _VisitBudget,
        missing_ok: bool,
        non_directory_ok: bool = False,
    ) -> _HeldDirectory | None:
        try:
            before = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
        except FileNotFoundError as exc:
            if missing_ok:
                return None
            raise _SemanticTraversalError("unavailable:observed-entry-removed") from exc
        except OSError as exc:
            raise _SemanticTraversalError(f"unavailable:{type(exc).__name__}") from exc
        budget.observe()
        if stat.S_ISLNK(before.st_mode):
            raise _SemanticTraversalError("unavailable:symlink")
        if not stat.S_ISDIR(before.st_mode):
            if non_directory_ok:
                return None
            raise _SemanticTraversalError("unavailable:unsupported-file-type")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor: int | None = None
        try:
            descriptor = os.open(name, flags, dir_fd=parent.fd)
            opened = os.fstat(descriptor)
        except OSError as exc:
            if descriptor is not None:
                os.close(descriptor)
            raise _SemanticTraversalError("unavailable:directory-changed-during-open") from exc
        if _stat_identity(before) != _stat_identity(opened):
            os.close(descriptor)
            raise _SemanticTraversalError("unavailable:directory-changed-during-open")
        handle = _HeldDirectory(
            fd=descriptor,
            relative=relative,
            identity=_stat_identity(opened),
            parent=parent,
            name=name,
        )
        self.handles.append(handle)
        return handle

    def revalidate(self) -> None:
        for observed in self.files:
            try:
                path_now = os.stat(
                    observed.name,
                    dir_fd=observed.parent.fd,
                    follow_symlinks=False,
                )
            except OSError as exc:
                raise _SemanticTraversalError(
                    "unavailable:file-revalidation-failed"
                ) from exc
            if _stat_identity(path_now) != observed.identity:
                raise _SemanticTraversalError(
                    "unavailable:file-changed-after-read"
                )
        for handle in reversed(self.handles):
            try:
                descriptor_now = os.fstat(handle.fd)
                if handle.parent is None:
                    path_now = self.root.lstat()
                else:
                    assert handle.name is not None
                    path_now = os.stat(
                        handle.name,
                        dir_fd=handle.parent.fd,
                        follow_symlinks=False,
                    )
            except OSError as exc:
                raise _SemanticTraversalError(
                    "unavailable:directory-revalidation-failed"
                ) from exc
            if (
                _stat_identity(descriptor_now) != handle.identity
                or _stat_identity(path_now) != handle.identity
            ):
                raise _SemanticTraversalError(
                    "unavailable:directory-changed-during-scan"
                )

    def close(self) -> None:
        for handle in reversed(self.handles):
            try:
                os.close(handle.fd)
            except OSError:
                pass


def _directory_names(
    directory: _HeldDirectory,
    budget: _VisitBudget,
) -> list[str]:
    """Incrementally retain at most the configured limit, then sort."""
    names: list[str] = []
    try:
        with os.scandir(directory.fd) as iterator:
            for entry in iterator:
                if len(names) >= MAX_SEMANTIC_BURN_DIRECTORY_ENTRIES:
                    raise _SemanticTraversalError("unavailable:directory-entry-limit")
                budget.observe()
                names.append(entry.name)
    except _SemanticTraversalError:
        raise
    except OSError as exc:
        raise _SemanticTraversalError(f"unavailable:{type(exc).__name__}") from exc
    return sorted(names)


def _hash_semantic_burn_at(
    tree: _SemanticDirectoryTree,
    directory: _HeldDirectory,
    name: str,
) -> tuple[int, str]:
    """Hash one descriptor-relative regular file and revalidate its directory entry."""
    try:
        before = os.stat(name, dir_fd=directory.fd, follow_symlinks=False)
    except OSError as exc:
        raise _SemanticTraversalError("unavailable:file-revalidation-failed") from exc
    if stat.S_ISLNK(before.st_mode):
        raise _SemanticTraversalError("unavailable:symlink")
    if not stat.S_ISREG(before.st_mode):
        raise _SemanticTraversalError("unavailable:unsupported-file-type")
    if before.st_size > MAX_SEMANTIC_BURN_FILE_BYTES:
        raise _SemanticTraversalError("unavailable:file-too-large")

    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    descriptor: int | None = None
    try:
        descriptor = os.open(name, flags, dir_fd=directory.fd)
        opened = os.fstat(descriptor)
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise _SemanticTraversalError("unavailable:file-changed-during-open") from exc
    assert descriptor is not None
    digest = hashlib.sha256()
    length = 0
    try:
        if _stat_identity(before) != _stat_identity(opened):
            raise _SemanticTraversalError("unavailable:file-changed-during-open")
        while True:
            read_size = min(
                1 << 16,
                MAX_SEMANTIC_BURN_FILE_BYTES + 1 - length,
            )
            chunk = os.read(descriptor, read_size)
            if not chunk:
                break
            length += len(chunk)
            if length > MAX_SEMANTIC_BURN_FILE_BYTES:
                raise _SemanticTraversalError("unavailable:file-too-large")
            digest.update(chunk)
        descriptor_now = os.fstat(descriptor)
        path_now = os.stat(name, dir_fd=directory.fd, follow_symlinks=False)
    except _SemanticTraversalError:
        raise
    except OSError as exc:
        raise _SemanticTraversalError("unavailable:file-revalidation-failed") from exc
    finally:
        os.close(descriptor)
    if (
        _stat_identity(opened) != _stat_identity(descriptor_now)
        or _stat_identity(opened) != _stat_identity(path_now)
    ):
        raise _SemanticTraversalError("unavailable:file-changed-during-read")
    if length != opened.st_size:
        raise _SemanticTraversalError("unavailable:short-read")
    tree.files.append(_ObservedFile(
        parent=directory,
        name=name,
        identity=_stat_identity(opened),
    ))
    return length, digest.hexdigest()


def _unavailable_entry(marker: str) -> dict[str, Any]:
    return {"relative_path": ".", "byte_length": 0, "sha256": marker}


def _lock_entries(
    tree: _SemanticDirectoryTree,
    directory: _HeldDirectory,
    budget: _VisitBudget,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for name in _directory_names(directory, budget):
        if not fnmatch.fnmatchcase(name, LOCK_FILE_GLOB):
            continue
        length, digest = _hash_semantic_burn_at(tree, directory, name)
        entries.append({
            "relative_path": f"{directory.relative}/{name}",
            "byte_length": length,
            "sha256": digest,
        })
    return entries


def _semantic_burn_entries(root: Path) -> list[dict[str, Any]]:
    """Enumerate exact burn contracts from one held, no-follow descriptor tree."""
    tree: _SemanticDirectoryTree | None = None
    entries: list[dict[str, Any]] = []
    failure: str | None = None
    try:
        tree = _SemanticDirectoryTree.open(root)
        if tree is None:
            return []
        budget = _VisitBudget()
        root_handle = tree.root_handle

        for name in _directory_names(root_handle, budget):
            if name != ".holdout_burned" and LEGACY_CLAIM_BURN_RE.fullmatch(name) is None:
                continue
            length, digest = _hash_semantic_burn_at(tree, root_handle, name)
            entries.append({
                "relative_path": name,
                "byte_length": length,
                "sha256": digest,
            })

        holdout = tree.open_child(
            root_handle, ".holdout", ".holdout", budget=budget, missing_ok=True
        )
        if holdout is not None:
            locks = tree.open_child(
                holdout,
                "locks",
                ".holdout/locks",
                budget=budget,
                missing_ok=True,
            )
            if locks is not None:
                entries.extend(_lock_entries(tree, locks, budget))

        archives = tree.open_child(
            root_handle, "archives", "archives", budget=budget, missing_ok=True
        )
        if archives is not None:
            syntheses = tree.open_child(
                archives,
                "syntheses",
                "archives/syntheses",
                budget=budget,
                missing_ok=True,
            )
            if syntheses is not None:
                for run_name in _directory_names(syntheses, budget):
                    run = tree.open_child(
                        syntheses,
                        run_name,
                        f"archives/syntheses/{run_name}",
                        budget=budget,
                        missing_ok=False,
                        non_directory_ok=True,
                    )
                    if run is None:
                        continue
                    relative = f"{run.relative}/confirmation_locks"
                    confirmation_locks = tree.open_child(
                        run,
                        "confirmation_locks",
                        relative,
                        budget=budget,
                        missing_ok=True,
                    )
                    if confirmation_locks is not None:
                        entries.extend(_lock_entries(tree, confirmation_locks, budget))
    except _SemanticTraversalError as exc:
        failure = exc.marker
    finally:
        if tree is not None:
            try:
                tree.revalidate()
            except _SemanticTraversalError as exc:
                if failure is None:
                    failure = exc.marker
            tree.close()
    if failure is not None:
        return [_unavailable_entry(failure)]
    entries.sort(key=lambda entry: entry["relative_path"])
    return entries


def _semantic_burn_record(root: Path) -> dict[str, Any]:
    entries = _semantic_burn_entries(root)
    digest = hashlib.sha256()
    total = 0
    for entry in entries:
        relative = entry["relative_path"]
        length = entry["byte_length"]
        child_digest = entry["sha256"]
        digest.update(f"{relative}\0{length}\0{child_digest}\n".encode("utf-8"))
        total += length
    return {
        "relative_path": SEMANTIC_BURN_STORE_RELATIVE,
        "exists": True,
        "kind": "dir",
        "byte_length": total,
        "sha256": f"tree-sha256:{digest.hexdigest()}",
        "classification": SEMANTIC_BURN_RULE.classification,
        "invariant": SEMANTIC_BURN_RULE.invariant.value,
        "entries": entries,
    }


def _line_hashes(path: Path) -> list[str]:
    """Return hashes of physical lines, including their line endings."""
    try:
        data = path.read_bytes()
    except OSError:
        return []
    return [hashlib.sha256(line).hexdigest() for line in data.splitlines(keepends=True)]


def _tree_items(path: Path, prefix: str = "") -> Iterable[tuple[str, int, str]]:
    """Yield deterministic directory-hash records without following symlinks."""
    try:
        children = sorted(path.iterdir(), key=lambda child: child.name)
    except OSError as exc:
        yield (f"U {prefix or '.'}", 0, f"unavailable:{type(exc).__name__}")
        return

    for child in children:
        if _path_is_excluded(child.name):
            continue
        relative = f"{prefix}/{child.name}" if prefix else child.name
        try:
            if child.is_symlink():
                target_digest = hashlib.sha256(os.readlink(child).encode("utf-8")).hexdigest()
                yield (f"L {relative}", 0, target_digest)
            elif child.is_dir():
                yield (f"D {relative}", 0, "")
                yield from _tree_items(child, relative)
            elif child.is_file():
                length, digest = _hash_file(child)
                yield (f"F {relative} {length}", length, digest)
            else:
                yield (f"U {relative}", 0, "unsupported")
        except OSError as exc:
            yield (f"U {relative}", 0, f"unavailable:{type(exc).__name__}")


def _tree_hash(
    path: Path,
    *,
    exclude_relatives: Iterable[str] = (),
) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    excluded = {
        str(PurePosixPath(relative))
        for relative in exclude_relatives
        if relative
    }
    for record, length, child_digest in _tree_items(path):
        relative = record.split(" ", 2)[1]
        if any(relative == item or relative.startswith(f"{item}/") for item in excluded):
            continue
        digest.update(record.encode("utf-8"))
        digest.update(b" ")
        digest.update(child_digest.encode("ascii", errors="replace"))
        digest.update(b"\n")
        total += length
    return total, f"tree-sha256:{digest.hexdigest()}"


def _append_entries(path: Path) -> list[dict[str, Any]]:
    """Capture the immutable prefix metadata for an append-only file tree."""
    entries: list[dict[str, Any]] = []
    if path.is_file():
        length, digest = _hash_file(path)
        entries.append({
            "relative_path": "",
            "byte_length": length,
            "sha256": digest,
            "line_sha256": _line_hashes(path),
        })
        return entries
    if not path.is_dir():
        return entries
    for child in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        if not child.is_file() or _path_is_excluded(child.name):
            continue
        relative = child.relative_to(path).as_posix()
        length, digest = _hash_file(child)
        entries.append({
            "relative_path": relative,
            "byte_length": length,
            "sha256": digest,
            "line_sha256": _line_hashes(child),
        })
    return entries


def _cas_entries(path: Path) -> list[dict[str, Any]]:
    """Capture the path-to-bytes set for a content-addressed directory."""
    entries: list[dict[str, Any]] = []
    if not path.is_dir():
        return entries
    for child in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        if not child.is_file() or _path_is_excluded(child.name):
            continue
        relative = child.relative_to(path).as_posix()
        length, digest = _hash_file(child)
        entries.append({
            "relative_path": relative,
            "byte_length": length,
            "sha256": digest,
        })
    return entries


def _record_for(
    path: Path | None,
    rule: StoreRule,
    *,
    store_relative: str,
    exclude_relatives: Iterable[str] = (),
) -> dict[str, Any]:
    invariant = rule.invariant
    if path is None or not _safe_exists(path):
        row = {
            "relative_path": "",
            "exists": False,
            "kind": rule.kind,
            "byte_length": 0,
            "sha256": None,
            "classification": rule.classification,
            "invariant": invariant.value,
        }
        if invariant in {InvariantType.APPEND_ONLY_CHAIN, InvariantType.CAS_SUPERSET}:
            row["entries"] = []
        return row

    try:
        is_symlink = path.is_symlink()
        actual_kind = "dir" if path.is_dir() else "file" if path.is_file() else rule.kind
        if is_symlink:
            return {
                "relative_path": "",
                "exists": True,
                "kind": actual_kind,
                "byte_length": 0,
                "sha256": "unavailable:symlink",
                "classification": rule.classification,
                "invariant": invariant.value,
            }
        local_exclusions: list[str] = []
        store_prefix = store_relative.rstrip("/")
        for exclude_relative in exclude_relatives:
            if exclude_relative == store_prefix:
                local_exclusions.append("")
            elif exclude_relative.startswith(f"{store_prefix}/"):
                local_exclusions.append(exclude_relative[len(store_prefix) + 1:])
        if actual_kind == "dir":
            byte_length, digest = _tree_hash(path, exclude_relatives=local_exclusions)
        elif actual_kind == "file":
            byte_length, digest = _hash_file(path)
        else:
            byte_length, digest = 0, "unavailable:unsupported-file-type"
    except OSError as exc:
        actual_kind = rule.kind
        byte_length, digest = 0, f"unavailable:{type(exc).__name__}"
    row = {
        "relative_path": "",
        "exists": True,
        "kind": actual_kind,
        "byte_length": byte_length,
        "sha256": digest,
        "classification": rule.classification,
        "invariant": invariant.value,
    }
    if invariant == InvariantType.APPEND_ONLY_CHAIN:
        row["entries"] = _append_entries(path)
    elif invariant == InvariantType.CAS_SUPERSET:
        row["entries"] = _cas_entries(path)
    return row


def _config_target_path(
    attr: str,
    *,
    configured_root: Path,
    target_root: Path,
) -> tuple[str | None, Path | None]:
    value = getattr(config, attr)
    return _rooted_path(Path(value), configured_root, target_root)


def _add_store(
    stores: dict[str, tuple[Path | None, StoreRule]],
    relative: str,
    path: Path | None,
    rule: StoreRule,
) -> None:
    key = _canonical_relative(relative, rule.kind)
    previous = stores.get(key)
    if previous is not None:
        previous_rule = previous[1]
        if (previous_rule.classification, previous_rule.kind) != (
            rule.classification,
            rule.kind,
        ):
            raise ProtectedStateError(
                f"protected-state path has conflicting classifications: {key}"
            )
        return
    stores[key] = (path, rule)


def _store_paths(root: Path | str | None = None) -> dict[str, tuple[Path | None, StoreRule]]:
    _validate_rule_map(CONFIG_STORE_RULES)
    missing = unclassified_config_path_attrs()
    if missing:
        raise ProtectedStateError(
            "Path-valued config attribute(s) lack a protected-state classification: "
            + ", ".join(missing)
        )

    configured_root = Path(config.ROOT).resolve(strict=False)
    target_root = Path(root).resolve(strict=False) if root is not None else configured_root
    stores: dict[str, tuple[Path | None, StoreRule]] = {}

    for attr in sorted(CONFIG_STORE_RULES):
        relative, path = _config_target_path(
            attr, configured_root=configured_root, target_root=target_root
        )
        if relative is None:
            # Never put an operator's external absolute path in a manifest.  The
            # entry remains visible as an unavailable store under a safe label.
            relative = f"external/{attr.lower()}"
            path = None
        _add_store(stores, relative, path, CONFIG_STORE_RULES[attr])

    for relative in sorted(EXTRA_STORE_RULES):
        _add_store(stores, relative, target_root / relative, EXTRA_STORE_RULES[relative])

    # These two projections are pattern-based in the runtime layout.  Enumerate
    # existing members deterministically while the REPORTS/dashboard roots above
    # still represent the missing/empty stores themselves.
    reports = target_root / "reports"
    if reports.is_dir():
        for child in sorted(reports.glob("*.md"), key=lambda item: item.name):
            _add_store(
                stores,
                child.relative_to(target_root).as_posix(),
                child,
                _file(DERIVED_PROJECTION, "Markdown report is a regenerable analysis projection."),
            )
    dashboard = target_root / "dashboard"
    if dashboard.is_dir():
        for child in sorted(dashboard.glob("*.json"), key=lambda item: item.name):
            _add_store(
                stores,
                child.relative_to(target_root).as_posix(),
                child,
                _file(DERIVED_PROJECTION, "Dashboard JSON is a regenerable projection."),
            )
    return stores


def _relative_output_path(output_path: Path | None, root: Path) -> str | None:
    if output_path is None:
        return None
    try:
        return output_path.resolve(strict=False).relative_to(root.resolve(strict=False)).as_posix()
    except (OSError, ValueError):
        return None


def snapshot_manifest(
    root: Path | str | None = None,
    *,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build a stable protected-state manifest without reading store contents.

    ``root`` is an optional runtime-root override useful for isolated tests.  When
    supplied, config paths under ``config.ROOT`` are translated by relative path;
    external config paths are never read or emitted.
    """
    target_root = Path(root).resolve(strict=False) if root is not None else Path(config.ROOT).resolve(strict=False)
    output = Path(output_path).resolve(strict=False) if output_path is not None else target_root / DEFAULT_SNAPSHOT_RELATIVE
    output_relative = _relative_output_path(output, target_root)
    # Exclude both the default location and an explicitly requested location.  The
    # former matters when comparing with a baseline stored outside this root; the
    # latter keeps custom CLI output from becoming a self-reference.
    manifest_exclusions = [DEFAULT_SNAPSHOT_DIR_RELATIVE, DEFAULT_SNAPSHOT_RELATIVE]
    if output_relative:
        output_parent = PurePosixPath(output_relative).parent.as_posix()
        if output_parent not in {".", ""}:
            manifest_exclusions.append(output_parent)
        if output_relative not in manifest_exclusions:
            manifest_exclusions.append(output_relative)
    stores = _store_paths(target_root)
    rows = []
    for relative in sorted(stores):
        path, rule = stores[relative]
        row = _record_for(
            path,
            rule,
            store_relative=relative,
            exclude_relatives=manifest_exclusions,
        )
        row["relative_path"] = relative
        rows.append(row)
    rows.append(_semantic_burn_record(target_root))
    rows.sort(key=lambda row: row["relative_path"])
    return {
        "schema_version": SCHEMA_VERSION,
        "exclusions": {
            "lock_files": LOCK_FILE_GLOB,
            "derived_caches": list(DERIVED_CACHE_NAMES),
            "manifest": DEFAULT_SNAPSHOT_RELATIVE,
            "semantic_burn_patterns": list(SEMANTIC_BURN_PATTERNS),
        },
        "stores": rows,
    }


# Friendly aliases for callers that use the noun "manifest" or the verb
# "snapshot" for the pure builder.
build_manifest = snapshot_manifest
snapshot = snapshot_manifest
manifest = snapshot_manifest


def classification_summary(manifest: Mapping[str, Any]) -> dict[str, int]:
    """Return deterministic class counts for a manifest."""
    counts = {name: 0 for name in sorted(CLASSIFICATIONS)}
    for row in manifest.get("stores", []):
        classification = row.get("classification")
        if classification not in CLASSIFICATIONS:
            raise ProtectedStateError(f"manifest row has invalid classification: {classification!r}")
        counts[classification] += 1
    return counts


def _manifest_store_map(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = manifest.get("stores")
    if not isinstance(rows, list):
        raise ProtectedStateError("baseline manifest has no stores list")
    out: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ProtectedStateError("baseline manifest contains a malformed store row")
        relative = row.get("relative_path")
        classification = row.get("classification")
        invariant = row.get("invariant")
        if not isinstance(relative, str) or not relative:
            raise ProtectedStateError("baseline manifest contains an invalid relative_path")
        if classification not in CLASSIFICATIONS:
            raise ProtectedStateError(f"baseline manifest contains an invalid classification: {relative}")
        if invariant not in {item.value for item in InvariantType}:
            raise ProtectedStateError(f"manifest row has invalid invariant: {relative}")
        if relative in out:
            raise ProtectedStateError(f"baseline manifest contains duplicate path: {relative}")
        out[relative] = row
    return out


def upgrade_legacy_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Upgrade schema-v1 metadata without inventing v2 chain evidence.

    V1 stored only whole-file/tree hashes. It can prove byte identity, but it
    cannot prove that a changed append-only or CAS store preserved its prefix.
    The tag added here lets comparison report that interval as unverifiable.
    """
    version = manifest.get("schema_version")
    if version == SCHEMA_VERSION:
        return dict(manifest)
    if version != 1:
        raise ProtectedStateError(f"unsupported protected-state schema: {version!r}")
    upgraded = json.loads(json.dumps(manifest))
    upgraded["schema_version"] = SCHEMA_VERSION
    upgraded["upgraded_from_schema"] = 1
    for row in upgraded.get("stores", []):
        if not isinstance(row, dict):
            raise ProtectedStateError("legacy manifest contains a malformed store row")
        classification = row.get("classification")
        if classification not in CLASSIFICATIONS:
            raise ProtectedStateError("legacy manifest contains an invalid classification")
        row["invariant"] = (
            InvariantType.DERIVED.value
            if classification in {DERIVED_PROJECTION, EPHEMERAL}
            else InvariantType.BYTE_INVARIANT.value
        )
        row["legacy_hash_only"] = True
    return upgraded


def compare_manifests(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Return one structured, deterministic W0 result for every known store."""
    before = _manifest_store_map(upgrade_legacy_manifest(baseline))
    after = _manifest_store_map(current)
    results: list[dict[str, str]] = []
    for relative in sorted(set(before) | set(after)):
        old = before.get(relative)
        new = after.get(relative)
        row = new or old
        assert row is not None
        invariant_value = str(row["invariant"])
        if invariant_value not in {item.value for item in InvariantType}:
            raise ProtectedStateError(f"manifest row has invalid invariant: {relative}")
        invariant = InvariantType(invariant_value)
        legacy_hash_only = bool(old and old.get("legacy_hash_only"))

        if legacy_hash_only:
            current_invariant = InvariantType(str(new.get("invariant"))) if new else invariant
            fields = ("exists", "kind", "byte_length", "sha256")
            unchanged = bool(old and new) and all(old.get(field) == new.get(field) for field in fields)
            if unchanged or current_invariant == InvariantType.DERIVED:
                results.append(_comparison_result(
                    relative, current_invariant, "ok",
                    "legacy byte identity satisfied" if unchanged else "derived store changed",
                ))
            elif current_invariant == InvariantType.BYTE_INVARIANT:
                results.append(_comparison_result(
                    relative, current_invariant, "VIOLATION",
                    "byte identity changed since legacy baseline",
                ))
            else:
                results.append(_comparison_result(
                    relative, current_invariant, "UNVERIFIABLE",
                    "legacy schema recorded only a whole-store hash; append/CAS history cannot be reconstructed retroactively",
                ))
            continue

        if old and new and old.get("invariant") != new.get("invariant"):
            results.append(_comparison_result(
                relative, invariant, "VIOLATION", "store invariant changed since baseline"
            ))
            continue
        if invariant == InvariantType.DERIVED:
            results.append(_comparison_result(
                relative, invariant, "ok", "derived store is visible but byte changes are non-blocking"
            ))
            continue
        if invariant == InvariantType.BYTE_INVARIANT:
            detail = _compare_byte_store(old, new)
        elif invariant == InvariantType.APPEND_ONLY_CHAIN:
            detail = _compare_append_store(old, new)
        elif invariant == InvariantType.CAS_SUPERSET:
            detail = _compare_cas_store(old, new)
        else:  # pragma: no cover - guarded by enum validation above
            raise ProtectedStateError(f"unsupported protected-state invariant: {invariant}")
        status = "VIOLATION" if detail else "ok"
        results.append(_comparison_result(relative, invariant, status, detail or "invariant satisfied"))
    return results


def _comparison_result(
    store: str,
    invariant: InvariantType,
    status: str,
    detail: str,
) -> dict[str, str]:
    return {"store": store, "invariant": invariant.value, "status": status, "detail": detail}


def _compare_byte_store(
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any] | None,
) -> str | None:
    if old is None or new is None:
        return "store was added or removed"
    fields = ("exists", "kind", "byte_length", "sha256")
    if any(old.get(field) != new.get(field) for field in fields):
        return "byte identity changed"
    return None


def _entry_map(row: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if row is None:
        return {}
    entries = row.get("entries")
    if not isinstance(entries, list):
        raise ProtectedStateError(
            f"manifest row lacks invariant metadata: {row.get('relative_path', '<unknown>')}"
        )
    out: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("relative_path"), str):
            raise ProtectedStateError("manifest contains malformed invariant metadata")
        relative = entry["relative_path"]
        if relative in out:
            raise ProtectedStateError(f"manifest contains duplicate invariant entry: {relative}")
        out[relative] = entry
    return out


def _compare_append_store(
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any] | None,
) -> str | None:
    if old is None:
        return None
    if not old.get("exists") and (new is None or not new.get("exists")):
        return None
    if new is None or not new.get("exists"):
        return "append-only store or pre-existing file was deleted"
    if not old.get("exists"):
        return None
    before = _entry_map(old)
    after = _entry_map(new)
    for relative, old_entry in before.items():
        current_entry = after.get(relative)
        if current_entry is None:
            return f"pre-existing append-only file was deleted: {relative or '<store>'}"
        old_length = old_entry.get("byte_length")
        current_length = current_entry.get("byte_length")
        old_chain = old_entry.get("line_sha256")
        current_chain = current_entry.get("line_sha256")
        if not isinstance(old_length, int) or not isinstance(current_length, int):
            return f"malformed append-only length metadata: {relative or '<store>'}"
        if not isinstance(old_chain, list) or not isinstance(current_chain, list):
            return f"missing append-only chain metadata: {relative or '<store>'}"
        if current_length < old_length or current_chain[:len(old_chain)] != old_chain:
            return f"pre-existing bytes/rows were rewritten, reordered, or truncated: {relative or '<store>'}"
    return None


def _compare_cas_store(
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any] | None,
) -> str | None:
    after = _entry_map(new) if new is not None else {}
    for relative, current_entry in after.items():
        digest = current_entry.get("sha256")
        if not isinstance(digest, str) or digest.startswith("unavailable:"):
            return f"content-addressed entry is unavailable: {relative}"
    if old is None:
        return None
    if not old.get("exists") and (new is None or not new.get("exists")):
        return None
    if new is None or not new.get("exists"):
        return "content-addressed store was deleted"
    if not old.get("exists"):
        return None
    before = _entry_map(old)
    for relative, old_entry in before.items():
        current_entry = after.get(relative)
        if current_entry is None:
            return f"content-addressed entry was removed: {relative}"
        if (
            current_entry.get("byte_length") != old_entry.get("byte_length")
            or current_entry.get("sha256") != old_entry.get("sha256")
        ):
            return f"content-addressed entry was altered in place: {relative}"
    return None


def compare_to_baseline(baseline_path: Path | str) -> list[dict[str, str]]:
    """Compare current stores to ``baseline_path`` using each store's invariant."""
    path = Path(baseline_path)
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtectedStateError(f"cannot read baseline manifest {path}: {exc}") from exc
    if not isinstance(baseline, dict):
        raise ProtectedStateError("baseline manifest is not a JSON object")
    current = snapshot_manifest(output_path=path)
    return compare_manifests(baseline, current)


def assert_scientific_unchanged(baseline_path: Path | str) -> list[dict[str, str]]:
    """Return W0 results, raising only when a blocking invariant is violated."""
    results = compare_to_baseline(baseline_path)
    violations = [
        result for result in results
        if result["status"] in {"VIOLATION", "UNVERIFIABLE"}
        and InvariantType(result["invariant"]) in BLOCKING_INVARIANTS
    ]
    if violations:
        stores = ", ".join(result["store"] for result in violations)
        raise ProtectedStateError(f"protected-state invariant violation: {stores}")
    return results


def default_snapshot_path(root: Path | str | None = None) -> Path:
    target_root = Path(root).resolve(strict=False) if root is not None else Path(config.ROOT).resolve(strict=False)
    return target_root / DEFAULT_SNAPSHOT_RELATIVE


def write_snapshot(
    output_path: Path | str | None = None,
    *,
    root: Path | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write one stable JSON snapshot atomically and return its path and payload."""
    if output_path is None:
        output = default_snapshot_path(root)
    else:
        output = Path(output_path)
        if not output.is_absolute():
            output = (Path(root) if root is not None else Path(config.ROOT)) / output
    output = output.resolve(strict=False)
    target_root = Path(root).resolve(strict=False) if root is not None else Path(config.ROOT).resolve(strict=False)
    output_relative = _relative_output_path(output, target_root)
    if output_relative and (
        output_relative == "reports/audit"
        or output_relative.startswith("reports/audit/")
    ):
        raise ProtectedStateError("protected-state manifest must live outside reports/audit/")
    manifest = snapshot_manifest(root=root, output_path=output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".lock")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return output, manifest


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(root.resolve(strict=False)).as_posix()
    except (OSError, ValueError):
        return path.name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m penrose.protected_state")
    sub = parser.add_subparsers(dest="command", required=True)
    snapshot_parser = sub.add_parser("snapshot", help="write the protected-state metadata manifest")
    snapshot_parser.add_argument("--output", type=Path, help="optional JSON output path")
    snapshot_parser.add_argument("--root", type=Path, help="optional runtime root (for isolated use)")
    verify_parser = sub.add_parser("verify", help="compare current state with a saved baseline")
    verify_parser.add_argument("--baseline", type=Path, help="baseline JSON (default: schema-v2 snapshot)")
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        try:
            output, manifest = write_snapshot(args.output, root=args.root)
        except (OSError, ProtectedStateError, ValueError) as exc:
            print(f"protected-state: {exc}")
            return 1
        root = Path(args.root).resolve(strict=False) if args.root else Path(config.ROOT).resolve(strict=False)
        print(f"protected-state snapshot: wrote {_display_path(output, root)}")
        print("classification summary:")
        for classification, count in classification_summary(manifest).items():
            print(f"  {classification}: {count}")
        return 0
    if args.command == "verify":
        baseline = args.baseline or default_snapshot_path()
        baseline_path = Path(baseline)
        if not baseline_path.exists():
            root = Path(config.ROOT).resolve(strict=False)
            display = _display_path(baseline_path, root)
            try:
                current = snapshot_manifest(output_path=baseline_path)
            except (OSError, ProtectedStateError, ValueError) as exc:
                print(f"protected-state: {exc}")
                return 1
            has_protected_content = any(
                row["exists"] and row["byte_length"] > 0
                for row in current["stores"]
            )
            if has_protected_content:
                print(
                    f"protected-state: baseline manifest {display} is missing but protected "
                    "stores exist — establish a baseline with "
                    "`python -m penrose.protected_state snapshot` before verifying."
                )
                return 1
            print(
                f"protected-state: no baseline established yet at {display} — nothing to verify "
                "on a fresh clone. After your first run, seal one with "
                "`python -m penrose.protected_state snapshot`."
            )
            return 0
        try:
            results = compare_to_baseline(baseline)
        except (OSError, ProtectedStateError, ValueError) as exc:
            print(f"protected-state: {exc}")
            return 1
        blocking = [
            row for row in results
            if row["status"] in {"VIOLATION", "UNVERIFIABLE"}
            and InvariantType(row["invariant"]) in BLOCKING_INVARIANTS
        ]
        for row in blocking:
            print(f"{row['status']}: {row['store']}: {row['detail']}")
        if blocking:
            print(f"protected-state: FAIL ({len(blocking)} blocking stores)")
            return 1
        print(f"protected-state: PASS ({len(results)} stores)")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
