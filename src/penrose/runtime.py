"""Explicit, repository-local runtime state.

The public compatibility surface in :mod:`penrose.config` predates support for
more than one Penrose repository in a process.  This module gives new callers
an immutable snapshot of paths and policy, plus an instance-owned module
registry.  It intentionally contains no dashboard or scripts imports.

The objects are deliberately small.  Scientific execution still receives the
same configuration values by default; callers opt into isolation by passing a
``RuntimeContext`` explicitly.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, MutableMapping

from . import config
from .data_access import DataAccessAuthority


def _freeze(value: Any) -> Any:
    """Recursively make config snapshots safe from accidental mutation."""
    if isinstance(value, dict):
        return MappingProxyType({str(k): _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class StorePaths:
    """All filesystem locations used by a Penrose runtime snapshot."""

    root: Path
    brain_home: Path
    brainstore_db: Path
    archives: Path
    dream_archives: Path
    inbox: Path
    reports: Path
    audit: Path
    receipts: Path
    modules: Path
    auto_modules: Path
    data_cache: Path
    holdout_dir: Path
    llm_cache_dir: Path
    decisions_log: Path
    principles_log: Path
    principles_proposed: Path
    proposals_log: Path
    review_queue: Path
    data_requests: Path
    processed_papers: Path
    dream_runs: Path
    runs_log: Path
    corpus_epoch_manifest: Path
    failed_papers: Path
    progress_json: Path
    analysis_index: Path
    traces: Path
    fidelity_rejections: Path
    constraint_ledger: Path
    concepts: Path
    corpus_graph: Path
    corpus_json: Path
    synthesis_archives: Path
    synthesis_runs: Path
    live_json: Path
    data_dir: Path
    catalog_path: Path
    pma_venv_py: Path
    backtest_ledger: Path
    connections_json: Path
    connections_snapshots: Path
    grounding_exposure_events: Path
    grounding_telemetry: Path

    @classmethod
    def from_config(cls, config_module=config) -> "StorePaths":
        """Snapshot the currently configured paths without retaining aliases."""
        values = {name: Path(getattr(config_module, name)) for name in (
            "ROOT", "BRAIN_HOME", "BRAINSTORE_DB", "ARCHIVES", "DREAM_ARCHIVES",
            "INBOX", "REPORTS", "AUDIT", "RECEIPTS", "MODULES", "AUTO_MODULES",
            "DATA_CACHE", "HOLDOUT_DIR", "LLM_CACHE_DIR", "DECISIONS_LOG",
            "PRINCIPLES_LOG", "PRINCIPLES_PROPOSED", "PROPOSALS_LOG", "REVIEW_QUEUE",
            "DATA_REQUESTS", "PROCESSED_PAPERS", "DREAM_RUNS", "RUNS_LOG",
            "CORPUS_EPOCH_MANIFEST", "FAILED_PAPERS", "PROGRESS_JSON", "ANALYSIS_INDEX",
            "TRACES", "FIDELITY_REJECTIONS", "CONSTRAINT_LEDGER", "CONCEPTS", "CORPUS_GRAPH", "CORPUS_JSON",
            "CONNECTIONS_SNAPSHOTS", "GROUNDING_EXPOSURE_EVENTS", "GROUNDING_TELEMETRY",
            "SYNTHESIS_ARCHIVES", "SYNTHESIS_RUNS", "LIVE_JSON",
            "DATA_DIR", "PMA_VENV_PY",
        )}
        values["catalog_path"] = values["DATA_DIR"] / "catalog.yaml"
        return cls(
            root=values["ROOT"], brain_home=values["BRAIN_HOME"],
            brainstore_db=values["BRAINSTORE_DB"], archives=values["ARCHIVES"],
            dream_archives=values["DREAM_ARCHIVES"], inbox=values["INBOX"],
            reports=values["REPORTS"], audit=values["AUDIT"], receipts=values["RECEIPTS"],
            modules=values["MODULES"], auto_modules=values["AUTO_MODULES"],
            data_cache=values["DATA_CACHE"], holdout_dir=values["HOLDOUT_DIR"],
            llm_cache_dir=values["LLM_CACHE_DIR"], decisions_log=values["DECISIONS_LOG"],
            principles_log=values["PRINCIPLES_LOG"], principles_proposed=values["PRINCIPLES_PROPOSED"],
            proposals_log=values["PROPOSALS_LOG"], review_queue=values["REVIEW_QUEUE"],
            data_requests=values["DATA_REQUESTS"], processed_papers=values["PROCESSED_PAPERS"],
            dream_runs=values["DREAM_RUNS"], runs_log=values["RUNS_LOG"],
            corpus_epoch_manifest=values["CORPUS_EPOCH_MANIFEST"], failed_papers=values["FAILED_PAPERS"],
            progress_json=values["PROGRESS_JSON"], analysis_index=values["ANALYSIS_INDEX"],
            traces=values["TRACES"], fidelity_rejections=values["FIDELITY_REJECTIONS"],
            constraint_ledger=values["CONSTRAINT_LEDGER"],
            concepts=values["CONCEPTS"], corpus_graph=values["CORPUS_GRAPH"],
            corpus_json=values["CORPUS_JSON"], synthesis_archives=values["SYNTHESIS_ARCHIVES"],
            synthesis_runs=values["SYNTHESIS_RUNS"], live_json=values["LIVE_JSON"],
            data_dir=values["DATA_DIR"], catalog_path=values["catalog_path"],
            pma_venv_py=values["PMA_VENV_PY"],
            backtest_ledger=values["ROOT"] / "backtest_ledger.tsv",
            connections_json=values["CONNECTIONS_SNAPSHOTS"].parent / "connections.json",
            connections_snapshots=values["CONNECTIONS_SNAPSHOTS"],
            grounding_exposure_events=values["GROUNDING_EXPOSURE_EVENTS"],
            grounding_telemetry=values["GROUNDING_TELEMETRY"],
        )

    @classmethod
    def from_root(cls, root: Path | str, *, data_dir: Path | str | None = None) -> "StorePaths":
        """Build the standard path layout for an independently hosted root."""
        root = Path(root)
        archives = root / "archives"
        reports = root / "reports"
        modules = root / "modules"
        data_dir = Path(data_dir) if data_dir is not None else root / "data"
        return cls(
            root=root, brain_home=root / ".brain", brainstore_db=root / ".brainstore" / "atoms.db",
            archives=archives, dream_archives=archives / "dreams", inbox=root / "inbox",
            reports=reports, audit=reports / "audit", receipts=reports / "receipts",
            modules=modules, auto_modules=modules / "_auto", data_cache=root / ".data_cache",
            holdout_dir=root / ".holdout", llm_cache_dir=root / ".llm_cache",
            decisions_log=root / "decisions.jsonl", principles_log=root / "principles.jsonl",
            principles_proposed=reports / "principles_proposed.jsonl",
            proposals_log=reports / "principles_proposed.jsonl", review_queue=root / "review_queue.jsonl",
            data_requests=root / "data_requests.jsonl", processed_papers=root / "processed_papers.json",
            dream_runs=root / "dream_runs.jsonl", runs_log=root / "runs.jsonl",
            corpus_epoch_manifest=root / "corpus_epoch.json", failed_papers=root / "failed_papers.jsonl",
            progress_json=root / "dashboard" / "progress.json",
            analysis_index=reports / "analysis_index.jsonl", traces=reports / "traces.jsonl",
            fidelity_rejections=reports / "fidelity_rejections.jsonl", concepts=reports / "concepts.jsonl",
            constraint_ledger=reports / "constraint_ledger.jsonl",
            corpus_graph=reports / "corpus_graph.jsonl", corpus_json=root / "dashboard" / "corpus.json",
            synthesis_archives=archives / "syntheses", synthesis_runs=root / "synthesis_runs.jsonl",
            live_json=root / "dashboard" / "live.json", data_dir=data_dir,
            catalog_path=data_dir / "catalog.yaml", pma_venv_py=root / ".nonexistent",
            backtest_ledger=root / "backtest_ledger.tsv",
            connections_json=root / "dashboard" / "connections.json",
            connections_snapshots=root / "dashboard" / "connections_snapshots",
            grounding_exposure_events=archives / "grounding_exposures",
            grounding_telemetry=root / "dashboard" / "grounding_telemetry.json",
        )


@dataclass(frozen=True)
class RefereePolicy:
    """Thresholds and non-path runtime policy, kept separate from ``StorePaths``."""

    values: Mapping[str, Any]

    @classmethod
    def from_config(cls, config_module=config) -> "RefereePolicy":
        names = (
            "DSR_DECISION", "HOLDOUT_CONFIRM_PSR", "POWER", "DEFLATION_PRIOR",
            "BOOTSTRAP", "PERMUTATION", "REGIME_FRAGILITY", "FRAGILITY_GATE",
            "WALK_FORWARD", "CPCV", "ROBUSTNESS_GATES", "REGIME_ADHERENCE_MIN",
            "COST_SENSITIVITY_GATE", "AVAILABILITY_SCREEN", "LEAST_LIQUIDITY_ROBUSTNESS",
            "TAIL_RISK_GATE", "COST_PROVENANCE", "IMPLAUSIBILITY",
            "POST_SAMPLE", "CORPUS_MIN_SUPPORT", "CORPUS_HALF_LIFE_YEARS", "PRINCIPLE_MIN_KILLS",
            "REPLAY_TOLERANCE", "V4A_TOLERANCE", "FEE_CURVE", "VOL_TRADE_COST",
            "IMPACT_COEF_BPS_PER_1M", "CONFIRMATION_RESERVE",
            "FROZEN_PORTFOLIO_RESERVE", "SCOPE",
        )
        return cls(MappingProxyType({name: _freeze(getattr(config_module, name)) for name in names
                                     if hasattr(config_module, name)}))

    def get(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)

    def __getattr__(self, name: str) -> Any:
        # Upper-case compatibility reads keep policy call sites concise while the
        # actual storage remains one immutable, path-free mapping.
        if name in self.values:
            return self.values[name]
        raise AttributeError(name)


@dataclass
class ModuleRegistry:
    """Instance-owned strategy registry.

    The dictionaries are intentionally narrow mutable state: discovery is
    local to a ``RuntimeContext`` and never requires clearing the legacy global
    registry used by older pipeline callers.
    """

    modules: MutableMapping[str, object] = field(default_factory=dict)
    alias_owners: MutableMapping[str, str] = field(default_factory=dict)
    canonical_owners: MutableMapping[str, str] = field(default_factory=dict)
    canonical_modules: MutableMapping[str, object] = field(default_factory=dict)

    @property
    def registry(self) -> MutableMapping[str, object]:
        return self.modules

    def clear(self) -> None:
        self.modules.clear()
        self.alias_owners.clear()
        self.canonical_owners.clear()
        self.canonical_modules.clear()

    def known_classes(self, limit: int = 20) -> dict[str, str]:
        out: dict[str, str] = {}
        seen: set[int] = set()
        for module in self.modules.values():
            if id(module) in seen:
                continue
            seen.add(id(module))
            from .pipeline import sandbox

            if sandbox.requires_sandbox(module):
                continue
            strategy_class = getattr(module, "__strategy_class__", None)
            if strategy_class and strategy_class not in out:
                out[strategy_class] = getattr(module, "__description__", "") or strategy_class
            if len(out) >= limit:
                break
        return out

    def class_names(self, limit: int = 20) -> list[str]:
        """Return the legacy trusted-class result in the legacy sorted order."""
        return sorted(self.known_classes(limit).keys())


@dataclass(frozen=True)
class HoldoutAccess:
    """Per-run holdout authority, never mutable process-global state.

    ``from_environment`` exists only for compatibility with process launchers
    which configure the historical ``PENROSE_HOLDOUT_*`` variables before
    entering the pipeline. New in-process callers must derive and pass an
    explicit ``RuntimeContext`` instead of mutating ``os.environ``.
    """

    mode: str = "normal"
    lock_path: Path | None = None

    _ALLOWED_MODES = frozenset({"normal", "readonly"})

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str):
            raise ValueError(
                "holdout mode must be one of: normal, readonly"
            )
        mode = self.mode.strip().lower()
        if mode not in self._ALLOWED_MODES:
            raise ValueError(
                f"unknown holdout mode {self.mode!r}; allowed modes: normal, readonly"
            )
        object.__setattr__(self, "mode", mode)
        if self.lock_path is None:
            return
        try:
            raw_path = os.fspath(self.lock_path)
        except TypeError as exc:
            raise ValueError("holdout lock_path must be a filesystem path") from exc
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            raise ValueError("holdout lock_path must be a non-empty filesystem path")
        object.__setattr__(
            self,
            "lock_path",
            Path(os.path.abspath(Path(raw_path).expanduser())),
        )

    @classmethod
    def from_environment(cls) -> "HoldoutAccess":
        raw_lock = os.environ.get("PENROSE_HOLDOUT_LOCK", "").strip()
        raw_mode = os.environ.get("PENROSE_HOLDOUT_MODE", "").strip().lower()
        return cls(
            mode=raw_mode or "normal",
            lock_path=Path(raw_lock) if raw_lock else None,
        )


@dataclass(frozen=True)
class RuntimeContext:
    """Explicit paths, policy, services, and an instance-owned registry."""

    paths: StorePaths
    policy: RefereePolicy
    module_registry: ModuleRegistry = field(default_factory=ModuleRegistry)
    services: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    holdout: HoldoutAccess = field(default_factory=HoldoutAccess.from_environment)
    data_access: DataAccessAuthority = field(default_factory=DataAccessAuthority.development)

    @property
    def registry(self) -> ModuleRegistry:
        return self.module_registry

    @classmethod
    def from_config(cls, config_module=config) -> "RuntimeContext":
        return cls(
            StorePaths.from_config(config_module),
            RefereePolicy.from_config(config_module),
            holdout=HoldoutAccess.from_environment(),
            data_access=DataAccessAuthority.development(
                getattr(config_module, "CONFIRMATION_RESERVE", None)),
        )

    @classmethod
    def from_root(cls, root: Path | str, *, data_dir: Path | str | None = None,
                  policy: RefereePolicy | None = None) -> "RuntimeContext":
        return cls(StorePaths.from_root(root, data_dir=data_dir), policy or RefereePolicy.from_config(),
                   data_access=DataAccessAuthority.development())

    def with_holdout(
        self,
        *,
        mode: str | None = None,
        lock_path: Path | str | None = None,
        preserve_lock: bool = True,
    ) -> "RuntimeContext":
        """Return a run-local holdout policy without changing process state."""
        resolved_lock = self.holdout.lock_path if preserve_lock else None
        if lock_path is not None:
            resolved_lock = Path(lock_path)
        access = HoldoutAccess(
            mode=self.holdout.mode if mode is None else mode,
            lock_path=resolved_lock,
        )
        return replace(self, holdout=access)

    def with_data_access(self, authority: DataAccessAuthority) -> "RuntimeContext":
        """Return a copy scoped to one already-authorized data view.

        This does not mint or widen a capability.  Callers must supply the
        authority they already hold; confirmation is the only workflow that
        can obtain a confirmation authority in the first place.
        """
        if not isinstance(authority, DataAccessAuthority):
            raise TypeError("data access must be a DataAccessAuthority")
        return replace(self, data_access=authority)

    @contextmanager
    def scope(self) -> Iterator["RuntimeContext"]:
        """A reentrant, failure-safe scope which intentionally changes no globals."""
        yield self

    def __enter__(self) -> "RuntimeContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


@dataclass(frozen=True)
class StoreBundle:
    """Open handles associated with one runtime context."""

    context: RuntimeContext
    brainstore: Any = None

    @classmethod
    def open(cls, context: RuntimeContext | None = None) -> "StoreBundle":
        context = context or RuntimeContext.from_config()
        from .brainstore import BrainStore
        return cls(context=context, brainstore=BrainStore(db_path=context.paths.brainstore_db))

    def close(self) -> None:
        if self.brainstore is not None:
            close = getattr(self.brainstore, "close", None)
            if close is not None:
                close()


__all__ = [
    "StorePaths", "RefereePolicy", "ModuleRegistry", "HoldoutAccess",
    "RuntimeContext", "StoreBundle",
]
