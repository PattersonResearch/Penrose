"""P7 — backtest harness (S4 discipline) for penrose.

Uses the vendored statistics module for its INSTRUMENT-AGNOSTIC statistics
(deflated_sharpe, probabilistic_sharpe, sharpe) — the multiple-testing-aware DSR
is the whole point. penrose supplies the strategy P&L because the paper's
instrument is volatility, not a crypto perp, so harness.evaluate()'s crypto-panel
loader does not apply.

What this adds on top of the raw statistics, per S4:
  * 50/30/20 IS / OOS / holdout time split (mirrors harness IS_FRAC/OOS_FRAC)
  * 3-fold consistency check on IS+OOS (sign-stable per-fold Sharpe)
  * single-use locked holdout (penrose-local lockfile, like harness BURN)
  * capacity_usd via the harness linear-impact model
  * multiple-testing penalty: n_trials/sr_variance grow via a penrose ledger
"""
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, storage
from ..failures import ArtifactWriteFailure
from ..runtime import HoldoutAccess, RuntimeContext
from . import robustness as R
from .. import stats as H        # vendored DSR/Sharpe/capacity — penrose is self-contained

LEDGER = config.ROOT / "backtest_ledger.tsv"
HOLDOUT_LOCK = config.HOLDOUT_DIR / "burned"


def _ledger_path(context: RuntimeContext | None = None) -> Path:
    """Select the instance ledger when a runtime context is supplied.

    ``LEDGER`` remains the direct-caller compatibility seam used by calibration
    scripts. Reusable orchestration passes a context and never reads or mutates
    that process-global compatibility value.
    """
    return context.paths.backtest_ledger if context is not None else LEDGER
IS_FRAC, OOS_FRAC = 0.50, 0.30                 # holdout = final 0.20
DECLARED_GRID_SIZE_CAP = 10000
# No real pre-registered search declares more trials than this; a larger per-cohort denominator is a
# corrupt/poisoned ledger row and is clamped so it cannot annihilate every DSR (integrity defense).
_MAX_COHORT_DENOMINATOR = 1_000_000


@dataclass
class HoldoutBurnCapability:
    """A single burn basename anchored to an already-open trusted directory.

    Confirmation owns and closes ``parent_fd``. All semantic operations use
    ``*at`` syscalls, so replacing any pathname ancestor cannot redirect a burn.
    """

    parent_fd: int
    filename: str
    _claimed_identity: tuple[int, int] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if (not self.filename or self.filename in {".", ".."}
                or "/" in self.filename or "\x00" in self.filename):
            raise ValueError("holdout burn capability requires one safe basename")
        metadata = os.fstat(self.parent_fd)
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError("holdout burn capability parent must be a directory")

    @property
    def name(self) -> str:
        return self.filename

    def _metadata(self) -> os.stat_result | None:
        try:
            metadata = os.stat(self.filename, dir_fd=self.parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("holdout burn endpoint must be a regular file")
        return metadata

    def is_burned(self) -> bool:
        return self._metadata() is not None

    def claim(self, content: str) -> bool:
        try:
            fd = os.open(
                self.filename,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=self.parent_fd,
            )
        except FileExistsError:
            self._metadata()  # reject a symlink/special endpoint, otherwise already burned
            return False
        with os.fdopen(fd, "w") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            metadata = os.fstat(stream.fileno())
        self._claimed_identity = (metadata.st_dev, metadata.st_ino)
        os.fsync(self.parent_fd)
        return True

    def finalize(self, content: str) -> None:
        fd = os.open(
            self.filename,
            os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=self.parent_fd,
        )
        try:
            metadata = os.fstat(fd)
            if (not stat.S_ISREG(metadata.st_mode)
                    or self._claimed_identity != (metadata.st_dev, metadata.st_ino)):
                raise ValueError("holdout burn endpoint changed after exclusive claim")
            os.ftruncate(fd, 0)
            remaining = memoryview(content.encode("utf-8"))
            while remaining:
                written = os.write(fd, remaining)
                if written <= 0:
                    raise OSError("holdout burn write made no progress")
                remaining = remaining[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(self.parent_fd)

    def release(self) -> None:
        metadata = self._metadata()
        if metadata is None:
            return
        if self._claimed_identity != (metadata.st_dev, metadata.st_ino):
            raise ValueError("holdout burn endpoint changed before release")
        os.unlink(self.filename, dir_fd=self.parent_fd)
        os.fsync(self.parent_fd)
        self._claimed_identity = None


def declared_param_grid(spec) -> dict | None:
    """Return a normalized declared param grid, fail-open at None."""
    try:
        grid = spec.get("param_grid") if isinstance(spec, dict) else None
        if not isinstance(grid, dict) or not grid:
            return None
        out = {}
        for key in sorted(grid.keys(), key=lambda k: str(k)):
            values = grid[key]
            if not isinstance(values, (list, tuple, set)) or len(values) == 0:
                return None
            vals = list(values)
            if isinstance(values, set):
                vals = sorted(vals, key=lambda v: repr(v))
            out[str(key)] = vals
        return out or None
    except Exception:  # noqa: BLE001
        return None


def _holdout_dir() -> Path:
    return Path(getattr(config, "HOLDOUT_DIR", config.ROOT / ".holdout"))


def _base_holdout_lock(*, context: RuntimeContext | None = None) -> Path:
    holdout_dir = context.paths.holdout_dir if context is not None else _holdout_dir()
    return holdout_dir / "burned"


def _legacy_base_holdout_lock(*, context: RuntimeContext | None = None) -> Path:
    root = context.paths.root if context is not None else config.ROOT
    return root / ".holdout_burned"


def _claim_lock_filename(name: str) -> str:
    raw = str(name or "unknown-claim")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-._")[:80] or "claim"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{slug}.{digest}.lock"


def _holdout_access(context: RuntimeContext | None) -> HoldoutAccess:
    # Direct P7 callers retain the historical environment contract. Production
    # run_source always supplies an explicit snapshot, so one in-process run can
    # never inherit another run's holdout authority.
    return context.holdout if context is not None else HoldoutAccess.from_environment()


def _claim_holdout_lock(name: str, *, context: RuntimeContext | None = None) -> Path:
    """Return the atomic holdout lock for this claim identity."""
    access = _holdout_access(context)
    if access.lock_path is not None:
        return access.lock_path
    holdout_dir = context.paths.holdout_dir if context is not None else _holdout_dir()
    return holdout_dir / "locks" / _claim_lock_filename(name)


def _legacy_claim_holdout_lock(
    name: str, *, context: RuntimeContext | None = None,
) -> Path:
    root = context.paths.root if context is not None else config.ROOT
    return root / f".holdout_burned.{_claim_lock_filename(name)}"


def _holdout_burned_lock(
    name: str, *, context: RuntimeContext | None = None,
) -> Path | None:
    """Return the burn lock that makes this identity unavailable, if any.

    New state is authoritative, but legacy root locks still count as burned so
    relocation can never silently re-open an already-consulted holdout.
    """
    access = _holdout_access(context)
    if access.lock_path is not None:
        lock = access.lock_path
        return lock if lock.exists() else None
    for lock in (
        _claim_holdout_lock(name, context=context),
        _base_holdout_lock(context=context),
        _legacy_claim_holdout_lock(name, context=context),
        _legacy_base_holdout_lock(context=context),
    ):
        if lock.exists():
            return lock
    return None


def declared_grid_size(spec) -> int:
    """Return the number of configs spanned by spec.param_grid, fail-open at one."""
    try:
        grid = declared_param_grid(spec)
        if not grid:
            return 1
        total = 1
        for values in grid.values():
            total *= len(values)
            if total >= DECLARED_GRID_SIZE_CAP:
                return DECLARED_GRID_SIZE_CAP
        return max(1, int(total))
    except Exception:  # noqa: BLE001
        return 1


def _trial_stats(family: str | None = None, strategy: str | None = None,
                 registered_trials: int | None = None, *,
                 generation_source: str = "paper",
                 search_cohort_id: str | None = None,
                 preregistered_single_cohort: bool = False,
                 declared_grid_size: int = 1,
                 context: RuntimeContext | None = None) -> tuple[int, float]:
    """n_trials + cross-trial Sharpe variance for DSR deflation.

    C1: trials are scoped to the FAMILY (strategy_class + data_domain), so testing 500 crypto
    ideas doesn't make an unrelated weather strategy unbeatable. A trial is a DISTINCT strategy,
    not a run (dedup), and the CURRENT strategy is counted exactly once (B-016: no +1 double
    count on a re-run)."""
    prior = getattr(config, "DEFLATION_PRIOR", {})
    if generation_source == "provided_series_statistic" and preregistered_single_cohort:
        floor = 1
        declared_floor = 1
    else:
        floor = int(prior.get(
            "generated_min_trials" if generation_source == "generated" else "external_min_trials",
            1,
        ))
        try:
            declared_floor = min(DECLARED_GRID_SIZE_CAP, max(1, int(declared_grid_size or 1)))
        except Exception:  # noqa: BLE001
            declared_floor = 1
    sr_var_prior = float(prior.get("sr_var_prior", 0.0))
    min_scored = int(prior.get("min_scored_for_empirical_var", 0))

    def _with_prior(n_raw: int, var_raw: float, n_scored: int) -> tuple[int, float]:
        n = max(1, n_raw, floor)
        # Cheap half only: charge declared parameter-search width; do not re-run grid configs here.
        n = max(n, declared_floor)
        var = float(var_raw)
        if min_scored > 0 and n_scored < min_scored:
            var = max(var, sr_var_prior)
        elif min_scored > 0 and sr_var_prior > 0:
            var = ((n_scored * var) + (min_scored * sr_var_prior)) / (n_scored + min_scored)
        return n, var

    # The caller's disclosed search size remains authoritative even when the
    # observational ledger is absent or unreadable. Normalize it before either
    # fail-soft return so storage availability cannot reduce DSR deflation.
    registered = int(registered_trials or 0)
    ledger = _ledger_path(context)
    if not ledger.exists():
        return _with_prior(max(1, registered), 0.0, 0)
    try:
        # Tolerate a ragged ledger (schema drift from the C1 `family` column, or a half-written
        # row): a corrupt trial ledger must NEVER raise into a real backtest. Skip bad lines and
        # fall back to "current strategy only" if the file is unreadable.
        df = pd.read_csv(ledger, sep="\t", engine="python", on_bad_lines="skip")
    except Exception:  # noqa: BLE001
        return _with_prior(max(1, registered), 0.0, 0)
    if family is not None and "family" in df.columns:
        df = df[df["family"].astype(str) == family]      # deflate within the family only
    if "strategy" in df.columns:
        df = df.drop_duplicates(subset="strategy", keep="last")
    strategies = set(df["strategy"].astype(str)) if "strategy" in df.columns else set()
    if strategy:
        strategies.add(strategy)                          # current strategy counted once (B-016)
    # Registered generator searches may contain candidates that never reached P7 (duplicate,
    # conceptual-only, needs-data, failed auto-impl). They still belong to the search and must
    # count in the DSR denominator. Each cohort stores its declared denominator on every row;
    # sum one max value per cohort, then compare with the concrete distinct-strategy count.
    if {"search_cohort_id", "search_denominator"}.issubset(df.columns):
        cohorts = df.dropna(subset=["search_cohort_id"]).copy()
        if len(cohorts):
            cohorts["search_cohort_id"] = cohorts["search_cohort_id"].astype(str)
            cohorts["search_denominator"] = pd.to_numeric(
                cohorts["search_denominator"], errors="coerce").fillna(0)
            # Defensive sanity cap: a single cohort claiming an absurd trial count (a poisoned/corrupt
            # ledger row, e.g. 1e12) must not silently annihilate every DSR. No real pre-registered search
            # declares more than this many trials; clamp per-cohort so contamination can't inflate deflation
            # (defense-in-depth beyond the family filter above, which only protects when `family` is passed).
            cohorts["search_denominator"] = cohorts["search_denominator"].clip(upper=_MAX_COHORT_DENOMINATOR)
            registered = max(
                registered,
                int(cohorts.groupby("search_cohort_id")["search_denominator"].max().sum()),
            )
    n = max(1, len(strategies), registered)
    scored = df
    if search_cohort_id and "search_cohort_id" in scored.columns:
        # PEN-06: same-run cohort members must see the same empirical variance. Use only prior
        # cohorts/outside rows; the current cohort's scoring order cannot move DSR.
        scored = scored[scored["search_cohort_id"].astype(str) != str(search_cohort_id)]
    sr = pd.to_numeric(scored.get("per_trade_sharpe", pd.Series(dtype=float)), errors="coerce").dropna()
    var = float(sr.var(ddof=1)) if len(sr) > 1 else 0.0
    return _with_prior(n, var, len(sr))


_LEDGER_COLS = [
    "strategy", "family", "generation_source", "search_cohort_id", "search_denominator",
    "per_trade_sharpe", "dsr", "n",
]

# These sources are pre-registered by the external/run path before P7. If the
# run aborts before a row is scored, its registration is not an observed trial
# and must be removed. Discovery/generator and confirmation cohorts are
# intentionally absent: their blocker candidates remain part of the search
# denominator even when they never reach a scored backtest.
_CLEANUP_ELIGIBLE_GENERATION_SOURCES = frozenset({
    "paper",
    "provided_series_statistic",
    "predictive_regression",
    "factor_spanning",
    "relative_sharpe",
    "cross_sectional_sort",
    "event_study",
    "forecast_skill",
    "formulaic_signal",
    "cross_sectional_alpha",
})


def _canonicalize_ledger(*, context: RuntimeContext | None = None) -> pd.DataFrame:
    """Read + migrate the small append ledger to the current schema."""
    ledger = _ledger_path(context)
    if not ledger.exists():
        return pd.DataFrame(columns=_LEDGER_COLS)
    old = pd.read_csv(ledger, sep="\t", engine="python", on_bad_lines="skip")
    for col in _LEDGER_COLS:
        if col not in old.columns:
            old[col] = ""
    return old.reindex(columns=_LEDGER_COLS)


@contextmanager
def _ledger_guard(*, context: RuntimeContext | None = None):
    with storage.artifact_lock(_ledger_path(context)):
        yield


def _write_ledger(df: pd.DataFrame, *, context: RuntimeContext | None = None) -> None:
    """Atomically replace the ledger while preserving its legacy TSV bytes.

    ``atomic_replace`` intentionally tightens the resulting file mode to 0600.
    If directory fsync fails after rename, the raw OS error remains the public
    failure but commit state is uncertain: the new complete ledger is live.
    """
    ledger = _ledger_path(context)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    stream = StringIO(newline="")
    df.reindex(columns=_LEDGER_COLS).to_csv(stream, sep="\t", index=False)
    try:
        storage.atomic_replace(ledger, stream.getvalue().encode("utf-8"))
    except ArtifactWriteFailure as exc:
        # Preserve the legacy caller-visible serialization/filesystem boundary.
        # In particular, post-rename durability failures still expose their raw
        # cause even though the replacement bytes may already be authoritative.
        if isinstance(exc.cause, (OSError, TypeError, ValueError)):
            raise exc.cause from None
        raise


def register_trials(rows: list[dict], *, context: RuntimeContext | None = None) -> None:
    """Pre-register every candidate in a disclosed search BEFORE any candidate is tested.

    This is the generator-firehose defense: duplicates, blockers, and candidates that fail before
    P7 still inflate the denominator. Re-registering the same strategy is idempotent.
    """
    if not rows:
        return
    with _ledger_guard(context=context):
        try:
            old = _canonicalize_ledger(context=context)
        except Exception:  # noqa: BLE001
            old = pd.DataFrame(columns=_LEDGER_COLS)
        incoming = pd.DataFrame(rows).reindex(columns=_LEDGER_COLS)
        if not old.empty and not incoming.empty:
            old_last = old.drop_duplicates(subset=["strategy"], keep="last").set_index("strategy")
            kept = []
            for row in incoming.to_dict("records"):
                strategy = row.get("strategy")
                if strategy in old_last.index:
                    existing = old_last.loc[strategy].to_dict()
                    if all(str(existing.get(col, "")) == str(row.get(col, "")) for col in _LEDGER_COLS):
                        kept.append(row)
                        continue
                    scored = not pd.isna(pd.to_numeric(existing.get("per_trade_sharpe"), errors="coerce"))
                    if scored:
                        print(
                            f"penrose: warning: registration for scored strategy '{strategy}' ignored",
                            file=sys.stderr,
                        )
                        continue
                    old_den = pd.to_numeric(existing.get("search_denominator"), errors="coerce")
                    new_den = pd.to_numeric(row.get("search_denominator"), errors="coerce")
                    old_den = 0 if pd.isna(old_den) else int(old_den)
                    new_den = 0 if pd.isna(new_den) else int(new_den)
                    row["search_denominator"] = max(old_den, new_den)
                kept.append(row)
            incoming = pd.DataFrame(kept).reindex(columns=_LEDGER_COLS)
        merged = pd.concat([old, incoming], ignore_index=True)
        merged = merged.drop_duplicates(subset=["strategy"], keep="last")
        _write_ledger(merged, context=context)


def cleanup_unscored_paper_cohorts(
    cohort_ids: set[str], *, strategy_ids: set[str] | None = None,
    context: RuntimeContext | None = None,
) -> int:
    """Remove external-run cohort registrations that never became scored trials.

    Dream/generator and confirmation cohorts intentionally count blocker candidates. This cleanup
    is only for external/run sources pre-registered to make same-run scoring order-independent;
    they must not leave unscored phantoms that over-deflate later claims in the same family.
    """
    cohort_ids = {str(c or "") for c in cohort_ids if str(c or "")}
    if not cohort_ids:
        return 0
    eligible_strategy_ids = (
        {str(value or "") for value in strategy_ids if str(value or "")}
        if strategy_ids is not None
        else None
    )
    if strategy_ids is not None and not eligible_strategy_ids:
        return 0
    with _ledger_guard(context=context):
        old = _canonicalize_ledger(context=context)
        if old.empty:
            return 0
        cohort = old["search_cohort_id"].astype(str).isin(cohort_ids)
        if eligible_strategy_ids is None:
            # Preserve the legacy direct-call contract. Only the run orchestrator,
            # which has authoritative Claim provenance, may widen cleanup beyond
            # literal paper rows.
            external_run = old["generation_source"].astype(str) == "paper"
        else:
            external_run = (
                old["strategy"].astype(str).isin(eligible_strategy_ids)
                & old["generation_source"].astype(str).isin(
                    _CLEANUP_ELIGIBLE_GENERATION_SOURCES
                )
            )
        unscored = pd.to_numeric(old["per_trade_sharpe"], errors="coerce").isna()
        remove = cohort & external_run & unscored
        removed = int(remove.sum())
        if removed:
            _write_ledger(old.loc[~remove].copy(), context=context)
        return removed


def _append_ledger(name: str, stats: dict, family: str | None = None, *,
                   generation_source: str = "paper",
                   search_cohort_id: str | None = None,
                   search_denominator: int | None = None,
                   context: RuntimeContext | None = None) -> None:
    row = {
        "strategy": name, "family": family or "",
        "generation_source": generation_source,
        "search_cohort_id": search_cohort_id or "",
        "search_denominator": search_denominator or "",
        "per_trade_sharpe": stats.get("per_trade_sharpe"),
        "dsr": stats.get("dsr"), "n": stats.get("n"),
    }
    # Always read/migrate/rewrite the small ledger under one lock. Appending beneath a legacy
    # header can create a ragged TSV, and concurrent whole-file updates can lose cohorts.
    with _ledger_guard(context=context):
        try:
            old = _canonicalize_ledger(context=context)
        except Exception:  # noqa: BLE001 — a corrupt ledger must not block logging; start fresh
            old = pd.DataFrame(columns=_LEDGER_COLS)
        merged = pd.concat(
            [old, pd.DataFrame([row]).reindex(columns=_LEDGER_COLS)], ignore_index=True)
        merged = merged.drop_duplicates(subset=["strategy"], keep="last")
        _write_ledger(merged, context=context)


def _three_fold(net: np.ndarray) -> dict:
    """Sign-stable Sharpe across 3 contiguous folds (overfit smell test)."""
    if len(net) < 30:
        return {"folds": [], "consistent": False, "note": "too few trades for 3-fold",
                "fold_n": [], "fold_t": [], "min_fold_t": None}
    folds = np.array_split(net, 3)
    sh = []
    fold_t = []
    for f in folds:
        if len(f) >= 5 and f.std(ddof=1) > 0:
            t = round(float(f.mean() / (f.std(ddof=1) / math.sqrt(len(f)))), 3)
            sh.append(t)
            fold_t.append(t)
        else:
            sh.append(None)
            fold_t.append(None)
    valid = [s for s in sh if s is not None]
    valid_t = [t for t in fold_t if t is not None]
    consistent = len(valid) == 3 and all(s > 0 for s in valid)
    return {"folds": sh, "consistent": consistent,
            "fold_n": [len(f) for f in folds],
            "fold_t": fold_t,
            "min_fold_t": min(valid_t) if valid_t else None}


def _turnover_from_position(pos: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(pos, pd.DataFrame):
        p = pos.fillna(0.0).astype(float)
        return p.diff().abs().fillna(p.abs()).sum(axis=1)
    p = pd.Series(pos).fillna(0.0).astype(float)
    return p.diff().abs().fillna(p.abs())


def _align_to_index(series: pd.Series | pd.DataFrame, index: pd.Index) -> pd.Series | pd.DataFrame:
    """Align a contract series while preserving duplicate timestamps when already aligned."""
    if isinstance(series, (pd.Series, pd.DataFrame)) and series.index.equals(index):
        return series
    return series.reindex(index)


def _execution_value(context: dict, *names: str):
    for name in names:
        if name in context:
            return context[name]
    return None


def _numeric_execution_series(value, index: pd.Index) -> pd.Series | None:
    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        value = value.sum(axis=1, min_count=1)
    if isinstance(value, pd.Series):
        aligned = _align_to_index(value, index)
    elif np.isscalar(value):
        aligned = pd.Series(float(value), index=index)
    else:
        try:
            aligned = pd.Series(value, index=index)
        except (TypeError, ValueError):
            return None
    return pd.to_numeric(aligned, errors="coerce").astype(float)


def _structural_availability_reasons(context: dict) -> list[str]:
    reasons: set[str] = set()
    flag_aliases = {
        "near_close": "near_close_entry",
        "near_close_entry": "near_close_entry",
        "settlement_window": "settlement_window_entry",
        "settlement_window_entry": "settlement_window_entry",
        "passive_limit": "passive_limit_fill",
        "passive_limit_fill": "passive_limit_fill",
        "sparse_trading": "sparse_trading_interval",
        "sparse_trading_interval": "sparse_trading_interval",
        "binary": "binary_prediction_market",
        "binary_prediction_market": "binary_prediction_market",
        "prediction_market": "binary_prediction_market",
    }
    for key, reason in flag_aliases.items():
        if context.get(key) is True:
            reasons.add(reason)

    timing = re.sub(
        r"[\s-]+", "_",
        str(_execution_value(context, "entry_timing", "timing") or "").strip().lower(),
    )
    if timing in {"near_close", "final_hour"}:
        reasons.add("near_close_entry")
    if timing in {"settlement", "settlement_window", "pre_settlement", "pre_resolution"}:
        reasons.add("settlement_window_entry")
    order_type = re.sub(
        r"[\s-]+", "_",
        str(_execution_value(context, "order_type", "fill_type") or "").strip().lower(),
    )
    if order_type in {"passive", "passive_limit", "limit"}:
        reasons.add("passive_limit_fill")
    instrument = str(
        _execution_value(context, "instrument_type", "instrument", "venue_type") or ""
    ).strip().lower()
    if any(token in instrument for token in ("binary", "prediction_market", "prediction market")):
        reasons.add("binary_prediction_market")
    return sorted(reasons)


def _availability_screen(index: pd.Index, execution_context: dict | None) -> dict:
    """Return a fill-existence proxy without changing returns or statistical metrics."""
    cfg = getattr(config, "AVAILABILITY_SCREEN", {}) or {}
    multiple = float(cfg.get("min_volume_multiple", 2.0))
    context = dict(execution_context or {})
    reasons = _structural_availability_reasons(context)
    if not cfg.get("enabled", True):
        return {
            "status": "disabled", "availability_unverified": False,
            "hazard": None, "reasons": [], "min_volume_multiple": multiple,
        }

    tape = _numeric_execution_series(
        _execution_value(
            context, "tape_volume", "trade_tape_volume", "entry_window_volume", "volume",
        ),
        index,
    )
    intended = _numeric_execution_series(
        _execution_value(
            context, "intended_size", "intended_quantity", "requested_quantity", "order_size",
        ),
        index,
    )
    crossable = _numeric_execution_series(
        _execution_value(context, "crossable_size", "crossable_volume", "crossable_quantity"),
        index,
    )
    evaluated = 0
    insufficient = 0
    zero_volume = 0
    empty_crossable = 0
    if tape is None:
        reasons.append("trade_tape_unavailable")
    elif intended is None:
        reasons.append("intended_size_unavailable")
    else:
        valid = tape.notna() & intended.notna() & (intended > 0.0)
        evaluated = int(valid.sum())
        if evaluated == 0:
            reasons.append("entry_volume_unavailable")
        else:
            zero_volume = int((valid & (tape <= 0.0)).sum())
            insufficient = int((valid & (tape < multiple * intended)).sum())
            if zero_volume:
                reasons.append("zero_volume_interval")
            if insufficient:
                reasons.append("insufficient_entry_volume")
    if crossable is not None:
        known_crossable = crossable
        if intended is not None:
            known_crossable = known_crossable[intended.notna() & (intended > 0.0)]
        known_crossable = known_crossable.dropna()
        empty_crossable = int((known_crossable <= 0.0).sum())
        if empty_crossable:
            reasons.append("empty_crossable_side")

    reasons = sorted(set(reasons))
    hazard = bool(reasons)
    return {
        "status": "unverified" if hazard else "proxy_passed",
        "availability_unverified": hazard,
        "hazard": "availability_unverified" if hazard else None,
        "reasons": reasons,
        "min_volume_multiple": multiple,
        "n_entry_windows": int(len(index)),
        "n_evaluated": evaluated,
        "n_insufficient_volume": insufficient,
        "n_zero_volume": zero_volume,
        "n_empty_crossable": empty_crossable,
    }


def _least_liquid_robustness(
    net: pd.Series,
    liquidity,
    bars_per_year: float,
    n_trials: int,
    sr_var: float,
) -> dict:
    """Remove the frozen bottom-liquidity bucket and require the OOS edge to survive."""
    cfg = getattr(config, "LEAST_LIQUIDITY_ROBUSTNESS", {}) or {}
    fraction = float(cfg.get("bottom_fraction", 0.10))
    minimum = int(cfg.get("min_oos_observations", 20))
    if not cfg.get("enabled", True):
        return {"status": "disabled", "passed": None, "bottom_fraction": fraction}
    liq = _numeric_execution_series(liquidity, net.index)
    if liq is None:
        return {
            "status": "not_evaluated", "passed": None, "bottom_fraction": fraction,
            "reason": "liquidity_series_unavailable",
        }
    i = int(len(net) * IS_FRAC)
    o = int(len(net) * (IS_FRAC + OOS_FRAC))
    frame = pd.DataFrame({"net": net.iloc[i:o], "liquidity": liq.iloc[i:o]})
    if frame["liquidity"].isna().any():
        return {
            "status": "not_evaluated", "passed": None, "bottom_fraction": fraction,
            "reason": "liquidity_series_incomplete", "n_oos": int(len(frame)),
        }
    frame = frame.dropna(subset=["net"])
    if len(frame) < minimum:
        return {
            "status": "not_evaluated", "passed": None, "bottom_fraction": fraction,
            "reason": "insufficient_oos_observations", "n_oos": int(len(frame)),
        }
    n_remove = max(1, int(math.ceil(len(frame) * fraction)))
    ordered = frame.assign(_order=np.arange(len(frame))).sort_values(
        ["liquidity", "_order"], kind="mergesort",
    )
    stressed = ordered.iloc[n_remove:]["net"].to_numpy(dtype=float)
    if len(stressed) < minimum or not len(stressed):
        return {
            "status": "not_evaluated", "passed": None, "bottom_fraction": fraction,
            "reason": "insufficient_after_bucket_removal", "n_oos": int(len(frame)),
            "n_removed": n_remove,
        }
    mean_edge = float(stressed.mean())
    dsr = H.deflated_sharpe(stressed, n_trials, sr_var)
    boot_cfg = dict(config.BOOTSTRAP)
    boot_cfg["n_boot"] = min(int(boot_cfg.get("n_boot", 2000)), 200)
    boot = R.block_bootstrap(stressed, bars_per_year, **boot_cfg)
    passed = bool(
        mean_edge > 0.0
        and dsr >= config.DSR_DECISION["kill_below_psr"]
        and boot.get("edge_ci_includes_zero") is False
    )
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "bottom_fraction": fraction,
        "n_oos": int(len(frame)),
        "n_removed": n_remove,
        "remaining_mean_edge": round(mean_edge, 8),
        "remaining_dsr": round(float(dsr), 4),
        "remaining_edge_ci": boot.get("edge_ci"),
    }


def _cost_sensitivity(net: pd.Series, positions: pd.Series, bars_per_year: float,
                      configured_cost_frac: float | None, n_trials: int, sr_var: float,
                      *, payoff: pd.Series | None = None,
                      position_signed: pd.Series | None = None,
                      execution_context: dict | None = None,
                      capacity_usd: float | None = None) -> dict:
    """Find the first higher round-trip cost where the OOS edge would fail.

    This is advisory unless config.COST_SENSITIVITY_GATE is explicitly enabled. It never mutates
    the supplied net series and uses a coarse deterministic grid with no new randomness.
    """
    cfg = float(configured_cost_frac or 0.0)
    gate_cfg = getattr(config, "COST_SENSITIVITY_GATE", {}) or {}
    model_error_inflation = float(gate_cfg.get("model_error_inflation", 1.25))
    context = dict(execution_context or {})
    components = _execution_value(context, "modeled_cost_components", "cost_components")
    modeled_all_in = cfg
    if isinstance(components, dict) and {"fees", "spread", "impact"} <= set(components):
        try:
            component_values = [float(value) for value in components.values()]
            if component_values and all(
                math.isfinite(value) and value >= 0.0 for value in component_values
            ):
                modeled_all_in = max(cfg, float(sum(component_values)))
        except (TypeError, ValueError):
            modeled_all_in = cfg
    cost_upper = modeled_all_in * model_error_inflation
    requested_size = _execution_value(
        context, "requested_size_usd", "assumed_size_usd", "requested_capital_usd",
    )
    try:
        requested_size = float(requested_size) if requested_size is not None else None
    except (TypeError, ValueError):
        requested_size = None
    capacity_pass = (
        None if requested_size is None or capacity_usd is None
        else bool(requested_size < float(capacity_usd))
    )
    if len(net) < config.DSR_DECISION["min_oos_bars"]:
        return {"breakeven_cost_frac": None, "configured_cost_frac": cfg, "margin": None,
                "modeled_all_in_cost_frac": modeled_all_in,
                "model_error_inflation": model_error_inflation,
                "cost_upper_bound_frac": cost_upper,
                "requested_size_usd": requested_size, "capacity_floor_usd": capacity_usd,
                "capacity_pass": capacity_pass,
                "max_tested_cost_frac": cfg, "note": "insufficient trades for cost sensitivity"}
    try:
        base_idx = net.index
        if payoff is not None and position_signed is not None:
            pay = _align_to_index(payoff, base_idx).astype(float)
            signed = _align_to_index(position_signed, base_idx).fillna(0.0).astype(float)
            turn = _turnover_from_position(signed)

            def at_cost(c: float) -> pd.Series:
                return signed * pay - turn * c
        else:
            pos = _align_to_index(positions, base_idx).fillna(0.0).astype(float)
            turn = _turnover_from_position(pos)

            def at_cost(c: float) -> pd.Series:
                return net - turn * max(0.0, c - cfg)

        step = cfg if cfg > 0 else 0.0005
        max_cost = max(step * 10, cfg)
        grid = [round(step * i, 10) for i in range(int(round(max_cost / step)) + 1)]
        if cfg not in grid:
            grid.append(cfg)
        grid = sorted(c for c in grid if c >= cfg - 1e-12)
        i = int(len(net) * IS_FRAC)
        o = int(len(net) * (IS_FRAC + OOS_FRAC))
        breakeven = None
        for c in grid:
            trial = at_cost(c).dropna()
            oos = trial.iloc[i:o].values
            if len(oos) < 20:
                continue
            dsr = H.deflated_sharpe(oos, n_trials, sr_var)
            if dsr < config.DSR_DECISION["kill_below_psr"]:
                breakeven = float(c)
                break
            boot_cfg = dict(config.BOOTSTRAP)
            boot_cfg["n_boot"] = min(int(boot_cfg.get("n_boot", 2000)), 200)
            boot = R.block_bootstrap(oos, bars_per_year, **boot_cfg) if len(oos) >= 10 else {}
            if boot.get("edge_ci_includes_zero"):
                breakeven = float(c)
                break
        gross = (
            at_cost(0.0)
            if payoff is not None and position_signed is not None
            else net + turn * cfg
        )
        gross_oos = gross.iloc[i:o].dropna().to_numpy(dtype=float)
        turn_oos = turn.iloc[i:o].dropna().to_numpy(dtype=float)
        gross_lower = None
        gross_breakeven_lower = None
        if len(gross_oos) >= 10 and len(turn_oos) and float(np.mean(turn_oos)) > 0.0:
            lower_cfg = dict(config.BOOTSTRAP)
            lower_cfg["n_boot"] = min(int(lower_cfg.get("n_boot", 2000)), 200)
            gross_boot = R.block_bootstrap(gross_oos, bars_per_year, **lower_cfg)
            edge_ci = gross_boot.get("edge_ci") or []
            if edge_ci:
                gross_lower = float(edge_ci[0])
                gross_breakeven_lower = max(0.0, gross_lower / float(np.mean(turn_oos)))
        conservative_breakeven = gross_breakeven_lower
        if breakeven is not None:
            conservative_breakeven = (
                float(breakeven) if conservative_breakeven is None
                else min(float(breakeven), conservative_breakeven)
            )
        margin = (
            conservative_breakeven / cost_upper
            if conservative_breakeven is not None and cost_upper > 0.0 else None
        )
        stressed = at_cost(cost_upper).iloc[i:o].dropna()
        net_at_upper = float(stressed.mean()) if len(stressed) else None
        return {"breakeven_cost_frac": breakeven, "configured_cost_frac": cfg,
                "margin": round(float(margin), 4) if margin is not None else None,
                "gross_edge_lower_per_opportunity": gross_lower,
                "gross_breakeven_cost_lower_frac": (
                    round(float(conservative_breakeven), 10)
                    if conservative_breakeven is not None else None
                ),
                "modeled_all_in_cost_frac": round(float(modeled_all_in), 10),
                "model_error_inflation": model_error_inflation,
                "cost_upper_bound_frac": round(float(cost_upper), 10),
                "net_edge_at_cost_upper_per_opportunity": (
                    round(net_at_upper, 10) if net_at_upper is not None else None
                ),
                "net_positive_at_cost_upper": (
                    bool(net_at_upper > 0.0) if net_at_upper is not None else None
                ),
                "requested_size_usd": requested_size,
                "capacity_floor_usd": capacity_usd,
                "capacity_pass": capacity_pass,
                "max_tested_cost_frac": float(max(grid))}
    except Exception as e:  # noqa: BLE001
        return {"breakeven_cost_frac": None, "configured_cost_frac": cfg, "margin": None,
                "modeled_all_in_cost_frac": modeled_all_in,
                "model_error_inflation": model_error_inflation,
                "cost_upper_bound_frac": cost_upper,
                "requested_size_usd": requested_size, "capacity_floor_usd": capacity_usd,
                "capacity_pass": capacity_pass,
                "max_tested_cost_frac": cfg, "note": f"cost sensitivity unavailable: {e}"}


def run_backtest(name: str, net_per_trade: pd.Series, positions: pd.Series,
                 bars_per_year: float, log: bool = True, *,
                 payoff: pd.Series | None = None,
                 position_signed: pd.Series | None = None,
                 cost_frac: float | None = None,
                 wf_frame: pd.DataFrame | None = None,
                 family: str | None = None,
                 generation_source: str = "paper",
                 search_cohort_id: str | None = None,
                 search_denominator: int | None = None,
                 preregistered_single_cohort: bool = False,
                 declared_grid_size: int = 1,
                 regime_schemes: dict | None = None,
                 declared_regime: dict | None = None,
                 frozen_trial_stats: dict | None = None,
                 trial_stats_capture: dict | None = None,
                 execution_context: dict | None = None,
                 context: RuntimeContext | None = None) -> dict:
    """Score a strategy's per-trade net returns under full S4 discipline, plus the
    empirical robustness layer (bootstrap CI, permutation, walk-forward, capacity CI).

    net_per_trade   : per-trade net return (fraction of vega notional), time-indexed
    positions       : per-trade position SIZE (turnover/capacity)
    payoff          : per-trade raw payoff per unit (e.g. realized_vol - implied_vol)
    position_signed : per-trade SIGNED position (the directional bet) for permutation
    cost_frac       : round-trip cost fraction (needed to reconstruct net in permutation)
    wf_frame        : DataFrame[signal, fut_rv, iv] for walk-forward re-fit
    regime_schemes  : dict[name -> date->label pd.Series] of PRE-REGISTERED, point-in-time
                      MARKET-regime labels (vol/trend from penrose.regime). Passed to the
                      kill-lens so it also catches edges concentrated in one vol/trend regime.
    declared_regime : optional pre-registered claim scope, e.g.
                      {"scheme": "vol_regime", "label": "high_vol"}.
    execution_context: optional frozen execution proxy inputs (modeled cost components,
                       intended/requested size, entry-window tape volume, crossable size,
                       structural fill flags, and a liquidity series). These inputs can
                       only add hazards or lower a verdict; they never alter ``net``.

    These optional inputs are keyword-only: existing callers are unaffected; permutation,
    walk-forward, and the market-regime lens simply activate when the module supplies them.
    """
    net = net_per_trade.dropna()
    n = len(net)
    try:
        declared_grid_n = min(DECLARED_GRID_SIZE_CAP, max(1, int(declared_grid_size or 1)))
    except Exception:  # noqa: BLE001
        declared_grid_n = 1
    if n < config.DSR_DECISION["min_oos_bars"]:        # need enough total trades to carve an OOS (A-005)
        if trial_stats_capture is not None:
            trial_stats_capture.update({
                "n_trials_before_regime": 1,
                "sr_variance": 0.0,
                "not_consulted": "insufficient_trades",
            })
        return {"n": n, "note": "insufficient_trades", "dsr": 0.0,
                "declared_grid_size": declared_grid_n, "tail": R.tail_metrics(net)}

    # time split FIRST — the final 0.20 is the LOCKED, single-use HOLDOUT. It must NEVER
    # reach a kill gate (3-fold, regime); only final_holdout_eval may read net[o:]. (A-002)
    i = int(n * IS_FRAC)
    o = int(n * (IS_FRAC + OOS_FRAC))
    oos = net.iloc[i:o].values
    seen = net.iloc[:o]               # IS+OOS only — the only window any gate may see
    full = net.values                 # descriptive metrics ONLY (full_sharpe/total_net), never a gate

    if frozen_trial_stats is not None:
        n_trials = int(frozen_trial_stats["n_trials_before_regime"])
        sr_var = float(frozen_trial_stats["sr_variance"])
        if n_trials < 1 or not math.isfinite(sr_var) or sr_var < 0:
            raise ValueError("frozen trial statistics are invalid")
    else:
        n_trials, sr_var = _trial_stats(
            family, name, registered_trials=search_denominator,
            generation_source=generation_source,
            search_cohort_id=search_cohort_id,
            preregistered_single_cohort=preregistered_single_cohort,
            declared_grid_size=declared_grid_n,
            context=context)  # current + registered search
    if trial_stats_capture is not None:
        trial_stats_capture.update({
            "n_trials_before_regime": int(n_trials),
            "sr_variance": float(sr_var),
        })
    # Regime kill-lens (Punisher) on the NON-HOLDOUT window. Calendar buckets always; the
    # pre-registered point-in-time vol/trend labels (extra_schemes) join when supplied so the
    # lens also catches edges concentrated in one MARKET regime. Each populated partition is an
    # extra "look", so it inflates the DSR trial count before deflation (incl. the vol/trend buckets).
    # A provided-series statistic earns the regime-partition break only when the source explicitly
    # declares a single pre-registered pooled cohort; classifier routing alone is not enough.
    if generation_source == "provided_series_statistic" and preregistered_single_cohort:
        regime = {"n_partitions": 0, "fragile": False, "provided_series_statistic": True}
    else:
        regime = R.regime_split(
            seen, bars_per_year, extra_schemes=regime_schemes, declared=declared_regime)
    tail = R.tail_metrics(seen)
    n_trials += int(regime.get("n_partitions", 0))

    mean, sd = float(oos.mean()), float(oos.std(ddof=1)) if len(oos) > 1 else 0.0

    out = {
        "n": n,
        "n_oos": len(oos),
        "bars_per_year": bars_per_year,        # needed for power/MDE in the verdict (power-aware labels)
        "n_trials": n_trials,
        "declared_grid_size": declared_grid_n,
        "regime": regime,
        "tail": tail,
        "dsr": round(H.deflated_sharpe(oos, n_trials, sr_var), 4) if len(oos) >= 20 else 0.0,
        "psr": round(H.probabilistic_sharpe(oos), 4) if len(oos) >= 20 else 0.0,
        "oos_sharpe": round(H.sharpe(oos, bars_per_year), 3) if len(oos) >= 20 else None,
        "is_sharpe": round(H.sharpe(net.iloc[:i].values, bars_per_year), 3) if i >= 20 else None,  # B2
        "full_sharpe": round(H.sharpe(full, bars_per_year), 3) if n >= 20 else None,
        "per_trade_sharpe": round(mean / sd, 4) if sd else None,
        "edge_t": round(mean / (sd / math.sqrt(len(oos))), 3) if sd and len(oos) else None,
        "avg_net_edge": round(mean, 5),
        "total_net": round(float(full.sum()), 4),
        "three_fold": _three_fold(seen.values),   # non-holdout only (A-002)
    }

    # capacity: reuse harness linear-impact model — on the NON-HOLDOUT window only, so the
    # locked holdout never leaks into capacity / ann_ret either (B-001; A-002 made absolute).
    if positions.index.equals(net.index):
        pos_seen = positions.iloc[:len(seen)].copy()
        pos_seen.index = seen.index
    else:
        pos_seen = positions.reindex(seen.index)
    if isinstance(pos_seen, pd.DataFrame):
        pos_df = pos_seen.fillna(0.0).astype(float)
    else:
        pos_df = pd.DataFrame({"VOL:BTC": pos_seen.fillna(0.0).astype(float)})
    ann_ret = float(seen.values.mean()) * bars_per_year
    out["ann_ret"] = round(ann_ret, 4)
    out["capacity_usd"] = H._capacity_usd(pos_df, ann_ret, bars_per_year,
                                          config.IMPACT_COEF_BPS_PER_1M)
    # Implausibility gate (config.IMPLAUSIBILITY): a real tradeable edge does not have a Sharpe of ~18. An
    # implausibly high |annualized Sharpe| — or a degenerate near-zero-vol series that produces one — signals
    # a broken TEST (degenerate reconstruction, look-ahead/leak, or a modeling artifact), not a discovery.
    # Flagged here; p8 routes it to needs_review (never a survivor).
    _imp_cfg = getattr(config, "IMPLAUSIBILITY", {}) or {}
    _ceiling = float(_imp_cfg.get("max_annualized_sharpe", 6.0))
    # IMP-1: key STRICTLY off the OOS Sharpe — never full_sharpe (it includes the locked holdout window; see
    # the line-"never a gate" contract) and never is_sharpe (an implausibly high IS with a dead OOS is an
    # overfit that must KILL on OOS death, not be masked as needs_review). IMP-2: require a FINITE value, so a
    # NaN OOS Sharpe falls through to the OOS-based degenerate check rather than silently passing.
    _oos_sharpe = out.get("oos_sharpe")
    _plaus_sharpe = _oos_sharpe if (_oos_sharpe is not None and math.isfinite(_oos_sharpe)) else None
    _imp_triggered, _imp_reason = False, None
    if _plaus_sharpe is not None and abs(_plaus_sharpe) > _ceiling:
        _imp_triggered, _imp_reason = True, "implausible_sharpe"
    elif (sd is not None and mean is not None and mean != 0
          and abs(sd) < float(_imp_cfg.get("degenerate_std_ratio", 0.02)) * abs(mean)):
        _imp_triggered, _imp_reason = True, "degenerate_series"
    out["implausible"] = {"triggered": bool(_imp_triggered), "reason": _imp_reason,
                          "sharpe": _plaus_sharpe, "ceiling": _ceiling}
    out["cost_sensitivity"] = _cost_sensitivity(
        net, positions, bars_per_year, cost_frac, n_trials, sr_var,
        payoff=payoff, position_signed=position_signed,
        execution_context=execution_context, capacity_usd=out["capacity_usd"])
    availability = _availability_screen(seen.index, execution_context)
    out["availability"] = availability
    out["execution_hazards"] = (
        ["availability_unverified"] if availability.get("availability_unverified") else []
    )
    liquidity = _execution_value(
        dict(execution_context or {}),
        "liquidity", "liquidity_series", "entry_liquidity", "tape_volume",
        "trade_tape_volume", "entry_window_volume", "volume",
    )
    out["least_liquid_robustness"] = _least_liquid_robustness(
        net, liquidity, bars_per_year, n_trials, sr_var,
    )

    # --- empirical robustness layer (Monte-Carlo + walk-forward) ----------- #
    # Bootstrap the OOS edge: this is what hardens borderline verdicts at the
    # small-sample / fat-tail regime where DSR/PSR are least reliable.
    if len(oos) >= 10:
        out["bootstrap"] = R.block_bootstrap(oos, bars_per_year, **config.BOOTSTRAP)
    out["capacity_ci"] = R.capacity_ci(seen.values, pos_df, bars_per_year,
                                       config.IMPACT_COEF_BPS_PER_1M)
    # Permutation (data-snooping) needs the signal->payoff pairing from the module.
    if payoff is not None and position_signed is not None and cost_frac is not None:
        pay = payoff.reindex(net.index) if hasattr(payoff, "reindex") else pd.Series(payoff)
        ps = position_signed.reindex(net.index) if hasattr(position_signed, "reindex") else pd.Series(position_signed)
        i, o = int(n * IS_FRAC), int(n * (IS_FRAC + OOS_FRAC))
        out["permutation"] = R.permutation_test(ps.values[i:o], pay.values[i:o],
                                                cost_frac, **config.PERMUTATION)
    # Walk-forward re-fit (vs the single static split) when the module hands us the frame.
    # C-004: TRUNCATE the frame to the non-holdout window first — the B-007 walk-forward KILL
    # gate must never read net[o:] (the locked holdout), same invariant as 3-fold/regime (A-002).
    if wf_frame is not None:
        wf_seen = wf_frame.iloc[:int(len(wf_frame) * (IS_FRAC + OOS_FRAC))]
        out["walk_forward"] = R.walk_forward_vol(
            wf_seen, cost_frac=cost_frac or 0.0008, **config.WALK_FORWARD)
    cpcv_keys = {"n_groups", "k_test", "embargo_frac", "max_combos", "seed"}
    out["cpcv"] = R.cpcv(
        seen, bars_per_year,
        **{k: v for k, v in config.CPCV.items() if k in cpcv_keys},
    )

    if log:
        _append_ledger(
            name, out, family,
            generation_source=generation_source,
            search_cohort_id=search_cohort_id,
            search_denominator=search_denominator,
            context=context,
        )
    return out


def final_holdout_eval(
    name: str,
    net_per_trade: pd.Series,
    bars_per_year: float,
    force: bool = False,
    *,
    context: RuntimeContext | None = None,
    burn_capability: HoldoutBurnCapability | None = None,
) -> dict:
    """Single-use holdout (S4). First call burns the lock; later calls refuse —
    a holdout peeked at twice is just a slow second OOS set.

    ``run_source`` supplies explicit per-run holdout authority. The historical
    environment variables remain a compatibility fallback only for direct P7
    callers and process launchers."""
    # Dream triage is categorically forbidden from peeking at a shared holdout. Check this before
    # `force`: even an accidental force=True call cannot burn or read the lock in read-only mode.
    if _holdout_access(context).mode == "readonly":
        return {"refused": True, "reason": "holdout disabled: read-only dream triage"}
    if force and burn_capability is not None:
        return {"refused": True, "reason":
                "holdout force mode is unavailable for an explicit burn capability"}
    lock = _claim_holdout_lock(name, context=context)
    lock_name = burn_capability.name if burn_capability is not None else lock.name
    claimed = False
    if not force:
        if burn_capability is not None:
            if burn_capability.is_burned():
                return {"refused": True, "reason":
                        f"holdout already burned for this claim (lock {lock_name})"}
            claimed = burn_capability.claim(f"strategy={name} evaluation=in-progress")
            if not claimed:
                return {"refused": True, "reason":
                        f"holdout already burned for this claim (lock {lock_name})"}
        else:
            burned = _holdout_burned_lock(name, context=context)
            if burned is not None:
                return {"refused": True, "reason":
                        f"holdout already burned for this claim (lock {burned.name})"}
            lock.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return {"refused": True, "reason":
                        f"holdout already burned for this claim (lock {lock.name})"}
            else:
                with os.fdopen(fd, "w") as f:
                    f.write(f"strategy={name} evaluation=in-progress")
                claimed = True
    net = net_per_trade.dropna()
    n = len(net)
    o = int(n * (IS_FRAC + OOS_FRAC))
    hold = net.iloc[o:].values
    if len(hold) < 20:
        if claimed:
            if burn_capability is not None:
                burn_capability.release()
            else:
                lock.unlink(missing_ok=True)
        return {"refused": False, "note": "holdout too small", "nbars": len(hold)}
    try:
        res = {"holdout_sharpe": round(H.sharpe(hold, bars_per_year), 3),
               "holdout_psr": round(H.probabilistic_sharpe(hold), 4), "nbars": len(hold)}
        digest = hashlib.sha256(repr(res).encode()).hexdigest()[:16]
        burned_at = pd.Timestamp.now(tz="UTC").isoformat()
        burn_record = f"strategy={name} digest={digest} burned_at={burned_at}\n"
        if burn_capability is not None:
            burn_capability.finalize(burn_record)
        else:
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.write_text(burn_record)
    except Exception as e:  # noqa: BLE001
        if claimed:
            try:
                if burn_capability is not None:
                    burn_capability.release()
                else:
                    lock.unlink(missing_ok=True)
            except Exception:
                # A burn we can no longer prove is ours stays consumed.
                pass
        return {"refused": True, "reason": f"holdout evaluation failed: {type(e).__name__}: {e}"}
    return res
