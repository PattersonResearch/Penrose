"""Deterministic future-perturbation gate for relationship signal outputs."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import multiprocessing as mp
from typing import Any

import numpy as np
import pandas as pd

from .relationship_harness import RelationshipContractError, normalize_signal_result


def _copy_bundle(bundle: Mapping[str, pd.Series]) -> dict[str, pd.Series]:
    if not isinstance(bundle, Mapping) or not bundle:
        raise RelationshipContractError("relationship contract invalid: bundle must be a non-empty mapping")
    copied: dict[str, pd.Series] = {}
    for key, value in bundle.items():
        if not isinstance(key, str) or not key:
            raise RelationshipContractError("relationship contract invalid: bundle keys must be non-empty strings")
        if not isinstance(value, pd.Series) or not isinstance(value.index, pd.DatetimeIndex):
            raise RelationshipContractError(
                "relationship contract invalid: every bundle value must be a datetime-indexed Series"
            )
        if value.index.hasnans or value.index.has_duplicates:
            raise RelationshipContractError(
                "relationship contract invalid: every bundle index must be unique and non-null"
            )
        copied[key] = value.sort_index(kind="mergesort").copy(deep=True)
    return copied


def _signal_worker(connection: Any, signal_fn: Callable, bundle: Mapping[str, pd.Series], seed: int) -> None:
    """Run one invocation in a child so module state cannot cross runs."""
    try:
        np.random.seed(seed)
        connection.send((True, normalize_signal_result(signal_fn(_copy_bundle(bundle)))))
    except Exception as exc:
        connection.send((False, type(exc).__name__))
    finally:
        connection.close()


def _run_signal(signal_fn: Callable, bundle: Mapping[str, pd.Series], seed: int) -> dict[str, Any]:
    # Pin the legacy NumPy RNG for deterministic signal implementations.  A
    # function using an unseeded Generator still fails the explicit rerun check.
    # ``fork`` accepts ordinary local callables and, unlike repeated in-process
    # calls, gives every perturbation and rerun an independent module state.
    context = mp.get_context("fork")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_signal_worker, args=(child, signal_fn, _copy_bundle(bundle), seed))
    process.start()
    child.close()
    try:
        if not parent.poll(30):
            process.terminate()
            process.join()
            raise RelationshipContractError("relationship contract invalid: signal invocation timed out")
        ok, payload = parent.recv()
        process.join()
        if not ok or process.exitcode != 0:
            raise RelationshipContractError("relationship contract invalid: signal invocation failed")
        return payload
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join()


def _same_result(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        left["decision_index"].equals(right["decision_index"])
        and left["predictor"].equals(right["predictor"])
        and left["eligible"].equals(right["eligible"])
        and left["metadata"] == right["metadata"]
    )


def _alternate(value: pd.Series, after: pd.Series, seed: int, ordinal: int) -> pd.Series:
    altered = value.copy(deep=True)
    if not after.any():
        return altered
    numeric = pd.to_numeric(value, errors="coerce")
    if numeric.notna().all() and np.isfinite(numeric.to_numpy(dtype="float64")).all():
        # A sign-flipped, larger magnitude changes both numeric comparisons and
        # common sign/nonzero predicates (including when the source is zero).
        source = numeric.loc[after].to_numpy(dtype="float64")
        signs = np.where(source >= 0.0, -1.0, 1.0)
        altered.loc[after] = signs * (np.abs(source) + 1.0)
        return altered
    altered = altered.astype(object)
    altered.loc[after] = f"__penrose_future_sentinel_{seed}_{ordinal}__"
    return altered


def _perturb(bundle: Mapping[str, pd.Series], cutpoint: pd.Timestamp, mode: str, seed: int) -> dict[str, pd.Series]:
    perturbed = _copy_bundle(bundle)
    for ordinal, value in enumerate(perturbed.values()):
        after = value.index > cutpoint
        if mode == "nan":
            value.loc[after] = np.nan
        elif mode == "alternate":
            perturbed[list(perturbed)[ordinal]] = _alternate(value, after, seed, ordinal)
        elif mode == "zero":
            value.loc[after] = 0.0
        elif mode == "large_constant":
            value.loc[after] = 1.0e100
        else:  # internal closed menu
            raise RelationshipContractError("relationship contract invalid: unknown perturbation mode")
    return perturbed


def _usable_decisions(
    result: dict[str, Any], calendar: pd.DatetimeIndex, price: pd.Series, lookback: int, horizon: int,
) -> pd.DatetimeIndex:
    positions = calendar.get_indexer(result["decision_index"])
    if (positions < 0).any():
        raise RelationshipContractError(
            "relationship contract invalid: decision_index must be on the declared probe calendar"
        )
    numeric = pd.to_numeric(price, errors="coerce").replace([np.inf, -np.inf], np.nan)
    outcome_end = pd.Series(calendar, index=calendar).shift(-horizon)
    forward = (numeric.shift(-horizon) / numeric - 1.0).replace([np.inf, -np.inf], np.nan)
    complete = forward.notna() & outcome_end.notna()
    return result["decision_index"][(positions >= lookback) & complete.reindex(result["decision_index"]).to_numpy()]


def _prefix_identical(
    full: dict[str, Any],
    perturbed: dict[str, Any],
    prefix: pd.DatetimeIndex,
    cutpoint: pd.Timestamp,
    calendar: pd.DatetimeIndex,
    lookback: int,
) -> bool:
    other = perturbed["decision_index"]
    positions = calendar.get_indexer(other)
    if (positions < 0).any():
        return False
    other_prefix = other[(other <= cutpoint) & (positions >= lookback)]
    if not other_prefix.equals(prefix):
        # A changed decision index on the comparable prefix is itself a
        # causality violation.  Changes after the cutoff are irrelevant.
        return False
    return (
        full["predictor"].reindex(prefix).equals(perturbed["predictor"].reindex(prefix))
        and full["eligible"].reindex(prefix).equals(perturbed["eligible"].reindex(prefix))
        and full["metadata"] == perturbed["metadata"]
    )


def probe_signal_causality(
    signal_fn: Callable,
    bundle: Mapping[str, pd.Series],
    spec: dict,
    *,
    cutpoints: list[Any] | None = None,
    seed: int = 0,
) -> dict:
    """Reject signals whose earlier outputs vary when all later inputs change.

    This is an accepting gate: malformed output, nondeterminism, exceptions,
    and an empty comparable prefix are all returned as ``probe_inconclusive``.
    """
    try:
        clean_bundle = _copy_bundle(bundle)
        full = _run_signal(signal_fn, clean_bundle, seed)
        rerun = _run_signal(signal_fn, clean_bundle, seed)
        if not _same_result(full, rerun):
            return {"ok": False, "reason": "probe_inconclusive", "detail": "signal is not deterministic"}
        lookback = full["metadata"].get("lookback")
        if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 0:
            return {"ok": False, "reason": "probe_inconclusive", "detail": "metadata.lookback is required"}
        outcome_key = spec.get("outcome_input") if isinstance(spec, dict) else None
        calendar_source = clean_bundle.get(outcome_key) if isinstance(outcome_key, str) else None
        if not isinstance(calendar_source, pd.Series):
            return {"ok": False, "reason": "probe_inconclusive", "detail": "declared outcome_input is required"}
        calendar = calendar_source.index
        horizon = spec.get("horizon") if isinstance(spec, dict) else None
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
            return {"ok": False, "reason": "probe_inconclusive", "detail": "spec.horizon is required"}
        usable = _usable_decisions(full, calendar, calendar_source, int(lookback), int(horizon))
        if len(usable) < 1:
            return {"ok": False, "reason": "probe_inconclusive", "detail": "no usable decisions"}
        raw_cutpoints = list(usable) if cutpoints is None else cutpoints
        if not raw_cutpoints:
            return {"ok": False, "reason": "probe_inconclusive", "detail": "no cutpoints"}
        parsed_cutpoints = [pd.Timestamp(value) for value in raw_cutpoints]
        if len(set(parsed_cutpoints)) != len(parsed_cutpoints):
            return {"ok": False, "reason": "probe_inconclusive", "detail": "duplicate cutpoints"}
        if set(parsed_cutpoints) != set(usable):
            return {"ok": False, "reason": "probe_inconclusive", "detail": "cutpoints must cover every usable decision"}
        for cutpoint in parsed_cutpoints:
            if not any((value.index > cutpoint).any() for value in clean_bundle.values()):
                return {"ok": False, "reason": "probe_inconclusive", "detail": "cutpoint perturbs no source data"}
            positions = calendar.get_indexer(full["decision_index"])
            prefix = full["decision_index"][(full["decision_index"] <= cutpoint) & (positions >= int(lookback))]
            for mode in ("nan", "alternate", "zero", "large_constant"):
                changed = _run_signal(signal_fn, _perturb(clean_bundle, cutpoint, mode, seed), seed)
                if not _prefix_identical(
                    full, changed, prefix, cutpoint, calendar, int(lookback),
                ):
                    return {
                        "ok": False,
                        "reason": f"causality_violation@{cutpoint.isoformat()}",
                        "mode": mode,
                    }
    except Exception as exc:  # boundary: a probe error must be a closed, user-safe rejection
        return {"ok": False, "reason": "probe_inconclusive", "detail": type(exc).__name__}
    return {"ok": True, "cutpoints": [cutpoint.isoformat() for cutpoint in parsed_cutpoints]}
