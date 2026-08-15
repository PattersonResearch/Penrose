"""Trusted, deterministic outcome engine for relationship signals.

Generated relationship modules may provide only a predictor-side signal.  This
module owns every forward-looking operation and deliberately has no dependency
on the sandbox or an LLM.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


class RelationshipContractError(ValueError):
    """Raised when a relationship-lane input is not an exact supported contract."""


_OUTCOME_TRANSFORMS = {"simple_return"}
_STATISTICS = {"mean", "t_stat"}
_DIRECTIONS = {"gt", "lt", "two_sided"}
_BENCHMARKS = {"zero", "mean_forward_return"}
_SAMPLING = "non_overlapping"


def _contract(message: str) -> None:
    raise RelationshipContractError(f"relationship contract invalid: {message}")


def _datetime_series(value: Any, name: str) -> pd.Series:
    if not isinstance(value, pd.Series):
        _contract(f"{name} must be a pandas Series")
    if not isinstance(value.index, pd.DatetimeIndex):
        _contract(f"{name} must have a DatetimeIndex")
    if value.index.hasnans or value.index.has_duplicates:
        _contract(f"{name} index must be unique and non-null")
    return value.sort_index(kind="mergesort").copy()


def _validate_spec(spec: Any, bundle: Mapping[str, pd.Series]) -> dict[str, Any]:
    if not isinstance(spec, dict):
        _contract("spec must be a dict")
    horizon = spec.get("horizon")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
        _contract("horizon must be an integer >= 1")

    transform = spec.get("outcome_transform")
    if transform not in _OUTCOME_TRANSFORMS:
        _contract(f"unknown outcome_transform {transform!r}")
    outcome_input = spec.get("outcome_input")
    if not isinstance(outcome_input, str) or not outcome_input:
        _contract("outcome_input must be a non-empty bundle key")
    if outcome_input not in bundle:
        _contract(f"outcome_input {outcome_input!r} is absent from bundle")
    statistic = spec.get("statistic")
    if statistic not in _STATISTICS:
        _contract(f"unknown statistic {statistic!r}")
    direction = spec.get("direction")
    if direction not in _DIRECTIONS:
        _contract(f"unknown direction {direction!r}")
    if spec.get("sampling") != _SAMPLING:
        _contract("sampling must be 'non_overlapping'")

    benchmark = spec.get("benchmark", "zero")
    if benchmark is None:
        benchmark = "zero"
    if benchmark not in _BENCHMARKS:
        _contract(f"unknown benchmark {benchmark!r}")
    threshold = spec.get("threshold", 0.0)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)):
        _contract("threshold must be a finite number")
    threshold = float(threshold)
    if not math.isfinite(threshold):
        _contract("threshold must be a finite number")

    boundary = spec.get("is_oos_boundary")
    if boundary is not None:
        try:
            boundary = pd.Timestamp(boundary)
        except (TypeError, ValueError) as exc:
            raise RelationshipContractError(
                "relationship contract invalid: is_oos_boundary must be a date"
            ) from exc
        if pd.isna(boundary):
            _contract("is_oos_boundary must be a date")

    return {
        "horizon": int(horizon),
        "outcome_input": outcome_input,
        "statistic": statistic,
        "direction": direction,
        "benchmark": benchmark,
        "threshold": threshold,
        "is_oos_boundary": boundary,
    }


def normalize_signal_result(signal_result: Any) -> dict[str, Any]:
    """Validate and canonically order the generated module's narrow output."""
    if not isinstance(signal_result, dict):
        _contract("signal_result must be a dict")
    if signal_result.get("ok") is not True:
        _contract("signal_result must have ok=True")
    decisions = signal_result.get("decision_index")
    if not isinstance(decisions, pd.DatetimeIndex):
        _contract("decision_index must be a DatetimeIndex")
    if decisions.hasnans or decisions.has_duplicates:
        _contract("decision_index must be unique and non-null")
    decisions = decisions.sort_values()

    predictor = _datetime_series(signal_result.get("predictor"), "predictor")
    eligible = _datetime_series(signal_result.get("eligible"), "eligible")
    if not predictor.index.equals(decisions):
        _contract("predictor index must exactly equal decision_index")
    if not eligible.index.equals(decisions):
        _contract("eligible index must exactly equal decision_index")
    if not pd.api.types.is_bool_dtype(eligible.dtype) or eligible.isna().any():
        _contract("eligible must be a non-null boolean Series")
    metadata = signal_result.get("metadata")
    if not isinstance(metadata, dict):
        _contract("metadata must be a dict")
    return {
        "decision_index": decisions,
        "predictor": predictor.reindex(decisions),
        "eligible": eligible.reindex(decisions).astype(bool),
        "metadata": dict(metadata),
    }


def _non_overlapping(frame: pd.DataFrame, horizon: int, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    positions = pd.Series(np.arange(len(calendar)), index=calendar)
    kept: list[pd.Timestamp] = []
    last_position: int | None = None
    for decision in frame.index:
        position = int(positions.loc[decision])
        if last_position is None or position >= last_position + horizon:
            kept.append(decision)
            last_position = position
    return frame.loc[kept].copy()


def _directional_values(excess: pd.Series, direction: str, threshold: float) -> pd.Series:
    raw = excess - threshold
    if direction == "lt":
        return -raw
    return raw


def _summary_statistic(values: pd.Series, statistic: str, direction: str) -> float:
    array = values.to_numpy(dtype="float64")
    mean = float(np.mean(array))
    if statistic == "mean":
        return float(abs(mean) if direction == "two_sided" else mean)
    if len(array) < 2:
        _contract("t_stat requires at least two effective observations")
    sd = float(np.std(array, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        _contract("t_stat requires non-degenerate effective observations")
    value = mean / (sd / math.sqrt(len(array)))
    return float(abs(value) if direction == "two_sided" else value)


def adjudicate_relationship(
    signal_result: dict,
    spec: dict,
    bundle: Mapping[str, pd.Series],
) -> dict:
    """Build a relationship carrier and statistic from a frozen signal-only claim.

    Contract violations raise :class:`RelationshipContractError`; this lets a
    caller consistently route the claim to review without interpreting a raw
    exception.  The returned carrier contains selected, complete observations
    only, so its length is exactly ``n_effective``.
    """
    if not isinstance(bundle, Mapping):
        _contract("bundle must be a mapping of series")
    parsed = _validate_spec(spec, bundle)
    signal = normalize_signal_result(signal_result)
    price = _datetime_series(bundle[parsed["outcome_input"]], "outcome_input")
    price = pd.to_numeric(price, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if price.empty:
        _contract("outcome_input must contain at least one price")

    horizon = parsed["horizon"]
    outcome_end = pd.Series(price.index, index=price.index).shift(-horizon)
    # This is intentionally the only forward shift in the relationship lane.
    forward = (price.shift(-horizon) / price - 1.0).replace([np.inf, -np.inf], np.nan)
    base = pd.DataFrame({
        "predictor": signal["predictor"],
        "eligible": signal["eligible"],
        "forward_outcome": forward,
        "outcome_end_time": outcome_end,
    }).reindex(signal["decision_index"])
    base.index.name = "decision_time"
    if not base.index.isin(price.index).all():
        _contract("decision_index must be contained in the outcome calendar")
    if (base["eligible"] & base["predictor"].isna()).any():
        _contract("eligible observations must have a predictor value")

    lookback = signal["metadata"].get("lookback")
    if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)) or int(lookback) < 0:
        _contract("metadata.lookback must be a non-negative integer")
    positions = price.index.get_indexer(base.index)
    # Select only from decision-time facts.  In particular, outcome
    # completeness is deliberately not part of this mask.
    causal_eligible = base.loc[base["eligible"] & (positions >= int(lookback)), ["predictor", "eligible"]]
    selected_decisions = _non_overlapping(causal_eligible, horizon, price.index).index
    selected = base.reindex(selected_decisions).copy()
    complete = base["forward_outcome"].notna() & base["outcome_end_time"].notna()
    # Completeness is a drop-only outcome operation: it can never replace a
    # causally selected decision with another one.
    selected = selected.loc[complete.reindex(selected.index, fill_value=False)]
    if selected.empty:
        _contract("no complete eligible observations after sampling")

    boundary = parsed["is_oos_boundary"]
    if boundary is not None and (price.index.tz is None) != (boundary.tz is None):
        _contract("is_oos_boundary timezone must match outcome calendar")
    if parsed["benchmark"] == "zero":
        benchmark = 0.0
    else:
        # Without a boundary this is intentionally a full-sample measurement
        # used only in the engine-owned outcome statistic.  With a boundary,
        # OOS outcomes must not alter the benchmark applied to IS rows.
        benchmark_rows = forward.notna()
        if boundary is not None:
            benchmark_rows &= outcome_end < boundary
        all_complete = forward.loc[benchmark_rows]
        if all_complete.empty:
            _contract("mean_forward_return benchmark has no complete outcomes")
        benchmark = float(all_complete.mean())
    selected["benchmark"] = benchmark
    excess = selected["forward_outcome"] - selected["benchmark"]
    selected["observation_value"] = _directional_values(
        excess, parsed["direction"], parsed["threshold"])
    statistic = _summary_statistic(
        selected["observation_value"], parsed["statistic"], parsed["direction"])

    if boundary is None:
        is_in_sample = pd.Series(True, index=selected.index)
    else:
        is_in_sample = selected["outcome_end_time"] < boundary
    selected["is_in_sample"] = is_in_sample.astype(bool)
    carrier = selected.reset_index()[[
        "decision_time", "outcome_end_time", "predictor", "eligible",
        "forward_outcome", "benchmark", "observation_value", "is_in_sample",
    ]]
    return {
        "ok": True,
        "carrier": carrier,
        "statistic": float(statistic),
        "n_effective": int(len(carrier)),
        "would_be_verdict_inputs": {
            "horizon": horizon,
            "outcome_transform": "simple_return",
            "outcome_input": parsed["outcome_input"],
            "statistic": parsed["statistic"],
            "direction": parsed["direction"],
            "threshold": parsed["threshold"],
            "benchmark": parsed["benchmark"],
            "sampling": _SAMPLING,
            "n_effective": int(len(carrier)),
            "n_in_sample": int(carrier["is_in_sample"].sum()),
            "n_oos": int((~carrier["is_in_sample"]).sum()),
            "is_oos_boundary": boundary,
        },
    }
