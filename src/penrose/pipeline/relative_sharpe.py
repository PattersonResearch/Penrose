"""Deterministic execution for benchmark-relative Sharpe claims.

This trusted module tests whether a declared candidate return series has a
higher Sharpe ratio than a declared benchmark return series. It estimates the
volatility-match ratio on the in-sample prefix only, freezes that ratio, and
emits the signed volatility-matched spread to the ordinary P7 stack.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import p7_backtest
from .predictive_regression import _observations_per_year
from .provided_series import _finite_datetime_series, _series_data


def _input_name(value: Any) -> str:
    if isinstance(value, dict):
        return str(
            value.get("series")
            or value.get("candidate")
            or value.get("benchmark")
            or value.get("id")
            or value.get("name")
            or value.get("key")
            or ""
        ).strip()
    return str(value or "").strip()


def _candidate_series(spec: dict) -> Any:
    candidate = (
        spec.get("candidate")
        or spec.get("candidate_series")
        or spec.get("strategy")
        or spec.get("strategy_series")
        or ""
    )
    inputs = spec.get("inputs") or []
    if not candidate and inputs:
        candidate = inputs[0]
    return candidate


def _benchmark_series(spec: dict) -> Any:
    benchmark = (
        spec.get("benchmark")
        or spec.get("benchmark_series")
        or spec.get("baseline")
        or ""
    )
    inputs = spec.get("inputs") or []
    if not benchmark and isinstance(inputs, list) and len(inputs) > 1:
        benchmark = inputs[1]
    return benchmark


def _aligned_return_frame(candidate: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"candidate": candidate, "benchmark": benchmark})
    return frame.sort_index(kind="mergesort").replace([np.inf, -np.inf], np.nan).dropna()


def _annualized_sharpe(values: pd.Series, bars_per_year: float) -> float | None:
    std = float(values.std(ddof=1))
    if not math.isfinite(std) or std <= np.finfo("float64").eps:
        return None
    return float(values.mean() / std * math.sqrt(bars_per_year))


@dataclass
class RelativeSharpeModule:
    """Trusted module object for one declared relative-Sharpe spec."""

    spec: dict
    claim_id: str
    strategy_class: str

    __auto_generated__ = False
    __file__ = __file__

    def __post_init__(self) -> None:
        self.__module_id__ = str(self.spec.get("module_id") or f"relative_sharpe_{self.claim_id}")
        self.__strategy_class__ = self.strategy_class or "relative_sharpe"
        self.__strategy_class_aliases__ = [self.__strategy_class__]
        self.__description__ = "Deterministic benchmark-relative Sharpe executor."

    def run(self, bundle, claim, cost_frac):  # noqa: ARG002 - contract-compatible signature
        candidate_name = _input_name(_candidate_series(self.spec))
        benchmark_name = _input_name(_benchmark_series(self.spec))
        if not candidate_name or not benchmark_name:
            return {"ok": False, "reason": "data_unavailable: candidate_and_benchmark_required"}
        if candidate_name == benchmark_name:
            return {"ok": False, "reason": "relative_sharpe_spec_invalid: legs_must_be_distinct"}

        candidate_raw = _series_data(bundle, candidate_name)
        benchmark_raw = _series_data(bundle, benchmark_name)
        candidate = _finite_datetime_series(candidate_raw) if candidate_raw is not None else None
        benchmark = _finite_datetime_series(benchmark_raw) if benchmark_raw is not None else None
        missing = []
        if candidate is None:
            missing.append(candidate_name)
        if benchmark is None:
            missing.append(benchmark_name)
        if missing:
            return {"ok": False, "reason": "data_unavailable: " + ", ".join(missing)}

        aligned = _aligned_return_frame(candidate, benchmark)
        n = int(len(aligned))
        if n < 20:
            return {"ok": False, "reason": f"data_unavailable: insufficient_aligned_observations ({n})"}

        i = int(n * p7_backtest.IS_FRAC)
        if i < 2:
            return {"ok": False, "reason": "data_unavailable: insufficient_in_sample_observations"}
        is_frame = aligned.iloc[:i]
        candidate_vol = float(is_frame["candidate"].std(ddof=1))
        benchmark_vol = float(is_frame["benchmark"].std(ddof=1))
        if not math.isfinite(candidate_vol) or candidate_vol <= np.finfo("float64").eps:
            return {"ok": False, "reason": "data_unavailable: near_zero_in_sample_candidate_volatility"}
        if not math.isfinite(benchmark_vol) or benchmark_vol <= np.finfo("float64").eps:
            return {"ok": False, "reason": "data_unavailable: near_zero_in_sample_benchmark_volatility"}

        vol_match_ratio = float(candidate_vol / benchmark_vol)
        net = (
            aligned["candidate"] - vol_match_ratio * aligned["benchmark"]
        ).rename("relative_sharpe_net")
        bars_per_year = max(1.0, _observations_per_year(aligned.index, n))
        candidate_sharpe = _annualized_sharpe(is_frame["candidate"], bars_per_year)
        benchmark_sharpe = _annualized_sharpe(is_frame["benchmark"], bars_per_year)
        sharpe_difference = (
            float(candidate_sharpe - benchmark_sharpe)
            if candidate_sharpe is not None and benchmark_sharpe is not None else None
        )

        # P7 consumes one compiled signed series. This is its causal unit exposure;
        # the volatility-match coefficient is audit metadata, not a tradeable position.
        positions = pd.Series(1.0, index=aligned.index, name="relative_sharpe_position")
        return {
            "ok": True,
            "net": net,
            "positions": positions,
            "bars_per_year": float(bars_per_year),
            "n_trades": int(len(net)),
            "candidate": candidate_name,
            "benchmark": benchmark_name,
            "candidate_sharpe": candidate_sharpe,
            "benchmark_sharpe": benchmark_sharpe,
            "sharpe_difference": sharpe_difference,
            "vol_match_ratio": vol_match_ratio,
            "n_is_moments": int(len(is_frame)),
            "is_start": aligned.index[0].isoformat(),
            "is_end": aligned.index[i - 1].isoformat(),
            "oos_start": aligned.index[i].isoformat() if i < n else None,
        }


def build_module(spec: dict, claim) -> RelativeSharpeModule:
    strategy_class = (
        str(spec.get("strategy_class") or "")
        or str(getattr(claim, "applicable_strategy_class", "") or "")
        or "relative_sharpe"
    )
    return RelativeSharpeModule(
        spec=dict(spec or {}),
        claim_id=str(getattr(claim, "claim_id", "") or "unknown"),
        strategy_class=strategy_class,
    )
