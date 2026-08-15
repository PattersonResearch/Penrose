"""SLICE 0: executable evidence of daily calibration applied to hourly data.

These tests intentionally assert the current engine behavior.  The reference
calculations alongside it make each frequency-calibration gap explicit without
changing a verdict, threshold, or any other engine behavior.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from penrose import config, stats
from penrose.data import granularity
from penrose.pipeline.confirmation_eval import effective_sample_size
from tests.intraday_fixture import (
    SEASONAL_PERIOD,
    SEASONAL_PHI,
    glbx_hourly_index,
    plain_hourly_returns,
    seasonal_null_hourly_returns,
)

_SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60


def _count_based_bars_per_year(index) -> float:
    """Observed bars divided by their elapsed calendar years."""
    span_years = (index[-1] - index[0]).total_seconds() / _SECONDS_PER_YEAR
    return len(index) / span_years


def _lag_correlation(values, lag: int) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.corrcoef(values[lag:], values[:-lag])[0, 1])


def test_hourly_median_spacing_overstates_annualization() -> None:
    returns = plain_hourly_returns()

    current_bars_per_year = granularity.infer_bars_per_year(returns)
    count_based_bars_per_year = _count_based_bars_per_year(returns.index)

    # Current behavior: median spacing sees only adjacent 1h bars and extrapolates
    # through maintenance, weekends, and holidays.  Slice 1 replaces this with
    # the count-based exposure, which is the correct annualization for this path.
    assert current_bars_per_year == pytest.approx(8766.0)
    assert count_based_bars_per_year < 0.8 * current_bars_per_year

    current_sharpe = stats.sharpe(returns.to_numpy(), current_bars_per_year)
    count_based_sharpe = stats.sharpe(returns.to_numpy(), count_based_bars_per_year)
    sharpe_inflation = abs(current_sharpe / count_based_sharpe) - 1.0

    assert 0.15 < sharpe_inflation < 0.25


def test_lag_24_seasonality_evades_current_effective_sample_size() -> None:
    returns = seasonal_null_hourly_returns()
    raw_n = len(returns)

    lag_1_rho = _lag_correlation(returns, 1)
    lag_24_rho = _lag_correlation(returns, SEASONAL_PERIOD)
    current_n_eff, diagnostics = effective_sample_size(returns)

    # Frequency-BLIND behavior (bars_per_year omitted, the backward-compatible
    # default): small lag-1 rho leaves the AR(1) plug-in at the generic n**(1/3)
    # floor (22 here), just short of the strong seasonal dependence, so n_eff ~= n.
    assert abs(lag_1_rho) < 0.05
    assert lag_24_rho > 0.85
    assert diagnostics["lags"] < SEASONAL_PERIOD
    assert current_n_eff > 0.95 * raw_n
    assert diagnostics["seasonal_floor_lags"] == 0

    # Known-DGP reference: each of the 24 interleaved phases is AR(1).  Its
    # long-run-variance independent count is n*(1-phi)/(1+phi), exactly n/24
    # for phi=.92.
    seasonal_n_eff = raw_n * (1.0 - SEASONAL_PHI) / (1.0 + SEASONAL_PHI)
    assert seasonal_n_eff == pytest.approx(raw_n / SEASONAL_PERIOD)
    assert seasonal_n_eff < 0.05 * raw_n

    # FIX (slice 1): with the intraday bars_per_year threaded in, the Bartlett
    # bandwidth is floored at ~1.5 * bars_per_day, spanning the diurnal cycle so
    # the lag-24 spike enters the variance-inflation sum and n_eff collapses far
    # below the raw count -- toward the true n/24 -- instead of ~= n.
    hourly_bpy = _count_based_bars_per_year(returns.index)
    fixed_n_eff, fixed_diag = effective_sample_size(returns, bars_per_year=hourly_bpy)
    assert fixed_diag["seasonal_floor_lags"] > 0
    assert fixed_diag["lags"] >= SEASONAL_PERIOD
    assert fixed_diag["seasonal_persistence_floor"] > 5.0
    # The seasonal-persistence floor collapses n_eff to the true-DGP scale (n/24),
    # not merely a partial Bartlett-tapered reduction.
    assert fixed_n_eff < 0.1 * raw_n
    assert fixed_n_eff == pytest.approx(seasonal_n_eff, rel=0.25)

    # Daily-scale data is byte-identical to the frequency-blind path: the floor is
    # only applied at >= 4 bars/day, so a daily bars_per_year is a no-op.
    daily_n_eff, daily_diag = effective_sample_size(returns, bars_per_year=252.0)
    assert daily_diag["seasonal_floor_lags"] == 0
    assert (daily_n_eff, daily_diag["lags"]) == (current_n_eff, diagnostics["lags"])


def test_thirty_hourly_bars_pass_raw_floor_despite_one_day_span() -> None:
    index = glbx_hourly_index()
    minimum = config.DSR_DECISION["min_oos_bars"]
    hourly_oos = index[:minimum]

    # Current behavior: the power floor is a raw bar count, so this passes.
    assert len(hourly_oos) >= minimum

    calendar_span_days = (hourly_oos[-1] - hourly_oos[0]).total_seconds() / (24 * 60 * 60)

    # The same "30 observations" policy represents only 1.25 calendar days at
    # hourly frequency.  Slice 3 adds an independent calendar-span floor.
    assert 1.0 < calendar_span_days < 1.5
