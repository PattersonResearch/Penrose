"""Deterministic synthetic intraday paths for frequency-calibration tests.

The index approximates a GLBX schedule: 23 hourly observations per weekday
session, a fixed one-hour maintenance break, weekends, and an explicit holiday
calendar.  It is deliberately synthetic and carries no vendor or live-clock
dependency.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SEASONAL_PERIOD = 24
SEASONAL_PHI = 0.92

_HOLIDAYS = (
    "2022-01-17",
    "2022-02-21",
    "2022-04-15",
    "2022-05-30",
    "2022-06-20",
    "2022-07-04",
    "2022-09-05",
    "2022-11-24",
    "2022-12-26",
    "2023-01-02",
    "2023-01-16",
    "2023-02-20",
    "2023-04-07",
    "2023-05-29",
    "2023-06-19",
    "2023-07-04",
    "2023-09-04",
    "2023-11-23",
    "2023-12-25",
)


def glbx_hourly_index() -> pd.DatetimeIndex:
    """Return a fixed two-year, session-bounded hourly UTC index."""
    sessions = pd.date_range("2022-01-03", "2023-12-29", freq="D", tz="UTC")
    holidays = pd.DatetimeIndex(_HOLIDAYS, tz="UTC")
    sessions = sessions[(sessions.weekday < 5) & ~sessions.normalize().isin(holidays)]

    # Observations run 00:00--22:00 UTC; 23:00 is the synthetic maintenance break.
    return pd.DatetimeIndex(
        sessions.repeat(23)
        + pd.to_timedelta(np.tile(np.arange(23), len(sessions)), unit="h")
    )


def plain_hourly_returns(
    index: pd.DatetimeIndex | None = None,
    *,
    seed: int = 20260728,
) -> pd.Series:
    """Return a seeded, non-degenerate hourly return path."""
    index = glbx_hourly_index() if index is None else index
    rng = np.random.default_rng(seed)
    values = rng.normal(loc=0.00002, scale=0.001, size=len(index))
    return pd.Series(values, index=index, name="plain_hourly_return")


def seasonal_null_hourly_returns(
    index: pd.DatetimeIndex | None = None,
    *,
    seed: int = 0,
    period: int = SEASONAL_PERIOD,
    phi: float = SEASONAL_PHI,
) -> pd.Series:
    """Return a zero-mean seasonal AR path with dependence at lag ``period``.

    This is 24 interleaved AR(1) null processes.  Lag-1 correlation is therefore
    near zero, while lag-24 correlation is approximately ``phi``.  With
    ``phi=0.92``, the known AR(1) long-run variance gives an independent-count
    ratio of ``(1 - phi) / (1 + phi) = 1/24``.
    """
    index = glbx_hourly_index() if index is None else index
    if len(index) < period:
        raise ValueError(f"seasonal fixture requires at least {period} bars")

    rng = np.random.default_rng(seed)
    values = np.empty(len(index), dtype=float)
    values[:period] = rng.normal(size=period)
    innovations = rng.normal(
        scale=math.sqrt(1.0 - phi**2),
        size=len(index) - period,
    )
    for bar in range(period, len(index)):
        values[bar] = phi * values[bar - period] + innovations[bar - period]
    return pd.Series(values, index=index, name="lag_24_seasonal_null")
