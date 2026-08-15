"""Regression guards for W9 audit findings V-2 and V-3: data-fetch failures must
surface as the typed DataUnavailable / Unavailable (-> needs_data), never escape
as a raw structural error that turns a one-series miss into a whole-run crash."""
from __future__ import annotations

import pytest

from penrose.data import client as dc
from penrose.data import vendors
from penrose.failures import DataUnavailable
from penrose.data.client import Unavailable


def test_v3_fetch_required_wraps_arbitrary_adapter_error_as_dataunavailable():
    """V-3: an adapter that violates its 'never raise' contract (any exception)
    must be converted to the typed DataUnavailable, not escape the fetch loop."""
    class _BadMod:
        NAME = "bad_vendor"
        def fetch(self, spec):
            raise AttributeError("vendor returned None; .index blew up")

    with pytest.raises(DataUnavailable):
        vendors.fetch_required(_BadMod(), {"x": 1}, series_name="us_10y")


def test_v3_fetch_required_preserves_keyboardinterrupt():
    """Control-flow exceptions must pass through, never be wrapped as data errors."""
    class _Interrupted:
        NAME = "v"
        def fetch(self, spec):
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        vendors.fetch_required(_Interrupted(), {}, series_name="s")


def test_v2_malformed_candle_row_degrades_not_crashes(monkeypatch):
    """V-2: a short/malformed provider row (IndexError on c[4]) must degrade the
    series to Unavailable, not raise out of the helper and fail the whole run."""
    # coinbase candles are [time, low, high, open, close, volume]; return a row
    # with too few fields so `float(c[4])` raises IndexError.
    monkeypatch.setattr(dc, "_http_json", lambda url: [[1700000000, 1.0]])
    result = dc._binance_btc_daily("2023-11-01", "2023-11-10")
    assert isinstance(result, Unavailable)
