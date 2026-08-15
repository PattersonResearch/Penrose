"""Structural non-access tests for the blind confirmation reserve (slice 1)."""
from __future__ import annotations

import sys
import types
from dataclasses import replace

import pandas as pd
import pytest

from penrose import config
from penrose.data import client
from penrose.data.contract import DataBundle, Series
from penrose.data.event_calendar_load import load_event_calendar
from penrose.data.event_market_load import load_event_market
from penrose.data.panel_load import load_cross_sectional_sort_panels
from penrose.data_access import (
    DataAccessAuthority,
    ReserveDataBoundaryError,
    ReservePolicyError,
    _mint_confirmation_access,
)


RESERVE = {
    "reserve_id": "fixture-reserve",
    "epochs": [{"epoch_id": "e1", "start": "2024-01-10", "end": "2024-01-12"}],
}


def _data(name="x", periods=40):
    index = pd.date_range("2024-01-01", periods=periods, freq="D", tz="UTC")
    return pd.Series(range(periods), index=index, dtype="float64", name=name)


def _series(name="x", periods=40):
    return Series(name, _data(name, periods), "fixture", "unit")


def _configure_fixture_sources(monkeypatch):
    """Hermetic catalog, live, and vendor paths which all contain reserve rows."""
    monkeypatch.setattr(client, "_catalog_loader_available", lambda: True)
    loader = types.SimpleNamespace(
        available=lambda: ["kxfed_signal", "kxrecssnber_signal", "catalog_only"],
        load_series=lambda name: (_data(name), f"catalog:{name}"),
    )
    monkeypatch.setitem(sys.modules, "loader", loader)
    monkeypatch.setattr(client, "_binance_btc_daily", lambda start, end: _series("btc_price"))
    monkeypatch.setattr(client, "_deribit_dvol_daily", lambda start, end: _series("btc_implied_vol"))

    from penrose.data import vendors
    vendor = types.SimpleNamespace(
        NAME="fixture_vendor", PROVENANCE_GRADE="point_in_time",
        available=lambda: True, fetch=lambda spec: (_data("vendor_only"), "vendor:fixture"),
    )
    monkeypatch.setattr(vendors, "DEFAULT_SERIES", {
        "vendor_only": {"vendor": "fixture_vendor", "unit": "unit"},
    })
    monkeypatch.setattr(vendors, "enabled_adapters", lambda: {"fixture_vendor": vendor})


def _assert_outside_reserve(series):
    reserve_dates = pd.date_range("2024-01-10", "2024-01-12", freq="D", tz="UTC")
    assert not series.data.index.isin(reserve_dates).any()


def test_development_clips_catalog_kalshi_vendor_and_late_auto_source(monkeypatch):
    """Spec 1/2/3: all regular loader paths expose zero reserve-dated rows."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    _configure_fixture_sources(monkeypatch)
    bundle = client.fetch_bundle("2024-01-01", "2024-02-09")

    # catalog_only proves the formerly full-history _add_catalog_series path is clipped.
    for name in ("catalog_only", "kxfed_signal", "vendor_only"):
        _assert_outside_reserve(bundle.series[name])
    assert bundle.data_access_mode == "development"
    assert len(bundle.reserve_manifest_hash) == 64

    monkeypatch.setattr(config, "AUTO_SOURCE", {"enabled": True})
    from penrose.data import auto_source
    monkeypatch.setattr(auto_source, "resolve_and_archive", lambda *args, **kwargs: {
        "series": _data("late_auto"), "provenance": "auto:fixture", "unit": "unit",
        "cached": True,
    })
    late = client.resolve_missing_series(bundle, "late_auto")
    assert late is bundle.series["late_auto"]
    _assert_outside_reserve(late)


def test_declared_malformed_reserve_fails_closed(monkeypatch):
    """Spec 4: an invalid declared epoch never falls back to full history."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [{"epoch_id": "../unsafe", "start": "2024-01-01", "end": "2024-01-02"}],
    })
    with pytest.raises(ReservePolicyError):
        client.fetch_bundle("2024-01-01", "2024-01-02")


def test_unconfigured_reserve_preserves_full_history(monkeypatch):
    """Spec 4: default/unconfigured policy preserves current data behavior."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {"reserve_id": "unconfigured", "epochs": []})
    monkeypatch.setattr(client, "_catalog_loader_available", lambda: False)
    monkeypatch.setattr(client, "_binance_btc_daily", lambda start, end: _series("btc_price", 8))
    monkeypatch.setattr(client, "_deribit_dvol_daily", lambda start, end: _series("btc_implied_vol", 8))
    bundle = client.fetch_bundle("2024-01-01", "2024-01-08")
    assert len(bundle.series["btc_price"].data) == 8


def test_reseal_refuses_a_loader_bypass(monkeypatch):
    """Spec 3: a direct reserve-dated insertion is a typed, fail-closed error."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    authority = DataAccessAuthority.development()
    bundle = DataBundle()
    object.__setattr__(bundle, "_data_access_authority", authority)
    bundle.series["bypass"] = _series("bypass")
    with pytest.raises(ReserveDataBoundaryError):
        client._reseal_bundle(bundle)


def test_confirmation_authority_is_internal_and_serves_only_its_epoch(monkeypatch):
    """Spec 1: no public boolean can mint confirmation access; exact epoch only."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    with pytest.raises(ValueError, match="only be minted internally"):
        DataAccessAuthority(mode="confirmation", reserve=RESERVE)
    authority = _mint_confirmation_access(RESERVE, "e1")
    clipped = client._clip_to_authorized_view(_series("x"), authority)
    assert clipped.data.index.min() == pd.Timestamp("2024-01-10", tz="UTC")
    assert clipped.data.index.max() == pd.Timestamp("2024-01-12", tz="UTC")


def test_non_series_loaders_clip_their_own_declared_tables(tmp_path, monkeypatch):
    """Every non-Series loader defaults to the configured development view."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    dates = pd.date_range("2024-01-09", "2024-01-13", freq="D", tz="UTC")

    pd.DataFrame({
        "date": dates,
        "asset": ["A"] * len(dates),
        "return": [0.01] * len(dates),
    }).to_csv(tmp_path / "returns.csv", index=False)
    pd.DataFrame({
        "date": dates,
        "asset": ["A"] * len(dates),
        "characteristic": list(range(len(dates))),
    }).to_csv(tmp_path / "characteristic.csv", index=False)
    panels = {
        "panel_inputs": {
            "returns": {"path": "returns.csv", "survivorship": "corrected"},
            "characteristic": {"path": "characteristic.csv"},
        },
    }
    returns, characteristic = load_cross_sectional_sort_panels(panels, tmp_path)
    assert not returns.data.index.isin(pd.date_range("2024-01-10", "2024-01-12", tz="UTC")).any()
    assert not characteristic.data.index.isin(pd.date_range("2024-01-10", "2024-01-12", tz="UTC")).any()

    pd.DataFrame({
        "event_id": [f"e{i}" for i in range(len(dates))],
        "decision_time": dates,
        "close_time": dates,
        "strike_low": [0.0] * len(dates),
        "strike_high": [1.0] * len(dates),
        "entry_price": [0.5] * len(dates),
        "outcome": [1] * len(dates),
        "underlying": ['{"mu": 0, "sigma": 1}'] * len(dates),
    }).to_csv(tmp_path / "markets.csv", index=False)
    event_panel = load_event_market({"event_market": {"path": "markets.csv"}}, tmp_path)
    assert not event_panel.data["decision_time"].isin(
        pd.date_range("2024-01-10", "2024-01-12", tz="UTC")
    ).any()

    pd.DataFrame({"event_date": dates}).to_csv(tmp_path / "calendar.csv", index=False)
    calendar = load_event_calendar({"event_calendar": {"path": "calendar.csv"}}, tmp_path)
    assert not calendar.dates.isin(pd.date_range("2024-01-10", "2024-01-12", tz="UTC")).any()


def test_forged_or_stripped_authority_cannot_remove_reserve_epochs(monkeypatch):
    """A bare authority is refused; mutable public ``epochs`` is never trusted."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    with pytest.raises(ReserveDataBoundaryError):
        client.fetch_bundle(access=DataAccessAuthority())

    _configure_fixture_sources(monkeypatch)
    stripped = replace(DataAccessAuthority.development(), epochs=())
    bundle = client.fetch_bundle("2024-01-01", "2024-02-09", access=stripped)
    _assert_outside_reserve(bundle.series["btc_price"])


def test_invalid_reserve_json_sentinel_fails_closed_at_fetch(monkeypatch):
    """config's invalid-JSON sentinel is declared policy, never a full-history view."""
    monkeypatch.setenv("PENROSE_CONFIRMATION_RESERVE", "{not-json")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "invalid-reserve", "epochs": [],
    })
    with pytest.raises(ReservePolicyError):
        client.fetch_bundle("2024-01-01", "2024-01-02")
