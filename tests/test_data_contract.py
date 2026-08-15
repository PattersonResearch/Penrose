from __future__ import annotations

import pandas as pd

from penrose.data.contract import DataBundle, Series


def _series(name: str) -> Series:
    idx = pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True)
    return Series(name, pd.Series([1.0, 2.0], index=idx), "test", "u")


def test_unique_normalized_alias_resolves():
    bundle = DataBundle(series={"us_equity_spy": _series("us_equity_spy")})
    assert bundle.get("us-equity-SPY") is bundle.series["us_equity_spy"]


def test_ambiguous_or_unknown_alias_misses():
    bundle = DataBundle(series={
        "us_equity_spy": _series("us_equity_spy"),
        "spy_equity_us": _series("spy_equity_us"),
    })
    assert bundle.get("us-equity-SPY") is None
    assert bundle.get("us_equity_qqq") is None


def test_cross_bucket_qualifier_sibling_alias_misses():
    bundle = DataBundle(series={
        "us_equity_spy_close": _series("us_equity_spy_close"),
        "us_equity_spy_volume": _series("us_equity_spy_volume"),
    })
    assert bundle.get("us_equity_spy") is None


def test_series_mapping_tracks_value_reads_but_not_key_introspection():
    bundle = DataBundle(series={
        "equity_spy": _series("equity_spy"),
        "rates_fed": _series("rates_fed"),
    })

    bundle.reset_access()
    assert list(bundle.series) == ["equity_spy", "rates_fed"]
    assert list(bundle.series.keys()) == ["equity_spy", "rates_fed"]
    assert "equity_spy" in bundle.series
    assert bundle.access_records() == []

    assert bundle.series["equity_spy"].name == "equity_spy"
    assert bundle.series.get("rates_fed").name == "rates_fed"
    assert bundle.access_records() == [
        {"requested_name": "equity_spy", "resolved_key": "equity_spy"},
        {"requested_name": "rates_fed", "resolved_key": "rates_fed"},
    ]

    bundle.reset_access()
    assert len(list(bundle.series.items())) == 2
    assert len(list(bundle.series.values())) == 2
    assert {row["resolved_key"] for row in bundle.access_records()} == {
        "equity_spy",
        "rates_fed",
    }


def test_bundle_alias_record_is_not_polluted_by_mapping_instrumentation():
    bundle = DataBundle(series={"us_equity_spy": _series("us_equity_spy")})
    bundle.reset_access()

    resolved = bundle.get("us-equity-SPY")

    assert resolved is not None
    assert bundle.access_records() == [
        {"requested_name": "us-equity-SPY", "resolved_key": "us_equity_spy"}
    ]


def test_bundle_internal_inventory_does_not_count_as_consumption():
    bundle = DataBundle(series={"equity_spy": _series("equity_spy")})
    bundle.reset_access()

    assert bundle.provenance_summary()["equity_spy"]["provenance"] == "test"
    assert bundle.any_synthetic() is False
    assert bundle.granularity_warnings() == []
    assert bundle.access_records() == []
