"""Strict OHLCV sibling-scope classifier regressions."""
from __future__ import annotations

import copy

import pytest

from penrose.pipeline import sibling_scope, spec_gen


def _identity(
    *,
    entity: str = "sp500",
    field: str = "close",
    instrument: str = "etf",
    frequency: str = "daily",
    adjustment: str = "split_div_adj",
    venue: str = "tiingo",
    currency: str = "usd",
    point_in_time: str = "revised",
) -> dict:
    return {
        "entity": entity,
        "instrument": instrument,
        "field": field,
        "frequency": frequency,
        "adjustment": adjustment,
        "venue": venue,
        "currency": currency,
        "point_in_time": point_in_time,
    }


def _entry(key: str, **identity_updates) -> dict:
    identity = _identity()
    identity.update(identity_updates)
    return {"key": key, "identity": identity}


def _snapshot(*entries: dict) -> dict:
    return {"hash": "frozen-catalog-sha256", "entries": list(entries)}


def test_spy_high_is_eligible_exact_structured_identity_sibling():
    snapshot = _snapshot(
        {
            "key": "equity_spy",
            "identity": _identity(
                entity="SPDR S&P 500 ETF Trust",
                frequency="1d",
                adjustment="total_return_adjusted",
            ),
        },
        _entry("equity_spy_high", field="high"),
    )

    result = sibling_scope.classify_undeclared_reads(
        {"equity_spy_high"}, {"equity_spy"}, snapshot
    )

    assert result == {
        "eligible": True,
        "rows": [
            {
                "undeclared_key": "equity_spy_high",
                "matched_declared_key": "equity_spy",
                "undeclared_identity": _identity(field="high"),
                "declared_identity": _identity(),
                "field_transition": "close->high",
                "eligible": True,
                "reason": "exact_declared_ohlcv_sibling",
            }
        ],
        "reason": "all_undeclared_reads_are_exact_ohlcv_siblings",
    }
    assert sibling_scope.IDENTITY_CANONICALIZER_VERSION == (
        spec_gen.IDENTITY_CANONICALIZER_VERSION
    )


def test_different_instrument_is_ineligible():
    snapshot = _snapshot(
        _entry("equity_spy"),
        _entry("equity_qqq_high", entity="nasdaq100", field="high"),
    )

    result = sibling_scope.classify_undeclared_reads(
        ["equity_qqq_high"], ["equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["eligible"] is False
    assert result["rows"][0]["reason"] == "no_exact_declared_ohlcv_sibling"
    assert result["rows"][0]["matched_declared_key"] is None


def test_undeclared_catalog_entry_without_identity_is_ineligible():
    snapshot = _snapshot(_entry("equity_spy"), {"key": "vendor_exotic"})

    result = sibling_scope.classify_undeclared_reads(
        ["vendor_exotic"], ["equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["undeclared_identity"] is None
    assert result["rows"][0]["reason"] == "undeclared_catalog_identity_missing"


@pytest.mark.parametrize(
    ("dimension", "different_value"),
    [
        ("venue", "nasdaq"),
        ("adjustment", "unadjusted"),
        ("currency", "eur"),
    ],
)
def test_secondary_identity_difference_is_ineligible(dimension, different_value):
    snapshot = _snapshot(
        _entry("equity_spy"),
        _entry("equity_spy_high", field="high", **{dimension: different_value}),
    )

    result = sibling_scope.classify_undeclared_reads(
        ["equity_spy_high"], ["equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["reason"] == "no_exact_declared_ohlcv_sibling"


def test_optional_dimension_must_be_exactly_absent_on_both_sides():
    declared = _entry("equity_spy")
    declared["identity"].pop("venue")
    snapshot = _snapshot(declared, _entry("equity_spy_high", field="high"))

    result = sibling_scope.classify_undeclared_reads(
        ["equity_spy_high"], ["equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["reason"] == "no_exact_declared_ohlcv_sibling"


def test_mixed_set_is_all_or_nothing_with_sorted_evidence_rows():
    snapshot = _snapshot(
        _entry("equity_spy"),
        _entry("equity_spy_high", field="high"),
        _entry("equity_qqq_high", entity="nasdaq100", field="high"),
    )

    result = sibling_scope.classify_undeclared_reads(
        {"equity_spy_high", "equity_qqq_high"}, {"equity_spy"}, snapshot
    )

    assert result["eligible"] is False
    assert [row["undeclared_key"] for row in result["rows"]] == [
        "equity_qqq_high",
        "equity_spy_high",
    ]
    assert [row["eligible"] for row in result["rows"]] == [False, True]
    assert result["reason"] == (
        "one_or_more_undeclared_reads_are_not_exact_ohlcv_siblings"
    )


@pytest.mark.parametrize("field", ["open_interest", "iv"])
def test_non_ohlcv_undeclared_field_is_ineligible(field):
    snapshot = _snapshot(
        _entry("equity_spy"),
        _entry(f"equity_spy_{field}", field=field),
    )

    result = sibling_scope.classify_undeclared_reads(
        [f"equity_spy_{field}"], ["equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["reason"] == "undeclared_field_not_ohlcv"


def test_identical_inputs_produce_identical_rows_without_mutating_snapshot():
    snapshot = _snapshot(
        _entry("equity_spy"),
        _entry("equity_spy_volume", field="volume"),
        _entry("equity_spy_high", field="high"),
    )
    before = copy.deepcopy(snapshot)

    first = sibling_scope.classify_undeclared_reads(
        ["equity_spy_volume", "equity_spy_high"], ["equity_spy"], snapshot
    )
    second = sibling_scope.classify_undeclared_reads(
        ["equity_spy_volume", "equity_spy_high"], ["equity_spy"], snapshot
    )

    assert first == second
    assert first["rows"] == second["rows"]
    assert snapshot == before


def test_non_ohlcv_declared_key_cannot_be_sibling_parent():
    snapshot = _snapshot(
        _entry("equity_spy_open_interest", field="open_interest"),
        _entry("equity_spy_high", field="high"),
    )

    result = sibling_scope.classify_undeclared_reads(
        ["equity_spy_high"], ["equity_spy_open_interest"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["reason"] == "no_exact_declared_ohlcv_sibling"


@pytest.mark.parametrize(
    "snapshot",
    [
        None,
        {},
        {"entries": "not-a-list"},
        {"entries": [{"key": "equity_spy", "identity": "not-structured"}]},
        {"entries": [{"key": "equity_spy"}, {"key": "equity_spy"}]},
    ],
)
def test_malformed_or_ambiguous_catalog_snapshot_fails_closed(snapshot):
    result = sibling_scope.classify_undeclared_reads(
        ["equity_spy_high"], ["equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"] == [
        {
            "undeclared_key": "equity_spy_high",
            "matched_declared_key": None,
            "undeclared_identity": None,
            "declared_identity": None,
            "field_transition": None,
            "eligible": False,
            "reason": result["reason"],
        }
    ]


def test_multiple_declared_sibling_parents_are_ambiguous_and_fail_closed():
    snapshot = _snapshot(
        _entry("equity_spy"),
        _entry("equity_spy_open", field="open"),
        _entry("equity_spy_high", field="high"),
    )

    result = sibling_scope.classify_undeclared_reads(
        ["equity_spy_high"], ["equity_spy_open", "equity_spy"], snapshot
    )

    assert result["eligible"] is False
    assert result["rows"][0]["reason"] == "ambiguous_declared_ohlcv_sibling"
    assert result["rows"][0]["matched_declared_key"] is None
