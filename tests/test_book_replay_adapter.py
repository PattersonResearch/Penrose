from __future__ import annotations

from copy import deepcopy

import pytest

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import stages
from penrose.pipeline.execution_realism import (
    BOOK_REPLAY_LIMITATION,
    BookReplayAdapter,
    book_snapshot_content_hash,
)


def _claim(claim_id: str) -> Claim:
    return Claim(
        claim_id=claim_id,
        statement="A frozen binary tail-fade survives the statistical gates.",
        mechanism="Fade binary-market tails at the entry-time book.",
        scope="Kalshi weather markets",
        horizon="near-close",
        source_id="book-replay-fixture",
        source_span="A frozen binary tail-fade survives the statistical gates.",
        claimed_metric_quote="",
    )


def _survivor_backtest(**changes) -> dict:
    backtest = {
        "psr": 0.99,
        "dsr": 0.99,
        "edge_t": 3.0,
        "n_oos": 1200,
        "n_trials": 3,
        "oos_sharpe": 2.0,
        "bars_per_year": 252.0,
        "three_fold": {"folds": [1.2, 1.3, 1.1], "consistent": True},
        "capacity_usd": 1_000_000,
        "bootstrap": {},
        "permutation": {},
        "regime": {},
        "availability": {
            "status": "proxy_passed",
            "availability_unverified": False,
            "hazard": None,
            "reasons": [],
        },
    }
    backtest.update(changes)
    return backtest


_HOLDOUT = {"holdout_sharpe": 1.0, "holdout_psr": 0.99}


def _weather_fade_fixture() -> tuple[list[dict], list[dict]]:
    entries = []
    books = []
    # Twenty-five cheap tails would each win about 4.7c under unlimited midpoint
    # fills, but their YES side is empty: buying NO cannot cross.
    for number in range(25):
        ticker = f"KXHIGH-CHEAP-{number:02d}"
        entries.append({
            "entry_id": f"cheap-{number:02d}",
            "ticker": ticker,
            "entry_time": "2026-07-12T15:59:00Z",
            "close_time": "2026-07-12T16:00:00Z",
            "intended_size": 100,
            "outcome": "no",
            "proxy_cost_upper_per_unit": 0.005,
        })
        books.append({
            "ticker": ticker,
            "snapshot_time": "2026-07-12T15:59:00Z",
            "close_time": "2026-07-12T16:00:00Z",
            "yes_bid": 0.04,
            "yes_ask": 0.06,
            "side": "no",
            "price": 0.94,
            "qty": 500,
            "volume": 0,
        })

    # The rich-tail loss has only five crossable contracts, at 98c rather than
    # the idealized 95c. It is the only executable opportunity in the fixture.
    entries.append({
        "entry_id": "rich-thin",
        "ticker": "KXHIGH-RICH",
        "entry_time": "2026-07-12T15:59:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "intended_size": 100,
        "outcome": "no",
        "proxy_cost_upper_per_unit": 0.01,
    })
    books.append({
        "ticker": "KXHIGH-RICH",
        "snapshot_time": "2026-07-12T15:59:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "yes_bid": 0.94,
        "yes_ask": 0.96,
        "side": "no",
        "price": 0.02,
        "qty": 5,
        "volume": 5,
    })
    return entries, books


def test_weather_fade_books_are_decisive_negative_and_kill_a_survivor():
    entries, books = _weather_fade_fixture()
    adapter = BookReplayAdapter()
    frozen = adapter.freeze(
        entries,
        frozen_at="2026-07-01T00:00:00Z",
        strategy_id="kalshi-weather-tail-fade",
    )
    book_hash = book_snapshot_content_hash(books)

    empty_only_frozen = adapter.freeze(
        entries[:1],
        frozen_at="2026-07-01T00:00:00Z",
        strategy_id="kalshi-weather-empty-side",
    )
    empty_only_books = books[:1]
    empty_only = adapter.replay(
        empty_only_frozen,
        empty_only_books,
        expected_snapshot_sha256=book_snapshot_content_hash(empty_only_books),
    )

    backtest = adapter.apply(
        _survivor_backtest(), frozen, books,
        expected_snapshot_sha256=book_hash,
    )
    replay = backtest["book_replay"]
    decision = stages.p8_verdict(
        _claim("weather-fade-negative"), backtest, _HOLDOUT, synthetic=False,
    )

    assert replay["book_snapshot_sha256"] == book_hash
    assert replay["idealized_mean_net_per_unit"] == pytest.approx(0.0082134615)
    assert replay["realistic_mean_net_per_filled_unit"] < 0.0
    assert replay["fill_rate"] == pytest.approx(1 / 26)
    assert replay["partial_fill_rate"] == pytest.approx(1 / 26)
    assert replay["empty_side_frequency"] == pytest.approx(25 / 26)
    assert replay["calibration"]["empty_side_frequency"] == pytest.approx(25 / 26)
    assert replay["decisive_negative"] is True
    assert replay["decisive_negative_reason"] == "negative_executable_edge"
    assert decision.verdict == "kill"
    assert decision.kill_reason == "execution_infeasible"
    assert decision.execution_evidence == "replayed"
    assert BOOK_REPLAY_LIMITATION in decision.rationale
    assert empty_only["decisive_negative_reason"] == "no_fillable_opportunity"
    assert adapter.replay(
        frozen, books, expected_snapshot_sha256=book_hash,
    ) == replay


def test_positive_executable_edge_is_replayed_but_never_lifted_above_watch():
    entries = [{
        "entry_id": "rich-winner",
        "ticker": "KXHIGH-POSITIVE",
        "entry_time": "2026-07-12T14:00:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "intended_size": 10,
        "outcome": "yes",
        "proxy_cost_upper_per_unit": 0.01,
    }]
    books = [{
        "ticker": "KXHIGH-POSITIVE",
        "snapshot_time": "2026-07-12T14:00:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "yes_bid": 0.94,
        "yes_ask": 0.96,
        "side": "no",
        "price": 0.04,
        "qty": 20,
        "volume": 100,
    }, {
        # A later, opposite signal must not alter the entry-time side.
        "ticker": "KXHIGH-POSITIVE",
        "snapshot_time": "2026-07-12T15:00:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "yes_bid": 0.04,
        "yes_ask": 0.06,
        "side": "yes",
        "price": 0.04,
        "qty": 100,
        "volume": 200,
    }]
    adapter = BookReplayAdapter()
    frozen = adapter.freeze(entries, frozen_at="2026-07-01T00:00:00Z")
    backtest = adapter.apply(
        _survivor_backtest(), frozen, books,
        expected_snapshot_sha256=book_snapshot_content_hash(books),
    )

    decision = stages.p8_verdict(
        _claim("book-positive"), backtest, _HOLDOUT, synthetic=False,
    )

    assert backtest["book_replay"]["decisive_negative"] is False
    assert backtest["book_replay"]["realistic_mean_net_per_filled_unit"] > 0.0
    assert backtest["book_replay"]["entries"][0]["tail"] == "rich"
    assert decision.execution_evidence == "replayed"
    assert decision.verdict == "watch"
    assert decision.kill_reason is None


def test_no_market_book_data_is_a_true_no_op_and_stays_modeled():
    entries = [{
        "entry_id": "missing",
        "ticker": "KXHIGH-NO-CAPTURE",
        "entry_time": "2026-07-12T14:00:00Z",
        "intended_size": 10,
        "outcome": "yes",
    }]
    unrelated_books = [{
        "ticker": "SOME-OTHER-MARKET",
        "snapshot_time": "2026-07-12T14:00:00Z",
        "yes_bid": 0.94,
        "yes_ask": 0.96,
        "side": "no",
        "price": 0.04,
        "qty": 20,
    }]
    adapter = BookReplayAdapter()
    frozen = adapter.freeze(entries, frozen_at="2026-07-01T00:00:00Z")
    original = _survivor_backtest()

    backtest = adapter.apply(
        original, frozen, unrelated_books,
        # No pin is required when there is no entry-time capture for the market.
        expected_snapshot_sha256=None,
    )
    decision = stages.p8_verdict(
        _claim("book-absent"), backtest, _HOLDOUT, synthetic=False,
    )

    assert backtest == original
    assert "book_replay" not in backtest
    assert decision.execution_evidence == "modeled"
    assert decision.verdict == "watch"
    assert decision.kill_reason is None


def test_proxy_calibration_reports_underestimation_without_mutating_config():
    entries = [{
        "entry_id": "calibration",
        "ticker": "KXHIGH-CALIBRATION",
        "entry_time": "2026-07-12T14:00:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "intended_size": 10,
        "outcome": "yes",
    }]
    books = [{
        "ticker": "KXHIGH-CALIBRATION",
        "snapshot_time": "2026-07-12T14:00:00Z",
        "close_time": "2026-07-12T16:00:00Z",
        "yes_bid": 0.94,
        "yes_ask": 0.96,
        "side": "no",
        "price": 0.03,
        "qty": 4,
        "volume": 50,
    }]
    adapter = BookReplayAdapter()
    frozen = adapter.freeze(entries, frozen_at="2026-07-01T00:00:00Z")
    config_before = deepcopy(config.COST_SENSITIVITY_GATE)
    book_hash = book_snapshot_content_hash(books)

    replay = adapter.apply(
        _survivor_backtest(cost_sensitivity={"cost_upper_bound_frac": 0.005}),
        frozen,
        books,
        expected_snapshot_sha256=book_hash,
    )["book_replay"]
    calibration = replay["calibration"]
    comparison = calibration["actual_vs_predicted_spread_toll"]

    assert replay[
        "spread_toll_realistic_minus_idealized_net_per_filled_unit"
    ] == pytest.approx(-0.018712)
    assert comparison["mean_actual_spread_cost_per_unit"] == pytest.approx(0.018712)
    assert comparison[
        "mean_actual_realistic_minus_idealized_net_per_unit"
    ] == pytest.approx(-0.018712)
    assert comparison["mean_predicted_spread_cost_per_unit"] == 0.005
    assert comparison["mean_proxy_underestimation_per_unit"] == pytest.approx(0.013712)
    assert calibration["proxy_underestimation_distribution"]["p95"] == pytest.approx(0.013712)
    assert calibration["fill_rate"] == 1.0
    assert calibration["partial_fill_rate"] == 1.0
    assert calibration["empty_side_frequency"] == 0.0
    assert calibration["fill_rate_by_time_to_close"][0]["bucket"] == "<=1d"
    assert calibration["fill_rate_by_volume"][0]["bucket"] == "<=100"
    assert calibration["fill_rate_by_size"][0]["bucket"] == "<=10"
    assert calibration["configuration_action"] == "none_human_calibration_required"
    assert config.COST_SENSITIVITY_GATE == config_before

    changed_books = deepcopy(books)
    changed_books[0]["qty"] = 5
    with pytest.raises(ValueError, match="content hash mismatch"):
        adapter.replay(
            frozen, changed_books, expected_snapshot_sha256=book_hash,
        )
