from __future__ import annotations

import numpy as np
import pandas as pd

from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import cross_sectional_alpha
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.execution_typing import (
    ExecutionCarriers,
    ParsedExecutionReport,
    derive_engine_net,
    parse_execution_report,
    resolve_typed_authority,
)


ASSETS = ("sol", "btc", "eth", "xrp")


def _claim() -> Claim:
    return Claim(
        claim_id="typed-matrix-parity",
        statement="A declared cross-sectional signal predicts relative returns.",
        mechanism="typed matrix parity fixture",
        scope="crypto perps",
        horizon="daily",
        source_id="typed-exec-s6",
        source_span="typed execution S6 matrix fixture",
        claimed_metric_quote="",
        applicable_strategy_class="cross_sectional_alpha",
    )


def _bundle(
    *,
    periods: int = 96,
    interior_nan: bool = False,
    dropped_asset: bool = False,
) -> DataBundle:
    index = pd.date_range("2023-01-01", periods=periods, freq="D", tz="UTC")
    series = {}
    for offset, asset in enumerate(ASSETS):
        ret = (
            0.0015 * np.sin(np.arange(periods) / (3.0 + offset))
            + (offset - 1.5) * 0.0002
        )
        close = pd.Series(
            (100.0 + offset * 17.0) * np.cumprod(1.0 + ret),
            index=index,
            dtype="float64",
        )
        if interior_nan and asset == "eth":
            close.iloc[31] = np.nan
        if dropped_asset and asset == "xrp":
            # The zero price makes the following arithmetic return +inf, which
            # the executor replaces with NaN: this asset is dropped from that
            # row's gross sum while the other assets remain scoreable.
            close.iloc[52] = 0.0
        series_name = f"{asset}_perp_close_daily_5y"
        series[series_name] = Series(
            series_name,
            close,
            "typed-exec-matrix-fixture",
            "usd",
        )
    return DataBundle(series=series)


def _spec(*, opted_in: bool = False) -> dict:
    spec = {
        "module_id": "typed_matrix_parity",
        "strategy_class": "cross_sectional_alpha",
        "claim_type": "cross_sectional_alpha",
        "formula": "rank(close)",
        "universe": list(ASSETS),
    }
    if opted_in:
        spec["execution_typing"] = 1
    return spec


def _run_and_derive(
    *,
    interior_nan: bool = False,
    dropped_asset: bool = False,
    cost_frac: float = 0.0008,
    reorder_carriers: bool = False,
):
    spec = _spec()
    bundle = _bundle(
        interior_nan=interior_nan,
        dropped_asset=dropped_asset,
    )
    result = cross_sectional_alpha.build_module(spec, _claim()).run(
        bundle,
        _claim(),
        cost_frac,
    )
    assert result.get("ok") is True, result.get("reason")
    parsed = parse_execution_report(result["execution_report"])
    assert isinstance(parsed, ParsedExecutionReport)
    target = result["target_position"]
    executed = result["executed_position"]
    if reorder_carriers:
        incoming_order = list(reversed(ASSETS))
        target = target.loc[:, incoming_order]
        executed = executed.loc[:, incoming_order]
    derivation = derive_engine_net(
        parsed,
        ExecutionCarriers(
            target_position=target,
            executed_position=executed,
        ),
        bundle,
        ResolvedCost(cost_frac, {}, "test-schedule"),
    )
    return result, derivation, parsed


def _assert_exact(result, derivation) -> None:
    assert derivation.failure is None
    assert derivation.engine_net is not None
    module_values = result["net"].reindex(
        derivation.engine_net.index
    ).to_numpy(dtype="float64")
    engine_values = derivation.engine_net.to_numpy(dtype="float64")
    assert np.array_equal(engine_values, module_values), {
        "max_abs_divergence": float(
            np.nanmax(np.abs(engine_values - module_values))
        ),
        "diverging_rows": int(np.count_nonzero(engine_values != module_values)),
    }


def test_matrix_derivation_is_bit_exact_with_full_index_nan_and_dropped_asset():
    result, derivation, parsed = _run_and_derive(
        interior_nan=True,
        dropped_asset=True,
    )

    _assert_exact(result, derivation)
    assert parsed.asset_columns == ASSETS
    assert derivation.t001_violation is False
    assert len(result["executed_position"]) > len(result["net"])
    assert result["target_position"].index.equals(
        result["executed_position"].index
    )
    assert derivation.engine_positions is not None
    expected_size = result["executed_position"].reindex(
        derivation.engine_net.index
    ).abs().sum(axis=1)
    assert np.array_equal(
        derivation.engine_positions.to_numpy(dtype="float64"),
        expected_size.to_numpy(dtype="float64"),
    )
    concrete_sources = derivation.audit["payoff_source"]["series_sha256s"]
    assert list(concrete_sources) == sorted(
        f"{asset}_perp_close_daily_5y" for asset in ASSETS
    )


def test_matrix_reorders_incoming_carriers_to_declared_asset_order_before_sum():
    result, derivation, parsed = _run_and_derive(reorder_carriers=True)

    _assert_exact(result, derivation)
    assert parsed.asset_columns == ASSETS
    assert list(derivation.payoff.columns) == list(ASSETS)
    assert list(derivation.executed_restricted.columns) == list(ASSETS)


def test_matrix_carrier_column_set_mismatch_fails_closed_for_opted_in_spec():
    spec = _spec(opted_in=True)
    bundle = _bundle()
    result = cross_sectional_alpha.build_module(spec, _claim()).run(
        bundle,
        _claim(),
        0.0008,
    )
    assert result.get("ok") is True
    malformed = dict(result)
    malformed["executed_position"] = result["executed_position"].rename(
        columns={"xrp": "undeclared"}
    )

    resolution = resolve_typed_authority(
        spec,
        malformed,
        bundle,
        ResolvedCost(0.0008, {}, "test-schedule"),
    )

    assert resolution.opted_in is True
    assert resolution.derivation is None
    assert resolution.failure is not None
    assert resolution.failure.code == "carrier_asset_columns_mismatch"
    assert resolution.audit is not None
    assert resolution.audit["authority"] == "module"
    assert resolution.audit["engine_net_available"] is False


def test_clean_opted_in_matrix_flips_to_engine_authority_bit_exactly():
    spec = _spec(opted_in=True)
    bundle = _bundle(interior_nan=True)
    result = cross_sectional_alpha.build_module(spec, _claim()).run(
        bundle,
        _claim(),
        0.0008,
    )
    assert result.get("ok") is True

    resolution = resolve_typed_authority(
        spec,
        result,
        bundle,
        ResolvedCost(0.0008, {}, "test-schedule"),
    )

    assert resolution.failure is None
    assert resolution.derivation is not None
    assert resolution.audit is not None
    assert resolution.audit["authority"] == "engine"
    _assert_exact(result, resolution.derivation)
