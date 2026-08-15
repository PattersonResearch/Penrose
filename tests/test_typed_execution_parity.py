from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules.crypto_funding_carry import impl as funding_carry
from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import formulaic_signal, p7_backtest
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.execution_typing import (
    ExecutionCarriers,
    ParsedExecutionReport,
    derive_engine_net,
    parse_execution_report,
)


@dataclass(frozen=True)
class FormulaicParityFixture:
    name: str
    module: formulaic_signal.FormulaicSignalModule
    claim: Claim
    bundle: DataBundle
    cost_frac: float


def _claim(claim_id: str) -> Claim:
    return Claim(
        claim_id=claim_id,
        statement="A declared formulaic signal predicts the bound payoff.",
        mechanism="typed-exec parity fixture",
        scope="unit",
        horizon="daily",
        source_id="typed-exec-s3",
        source_span="typed-exec S3 parity fixture",
        claimed_metric_quote="",
        applicable_strategy_class="formulaic_signal",
    )


def _price_from_returns(ret: np.ndarray, index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(100.0 * np.cumprod(1.0 + ret), index=index)


def _formulaic_fixture(
    name: str,
    trade: pd.Series,
    signal: pd.Series,
    *,
    signal_formula: str = "price(signal)",
    funding: pd.Series | None = None,
    cost_frac: float = 0.0,
) -> FormulaicParityFixture:
    inputs = formulaic_signal.referenced_names(signal_formula) | {"trade"}
    series = {
        "trade": Series("trade", trade, "typed-exec-fixture", "price"),
        "signal": Series("signal", signal, "typed-exec-fixture", "signal"),
    }
    spec = {
        "module_id": f"typed_exec_{name.replace('-', '_')}",
        "strategy_class": "formulaic_signal",
        "claim_type": "formulaic_signal",
        "inputs": sorted(inputs),
        "trade_series": "trade",
        "signal": signal_formula,
        "position_map": "sign",
        "param_grid": {"window": [1]},
    }
    if funding is not None:
        spec["inputs"] = sorted({*spec["inputs"], "funding"})
        spec["funding_pnl_series"] = "funding"
        series["funding"] = Series(
            "funding", funding, "typed-exec-fixture", "fraction"
        )
    claim = _claim(name)
    return FormulaicParityFixture(
        name=name,
        module=formulaic_signal.build_module(spec, claim),
        claim=claim,
        bundle=DataBundle(series=series),
        cost_frac=cost_frac,
    )


def _eval_formulaic_fixtures() -> list[FormulaicParityFixture]:
    fixtures = []

    rng = np.random.default_rng(42)
    n = 8000
    index = pd.date_range("2023-01-01", periods=n, freq="D")
    signal = pd.Series(rng.choice([-1.0, 1.0], size=n), index=index)
    ret = rng.normal(0.0, 0.008, n)
    fixtures.append(
        _formulaic_fixture(
            "formulaic-signal null",
            _price_from_returns(ret, index),
            signal,
        )
    )

    rng = np.random.default_rng(42)
    n = 8000
    index = pd.date_range("2023-01-01", periods=n, freq="D")
    signal = pd.Series(rng.choice([-1.0, 1.0], size=n), index=index)
    ret = rng.normal(0.0, 0.008, n)
    ret[1:] += 0.0012 * signal.to_numpy()[:-1]
    fixtures.append(
        _formulaic_fixture(
            "formulaic-signal real",
            _price_from_returns(ret, index),
            signal,
        )
    )

    rng = np.random.default_rng(42)
    n = 12000
    index = pd.date_range("2023-01-01", periods=n, freq="D")
    signal = pd.Series(rng.choice([-1.0, 1.0], size=n), index=index)
    ret = rng.normal(0.0, 0.008, n)
    cut = int(n * p7_backtest.IS_FRAC)
    ret[1:cut] += 0.0025 * signal.to_numpy()[: cut - 1]
    fixtures.append(
        _formulaic_fixture(
            "formulaic-signal IS-only",
            _price_from_returns(ret, index),
            signal,
        )
    )

    rng = np.random.default_rng(42)
    n = 8000
    index = pd.date_range("2023-01-01", periods=n, freq="D")
    ret = rng.normal(0.0, 0.008, n)
    trade = _price_from_returns(ret, index)
    signal = pd.Series(rng.normal(0.0, 1.0, n), index=index)
    fixtures.append(
        _formulaic_fixture(
            "formulaic-signal lookahead",
            trade,
            signal,
            signal_formula="returns(trade, 1)",
        )
    )
    return fixtures


def _golden_formulaic_fixtures() -> list[FormulaicParityFixture]:
    """Code-complete formulaic golden, including the optional funding adjustment."""

    index = pd.date_range("2024-01-01", periods=8, freq="D")
    return [
        _formulaic_fixture(
            "golden-formulaic-funding-adjusted",
            pd.Series(
                [100.0, 101.0, 99.0, 100.0, 102.0, 101.0, 103.0, 102.0],
                index=index,
            ),
            pd.Series(
                [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
                index=index,
            ),
            funding=pd.Series(
                [0.0, 0.001, 0.002, -0.001, 0.003, 0.0, 0.001, -0.002],
                index=index,
            ),
            cost_frac=0.001,
        )
    ]


PARITY_FIXTURES = _eval_formulaic_fixtures() + _golden_formulaic_fixtures()


def _assert_bit_exact_parity(fixture: FormulaicParityFixture) -> dict:
    module_result = fixture.module.run(
        fixture.bundle, fixture.claim, fixture.cost_frac
    )
    assert module_result.get("ok") is True, module_result.get("reason")
    parsed = parse_execution_report(module_result["execution_report"])
    assert isinstance(parsed, ParsedExecutionReport)
    derivation = derive_engine_net(
        parsed,
        ExecutionCarriers(
            target_position=module_result["target_position"],
            executed_position=module_result["executed_position"],
        ),
        fixture.bundle,
        ResolvedCost(fixture.cost_frac, {}, "test-schedule"),
    )
    assert derivation.failure is None
    assert derivation.engine_net is not None
    engine_values = derivation.engine_net.to_numpy(dtype="float64")
    module_values = module_result["net"].reindex(
        derivation.engine_net.index
    ).to_numpy(dtype="float64")
    assert np.array_equal(engine_values, module_values), {
        "fixture": fixture.name,
        "max_abs_divergence": float(np.nanmax(np.abs(engine_values - module_values))),
        "diverging_rows": int(np.count_nonzero(engine_values != module_values)),
    }
    assert derivation.t001_violation is False
    return module_result


@pytest.mark.parametrize(
    "fixture",
    PARITY_FIXTURES,
    ids=[fixture.name for fixture in PARITY_FIXTURES],
)
def test_formulaic_trusted_lane_is_bit_exact(fixture):
    module_result = _assert_bit_exact_parity(fixture)
    trade_index = fixture.bundle.get("trade").data.index
    expected_index = (
        trade_index.tz_localize("UTC")
        if trade_index.tz is None
        else trade_index.tz_convert("UTC")
    )
    assert module_result["target_position"].index.equals(expected_index)
    assert module_result["executed_position"].index.equals(expected_index)
    assert len(module_result["executed_position"]) > len(module_result["net"])


def test_parity_fixture_list_covers_every_formulaic_eval_case():
    """Fail when eval_suite adds a formulaic case without extending this proof."""

    tree = ast.parse(
        (Path(__file__).parents[1] / "scripts" / "eval_suite.py").read_text(
            encoding="utf-8"
        )
    )
    eval_case_names = {
        node.elts[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Tuple)
        and len(node.elts) == 4
        and isinstance(node.elts[0], ast.Constant)
        and isinstance(node.elts[0].value, str)
        and node.elts[0].value.startswith("formulaic-signal ")
    }
    covered_names = {
        fixture.name
        for fixture in PARITY_FIXTURES
        if fixture.name.startswith("formulaic-signal ")
    }
    assert covered_names == eval_case_names


def test_formulaic_interior_payoff_nan_keeps_full_carrier_parity():
    index = pd.date_range("2024-03-01", periods=9, freq="D", tz="UTC")
    fixture = _formulaic_fixture(
        "interior-payoff-nan",
        pd.Series(
            [100.0, 101.0, 102.0, 101.0, 103.0, 104.0, 102.0, 105.0, 106.0],
            index=index,
        ),
        pd.Series(
            [1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
            index=index,
        ),
        funding=pd.Series(
            [0.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0],
            index=index,
        ),
        cost_frac=0.01,
    )

    module_result = _assert_bit_exact_parity(fixture)
    assert len(module_result["executed_position"]) == len(index)
    assert index[4] not in module_result["net"].index

    # Fact B guard: truncating the carrier first moves the sign-flip cost from
    # the missing-payoff row onto the next scored row and must not match.
    truncated = module_result["position_signed"]
    wrong_turnover = truncated.fillna(0.0).diff().abs().fillna(
        truncated.fillna(0.0).abs()
    )
    wrong_net = (
        truncated * module_result["payoff"] - wrong_turnover * fixture.cost_frac
    ).replace([np.inf, -np.inf], np.nan).dropna()
    assert not np.array_equal(
        module_result["net"].to_numpy(dtype="float64"),
        wrong_net.reindex(module_result["net"].index).to_numpy(dtype="float64"),
    )


def test_funding_carry_remains_legacy_until_its_flip_cost_is_bindable():
    index = pd.date_range("2024-01-01", periods=64, freq="D", tz="UTC")
    funding = pd.Series(
        np.resize(np.array([0.001, -0.001, 0.002, -0.002]), len(index)),
        index=index,
    )
    bundle = DataBundle(
        series={
            "funding_btc": Series(
                "funding_btc", funding, "typed-exec-fixture", "fraction"
            )
        }
    )
    claim = _claim("funding-carry-legacy")
    claim.applicable_strategy_class = "crypto-funding-carry"

    module_result = funding_carry.run(bundle, claim, 0.001)

    assert module_result.get("ok") is True
    assert "execution_report" not in module_result
    assert "target_position" not in module_result
    assert "executed_position" not in module_result
