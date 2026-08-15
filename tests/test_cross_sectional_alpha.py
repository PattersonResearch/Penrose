import numpy as np
import pandas as pd
import pytest

from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import cross_sectional_alpha, fidelity, run as runmod


COINS = ("btc", "eth", "sol", "bnb", "xrp", "doge")


def _claim() -> Claim:
    return Claim(
        claim_id="wq-test",
        statement="WorldQuant formulaic alpha over six crypto perps.",
        mechanism="cross-sectional formulaic alpha",
        scope="crypto perps",
        horizon="daily",
        source_id="test",
        source_span="",
        claimed_metric_quote="net edge",
        applicable_strategy_class="cross_sectional_alpha",
    )


def _bundle(n: int = 90, *, include_cap: bool = False) -> DataBundle:
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    series = {}
    for j, coin in enumerate(COINS):
        ret = 0.001 * np.sin(np.arange(n) / 5.0 + j) + 0.0002 * (j - 2)
        close = pd.Series(100.0 + j * 10.0, index=idx) * (1.0 + pd.Series(ret, index=idx)).cumprod()
        open_ = close.shift(1).fillna(close.iloc[0] * 0.999)
        high = pd.concat([open_, close], axis=1).max(axis=1) * 1.002
        low = pd.concat([open_, close], axis=1).min(axis=1) * 0.998
        volume = pd.Series(1000.0 + 50.0 * j + np.arange(n), index=idx)
        series[f"{coin}_perp_open_daily_5y"] = Series(f"{coin}_perp_open_daily_5y", open_, "unit", "usd")
        series[f"{coin}_perp_high_daily_5y"] = Series(f"{coin}_perp_high_daily_5y", high, "unit", "usd")
        series[f"{coin}_perp_low_daily_5y"] = Series(f"{coin}_perp_low_daily_5y", low, "unit", "usd")
        series[f"{coin}_perp_close_daily_5y"] = Series(f"{coin}_perp_close_daily_5y", close, "unit", "usd")
        series[f"{coin}_perp_volume_daily"] = Series(f"{coin}_perp_volume_daily", volume, "unit", "contracts")
    if include_cap:
        for j, coin in enumerate(COINS):
            series[f"crypto_{coin}_mktcap"] = Series(
                f"crypto_{coin}_mktcap",
                pd.Series(1e9 * (j + 1), index=idx),
                "unit",
                "usd",
            )
    return DataBundle(series=series)


def _spec(formula: str) -> dict:
    return {
        "module_id": "unit_cross_sectional_alpha",
        "strategy_class": "cross_sectional_alpha",
        "claim_type": "cross_sectional_alpha",
        "formula": formula,
        "universe": list(COINS),
    }


@pytest.mark.parametrize(
    "formula",
    [
        "rank((close - open) / open)",
        "(-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))",
        "((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 20)) * sign(delta(close, 7))) : (-1 * 1))",
    ],
)
def test_cross_sectional_alpha_runs_representative_formulas_end_to_end(formula):
    module = cross_sectional_alpha.build_module(_spec(formula), _claim())
    out = module.run(_bundle(120), _claim(), 0.0008)

    assert out["ok"] is True
    # bars_per_year is derived from the bar cadence (M1 fix): the daily 24/7 crypto fixture annualizes
    # to ~365 (exact value varies with warmup drop per formula), not the old hardcoded equity 252.
    assert out["bars_per_year"] > 300.0 and out["bars_per_year"] != 252.0
    assert len(out["net"]) > 0
    assert out["positions"].index.equals(out["net"].index)
    assert np.allclose(out["positions"].sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert (out["positions"].abs().sum(axis=1) <= 1.0 + 1e-12).all()


def test_cross_sectional_alpha_missing_cap_is_graceful_needs_data():
    module = cross_sectional_alpha.build_module(_spec("rank(returns * cap)"), _claim())
    out = module.run(_bundle(80), _claim(), 0.0)

    assert out["ok"] is False
    assert out["reason"].startswith("data_unavailable:")
    assert "cap:" in out["reason"]
    assert "bnb=crypto_bnb_mktcap" in out["reason"]


def test_cross_sectional_alpha_rejects_indneutralize_at_parse_time():
    with pytest.raises(cross_sectional_alpha.CrossSectionalAlphaError, match="indneutralize"):
        cross_sectional_alpha.validate_formula("indneutralize(close, IndClass.subindustry)")


def test_cross_sectional_alpha_structural_one_bar_lag():
    spec = _spec("rank(returns)")
    module = cross_sectional_alpha.build_module(spec, _claim())
    out = module.run(_bundle(50), _claim(), 0.0)

    fields = cross_sectional_alpha.referenced_fields(spec["formula"])
    env, missing, _ = cross_sectional_alpha._build_env(spec, _bundle(50), fields)
    assert missing == []
    alpha = cross_sectional_alpha.compute_alpha(spec["formula"], env)
    target = cross_sectional_alpha.dollar_neutral_positions(alpha)
    expected = target.shift(1).fillna(0.0).reindex(out["positions"].index)
    pd.testing.assert_frame_equal(out["positions"], expected)


def test_cross_sectional_alpha_fidelity_backstop(monkeypatch):
    def false_unfaithful(*args, **kwargs):
        del args, kwargs
        response = type("Response", (), {"independent_verifier": True})()
        return ({
            "faithful": False,
            "confidence": 0.99,
            "divergences": ["deterministic spec-only module"],
            "note": "structural false positive",
        }, response)

    spec = _spec("rank(close)")
    monkeypatch.setattr(fidelity.llm, "call_json", false_unfaithful)

    out = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}", spec=spec)

    assert out["faithful"] is True
    assert out["cross_sectional_alpha_fidelity_override"] == "deterministic_formula_structural"
    assert runmod._missing_spec_inputs_from_bundle(spec, _bundle(20)) == []


def test_decay_linear_weights_most_recent_highest():
    # H1 regression: decay_linear must weight the NEWEST sample highest (weights 1..n ascending on a
    # chronological window), not reversed. For [1,2,3,4] the weighted mean is (1+4+9+16)/10 = 3.0;
    # the old reversed weighting gave 2.0.
    import numpy as np
    from penrose.pipeline.cross_sectional_alpha import _decay
    assert abs(_decay(np.array([1.0, 2.0, 3.0, 4.0])) - 3.0) < 1e-9
    # a flat series decays to itself
    assert abs(_decay(np.array([5.0, 5.0, 5.0])) - 5.0) < 1e-9


def test_ts_argmax_convention():
    # MED-1 regression: pin the ts_argmax/ts_argmin index convention (0 = oldest bar in the window,
    # d-1 = today). A reflection here would sign-flip every argmax/argmin alpha.
    import numpy as np
    from penrose.pipeline.cross_sectional_alpha import _arg_extreme
    assert _arg_extreme(np.array([5.0, 1.0, 2.0, 3.0]), "max") == 0.0   # oldest is the max -> 0
    assert _arg_extreme(np.array([1.0, 2.0, 3.0, 5.0]), "max") == 3.0   # today is the max -> d-1
    assert _arg_extreme(np.array([9.0, 2.0, 3.0, 1.0]), "min") == 3.0   # today is the min -> d-1
