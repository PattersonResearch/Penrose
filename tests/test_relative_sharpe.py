import types

import numpy as np
import pandas as pd

from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import fidelity, fidelity_memory, p7_backtest, relative_sharpe, spec_gen
from penrose.pipeline.p1_ingest import IngestedSource


def _claim(statement: str = "candidate has a higher Sharpe ratio than benchmark.") -> Claim:
    return Claim(
        claim_id="relative-sharpe-test",
        statement=statement,
        mechanism="benchmark-relative risk-adjusted return comparison",
        scope="synthetic",
        horizon="daily",
        source_id="test",
        source_span="",
        claimed_metric_quote="Sharpe difference",
        applicable_strategy_class="relative_sharpe",
    )


def _source() -> IngestedSource:
    return IngestedSource(
        source_id="test",
        title="test",
        text="",
        n_pages=1,
        n_chars=0,
        text_sha256="abc",
        injection_flags=[],
    )


def _spec(**overrides) -> dict:
    spec = {
        "module_id": "test_relative_sharpe",
        "strategy_class": "relative_sharpe",
        "claim_type": "relative_sharpe",
        "inputs": ["candidate", "benchmark"],
        "candidate": "candidate",
        "benchmark": "benchmark",
        "estimator": "is_frozen_vol_match",
        "statistic": "sharpe_difference",
        "vol_match_formula": (
            "candidate - (sigma_candidate_is / sigma_benchmark_is) * benchmark"
        ),
        "_llm_mode": "deterministic-template",
    }
    spec.update(overrides)
    return spec


def _bundle(candidate: pd.Series, benchmark: pd.Series) -> DataBundle:
    return DataBundle(series={
        "candidate": Series("candidate", candidate, "test", "return"),
        "benchmark": Series("benchmark", benchmark, "test", "return"),
    })


def test_relative_sharpe_vol_matched_spread_preserves_higher_sharpe_claim():
    n = 200
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    noise = np.tile(np.array([-0.02, 0.02]), n // 2)
    benchmark = pd.Series(0.002 + noise, index=index)
    candidate = pd.Series(0.0015 + 0.25 * noise, index=index)

    # Candidate has lower raw return but higher Sharpe: the naive spread reverses the claim.
    assert float((candidate - benchmark).mean()) < 0.0

    out = relative_sharpe.build_module(_spec(), _claim()).run(
        _bundle(candidate, benchmark), _claim(), 0.0,
    )

    assert out["ok"] is True
    assert out["candidate_sharpe"] > out["benchmark_sharpe"]
    assert out["sharpe_difference"] > 0.0
    assert abs(out["vol_match_ratio"] - 0.25) < 1e-12
    assert float(out["net"].mean()) > 0.0
    assert isinstance(out["positions"], pd.Series)
    assert set(out["positions"].unique()) == {1.0}


def test_relative_sharpe_vol_ratio_is_frozen_on_is_prefix_no_lookahead():
    rng = np.random.default_rng(91)
    n = 400
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    benchmark = pd.Series(rng.normal(0.001, 0.01, n), index=index)
    cut = int(n * p7_backtest.IS_FRAC)
    candidate_a = 0.4 * benchmark + 0.0005
    candidate_b = candidate_a.copy()
    candidate_b.iloc[cut:] = 8.0 * benchmark.iloc[cut:] - 0.03

    module = relative_sharpe.build_module(_spec(), _claim())
    out_a = module.run(_bundle(candidate_a, benchmark), _claim(), 0.0)
    out_b = module.run(_bundle(candidate_b, benchmark), _claim(), 0.0)

    expected = float(candidate_a.iloc[:cut].std(ddof=1) / benchmark.iloc[:cut].std(ddof=1))
    full_sample_leaky = float(candidate_b.std(ddof=1) / benchmark.std(ddof=1))
    assert out_a["ok"] is True and out_b["ok"] is True
    assert abs(out_a["vol_match_ratio"] - expected) < 1e-12
    assert out_b["vol_match_ratio"] == out_a["vol_match_ratio"]
    assert abs(out_b["vol_match_ratio"] - full_sample_leaky) > 1.0


def test_relative_sharpe_classifier_spec_and_structural_fidelity(monkeypatch):
    fake_catalog = types.SimpleNamespace(
        available=lambda: ["candidate_returns", "benchmark_returns"],
    )
    monkeypatch.setattr(spec_gen, "load_catalog_loader", lambda data_dir: fake_catalog)
    claim = _claim(
        "candidate_returns has a higher Sharpe ratio than benchmark_returns."
    )

    assert fidelity_memory.classify_claim_type(claim) == "relative_sharpe"
    assert fidelity_memory.classify_claim_type(
        _claim("Strategy A has a higher risk-adjusted return than benchmark B.")
    ) == "relative_sharpe"
    assert fidelity_memory.classify_claim_type(
        _claim("Strategy A outperforms the benchmark on a risk-adjusted basis.")
    ) == "relative_sharpe"
    spec = spec_gen._relative_sharpe_spec(claim, _source())
    assert spec["inputs"] == ["candidate_returns", "benchmark_returns"]
    assert fidelity._is_deterministic_relative_sharpe_spec(spec) is True

    def false_unfaithful(*args, **kwargs):
        del args, kwargs
        response = type("Response", (), {"independent_verifier": True})()
        return ({
            "faithful": False,
            "confidence": 0.99,
            "divergences": ["spec-only module"],
            "note": "structural false positive",
        }, response)

    monkeypatch.setattr(fidelity.llm, "call_json", false_unfaithful)
    out = fidelity.assess(claim, "def run(bundle, claim, cost): return {}", spec=spec)
    assert out["faithful"] is True
    assert out["relative_sharpe_fidelity_override"] == "deterministic_template_structural"


def test_relative_sharpe_rejects_near_zero_benchmark_volatility():
    index = pd.date_range("2020-01-01", periods=40, freq="D")
    candidate = pd.Series(np.linspace(-0.01, 0.02, 40), index=index)
    benchmark = pd.Series(0.001, index=index)

    out = relative_sharpe.build_module(_spec(), _claim()).run(
        _bundle(candidate, benchmark), _claim(), 0.0,
    )

    assert out == {
        "ok": False,
        "reason": "data_unavailable: near_zero_in_sample_benchmark_volatility",
    }
