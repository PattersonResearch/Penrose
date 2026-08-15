"""Deterministic venue-aware Series binding checks."""

import json

import numpy as np
import pandas as pd

from penrose.brain import Claim, Decision
from penrose.data.contract import DataBundle, Series
from penrose.data.venue import (
    cross_venue_funding_price_binding,
    venue_of,
)
from penrose.pipeline import run as runmod


def _series(name: str, provenance: str | None) -> Series:
    index = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
    return Series(name, pd.Series(np.linspace(1.0, 2.0, len(index)), index=index), provenance, "unit")


def test_venue_of_normalizes_exchange_prefix_and_derived_tokens():
    assert venue_of("okx-swap") == "okx"
    assert venue_of("okx-swap-derived") == "okx"
    assert venue_of("binance-funding") == "binance"
    assert venue_of("") is None
    assert venue_of(None) is None


def test_cross_venue_detector_blocks_only_proven_cross_venue_pairs():
    funding = _series("funding_btc_native_5y", "binance-funding")
    okx_price = _series("btc_perp_close_daily_5y", "okx-swap")
    okx_funding = _series("funding_btc_native_5y", "okx-funding")

    assert cross_venue_funding_price_binding({funding.name: funding, okx_price.name: okx_price}) is True
    assert cross_venue_funding_price_binding({okx_funding.name: okx_funding, okx_price.name: okx_price}) is False
    assert cross_venue_funding_price_binding({
        funding.name: _series(funding.name, ""),
        okx_price.name: okx_price,
    }) is False


class _BindingModule:
    __module_id__ = "venue-binding-test-module"
    __strategy_class__ = "venue-binding-test"
    __auto_generated__ = False
    __file__ = __file__

    def run(self, bundle, _claim, _cost_frac):
        index = bundle.get("btc_perp_close_daily_5y").data.index
        net = pd.Series(np.zeros(len(index)), index=index)
        return {
            "ok": True,
            "net": net,
            "positions": pd.Series(1.0, index=index),
            "bars_per_year": 365.0,
        }


def _claim(statement: str, mechanism: str = "funding carry") -> Claim:
    claim = Claim(
        claim_id="venue-binding-c1",
        statement=statement,
        mechanism=mechanism,
        scope="BTC perpetuals",
        horizon="next day",
        source_id="venue-binding-paper",
        source_span=statement,
        claimed_metric_quote="",
        applicable_strategy_class="venue-binding-test",
    )
    # Use the deterministic provided-series executor as the offline backtest harness. The
    # venue check itself still receives the funding/price strategy-shaped spec below.
    claim.resolved_claim_type = "provided_series_statistic"
    return claim


def _bundle(funding_provenance: str, price_provenance: str) -> DataBundle:
    return DataBundle(series={
        "funding_btc_native_5y": _series("funding_btc_native_5y", funding_provenance),
        "btc_perp_close_daily_5y": _series("btc_perp_close_daily_5y", price_provenance),
    })


def _run_binding_case(tmp_path, monkeypatch, claim: Claim, bundle: DataBundle):
    paper = tmp_path / "venue-binding-paper.md"
    paper.write_text(claim.statement)
    spec = {
        "module_id": "venue-binding-test-spec",
        "strategy_class": "venue-binding-test",
        "claim_type": "provided_series_statistic",
        "inputs": ["funding_btc_native_5y", "btc_perp_close_daily_5y"],
        "signal_logic": "funding signal applied to perp returns",
        "kill_criterion": "signal fails",
        "unknowns": [],
    }
    p7_calls = []

    monkeypatch.setattr(runmod, "REGISTRY", {})
    monkeypatch.setattr(runmod, "_REGISTRY_ALIAS_OWNERS", {})
    monkeypatch.setattr(runmod, "_REGISTRY_CANONICAL_OWNERS", {})
    monkeypatch.setattr(runmod, "_REGISTRY_CANONICAL_MODULES", {})
    monkeypatch.setattr(runmod, "_register_known_modules", lambda: None)
    monkeypatch.setattr(runmod.extract, "classify_claim_stub",
                        lambda _claim: {"killed": False, "reason": None, "note": ""})
    monkeypatch.setattr(runmod.stages, "p5_dedup",
                        lambda _claim, _reader: {"killed": False, "reason": None, "note": ""})
    monkeypatch.setattr(runmod.spec_gen, "generate_spec",
                        lambda *_args, **_kwargs: dict(spec))
    monkeypatch.setattr(runmod.provided_series, "build_module",
                        lambda *_args, **_kwargs: _BindingModule())
    monkeypatch.setattr(runmod.config, "FIDELITY_CHECK", False)
    monkeypatch.setattr(runmod, "write_report", lambda *_args, **_kwargs: tmp_path / "report.md")
    monkeypatch.setattr(runmod, "_write_live", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runmod.charts, "render_backtest_chart", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(runmod.stages, "propose_principle", lambda _decisions: None)
    monkeypatch.setattr(
        runmod,
        "_maybe_consult_holdout",
        lambda _claim, _bt, _mres, decision, _synthetic, **kwargs: (decision, {}),
    )

    def fake_backtest(*_args, **_kwargs):
        p7_calls.append(True)
        index = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
        return {
            "bars_per_year": 365.0,
            "n_oos": 120,
            "psr": 0.0,
            "dsr": 0.0,
            "edge_t": 0.0,
            "three_fold": {"consistent": False, "folds": []},
        }

    monkeypatch.setattr(runmod.p7_backtest, "run_backtest", fake_backtest)
    monkeypatch.setattr(
        runmod.stages,
        "p8_verdict",
        lambda claim, _bt, _holdout, _synthetic, *, module=None, trace=None: Decision(
            decision_id=f"{claim.claim_id}-d1",
            claim_id=claim.claim_id,
            verdict="watch",
            kill_reason=None,
            rationale="fixture",
            metrics={},
        ),
    )
    out = runmod.run_source(
        paper,
        use_llm=False,
        claims_override=[claim],
        bundle_override=bundle,
        force=True,
        max_claim_workers=1,
    )
    return out, p7_calls


def test_cross_venue_binding_routes_to_review_before_backtest(tmp_path, monkeypatch):
    out, p7_calls = _run_binding_case(
        tmp_path,
        monkeypatch,
        _claim("Elevated BTC funding predicts lower next-day BTC perp returns."),
        _bundle("binance-funding", "okx-swap"),
    )

    assert out["decisions"] == [{
        "claim_id": "venue-binding-c1",
        "verdict": "needs_review",
        "execution_evidence": "modeled",
        "kill_reason": None,
    }]
    assert p7_calls == []
    rec = out["claims"][0]
    assert rec["stages"]["P6_data_binding"]["blocked"] is True
    assert rec["stages"]["P6_data_binding"]["funding_venue"] == "binance"
    assert rec["stages"]["P6_data_binding"]["price_venue"] == "okx"
    with open(out["audit_path"], encoding="utf-8") as audit_file:
        audit_stages = {
            json.loads(line).get("stage")
            for line in audit_file
            if line.strip()
        }
    assert "P6_data_binding" in audit_stages
    decision = json.loads(runmod.config.DECISIONS_LOG.read_text().splitlines()[-1])
    assert "funding_btc_native_5y" in decision["rationale"]
    assert "btc_perp_close_daily_5y" in decision["rationale"]
    assert "'binance'" in decision["rationale"]
    assert "'okx'" in decision["rationale"]


def test_same_venue_binding_proceeds_to_backtest(tmp_path, monkeypatch):
    out, p7_calls = _run_binding_case(
        tmp_path,
        monkeypatch,
        _claim("Elevated BTC funding predicts lower next-day BTC perp returns."),
        _bundle("okx-funding", "okx-swap"),
    )

    assert out["decisions"][0]["verdict"] == "watch"
    assert p7_calls == [True]


def test_explicit_cross_venue_basis_claim_is_exempt(tmp_path, monkeypatch):
    out, p7_calls = _run_binding_case(
        tmp_path,
        monkeypatch,
        _claim(
            "The cross-venue funding basis between Binance and OKX predicts the next-day spread.",
            mechanism="study the cross-exchange spread between Binance and OKX",
        ),
        _bundle("binance-funding", "okx-swap"),
    )

    assert out["decisions"][0]["verdict"] == "watch"
    assert p7_calls == [True]
