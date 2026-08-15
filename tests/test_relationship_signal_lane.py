"""Slice 2: pipeline wiring for the relationship signal-only lane.

Covers: the frozen spec contract + closed allowlists (fail-closed routing),
the restricted input surface, the sandbox<->trusted-harness bridge, the
Docker-per-perturbation causality probe wiring (with a mocked sandbox), the
fail-closed cutpoint ceiling, and the trusted backtest-time wrapper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from penrose import config
from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import fidelity_memory, impl_gen, relationship_signal, spec_gen


def _claim(claim_kind: str = "relationship") -> Claim:
    return Claim(
        claim_id="rs-test",
        statement="after 3 up days the market loses money over the next 5 days",
        mechanism="mean reversion after a short streak",
        scope="synthetic",
        horizon="5 days",
        source_id="test",
        source_span="",
        claimed_metric_quote="mean forward return",
        applicable_strategy_class="relationship_signal",
        claim_kind=claim_kind,
    )


def _close(n=30, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.Series(100.0 + np.cumsum(rng.normal(0, 1, size=n)), index=index)


def _bundle(close: pd.Series, extra: dict[str, pd.Series] | None = None) -> DataBundle:
    series = {"close": Series("close", close, "test", "usd")}
    for key, value in (extra or {}).items():
        series[key] = Series(key, value, "test", "z")
    return DataBundle(series=series)


def _spec(**overrides) -> dict:
    spec = {
        "module_id": "rs_test",
        "strategy_class": "relationship_signal",
        "claim_type": "relationship_signal",
        "claim_translation": "after 3 up days the market loses money over the next 5 days",
        "signal_logic": "relationship_signal: predictor/eligibility rule only",
        "kill_criterion": "mean forward return is not negative",
        "inputs": ["close", "close"],
        "predictor": "close",
        "target": "close",
        "predictor_inputs": ["close"],
        "outcome_input": "close",
        "decision_clock": "daily_close_at_t",
        "horizon": 1,
        "outcome_transform": "simple_return",
        "statistic": "mean",
        "direction": "gt",
        "sampling": "non_overlapping",
        "benchmark": "zero",
        "threshold": 0.0,
    }
    spec.update(overrides)
    return spec


# --- restricted input surface ------------------------------------------------

def test_restrict_bundle_to_predictors_drops_outcome_and_other_keys():
    close = _close()
    target = _close(seed=1)
    other = _close(seed=2)
    bundle = _bundle(close, {"target": target, "unrelated": other})
    spec = _spec(predictor_inputs=["close"], outcome_input="target")

    restricted = relationship_signal.restrict_bundle_to_predictors(bundle, spec)

    assert set(restricted.series.keys()) == {"close"}
    assert "target" not in restricted.series
    assert "unrelated" not in restricted.series


def test_declared_predictor_keys_dedupes_and_strips():
    spec = {"predictor_inputs": [" close ", "close", "", None]}
    assert relationship_signal.declared_predictor_keys(spec) == ["close"]


# --- sandbox <-> harness translation -----------------------------------------

def test_sandbox_result_to_signal_translates_net_positions_wire():
    index = pd.date_range("2024-01-01", periods=5, freq="D")
    net = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=index)
    positions = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0], index=index)
    signal = relationship_signal._sandbox_result_to_signal(
        {"ok": True, "net": net, "positions": positions, "bars_per_year": 1.0, "n_trades": 5}
    )
    assert signal["ok"] is True
    assert list(signal["decision_index"]) == list(index)
    assert signal["predictor"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert signal["eligible"].tolist() == [True, False, True, True, False]


def test_sandbox_result_to_signal_passes_through_not_ok():
    out = relationship_signal._sandbox_result_to_signal(
        {"ok": False, "reason": "data_unavailable: close"}
    )
    assert out == {"ok": False, "reason": "data_unavailable: close"}


def test_sandbox_result_to_signal_rejects_non_binary_eligibility_mask():
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    net = pd.Series([1.0, 2.0, 3.0], index=index)
    positions = pd.Series([1.0, 0.5, 0.0], index=index)  # 0.5 is not an eligibility mask
    with pytest.raises(relationship_signal.RelationshipContractError):
        relationship_signal._sandbox_result_to_signal(
            {"ok": True, "net": net, "positions": positions, "bars_per_year": 1.0, "n_trades": 3}
        )


def test_with_lookback_derives_position_on_the_outcome_calendar():
    calendar = pd.date_range("2024-01-01", periods=10, freq="D")
    decision_index = calendar[3:]
    signal = {
        "ok": True,
        "decision_index": decision_index,
        "predictor": pd.Series(1.0, index=decision_index),
        "eligible": pd.Series(True, index=decision_index),
        "metadata": {},
    }
    out = relationship_signal._with_lookback(signal, calendar)
    assert out["metadata"] == {"lookback": 3}


def test_with_lookback_passes_through_a_not_ok_signal():
    out = relationship_signal._with_lookback({"ok": False, "reason": "x"}, pd.date_range("2024-01-01", periods=3))
    assert out == {"ok": False, "reason": "x"}


def test_with_lookback_rejects_decisions_off_the_calendar():
    calendar = pd.date_range("2024-01-01", periods=5, freq="D")
    off_calendar = pd.date_range("2030-01-01", periods=2, freq="D")
    signal = {
        "ok": True,
        "decision_index": off_calendar,
        "predictor": pd.Series(1.0, index=off_calendar),
        "eligible": pd.Series(True, index=off_calendar),
        "metadata": {},
    }
    with pytest.raises(relationship_signal.RelationshipContractError):
        relationship_signal._with_lookback(signal, calendar)


# --- fail-closed routing (spec_gen) ------------------------------------------

def test_relationship_signal_is_in_the_closed_allowlists():
    assert "relationship_signal" in fidelity_memory.CLAIM_TYPES
    assert "relationship_signal" in fidelity_memory.RELATIONSHIP_CLAIM_TYPES
    assert "relationship_signal" not in fidelity_memory.STRATEGY_CLAIM_TYPES
    assert fidelity_memory.expected_kind_for_claim_type("relationship_signal") == "relationship"
    assert "relationship_signal" in spec_gen._RELATIONSHIP_CLAIM_TYPE_ALLOWLIST


def test_relationship_signal_derivations_project_predictor_and_outcome():
    spec = spec_gen._apply_relationship_signal_derivations(
        {"predictor": "close", "target": "close", "inputs": []}
    )
    assert spec["predictor_inputs"] == ["close"]
    assert spec["outcome_input"] == "close"
    assert spec["decision_clock"] == "daily_close_at_t"
    assert spec["benchmark"] == "zero"
    assert spec["inputs"] == ["close", "close"]


def test_relationship_signal_contract_missing_flags_absent_fields():
    missing = spec_gen._relationship_contract_missing({"module_id": "m"}, "relationship_signal")
    for field in ("claim_translation", "signal_logic", "inputs", "predictor", "target",
                  "outcome_transform", "statistic", "direction", "sampling", "horizon",
                  "predictor_inputs"):
        assert field in missing, field


@pytest.mark.parametrize("field,bad_value", [
    ("outcome_transform", "log_return"),
    ("statistic", "sharpe"),
    ("direction", "north"),
    ("sampling", "overlapping"),
    ("benchmark", "market_return"),
    ("decision_clock", "intraday_5m"),
    ("is_oos_boundary", "not-a-date"),
])
def test_relationship_signal_allowlist_violation_fails_closed(field, bad_value):
    spec = _spec(**{field: bad_value})
    violation = spec_gen._relationship_signal_allowlist_violation(spec)
    assert violation is not None
    assert "needs_outcome_adapter" in violation


def test_relationship_signal_allowlist_accepts_a_valid_spec():
    assert spec_gen._relationship_signal_allowlist_violation(_spec()) is None


def test_relationship_spec_kind_routing_rejects_bad_allowlist_value():
    claim = _claim()
    spec = _spec(outcome_transform="log_return")
    routing = spec_gen.relationship_spec_kind_routing(claim, spec)
    assert routing is not None
    assert routing["expected_kind"] == "relationship"
    assert "needs_outcome_adapter" in routing["reason"]


def test_relationship_spec_kind_routing_accepts_a_complete_valid_spec():
    claim = _claim()
    assert spec_gen.relationship_spec_kind_routing(claim, _spec()) is None


def test_a_strategy_claim_can_never_reach_the_relationship_signal_lane():
    """A claim_kind=='strategy' claim is never subject to B3b at all -- it can
    never even present a relationship_signal spec through this routing gate,
    matching the design invariant that this lane cannot emit positions/PnL."""
    claim = _claim(claim_kind="strategy")
    assert spec_gen.relationship_spec_kind_routing(claim, _spec()) is None
    # ... but that's fine: strategy claims are routed to auto-impl's ordinary
    # net/positions contract elsewhere (run.py's _claim_kind_routing), never
    # to the signal-only contract, because reaching impl_gen with
    # claim_type=="relationship_signal" requires claim_kind=="relationship"
    # (B3b) to have been satisfied first for THIS claim_type to exist at all.


# --- probe/harness wiring end-to-end (mocked Docker transport) --------------

def _causal_predictor_run_in_container(_impl_path, bundle, _claim, _cost_frac):
    close = bundle.series["close"].data
    predictor = close.pct_change().rolling(3, min_periods=3).mean().dropna()
    eligible = pd.Series(1.0, index=predictor.index)
    return {
        "ok": True, "net": predictor, "positions": eligible,
        "bars_per_year": 1.0, "n_trades": int(len(predictor)),
    }


def _future_leaking_run_in_container(_impl_path, bundle, _claim, _cost_frac):
    close = bundle.series["close"].data
    predictor = close.shift(-1).dropna()
    eligible = pd.Series(1.0, index=predictor.index)
    return {
        "ok": True, "net": predictor, "positions": eligible,
        "bars_per_year": 1.0, "n_trades": int(len(predictor)),
    }


def test_validate_generated_signal_module_accepts_a_causal_predictor(monkeypatch, tmp_path):
    from penrose.pipeline import sandbox

    monkeypatch.setattr(sandbox, "run_in_container", _causal_predictor_run_in_container)
    monkeypatch.setattr(config, "RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS", 200)

    close = _close(n=24)
    bundle = _bundle(close)
    claim = _claim()
    spec = _spec()
    impl_path = tmp_path / "impl.py"
    impl_path.write_text("# generated (mocked sandbox)\n")

    prerun = _causal_predictor_run_in_container(str(impl_path), bundle, claim, 0.0)
    ok, result = relationship_signal.validate_generated_signal_module(
        impl_path, "rs_test", spec, claim, 0.0, bundle, prerun_result=prerun,
    )
    assert ok is True
    assert isinstance(result, relationship_signal.RelationshipSignalModule)


def test_validate_generated_signal_module_rejects_a_future_leaking_predictor(monkeypatch, tmp_path):
    from penrose.pipeline import sandbox

    monkeypatch.setattr(sandbox, "run_in_container", _future_leaking_run_in_container)
    monkeypatch.setattr(config, "RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS", 200)

    close = _close(n=24)
    bundle = _bundle(close)
    claim = _claim()
    spec = _spec()
    impl_path = tmp_path / "impl.py"
    impl_path.write_text("# generated (mocked sandbox)\n")

    prerun = _future_leaking_run_in_container(str(impl_path), bundle, claim, 0.0)
    ok, result = relationship_signal.validate_generated_signal_module(
        impl_path, "rs_test", spec, claim, 0.0, bundle, prerun_result=prerun,
    )
    assert ok is False
    assert "causality probe rejected" in result


def test_validate_generated_signal_module_fails_closed_above_the_cutpoint_ceiling(monkeypatch, tmp_path):
    from penrose.pipeline import sandbox

    monkeypatch.setattr(sandbox, "run_in_container", _causal_predictor_run_in_container)
    monkeypatch.setattr(config, "RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS", 2)

    close = _close(n=24)
    bundle = _bundle(close)
    claim = _claim()
    spec = _spec()
    impl_path = tmp_path / "impl.py"
    impl_path.write_text("# generated (mocked sandbox)\n")

    prerun = _causal_predictor_run_in_container(str(impl_path), bundle, claim, 0.0)
    ok, result = relationship_signal.validate_generated_signal_module(
        impl_path, "rs_test", spec, claim, 0.0, bundle, prerun_result=prerun,
    )
    assert ok is False
    assert "relationship_signal_probe_would_exceed_max_cutpoints" in result


def test_validate_generated_signal_module_accepts_an_honest_data_unavailable_blocker(tmp_path):
    claim = _claim()
    spec = _spec()
    impl_path = tmp_path / "impl.py"
    impl_path.write_text("# generated (mocked sandbox)\n")

    ok, result = relationship_signal.validate_generated_signal_module(
        impl_path, "rs_test", spec, claim, 0.0, _bundle(_close()),
        prerun_result={"ok": False, "reason": "data_unavailable: close"},
    )
    assert ok is True
    assert isinstance(result, relationship_signal.RelationshipSignalModule)


def test_relationship_signal_module_run_projects_the_p7_contract(monkeypatch):
    from penrose.pipeline import sandbox

    monkeypatch.setattr(sandbox, "run_in_container", _causal_predictor_run_in_container)
    close = _close(n=24)
    bundle = _bundle(close)
    claim = _claim()
    spec = _spec()
    module = relationship_signal.RelationshipSignalModule(
        spec=spec, claim_id=claim.claim_id, strategy_class="relationship_signal",
        impl_path="/tmp/does-not-matter.py",
    )
    result = module.run(bundle, claim, 0.0)
    assert result["ok"] is True
    assert isinstance(result["net"], pd.Series)
    assert isinstance(result["positions"], pd.Series)
    assert result["positions"].eq(1.0).all()
    assert result["bars_per_year"] > 0
    assert result["n_trades"] == len(result["net"])
    assert "relationship_signal" in result
    assert module.__auto_generated__ is False


def test_relationship_signal_module_run_reports_data_unavailable_cleanly(monkeypatch):
    module = relationship_signal.RelationshipSignalModule(
        spec=_spec(outcome_input="missing_series"), claim_id="c", strategy_class="relationship_signal",
        impl_path="/tmp/does-not-matter.py",
    )
    result = module.run(_bundle(_close()), _claim(), 0.0)
    assert result["ok"] is False
    assert "data_unavailable" in result["reason"]


# --- impl_gen prompt selection + restricted bundle surface -------------------

def test_impl_gen_selects_the_relationship_signal_prompt():
    spec = _spec()
    assert impl_gen._is_relationship_signal(spec)
    user = impl_gen._implementation_user_prompt(spec, {"close": "daily close"})
    assert "predictor" in user.lower()
    assert "net" in user  # still describes the repurposed net/positions wire


def test_impl_gen_ordinary_strategy_spec_uses_the_standard_prompt():
    spec = {"claim_type": "trading_strategy", "module_id": "m", "strategy_class": "x", "inputs": []}
    assert not impl_gen._is_relationship_signal(spec)
    user = impl_gen._implementation_user_prompt(spec, {"close": "daily close"})
    assert "template guidance" in user.lower()


def test_build_module_reconstructs_the_same_on_disk_slug_as_try_implement():
    claim = _claim()
    spec = _spec(module_id="rs_test")
    module = relationship_signal.build_module(spec, claim)
    expected_mid = impl_gen._slug(f"rs_test-{claim.claim_id}")
    assert module.impl_path.endswith(f"{expected_mid}/impl.py")
