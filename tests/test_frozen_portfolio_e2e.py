"""End-to-end, Gate-0, and P8 parity coverage for frozen portfolios."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from penrose import config
from penrose.brain import Claim
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import binding_reviews, frozen_portfolio, run as runmod, spec_gen, stages
from penrose.pipeline.p8_rules import assert_typed_full_matches_legacy
from penrose.pipeline.run_services.verdict import VerdictService


def _raw_spec(keys: tuple[str, ...] = tuple(f"synthetic_leg_{i}" for i in range(6))) -> dict:
    return {
        "schema_version": 1,
        "strategy_class": "frozen_portfolio",
        "strategy_family": "frozen-portfolio-e2e",
        "legs": [
            {
                "leg_id": key,
                "catalog_key": key,
                "reviewed_rule_class": "ewmac_set",
                "weight": 1.0 / len(keys),
            }
            for key in keys
        ],
        "combination": {"method": "declared_weights", "normalization": "sum_abs_to_one"},
        "missing_instrument": "require_all_legs",
        "rebalance": {"clock": "daily", "phase": None, "execution_lag_bars": 1},
        "risk_scaling": {
            "method": "per_leg_volatility_target", "vol_target": 0.15,
            "vol_window": 32, "max_leverage": 4.0,
        },
        "data_convention": {
            "roll_convention": "pinnacle_continuous_back_adjusted",
            "price_adjustment": "back_adjusted", "bad_print_guard": {"ret_clip": 0.5},
        },
        "costs": {"execution": {"venue": "cme", "instrument": "futures", "order_mode": "taker"}},
        "calendar": {"common_date_policy": "intersection_all_legs", "timezone": "UTC"},
        "data_cutoff": {"start": "2020-01-01", "end": "2021-06-30"},
        "benchmark_metric": {
            "metric": "sharpe_ann", "claimed": 0.0, "comparison": "at_least", "tolerance": 0.5,
        },
        "selection_lineage": {
            "status": "not_declared", "universe_rule": "operator declaration",
            "weights_provenance": "operator declaration", "design_window": "not_declared",
        },
        "search": {"cohort_id": "e2e", "denominator": 1, "source": "operator declaration"},
    }


def _claim(spec: dict, *, claim_id="frozen-e2e") -> Claim:
    return Claim(
        claim_id=claim_id, statement="exact frozen portfolio", mechanism="", scope="", horizon="daily",
        source_id="unit", source_span="", claimed_metric_quote="", applicable_strategy_class="frozen_portfolio",
        data_provenance={
            "claim_type": "frozen_portfolio",
            "frozen_portfolio_spec": spec,
            "execution": dict(spec["costs"]["execution"]),
        },
    )


def _bundle(keys: tuple[str, ...]) -> DataBundle:
    index = pd.date_range("2020-01-01", periods=547, freq="D", tz="UTC")
    series = {}
    for ordinal, key in enumerate(keys):
        # Synthetic fixture paths use explicit independent seeds; no wall clock
        # and no shared RNG state can influence the run.
        returns = np.random.RandomState(20260728 + ordinal).normal(0.0, 0.01, len(index))
        prices = pd.Series((100 + ordinal) * np.cumprod(1 + returns), index=index)
        series[key] = Series(key, prices, "synthetic", "usd")
    return DataBundle(series=series)


def _source():
    return type("Source", (), {"source_id": "unit", "text": ""})()


def _survivor_bt(*, reproduced: bool) -> dict:
    return {
        "claim_type": "frozen_portfolio", "psr": 0.99, "dsr": 0.99, "edge_t": 2.0,
        "n_oos": 1200, "n_trials": 1, "oos_sharpe": 1.0, "bars_per_year": 252.0,
        "three_fold": {"folds": [0.5, 0.4, 0.3], "consistent": True, "fold_n": [400] * 3, "min_fold_t": 1.0},
        "capacity_usd": 1_000_000, "bootstrap": {}, "permutation": {}, "regime": {},
        "frozen_portfolio": {
            "reproduction": {"reproduced": reproduced},
            "active_leg_policy": {"policy": "min_active_renormalize", "min_active": 2},
            "weight_drift": {"max_l1": 0.0},
            "active_summary": {"active_median": 6.0, "n_legs_declared": 6, "n_legs_never_active": 0},
        },
        "frozen_portfolio_battery": {
            "ran": True, "battery_fragile": False, "jackknife_fragile": False,
        },
    }


def test_gate_zero_incomplete_declaration_routes_needs_review_with_confirmed_map():
    spec = _raw_spec()
    spec.pop("selection_lineage")
    review = binding_reviews._frozen_portfolio_binding_review(_claim(spec), {**spec, "claim_type": "frozen_portfolio"})
    assert review is not None
    assert review["kind"] == "frozen_portfolio_semantic_incomplete"
    assert review["detail"]["confirmed"]["selection_lineage"] is False
    assert "`selection_lineage`" in review["explanation"]["action"]
    assert "`legs`" not in review["explanation"]["action"]


def test_v2_lineage_tags_ride_the_existing_frozen_portfolio_result_passthrough():
    spec = _raw_spec()
    spec["schema_version"] = 2
    spec["selection_lineage"] = {
        "status": "unknown",
        "universe_rule": {"kind": "enumerated"},
        "weights_provenance": {"kind": "asserted"},
        "design_window": {"start": "2020-01-01", "end": "2021-06-30"},
    }
    spec["search"]["source"] = "claimant"
    spec["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(spec)
    result = frozen_portfolio.build_module(spec, _claim(spec)).run(
        _bundle(tuple(leg["catalog_key"] for leg in spec["legs"])), _claim(spec), 0.0001,
    )
    assert result["ok"] is True
    assert result["frozen_portfolio"]["lineage_tags"] == [
        "enumerated_universe", "weights_asserted_not_derived",
    ]


def test_p8_frozen_portfolio_cap_is_downward_only_and_shadow_parity_holds():
    claim = _claim(_raw_spec(), claim_id="frozen-cap")

    killed = _survivor_bt(reproduced=True)
    killed.update({"dsr": 0.1, "n_oos": 10_000})
    assert stages._p8_verdict_legacy(claim, killed, {}, False).verdict == "kill"

    reproduced = stages._p8_verdict_legacy(claim, _survivor_bt(reproduced=True), {}, False)
    underdetermined = stages._p8_verdict_legacy(claim, _survivor_bt(reproduced=False), {}, False)
    assert reproduced.verdict == "reproduces_as_stated"
    assert underdetermined.verdict == "portfolio_underdetermined_as_stated"

    claim.cohort_authoritative = True
    claim.search_cohort_id = "engine-owned"
    claim.search_denominator = 7
    authoritative = stages._p8_verdict_legacy(
        claim, _survivor_bt(reproduced=True),
        {"holdout_sharpe": 1.0, "holdout_psr": config.HOLDOUT_CONFIRM_PSR}, False,
    )
    assert authoritative.verdict == "watch"
    assert authoritative.metrics["frozen_portfolio_cap"] == {"would_be_verdict": "watch"}

    parity_cases = [
        (_claim(_raw_spec(), claim_id="frozen-parity-true"), _survivor_bt(reproduced=True), {}),
        (_claim(_raw_spec(), claim_id="frozen-parity-false"), _survivor_bt(reproduced=False), {}),
        (claim, _survivor_bt(reproduced=True), {
            "holdout_sharpe": 1.0, "holdout_psr": config.HOLDOUT_CONFIRM_PSR,
        }),
        (_claim(_raw_spec(), claim_id="frozen-parity-kill"), killed, {}),
    ]
    for parity_claim, parity_bt, parity_holdout in parity_cases:
        legacy_trace, typed_trace = [], []
        legacy = stages._p8_verdict_legacy(
            parity_claim, parity_bt, parity_holdout, False, trace=legacy_trace,
        )
        typed = stages.p8_verdict_typed(
            parity_claim, parity_bt, parity_holdout, False, trace=typed_trace,
        )
        assert_typed_full_matches_legacy(typed, tuple(typed_trace), legacy, legacy_trace)
        assert typed.metrics.get("frozen_portfolio_cap") == legacy.metrics.get("frozen_portfolio_cap")


def test_p8_frozen_drift_and_battery_rules_are_downward_only_with_parity():
    claim = _claim(_raw_spec(), claim_id="frozen-new-final-rules")
    claim.cohort_authoritative = True
    claim.search_cohort_id = "engine-owned"
    claim.search_denominator = 7

    def run_case(extra):
        bt = _survivor_bt(reproduced=True)
        bt["frozen_portfolio"].update({
            "active_leg_policy": {"policy": "min_active_renormalize", "min_active": 2},
            "weight_drift": {"max_l1": 0.1},
            "active_summary": {"active_median": 6.0, "n_legs_declared": 6, "n_legs_never_active": 0},
        })
        bt.update(extra)
        legacy_trace, typed_trace = [], []
        legacy = stages._p8_verdict_legacy(claim, bt, {}, False, trace=legacy_trace)
        typed = stages.p8_verdict_typed(claim, bt, {}, False, trace=typed_trace)
        assert_typed_full_matches_legacy(typed, tuple(typed_trace), legacy, legacy_trace)
        return legacy

    assert run_case({}).verdict == "watch"
    assert run_case({"frozen_portfolio": {
        "active_leg_policy": {"policy": "min_active_renormalize", "min_active": 2},
        "weight_drift": {"max_l1": 0.51},
        "active_summary": {"active_median": 6.0, "n_legs_declared": 6, "n_legs_never_active": 0},
    }}).verdict == "portfolio_underdetermined_as_stated"
    assert run_case({"frozen_portfolio": {
        "active_leg_policy": {"policy": "min_active_renormalize", "min_active": 2},
        "weight_drift": {"max_l1": 0.1},
        "active_summary": {"active_median": 6.0, "n_legs_declared": 6, "n_legs_never_active": 1},
    }}).verdict == "portfolio_underdetermined_as_stated"
    assert run_case({"frozen_portfolio": {
        "active_leg_policy": {"policy": "min_active_renormalize", "min_active": 2},
        "weight_drift": {"max_l1": "malformed"},
        "active_summary": {"active_median": 6.0, "n_legs_declared": 6, "n_legs_never_active": 0},
    }}).verdict == "portfolio_underdetermined_as_stated"
    assert run_case({"frozen_portfolio_battery": {"ran": False}}).verdict == "portfolio_underdetermined_as_stated"
    fragile = run_case({"frozen_portfolio_battery": {
        "ran": True, "battery_fragile": True, "jackknife_fragile": False,
        "worst_perturbation": "costs_x1.5",
    }})
    assert fragile.verdict == "kill"
    assert fragile.kill_reason == "portfolio_fragile"
    killed = _survivor_bt(reproduced=True)
    killed.update({"dsr": 0.1, "n_oos": 10_000, "frozen_portfolio_battery": {
        "ran": True, "battery_fragile": True, "jackknife_fragile": True,
    }})
    kill_decision = stages._p8_verdict_legacy(claim, killed, {}, False)
    assert kill_decision.verdict == "kill"
    assert kill_decision.kill_reason != "portfolio_fragile"

    require_all = _survivor_bt(reproduced=True)
    require_all["frozen_portfolio"].update({
        "active_leg_policy": {"policy": "require_all_legs", "min_active": 6},
        "weight_drift": {"max_l1": 2.0},
        "active_summary": {"active_median": 0.0, "n_legs_declared": 6, "n_legs_never_active": 6},
    })
    assert stages._p8_verdict_legacy(claim, require_all, {}, False).verdict == "watch"


def test_frozen_battery_is_blind_to_base_holdout_and_nonpositive_base_edge_is_fragile():
    index = pd.date_range("2020-01-01", periods=200, freq="D", tz="UTC")
    holdout_start = index[160]

    class BatteryModule:
        spec = _raw_spec()

        def __init__(self, base_values, probe_values):
            self.base_net = pd.Series(base_values, index=index)
            self.probe_net = pd.Series(probe_values, index=index)

        def run(self, _bundle, _claim, _cost_frac):
            return {"ok": True, "net": self.base_net, "bars_per_year": 252}

        def run_perturbed(self, _bundle, _claim, _cost_frac, probe):
            offset = int(probe.get("start_offset_bars", 0))
            return {"ok": True, "net": self.probe_net.iloc[offset:], "bars_per_year": 252}

    def attach(base_values, probe_values):
        bt = {"claim_type": "frozen_portfolio"}
        assert runmod._maybe_attach_frozen_portfolio_battery(
            bt, BatteryModule(base_values, probe_values), object(), object(), 0.0, _raw_spec(),
            SimpleNamespace(verdict="watch"),
        )
        return bt["frozen_portfolio_battery"]

    values = np.linspace(0.001, 0.200, len(index))
    changed_holdout = values.copy()
    changed_holdout[index >= holdout_start] = -999.0
    first = attach(values, values)
    second = attach(changed_holdout, changed_holdout)
    assert first["perturbations"] == second["perturbations"]

    jitter = {"name": "start_jitter_21", "start_offset_bars": 21}
    module = BatteryModule(values, values)
    probe_net = module.run_perturbed(object(), object(), 0.0, jitter)["net"]
    probe_window = probe_net.iloc[int(0.5 * len(probe_net)):int(0.8 * len(probe_net))]
    scored = probe_window.loc[probe_window.index < holdout_start]
    assert probe_window.index.max() >= holdout_start
    assert scored.index.max() < holdout_start
    row = next(item for item in first["perturbations"] if item["name"] == "start_jitter_21")
    assert row["oos_n"] == len(scored)
    assert row["oos_mean_edge"] == float(scored.mean())

    nonpositive_base = np.full(len(index), 0.002)
    nonpositive_base[100:160] = -0.001
    nonpositive = attach(nonpositive_base, np.full(len(index), 0.002))
    assert nonpositive["base_oos_mean_edge"] <= 0.0
    assert nonpositive["jackknife_fragile"] is True


def test_reverdict_never_rescues_a_kill_and_battery_refuses_kills():
    first = SimpleNamespace(verdict="kill")
    assert runmod._maybe_attach_frozen_portfolio_battery(
        {"claim_type": "frozen_portfolio"}, object(), object(), object(), 0.0, {}, first,
    ) is False
    with np.testing.assert_raises_regex(Exception, "attempted to rescue"):
        VerdictService._assert_nonincreasing_reverdict(first, SimpleNamespace(verdict="watch"))


def test_frozen_portfolio_replay_e2e_preserves_hash_and_never_emits_an_unauthoritative_survivor(tmp_path):
    raw = _raw_spec()
    claim = _claim(raw)
    spec = spec_gen.generate_spec(claim, _source(), use_llm=False, specs_dir=tmp_path)
    bundle = _bundle(tuple(leg["catalog_key"] for leg in raw["legs"]))

    first = runmod.replay_reconstruction_spec(spec, claim, bundle, cost_frac=0.0001)
    second = runmod.replay_reconstruction_spec(spec, claim, bundle, cost_frac=0.0001)
    expected = {
        "kill", "underpowered", "insufficient_data", "reproduces_as_stated",
        "portfolio_underdetermined_as_stated",
    }
    assert first["decision"].verdict in expected
    assert second["decision"].verdict == first["decision"].verdict
    assert first["decision"].metrics["frozen_portfolio"]["frozen_spec_hash"] == spec["frozen_spec_hash"]
    assert second["decision"].metrics["frozen_portfolio"]["frozen_spec_hash"] == spec["frozen_spec_hash"]
