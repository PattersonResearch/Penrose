from __future__ import annotations

import math
import random

import numpy as np
import pytest

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import stages
from penrose.pipeline.p8_rules import (
    BASE_RULES,
    ROBUSTNESS_RULES,
    SEQUENTIAL_PREFIX_RULE_IDS,
    RuleTraceMismatch,
    VerdictInputs,
    assert_rule_trace_equal,
    assert_typed_base_matches_legacy,
    assert_typed_full_matches_legacy,
    assert_typed_robustness_matches_legacy,
    assert_typed_sequential_prefix_matches_legacy,
    derive_typed_robustness_inputs,
    evaluate_typed_atomic,
    evaluate_typed_base,
    evaluate_typed_through_robustness,
)


def _claim(**changes) -> Claim:
    values = {
        "claim_id": "typed-base",
        "statement": "typed base parity",
        "mechanism": "",
        "scope": "",
        "horizon": "",
        "source_id": "unit",
        "source_span": "typed base parity",
        "claimed_metric_quote": "",
    }
    values.update(changes)
    return Claim(**values)


def _bt(**changes) -> dict:
    values = {
        "psr": 0.92,
        "dsr": 0.92,
        "edge_t": 2.0,
        "n_oos": 1200,
        "n_trials": 10,
        "oos_sharpe": 1.0,
        "bars_per_year": 252.0,
        "three_fold": {
            "folds": [0.5, 0.4, 0.3],
            "consistent": True,
            "fold_n": [400, 400, 400],
            "min_fold_t": 1.0,
        },
        "capacity_usd": 1_000_000,
        "bootstrap": {},
        "permutation": {},
        "regime": {},
    }
    values.update(changes)
    return values


def _shadow(bt=None, holdout=None, claim=None, *, rules=BASE_RULES):
    bt = _bt() if bt is None else bt
    holdout = {} if holdout is None else holdout
    claim = _claim() if claim is None else claim
    legacy_trace = []
    stages._p8_verdict_legacy(claim, bt, holdout, False, trace=legacy_trace)
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim, bt, holdout, False, base_rules=rules,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    expected = tuple(
        event for event in legacy_trace
        if event.rule_id in {"derive.claim_type", "derive.power_metrics"}
        or event.phase == "base"
    )
    assert_rule_trace_equal(expected, typed_trace)
    return state, inputs


def _robustness_shadow(bt=None, holdout=None, claim=None, *, rules=ROBUSTNESS_RULES):
    bt = _bt() if bt is None else bt
    holdout = {} if holdout is None else holdout
    claim = _claim() if claim is None else claim
    legacy_trace = []
    stages._p8_verdict_legacy(claim, bt, holdout, False, trace=legacy_trace)
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        bt,
        holdout,
        False,
        through_robustness=True,
        robustness_rules=rules,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    expected = tuple(
        event for event in legacy_trace
        if event.rule_id == "derive.cpcv" or event.phase == "robustness"
    )
    actual = tuple(
        event for event in typed_trace
        if event.rule_id == "derive.cpcv" or event.phase == "robustness"
    )
    assert_rule_trace_equal(expected, actual)
    return state, inputs


def _sequential_shadow(bt=None, holdout=None, claim=None):
    bt = _bt() if bt is None else bt
    holdout = {} if holdout is None else holdout
    claim = _claim() if claim is None else claim
    legacy_trace = []
    stages._p8_verdict_legacy(claim, bt, holdout, False, trace=legacy_trace)
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        bt,
        holdout,
        False,
        through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_sequential_prefix_matches_legacy(typed_trace, legacy_trace)
    return state, inputs, typed_trace


def _full_shadow(bt=None, holdout=None, claim=None, synthetic=False):
    bt = _bt() if bt is None else bt
    holdout = {} if holdout is None else holdout
    claim = _claim() if claim is None else claim
    legacy_trace = []
    legacy = stages._p8_verdict_legacy(
        claim, bt, holdout, synthetic, trace=legacy_trace,
    )
    typed_trace_sink = []
    typed, _events, inputs = evaluate_typed_atomic(
        claim,
        bt,
        holdout,
        synthetic,
        through_final_decision=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_full_matches_legacy(typed, typed_trace, legacy, legacy_trace)
    return typed, inputs, typed_trace


@pytest.mark.parametrize(
    ("changes", "holdout", "verdict", "kill_reason"),
    [
        ({"n_oos": 29}, {}, "insufficient_data", "data_unavailable"),
        ({"n_oos": 30}, {}, "watch", None),
        ({"dsr": 0.899999999999}, {}, "kill", "no_oos_edge"),
        ({"dsr": 0.90}, {}, "watch", None),
        ({"dsr": 0.949999999999}, {}, "watch", None),
        ({"dsr": 0.95}, {}, "watch", None),
        (
            {"dsr": 0.95},
            {"holdout_sharpe": 1.0, "holdout_psr": config.HOLDOUT_CONFIRM_PSR},
            "research-supported",
            None,
        ),
        ({"edge_t": 0.999999999999}, {}, "kill", "low_edge_t"),
        ({"edge_t": 1.0}, {}, "watch", None),
        ({"dsr": None}, {}, "kill", "no_oos_edge"),
        ({"dsr": False}, {}, "kill", "no_oos_edge"),
        ({"n_oos": False}, {}, "insufficient_data", "data_unavailable"),
        (
            {"dsr": float("nan")},
            {"holdout_sharpe": 1.0, "holdout_psr": float("inf")},
            "research-supported",
            None,
        ),
        (
            {"dsr": float("inf")},
            {"holdout_sharpe": 1.0, "holdout_psr": config.HOLDOUT_CONFIRM_PSR},
            "research-supported",
            None,
        ),
        ({"edge_t": float("nan")}, {}, "watch", None),
    ],
)
def test_typed_base_boundary_table(changes, holdout, verdict, kill_reason):
    state, _ = _shadow(_bt(**changes), holdout)
    assert state.verdict == verdict
    assert state.kill_reason == kill_reason


def test_intraday_short_oos_span_is_insufficient_but_daily_is_unchanged():
    # Intraday (>= 4 bars/day): 30 hourly bars ~= 1.9 calendar days -- clears the 30-bar count
    # floor but fails the 180-day intraday span floor -> insufficient_data. (Shadow-parity in
    # _shadow simultaneously proves the typed and legacy engines agree on this new rule.)
    state_short, _ = _shadow(_bt(n_oos=30, bars_per_year=5797.0))
    assert state_short.verdict == "insufficient_data"
    assert state_short.kill_reason == "data_unavailable"
    assert any("calendar days" in reason for reason in state_short.reasons)

    # Intraday WITH years of coverage clears the span floor.
    state_deep, _ = _shadow(_bt(n_oos=20000, bars_per_year=5797.0))
    assert state_deep.verdict != "insufficient_data"

    # Daily (bars_per_year 252 < the >=1008 intraday guard): the span floor is not applied, so a
    # 30-bar daily window is byte-identical to before this slice -- not insufficient_data.
    state_daily, _ = _shadow(_bt(n_oos=30, bars_per_year=252.0))
    assert state_daily.verdict != "insufficient_data"


def test_low_dsr_wins_kill_reason_tie_over_low_edge_t():
    state, _ = _shadow(_bt(dsr=0.1, edge_t=0.1))
    assert state.verdict == "kill"
    assert state.kill_reason == "no_oos_edge"


@pytest.mark.parametrize(
    ("holdout", "expected"),
    [
        ({"holdout_sharpe": 0.0, "holdout_psr": 1.0}, "watch"),
        ({"holdout_sharpe": -0.1, "holdout_psr": 1.0}, "watch"),
        ({"holdout_sharpe": float("nan"), "holdout_psr": 1.0}, "watch"),
        (
            {"holdout_sharpe": 1.0, "holdout_psr": config.HOLDOUT_CONFIRM_PSR - 1e-12},
            "watch",
        ),
        (
            {"holdout_sharpe": 1.0, "holdout_psr": config.HOLDOUT_CONFIRM_PSR},
            "research-supported",
        ),
    ],
)
def test_holdout_sign_and_psr_boundaries(holdout, expected):
    state, _ = _shadow(_bt(dsr=0.95), holdout)
    assert state.verdict == expected


def test_fold_structural_threshold_is_inclusive():
    folds = {
        "folds": [1.0, -0.1, 1.0],
        "consistent": False,
        "fold_n": [],
        "min_fold_t": config.POWER["structural_fold_t"],
    }
    state, _ = _shadow(_bt(three_fold=folds))
    assert state.verdict == "kill"
    assert state.ambiguous_three_fold is False

    folds["min_fold_t"] = math.nextafter(config.POWER["structural_fold_t"], math.inf)
    state, _ = _shadow(_bt(three_fold=folds))
    assert state.ambiguous_three_fold is True


def test_three_fold_power_threshold_is_inclusive(monkeypatch):
    folds = {
        "folds": [1.0, -0.1, 1.0],
        "consistent": False,
        "fold_n": [410, 410, 410],
        "min_fold_t": 0.0,
    }
    initial = VerdictInputs.derive(_claim(), _bt(three_fold=folds), {}, False)
    measured_power = initial.three_fold_power
    assert measured_power is not None

    monkeypatch.setitem(config.POWER, "three_fold_min_power", measured_power)
    state, _ = _shadow(_bt(three_fold=folds))
    assert state.ambiguous_three_fold is False

    monkeypatch.setitem(
        config.POWER,
        "three_fold_min_power",
        math.nextafter(measured_power, math.inf),
    )
    state, _ = _shadow(_bt(three_fold=folds))
    assert state.ambiguous_three_fold is True


def test_inputs_retain_live_config_without_cleaning_raw_values(monkeypatch):
    bt = _bt(n_oos=float("nan"), dsr=float("nan"))
    inputs = VerdictInputs.derive(_claim(), bt, {}, False)
    assert math.isnan(inputs.n_oos_raw)
    assert math.isnan(inputs.dsr)
    original_minimum = inputs.decision_band["min_oos_bars"]
    monkeypatch.setitem(config.DSR_DECISION, "min_oos_bars", original_minimum + 100)
    assert inputs.decision_band is config.DSR_DECISION
    assert inputs.decision_band["min_oos_bars"] == original_minimum + 100


def test_claim_type_classifier_exception_falls_back_identically(monkeypatch):
    def fail(_claim):
        raise RuntimeError("classifier unavailable")

    monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", fail)
    # p8_rules imports the same module object but performs its own try/except.
    state, inputs = _shadow(_bt(claim_type=""))
    assert state.verdict == "watch"
    assert inputs.claim_type == "trading_strategy"


@pytest.mark.parametrize(
    ("bt", "holdout"),
    [
        (_bt(n_oos=None), {}),
        (_bt(n_oos="thirty"), {}),
        (_bt(three_fold=None), {}),
        (
            _bt(three_fold={"consistent": True, "fold_n": ["bad", 10, 10]}),
            {},
        ),
        (_bt(bars_per_year=-1.0), {}),
        (_bt(dsr=0.95), {"holdout_sharpe": "positive", "holdout_psr": 1.0}),
    ],
)
def test_malformed_inputs_preserve_exception_type_and_message(bt, holdout):
    claim = _claim()
    with pytest.raises(Exception) as legacy_error:  # exact type checked below
        stages._p8_verdict_legacy(claim, bt, holdout, False, trace=[])

    try:
        inputs = VerdictInputs.derive(claim, bt, holdout, False)
        evaluate_typed_base(inputs)
    except Exception as typed_error:  # noqa: BLE001 - parity test observes native exception
        assert type(typed_error) is type(legacy_error.value)
        assert str(typed_error) == str(legacy_error.value)
    else:
        pytest.fail("typed base accepted an input rejected by legacy")


def test_deliberately_reordered_base_rules_fail_shadow_parity():
    bt = _bt(
        n_oos=10,
        three_fold={"folds": [1.0, -1.0, 1.0], "consistent": False},
    )
    reordered = (BASE_RULES[1], BASE_RULES[0], *BASE_RULES[2:])
    with pytest.raises(RuleTraceMismatch):
        _shadow(bt, rules=reordered)


def test_base_rules_are_an_immutable_ordered_tuple():
    assert isinstance(BASE_RULES, tuple)
    assert [rule.rule_id for rule in BASE_RULES] == [
        "base.insufficient_data",
        "base.three_fold_inconsistent",
        "base.low_score_or_edge_t",
        "base.watch_band",
        "base.holdout_confirmed",
        "base.holdout_unconfirmed",
    ]


def test_base_derivation_retains_legacy_bound_raw_references_until_rule_reached():
    holdout = {"holdout_sharpe": 1.0, "holdout_psr": 0.99}
    bt = _bt(dsr=0.95)
    inputs = VerdictInputs.derive(_claim(), bt, holdout, False)
    assert inputs.holdout is holdout
    assert inputs.dsr is bt["dsr"]
    assert inputs.score is bt["dsr"]
    assert inputs.edge_t is bt["edge_t"]


def test_base_derivation_retains_prebound_three_fold_but_derived_power_is_fixed():
    fold_n = [410, 410, 410]
    fold_values = [1.0, -0.1, 1.0]
    three_fold = {
        "folds": fold_values,
        "consistent": False,
        "fold_n": fold_n,
        "min_fold_t": 0.0,
    }
    bt = _bt(three_fold=three_fold)
    inputs = VerdictInputs.derive(_claim(), bt, {}, False)
    assert inputs.folds is three_fold
    assert inputs.min_fold_t is three_fold["min_fold_t"]
    assert inputs.three_fold_power is not None


def test_inputs_do_not_retain_live_claim_fields():
    claim = _claim(statement="original statement", mechanism="original mechanism")
    bt = _bt()
    legacy_trace = []
    stages._p8_verdict_legacy(claim, bt, {}, False, trace=legacy_trace)
    inputs = VerdictInputs.derive(claim, bt, {}, False)

    claim.statement = "mutated statement"
    claim.mechanism = "mutated mechanism"
    claim.source_type = "chat"
    state = assert_typed_base_matches_legacy(inputs, legacy_trace)
    assert state.verdict == "watch"


def test_list_valued_config_retains_legacy_live_reference_and_repr(monkeypatch):
    watch_band = [0.90, 0.95]
    monkeypatch.setitem(config.DSR_DECISION, "watch_band", watch_band)
    state, inputs = _shadow(_bt(dsr=0.92))
    assert state.verdict == "watch"
    assert state.reasons == ("OOS score 0.920 in watch band [0.9, 0.95]",)
    assert inputs.decision_band is config.DSR_DECISION
    assert isinstance(inputs.decision_band["watch_band"], list)


def test_classifier_side_effect_on_decision_band_matches_legacy(monkeypatch):
    original_minimum = config.DSR_DECISION["min_oos_bars"]
    claim = _claim()
    bt = _bt(n_oos=50, claim_type="")
    try:
        def legacy_classifier(_claim):
            config.DSR_DECISION["min_oos_bars"] = 100
            return "trading_strategy"

        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", legacy_classifier)
        legacy = stages._p8_verdict_legacy(claim, bt, {}, False)
        config.DSR_DECISION["min_oos_bars"] = original_minimum

        def typed_classifier(_claim):
            config.DSR_DECISION["min_oos_bars"] = 100
            return "trading_strategy"

        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", typed_classifier)
        state, _, inputs = evaluate_typed_atomic(claim, bt, {}, False)
        assert state.verdict == legacy.verdict
        assert state.verdict == "insufficient_data"
        assert inputs.decision_band is config.DSR_DECISION
    finally:
        config.DSR_DECISION["min_oos_bars"] = original_minimum


def test_decision_band_binding_survives_classifier_mapping_replacement(monkeypatch):
    original_band = config.DSR_DECISION
    replacement = dict(original_band, min_oos_bars=100)
    claim = _claim()
    bt = _bt(n_oos=50, claim_type="")

    def legacy_classifier(_claim):
        config.DSR_DECISION = replacement
        return "trading_strategy"

    try:
        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", legacy_classifier)
        legacy = stages._p8_verdict_legacy(claim, bt, {}, False)
        config.DSR_DECISION = original_band

        def typed_classifier(_claim):
            config.DSR_DECISION = replacement
            return "trading_strategy"

        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", typed_classifier)
        state, _, inputs = evaluate_typed_atomic(claim, bt, {}, False)
        assert state.verdict == legacy.verdict == "watch"
        assert inputs.decision_band is original_band
    finally:
        config.DSR_DECISION = original_band


def test_power_binding_occurs_after_classifier_mapping_replacement(monkeypatch):
    original_power = config.POWER
    replacement = dict(original_power, structural_fold_t=1.0)
    claim = _claim()
    bt = _bt(
        claim_type="",
        three_fold={
            "folds": [1.0, -0.1, 1.0],
            "consistent": False,
            "fold_n": [],
            "min_fold_t": 0.0,
        },
    )

    def legacy_classifier(_claim):
        config.POWER = replacement
        return "trading_strategy"

    try:
        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", legacy_classifier)
        legacy = stages._p8_verdict_legacy(claim, bt, {}, False)
        config.POWER = original_power

        def typed_classifier(_claim):
            config.POWER = replacement
            return "trading_strategy"

        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", typed_classifier)
        state, _, inputs = evaluate_typed_atomic(claim, bt, {}, False)
        assert state.verdict == legacy.verdict == "kill"
        assert state.ambiguous_three_fold is False
        assert inputs.power_config is replacement
    finally:
        config.POWER = original_power


def test_dsr_comparison_mutates_later_watch_threshold_identically(monkeypatch):
    original_watch_band = config.DSR_DECISION["watch_band"]

    class ScoreMutator:
        def __init__(self):
            self.comparisons = 0

        def __bool__(self):
            return True

        def __lt__(self, other):
            self.comparisons += 1
            config.DSR_DECISION["watch_band"] = [0.90, 0.90]
            return 0.92 < other

        def __format__(self, spec):
            return format(0.92, spec)

    try:
        legacy_score = ScoreMutator()
        legacy_trace = []
        stages._p8_verdict_legacy(
            _claim(),
            _bt(dsr=legacy_score),
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
            False,
            trace=legacy_trace,
        )
        legacy_state = next(
            event.after for event in legacy_trace
            if event.phase == "base" and event.status == "applied"
        )
        config.DSR_DECISION["watch_band"] = original_watch_band

        typed_score = ScoreMutator()
        state, _, _ = evaluate_typed_atomic(
            _claim(),
            _bt(dsr=typed_score),
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
            False,
        )
        assert state == legacy_state
        assert state.verdict == "research-supported"
        assert typed_score.comparisons == legacy_score.comparisons == 2
    finally:
        config.DSR_DECISION["watch_band"] = original_watch_band


def test_edge_comparison_mutates_later_holdout_threshold_identically(monkeypatch):
    original_threshold = config.HOLDOUT_CONFIRM_PSR

    class EdgeMutator:
        def __init__(self):
            self.comparisons = 0

        def __bool__(self):
            return True

        def __lt__(self, other):
            self.comparisons += 1
            config.HOLDOUT_CONFIRM_PSR = 1.1
            return False

        def __str__(self):
            return "2.0"

    try:
        legacy_edge = EdgeMutator()
        legacy_trace = []
        stages._p8_verdict_legacy(
            _claim(),
            _bt(dsr=0.95, edge_t=legacy_edge),
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
            False,
            trace=legacy_trace,
        )
        legacy_state = next(
            event.after for event in legacy_trace
            if event.phase == "base" and event.status == "applied"
        )
        config.HOLDOUT_CONFIRM_PSR = original_threshold

        typed_edge = EdgeMutator()
        state, _, _ = evaluate_typed_atomic(
            _claim(),
            _bt(dsr=0.95, edge_t=typed_edge),
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
            False,
        )
        assert state == legacy_state
        assert state.verdict == "watch"
        assert typed_edge.comparisons == legacy_edge.comparisons == 1
    finally:
        config.HOLDOUT_CONFIRM_PSR = original_threshold


def test_live_power_mapping_observes_derivation_side_effect_identically(monkeypatch):
    original_floor = config.POWER["realistic_ic_floor"]
    original_z = config.POWER["z_certify"]

    class ZMutator:
        def __init__(self):
            self.divisions = 0

        def __truediv__(self, denominator):
            self.divisions += 1
            config.POWER["realistic_ic_floor"] = 0.20
            return 1.645 / denominator

    try:
        legacy_z = ZMutator()
        config.POWER["z_certify"] = legacy_z
        legacy = stages._p8_verdict_legacy(_claim(), _bt(), {}, False)
        config.POWER["realistic_ic_floor"] = original_floor

        typed_z = ZMutator()
        config.POWER["z_certify"] = typed_z
        state, _, inputs = evaluate_typed_atomic(_claim(), _bt(), {}, False)
        assert state.verdict == legacy.verdict
        assert inputs.power_sufficient is True
        assert typed_z.divisions == legacy_z.divisions == 1
    finally:
        config.POWER["realistic_ic_floor"] = original_floor
        config.POWER["z_certify"] = original_z


def test_fold_comparison_mutates_later_power_threshold_identically(monkeypatch):
    original_threshold = config.POWER["three_fold_min_power"]

    class FoldTMutator:
        def __init__(self):
            self.comparisons = 0

        def __le__(self, other):
            self.comparisons += 1
            config.POWER["three_fold_min_power"] = 0.0
            return False

    def backtest(value):
        return _bt(three_fold={
            "folds": [1.0, -0.1, 1.0],
            "consistent": False,
            "fold_n": [410, 410, 410],
            "min_fold_t": value,
        })

    try:
        legacy_fold = FoldTMutator()
        legacy = stages._p8_verdict_legacy(_claim(), backtest(legacy_fold), {}, False)
        config.POWER["three_fold_min_power"] = original_threshold

        typed_fold = FoldTMutator()
        state, _, _ = evaluate_typed_atomic(
            _claim(), backtest(typed_fold), {}, False,
        )
        assert state.verdict == legacy.verdict == "kill"
        assert state.ambiguous_three_fold is False
        assert typed_fold.comparisons == legacy_fold.comparisons == 1
    finally:
        config.POWER["three_fold_min_power"] = original_threshold


def test_seeded_randomized_base_shadow_parity():
    rng = random.Random(20260713)
    scalar_pool = [None, False, -float("inf"), -1.0, 0.0, 0.899, 0.90,
                   0.949, 0.95, 1.0, float("inf"), float("nan")]
    for case_index in range(12_000):
        n_oos = rng.choice([0, 1, 29, 30, 31, 80, 300, 1100, 2000])
        consistent = rng.choice([True, False])
        fold_n = rng.choice([[], [5, 5, 5], [50, 50, 50], [410, 410, 410]])
        folds = {
            "folds": [rng.uniform(-2, 2) for _ in range(3)],
            "consistent": consistent,
            "fold_n": list(fold_n),
            "min_fold_t": rng.choice([None, -2.0, -1.0, -0.999, 0.0]),
        }
        bt = _bt(
            claim_type="trading_strategy",
            n_oos=n_oos,
            dsr=rng.choice(scalar_pool),
            edge_t=rng.choice(scalar_pool),
            three_fold=folds,
        )
        holdout = {
            "holdout_sharpe": rng.choice(scalar_pool),
            "holdout_psr": rng.choice(scalar_pool),
        }
        try:
            _shadow(bt, holdout)
        except (TypeError, ValueError):
            # Some malformed holdout scalar pairs fail in the base ladder. The
            # exception-parity table above covers those exact type/messages.
            continue
        except Exception as error:  # noqa: BLE001 - attach deterministic case diagnostics
            raise AssertionError(f"randomized base parity case {case_index}: {bt} {holdout}") from error


def test_inconsistent_fold_array_keeps_exact_legacy_rationale_repr():
    fold_values = np.array([1.0, -1.0, 1.0])
    state, inputs = _shadow(_bt(three_fold={
        "folds": fold_values,
        "consistent": False,
        "fold_n": [],
        "min_fold_t": -2.0,
    }))
    assert isinstance(inputs.folds["folds"], np.ndarray)
    assert state.reasons == (f"3-fold Sharpe not sign-stable: {fold_values}",)


@pytest.mark.parametrize(
    "malformed",
    [
        np.array([1.0, 2.0]),
        [1.0],
        {"positive": True},
    ],
)
def test_malformed_holdout_concrete_types_preserve_native_exception(malformed):
    claim = _claim()
    bt = _bt(dsr=0.95)
    holdout = {"holdout_sharpe": malformed, "holdout_psr": 1.0}
    with pytest.raises(Exception) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, holdout, False, trace=[])

    inputs = VerdictInputs.derive(claim, bt, holdout, False)
    assert type(inputs.holdout["holdout_sharpe"]) is type(malformed)
    with pytest.raises(type(legacy_error.value)) as typed_error:
        evaluate_typed_base(inputs)
    assert str(typed_error.value) == str(legacy_error.value)


def test_irrelevant_custom_extensions_are_not_eagerly_frozen_or_rejected():
    class Leaf:
        def __init__(self, value):
            self.value = value

        def __deepcopy__(self, memo):
            raise AssertionError("unused Leaf must not be copied")

    bt = _bt(
        unused_extension=Leaf("backtest"),
        three_fold={
            "folds": [0.5, 0.4, 0.3],
            "consistent": True,
            "fold_n": [400, 400, 400],
            "min_fold_t": 1.0,
            "unused_extension": Leaf("folds"),
        },
    )
    state, _ = _shadow(bt)
    assert state.verdict == "watch"


def test_zero_dimensional_base_values_retain_legacy_identity_until_rule_reached():
    dsr = np.array(0.92)
    edge_t = np.array(2.0)
    n_oos = np.array(1200)
    min_fold_t = np.array(-2.0)
    bt = _bt(
        dsr=dsr,
        edge_t=edge_t,
        n_oos=n_oos,
        three_fold={
            "folds": [1.0, -1.0, 1.0],
            "consistent": False,
            "fold_n": [],
            "min_fold_t": min_fold_t,
        },
    )
    inputs = VerdictInputs.derive(_claim(), bt, {}, False)
    assert inputs.dsr is inputs.score is dsr
    assert inputs.edge_t is edge_t
    assert inputs.n_oos_raw is n_oos
    assert inputs.min_fold_t is min_fold_t


def test_blocked_custom_values_do_not_invoke_deepcopy_or_preempt_first_rule():
    class BlockedValue:
        def __bool__(self):
            return True

        def __deepcopy__(self, memo):
            raise AssertionError("snapshot must not invoke arbitrary deepcopy")

        def __lt__(self, other):
            raise AssertionError("blocked comparison must not run")

        def __le__(self, other):
            raise AssertionError("blocked comparison must not run")

        def __ge__(self, other):
            raise AssertionError("blocked comparison must not run")

    dsr = BlockedValue()
    edge_t = BlockedValue()
    min_fold_t = BlockedValue()
    holdout_value = BlockedValue()
    bt = _bt(
        n_oos=1,
        dsr=dsr,
        edge_t=edge_t,
        three_fold={
            "folds": [1.0, -1.0, 1.0],
            "consistent": False,
            "fold_n": [],
            "min_fold_t": min_fold_t,
        },
    )
    holdout = {
        "holdout_sharpe": holdout_value,
        "holdout_psr": holdout_value,
    }
    legacy = stages._p8_verdict_legacy(_claim(), bt, holdout, False)
    assert legacy.verdict == "insufficient_data"

    inputs = VerdictInputs.derive(_claim(), bt, holdout, False)
    state, trace = evaluate_typed_base(inputs)
    assert state.verdict == "insufficient_data"
    assert inputs.dsr is dsr
    assert inputs.score is dsr
    assert inputs.edge_t is edge_t
    assert inputs.min_fold_t is min_fold_t
    assert inputs.holdout["holdout_sharpe"] is holdout_value
    assert trace == ()


ROBUSTNESS_KILL_REASONS = (
    "regime_mismatch",
    "regime_fragile",
    "edge_ci_zero",
    "no_signal_alignment",
    "walk_forward_drift",
    "overfit_cpcv",
    "parameter_fragile",
)


def _robustness_defects(*active):
    active = set(active)
    regime = {}
    if 0 in active:
        regime.update({
            "declared_regime": {"scheme": "vol_regime", "label": "high_vol"},
            "adheres": False,
            "adherence": {"trade_share": 0.2, "top_edge_label": "low_vol"},
        })
    if 1 in active:
        regime.update({"fragile": True, "fragile_reason": "one bucket"})
    return _bt(
        regime=regime,
        bootstrap=(
            {"edge_ci_includes_zero": True, "ci": 0.9, "edge_ci": [-0.1, 0.1]}
            if 2 in active else {}
        ),
        permutation=({"p_value": 0.5} if 3 in active else {}),
        walk_forward=(
            {"per_window_sharpe": [1.0, -1.0], "consistent": False}
            if 4 in active else {}
        ),
        cpcv=(
            {
                "ran": True,
                "overfit": True,
                "prob_oos_loss": 0.8,
                "median_oos_sharpe": -0.2,
                "combos_used": 12,
            }
            if 5 in active else {}
        ),
        parameter_fragility=(
            {"ran": True, "fragile": True, "positive_frac": 0.25, "n_configs": 8}
            if 6 in active else {}
        ),
    )


@pytest.mark.parametrize("winner", range(7))
def test_each_typed_robustness_rule_matches_legacy(winner):
    state, _ = _robustness_shadow(_robustness_defects(winner))
    assert state.verdict == "kill"
    assert state.kill_reason == ROBUSTNESS_KILL_REASONS[winner]


@pytest.mark.parametrize(
    ("earlier", "later"),
    [(earlier, later) for earlier in range(7) for later in range(earlier + 1, 7)],
)
def test_all_pairwise_robustness_precedence(earlier, later):
    state, _ = _robustness_shadow(_robustness_defects(earlier, later))
    assert state.kill_reason == ROBUSTNESS_KILL_REASONS[earlier]


def test_robustness_phase_is_ineligible_after_base_kill():
    bt = _robustness_defects(*range(7))
    bt["dsr"] = 0.1
    state, inputs = _robustness_shadow(bt)
    assert state.kill_reason == "no_oos_edge"
    _, trace = evaluate_typed_through_robustness(inputs)
    robustness = [event for event in trace if event.phase == "robustness"]
    assert all(event.status == "phase_ineligible" for event in robustness)


def test_permutation_threshold_is_strict_and_nan_is_inert(monkeypatch):
    threshold = config.ROBUSTNESS_GATES["permutation_kill_p"]
    state, _ = _robustness_shadow(_bt(permutation={"p_value": threshold}))
    assert state.verdict == "watch"
    state, _ = _robustness_shadow(
        _bt(permutation={"p_value": math.nextafter(threshold, math.inf)}),
    )
    assert state.kill_reason == "no_signal_alignment"
    for value in (None, False, float("nan")):
        state, _ = _robustness_shadow(_bt(permutation={"p_value": value}))
        assert state.verdict == "watch"
    state, _ = _robustness_shadow(_bt(permutation={"p_value": float("inf")}))
    assert state.kill_reason == "no_signal_alignment"


def test_missing_permutation_threshold_is_not_read_when_p_value_is_none(monkeypatch):
    monkeypatch.setattr(
        config,
        "ROBUSTNESS_GATES",
        {"kill_if_edge_ci_includes_zero": False},
    )
    state, _ = _robustness_shadow(_bt(permutation={"p_value": None}))
    assert state.verdict == "watch"


def test_missing_permutation_threshold_raises_only_when_p_value_is_present(monkeypatch):
    monkeypatch.setattr(
        config,
        "ROBUSTNESS_GATES",
        {"kill_if_edge_ci_includes_zero": False},
    )
    claim = _claim()
    bt = _bt(permutation={"p_value": 0.5})
    with pytest.raises(KeyError) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, {}, False)

    inputs = VerdictInputs.derive(claim, bt, {}, False)
    evaluate_typed_base(inputs)
    inputs = derive_typed_robustness_inputs(inputs, claim, bt)
    with pytest.raises(KeyError) as typed_error:
        evaluate_typed_through_robustness(inputs)
    assert typed_error.value.args == legacy_error.value.args


def test_claim_declared_regime_is_the_legacy_fallback():
    claim = _claim(
        declared_regime={"scheme": "vol_regime", "label": "high_vol"},
    )
    bt = _bt(regime={
        "adheres": False,
        "adherence": {"trade_share": 0.2, "top_edge_label": "low_vol"},
    })
    state, inputs = _robustness_shadow(bt, claim=claim)
    assert state.kill_reason == "regime_mismatch"
    assert inputs.declared_regime == claim.declared_regime


@pytest.mark.parametrize(
    ("gate", "defect"),
    [
        ("kill_if_regime_fragile", 1),
        ("kill_if_edge_ci_includes_zero", 2),
        ("kill_if_walk_forward_inconsistent", 4),
        ("kill_if_cpcv_overfit", 5),
    ],
)
def test_disabled_robustness_gate_matches_legacy(monkeypatch, gate, defect):
    monkeypatch.setitem(config.ROBUSTNESS_GATES, gate, False)
    state, _ = _robustness_shadow(_robustness_defects(defect))
    assert state.verdict == "watch"


def test_identity_checks_do_not_treat_zero_as_false_singleton():
    state, _ = _robustness_shadow(_bt(
        regime={
            "declared_regime": {"scheme": "vol_regime", "label": "high_vol"},
            "adheres": 0,
        },
        walk_forward={"per_window_sharpe": [1.0], "consistent": 0},
    ))
    assert state.verdict == "watch"


@pytest.mark.parametrize(
    "changes",
    [
        {"bootstrap": {"edge_ci_includes_zero": True, "ci": "bad", "edge_ci": []}},
        {"permutation": {"p_value": [1.0]}},
        {
            "regime": {
                "declared_regime": ["not", "mapping"],
                "adheres": False,
            },
        },
        {
            "walk_forward": {
                "per_window_sharpe": np.array([1.0, -1.0]),
                "consistent": False,
            },
        },
    ],
)
def test_robustness_malformed_native_exception_parity(changes):
    claim = _claim()
    bt = _bt(**changes)
    with pytest.raises(Exception) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, {}, False, trace=[])

    inputs = VerdictInputs.derive(claim, bt, {}, False)
    evaluate_typed_base(inputs)
    inputs = derive_typed_robustness_inputs(inputs, claim, bt)
    with pytest.raises(type(legacy_error.value)) as typed_error:
        evaluate_typed_through_robustness(inputs, backtest=bt)
    assert str(typed_error.value) == str(legacy_error.value)


def test_genuine_cscv_pbo_uses_legacy_shallow_local_without_mutating_source():
    candidate_a = [1.0] * 10 + [-1.0] * 10
    candidate_b = [-1.0] * 10 + [1.0] * 10
    candidates = {"a": candidate_a, "b": candidate_b}
    cpcv = {
        "ran": False,
        "n_groups": 2,
        "splits": [{"test_groups": [0]}, {"test_groups": [1]}],
    }
    bt = _bt(cpcv=cpcv, cpcv_candidate_oos_series=candidates)
    state, inputs = _robustness_shadow(bt)
    assert state.verdict == "watch"
    assert inputs.cpcv["pbo"] == 1.0
    assert "pbo" not in cpcv

    assert inputs.cpcv["pbo"] == 1.0
    assert inputs.cpcv is not cpcv
    assert inputs.cpcv["splits"] is cpcv["splits"]


def test_robustness_derivation_retains_legacy_binding_shapes_until_rule_reached():
    bt = _robustness_defects(6)
    for key in ("bootstrap", "permutation", "regime", "walk_forward"):
        bt[key]["unused_sentinel"] = key
    inputs = VerdictInputs.derive(_claim(), bt, {}, False)
    inputs = derive_typed_robustness_inputs(inputs, _claim(), bt)
    assert inputs.bootstrap is bt["bootstrap"]
    assert inputs.permutation is bt["permutation"]
    assert inputs.regime is bt["regime"]
    assert inputs.parameter_fragility is bt["parameter_fragility"]
    assert inputs.walk_forward is None
    assert inputs.cpcv is not bt["cpcv"]
    assert dict(inputs.cpcv) == bt["cpcv"]


def test_classifier_side_effect_on_robustness_gates_matches_legacy(monkeypatch):
    original = config.ROBUSTNESS_GATES["permutation_kill_p"]
    claim = _claim()
    bt = _bt(claim_type="", permutation={"p_value": 0.5})
    try:
        def legacy_classifier(_claim):
            config.ROBUSTNESS_GATES["permutation_kill_p"] = 0.9
            return "trading_strategy"

        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", legacy_classifier)
        legacy = stages._p8_verdict_legacy(claim, bt, {}, False)

        config.ROBUSTNESS_GATES["permutation_kill_p"] = original

        def typed_classifier(_claim):
            config.ROBUSTNESS_GATES["permutation_kill_p"] = 0.9
            return "trading_strategy"

        monkeypatch.setattr(stages.fidelity_memory, "classify_claim_type", typed_classifier)
        state, _, inputs = evaluate_typed_atomic(
            claim, bt, {}, False, through_robustness=True,
        )
        assert state.verdict == legacy.verdict
        assert state.verdict == "watch"
        assert inputs.robustness_gates is config.ROBUSTNESS_GATES
    finally:
        config.ROBUSTNESS_GATES["permutation_kill_p"] = original


def test_regime_fragility_truthiness_mutates_later_gate_identically(monkeypatch):
    original_threshold = config.ROBUSTNESS_GATES["permutation_kill_p"]

    class FragilityMutator:
        def __init__(self):
            self.truth_reads = 0

        def __bool__(self):
            self.truth_reads += 1
            config.ROBUSTNESS_GATES["permutation_kill_p"] = 0.9
            return False

    def backtest(value):
        return _bt(
            regime={"fragile": value},
            permutation={"p_value": 0.5},
        )

    try:
        legacy_fragility = FragilityMutator()
        legacy = stages._p8_verdict_legacy(
            _claim(), backtest(legacy_fragility), {}, False,
        )
        config.ROBUSTNESS_GATES["permutation_kill_p"] = original_threshold

        typed_fragility = FragilityMutator()
        state, _, inputs = evaluate_typed_atomic(
            _claim(),
            backtest(typed_fragility),
            {},
            False,
            through_robustness=True,
        )
        assert state.verdict == legacy.verdict == "watch"
        assert typed_fragility.truth_reads == legacy_fragility.truth_reads == 1
        assert inputs.robustness_gates is config.ROBUSTNESS_GATES
    finally:
        config.ROBUSTNESS_GATES["permutation_kill_p"] = original_threshold


def test_earlier_robustness_winner_blocks_unknown_hook_values():
    class Blocked:
        def __bool__(self):
            raise AssertionError("blocked truthiness must not run")

        def __deepcopy__(self, memo):
            raise AssertionError("snapshot must not invoke deepcopy")

    blocked = Blocked()
    bt = _robustness_defects(0)
    bt.update({
        "bootstrap": {"edge_ci_includes_zero": blocked},
        "permutation": {"p_value": blocked},
        "walk_forward": {"per_window_sharpe": blocked, "consistent": False},
        "parameter_fragility": {"ran": blocked, "fragile": blocked},
    })
    state, _ = _robustness_shadow(bt)
    assert state.kill_reason == "regime_mismatch"


class _RaisingWalkForward:
    def __bool__(self):
        raise RuntimeError("walk_forward bool reached")

    def __deepcopy__(self, memo):
        raise AssertionError("walk_forward snapshot must not invoke deepcopy")


def test_earlier_regime_winner_does_not_read_walk_forward_truthiness():
    bt = _robustness_defects(0)
    bt["walk_forward"] = _RaisingWalkForward()
    state, _ = _robustness_shadow(bt)
    assert state.kill_reason == "regime_mismatch"


def test_base_ineligible_kill_does_not_read_walk_forward_truthiness():
    state, _ = _robustness_shadow(
        _bt(dsr=0.1, walk_forward=_RaisingWalkForward()),
    )
    assert state.kill_reason == "no_oos_edge"


def test_reached_walk_forward_truthiness_preserves_native_exception_parity():
    claim = _claim()
    bt = _bt(walk_forward=_RaisingWalkForward())
    with pytest.raises(RuntimeError) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, {}, False)

    inputs = VerdictInputs.derive(claim, bt, {}, False)
    evaluate_typed_base(inputs)
    inputs = derive_typed_robustness_inputs(inputs, claim, bt)
    with pytest.raises(RuntimeError) as typed_error:
        evaluate_typed_through_robustness(inputs, backtest=bt)
    assert str(typed_error.value) == str(legacy_error.value)


def test_deliberately_reordered_robustness_rules_fail_shadow_parity():
    reordered = (ROBUSTNESS_RULES[1], ROBUSTNESS_RULES[0], *ROBUSTNESS_RULES[2:])
    with pytest.raises(RuleTraceMismatch):
        _robustness_shadow(_robustness_defects(0, 1), rules=reordered)


def test_seeded_randomized_robustness_shadow_parity():
    rng = random.Random(20260714)
    p_values = [None, False, 0.0, 0.1, 0.1000001, 1.0, float("nan"), float("inf")]
    for case_index in range(10_000):
        regime = {}
        if rng.random() < 0.3:
            regime["declared_regime"] = {"scheme": "vol", "label": "high"}
            regime["adheres"] = rng.choice([True, False, 0, 1, None])
            regime["adherence"] = {
                "trade_share": rng.random(),
                "top_edge_label": rng.choice(["high", "low", None]),
            }
        regime["fragile"] = rng.choice([True, False, None, 0, 1])
        regime["fragile_reason"] = rng.choice(["bucket", None])
        bt = _bt(
            regime=regime,
            bootstrap={
                "edge_ci_includes_zero": rng.choice([True, False, None, 0, 1]),
                "ci": rng.choice([0.9, 0.95]),
                "edge_ci": [-0.1, 0.1],
            },
            permutation={"p_value": rng.choice(p_values)},
            walk_forward={
                "per_window_sharpe": rng.choice([[], [1.0], [1.0, -1.0], None]),
                "consistent": rng.choice([True, False, 0, 1, None]),
            },
            cpcv={
                "ran": rng.choice([True, False, None, 0, 1]),
                "overfit": rng.choice([True, False, None, 0, 1]),
                "prob_oos_loss": rng.random(),
                "median_oos_sharpe": rng.uniform(-1, 1),
                "combos_used": rng.randint(1, 20),
            },
            parameter_fragility={
                "ran": rng.choice([True, False, None, 0, 1]),
                "fragile": rng.choice([True, False, None, 0, 1]),
                "positive_frac": rng.random(),
                "n_configs": rng.randint(1, 20),
            },
        )
        try:
            _robustness_shadow(bt)
        except Exception as error:  # noqa: BLE001 - deterministic case diagnostics
            raise AssertionError(
                f"randomized robustness parity case {case_index}: {bt}"
            ) from error


def _research_bt(**changes):
    return _bt(
        dsr=0.95,
        cost_provenance="measured",
        **changes,
    )


def _prefix_events(trace):
    return {
        event.rule_id: event
        for event in trace
        if event.rule_id in SEQUENTIAL_PREFIX_RULE_IDS
    }


def test_sequential_prefix_has_exact_order_and_default_statuses():
    state, _, trace = _sequential_shadow()
    events = [event for event in trace if event.rule_id in SEQUENTIAL_PREFIX_RULE_IDS]
    assert [event.rule_id for event in events] == list(SEQUENTIAL_PREFIX_RULE_IDS)
    assert state.verdict == "watch"
    assert all(
        event.status in {"applied", "not_applicable"} for event in events
    )
    assert _prefix_events(trace)["checkpoint.reached_research_supported"].status == "not_applicable"


@pytest.mark.parametrize("cap_only", [True, False])
def test_tail_gate_cap_and_hard_kill_modes(monkeypatch, cap_only):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": cap_only})
    bt = _research_bt(tail={
        "asymmetric": True, "skew": -4.0, "tail_ratio": 8.0, "max_loss": -0.9,
    })
    state, inputs, trace = _sequential_shadow(
        bt,
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
    )
    assert inputs.tail_asymmetric is True
    assert _prefix_events(trace)["tail.warning_and_gate"].status == "applied"
    if cap_only:
        assert state.verdict == "watch"
        assert "tail-asymmetric: capped to watch" in state.reasons
    else:
        assert state.verdict == "kill"
        assert state.kill_reason == "tail_asymmetric"


def test_tail_warning_preserves_prior_kill(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": False})
    state, _, _ = _sequential_shadow(_bt(
        dsr=0.1,
        tail={"asymmetric": True, "skew": -4, "tail_ratio": 9, "max_loss": -1},
    ))
    assert state.verdict == "kill"
    assert state.kill_reason == "no_oos_edge"
    assert state.reasons[-1].startswith("tail-asymmetric widow-maker warning")


@pytest.mark.parametrize(
    "claim_type",
    [
        "predictive_regression", "factor_spanning", "cross_sectional_sort",
        "event_study", "forecast_skill",
    ],
)
def test_non_trading_types_are_tail_capacity_and_cost_gate_exempt(
    monkeypatch, claim_type,
):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": False})
    monkeypatch.setattr(config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 2.0})
    state, inputs, _ = _sequential_shadow(_bt(
        claim_type=claim_type,
        capacity_usd=None,
        tail={"asymmetric": True},
        cost_sensitivity={"margin": 0.1},
    ))
    assert inputs.tail_asymmetric is False
    assert state.verdict == "watch"
    assert "capacity not estimable" not in state.reasons
    assert state.kill_reason is None


@pytest.mark.parametrize(
    ("claim_type", "strategy", "expected_fragment"),
    [
        ("predictive_regression", False, "predictive relationship confirmed OOS"),
        ("factor_spanning", False, "factor alpha confirmed OOS"),
        ("factor_spanning", True, "self-described tradeable strategy"),
        ("cross_sectional_sort", False, "cross-sectional sort spread confirmed OOS"),
        ("cross_sectional_sort", True, "tradeable sort strategy"),
        ("event_study", False, "event-study CAR confirmed OOS"),
        ("event_study", True, "tradeable event strategy"),
        ("forecast_skill", False, "forecast skill confirmed OOS"),
    ],
)
def test_all_non_trading_claim_caps_and_strategy_variants(
    claim_type, strategy, expected_fragment,
):
    claim = _claim(
        statement="a long-short trading strategy" if strategy else "a measured relation",
    )
    state, _, _ = _sequential_shadow(
        _research_bt(claim_type=claim_type),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
        claim,
    )
    assert any(expected_fragment in reason for reason in state.reasons)
    if claim_type in {"cross_sectional_sort", "event_study", "forecast_skill"} or strategy:
        assert state.verdict == "watch"


@pytest.mark.parametrize(
    "cue",
    [
        "strategy", "strategies", "rebalance monthly", "long-short",
        "goes long winners", "short losers", "portfolio then rebalance",
        "trading strategy",
    ],
)
def test_strategy_framing_regex_cues(cue):
    state, _, _ = _sequential_shadow(
        _research_bt(claim_type="factor_spanning"),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
        _claim(statement=cue),
    )
    assert state.verdict == "watch"
    assert any("self-described tradeable strategy" in r for r in state.reasons)


def test_provided_series_provenance_cap_and_tail_caveat(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    state, inputs, _ = _sequential_shadow(
        _research_bt(
            claim_type="provided_series_statistic",
            tail={"asymmetric": True},
        ),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
    )
    assert inputs.provided_series_provenance == "unverified_construction"
    assert state.verdict == "watch"
    assert any("provided-series claim" in reason for reason in state.reasons)
    assert any("provided-series caveat" in reason for reason in state.reasons)


@pytest.mark.parametrize(
    ("source_type", "unanchored"),
    [
        ("external_source", False), ("confirmation", False),
        ("generated_hypothesis", True), ("synthesized_hypothesis", True),
        ("chat", True),
    ],
)
def test_source_provenance_and_unanchored_cap(source_type, unanchored):
    state, inputs, _ = _sequential_shadow(
        _research_bt(),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
        _claim(source_type=source_type),
    )
    assert inputs.unanchored is unanchored
    assert inputs.fidelity_provenance == (
        "self-authored-unanchored" if unanchored else "external-source"
    )
    assert any("lacks an external anchor" in r for r in state.reasons) is unanchored


def test_invalid_source_type_exception_parity():
    claim = _claim()
    claim.source_type = "invalid"
    bt = _bt(claim_type="trading_strategy")
    with pytest.raises(ValueError) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, {}, False)
    with pytest.raises(ValueError) as typed_error:
        evaluate_typed_atomic(
            claim, bt, {}, False, through_advisory_capacity_ci=True,
        )
    assert str(typed_error.value) == str(legacy_error.value)


def test_modeled_and_measured_cost_caps(monkeypatch):
    monkeypatch.setattr(config, "COST_PROVENANCE", "modeled")
    modeled, modeled_inputs, _ = _sequential_shadow(
        _bt(dsr=0.95), {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
    )
    measured, measured_inputs, _ = _sequential_shadow(
        _research_bt(), {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
    )
    assert modeled_inputs.measured_costs is False
    assert modeled.verdict == "watch"
    assert measured_inputs.measured_costs is True
    assert measured.verdict == "research-supported"


@pytest.mark.parametrize(
    ("post_sample", "missing"),
    [
        ({}, False),
        ({"declared": False, "data_end": "2026", "sample_end": None}, True),
        ({"declared": True, "post_years": None}, True),
        ({"declared": True, "post_years": 0.999}, True),
        ({"declared": True, "post_years": 1.0}, False),
        ({"declared": True, "post_years": float("inf")}, False),
        ({"declared": True, "post_years": float("nan")}, False),
    ],
)
def test_post_sample_absent_incomplete_and_boundaries(monkeypatch, post_sample, missing):
    monkeypatch.setattr(config, "POST_SAMPLE", {"enabled": True, "min_post_years": 1.0})
    state, _, _ = _sequential_shadow(
        _research_bt(post_sample=post_sample),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
    )
    assert state.post_sample_missing is missing
    assert any("no post-sample evidence" in r for r in state.reasons) is missing


@pytest.mark.parametrize(
    ("margin", "initial_research", "expected"),
    [
        (1.499, False, ("watch", None)),
        (1.5, False, ("watch", None)),
        (float("inf"), False, ("watch", None)),
        (float("nan"), False, ("watch", None)),
        (1.499, True, ("watch", None)),
    ],
)
def test_cost_sensitivity_boundaries_and_watch_cap(
    monkeypatch, margin, initial_research, expected,
):
    monkeypatch.setattr(config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5})
    bt = (_research_bt if initial_research else _bt)(
        cost_sensitivity={"margin": margin},
    )
    holdout = (
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0}
        if initial_research else {}
    )
    state, _, _ = _sequential_shadow(bt, holdout)
    assert (state.verdict, state.kill_reason) == expected


def test_capacity_advisories_visibility_and_multi_cap_order(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    monkeypatch.setattr(config, "COST_PROVENANCE", "modeled")
    state, _, _ = _sequential_shadow(
        _bt(
            dsr=0.95,
            capacity_usd=None,
            tail={"asymmetric": True},
            capacity_ci={"conditional_on_positive_edge": True, "p_positive_edge": 0.7},
        ),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
        _claim(source_type="chat"),
    )
    fragments = [
        "tail-asymmetric widow-maker warning",
        "tail-asymmetric: capped to watch",
        "capacity not estimable",
        "MODELED placeholders",
        "lacks an external anchor",
        "capacity CI conditional on positive edge",
    ]
    positions = [next(i for i, reason in enumerate(state.reasons) if f in reason) for f in fragments]
    assert positions == sorted(positions)


def test_late_claim_framing_hook_is_not_read_for_unrelated_type():
    class ClaimLike:
        claim_id = "claim-like"
        source_type = "external_source"
        declared_regime = None

        @property
        def statement(self):
            raise AssertionError("unrelated claim framing must stay blocked")

        @property
        def mechanism(self):
            raise AssertionError("unrelated claim framing must stay blocked")

    state, _, _ = _sequential_shadow(
        _bt(claim_type="trading_strategy"), claim=ClaimLike(),
    )
    assert state.verdict == "watch"


def test_tail_side_effect_on_later_cost_provenance_matches_legacy(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    monkeypatch.setattr(config, "COST_PROVENANCE", "modeled")

    class TailMutator:
        def __bool__(self):
            config.COST_PROVENANCE = "measured"
            return False

    def run_typed():
        return evaluate_typed_atomic(
            _claim(),
            _bt(dsr=0.95, tail={"asymmetric": TailMutator()}, cost_provenance=None),
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
            False,
            through_advisory_capacity_ci=True,
        )[0]

    legacy = stages._p8_verdict_legacy(
        _claim(),
        _bt(dsr=0.95, tail={"asymmetric": TailMutator()}, cost_provenance=None),
        {"holdout_sharpe": 1.0, "holdout_psr": 1.0},
        False,
    )
    config.COST_PROVENANCE = "modeled"
    typed = run_typed()
    assert typed.verdict == legacy.verdict == "research-supported"


@pytest.mark.parametrize(
    "changes",
    [
        {"post_sample": {"declared": True, "post_years": "bad"}},
        {"cost_sensitivity": {"margin": "bad"}},
    ],
)
def test_sequential_malformed_native_exception_parity(monkeypatch, changes):
    monkeypatch.setattr(config, "POST_SAMPLE", {"enabled": True, "min_post_years": 1.0})
    monkeypatch.setattr(config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5})
    claim = _claim()
    bt = _bt(**changes)
    with pytest.raises(Exception) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, {}, False)
    with pytest.raises(type(legacy_error.value)) as typed_error:
        evaluate_typed_atomic(
            claim, bt, {}, False, through_advisory_capacity_ci=True,
        )
    assert str(typed_error.value) == str(legacy_error.value)


def test_deliberately_reordered_sequential_trace_fails_comparator():
    claim = _claim()
    bt = _bt()
    legacy_trace = []
    stages._p8_verdict_legacy(claim, bt, {}, False, trace=legacy_trace)
    typed_trace_sink = []
    _, _events, _ = evaluate_typed_atomic(
        claim, bt, {}, False, through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    reordered = list(typed_trace)
    prefix_indices = [
        index for index, event in enumerate(reordered)
        if event.rule_id in SEQUENTIAL_PREFIX_RULE_IDS
    ]
    first, second = prefix_indices[:2]
    reordered[first], reordered[second] = reordered[second], reordered[first]
    with pytest.raises(RuleTraceMismatch):
        assert_typed_sequential_prefix_matches_legacy(tuple(reordered), legacy_trace)


def test_sequential_supported_sources_are_isolated_after_atomic_call(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    monkeypatch.setattr(
        config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5},
    )
    tail = {"asymmetric": True, "skew": [-1.0]}
    post = {"declared": True, "post_years": 2.0}
    cost = {"margin": 2.0}
    capacity = {"conditional_on_positive_edge": True, "p_positive_edge": 0.8}
    bt = _bt(tail=tail, post_sample=post, cost_sensitivity=cost, capacity_ci=capacity)
    _, inputs, _ = _sequential_shadow(bt)
    tail["skew"].append(-9.0)
    post["post_years"] = 0.0
    cost["margin"] = 0.0
    capacity["p_positive_edge"] = 0.0
    assert inputs.tail["skew"] == [-1.0]
    assert inputs.post_sample["post_years"] == 2.0
    assert inputs.cost_sensitivity["margin"] == 2.0
    assert inputs.capacity_ci["p_positive_edge"] == 0.8


def _released_memoryview():
    value = memoryview(b"unread")
    value.release()
    return value


def test_disabled_tail_does_not_snapshot_unread_released_sibling(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": False})
    tail = {"asymmetric": False, "skew": _released_memoryview()}
    state, inputs, _ = _sequential_shadow(_bt(tail=tail))
    assert state.verdict == "watch"
    assert dict(inputs.tail) == {}


def test_reached_false_tail_asymmetry_is_recorded_but_warning_sibling_is_not(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True})
    tail = {"asymmetric": False, "skew": _released_memoryview()}
    state, inputs, _ = _sequential_shadow(_bt(tail=tail))
    assert state.verdict == "watch"
    assert inputs.tail["asymmetric"] is False
    assert "skew" not in inputs.tail


def test_non_trading_tail_records_asymmetry_but_not_warning_siblings(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True})
    tail = {"asymmetric": True, "skew": _released_memoryview()}
    state, inputs, _ = _sequential_shadow(
        _bt(claim_type="predictive_regression", tail=tail),
    )
    assert state.verdict == "watch"
    assert inputs.tail["asymmetric"] is True
    assert "skew" not in inputs.tail


def test_consumed_released_tail_value_retains_identity_after_warning(monkeypatch):
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    released = _released_memoryview()
    tail = {
        "asymmetric": True,
        "skew": released,
        "tail_ratio": 8.0,
        "max_loss": -1.0,
    }
    state, inputs, _ = _sequential_shadow(_bt(tail=tail))
    assert state.verdict == "watch"
    assert inputs.tail["skew"] is released


def test_disabled_post_sample_does_not_snapshot_unread_released_sibling(monkeypatch):
    monkeypatch.setattr(config, "POST_SAMPLE", {"enabled": False})
    post = {"declared": True, "data_end": _released_memoryview()}
    state, inputs, _ = _sequential_shadow(_bt(post_sample=post))
    assert state.verdict == "watch"
    assert dict(inputs.post_sample) == {}


def test_consumed_released_post_reason_value_retains_identity(monkeypatch):
    monkeypatch.setattr(config, "POST_SAMPLE", {"enabled": True, "min_post_years": 1.0})
    released = _released_memoryview()
    post = {
        "declared": False,
        "post_years": 0.0,
        "data_end": released,
        "sample_end": None,
    }
    state, inputs, _ = _sequential_shadow(_bt(post_sample=post))
    assert state.post_sample_missing is True
    assert inputs.post_sample["data_end"] is released


def test_disabled_cost_gate_does_not_snapshot_unread_released_margin(monkeypatch):
    monkeypatch.setattr(config, "COST_SENSITIVITY_GATE", {"enabled": False})
    cost = {"margin": _released_memoryview()}
    state, inputs, _ = _sequential_shadow(_bt(cost_sensitivity=cost))
    assert state.verdict == "watch"
    assert dict(inputs.cost_sensitivity) == {}


def test_capacity_false_condition_does_not_snapshot_unread_probability():
    capacity = {
        "conditional_on_positive_edge": False,
        "p_positive_edge": _released_memoryview(),
    }
    state, inputs, _ = _sequential_shadow(_bt(capacity_ci=capacity))
    assert state.verdict == "watch"
    assert inputs.capacity_ci["conditional_on_positive_edge"] is False
    assert "p_positive_edge" not in inputs.capacity_ci


def test_consumed_released_capacity_probability_retains_identity():
    released = _released_memoryview()
    capacity = {
        "conditional_on_positive_edge": True,
        "p_positive_edge": released,
    }
    state, inputs, _ = _sequential_shadow(_bt(capacity_ci=capacity))
    assert state.verdict == "watch"
    assert inputs.capacity_ci["p_positive_edge"] is released


def test_tail_gate_hook_mutates_live_asymmetry_before_tail_read(monkeypatch):
    class EnabledMutator:
        def __init__(self, source):
            self.source = source

        def __bool__(self):
            self.source["asymmetric"] = True
            return True

        def __deepcopy__(self, memo):
            raise AssertionError("config hook must not be copied")

    claim = _claim()
    holdout = {"holdout_sharpe": 1.0, "holdout_psr": 1.0}
    legacy_tail = {"asymmetric": False, "skew": -4.0}
    monkeypatch.setattr(
        config, "TAIL_RISK_GATE",
        {"enabled": EnabledMutator(legacy_tail), "cap_only": True},
    )
    legacy_trace = []
    stages._p8_verdict_legacy(
        claim, _research_bt(tail=legacy_tail), holdout, False, trace=legacy_trace,
    )

    typed_tail = {"asymmetric": False, "skew": -4.0}
    config.TAIL_RISK_GATE = {
        "enabled": EnabledMutator(typed_tail), "cap_only": True,
    }
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        _research_bt(tail=typed_tail),
        holdout,
        False,
        through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_sequential_prefix_matches_legacy(typed_trace, legacy_trace)
    assert state.verdict == "watch"
    assert inputs.tail["asymmetric"] is True


def test_tail_value_hook_mutates_live_warning_sibling(monkeypatch):
    class AsymmetryMutator:
        def __init__(self, source):
            self.source = source

        def __bool__(self):
            self.source["skew"] = -9.0
            return True

    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    claim = _claim()
    legacy_tail = {"asymmetric": None, "skew": -1.0}
    legacy_tail["asymmetric"] = AsymmetryMutator(legacy_tail)
    legacy_trace = []
    stages._p8_verdict_legacy(claim, _bt(tail=legacy_tail), {}, False, trace=legacy_trace)

    typed_tail = {"asymmetric": None, "skew": -1.0}
    typed_tail["asymmetric"] = AsymmetryMutator(typed_tail)
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        _bt(tail=typed_tail),
        {},
        False,
        through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_sequential_prefix_matches_legacy(typed_trace, legacy_trace)
    assert any("skew=-9.0" in reason for reason in state.reasons)
    assert inputs.tail["skew"] == -9.0


def test_post_config_hook_mutates_live_post_years(monkeypatch):
    class EnabledMutator:
        def __init__(self, source):
            self.source = source

        def __bool__(self):
            self.source["post_years"] = 2.0
            return True

    claim = _claim()
    legacy_post = {"declared": True, "post_years": 0.5}
    monkeypatch.setattr(
        config, "POST_SAMPLE",
        {"enabled": EnabledMutator(legacy_post), "min_post_years": 1.0},
    )
    legacy_trace = []
    stages._p8_verdict_legacy(claim, _bt(post_sample=legacy_post), {}, False, trace=legacy_trace)

    typed_post = {"declared": True, "post_years": 0.5}
    config.POST_SAMPLE = {
        "enabled": EnabledMutator(typed_post), "min_post_years": 1.0,
    }
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        _bt(post_sample=typed_post),
        {},
        False,
        through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_sequential_prefix_matches_legacy(typed_trace, legacy_trace)
    assert state.post_sample_missing is False
    assert inputs.post_sample["post_years"] == 2.0


def test_cost_gate_hook_mutates_live_margin(monkeypatch):
    class EnabledMutator:
        def __init__(self, source):
            self.source = source

        def __bool__(self):
            self.source["margin"] = 2.0
            return True

    claim = _claim()
    legacy_cost = {"margin": 1.0}
    monkeypatch.setattr(
        config, "COST_SENSITIVITY_GATE",
        {"enabled": EnabledMutator(legacy_cost), "min_margin": 1.5},
    )
    legacy_trace = []
    stages._p8_verdict_legacy(
        claim, _bt(cost_sensitivity=legacy_cost), {}, False, trace=legacy_trace,
    )

    typed_cost = {"margin": 1.0}
    config.COST_SENSITIVITY_GATE = {
        "enabled": EnabledMutator(typed_cost), "min_margin": 1.5,
    }
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        _bt(cost_sensitivity=typed_cost),
        {},
        False,
        through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_sequential_prefix_matches_legacy(typed_trace, legacy_trace)
    assert state.verdict == "watch"
    assert inputs.cost_sensitivity["margin"] == 2.0


def test_capacity_condition_hook_mutates_live_probability_sibling():
    class ConditionalMutator:
        def __init__(self, source):
            self.source = source

        def __bool__(self):
            self.source["p_positive_edge"] = 0.9
            return True

    claim = _claim()
    legacy_capacity = {
        "conditional_on_positive_edge": None, "p_positive_edge": 0.2,
    }
    legacy_capacity["conditional_on_positive_edge"] = ConditionalMutator(
        legacy_capacity,
    )
    legacy_trace = []
    stages._p8_verdict_legacy(
        claim, _bt(capacity_ci=legacy_capacity), {}, False, trace=legacy_trace,
    )

    typed_capacity = {
        "conditional_on_positive_edge": None, "p_positive_edge": 0.2,
    }
    typed_capacity["conditional_on_positive_edge"] = ConditionalMutator(
        typed_capacity,
    )
    typed_trace_sink = []
    state, _events, inputs = evaluate_typed_atomic(
        claim,
        _bt(capacity_ci=typed_capacity),
        {},
        False,
        through_advisory_capacity_ci=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_sequential_prefix_matches_legacy(typed_trace, legacy_trace)
    assert any("p=0.9" in reason for reason in state.reasons)
    assert inputs.capacity_ci["p_positive_edge"] == 0.9


def test_seeded_randomized_sequential_prefix_shadow_parity(monkeypatch):
    rng = random.Random(20260715)
    claim_types = [
        "trading_strategy", "provided_series_statistic", "predictive_regression",
        "factor_spanning", "cross_sectional_sort", "event_study", "forecast_skill",
    ]
    source_types = sorted({
        "external_source", "confirmation", "generated_hypothesis",
        "synthesized_hypothesis", "chat",
    })
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    monkeypatch.setattr(config, "POST_SAMPLE", {"enabled": True, "min_post_years": 1.0})
    monkeypatch.setattr(config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5})
    for case_index in range(10_000):
        bt = _bt(
            dsr=rng.choice([0.1, 0.92, 0.95]),
            claim_type=rng.choice(claim_types),
            capacity_usd=rng.choice([None, 1_000_000]),
            cost_provenance=rng.choice(["modeled", "measured", None]),
            tail={
                "asymmetric": rng.choice([True, False, None, 0, 1]),
                "skew": rng.choice([-4.0, 0.0, float("nan")]),
                "tail_ratio": rng.choice([1.0, 8.0]),
                "max_loss": rng.choice([-1.0, 0.0]),
            },
            post_sample=rng.choice([
                {}, {"declared": False}, {"declared": True, "post_years": None},
                {"declared": True, "post_years": 0.5},
                {"declared": True, "post_years": 1.0},
            ]),
            cost_sensitivity={"margin": rng.choice([None, 1.0, 1.5, 2.0, float("nan")])},
            capacity_ci={
                "conditional_on_positive_edge": rng.choice([True, False, None, 0, 1]),
                "p_positive_edge": rng.choice([0.2, 0.8, None]),
            },
        )
        holdout = (
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0}
            if bt["dsr"] == 0.95 else {}
        )
        claim = _claim(
            source_type=rng.choice(source_types),
            statement=rng.choice(["measured relation", "long-short strategy"]),
        )
        try:
            _sequential_shadow(bt, holdout, claim)
        except Exception as error:  # noqa: BLE001 - deterministic case diagnostics
            raise AssertionError(
                f"randomized sequential parity case {case_index}: {bt} {claim}"
            ) from error


@pytest.mark.parametrize(
    ("bt", "holdout", "synthetic"),
    [
        (_bt(), {}, False),
        (_bt(n_oos=10), {}, False),
        (_bt(dsr=0.1, n_oos=60), {}, False),
        (_bt(dsr=0.95), {"holdout_sharpe": 1.0, "holdout_psr": 1.0}, False),
        (_bt(implausible={"triggered": True, "sharpe": 18, "ceiling": 6, "reason": "high"}), {}, True),
    ],
)
def test_full_typed_smoke_parity(bt, holdout, synthetic):
    _full_shadow(bt, holdout, synthetic=synthetic)


@pytest.mark.parametrize(
    ("n_oos", "dsr", "edge_t", "expected"),
    [
        (29, 0.95, 2.0, "insufficient_data"),
        (30, 0.1, 2.0, "underpowered"),
        (60, 0.95, 0.5, "underpowered"),
        (1200, 0.1, 2.0, "kill"),
        (1200, float("nan"), 2.0, "watch"),
        (1200, float("inf"), 2.0, "watch"),
    ],
)
def test_full_power_and_dsr_floor_boundaries(n_oos, dsr, edge_t, expected):
    decision, _, _ = _full_shadow(_bt(n_oos=n_oos, dsr=dsr, edge_t=edge_t))
    assert decision.verdict == expected


@pytest.mark.parametrize(
    ("claim_type", "expected"),
    [
        ("trading_strategy", "needs_review"),
        ("provided_series_statistic", "watch"),
        ("descriptive_statistical", "watch"),
        ("structural_proposition", "watch"),
    ],
)
def test_full_implausibility_gate_and_exemptions(claim_type, expected):
    decision, _, _ = _full_shadow(_bt(
        claim_type=claim_type,
        implausible={"triggered": True, "sharpe": 18, "ceiling": 6, "reason": "high"},
    ))
    assert decision.verdict == expected


def test_full_regime_and_synthetic_suffix_order():
    decision, _, _ = _full_shadow(
        _bt(regime={
            "declared_regime": {"scheme": "vol", "label": "high"},
            "adheres": True,
        }),
        synthetic=True,
    )
    regime_position = decision.rationale.index("valid within declared regime")
    synthetic_position = decision.rationale.index("SYNTHETIC this run")
    assert regime_position < synthetic_position


def test_full_resolution_is_raw_in_decision_but_frozen_in_trace():
    decision, _, trace = _full_shadow(_bt(n_oos=10))
    assert decision.metrics["resolution"] is not None
    event = next(
        item for item in trace if item.rule_id == "power.compute_resolution"
    )
    frozen_resolution = event.after.resolution
    assert isinstance(frozen_resolution, tuple)
    decision.metrics["resolution"]["needed_oos_bars"] = -1
    assert event.after.resolution == frozen_resolution


def test_late_implausibility_hook_updates_all_early_bound_final_refs():
    class TriggerMutator:
        def __init__(self, refs):
            self.refs = refs

        def __bool__(self):
            self.refs["folds"]["folds"].append(9.0)
            self.refs["declared"]["label"] = "mutated"
            self.refs["regime"]["adherence"]["trade_share"] = 0.9
            self.refs["bootstrap"]["late"] = 1
            self.refs["permutation"]["late"] = 2
            self.refs["parameter"]["late"] = 3
            self.refs["cpcv"]["nested"]["late"] = 4
            self.refs["holdout"]["late"] = 5
            self.refs["tail"]["late"] = 6
            return False

    def sources():
        folds = {
            "folds": [0.5, 0.4, 0.3], "consistent": True,
            "fold_n": [400, 400, 400], "min_fold_t": 1.0,
        }
        declared = {"scheme": "vol", "label": "high"}
        regime = {
            "declared_regime": declared,
            "adheres": True,
            "adherence": {"trade_share": 0.8},
        }
        bootstrap = {"sentinel": True}
        permutation = {"sentinel": True}
        parameter = {"sentinel": True}
        cpcv = {"nested": {}}
        holdout, tail = {}, {"asymmetric": False}
        refs = {
            "folds": folds, "declared": declared, "regime": regime,
            "bootstrap": bootstrap, "permutation": permutation,
            "parameter": parameter, "cpcv": cpcv,
            "holdout": holdout, "tail": tail,
        }
        bt = _bt(
            three_fold=folds,
            regime=regime,
            bootstrap=bootstrap,
            permutation=permutation,
            parameter_fragility=parameter,
            cpcv=cpcv,
            tail=tail,
            implausible={"triggered": TriggerMutator(refs)},
        )
        return bt, holdout

    legacy_bt, legacy_holdout = sources()
    legacy_trace = []
    legacy = stages._p8_verdict_legacy(
        _claim(), legacy_bt, legacy_holdout, False, trace=legacy_trace,
    )
    typed_bt, typed_holdout = sources()
    typed_trace_sink = []
    typed, _events, _ = evaluate_typed_atomic(
        _claim(), typed_bt, typed_holdout, False, through_final_decision=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_full_matches_legacy(typed, typed_trace, legacy, legacy_trace)
    assert typed.metrics["three_fold"][-1] == 9.0
    assert typed.metrics["declared_regime"]["label"] == "mutated"
    assert "vol=mutated" in typed.rationale
    assert typed.metrics["bootstrap"]["late"] == 1
    assert typed.metrics["holdout"]["late"] == 5


def test_late_hook_updates_raw_min_fold_metric_after_base_rule_snapshot():
    class TriggerMutator:
        def __init__(self, min_fold_t):
            self.min_fold_t = min_fold_t

        def __bool__(self):
            self.min_fold_t[...] = 9.0
            return False

    def backtest():
        min_fold_t = np.array(1.0)
        return _bt(
            three_fold={
                "folds": [0.5, 0.4, 0.3],
                "consistent": True,
                "fold_n": [400, 400, 400],
                "min_fold_t": min_fold_t,
            },
            implausible={"triggered": TriggerMutator(min_fold_t)},
        )

    legacy_trace = []
    legacy = stages._p8_verdict_legacy(
        _claim(), backtest(), {}, False, trace=legacy_trace,
    )
    typed_trace_sink = []
    typed, _events, inputs = evaluate_typed_atomic(
        _claim(), backtest(), {}, False, through_final_decision=True,
        trace_sink=typed_trace_sink,
    )
    typed_trace = tuple(typed_trace_sink)
    assert_typed_full_matches_legacy(typed, typed_trace, legacy, legacy_trace)
    assert float(typed.metrics["min_fold_t"]) == 9.0
    assert float(inputs.min_fold_t) == 9.0


@pytest.mark.parametrize(
    "raw_value",
    [
        {1, 2},
        frozenset({1, 2}),
        bytearray(b"capacity"),
        memoryview(b"capacity"),
    ],
)
def test_full_oracle_supports_retained_raw_metric_container_types(raw_value):
    decision, _, _ = _full_shadow(_bt(
        dsr=0.1,
        capacity_ci=raw_value,
    ))
    assert decision.metrics["capacity_ci"] is raw_value
    assert type(decision.metrics["capacity_ci"]) is type(raw_value)


def test_full_oracle_supports_released_memoryview_and_opaque_identity():
    released = _released_memoryview()

    class Opaque:
        pass

    opaque = Opaque()
    decision, _, _ = _full_shadow(_bt(
        dsr=0.1,
        capacity_ci=opaque,
        event_market=released,
    ))
    assert decision.metrics["capacity_ci"] is opaque
    assert decision.metrics["event_market"] is released


def test_final_raw_metric_type_and_alias_contract_matrix():
    folds_values = [0.5, 0.4, 0.3]
    min_fold_t = np.array(1.0)
    folds = {
        "folds": folds_values,
        "consistent": True,
        "fold_n": [400, 400, 400],
        "min_fold_t": min_fold_t,
    }
    bootstrap = {"sentinel": bytearray(b"boot")}
    permutation = {"sentinel": frozenset({1, 2})}
    declared = {"scheme": "vol", "label": "high"}
    adherence = {"trade_share": 0.8}
    regime = {
        "declared_regime": declared,
        "adheres": True,
        "adherence": adherence,
    }
    parameter = {"sentinel": {1, 2}}
    cpcv_nested = {"sentinel": memoryview(b"cpcv")}
    cpcv = {"nested": cpcv_nested}
    tail = {"asymmetric": False, "sentinel": object()}
    capacity_ci = {"conditional_on_positive_edge": False}
    cost_sensitivity = {"margin": 2.0}
    walk_forward = {"consistent": True}
    event_market = {"event": "x"}
    holdout = {"raw": object()}
    capacity = object()
    psr = bytearray(b"psr")
    bt = _bt(
        psr=psr,
        capacity_usd=capacity,
        three_fold=folds,
        bootstrap=bootstrap,
        permutation=permutation,
        regime=regime,
        parameter_fragility=parameter,
        cpcv=cpcv,
        tail=tail,
        capacity_ci=capacity_ci,
        cost_sensitivity=cost_sensitivity,
        walk_forward=walk_forward,
        event_market=event_market,
    )
    decision, inputs, _ = _full_shadow(bt, holdout)
    metrics = decision.metrics
    assert metrics["psr"] is psr
    assert metrics["capacity_usd"] is capacity
    assert metrics["min_fold_t"] is min_fold_t
    assert metrics["three_fold"] is folds_values
    assert metrics["bootstrap"] is bootstrap
    assert metrics["permutation"] is permutation
    assert metrics["regime"] is regime
    assert metrics["parameter_fragility"] is parameter
    assert metrics["tail"] is tail
    assert metrics["capacity_ci"] is capacity_ci
    assert metrics["cost_sensitivity"] is cost_sensitivity
    assert metrics["walk_forward"] is walk_forward
    assert metrics["event_market"] is event_market
    assert metrics["holdout"] is holdout
    assert metrics["declared_regime"] is declared
    assert metrics["regime_adherence"] is adherence
    assert metrics["cpcv"] is inputs.metric_cpcv
    assert metrics["cpcv"] is not cpcv
    assert metrics["cpcv"]["nested"] is cpcv_nested


def test_p8_facade_default_typed_executes_once_without_legacy(monkeypatch):
    calls = {"typed": 0, "legacy": 0}
    marker = object()

    def typed(*args, **kwargs):
        calls["typed"] += 1
        return marker

    def legacy(*args, **kwargs):
        calls["legacy"] += 1
        return object()

    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    monkeypatch.setattr(stages, "p8_verdict_typed", typed)
    monkeypatch.setattr(stages, "_p8_verdict_legacy", legacy)
    assert stages.p8_verdict(_claim(), _bt(), {}, False) is marker
    assert calls == {"typed": 1, "legacy": 0}


def test_p8_facade_legacy_rollback_executes_once_without_typed(monkeypatch):
    calls = {"typed": 0, "legacy": 0}
    marker = object()

    def typed(*args, **kwargs):
        calls["typed"] += 1
        return object()

    def legacy(*args, **kwargs):
        calls["legacy"] += 1
        return marker

    monkeypatch.setattr(config, "P8_ENGINE", "legacy")
    monkeypatch.setattr(stages, "p8_verdict_typed", typed)
    monkeypatch.setattr(stages, "_p8_verdict_legacy", legacy)
    assert stages.p8_verdict(_claim(), _bt(), {}, False) is marker
    assert calls == {"typed": 0, "legacy": 1}


@pytest.mark.parametrize("selector", ["", "TYPED", "Legacy", " typed", "legacy ", None])
def test_p8_facade_invalid_selector_refuses_before_either_engine(monkeypatch, selector):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("called")
        raise AssertionError("engine must not run")

    monkeypatch.setattr(config, "P8_ENGINE", selector)
    monkeypatch.setattr(stages, "p8_verdict_typed", forbidden)
    monkeypatch.setattr(stages, "_p8_verdict_legacy", forbidden)
    with pytest.raises(ValueError, match="must be exactly 'typed' or 'legacy'"):
        stages.p8_verdict(_claim(), _bt(), {}, False)
    assert calls == []


def test_p8_facade_never_falls_back_when_typed_raises(monkeypatch):
    calls = {"typed": 0, "legacy": 0}

    def typed(*args, **kwargs):
        calls["typed"] += 1
        raise RuntimeError("typed sentinel")

    def legacy(*args, **kwargs):
        calls["legacy"] += 1
        return object()

    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    monkeypatch.setattr(stages, "p8_verdict_typed", typed)
    monkeypatch.setattr(stages, "_p8_verdict_legacy", legacy)
    with pytest.raises(RuntimeError, match="typed sentinel"):
        stages.p8_verdict(_claim(), _bt(), {}, False)
    assert calls == {"typed": 1, "legacy": 0}


def test_p8_typed_and_legacy_entrypoints_have_exact_decision_and_trace_parity(monkeypatch):
    claim, bt, holdout = _claim(), _bt(), {}
    legacy_trace = []
    legacy = stages._p8_verdict_legacy(
        claim, bt, holdout, False, trace=legacy_trace,
    )
    typed_trace = []
    typed = stages.p8_verdict_typed(
        claim, bt, holdout, False, trace=typed_trace,
    )
    assert_typed_full_matches_legacy(typed, tuple(typed_trace), legacy, legacy_trace)

    sentinel = object()
    facade_trace = [sentinel]
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    facade = stages.p8_verdict(
        claim, bt, holdout, False, trace=facade_trace,
    )
    assert facade == typed
    assert facade_trace[0] is sentinel
    assert_rule_trace_equal(tuple(facade_trace[1:]), tuple(typed_trace))


def test_p8_no_trace_does_not_freeze_irrelevant_opaque_cpcv_extension(monkeypatch):
    class Opaque:
        pass

    opaque = Opaque()
    bt = _bt(cpcv={"opaque_extension": opaque})
    legacy = stages._p8_verdict_legacy(_claim(), bt, {}, False)
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(_claim(), bt, {}, False)
    assert typed == legacy
    assert typed.metrics["cpcv"]["opaque_extension"] is opaque

    marker = object()
    legacy_trace = [marker]
    typed_trace = [marker]
    with pytest.raises(TypeError) as legacy_error:
        stages._p8_verdict_legacy(
            _claim(), bt, {}, False, trace=legacy_trace,
        )
    with pytest.raises(TypeError) as typed_error:
        stages.p8_verdict(
            _claim(), bt, {}, False, trace=typed_trace,
        )
    assert str(typed_error.value) == str(legacy_error.value)
    assert legacy_trace[0] is typed_trace[0] is marker
    assert_rule_trace_equal(legacy_trace, typed_trace)


def test_p8_external_trace_sink_is_append_only_and_never_read(monkeypatch):
    class AppendOnlySink:
        def __init__(self):
            self.log = []

        def append(self, event):
            self.log.append(event)

        def __iter__(self):
            raise AssertionError("P8 must not iterate a caller-owned trace sink")

        def __getitem__(self, index):
            raise AssertionError("P8 must not index a caller-owned trace sink")

        def __len__(self):
            raise AssertionError("P8 must not size a caller-owned trace sink")

    claim, bt = _claim(), _bt()
    legacy_sink = AppendOnlySink()
    legacy = stages._p8_verdict_legacy(
        claim, bt, {}, False, trace=legacy_sink,
    )
    typed_sink = AppendOnlySink()
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(
        claim, bt, {}, False, trace=typed_sink,
    )
    assert typed == legacy
    assert len(typed_sink.log) == len(legacy_sink.log) > 0
    assert_rule_trace_equal(legacy_sink.log, typed_sink.log)


def test_p8_derive_cpcv_append_hook_precedes_gate_binding_and_input_consumption(monkeypatch):
    initial_gates = dict(config.ROBUSTNESS_GATES)
    initial_gates["permutation_kill_p"] = 1.0
    replacement_gates = dict(initial_gates)
    replacement_gates["permutation_kill_p"] = 0.05

    class HookSink:
        def __init__(self, permutation):
            self.log = []
            self.permutation = permutation

        def append(self, event):
            self.log.append(event)
            if event.rule_id == "derive.cpcv":
                config.ROBUSTNESS_GATES = replacement_gates
                self.permutation["p_value"] = 0.5

    claim = _claim()
    legacy_permutation = {"p_value": 0.01}
    legacy_bt = _bt(permutation=legacy_permutation)
    legacy_sink = HookSink(legacy_permutation)
    monkeypatch.setattr(config, "ROBUSTNESS_GATES", dict(initial_gates))
    legacy = stages._p8_verdict_legacy(
        claim, legacy_bt, {}, False, trace=legacy_sink,
    )

    typed_permutation = {"p_value": 0.01}
    typed_bt = _bt(permutation=typed_permutation)
    typed_sink = HookSink(typed_permutation)
    config.ROBUSTNESS_GATES = dict(initial_gates)
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(
        claim, typed_bt, {}, False, trace=typed_sink,
    )
    assert typed.verdict == legacy.verdict == "kill"
    assert typed.kill_reason == legacy.kill_reason == "no_signal_alignment"
    assert_rule_trace_equal(legacy_sink.log, typed_sink.log)


def test_p8_base_rule_hook_mutates_later_three_fold_input(monkeypatch):
    def backtest():
        folds = {
            "folds": [0.5, 0.4, 0.3],
            "consistent": True,
            "fold_n": [400, 400, 400],
            "min_fold_t": 1.0,
        }

        class MutatingCount(int):
            def __lt__(self, other):
                folds["consistent"] = False
                return super().__lt__(other)

        return _bt(n_oos=MutatingCount(1200), three_fold=folds)

    legacy = stages._p8_verdict_legacy(_claim(), backtest(), {}, False)
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(_claim(), backtest(), {}, False)
    assert typed.verdict == legacy.verdict == "underpowered"
    assert typed.kill_reason == legacy.kill_reason == "below_detection_floor"


@pytest.mark.parametrize(
    ("later_input", "kill_reason"),
    [
        ("permutation", "no_signal_alignment"),
        ("walk_forward", "walk_forward_drift"),
    ],
)
def test_p8_earlier_robustness_hook_mutates_later_rule_input(
    monkeypatch, later_input, kill_reason,
):
    def backtest_and_gates():
        permutation = {"p_value": 0.01}
        walk_forward = {"per_window_sharpe": [], "consistent": True}

        class GateMutator:
            def __bool__(self):
                if later_input == "permutation":
                    permutation["p_value"] = 0.5
                else:
                    walk_forward["per_window_sharpe"] = [0.5, -0.5]
                    walk_forward["consistent"] = False
                return False

        gates = dict(config.ROBUSTNESS_GATES)
        gates["kill_if_regime_fragile"] = GateMutator()
        bt = _bt(
            regime={"fragile": True},
            permutation=permutation,
            walk_forward=walk_forward,
        )
        return bt, gates

    legacy_bt, legacy_gates = backtest_and_gates()
    monkeypatch.setattr(config, "ROBUSTNESS_GATES", legacy_gates)
    legacy = stages._p8_verdict_legacy(_claim(), legacy_bt, {}, False)
    typed_bt, typed_gates = backtest_and_gates()
    config.ROBUSTNESS_GATES = typed_gates
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(_claim(), typed_bt, {}, False)
    assert typed.verdict == legacy.verdict == "kill"
    assert typed.kill_reason == legacy.kill_reason == kill_reason


@pytest.mark.parametrize("path", ["base_ineligible", "earlier_robustness_winner"])
def test_p8_walk_forward_is_read_only_when_legacy_precedence_reaches_it(
    monkeypatch, path,
):
    class CountingBacktest(dict):
        def __init__(self, values):
            super().__init__(values)
            self.walk_forward_reads = 0

        def get(self, key, default=None):
            if key == "walk_forward":
                self.walk_forward_reads += 1
                # If this happens before the final implausibility gate, the
                # needs_review result is incorrectly weakened back to a kill.
                self["implausible"].clear()
            return super().get(key, default)

    def backtest():
        changes = (
            {"dsr": 0.1}
            if path == "base_ineligible"
            else {"regime": {"fragile": True, "fragile_reason": "early winner"}}
        )
        return CountingBacktest(_bt(
            **changes,
            walk_forward={"per_window_sharpe": [0.5, 0.4], "consistent": True},
            implausible={
                "triggered": True,
                "sharpe": 99.0,
                "ceiling": 12.0,
                "reason": "timing sentinel",
            },
        ))

    legacy_bt = backtest()
    legacy = stages._p8_verdict_legacy(_claim(), legacy_bt, {}, False)
    typed_bt = backtest()
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(_claim(), typed_bt, {}, False)
    assert typed.verdict == legacy.verdict == "needs_review"
    assert typed.rationale == legacy.rationale
    assert typed_bt.walk_forward_reads == legacy_bt.walk_forward_reads == 1


@pytest.mark.parametrize(
    ("case", "kill_reason"),
    [
        ("regime_mismatch", "regime_mismatch"),
        ("regime_fragile", "regime_fragile"),
        ("edge_ci", "edge_ci_zero"),
        ("walk_forward", "walk_forward_drift"),
        ("cpcv", "overfit_cpcv"),
        ("parameter", "parameter_fragile"),
    ],
)
def test_p8_robustness_within_rule_hooks_mutate_later_operands(
    monkeypatch, case, kill_reason,
):
    def build():
        gates = dict(config.ROBUSTNESS_GATES)
        bt = _bt()

        class Hook:
            def __init__(self, callback, result=True):
                self.callback = callback
                self.result = result

            def __bool__(self):
                self.callback()
                return self.result

        if case == "regime_mismatch":
            regime = {"adheres": True}

            class Declared(dict):
                calls = 0

                def __bool__(self):
                    self.calls += 1
                    if self.calls == 2:
                        regime["adheres"] = False
                    return True

            regime["declared_regime"] = Declared(scheme="vol", label="high")
            bt["regime"] = regime
        elif case == "regime_fragile":
            regime = {"fragile": False, "fragile_reason": "hooked"}
            gates["kill_if_regime_fragile"] = Hook(
                lambda: regime.__setitem__("fragile", True),
            )
            bt["regime"] = regime
        elif case == "edge_ci":
            bootstrap = {
                "edge_ci_includes_zero": False,
                "ci": 0.95,
                "edge_ci": [-0.1, 0.1],
            }
            gates["kill_if_edge_ci_includes_zero"] = Hook(
                lambda: bootstrap.__setitem__("edge_ci_includes_zero", True),
            )
            bt["bootstrap"] = bootstrap
        elif case == "walk_forward":
            walk_forward = {"per_window_sharpe": [], "consistent": True}

            def mutate_walk_forward():
                walk_forward["per_window_sharpe"] = [0.5, -0.5]
                walk_forward["consistent"] = False

            gates["kill_if_walk_forward_inconsistent"] = Hook(mutate_walk_forward)
            bt["walk_forward"] = walk_forward
        elif case == "cpcv":
            class Flag:
                value = False

                def __bool__(self):
                    return self.value

            ran = Flag()
            gates["kill_if_cpcv_overfit"] = Hook(
                lambda: setattr(ran, "value", True),
            )
            bt["cpcv"] = {
                "ran": ran,
                "overfit": True,
                "prob_oos_loss": 0.8,
                "median_oos_sharpe": -0.2,
                "combos_used": 10,
            }
        else:
            parameter = {"fragile": False, "positive_frac": 0.1, "n_configs": 5}
            parameter["ran"] = Hook(
                lambda: parameter.__setitem__("fragile", True),
            )
            bt["parameter_fragility"] = parameter
        return bt, gates

    legacy_bt, legacy_gates = build()
    monkeypatch.setattr(config, "ROBUSTNESS_GATES", legacy_gates)
    legacy = stages._p8_verdict_legacy(_claim(), legacy_bt, {}, False)
    typed_bt, typed_gates = build()
    config.ROBUSTNESS_GATES = typed_gates
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(_claim(), typed_bt, {}, False)
    assert typed.verdict == legacy.verdict == "kill"
    assert typed.kill_reason == legacy.kill_reason == kill_reason
    assert typed.rationale == legacy.rationale


@pytest.mark.parametrize("case", ["folds", "score_edge", "holdout"])
def test_p8_base_within_rule_hooks_mutate_later_operands(monkeypatch, case):
    def build():
        holdout = {}
        if case == "folds":
            folds = {
                "folds": [0.5, 0.4, 0.3],
                "fold_n": [],
                "min_fold_t": 1.0,
            }

            class Consistent:
                def __bool__(self):
                    folds["folds"] = [0.5, -0.5, 0.5]
                    return False

            folds["consistent"] = Consistent()
            bt = _bt(three_fold=folds)
        elif case == "score_edge":
            edge_t = np.array(2.0)

            class Score(float):
                def __lt__(self, other):
                    edge_t[...] = 0.5
                    return False

            bt = _bt(dsr=Score(0.92), edge_t=edge_t)
        else:
            holdout_psr = np.array(0.0)

            class Sharpe(float):
                def __gt__(self, other):
                    holdout_psr[...] = 0.99
                    return True

            bt = _bt(dsr=0.95)
            holdout = {
                "holdout_sharpe": Sharpe(1.0),
                "holdout_psr": holdout_psr,
            }
        return bt, holdout

    legacy_bt, legacy_holdout = build()
    legacy = stages._p8_verdict_legacy(
        _claim(), legacy_bt, legacy_holdout, False,
    )
    typed_bt, typed_holdout = build()
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    typed = stages.p8_verdict(_claim(), typed_bt, typed_holdout, False)
    assert typed.verdict == legacy.verdict
    assert typed.kill_reason == legacy.kill_reason
    assert typed.rationale == legacy.rationale


def test_p8_explicit_trace_freezes_raw_opaque_min_fold_t_at_legacy_boundary(monkeypatch):
    class Opaque:
        pass

    three_fold = dict(_bt()["three_fold"])
    three_fold["min_fold_t"] = Opaque()
    bt = _bt(three_fold=three_fold)
    marker = object()
    legacy_trace = [marker]
    typed_trace = [marker]
    with pytest.raises(TypeError) as legacy_error:
        stages._p8_verdict_legacy(
            _claim(), bt, {}, False, trace=legacy_trace,
        )
    monkeypatch.setattr(config, "P8_ENGINE", "typed")
    with pytest.raises(TypeError) as typed_error:
        stages.p8_verdict(
            _claim(), bt, {}, False, trace=typed_trace,
        )
    assert str(typed_error.value) == str(legacy_error.value)
    assert legacy_trace[0] is typed_trace[0] is marker
    assert_rule_trace_equal(legacy_trace, typed_trace)


@pytest.mark.parametrize(
    "bt",
    [
        _bt(bars_per_year=-1.0),
        _bt(permutation={"p_value": [0.5]}),
    ],
)
def test_p8_typed_partial_trace_matches_legacy_on_early_and_robustness_errors(bt):
    marker = object()
    legacy_trace = [marker]
    typed_trace = [marker]
    with pytest.raises(Exception) as legacy_error:
        stages._p8_verdict_legacy(
            _claim(), bt, {}, False, trace=legacy_trace,
        )
    with pytest.raises(type(legacy_error.value)) as typed_error:
        stages.p8_verdict_typed(
            _claim(), bt, {}, False, trace=typed_trace,
        )
    assert str(typed_error.value) == str(legacy_error.value)
    assert legacy_trace[0] is typed_trace[0] is marker
    assert_rule_trace_equal(tuple(legacy_trace), tuple(typed_trace))


def test_p8_typed_partial_trace_matches_legacy_on_late_error(monkeypatch):
    monkeypatch.setattr(
        config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5},
    )
    bt = _bt(cost_sensitivity={"margin": "bad"})
    marker = object()
    legacy_trace = [marker]
    typed_trace = [marker]
    with pytest.raises(TypeError) as legacy_error:
        stages._p8_verdict_legacy(
            _claim(), bt, {}, False, trace=legacy_trace,
        )
    with pytest.raises(TypeError) as typed_error:
        stages.p8_verdict_typed(
            _claim(), bt, {}, False, trace=typed_trace,
        )
    assert str(typed_error.value) == str(legacy_error.value)
    assert legacy_trace[0] is typed_trace[0] is marker
    assert_rule_trace_equal(tuple(legacy_trace), tuple(typed_trace))


def test_p8_explicit_shadow_harness_is_not_a_selector_and_appends_trace():
    trace = []
    decision = stages._p8_verdict_shadow_assert(
        _claim(), _bt(), {}, False, trace=trace,
    )
    assert decision.verdict == "watch"
    assert trace
    assert trace[-1].rule_id == "finalize.decision"


def test_full_malformed_final_metric_exception_parity():
    claim = _claim()
    bt = _bt(is_sharpe="positive")
    with pytest.raises(Exception) as legacy_error:
        stages._p8_verdict_legacy(claim, bt, {}, False)
    with pytest.raises(type(legacy_error.value)) as typed_error:
        evaluate_typed_atomic(
            claim, bt, {}, False, through_final_decision=True,
        )
    assert str(typed_error.value) == str(legacy_error.value)


def test_seeded_randomized_full_decision_and_trace_parity(monkeypatch):
    rng = random.Random(20260716)
    monkeypatch.setattr(config, "TAIL_RISK_GATE", {"enabled": True, "cap_only": True})
    monkeypatch.setattr(config, "POST_SAMPLE", {"enabled": True, "min_post_years": 1.0})
    monkeypatch.setattr(config, "COST_SENSITIVITY_GATE", {"enabled": True, "min_margin": 1.5})
    claim_types = [
        "trading_strategy", "provided_series_statistic", "predictive_regression",
        "factor_spanning", "cross_sectional_sort", "event_study", "forecast_skill",
        "descriptive_statistical", "structural_proposition",
    ]
    source_types = [
        "external_source", "confirmation", "generated_hypothesis", "chat",
    ]
    for case_index in range(10_000):
        n_oos = rng.choice([10, 29, 30, 60, 300, 1200])
        dsr = rng.choice([0.1, 0.89, 0.90, 0.92, 0.95, float("nan"), float("inf")])
        claim_type = rng.choice(claim_types)
        regime = {}
        if rng.random() < 0.25:
            regime = {
                "declared_regime": {"scheme": "vol", "label": "high"},
                "adheres": rng.choice([True, False, None]),
                "adherence": {"trade_share": rng.random()},
            }
        bt = _bt(
            n_oos=n_oos,
            dsr=dsr,
            edge_t=rng.choice([0.5, 1.0, 2.0, float("nan")]),
            claim_type=claim_type,
            capacity_usd=rng.choice([None, 1_000_000]),
            regime=regime,
            bootstrap={"edge_ci_includes_zero": rng.choice([True, False])},
            permutation={"p_value": rng.choice([None, 0.01, 0.5])},
            tail={
                "asymmetric": rng.choice([True, False]),
                "skew": rng.choice([-4.0, 0.0]),
                "tail_ratio": rng.choice([1.0, 8.0]),
                "max_loss": -1.0,
            },
            cost_provenance=rng.choice([None, "modeled", "measured"]),
            post_sample=rng.choice([
                {}, {"declared": False},
                {"declared": True, "post_years": 0.5},
                {"declared": True, "post_years": 1.0},
            ]),
            cost_sensitivity={"margin": rng.choice([None, 1.0, 1.5, 2.0])},
            capacity_ci={
                "conditional_on_positive_edge": rng.choice([True, False]),
                "p_positive_edge": rng.choice([0.2, 0.8]),
            },
            implausible={
                "triggered": rng.random() < 0.1,
                "sharpe": 18,
                "ceiling": 6,
                "reason": "high",
            },
            is_sharpe=rng.choice([None, -1.0, 0.0, 1.0]),
        )
        holdout = (
            {"holdout_sharpe": 1.0, "holdout_psr": 1.0}
            if rng.random() < 0.5 else {}
        )
        claim = _claim(
            source_type=rng.choice(source_types),
            statement=rng.choice(["measured relation", "long-short strategy"]),
        )
        try:
            _full_shadow(bt, holdout, claim, synthetic=rng.random() < 0.2)
        except Exception as error:  # noqa: BLE001
            raise AssertionError(
                f"randomized full parity case {case_index}: {bt} {claim}"
            ) from error
