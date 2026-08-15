from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, asdict, replace

import numpy as np
import pytest

from penrose.brain import Claim
from penrose.pipeline import stages
from penrose.pipeline.p8_rules import (
    RuleTraceMismatch,
    assert_rule_trace_equal,
    freeze_trace_value,
)


def _claim(**changes) -> Claim:
    values = {
        "claim_id": "p8-trace",
        "statement": "trace characterization",
        "mechanism": "",
        "scope": "",
        "horizon": "",
        "source_id": "unit",
        "source_span": "trace characterization",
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


def _events(trace, phase):
    return [event for event in trace if event.phase == phase]


def test_trace_is_output_neutral_append_only_and_immutable():
    claim = _claim()
    bt = _bt(cpcv={"ran": False, "splits": []})
    without_trace = stages.p8_verdict(claim, bt, {}, False)

    trace = []
    with_trace = stages.p8_verdict(claim, bt, {}, False, trace=trace)
    assert asdict(with_trace) == asdict(without_trace)
    assert trace

    frozen_prefix = tuple(trace)
    stages.p8_verdict(claim, bt, {}, False, trace=trace)
    assert tuple(trace[:len(frozen_prefix)]) == frozen_prefix
    assert len(trace) == 2 * len(frozen_prefix)

    with pytest.raises(FrozenInstanceError):
        trace[0].rule_id = "changed"
    cpcv_event = next(event for event in trace if event.rule_id == "derive.cpcv")
    frozen_details = cpcv_event.details
    bt["cpcv"]["ran"] = True
    assert cpcv_event.details == frozen_details


def test_base_precedence_records_misses_winner_and_blocked_rules():
    trace = []
    bt = _bt(
        n_oos=10,
        dsr=0.1,
        edge_t=0.1,
        three_fold={"folds": [1.0, -1.0, 1.0], "consistent": False},
    )
    decision = stages.p8_verdict(_claim(), bt, {}, False, trace=trace)
    assert decision.verdict == "insufficient_data"

    base = _events(trace, "base")
    assert [event.rule_id for event in base] == [
        "base.insufficient_data",
        "base.three_fold_inconsistent",
        "base.low_score_or_edge_t",
        "base.watch_band",
        "base.holdout_confirmed",
        "base.holdout_unconfirmed",
    ]
    assert base[0].status == "applied"
    assert all(event.status == "blocked_by_precedence" for event in base[1:])


def test_robustness_precedence_keeps_regime_mismatch_first():
    trace = []
    bt = _bt(
        regime={
            "declared_regime": {"scheme": "vol_regime", "label": "high_vol"},
            "adheres": False,
            "fragile": True,
            "fragile_reason": "also fragile",
        },
        bootstrap={"edge_ci_includes_zero": True, "ci": 0.9, "edge_ci": [-1, 1]},
        permutation={"p_value": 1.0},
    )
    decision = stages.p8_verdict(_claim(), bt, {}, False, trace=trace)
    assert decision.verdict == "kill"
    assert decision.kill_reason == "regime_mismatch"

    robustness = _events(trace, "robustness")
    assert robustness[0].rule_id == "robustness.regime_mismatch"
    assert robustness[0].status == "applied"
    assert all(event.status == "blocked_by_precedence" for event in robustness[1:])


def test_ineligible_robustness_ladder_is_visible():
    trace = []
    decision = stages.p8_verdict(
        _claim(),
        _bt(dsr=0.1, edge_t=0.1),
        {},
        False,
        trace=trace,
    )
    assert decision.verdict == "kill"
    assert all(event.status == "phase_ineligible" for event in _events(trace, "robustness"))


def test_nan_dsr_uses_legacy_truthiness_and_falls_through_to_holdout(monkeypatch):
    monkeypatch.setattr(stages.config, "COST_PROVENANCE", "measured")
    trace = []
    decision = stages.p8_verdict(
        _claim(),
        _bt(dsr=float("nan")),
        {"holdout_sharpe": 1.0, "holdout_psr": 0.99},
        False,
        trace=trace,
    )
    assert decision.verdict == "research-supported"
    assert math.isnan(decision.metrics["dsr"])
    base = _events(trace, "base")
    assert base[2].rule_id == "base.low_score_or_edge_t"
    assert base[2].status == "not_applicable"
    assert base[4].rule_id == "base.holdout_confirmed"
    assert base[4].status == "applied"


def test_tracing_preserves_legacy_exception_type_and_message():
    bt = _bt(three_fold=None)
    with pytest.raises(AttributeError) as plain:
        stages.p8_verdict(_claim(), bt, {}, False)
    with pytest.raises(AttributeError) as traced:
        stages.p8_verdict(_claim(), bt, {}, False, trace=[])
    assert str(traced.value) == str(plain.value)


def test_deliberate_trace_reorder_is_detected():
    trace = []
    stages.p8_verdict(_claim(), _bt(), {}, False, trace=trace)
    reordered = list(trace)
    reordered[2], reordered[3] = reordered[3], reordered[2]
    with pytest.raises(RuleTraceMismatch, match="event 2"):
        assert_rule_trace_equal(trace, reordered)


def test_independent_nan_and_array_traces_compare_canonically(monkeypatch):
    monkeypatch.setattr(stages.config, "COST_PROVENANCE", "measured")
    source_array = np.array([1.0, float("nan"), float("inf"), -0.0])
    bt = _bt(
        dsr=float("nan"),
        cpcv={"ran": False, "diagnostic_values": source_array},
    )
    first = []
    second = []
    holdout = {"holdout_sharpe": 1.0, "holdout_psr": 0.99}
    stages.p8_verdict(_claim(), bt, holdout, False, trace=first)
    stages.p8_verdict(_claim(), bt, holdout, False, trace=second)

    assert_rule_trace_equal(first, second)
    cpcv_first = next(event for event in first if event.rule_id == "derive.cpcv")
    frozen_details = cpcv_first.details
    source_array[:] = 99.0
    assert cpcv_first.details == frozen_details
    assert_rule_trace_equal(first, second)


def test_array_difference_raises_trace_mismatch_not_numpy_value_error():
    trace = []
    stages.p8_verdict(
        _claim(),
        _bt(cpcv={"ran": False, "diagnostic_values": np.array([1.0, 2.0])}),
        {},
        False,
        trace=trace,
    )
    changed = list(trace)
    index = next(i for i, event in enumerate(changed) if event.rule_id == "derive.cpcv")
    changed[index] = replace(
        changed[index],
        details=freeze_trace_value({"cpcv": {"diagnostic_values": np.array([1.0, 3.0])}}),
    )
    with pytest.raises(RuleTraceMismatch, match=rf"event {index}.*event\[{index}\]"):
        assert_rule_trace_equal(trace, changed)


def test_trace_equality_distinguishes_negative_zero_and_preserves_infinities():
    trace = []
    stages.p8_verdict(_claim(), _bt(), {}, False, trace=trace)
    negative = list(trace)
    positive = list(trace)
    negative[0] = replace(negative[0], details=freeze_trace_value({"value": -0.0}))
    positive[0] = replace(positive[0], details=freeze_trace_value({"value": 0.0}))
    with pytest.raises(RuleTraceMismatch, match="event 0"):
        assert_rule_trace_equal(negative, positive)

    negative[0] = replace(negative[0], details=freeze_trace_value({"value": float("-inf")}))
    positive[0] = replace(positive[0], details=freeze_trace_value({"value": float("-inf")}))
    assert_rule_trace_equal(negative, positive)


def test_freezer_rejects_unsupported_mutable_object_references():
    class MutableLeaf:
        def __init__(self):
            self.value = []

    with pytest.raises(TypeError, match="unsupported mutable or non-data P8 trace value"):
        freeze_trace_value(MutableLeaf())
