import pandas as pd
import pytest

from penrose.pipeline.relationship_harness import (
    RelationshipContractError,
    adjudicate_relationship,
)


def _fixture():
    index = pd.date_range("2024-01-01", periods=7, freq="D")
    price = pd.Series([100.0, 110.0, 121.0, 121.0, 133.1, 146.41, 161.051], index=index)
    signal = {
        "ok": True,
        "decision_index": index,
        "predictor": pd.Series(range(7), index=index, dtype=float),
        "eligible": pd.Series(True, index=index),
        "metadata": {"lookback": 0},
    }
    spec = {
        "horizon": 2,
        "outcome_transform": "simple_return",
        "outcome_input": "close",
        "statistic": "mean",
        "direction": "gt",
        "sampling": "non_overlapping",
    }
    return index, signal, spec, {"close": price}


def test_simple_return_is_engine_computed_and_tail_is_dropped():
    index, signal, spec, bundle = _fixture()
    out = adjudicate_relationship(signal, spec, bundle)

    carrier = out["carrier"]
    assert carrier["decision_time"].tolist() == [index[0], index[2], index[4]]
    assert carrier["outcome_end_time"].tolist() == [index[2], index[4], index[6]]
    assert carrier["forward_outcome"].tolist() == pytest.approx([0.21, 0.10, 0.21])
    assert out["n_effective"] == 3


def test_non_overlapping_selection_is_h_spaced_and_counts_effective_rows():
    index, signal, spec, bundle = _fixture()
    signal["eligible"] = pd.Series([True, True, False, True, True, True, True], index=index)
    out = adjudicate_relationship(signal, spec, bundle)

    # Greedy selection uses outcome-calendar positions, not raw eligible count.
    assert out["carrier"]["decision_time"].tolist() == [index[0], index[3]]
    assert out["n_effective"] == 2


def test_mean_forward_return_benchmark_is_recomputed_from_outcome_calendar():
    _index, signal, spec, bundle = _fixture()
    spec["benchmark"] = "mean_forward_return"
    out = adjudicate_relationship(signal, spec, bundle)

    # Complete two-day forward returns are [0.21, 0.10, 0.10, 0.21, 0.21].
    expected = (0.21 + 0.10 + 0.10 + 0.21 + 0.21) / 5
    assert out["carrier"]["benchmark"].eq(expected).all()
    assert out["carrier"]["observation_value"].tolist() == pytest.approx(
        [0.21 - expected, 0.10 - expected, 0.21 - expected]
    )


@pytest.mark.parametrize("field, value", [("outcome_transform", "log_return"), ("statistic", "sharpe")])
def test_unknown_closed_menu_values_raise_typed_contract_error(field, value):
    _index, signal, spec, bundle = _fixture()
    spec[field] = value
    with pytest.raises(RelationshipContractError):
        adjudicate_relationship(signal, spec, bundle)


def test_oos_boundary_marks_rows_by_outcome_end_not_decision_time():
    index, signal, spec, bundle = _fixture()
    spec["is_oos_boundary"] = index[4]
    out = adjudicate_relationship(signal, spec, bundle)

    carrier = out["carrier"]
    assert carrier["decision_time"].tolist() == [index[0], index[2], index[4]]
    assert carrier["is_in_sample"].tolist() == [True, False, False]
    assert out["would_be_verdict_inputs"]["n_in_sample"] == 1
    assert out["would_be_verdict_inputs"]["n_oos"] == 2


def test_missing_outcome_drops_a_selected_row_without_reselecting_another():
    index, signal, spec, _bundle = _fixture()
    # The position-0 outcome is incomplete, while positions 1 and 3 are
    # complete.  A completeness-first sampler incorrectly substitutes them.
    price = pd.Series([100.0, 101.0, float("nan"), 103.0, 104.0, 105.0, 106.0], index=index)
    out = adjudicate_relationship(signal, spec, {"close": price})

    assert out["carrier"]["decision_time"].tolist() == [index[4]]


def test_oos_values_cannot_change_the_is_mean_forward_return_benchmark():
    index, signal, spec, bundle = _fixture()
    spec.update({"benchmark": "mean_forward_return", "is_oos_boundary": index[4]})
    changed = {"close": bundle["close"].copy()}
    changed["close"].loc[index[4]] = 1_000.0

    baseline = adjudicate_relationship(signal, spec, bundle)["carrier"]
    perturbed = adjudicate_relationship(signal, spec, changed)["carrier"]
    is_baseline = baseline.loc[baseline["is_in_sample"], "benchmark"]
    is_perturbed = perturbed.loc[perturbed["is_in_sample"], "benchmark"]

    assert is_baseline.tolist() == pytest.approx(is_perturbed.tolist())


def test_lookback_excludes_prefix_and_missing_lookback_fails_closed():
    index, signal, spec, bundle = _fixture()
    signal["metadata"] = {"lookback": 2}
    out = adjudicate_relationship(signal, spec, bundle)
    assert out["carrier"]["decision_time"].tolist() == [index[2], index[4]]

    signal["metadata"] = {}
    with pytest.raises(RelationshipContractError, match="metadata.lookback"):
        adjudicate_relationship(signal, spec, bundle)
