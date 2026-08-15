import numpy as np
import pandas as pd

from penrose.pipeline.relationship_probe import probe_signal_causality


def _bundle(n=36):
    index = pd.date_range("2024-01-01", periods=n, freq="D")
    close = pd.Series(100.0 + np.arange(n, dtype=float), index=index)
    target = pd.Series(np.arange(n, dtype=float) ** 2, index=index)
    return {"close": close, "target": target}


def _spec():
    return {"outcome_input": "close", "horizon": 1}


def _result(index, predictor, eligible=None):
    if eligible is None:
        eligible = pd.Series(True, index=index)
    return {
        "ok": True,
        "decision_index": index,
        "predictor": predictor,
        "eligible": eligible,
        "metadata": {"lookback": 3},
    }


def test_causal_past_only_signal_passes_future_perturbation_probe():
    def clean(bundle):
        close = bundle["close"]
        predictor = close.pct_change().rolling(3, min_periods=3).mean()
        return _result(close.index, predictor)

    out = probe_signal_causality(clean, _bundle(), _spec())
    assert out["ok"] is True


def test_future_predictor_leak_is_rejected():
    def leak(bundle):
        close = bundle["close"]
        return _result(close.index, close.shift(-1))

    out = probe_signal_causality(leak, _bundle(), _spec())
    assert out["ok"] is False
    assert out["reason"].startswith("causality_violation@")


def test_future_eligible_leak_is_rejected():
    def leak(bundle):
        close = bundle["close"]
        eligible = (close.shift(-1) > close).fillna(False).astype(bool)
        return _result(close.index, close, eligible)

    out = probe_signal_causality(leak, _bundle(), _spec())
    assert out["ok"] is False
    assert out["reason"].startswith("causality_violation@")


def test_reading_future_declared_target_is_rejected():
    def target_leak(bundle):
        close = bundle["close"]
        return _result(close.index, bundle["target"].shift(-1))

    out = probe_signal_causality(target_leak, _bundle(), _spec())
    assert out["ok"] is False
    assert out["reason"].startswith("causality_violation@")


def test_unseeded_stochastic_signal_is_inconclusive_and_rejected():
    def stochastic(bundle):
        close = bundle["close"]
        predictor = pd.Series(np.random.default_rng().normal(size=len(close)), index=close.index)
        return _result(close.index, predictor)

    out = probe_signal_causality(stochastic, _bundle(), _spec())
    assert out == {"ok": False, "reason": "probe_inconclusive", "detail": "signal is not deterministic"}


def test_cached_future_predictor_cannot_survive_process_isolation():
    cache = {"predictor": None}

    def cached_leak(bundle):
        close = bundle["close"]
        if cache["predictor"] is None:
            cache["predictor"] = close.shift(-1)
        return _result(close.index, cache["predictor"])

    out = probe_signal_causality(cached_leak, _bundle(10), _spec())
    assert out["ok"] is False
    assert out["reason"].startswith("causality_violation@")


def test_every_usable_decision_is_tested_not_just_sparse_legacy_cutpoints():
    def gap_leak(bundle):
        close = bundle["close"]
        predictor = close.copy()
        # Position 5 falls between the old cutpoints and position 33 is after
        # the old final cutpoint.  Both leaks escaped the former sparse probe.
        predictor.iloc[5] = close.iloc[6]
        predictor.iloc[33] = close.iloc[34]
        return _result(close.index, predictor)

    out = probe_signal_causality(gap_leak, _bundle(), _spec())
    assert out["ok"] is False
    assert out["reason"].startswith("causality_violation@")


def test_zero_perturbation_rejects_a_future_nonzero_predicate_leak():
    def predicate_leak(bundle):
        close = bundle["close"]
        eligible = close.shift(-1).ne(0).fillna(False).astype(bool)
        return _result(close.index, close, eligible)

    out = probe_signal_causality(predicate_leak, _bundle(10), _spec())
    assert out["ok"] is False
    assert out["reason"].startswith("causality_violation@")


def test_noop_or_incomplete_caller_cutpoints_fail_closed():
    bundle = _bundle(10)

    def clean(bundle):
        close = bundle["close"]
        return _result(close.index, close)

    out = probe_signal_causality(clean, bundle, _spec(), cutpoints=[bundle["close"].index[-1]])
    assert out["ok"] is False
    assert out["reason"] == "probe_inconclusive"
