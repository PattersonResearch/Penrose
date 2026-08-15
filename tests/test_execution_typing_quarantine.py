from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import formulaic_signal, stages
from penrose.pipeline.p8_rules import EXECUTION_TYPING_QUARANTINE_REASON


def _claim() -> Claim:
    return Claim(
        claim_id="typed-exec-quarantine",
        statement="An opaque strategy survives the statistical gates.",
        mechanism="unit",
        scope="unit",
        horizon="daily",
        source_id="unit",
        source_span="An opaque strategy survives the statistical gates.",
        claimed_metric_quote="",
    )


def _survivor_backtest(**changes) -> dict:
    backtest = {
        "psr": 0.99,
        "dsr": 0.99,
        "edge_t": 3.0,
        "n_oos": 1200,
        "n_trials": 3,
        "oos_sharpe": 2.0,
        "bars_per_year": 252.0,
        "three_fold": {
            "folds": [1.2, 1.3, 1.1],
            "consistent": True,
        },
        "capacity_usd": 1_000_000,
        "bootstrap": {},
        "permutation": {},
        "regime": {},
    }
    backtest.update(changes)
    return backtest


def _opaque_module(**metadata):
    return SimpleNamespace(
        __file__="/operator/modules/opaque.py",
        __name__="operator.opaque",
        **metadata,
    )


@pytest.mark.parametrize("engine", ["typed", "legacy"])
def test_opaque_untrusted_survivor_is_quarantined_when_enabled(monkeypatch, engine):
    monkeypatch.setattr(config, "P8_ENGINE", engine)
    monkeypatch.setattr(config, "EXECUTION_TYPING_GATE", {"enabled": True})

    decision = stages.p8_verdict(
        _claim(),
        _survivor_backtest(),
        {},
        synthetic=False,
        module=_opaque_module(),
    )

    assert decision.verdict == "needs_review"
    assert decision.kill_reason is None
    assert EXECUTION_TYPING_QUARANTINE_REASON in decision.rationale


@pytest.mark.parametrize("engine", ["typed", "legacy"])
def test_builtin_reviewed_formulaic_module_is_exempt(monkeypatch, engine):
    monkeypatch.setattr(config, "P8_ENGINE", engine)
    monkeypatch.setattr(config, "EXECUTION_TYPING_GATE", {"enabled": True})

    decision = stages.p8_verdict(
        _claim(),
        _survivor_backtest(claim_type="formulaic_signal"),
        {},
        synthetic=False,
        module=formulaic_signal,
    )

    assert decision.verdict == "watch"
    assert EXECUTION_TYPING_QUARANTINE_REASON not in decision.rationale


@pytest.mark.parametrize("engine", ["typed", "legacy"])
def test_engine_authority_typed_claim_is_exempt(monkeypatch, engine):
    monkeypatch.setattr(config, "P8_ENGINE", engine)
    monkeypatch.setattr(config, "EXECUTION_TYPING_GATE", {"enabled": True})

    decision = stages.p8_verdict(
        _claim(),
        _survivor_backtest(execution_typing={"authority": "engine"}),
        {},
        synthetic=False,
        module=_opaque_module(),
    )

    assert decision.verdict == "watch"
    assert EXECUTION_TYPING_QUARANTINE_REASON not in decision.rationale


@pytest.mark.parametrize("engine", ["typed", "legacy"])
def test_opaque_untrusted_kill_is_never_softened(monkeypatch, engine):
    monkeypatch.setattr(config, "P8_ENGINE", engine)
    monkeypatch.setattr(config, "EXECUTION_TYPING_GATE", {"enabled": True})
    backtest = _survivor_backtest(psr=0.5, dsr=0.5, n_oos=5000)

    baseline = stages.p8_verdict(
        _claim(), backtest, {}, synthetic=False, module=None,
    )
    quarantined_lane = stages.p8_verdict(
        _claim(), backtest, {}, synthetic=False, module=_opaque_module(),
    )

    assert baseline.verdict == "kill"
    assert asdict(quarantined_lane) == asdict(baseline)
    assert EXECUTION_TYPING_QUARANTINE_REASON not in quarantined_lane.rationale


@pytest.mark.parametrize("engine", ["typed", "legacy"])
def test_config_flag_off_is_byte_identical(monkeypatch, engine):
    monkeypatch.setattr(config, "P8_ENGINE", engine)
    monkeypatch.setattr(config, "EXECUTION_TYPING_GATE", {"enabled": False})
    backtest = _survivor_backtest()

    without_context = stages.p8_verdict(
        _claim(), backtest, {}, synthetic=False, module=None,
    )
    with_untrusted_context = stages.p8_verdict(
        _claim(), backtest, {}, synthetic=False, module=_opaque_module(),
    )

    assert asdict(with_untrusted_context) == asdict(without_context)


@pytest.mark.parametrize("engine", ["typed", "legacy"])
def test_forged_builtin_metadata_cannot_self_promote(monkeypatch, engine):
    monkeypatch.setattr(config, "P8_ENGINE", engine)
    monkeypatch.setattr(config, "EXECUTION_TYPING_GATE", {"enabled": True})

    decision = stages.p8_verdict(
        _claim(),
        _survivor_backtest(),
        {},
        synthetic=False,
        module=_opaque_module(__penrose_trust_level__="built_in_reviewed"),
    )

    assert decision.verdict == "needs_review"
    assert EXECUTION_TYPING_QUARANTINE_REASON in decision.rationale
