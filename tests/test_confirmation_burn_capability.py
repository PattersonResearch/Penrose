from __future__ import annotations

import os

import pandas as pd

from penrose.pipeline import p7_backtest as p7


def test_held_burn_capability_cannot_follow_replaced_path_ancestor(tmp_path):
    root = tmp_path / "run"
    trusted = root / "confirmation_locks"
    trusted.mkdir(parents=True)
    parent_fd = os.open(trusted, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    capability = p7.HoldoutBurnCapability(parent_fd, "e1.lock")
    moved = root / "trusted-moved"
    external = tmp_path / "external"
    external.mkdir()
    trusted.rename(moved)
    trusted.symlink_to(external, target_is_directory=True)
    net = pd.Series([0.01] * 120)
    try:
        result = p7.final_holdout_eval(
            "confirmation-claim", net, 252.0, burn_capability=capability)
    finally:
        os.close(parent_fd)

    assert result.get("refused") is not True
    assert (moved / "e1.lock").is_file()
    assert list(external.iterdir()) == []


def test_run_service_threads_explicit_burn_capability_to_final_holdout(monkeypatch):
    from penrose.pipeline import run as runmod

    sentinel = object()
    captured = {}

    def final_holdout(_name, _net, _bars, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(p7, "final_holdout_eval", final_holdout)
    claim = type("Claim", (), {"claim_id": "c", "source_type": "external_source"})()
    decision = type("Decision", (), {
        "verdict": "watch", "metrics": {}, "rationale": "r"})()
    monkeypatch.setattr(runmod, "_holdout_unreachable_reason", lambda *_args: None)
    monkeypatch.setattr(runmod.stages, "p8_verdict", lambda *_args, **kwargs: decision)

    runmod._maybe_consult_holdout(
        claim, {"dsr": 1.0}, {"net": pd.Series([0.01] * 120), "bars_per_year": 252.0},
        decision, False, burn_capability=sentinel)

    assert captured["burn_capability"] is sentinel

    services = runmod._build_claim_run_services(holdout_burn_capability=sentinel)
    consult = services.verdict._deps.consult_holdout
    assert consult.keywords["burn_capability"] is sentinel
