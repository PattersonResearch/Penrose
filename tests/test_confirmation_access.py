"""Capability-only confirmation access regressions (reserve slice 2)."""
from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from penrose import config
from penrose.data import client
from penrose.data.contract import DataBundle, Series
from penrose.data_access import (
    DataAccessAuthority,
    ReserveDataBoundaryError,
    _mint_confirmation_access,
)
from penrose.failures import EngineInvariantError
from penrose.runtime import RuntimeContext


RESERVE = {
    "reserve_id": "confirmation-access-fixture",
    "epochs": [{
        "epoch_id": "e1", "start": "2024-01-10", "end": "2024-01-12",
        "min_effective_obs": config.DSR_DECISION["min_oos_bars"],
    }],
}


def _series(name: str, start="2024-01-01", end="2024-02-09") -> Series:
    index = pd.date_range(start, end, freq="D", tz="UTC")
    return Series(name, pd.Series(range(len(index)), index=index), "fixture", "unit")


def _archive(tmp_path, *, pipeline_spec=True) -> None:
    from penrose import __version__
    from penrose.synthesize import SHORTLIST_RULE

    root = tmp_path / "syntheses" / "run-access"
    root.mkdir(parents=True)
    spec = {
        "claim_type": "formulaic_signal", "signal": "price(sig)",
        "trade_series": "trade", "position_map": "sign",
    }
    row = {
        "claim_id": "run-access-c001", "raw_hypothesis_id": "raw-c1",
        "raw": {"statement": "candidate", "strategy_class": "x"}, "admitted": True,
        "data_provenance": {"periods": [{"start": "2020-01-01", "end": "2021-01-01"}]},
    }
    if pipeline_spec:
        row["pipeline_spec"] = spec
    # Migration: confirmable fixtures now carry the frozen discovery effect required by the evaluator.
    (root / "manifest.json").write_text(json.dumps({
        "status": "complete", "generation_budget": 1, "candidates_generated": 1,
        "dream_run_id": "run-access", "synthesis_run_id": "run-access",
        "source_type": "synthesized_hypothesis", "artifact_dir": str(root),
        "pipeline_run": {"decisions": [{"claim_id": row["claim_id"], "verdict": "watch", "holdout_sharpe": 2.0}]},
    }))
    (root / "candidates.normalized.jsonl").write_text(json.dumps(row) + "\n")
    (root / "confirmation_shortlist.json").write_text(json.dumps({
        "schema_version": 1, "rule": SHORTLIST_RULE, "engine_version": __version__,
        "run_id": "run-access", "decision_ids_consulted": [], "derived_post_hoc": False,
        "generated_at": "2026-07-21T00:00:00+00:00",
        "candidates": [{"claim_id": row["claim_id"], "discovery_verdict": "watch",
                        "decision_id": None, "shortlisted": True}],
    }))
    (root / "source.md").write_text("# frozen synthesis")


def _configure_confirmation(tmp_path, monkeypatch, *, pipeline_spec=True) -> None:
    _archive(tmp_path, pipeline_spec=pipeline_spec)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)


def test_confirmation_fetch_reads_epoch_that_development_excludes(monkeypatch):
    """Spec 1/2: the confirmation capability restores only its assigned epoch."""
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    monkeypatch.setattr(client, "_catalog_loader_available", lambda: False)
    monkeypatch.setattr(
        client, "_binance_btc_daily", lambda start, end: _series("btc_price", start, end))
    monkeypatch.setattr(
        client, "_deribit_dvol_daily", lambda start, end: _series("btc_implied_vol", start, end))

    development = client.fetch_bundle("2024-01-10", "2024-01-12")
    confirmation = client.fetch_bundle(
        "2024-01-10", "2024-01-12", access=_mint_confirmation_access(RESERVE, "e1"))

    assert development.data_access_mode == "development"
    assert development.series["btc_price"].data.empty
    assert confirmation.data_access_mode == "confirmation"
    assert list(confirmation.series["btc_price"].data.index) == list(
        pd.date_range("2024-01-10", "2024-01-12", freq="D", tz="UTC"))


def test_confirm_run_threads_epoch_authority_to_fetch_and_replay_context(tmp_path, monkeypatch):
    """Spec 2/3: every supported loader inside confirmation receives the same capability."""
    from penrose.confirmation import confirm_run
    from penrose.data import client as dataclient
    from penrose.pipeline import confirmation_eval

    _configure_confirmation(tmp_path, monkeypatch)
    floor = max(1600, config.DSR_DECISION["min_oos_bars"])  # Reach the real pre-burn raw-N gate.
    seen = {}

    def fetch_bundle(*, start, end, access):
        seen["fetch_access"] = access
        index = pd.date_range(start, periods=floor, freq="D", tz="UTC")
        return DataBundle(
            series={"reserve": Series("reserve", pd.Series(range(floor), index=index), "fixture", "x")},
            requested_window=(start, end),
        )

    # Migration: the evaluator, not run_source/P7, must receive the minted confirmation authority.
    def evaluate(claim, _bundle, _epoch, **kwargs):
        seen["evaluator_access"] = kwargs["context"].data_access
        return {"status": "confirmed", "executed_spec": claim.data_provenance["formulaic_signal_spec"]}

    monkeypatch.setattr(dataclient, "fetch_bundle", fetch_bundle)
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)
    result = confirm_run("run-access")

    assert result["status"] == "complete"
    for authority in seen.values():
        assert authority.mode == "confirmation"
        assert authority.epoch_id == "e1"
    assert seen["fetch_access"] == seen["evaluator_access"]


def test_missing_frozen_spec_refuses_before_mint_or_reserve_load(tmp_path, monkeypatch):
    """Spec 4: no capability or reserve row is touched for an unfrozen candidate."""
    from penrose import confirmation
    from penrose.data import client as dataclient

    _configure_confirmation(tmp_path, monkeypatch, pipeline_spec=False)
    monkeypatch.setattr(
        confirmation, "_mint_confirmation_access",
        lambda *_args: (_ for _ in ()).throw(AssertionError("reserve authority must not mint")),
    )
    monkeypatch.setattr(
        dataclient, "fetch_bundle",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("reserve rows must not load")),
    )

    result = confirmation.confirm_run("run-access")

    assert result["status"] == "refused"
    assert result["reason"] == "no_frozen_spec_for_candidate"


def test_confirmation_authority_has_no_public_constructor_or_export():
    """Spec 5: ordinary callers cannot turn a mode flag into reserve access."""
    from penrose import data_access

    assert "_mint_confirmation_access" not in data_access.__all__
    with pytest.raises(ValueError, match="only be minted internally"):
        DataAccessAuthority(mode="confirmation", reserve=RESERVE)


def test_ordinary_run_source_refuses_confirmation_authority_before_data_fetch(
        tmp_path, monkeypatch):
    """Finding 1: an ordinary adjudication cannot reuse confirmation access."""
    from penrose.pipeline import run as runmod

    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", RESERVE)
    context = RuntimeContext.from_config().with_data_access(
        _mint_confirmation_access(RESERVE, "e1"))
    monkeypatch.setattr(
        client, "fetch_bundle",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("reserve data must not load")),
    )

    with pytest.raises(EngineInvariantError, match="restricted to a confirmation run"):
        runmod.run_source(tmp_path / "ordinary.md", source_type="external_source",
                          context=context)


def test_retargeted_confirmation_authority_signature_is_refused_at_construction_and_clip(
        monkeypatch):
    """Finding 3: replacing a minted authority cannot retarget its epoch."""
    reserve = {
        "reserve_id": "confirmation-access-two-epochs",
        "epochs": [
            *RESERVE["epochs"],
            {"epoch_id": "e2", "start": "2024-02-10", "end": "2024-02-12",
             "min_effective_obs": config.DSR_DECISION["min_oos_bars"]},
        ],
    }
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", reserve)
    authority = _mint_confirmation_access(reserve, "e1")

    with pytest.raises(ValueError, match="signature is invalid"):
        replace(authority, epoch_id="e2", window=("2024-02-10", "2024-02-12"))

    # The active clip boundary repeats validation for an instance mutated outside
    # dataclasses' normal constructor path.
    object.__setattr__(authority, "epoch_id", "e2")
    object.__setattr__(authority, "window", ("2024-02-10", "2024-02-12"))
    with pytest.raises(ReserveDataBoundaryError, match="signature is invalid"):
        client._clip_to_authorized_view(_series("reserve"), authority)


def test_malformed_frozen_spec_refuses_before_mint_or_reserve_load(tmp_path, monkeypatch):
    """Finding 2: a non-empty but structurally invalid frozen spec never reaches reserve."""
    from penrose import confirmation

    _configure_confirmation(tmp_path, monkeypatch)
    root = tmp_path / "syntheses" / "run-access"
    row = json.loads((root / "candidates.normalized.jsonl").read_text())
    row["pipeline_spec"] = {"claim_type": "formulaic_signal"}
    (root / "candidates.normalized.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(
        confirmation, "_mint_confirmation_access",
        lambda *_args: (_ for _ in ()).throw(AssertionError("reserve authority must not mint")),
    )
    monkeypatch.setattr(
        client, "fetch_bundle",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("reserve rows must not load")),
    )

    result = confirmation.confirm_run("run-access")

    assert result["status"] == "refused"
    assert result["reason"] == "malformed_frozen_spec_for_candidate"
