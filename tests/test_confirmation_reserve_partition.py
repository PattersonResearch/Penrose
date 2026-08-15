"""Frozen-portfolio confirmation reserve partition regressions."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from penrose import config


def _epoch(epoch_id: str, *, max_tests: int = 3) -> dict:
    return {
        "epoch_id": epoch_id,
        "start": "2024-01-01",
        "end": "2024-12-31",
        "min_effective_obs": config.DSR_DECISION["min_oos_bars"],
        "max_tests": max_tests,
    }


def _identity(test_id: str, lineage: str, reserve: dict, epoch_id: str) -> dict:
    from penrose.confirmation import _reserve_manifest_hash

    return {
        "confirmation_test_id": test_id * 64,
        "family_key": "unit::single",
        "lineage_id": lineage,
        "frozen": {
            "reserve_manifest_hash": _reserve_manifest_hash(reserve),
            "epoch_id": epoch_id,
        },
    }


def test_frozen_partition_inactive_falls_back_to_main_reserve(monkeypatch):
    from penrose import confirmation

    main = {"reserve_id": "main", "epochs": [_epoch("main-2024")]}
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", main)
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", {
        "reserve_id": "unconfigured-frozen-reserve", "epochs": [],
    })

    assert confirmation._confirmation_reserve(claim_type="frozen_portfolio") == main
    assert confirmation._reserve_partition_error() is None


def test_active_partition_isolates_frozen_and_main_attempt_histories(tmp_path, monkeypatch):
    from penrose import confirmation

    main = {"reserve_id": "main", "epochs": [_epoch("main-2024", max_tests=1)]}
    frozen = {"reserve_id": "published-books", "epochs": [_epoch("frozen-2024", max_tests=1)]}
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", main)
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", frozen)

    assert confirmation._confirmation_reserve(claim_type="frozen_portfolio") == frozen
    assert confirmation._confirmation_reserve() == main
    context = SimpleNamespace(policy={
        "CONFIRMATION_RESERVE": main,
        "FROZEN_PORTFOLIO_RESERVE": frozen,
    })
    assert confirmation._confirmation_reserve(
        context, claim_type="frozen_portfolio") == frozen

    # A pre-existing main-pool probe for this lineage must not deflate the
    # frozen pool's prospective denominator or appear in its overlap history.
    main_identity = _identity("a", "shared-lineage", main, "main-2024")
    confirmation._claim_confirmation_attempt(
        tmp_path, main["epochs"][0], main_identity, 1,
        known_epochs=main["epochs"], attempt_reserve=main,
    )
    assert confirmation._prospective_confirmation_denominator(
        tmp_path, frozen["epochs"][0], _identity("b", "shared-lineage", frozen, "frozen-2024"), 1,
        known_epochs=frozen["epochs"], attempt_reserve=frozen,
    ) == 1

    frozen_identity = _identity("b", "shared-lineage", frozen, "frozen-2024")
    confirmation._claim_confirmation_attempt(
        tmp_path, frozen["epochs"][0], frozen_identity, 1,
        known_epochs=frozen["epochs"], attempt_reserve=frozen,
    )

    main_summary = confirmation.confirmation_attempt_summary(tmp_path, main["epochs"][0])
    frozen_summary = confirmation.confirmation_attempt_summary(tmp_path, frozen["epochs"][0])
    assert main_summary["attempts_used"] == frozen_summary["attempts_used"] == 1
    assert [entry["epoch_id"] for entry in confirmation._all_attempt_entries(
        tmp_path, frozen["epochs"], reserve=frozen)] == ["frozen-2024"]
    assert [entry["epoch_id"] for entry in confirmation._all_attempt_entries(
        tmp_path, main["epochs"], reserve=main)] == ["main-2024"]


def _frozen_identity(test_id: str, lineage: str, reserve: dict, epoch_id: str,
                     observed_window: dict) -> dict:
    from penrose.confirmation import _reserve_manifest_hash

    return {
        "confirmation_test_id": test_id * 64,
        "family_key": "frozen::portfolio",
        "lineage_id": lineage,
        "frozen": {
            "reserve_manifest_hash": _reserve_manifest_hash(reserve),
            "epoch_id": epoch_id,
            "frozen_portfolio": {"verification": {"observed_window": observed_window}},
        },
    }


def test_frozen_no_reopen_survives_reserve_rotation(tmp_path):
    """BLOCKER regression: a rotated frozen reserve must NOT reopen a burn.

    The production no-reopen guard reads the FULL cross-vintage history
    (reserve=None).  Adding a vintage changes the whole-reserve manifest hash;
    a manifest-filtered read would drop the prior burn and reopen the holdout.
    """
    from penrose import confirmation

    window = {"start": "2021-01-01", "end": "2021-12-31"}
    v1 = {"reserve_id": "books", "epochs": [_epoch("fp-2021-a", max_tests=2)]}
    identity = _frozen_identity("a", "carver-root", v1, "fp-2021-a", window)
    identity["frozen_portfolio_observed"] = window
    scheduled, _state = confirmation._claim_confirmation_attempt(
        tmp_path, v1["epochs"][0], identity, 2,
        known_epochs=v1["epochs"], attempt_reserve=v1,
    )
    assert scheduled is not None

    # Operator extends the SAME frozen pool with a fresh vintage -> new manifest.
    v2 = {"reserve_id": "books",
          "epochs": [_epoch("fp-2021-a", max_tests=2), _epoch("fp-2022-b", max_tests=2)]}

    # The manifest-filtered read (the old, broken behavior) loses the burn ...
    filtered = confirmation._all_attempt_entries(tmp_path, v2["epochs"], reserve=v2)
    assert confirmation._frozen_portfolio_observed_window_is_burned(
        filtered, "carver-root", window) is False
    # ... but the production guard reads unfiltered and still sees it burned.
    unfiltered = confirmation._all_attempt_entries(tmp_path, v2["epochs"], reserve=None)
    assert confirmation._frozen_portfolio_observed_window_is_burned(
        unfiltered, "carver-root", window) is True


def test_active_partition_frozen_authority_passes_data_boundary(monkeypatch):
    """MAJOR regression: an authority minted against the frozen pool must
    validate at the data boundary (else every partition confirmation fail-closes
    and the feature is non-functional)."""
    from penrose import confirmation, data_access

    main = {"reserve_id": "main", "epochs": [_epoch("main-2024")]}
    frozen = {"reserve_id": "published-books",
              "epochs": [{"epoch_id": "frozen-2030", "start": "2030-01-01",
                          "end": "2030-12-31",
                          "min_effective_obs": config.DSR_DECISION["min_oos_bars"],
                          "max_tests": 3}]}
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", main)
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", frozen)

    access = confirmation._mint_confirmation_access(frozen, "frozen-2030")
    validated = data_access.active_data_access(access)
    assert validated.mode == "confirmation"
    assert validated.epoch_id == "frozen-2030"
    # An authority bound to neither pool is still a hard boundary failure.
    import pytest
    bogus = data_access.DataAccessAuthority(mode="development", manifest_hash="deadbeef")
    with pytest.raises(data_access.ReserveDataBoundaryError):
        data_access.active_data_access(bogus)


def test_development_authority_cannot_bind_frozen_pool(monkeypatch):
    import pytest

    from penrose import confirmation, data_access

    main = {"reserve_id": "main", "epochs": [_epoch("main-2024")]}
    frozen = {
        "reserve_id": "published-books",
        "epochs": [{**_epoch("frozen-2030"), "start": "2030-01-01", "end": "2030-12-31"}],
    }
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", main)
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", frozen)

    forged_development = data_access.DataAccessAuthority(
        mode="development", manifest_hash=data_access.reserve_manifest_hash(frozen))
    with pytest.raises(data_access.ReserveDataBoundaryError):
        data_access.active_data_access(forged_development)

    frozen_confirmation = confirmation._mint_confirmation_access(frozen, "frozen-2030")
    with pytest.raises(data_access.ReserveDataBoundaryError):
        data_access.active_data_access(
            dataclasses.replace(frozen_confirmation, mode="development"))


def test_overlapping_windows_partition_fails_closed(monkeypatch):
    from penrose import confirmation

    main = {"reserve_id": "main", "epochs": [_epoch("main-2024")]}
    frozen = {
        "reserve_id": "published-books",
        "epochs": [{**_epoch("frozen-2024"), "start": "2024-06-01", "end": "2025-05-31"}],
    }
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", main)
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", frozen)

    error = confirmation._reserve_partition_error()
    assert error is not None and "overlaps" in error
    result = confirmation.confirm_run("x")
    assert result["status"] == "needs_review"
    assert result["reason"] == error

    disjoint = {
        "reserve_id": "published-books",
        "epochs": [{**_epoch("frozen-2030"), "start": "2030-01-01", "end": "2030-12-31"}],
    }
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", disjoint)
    assert confirmation._reserve_partition_error() is None


def test_preregistered_tier_runs_contamination_scan(tmp_path, monkeypatch):
    """BLOCKER regression: the preregistered tier must still refuse a holdout
    already contaminated by a prior dev run (freeze TIMING != holdout blindness)."""
    import copy
    import json
    import runpy
    from penrose import confirmation
    from penrose.pipeline import frozen_portfolio

    fixture = runpy.run_path("tests/test_frozen_portfolio_spec.py")
    spec = copy.deepcopy(fixture["_admission_spec"]("preregistered"))
    spec["freeze"] = {
        "evidence_tier": "preregistered",
        "freeze_ref": "registry-receipt",
        "freeze_date": "2026-01-01",
        "holdout": {"start": "2030-01-01", "end": "2030-12-31"},
    }
    spec["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(spec)

    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "TRACES", tmp_path / "traces.jsonl")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    confirmation.register_frozen_portfolio_freeze(spec, archives=tmp_path)
    config.DECISIONS_LOG.write_text(
        json.dumps({"run_id": "already-observed", "claim_spec": spec,
                    "observed_window": {"start": "2030-01-01", "end": "2030-12-31"}}) + "\n",
        encoding="utf-8",
    )
    admission, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path,
        {"pipeline_spec": spec},
        {"metrics": {"frozen_portfolio_cap": {"would_be_verdict": "watch"}}},
        {"epoch_id": "fp-2030", "start": "2030-01-01", "end": "2030-12-31"},
    )
    assert admission is None
    assert refusal is not None and refusal["status"] == "holdout_contaminated_by_prior_runs"


def test_overlapping_active_partition_fails_closed_before_run_load(monkeypatch):
    from penrose import confirmation

    main = {"reserve_id": "main", "epochs": [_epoch("shared")]}
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", main)
    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", {
        "reserve_id": "published-books", "epochs": [_epoch("shared")],
    })

    assert "shares epoch_id" in confirmation._reserve_partition_error()
    result = confirmation.confirm_run("unit-run")
    assert result["status"] == "needs_review"
    assert "shares epoch_id" in result["reason"]

    monkeypatch.setattr(config, "FROZEN_PORTFOLIO_RESERVE", {
        "reserve_id": "main", "epochs": [_epoch("frozen-2024")],
    })
    assert "shares reserve_id" in confirmation._reserve_partition_error()
