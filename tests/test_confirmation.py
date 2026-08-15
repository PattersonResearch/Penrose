from __future__ import annotations

import pytest

from penrose import config
from penrose.corpus import (
    configured_reserve_epochs,
    reserve_epoch_status,
    validate_reserve_epoch_id,
)


def _epoch(**extra):
    return {"epoch_id": "e1", "start": "2024-01-01", "end": "2024-12-31", **extra}


def test_reserve_status_distinguishes_unconfigured_from_inadequate(monkeypatch):
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {"reserve_id": "r", "epochs": []})
    assert reserve_epoch_status()["status"] == "unconfigured"

    monkeypatch.setattr(config, "CONFIRMATION_RESERVE",
                        {"reserve_id": "r", "epochs": [_epoch()]})
    status = reserve_epoch_status()
    # Declared reserve adequacy must reject a too-thin epoch before any reserve fetch.
    assert status["status"] == "inadequate"
    assert status["adequate_epochs"] == []
    assert configured_reserve_epochs() == []


def test_configured_reserve_epochs_requires_the_dsr_power_floor(monkeypatch):
    floor = config.DSR_DECISION["min_oos_bars"]
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r", "epochs": [_epoch(min_effective_obs=floor)],
    })

    epochs = configured_reserve_epochs()

    assert [epoch["epoch_id"] for epoch in epochs] == ["e1"]
    assert epochs[0]["min_effective_obs"] == floor


@pytest.mark.parametrize("epoch_id", [
    "", ".", "..", "a..b", "a/b", r"a\b", "/absolute", r"C:\absolute",
    " leading", "trailing ", "\x00control", "line\nbreak", "unicod\u00e9",
    "lookalike\u2215slash", "a" * 97, 7, None,
])
def test_reserve_epoch_id_rejects_unsafe_or_aliased_filenames(epoch_id):
    with pytest.raises(ValueError):
        validate_reserve_epoch_id(epoch_id)


@pytest.mark.parametrize("epoch_id", ["e1", "reserve-2024.Q4", "A_b-9", "a" * 96])
def test_reserve_epoch_id_preserves_safe_existing_values_exactly(epoch_id):
    assert validate_reserve_epoch_id(epoch_id) == epoch_id


def test_one_unsafe_epoch_id_invalidates_the_whole_reserve(monkeypatch):
    floor = config.DSR_DECISION["min_oos_bars"]
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "r",
        "epochs": [
            _epoch(epoch_id="safe", min_effective_obs=floor),
            _epoch(epoch_id="../escape", start="2025-01-01", end="2025-12-31",
                   min_effective_obs=floor),
        ],
    })

    status = reserve_epoch_status()

    assert status["status"] == "invalid"
    assert status["epochs"] == []
    assert configured_reserve_epochs() == []
