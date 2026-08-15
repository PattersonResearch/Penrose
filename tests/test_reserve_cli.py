from __future__ import annotations

import json

from penrose import config
from penrose.corpus import reserve_epoch_status


def _epoch_arg(epoch_id: str, start: str, end: str, min_obs: int) -> str:
    return f"epoch_id={epoch_id},start={start},end={end},min-obs={min_obs}"


def test_reserve_status_unconfigured_points_to_configure(monkeypatch, capsys):
    from penrose import cli

    monkeypatch.setattr(
        config, "CONFIRMATION_RESERVE", {"reserve_id": "reserve", "epochs": []}
    )

    assert cli.main(["reserve"]) == 0

    out = capsys.readouterr().out
    assert "confirmation reserve: unconfigured" in out
    assert "penrose reserve configure" in out
    assert "0 adequate, 0 consumed, 0 available for confirmation." in out


def test_reserve_configure_rejects_overlapping_epochs(capsys):
    from penrose import cli

    floor = config.DSR_DECISION["min_oos_bars"]
    rc = cli.main([
        "reserve", "configure",
        "--epoch", _epoch_arg("first", "2024-01-01", "2024-06-30", floor),
        "--epoch", _epoch_arg("second", "2024-06-30", "2024-12-31", floor),
    ])

    assert rc != 0
    out = capsys.readouterr().out
    assert "epoch 'second'" in out
    assert "overlaps epoch 'first'" in out


def test_reserve_configure_rejects_underpowered_epoch(capsys):
    from penrose import cli

    floor = config.DSR_DECISION["min_oos_bars"]
    rc = cli.main([
        "reserve", "configure",
        "--epoch", _epoch_arg("small", "2024-01-01", "2024-12-31", floor - 1),
    ])

    assert rc != 0
    out = capsys.readouterr().out
    assert "epoch 'small'" in out
    assert f"power floor ({floor})" in out


def test_reserve_configure_emits_engine_adequate_json(capsys):
    from penrose import cli

    floor = config.DSR_DECISION["min_oos_bars"]
    assert cli.main([
        "reserve", "configure", "--reserve-id", "blind-v1",
        "--epoch", _epoch_arg("first", "2024-01-01", "2024-06-30", floor),
        "--epoch", _epoch_arg("second", "2024-07-01", "2024-12-31", floor + 5),
    ]) == 0

    lines = capsys.readouterr().out.splitlines()
    reserve = json.loads(lines[0])
    assert reserve_epoch_status(reserve)["status"] == "adequate"
    assert lines[1] == f"export PENROSE_CONFIRMATION_RESERVE='{lines[0]}'"
    assert "generator is never shown" in lines[2]


def test_reserve_rotate_keeps_legacy_checkpoint_epoch_open_until_ledger_budget_closes(monkeypatch, capsys):
    from penrose import cli

    floor = config.DSR_DECISION["min_oos_bars"]
    reserve = {
        "reserve_id": "blind-v1",
        "epochs": [
            {
                "epoch_id": "burned",
                "start": "2024-01-01",
                "end": "2024-06-30",
                "min_effective_obs": floor,
            },
            {
                "epoch_id": "fresh",
                "start": "2024-07-01",
                "end": "2024-12-31",
                "min_effective_obs": floor,
            },
        ],
    }
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", reserve)
    checkpoint = config.SYNTHESIS_ARCHIVES / "synth-run" / "confirmation_results"
    checkpoint.mkdir(parents=True)
    (checkpoint / "burned.json").write_text("{}")

    assert cli.main(["reserve", "rotate"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert "  burned: available" in lines
    assert "  fresh: available" in lines
    template = json.loads(next(line for line in lines if line.startswith("{")))
    assert [epoch["epoch_id"] for epoch in template["epochs"]] == ["burned", "fresh"]
    assert "open epochs retain their declared budget" in lines[-1]
