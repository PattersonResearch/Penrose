import json

import pytest


def test_generate_modes_dispatch_to_existing_implementations(monkeypatch, capsys):
    from penrose import cli, dream, synthesize

    calls = []

    def fake_dream(**kwargs):
        calls.append(("claims", kwargs))
        return {"status": "complete", "mode": "claims"}

    def fake_synthesis(**kwargs):
        calls.append(("specs", kwargs))
        return {"status": "complete", "mode": "specs"}

    monkeypatch.setattr(dream, "run_dream", fake_dream)
    monkeypatch.setattr(synthesize, "run_synthesis", fake_synthesis)

    assert cli.main([
        "generate", "claims", "-n", "3", "--generate-only", "--run-id", "claims-run",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "claims"

    assert cli.main([
        "generate", "specs", "-n", "4", "--generate-only", "--run-id", "specs-run",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "specs"
    assert calls == [
        ("claims", {"n": 3, "generate_only": True, "run_id": "claims-run"}),
        ("specs", {"n": 4, "generate_only": True, "run_id": "specs-run"}),
    ]


@pytest.mark.parametrize(
    ("enabled", "reserve_status", "expected_specs"),
    [
        (False, "unconfigured", "BLOCKED: needs PENROSE_GENERATIVE_LAYER=1; confirmation reserve unconfigured"),
        (True, "inadequate", "BLOCKED: confirmation reserve inadequate"),
        (True, "adequate", "READY"),
    ],
)
def test_bare_generate_prints_live_readiness(
    enabled, reserve_status, expected_specs, monkeypatch, capsys,
):
    from penrose import cli, config, corpus

    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", enabled)
    monkeypatch.setattr(corpus, "reserve_epoch_status", lambda: {"status": reserve_status})

    assert cli.main(["generate"]) == 0
    out = capsys.readouterr().out
    assert f"PENROSE_GENERATIVE_LAYER={int(enabled)}" in out
    assert "claims   broad hypotheses -> referee routes & tests" in out
    assert "specs    executable corpus-grounded signal specs" in out
    assert expected_specs in out


def test_old_generation_commands_are_not_parser_choices(capsys):
    from penrose import cli

    for old_command in ("dream", "synthesize"):
        with pytest.raises(SystemExit) as exc:
            cli.main([old_command])
        assert exc.value.code == 2
        assert "invalid choice" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "dream" not in help_text
    assert "synthesize" not in help_text
    assert "generate" in help_text


def test_generate_help_starts_with_the_two_mode_mental_model(capsys):
    from penrose import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "Generate candidates for the referee. Two modes:" in help_text
    assert "Claims writes questions for the referee to answer; specs writes answers for the referee to check." in help_text
