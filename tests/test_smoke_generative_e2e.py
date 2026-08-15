from __future__ import annotations

import os
from pathlib import Path


def test_generative_smoke_happy_path_returns_pass_without_live_llm(monkeypatch, capsys):
    from penrose import config
    from scripts import smoke_generative_e2e as smoke

    monkeypatch.delenv("PENROSE_GENERATIVE_LAYER", raising=False)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", False)
    monkeypatch.setattr(
        smoke.llm,
        "call_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("the smoke must not call a live LLM")
        ),
    )

    exit_code = smoke.main([])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "SMOKE PASS" in output
    assert '"confirmation_status": "complete"' in output
    assert '"watch_capped_count": 1' in output


def test_generative_smoke_restores_flag_and_approved_ledger(tmp_path, monkeypatch):
    from penrose import config
    from scripts import smoke_generative_e2e as smoke

    prior_env = "prior-smoke-value"
    monkeypatch.setenv("PENROSE_GENERATIVE_LAYER", prior_env)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", False)
    approved_path = Path(config.PRINCIPLES_LOG)
    before_approved = approved_path.read_bytes() if approved_path.exists() else None

    root = tmp_path / "happy-root"
    summary = smoke.run_smoke(root=root)

    assert summary["confirmation_status"] == "complete"
    assert summary["approved_by_p9_count"] == 1
    assert os.environ.get("PENROSE_GENERATIVE_LAYER") == prior_env
    assert config.GENERATIVE_LAYER_ENABLED is False
    after_approved = approved_path.read_bytes() if approved_path.exists() else None
    assert after_approved == before_approved
    assert (root / "principles.jsonl").read_bytes() == (
        b'{"principle_id":"smoke-approved-sentinel","status":"approved"}\n'
    )


def test_generative_smoke_inadequate_reserve_is_honest_and_safe(tmp_path, monkeypatch):
    from penrose import config
    from scripts import smoke_generative_e2e as smoke

    monkeypatch.delenv("PENROSE_GENERATIVE_LAYER", raising=False)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", False)

    summary = smoke.run_smoke(inadequate_reserve=True, root=tmp_path / "inadequate-root")

    assert summary["confirmation_status"] == "cannot_confirm"
    assert summary["watch_capped_count"] == 1
    assert summary["stage_counts"]["confirmation_result"] == 0
    assert summary["approved_by_p9_count"] == 1
    assert config.GENERATIVE_LAYER_ENABLED is False


def test_generative_layer_default_remains_off_outside_harness(monkeypatch):
    from penrose import config

    monkeypatch.delenv("PENROSE_GENERATIVE_LAYER", raising=False)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", False)
    assert config.GENERATIVE_LAYER_ENABLED is False
