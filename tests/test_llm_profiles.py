from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from penrose import config, llm


_PROFILE_ENV_NAMES = (
    "PENROSE_LLM_PROFILE",
    "PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE",
    "PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE",
    "PENROSE_LLM_ROLE_MODULE_IMPLEMENTER_PROFILE",
)


def _clear_profile_env(monkeypatch) -> None:
    for name in _PROFILE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_builtin_profiles_and_profile_backend_copy():
    assert config.LLM_PROFILES == {
        "default": {
            "provider": "openai_compat",
            "model": config.DEFAULT_LLM_MODEL,
            "billing_mode": "metered",
            "capabilities": {"json": True, "honors_sampling_params": True},
        },
        "claude_sub": {
            "provider": "claude_cli",
            "model": "sonnet",
            "billing_mode": "subscription",
            "capabilities": {"json": True, "honors_sampling_params": False},
        },
        "codex": {
            "provider": "codex",
            "model": "gpt-5.6-terra",
            "billing_mode": "subscription",
            "capabilities": {"json": False, "honors_sampling_params": False},
        },
    }
    copied = config.profile_backend("default")
    copied["capabilities"]["json"] = False
    assert config.LLM_PROFILES["default"]["capabilities"]["json"] is True


def test_role_profile_resolution_precedence_and_protected_roles(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("PENROSE_LLM_PROFILE", "claude_sub")

    assert config.resolve_role_profile("claim_extractor") == "claude_sub"
    assert config.resolve_role_profile("fidelity_refuter") is None
    assert config.resolve_role_profile("module_implementer") is None

    monkeypatch.setenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "default")
    monkeypatch.setenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", "claude_sub")
    monkeypatch.setenv("PENROSE_LLM_ROLE_MODULE_IMPLEMENTER_PROFILE", "codex")
    assert config.resolve_role_profile("claim_extractor") == "default"
    assert config.resolve_role_profile("fidelity_refuter") == "claude_sub"
    assert config.resolve_role_profile("module_implementer") == "codex"


def test_unknown_profile_names_are_clear(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("PENROSE_LLM_PROFILE", "missing-profile")
    with pytest.raises(ValueError, match="missing-profile.*claude_sub.*codex.*default"):
        config.resolve_role_profile("claim_extractor")


def test_preflight_returns_redacted_default_table_and_rejects_json_to_codex(monkeypatch):
    _clear_profile_env(monkeypatch)
    rows = config.preflight_llm_config()
    assert [row["role"] for row in rows] == list(config.LLM_ROLES)
    assert all(set(row) == {"role", "profile", "provider", "model", "billing_mode"}
               for row in rows)
    claim_row = next(row for row in rows if row["role"] == "claim_extractor")
    assert claim_row == {
        "role": "claim_extractor",
        "profile": None,
        "provider": "openai_compat",
        "model": config.LLM_ROLES["claim_extractor"]["model"],
        "billing_mode": "metered",
    }

    monkeypatch.setenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "codex")
    with pytest.raises(ValueError, match="claim_extractor.*JSON.*codex"):
        config.preflight_llm_config()


def test_call_profile_keeps_role_caps_and_explicit_backend_wins(monkeypatch):
    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "claude_sub")
    captured = []

    class FakeProvider:
        def complete(self, model, messages, **kwargs):
            captured.append((model, kwargs))
            return {
                "text": "{}",
                "model": model,
                "in_tokens": 10,
                "out_tokens": 5,
                "finish_reason": "stop",
            }

    monkeypatch.setattr(llm, "provider_for", lambda _name: FakeProvider())
    llm.reset_budget()
    response = llm.call(
        "claim_extractor", [], max_tokens=99999, use_cache=False
    )
    assert response.model == "sonnet"
    assert response.sampling_params_honored is False
    assert captured[-1][1]["max_tokens"] == config.LLM_ROLES["claim_extractor"]["max_tokens"]

    response = llm.call(
        "claim_extractor", [], use_cache=False,
        backend={"provider": "openai_compat", "model": "explicit-model"},
    )
    assert response.model == "explicit-model"
    assert response.sampling_params_honored is True


def test_subscription_does_not_accrue_budget_but_metered_does(monkeypatch):
    _clear_profile_env(monkeypatch)

    class FakeProvider:
        def complete(self, model, messages, **kwargs):
            return {
                "text": "{}",
                "model": model,
                "in_tokens": 1000,
                "out_tokens": 500,
                "finish_reason": "stop",
            }

    monkeypatch.setattr(llm, "provider_for", lambda _name: FakeProvider())
    llm.reset_budget()
    monkeypatch.setenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "claude_sub")
    subscription = llm.call("claim_extractor", [], use_cache=False)
    assert subscription.cost_usd == 0.0
    assert llm._BUDGET.spent_today_usd == 0.0
    assert subscription.in_tokens == 1000
    assert subscription.out_tokens == 500

    monkeypatch.delenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE")
    metered = llm.call("claim_extractor", [], use_cache=False)
    assert metered.cost_usd > 0.0
    assert llm._BUDGET.spent_today_usd == metered.cost_usd
    assert metered.sampling_params_honored is True


@pytest.mark.parametrize(
    ("profile_name", "expected_independent"),
    [("claude_sub", True), ("default", False)],
)
def test_fidelity_profile_preflight_and_runtime_independence_agree(
    tmp_path, monkeypatch, profile_name, expected_independent,
):
    from penrose.pipeline import fidelity

    _clear_profile_env(monkeypatch)
    monkeypatch.setenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", profile_name)
    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / ".llm_cache")

    class FakeProvider:
        def complete(self, model, messages, **kwargs):
            return {
                "text": json.dumps({
                    "faithful": True,
                    "confidence": 0.99,
                    "divergences": [],
                    "note": "ok",
                }),
                "model": model,
                "in_tokens": 10,
                "out_tokens": 5,
                "finish_reason": "stop",
            }

    monkeypatch.setattr(llm, "provider_for", lambda _name: FakeProvider())
    llm.reset_budget()

    if expected_independent:
        config.preflight_llm_config()
    else:
        with pytest.raises(ValueError, match="independent fidelity verifier required"):
            config.preflight_llm_config()

    response = llm.call(
        "fidelity_refuter", [{"role": "user", "content": "check"}],
        json_mode=True, use_cache=False,
    )
    result = fidelity.assess(
        SimpleNamespace(
            statement="profile verifier claim",
            mechanism="unit",
            resolved_claim_type="",
        ),
        "def run(bundle, claim, cost): return {}",
    )

    assert response.independent_verifier is expected_independent
    assert result["independent_verifier"] is expected_independent
    assert result["verified"] is expected_independent
    assert result["independence_required_unmet"] is (not expected_independent)
