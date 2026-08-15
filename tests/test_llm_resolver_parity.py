from __future__ import annotations

from copy import deepcopy

import pytest

from penrose import config
from penrose.llm.resolve import (
    BackendCapabilities,
    EnvSecret,
    IndependenceIdentity,
    resolve,
    resolve_chain,
)


_PROFILE_ENV_NAMES = (
    "PENROSE_LLM_PROFILE",
    *(f"PENROSE_LLM_ROLE_{role.upper()}_PROFILE" for role in config.LLM_ROLES),
)


def _clear_resolution_env(monkeypatch) -> None:
    for name in _PROFILE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name in (
        "PENROSE_MODULE_IMPLEMENTER",
        "PENROSE_MODULE_SPEC_GENERATOR",
        "PENROSE_LLM_BASE_URL",
        "PENROSE_LLM_API_KEY",
        "PENROSE_LLM_VERIFIER_BASE_URL",
        "PENROSE_LLM_VERIFIER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "")
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "")


def _configure_scenario(monkeypatch, scenario):
    _clear_resolution_env(monkeypatch)
    roles = deepcopy(config.LLM_ROLES)
    if scenario == "chain":
        implementer_chain = (
            "codex:impl-primary:max,openai_compat:impl-fallback:high"
        )
        spec_chain = (
            "claude_cli:spec-primary:high,openai_compat:spec-fallback:"
        )
        monkeypatch.setenv("PENROSE_MODULE_IMPLEMENTER", implementer_chain)
        monkeypatch.setenv("PENROSE_MODULE_SPEC_GENERATOR", spec_chain)
        roles["module_implementer"] = config.parse_module_implementer(
            implementer_chain
        )
        roles["module_spec_generator"] = config.parse_module_spec_generator(
            spec_chain
        )
    elif scenario == "per_role_profile":
        monkeypatch.setenv(
            "PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "claude_sub"
        )
    elif scenario == "verifier":
        monkeypatch.setenv(
            "PENROSE_LLM_VERIFIER_BASE_URL",
            "https://verifier.parity.example/v1",
        )
        monkeypatch.setenv(
            "PENROSE_LLM_VERIFIER_API_KEY", "parity-verifier-secret"
        )
    elif scenario != "default":
        raise AssertionError(f"unknown scenario {scenario!r}")
    monkeypatch.setattr(config, "LLM_ROLES", roles)


def _legacy_call_derivation(role):
    """Mirror the read-only resolution block in llm.call, without dispatching."""
    configured = config.LLM_ROLES[role]
    profile_name = config.resolve_role_profile(role)
    if isinstance(configured, dict):
        role_cfg = dict(configured)
    elif isinstance(configured, (list, tuple)) and configured:
        role_cfg = dict(configured[0])
    elif profile_name is not None:
        role_cfg = {}
    else:
        raise RuntimeError(f"LLM role {role!r} has no configured backend")
    role_cfg = {
        **getattr(config, "LLM_ROLE_LIMITS", {}).get(role, {}),
        **role_cfg,
    }
    if profile_name is not None:
        role_cfg.update(config.profile_backend(profile_name))

    provider = str(role_cfg.get("provider") or "openai_compat")
    provider_contract = config._provider_contract(provider)
    capabilities = dict(
        role_cfg.get("capabilities") or provider_contract["capabilities"]
    )
    return {
        "provider": provider,
        "model": str(role_cfg["model"]),
        "json_object": bool(capabilities.get("json", False)),
        "billing_mode": str(
            role_cfg.get("billing_mode")
            or provider_contract["billing_mode"]
        ),
        "max_tokens": int(role_cfg.get("max_tokens", 2000)),
        "max_cost_per_call": float(
            role_cfg.get("max_cost_per_call", 1.0)
        ),
        "reasoning_effort": str(role_cfg.get("reasoning_effort") or ""),
    }


@pytest.mark.parametrize(
    "scenario",
    ["default", "chain", "per_role_profile", "verifier"],
)
@pytest.mark.parametrize("role", list(config.LLM_ROLES))
def test_shadow_resolver_matches_current_call_derivation(
    monkeypatch, scenario, role
):
    _configure_scenario(monkeypatch, scenario)
    try:
        expected = _legacy_call_derivation(role)
    except RuntimeError as exc:
        with pytest.raises(RuntimeError, match="no configured backend"):
            resolve(role)
        assert role == "module_implementer"
        assert scenario in {"default", "per_role_profile", "verifier"}
        assert "no configured backend" in str(exc)
        return

    backend = resolve(role)
    observed = {
        "provider": backend.provider,
        "model": backend.model,
        "json_object": backend.capabilities.json_object,
        "billing_mode": backend.billing_mode,
        "max_tokens": backend.limits.max_tokens,
        "max_cost_per_call": backend.limits.max_cost_per_call,
        "reasoning_effort": backend.reasoning_effort,
    }
    assert observed == expected


def test_chain_order_and_fidelity_degraded_fallback_are_described(monkeypatch):
    _configure_scenario(monkeypatch, "chain")
    route = resolve_chain("module_implementer")
    assert [(backend.chain_index, backend.model) for backend in route.backends] == [
        (1, "impl-primary"),
        (2, "impl-fallback"),
    ]

    _configure_scenario(monkeypatch, "verifier")
    route = resolve_chain("fidelity_refuter")
    assert route.backends[0].base_url == "https://verifier.parity.example/v1"
    assert route.backends[0].api_key_ref == EnvSecret(
        "PENROSE_LLM_VERIFIER_API_KEY"
    )
    assert route.degraded_fallback is not None
    assert route.degraded_fallback.model == config.DEFAULT_LLM_MODEL
    assert route.degraded_fallback.base_url == (
        "https://api.artificialanalysis.ai/v1"
    )


def test_identity_and_legacy_cache_fields_fail_closed(monkeypatch):
    _configure_scenario(monkeypatch, "verifier")
    verifier = resolve("fidelity_refuter")
    generator = resolve("claim_extractor")

    assert verifier.identity().independent(generator.identity()) is True
    assert verifier.legacy_cache_fields() == {
        "verifier_provider": "9a3cc357f456",
        "provider": "openai_compat",
        "reasoning_effort": "",
    }
    assert repr(verifier.api_key_ref) == (
        "EnvSecret(env_var='PENROSE_LLM_VERIFIER_API_KEY')"
    )
    assert IndependenceIdentity(
        provider_domain="unproven-a",
        canonical_model="same-model",
        provider_domain_proven=False,
    ).independent(
        IndependenceIdentity(
            provider_domain="unproven-b",
            canonical_model="same-model",
            provider_domain_proven=False,
        )
    ) is False
    assert BackendCapabilities(
        json_object=True, honors_sampling_params=True
    ).json_object is True


def _rb(provider, model, base_url=None):
    """Minimal ResolvedBackend for independence-identity checks."""
    from penrose.llm.resolve import ResolvedBackend, BackendCapabilities, BackendLimits
    return ResolvedBackend(
        role="fidelity_refuter", provider=provider, model=model, base_url=base_url,
        api_key_ref=None,
        capabilities=BackendCapabilities(json_object=True, honors_sampling_params=False),
        billing_mode="subscription", reasoning_effort="",
        limits=BackendLimits(max_tokens=8000, max_cost_per_call=0.3),
        chain_index=1, source="test",
    )


def test_cli_provider_independence_semantics():
    # F1 tripwire: two DISTINCT CLI providers are independent even at the same model
    # name (matches config's provider-string comparison for profile-routed verifiers).
    codex = _rb("codex", "gpt-5.6-terra").identity()
    claude_same_model = _rb("claude_cli", "gpt-5.6-terra").identity()
    assert codex.independent(claude_same_model) is True
    assert claude_same_model.independent(codex) is True
    # same provider, same model -> NOT independent (fail closed)
    assert codex.independent(_rb("codex", "gpt-5.6-terra").identity()) is False
    # distinct providers, distinct models -> independent
    assert codex.independent(_rb("claude_cli", "sonnet").identity()) is True
    # HTTP endpoint vs CLI -> distinct proven domains -> independent
    http = _rb("openai_compat", "glm-5.2", base_url="https://api.z.ai/api/coding/paas/v4").identity()
    assert http.independent(codex) is True
    # same HTTP host + same model -> NOT independent
    http2 = _rb("openai_compat", "glm-5.2", base_url="https://api.z.ai/api/coding/paas/v4").identity()
    assert http.independent(http2) is False


def test_generator_identity_ignores_role_overrides(monkeypatch):
    # F1 tripwire: the verifier-independence generator baseline is DEFAULT_LLM_MODEL,
    # derived directly (not via claim_extractor's resolution), so a per-role model
    # override cannot silently flip the independence gate.
    from penrose import config
    from penrose.llm import resolve
    monkeypatch.setenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "claude_sub")
    gen = resolve.default_generator_identity()
    assert gen.canonical_model == config._canonical_model(config.DEFAULT_LLM_MODEL)
    # a verifier at the DEFAULT model with no independent endpoint is NOT independent
    # of the default generator (fail closed), regardless of the claim_extractor override.
    verifier = resolve.resolve("fidelity_refuter")
    assert verifier.identity().independent(gen) is False
