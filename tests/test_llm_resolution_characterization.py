from __future__ import annotations

from copy import deepcopy

from penrose import config, llm


_MESSAGES = [
    {"role": "system", "content": "LLM resolution tripwire"},
    {"role": "user", "content": "characterize this request"},
]

_EXPECTED_CACHE_KEYS = {
    "default_text": "a1431f51291d10f5e327c4181fba2d3f10a4921ccd8c0f1633c9c081d5c614e4",
    "chain_reasoning": "a215a3ec06533bc464dbe336821b07c1c88012ed874ff773e6bad00b8ad91fbe",
    "profile_json": "1f659186056b9a5253aff93bf0e92e7f5068616785eb6e88b1e4b7386c01fce8",
    "fidelity_default_json": "784d2c4c15a0ce651533d0c4a93b087ad5f905f226cc935b670d21051cb35027",
    "fidelity_verifier_json": "68e10211e175db893fa2df8fe9a4c4a2222f7dd97568a83cc50775ba2e77aa2f",
    "default_json": "56a2e3efdfbdd57ed9f59f781303bf8dd2a616ca783c3a1a45362524dc1cbffc",
}

_PROFILE_ENV_NAMES = (
    "PENROSE_LLM_PROFILE",
    *(f"PENROSE_LLM_ROLE_{role.upper()}_PROFILE" for role in config.LLM_ROLES),
)


class _FakeProvider:
    def __init__(self, api_key=None, base_url=None):
        self.api_key = api_key or ""
        self.base_url = base_url or ""

    def complete(self, model, messages, **kwargs):
        return {
            "text": '{"characterized": true}',
            "model": model,
            "in_tokens": 7,
            "out_tokens": 3,
            "finish_reason": "stop",
        }


def _clear_llm_env(monkeypatch) -> None:
    for name in _PROFILE_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name in (
        "PENROSE_LLM_BASE_URL",
        "PENROSE_LLM_API_KEY",
        "PENROSE_LLM_VERIFIER_BASE_URL",
        "PENROSE_LLM_VERIFIER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "")
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "")


def _call_and_capture_cache_key(tmp_path, monkeypatch, case, role, **kwargs):
    cache_dir = tmp_path / case
    monkeypatch.setattr(config, "LLM_CACHE_DIR", cache_dir)
    llm.reset_budget()
    llm.call(
        role,
        _MESSAGES,
        temperature=0.125,
        use_cache=True,
        **kwargs,
    )
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    return cache_files[0].stem


def test_cache_key_exact_digests_for_current_call_resolution(tmp_path, monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setattr(config, "DEFAULT_LLM_MODEL", "glm-5.2")
    monkeypatch.setattr(config, "VERIFIER_LLM_MODEL", "glm-5.2")
    monkeypatch.setattr(config, "LLM_ROLES", _default_roles())
    monkeypatch.setattr(llm, "provider_for", lambda _name: _FakeProvider())
    monkeypatch.setattr(llm, "_provider", lambda: _FakeProvider())
    monkeypatch.setattr(llm, "OpenAICompatProvider", _FakeProvider)

    observed = {
        "default_text": _call_and_capture_cache_key(
            tmp_path,
            monkeypatch,
            "default_text",
            "claim_extractor",
            json_mode=False,
        ),
        "chain_reasoning": _call_and_capture_cache_key(
            tmp_path,
            monkeypatch,
            "chain_reasoning",
            "module_implementer",
            json_mode=False,
            backend={
                "provider": "openai_compat",
                "model": "implementer-tripwire",
                "reasoning_effort": "high",
                "max_attempts": 2,
            },
        ),
    }

    monkeypatch.setenv(
        "PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE", "claude_sub"
    )
    observed["profile_json"] = _call_and_capture_cache_key(
        tmp_path,
        monkeypatch,
        "profile_json",
        "claim_extractor",
        json_mode=True,
    )
    monkeypatch.delenv("PENROSE_LLM_ROLE_CLAIM_EXTRACTOR_PROFILE")

    observed["fidelity_default_json"] = _call_and_capture_cache_key(
        tmp_path,
        monkeypatch,
        "fidelity_default_json",
        "fidelity_refuter",
        json_mode=True,
    )

    monkeypatch.setenv(
        "PENROSE_LLM_VERIFIER_BASE_URL", "https://verifier.tripwire.example/v1"
    )
    monkeypatch.setenv(
        "PENROSE_LLM_VERIFIER_API_KEY", "tripwire-verifier-secret"
    )
    observed["fidelity_verifier_json"] = _call_and_capture_cache_key(
        tmp_path,
        monkeypatch,
        "fidelity_verifier_json",
        "fidelity_refuter",
        json_mode=True,
    )

    observed["default_json"] = _call_and_capture_cache_key(
        tmp_path,
        monkeypatch,
        "default_json",
        "claim_extractor",
        json_mode=True,
    )

    assert observed == _EXPECTED_CACHE_KEYS


def _default_roles():
    roles = deepcopy(config.LLM_ROLES)
    for role, configured in roles.items():
        if isinstance(configured, dict) and "model" in configured:
            configured["model"] = "glm-5.2"
    roles["module_implementer"] = []
    roles["module_spec_generator"] = {
        "model": "glm-5.2",
        "max_tokens": 12000,
        "max_cost_per_call": 0.50,
    }
    roles["fidelity_refuter"]["model"] = "glm-5.2"
    return roles


_DEFAULT_PREFLIGHT_ROWS = [
    {"role": "source_titler", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "claim_extractor", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "falsifiability_classifier", "profile": None,
     "provider": "openai_compat", "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "module_spec_generator", "profile": None,
     "provider": "openai_compat", "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "module_implementer", "profile": None, "provider": "",
     "model": "", "billing_mode": "metered"},
    {"role": "fidelity_refuter", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "concept_extractor", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "concept_grounding_refuter", "profile": None,
     "provider": "openai_compat", "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "deep_reader", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "dreamer", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "synthesizer", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "qual_lens_default", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "chat_preflight", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
    {"role": "chat_assistant", "profile": None, "provider": "openai_compat",
     "model": "glm-5.2", "billing_mode": "metered"},
]


def _resolution_view(rows, *, verifier_independent):
    return {
        row["role"]: {
            "provider": row["provider"],
            "model": row["model"],
            "json_required": row["role"] != "module_implementer",
            "independent": (
                verifier_independent
                if row["role"] == "fidelity_refuter"
                else None
            ),
        }
        for row in rows
    }


def test_preflight_default_resolution_golden(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setattr(config, "DEFAULT_LLM_MODEL", "glm-5.2")
    monkeypatch.setattr(config, "VERIFIER_LLM_MODEL", "glm-5.2")
    monkeypatch.setattr(config, "LLM_ROLES", _default_roles())
    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", False)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)

    rows = config.preflight_llm_config()

    assert rows == _DEFAULT_PREFLIGHT_ROWS
    assert config.fidelity_endpoint_verifier_is_independent(
        verifier_base="",
        verifier_model="glm-5.2",
        generator_base="https://api.artificialanalysis.ai/v1",
        generator_model="glm-5.2",
    ) is False
    expected = {
        row["role"]: {
            "provider": row["provider"],
            "model": row["model"],
            "json_required": row["role"] != "module_implementer",
            "independent": (
                False if row["role"] == "fidelity_refuter" else None
            ),
        }
        for row in _DEFAULT_PREFLIGHT_ROWS
    }
    assert _resolution_view(rows, verifier_independent=False) == expected


def test_preflight_chain_and_verifier_resolution_golden(monkeypatch):
    _clear_llm_env(monkeypatch)
    roles = _default_roles()
    roles["module_implementer"] = config.parse_module_implementer(
        "codex:impl-primary:max,openai_compat:impl-fallback:high"
    )
    roles["module_spec_generator"] = config.parse_module_spec_generator(
        "claude_cli:spec-primary:high,openai_compat:spec-fallback:"
    )
    roles["fidelity_refuter"]["model"] = "verifier-tripwire"
    monkeypatch.setattr(config, "LLM_ROLES", roles)
    monkeypatch.setattr(config, "DEFAULT_LLM_MODEL", "glm-5.2")
    monkeypatch.setattr(config, "VERIFIER_LLM_MODEL", "verifier-tripwire")
    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setenv(
        "PENROSE_LLM_VERIFIER_BASE_URL", "https://verifier.tripwire.example/v1"
    )
    monkeypatch.setenv(
        "PENROSE_LLM_VERIFIER_API_KEY", "tripwire-verifier-secret"
    )

    rows = config.preflight_llm_config()
    expected_rows = deepcopy(_DEFAULT_PREFLIGHT_ROWS)
    expected_rows[3].update(
        provider="claude_cli",
        model="spec-primary",
        billing_mode="subscription",
    )
    expected_rows[4].update(
        provider="codex",
        model="impl-primary",
        billing_mode="subscription",
    )
    expected_rows[5]["model"] = "verifier-tripwire"

    assert rows == expected_rows
    assert config.fidelity_endpoint_verifier_is_independent(
        verifier_base="https://verifier.tripwire.example/v1",
        verifier_model="verifier-tripwire",
        generator_base="https://api.artificialanalysis.ai/v1",
        generator_model="glm-5.2",
    ) is True
    expected = {
        row["role"]: {
            "provider": row["provider"],
            "model": row["model"],
            "json_required": row["role"] != "module_implementer",
            "independent": (
                True if row["role"] == "fidelity_refuter" else None
            ),
        }
        for row in expected_rows
    }
    assert _resolution_view(rows, verifier_independent=True) == expected
