import json
import os
from types import SimpleNamespace

import pytest


def _claim():
    from penrose.brain import Claim

    return Claim(
        claim_id="fid-c1",
        statement="unit claim",
        mechanism="unit",
        scope="unit",
        horizon="1d",
        source_id="unit",
        source_span="unit claim",
        claimed_metric_quote="",
    )


def _install_fake_provider(monkeypatch, tmp_path):
    from penrose import config, llm

    calls = []

    class FakeProvider:
        def __init__(self, api_key=None, base_url=None):
            self.api_key = api_key or os.environ.get("PENROSE_LLM_API_KEY", "")
            self.base_url = (base_url or os.environ.get("PENROSE_LLM_BASE_URL")
                             or "https://default.example/v1").rstrip("/")

        @property
        def available(self):
            return bool(self.api_key)

        def complete(self, model, messages, **kwargs):
            calls.append({"base_url": self.base_url, "api_key": self.api_key, "model": model})
            if "fail-verifier" in self.base_url:
                raise RuntimeError("verifier unavailable")
            return {
                "text": json.dumps({
                    "faithful": True,
                    "confidence": 0.91,
                    "divergences": [],
                    "note": "ok",
                }),
                "model": model,
                "in_tokens": 10,
                "out_tokens": 10,
                "finish_reason": "stop",
            }

    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / ".llm_cache")
    monkeypatch.setitem(config.LLM_ROLES["fidelity_refuter"], "model", "verifier-model")
    monkeypatch.setattr(llm, "OpenAICompatProvider", FakeProvider)
    monkeypatch.setattr(llm, "_PROVIDER", None)
    llm.reset_budget()
    return calls


def test_fidelity_refuter_routes_to_configured_independent_provider(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import fidelity

    calls = _install_fake_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("PENROSE_LLM_BASE_URL", "https://default.example/v1")
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "default-key")
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "https://verifier.example/v1")
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "verifier-key")

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert calls == [{
        "base_url": "https://verifier.example/v1",
        "api_key": "verifier-key",
        "model": "verifier-model",
    }]
    assert result["independent_verifier"] is True
    assert result["verified"] is True


def test_fidelity_refuter_defaults_to_same_provider_when_unset(tmp_path, monkeypatch):
    from penrose import config, llm

    calls = _install_fake_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("PENROSE_LLM_BASE_URL", "https://default.example/v1")
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "default-key")
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "")
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "")

    response = llm.call(
        "fidelity_refuter",
        [{"role": "user", "content": "check"}],
        json_mode=True,
        use_cache=False,
    )

    assert calls == [{
        "base_url": "https://default.example/v1",
        "api_key": "default-key",
        "model": "verifier-model",
    }]
    assert response.independent_verifier is False
    assert response.verifier_degraded is False


def test_fidelity_refuter_propagates_configured_verifier_degradation(monkeypatch):
    from penrose import llm

    class FailingVerifier:
        def complete(self, model, messages, **kwargs):
            raise RuntimeError("verifier unavailable")

    class SuccessfulFallback:
        def complete(self, model, messages, **kwargs):
            return {
                "text": "{}",
                "model": model,
                "in_tokens": 1,
                "out_tokens": 1,
                "finish_reason": "stop",
            }

    monkeypatch.setattr(
        llm,
        "_fidelity_verifier_provider",
        lambda *_args: (FailingVerifier(), True, "configured-verifier"),
    )
    monkeypatch.setattr(llm, "_provider", lambda: SuccessfulFallback())
    llm.reset_budget()

    response = llm.call(
        "fidelity_refuter",
        [{"role": "user", "content": "check"}],
        json_mode=True,
        use_cache=False,
    )

    assert response.verifier_degraded is True
    assert response.independent_verifier is False


def test_fidelity_refuter_empty_configured_reply_falls_back_degraded(monkeypatch):
    from penrose import llm

    calls = []

    class EmptyVerifier:
        def complete(self, model, messages, **kwargs):
            calls.append("verifier")
            return {
                "text": "   ",
                "model": model,
                "in_tokens": 1,
                "out_tokens": 0,
                "finish_reason": "stop",
            }

    class SuccessfulFallback:
        def complete(self, model, messages, **kwargs):
            calls.append("fallback")
            return {
                "text": "{}",
                "model": model,
                "in_tokens": 1,
                "out_tokens": 1,
                "finish_reason": "stop",
            }

    monkeypatch.setattr(
        llm,
        "_fidelity_verifier_provider",
        lambda *_args: (EmptyVerifier(), True, "configured-verifier"),
    )
    monkeypatch.setattr(llm, "_provider", lambda: SuccessfulFallback())
    llm.reset_budget()

    response = llm.call(
        "fidelity_refuter",
        [{"role": "user", "content": "check"}],
        json_mode=True,
        use_cache=False,
    )

    assert calls == ["verifier", "fallback"]
    assert response.text == "{}"
    assert response.verifier_degraded is True
    assert response.independent_verifier is False


def test_fidelity_refuter_verifier_failure_falls_back_same_provider(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import fidelity

    calls = _install_fake_provider(monkeypatch, tmp_path)
    monkeypatch.setenv("PENROSE_LLM_BASE_URL", "https://default.example/v1")
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "default-key")
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "https://fail-verifier.example/v1")
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "verifier-key")

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    # The verifier attempt uses the verifier's own model at the verifier endpoint.
    # On its failure the fallback goes to the DEFAULT provider — and must use the
    # DEFAULT provider's OWN model, never the verifier's model (sending the
    # verifier model to the default endpoint was the "Unknown Model" crash bug).
    assert calls == [
        {"base_url": "https://fail-verifier.example/v1", "api_key": "verifier-key",
         "model": "verifier-model"},
        {"base_url": "https://default.example/v1", "api_key": "default-key",
         "model": config.DEFAULT_LLM_MODEL},
    ]
    assert result["independent_verifier"] is False
    assert result["verified"] is False
    assert "inconclusive" in result["note"]
    assert "not self-certified" in result["note"]


def test_fidelity_assess_degraded_verifier_is_inconclusive(monkeypatch):
    from penrose import llm
    from penrose.pipeline import fidelity

    monkeypatch.setattr(
        llm,
        "call_json",
        lambda *args, **kwargs: (
            {"faithful": True, "confidence": 0.99, "divergences": [], "note": "ok"},
            SimpleNamespace(independent_verifier=False, verifier_degraded=True),
        ),
    )

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["verified"] is False
    assert result["independent_verifier"] is False
    assert "inconclusive" in result["note"]
    assert "not self-certified" in result["note"]


def test_fidelity_assess_degraded_verifier_cannot_be_structurally_recertified(monkeypatch):
    from penrose import llm
    from penrose.pipeline import fidelity

    monkeypatch.setattr(
        llm,
        "call_json",
        lambda *args, **kwargs: (
            {
                "faithful": False,
                "confidence": 0.99,
                "divergences": ["deterministic template objection"],
                "note": "structural false positive",
            },
            SimpleNamespace(independent_verifier=False, verifier_degraded=True),
        ),
    )
    spec = {
        "claim_type": "provided_series_statistic",
        "module_spec_only": True,
        "inputs": ["declared_returns"],
        "_llm_mode": "deterministic-template",
    }

    result = fidelity.assess(_claim(), "{}", spec=spec)

    assert result["provided_series_fidelity_override"] == (
        "deterministic_template_structural"
    )
    assert result["verified"] is False
    assert result["independent_verifier"] is False
    assert result["verifier_degraded"] is True
    assert "not self-certified" in result["note"]


def test_fidelity_assess_default_response_still_certifies(monkeypatch):
    from penrose import config, llm
    from penrose.pipeline import fidelity

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", False)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setattr(
        llm,
        "call_json",
        lambda *args, **kwargs: (
            {"faithful": True, "confidence": 0.99, "divergences": [], "note": "ok"},
            SimpleNamespace(independent_verifier=False, verifier_degraded=False),
        ),
    )

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["verified"] is True
    assert result["independent_verifier"] is False
    assert result["verifier_degraded"] is False
    assert result["independence_required_unmet"] is False
    assert result["note"] == "ok"


def test_fidelity_assess_required_non_independent_is_inconclusive(monkeypatch):
    from penrose import config, llm
    from penrose.pipeline import fidelity

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setattr(
        llm,
        "call_json",
        lambda *args, **kwargs: (
            {"faithful": True, "confidence": 0.99, "divergences": [], "note": "ok"},
            SimpleNamespace(independent_verifier=False, verifier_degraded=False),
        ),
    )

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["verified"] is False
    assert result["independent_verifier"] is False
    assert result["independence_required_unmet"] is True
    assert result["note"] == (
        "independent verifier required (PENROSE_REQUIRE_INDEPENDENT_VERIFIER=1) but "
        "this fidelity check was not independent; inconclusive"
    )


def test_fidelity_assess_required_independent_still_certifies(monkeypatch):
    from penrose import config, llm
    from penrose.pipeline import fidelity

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setattr(
        llm,
        "call_json",
        lambda *args, **kwargs: (
            {"faithful": True, "confidence": 0.99, "divergences": [], "note": "ok"},
            SimpleNamespace(independent_verifier=True, verifier_degraded=False),
        ),
    )

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["verified"] is True
    assert result["independent_verifier"] is True
    assert result["independence_required_unmet"] is False


def test_fidelity_assess_required_waiver_still_certifies(monkeypatch):
    from penrose import config, llm
    from penrose.pipeline import fidelity

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", True)
    monkeypatch.setattr(
        llm,
        "call_json",
        lambda *args, **kwargs: (
            {"faithful": True, "confidence": 0.99, "divergences": [], "note": "ok"},
            SimpleNamespace(independent_verifier=False, verifier_degraded=False),
        ),
    )

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["verified"] is True
    assert result["independent_verifier"] is False
    assert result["independence_required_unmet"] is False


def test_preflight_required_independence_refuses_default_backend(monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "")
    monkeypatch.setitem(
        config.LLM_ROLES["fidelity_refuter"], "model", config.DEFAULT_LLM_MODEL
    )
    monkeypatch.delenv("PENROSE_LLM_VERIFIER_BASE_URL", raising=False)
    monkeypatch.delenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", raising=False)

    with pytest.raises(ValueError) as exc_info:
        config.preflight_llm_config()

    message = str(exc_info.value)
    assert "PENROSE_LLM_VERIFIER_BASE_URL" in message
    assert "PENROSE_LLM_VERIFIER_API_KEY" in message
    assert "PENROSE_LLM_VERIFIER_MODEL" in message
    assert "https://integrate.api.nvidia.com/v1" in message
    assert "PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE" in message
    assert "PENROSE_WAIVE_VERIFIER_INDEPENDENCE=1" in message


def test_preflight_required_different_verifier_model_passes(monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setitem(config.LLM_ROLES["fidelity_refuter"], "model", "independent-model")
    monkeypatch.delenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", raising=False)

    row = next(
        row for row in config.preflight_llm_config()
        if row["role"] == "fidelity_refuter"
    )

    assert row["model"] == "independent-model"
    assert "independence" not in row


@pytest.mark.parametrize(
    "verifier_base",
    [
        "HTTPS://API.ARTIFICIALANALYSIS.AI/v1",
        "https://api.artificialanalysis.ai:443/v1",
        "https://api.artificialanalysis.ai./v1",
        "https://api.artificialanalysis.ai/v1/?x=1#fragment",
        "HTTPS://API.ARTIFICIALANALYSIS.AI.:443/v1/?x=1#fragment",
        # interior duplicate-slash spoof (//v1 resolves to /v1 on the server)
        "https://api.artificialanalysis.ai//v1",
        "https://api.artificialanalysis.ai/v1//",
        # scheme-less and protocol-relative spoofs (bare host vs https generator)
        "api.artificialanalysis.ai/v1",
        "//api.artificialanalysis.ai/v1",
        # RFC-3986 dot-segment spoofs (all route to /v1 server-side)
        "https://api.artificialanalysis.ai/v1/.",
        "https://api.artificialanalysis.ai/./v1",
        "https://api.artificialanalysis.ai/v2/../v1",
        "https://api.artificialanalysis.ai/v1/foo/..",
        # percent-encoded path spoofs (servers percent-decode before routing)
        "https://api.artificialanalysis.ai/%76%31",
        "https://api.artificialanalysis.ai/v1%2F",
        # a wholly different path on the SAME host:port is the same provider, not independent
        "https://api.artificialanalysis.ai/anything/else",
    ],
)
def test_required_independence_rejects_equivalent_endpoint_spelling(
    tmp_path, monkeypatch, verifier_base,
):
    from penrose import config
    from penrose.pipeline import fidelity

    _install_fake_provider(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setenv(
        "PENROSE_LLM_BASE_URL", "https://api.artificialanalysis.ai/v1"
    )
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "same-key")
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", verifier_base)
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "same-key")
    monkeypatch.setitem(
        config.LLM_ROLES["fidelity_refuter"],
        "model",
        f"  {config.DEFAULT_LLM_MODEL.upper()}  ",
    )
    monkeypatch.delenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", raising=False)

    with pytest.raises(ValueError, match="independent fidelity verifier required"):
        config.preflight_llm_config()

    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["independent_verifier"] is False
    assert result["verified"] is False
    assert result["independence_required_unmet"] is True


@pytest.mark.parametrize(
    "verifier_model",
    [
        "glm-5.2\x00",       # trailing NUL
        "glm-5.2​",     # zero-width space
        "﻿glm-5.2",     # BOM
        "glm‐5.2",      # U+2010 hyphen
        "glm−5.2",      # U+2212 minus
        "glm–5.2",      # en dash
        "glm—5.2",      # em dash
        "glm-５.2",      # fullwidth digit 5
        "  GLM-5.2  ",       # case + whitespace
    ],
)
def test_same_model_confusable_spelling_is_not_independent(verifier_model):
    from penrose import config

    gen = "https://api.artificialanalysis.ai/v1"
    assert config.fidelity_endpoint_verifier_is_independent(
        verifier_base=gen, verifier_model=verifier_model,
        generator_base=gen, generator_model="glm-5.2",
    ) is False


@pytest.mark.parametrize(
    "verifier_base",
    [
        "http://api.artificialanalysis.ai/v1",          # scheme differs, same host
        "https://api.artificialanalysis.ai:8443/v1",    # alt port, same host
        "http://api.artificialanalysis.ai:80/v1",       # explicit :80, same host
    ],
)
def test_same_host_different_scheme_or_port_is_not_independent(verifier_base):
    from penrose import config

    gen = "https://api.artificialanalysis.ai/v1"
    assert config.fidelity_endpoint_verifier_is_independent(
        verifier_base=verifier_base, verifier_model="glm-5.2",
        generator_base=gen, generator_model="glm-5.2",
    ) is False


@pytest.mark.parametrize(
    ("verifier_base", "verifier_model"),
    [
        ("https://genuinely-different.example/v1", None),
        ("https://api.artificialanalysis.ai/v1", "genuinely-different-model"),
    ],
)
def test_required_independence_accepts_real_endpoint_or_model_difference(
    tmp_path, monkeypatch, verifier_base, verifier_model,
):
    from penrose import config
    from penrose.pipeline import fidelity

    _install_fake_provider(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", False)
    monkeypatch.setenv(
        "PENROSE_LLM_BASE_URL", "https://api.artificialanalysis.ai/v1"
    )
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "generator-key")
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", verifier_base)
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "verifier-key")
    monkeypatch.setitem(
        config.LLM_ROLES["fidelity_refuter"],
        "model",
        verifier_model or config.DEFAULT_LLM_MODEL,
    )
    monkeypatch.delenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", raising=False)

    config.preflight_llm_config()
    result = fidelity.assess(_claim(), "def run(bundle, claim, cost): return {}")

    assert result["independent_verifier"] is True
    assert result["verified"] is True
    assert result["independence_required_unmet"] is False


def test_cached_fidelity_response_recomputes_canonical_independence(
    tmp_path, monkeypatch,
):
    from penrose import config, llm

    _install_fake_provider(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setenv(
        "PENROSE_LLM_BASE_URL", "https://api.artificialanalysis.ai/v1"
    )
    monkeypatch.setattr(
        config,
        "VERIFIER_LLM_BASE_URL",
        "HTTPS://API.ARTIFICIALANALYSIS.AI.:443/v1/?x=1#fragment",
    )
    monkeypatch.setattr(config, "VERIFIER_LLM_API_KEY", "same-key")
    monkeypatch.setitem(
        config.LLM_ROLES["fidelity_refuter"], "model", config.DEFAULT_LLM_MODEL
    )
    monkeypatch.setattr(
        llm,
        "_cache_get",
        lambda _key: {
            "text": "{}",
            "model": config.DEFAULT_LLM_MODEL,
            "in_tokens": 1,
            "out_tokens": 1,
            "cost_usd": 0.0,
            "elapsed_s": 0.0,
            "cached": False,
            "independent_verifier": True,
            "verifier_degraded": False,
        },
    )

    response = llm.call(
        "fidelity_refuter", [{"role": "user", "content": "check"}],
        json_mode=True, use_cache=True,
    )

    assert response.independent_verifier is False


def test_preflight_required_waiver_is_visible(monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "REQUIRE_INDEPENDENT_VERIFIER", True)
    monkeypatch.setattr(config, "WAIVE_VERIFIER_INDEPENDENCE", True)
    monkeypatch.setattr(config, "VERIFIER_LLM_BASE_URL", "")
    monkeypatch.setitem(
        config.LLM_ROLES["fidelity_refuter"], "model", config.DEFAULT_LLM_MODEL
    )
    monkeypatch.delenv("PENROSE_LLM_VERIFIER_BASE_URL", raising=False)
    monkeypatch.delenv("PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE", raising=False)

    row = next(
        row for row in config.preflight_llm_config()
        if row["role"] == "fidelity_refuter"
    )

    assert row["independence"] == "waived"


def test_fidelity_assess_without_code_reports_non_degraded_unverified():
    from penrose.pipeline import fidelity

    result = fidelity.assess(_claim(), "")

    assert result["verified"] is False
    assert result["verifier_degraded"] is False
