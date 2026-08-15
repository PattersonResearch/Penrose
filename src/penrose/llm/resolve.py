"""Shadow-mode LLM backend resolution records.

Nothing in the runtime dispatch path imports this module yet.  It exists so the
legacy routing surfaces can be characterized before consumers migrate.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from .. import config


@dataclass(frozen=True)
class BackendCapabilities:
    json_object: bool
    honors_sampling_params: bool


@dataclass(frozen=True)
class BackendLimits:
    max_tokens: int
    max_cost_per_call: float
    timeout_seconds: int | None = None
    max_attempts: int = 1


@dataclass(frozen=True)
class IndependenceIdentity:
    provider_domain: str
    canonical_model: str
    provider_domain_proven: bool

    def independent(self, other) -> bool:
        return (
            self.canonical_model != other.canonical_model
            or (
                self.provider_domain_proven
                and other.provider_domain_proven
                and self.provider_domain != other.provider_domain
            )
        )


@dataclass(frozen=True)
class EnvSecret:
    env_var: str

    def __repr__(self) -> str:
        return f"EnvSecret(env_var={self.env_var!r})"


@dataclass(frozen=True)
class ResolvedBackend:
    role: str
    provider: str
    model: str
    base_url: str | None
    api_key_ref: EnvSecret | None
    capabilities: BackendCapabilities
    billing_mode: str
    reasoning_effort: str
    limits: BackendLimits
    chain_index: int
    source: str

    def identity(self) -> IndependenceIdentity:
        if _is_http_provider(self.provider):
            provider_domain = config._canonical_endpoint(self.base_url or "")
            provider_domain_proven = bool(
                provider_domain
                and provider_domain
                != getattr(config, "_ENDPOINT_UNPARSEABLE", "\0unparseable-endpoint")
            )
        else:
            # A CLI provider is a proven, distinct identity: two different CLI tools
            # (e.g. codex vs claude_cli) are genuinely independent even at the same model
            # name, matching config.fidelity_profile_verifier_is_independent (which compares
            # provider strings). Only a genuinely unidentifiable provider is unproven.
            provider_domain = f"cli:{self.provider}"
            provider_domain_proven = bool(self.provider)
        return IndependenceIdentity(
            provider_domain=provider_domain,
            canonical_model=config._canonical_model(self.model),
            provider_domain_proven=provider_domain_proven,
        )

    def legacy_cache_fields(self) -> dict:
        fields = {
            "provider": self.provider,
            "reasoning_effort": self.reasoning_effort,
        }
        if self.role == "fidelity_refuter" and self.source == "verifier_endpoint":
            verifier_key = (
                getattr(config, "VERIFIER_LLM_API_KEY", "")
                or os.environ.get("PENROSE_LLM_VERIFIER_API_KEY", "")
            )
            if self.base_url and verifier_key:
                fields["verifier_provider"] = hashlib.sha256(
                    f"{self.base_url.rstrip('/')}\0{verifier_key}".encode()
                ).hexdigest()[:12]
        return fields


@dataclass(frozen=True)
class ResolvedRoute:
    role: str
    backends: tuple[ResolvedBackend, ...]
    degraded_fallback: ResolvedBackend | None = None


def _is_http_provider(provider: str) -> bool:
    try:
        return config._provider_kind(provider) == "openai_compat"
    except ValueError:
        return True


def backend_identities_are_independent(
    *,
    verifier_provider: str,
    verifier_model: str,
    verifier_base: str | None,
    generator_provider: str,
    generator_model: str,
    generator_base: str | None,
) -> bool:
    """Compare backend identity inputs through ``ResolvedBackend.identity``."""
    placeholder_capabilities = BackendCapabilities(
        json_object=False,
        honors_sampling_params=False,
    )
    placeholder_limits = BackendLimits(
        max_tokens=0,
        max_cost_per_call=0.0,
    )

    def identity(provider: str, model: str, base_url: str | None):
        return ResolvedBackend(
            role="",
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_ref=None,
            capabilities=placeholder_capabilities,
            billing_mode="",
            reasoning_effort="",
            limits=placeholder_limits,
            chain_index=1,
            source="identity",
        ).identity()

    return identity(
        verifier_provider, verifier_model, verifier_base
    ).independent(
        identity(generator_provider, generator_model, generator_base)
    )


def default_generator_identity() -> IndependenceIdentity:
    """Identity of the DEFAULT generator (DEFAULT_LLM_MODEL on the default endpoint).

    This is the baseline the fidelity verifier must be independent OF. It is derived
    from DEFAULT_LLM_MODEL directly -- NOT from any role's resolution -- so a per-role
    model override (e.g. of claim_extractor) can never shift the independence baseline.
    Matches the legacy preflight (no-profile: DEFAULT_LLM_MODEL + default_base;
    profile: profile_backend("default"), which resolves to the same identity).
    """
    return ResolvedBackend(
        role="",
        provider="openai_compat",
        model=config.DEFAULT_LLM_MODEL,
        base_url=_default_base_url(),
        api_key_ref=None,
        capabilities=BackendCapabilities(json_object=False, honors_sampling_params=False),
        billing_mode="",
        reasoning_effort="",
        limits=BackendLimits(max_tokens=0, max_cost_per_call=0.0),
        chain_index=1,
        source="default_generator",
    ).identity()


def _default_base_url() -> str:
    return (
        os.environ.get("PENROSE_LLM_BASE_URL")
        or "https://api.artificialanalysis.ai/v1"
    ).rstrip("/")


def _verifier_config() -> tuple[str, str]:
    base_url = (
        getattr(config, "VERIFIER_LLM_BASE_URL", "")
        or os.environ.get("PENROSE_LLM_VERIFIER_BASE_URL", "")
    ).rstrip("/")
    api_key = (
        getattr(config, "VERIFIER_LLM_API_KEY", "")
        or os.environ.get("PENROSE_LLM_VERIFIER_API_KEY", "")
    )
    return base_url, api_key


def _configured_backends(role: str, configured) -> list[dict]:
    if role == "module_implementer":
        return config.normalize_module_implementer_backends(configured)
    if role == "module_spec_generator":
        return config.normalize_module_spec_generator_backends(configured)
    if isinstance(configured, dict):
        return [dict(configured)]
    if isinstance(configured, (list, tuple)):
        return [dict(item) for item in configured]
    return []


def _compile_backend(
    role: str,
    backend: dict,
    *,
    chain_index: int,
    source: str,
    profile_name: str | None,
) -> ResolvedBackend:
    role_cfg = {
        **getattr(config, "LLM_ROLE_LIMITS", {}).get(role, {}),
        **backend,
    }
    provider = str(role_cfg.get("provider") or "openai_compat")
    contract = config._provider_contract(provider)
    capabilities = dict(
        role_cfg.get("capabilities") or contract["capabilities"]
    )

    base_url = None
    api_key_ref = None
    resolved_source = source
    if _is_http_provider(provider):
        base_url = _default_base_url()
        api_key_ref = EnvSecret("PENROSE_LLM_API_KEY")
        if role == "fidelity_refuter" and profile_name is None:
            verifier_base, verifier_key = _verifier_config()
            if verifier_base and verifier_key:
                base_url = verifier_base
                api_key_ref = EnvSecret("PENROSE_LLM_VERIFIER_API_KEY")
                resolved_source = "verifier_endpoint"

    timeout_seconds = int(
        config.LLM_TIMEOUTS.get(role, config.LLM_TIMEOUTS.get("default", 90))
    )
    return ResolvedBackend(
        role=role,
        provider=provider,
        model=str(role_cfg["model"]),
        base_url=base_url,
        api_key_ref=api_key_ref,
        capabilities=BackendCapabilities(
            json_object=bool(capabilities.get("json", False)),
            honors_sampling_params=bool(
                capabilities.get("honors_sampling_params", True)
            ),
        ),
        billing_mode=str(
            role_cfg.get("billing_mode") or contract["billing_mode"]
        ),
        reasoning_effort=str(role_cfg.get("reasoning_effort") or ""),
        limits=BackendLimits(
            max_tokens=int(role_cfg.get("max_tokens", 2000)),
            max_cost_per_call=float(role_cfg.get("max_cost_per_call", 1.0)),
            timeout_seconds=timeout_seconds,
            max_attempts=max(1, int(role_cfg.get("max_attempts", 1))),
        ),
        chain_index=chain_index,
        source=resolved_source,
    )


def _default_fidelity_fallback(role: str) -> ResolvedBackend:
    return _compile_backend(
        role,
        {
            "provider": "openai_compat",
            "model": config.DEFAULT_LLM_MODEL,
        },
        chain_index=1,
        source="degraded_default",
        profile_name="default",
    )


def resolve_chain(role: str) -> ResolvedRoute:
    if role not in config.LLM_ROLES:
        raise KeyError(
            f"unknown LLM role {role!r}; defined roles: {list(config.LLM_ROLES)}"
        )

    configured = config.LLM_ROLES[role]
    profile_name = config.resolve_role_profile(role)
    if profile_name is not None:
        configured_backends = _configured_backends(role, configured)
        inherited = configured_backends[0] if configured_backends else {}
        backend_specs = [{**inherited, **config.profile_backend(profile_name)}]
        source = f"profile:{profile_name}"
    else:
        backend_specs = _configured_backends(role, configured)
        source = "role"

    backends = tuple(
        _compile_backend(
            role,
            backend,
            chain_index=index,
            source=source,
            profile_name=profile_name,
        )
        for index, backend in enumerate(backend_specs, start=1)
    )
    degraded_fallback = None
    if (
        backends
        and role == "fidelity_refuter"
        and backends[0].source == "verifier_endpoint"
    ):
        degraded_fallback = _default_fidelity_fallback(role)
    return ResolvedRoute(
        role=role,
        backends=backends,
        degraded_fallback=degraded_fallback,
    )


def resolve(role: str, chain_index: int = 1) -> ResolvedBackend:
    route = resolve_chain(role)
    if not route.backends:
        raise RuntimeError(f"LLM role {role!r} has no configured backend")
    if chain_index < 1 or chain_index > len(route.backends):
        raise IndexError(
            f"LLM role {role!r} has no backend at chain index {chain_index}"
        )
    return route.backends[chain_index - 1]
