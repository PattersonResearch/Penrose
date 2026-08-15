"""Model abstraction layer.

All LLM roles default to GLM 5x. Recommendation:
one OpenAI-compatible adapter behind a role seam + budget caps + content-hash
cache. Defer multi-provider routing, fallback, eval harness until the first model
swap (its only trigger).

Swap providers by editing config (role -> provider+model) or env vars. No code
changes needed for any OpenAI-compatible endpoint (Artificial Analysis, OpenAI,
GLM's compat endpoint, Ollama, LiteLLM proxy).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .. import config, worker_control
from ..failures import TransientProviderFailure, redact_operator_detail
from . import resolve


# --- response types --------------------------------------------------------- #

@dataclass
class LLMResponse:
    text: str
    model: str
    in_tokens: int
    out_tokens: int
    cost_usd: float
    elapsed_s: float
    cached: bool = False
    finish_reason: str | None = None
    independent_verifier: bool = False
    verifier_degraded: bool = False
    sampling_params_honored: bool = True


# --- budget enforcement ----------------------------------------------------- #

@dataclass
class _Budget:
    spent_today_usd: float = 0.0
    day: str = time.strftime("%Y-%m-%d", time.gmtime())

    def _rollover(self) -> None:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if self.day != today:
            self.day = today
            self.spent_today_usd = 0.0

    def charge(self, usd: float) -> None:
        self._rollover()
        self.spent_today_usd += usd
        if self.spent_today_usd > config.LLM_BUDGET["max_usd_per_day"]:
            raise RuntimeError(
                f"LLM daily budget exceeded: ${self.spent_today_usd:.3f} > "
                f"${config.LLM_BUDGET['max_usd_per_day']:.3f} (per F6 budget cap)"
            )


_BUDGET = _Budget()


def _is_rate_limit_error_text(text: str) -> bool:
    msg = (text or "").lower()
    return "llm http 429" in msg or "429" in msg or "rate limit" in msg or "rate_limit" in msg


def _report_rate_limit() -> None:
    worker_control.report_rate_limit()


def _report_success() -> None:
    worker_control.report_success()


def reset_budget() -> None:
    """Test hook."""
    _BUDGET.spent_today_usd = 0.0


# --- content-hash cache ----------------------------------------------------- #

def _cache_key(model: str, messages: list[dict], **kw) -> str:
    blob = json.dumps({"model": model, "messages": messages, **kw}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_get(key: str) -> Optional[dict]:
    p = config.LLM_CACHE_DIR / f"{key}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except (json.JSONDecodeError, OSError, TypeError, UnicodeError):
            return None
    return None


def _cache_put(key: str, payload: dict) -> None:
    config.LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = config.LLM_CACHE_DIR / f"{key}.json"
    p.write_text(json.dumps(payload, default=str))


# --- the OpenAI-compatible adapter ------------------------------------------ #

class OpenAICompatProvider:
    """One adapter for everything OpenAI-shaped.

    Works for: Artificial Analysis, OpenAI, z.ai's compat endpoint, Ollama,
    LiteLLM proxy, vLLM, etc. Configure via env vars or config.LLM_PROVIDER.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.api_key = api_key or os.environ.get("PENROSE_LLM_API_KEY") or ""
        self.base_url = (base_url or os.environ.get("PENROSE_LLM_BASE_URL")
                         or "https://api.artificialanalysis.ai/v1").rstrip("/")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, model: str, messages: list[dict],
                 max_tokens: int = 2000, temperature: float = 0.2,
                 response_format: Optional[dict] = None, timeout: int = 90,
                 extra_body: Optional[dict] = None) -> dict:
        if not self.available:
            raise RuntimeError(
                "no PENROSE_LLM_API_KEY set; copy .env.example to .env and add a key "
                "(F6-lite needs an OpenAI-compatible endpoint to call)"
            )
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format:
            body["response_format"] = response_format
        if extra_body:
            # Some providers (Gemini 2.5 thinking models) accept extra knobs via
            # an OpenAI-extension `extra_body`. Penrose uses this to cap thinking
            # tokens when needed; harmless on providers that ignore it.
            body.update(extra_body)

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json",
                     "User-Agent": "penrose/0.2"},
            method="POST",
        )
        last_err = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                err = e.read().decode(errors="replace")[:500] if hasattr(e, "read") else str(e)
                if e.code == 429 or 500 <= e.code <= 599:
                    if e.code == 429:
                        _report_rate_limit()
                    raise TransientProviderFailure(
                        f"LLM provider temporarily unavailable (HTTP {e.code}).",
                        audit_detail={"status": e.code, "response": err},
                        cause=e,
                    ) from e
                # Authentication, authorization, bad requests, and other 4xx
                # responses are permanent for this request and are never retried.
                # Surface the provider's own reason (redacted of any echoed key) so
                # the failure is diagnosable instead of an opaque status code.
                reason = re.sub(r"(?i)(bearer|sk-|nvapi-)[A-Za-z0-9._\-]+", r"\1<redacted>", err)
                raise RuntimeError(
                    f"LLM provider rejected request (HTTP {e.code}): {reason}"
                ) from e
            except (TimeoutError, socket.timeout, ConnectionResetError,
                    ConnectionAbortedError, ConnectionRefusedError, BrokenPipeError) as e:
                last_err = e
                if attempt == 0:
                    continue
                raise TransientProviderFailure(
                    "LLM provider connection failed temporarily.",
                    audit_detail=e,
                    cause=e,
                ) from e
            except urllib.error.URLError as e:
                reason = getattr(e, "reason", None)
                if isinstance(reason, (
                    TimeoutError,
                    socket.timeout,
                    ConnectionResetError,
                    ConnectionAbortedError,
                    ConnectionRefusedError,
                    BrokenPipeError,
                )):
                    last_err = e
                    if attempt == 0:
                        continue
                    raise TransientProviderFailure(
                        "LLM provider connection failed temporarily.",
                        audit_detail=e,
                        cause=e,
                    ) from e
                raise RuntimeError("LLM provider connection failed") from e
        else:
            raise last_err or RuntimeError("LLM request failed")

        usage = data.get("usage", {})
        choice = (data.get("choices") or [{}])[0]
        return {
            "text": (choice.get("message", {}) or {}).get("content") or "",
            "model": data.get("model", model),
            "in_tokens": usage.get("prompt_tokens", 0),
            "out_tokens": usage.get("completion_tokens", 0),
            "finish_reason": choice.get("finish_reason"),
        }


# --- role-driven public API ------------------------------------------------- #

class CodexCLIProvider:
    """Routes a completion to headless `codex exec` (a coding agent) instead of an HTTP
    endpoint. Used only where strong coding+reasoning is required (module_implementer) and a
    cheap HTTP model produces look-ahead-biased code. Opt-in via a role's provider="codex";
    a public cloner without a codex subscription keeps the OpenAI-compatible default. The
    generated module is STILL validated (AST scan + look-ahead gate + Docker sandbox +
    fidelity) — the gate is the trust boundary, not the model. Code-only: JSON/response_format
    calls are refused (route JSON roles to the OpenAI-compatible provider)."""

    def __init__(self):
        self.bin = os.environ.get("PENROSE_CODEX_BIN", "codex")

    @property
    def available(self) -> bool:
        return bool(shutil.which(self.bin))

    def complete(self, model: str, messages: list[dict],
                 max_tokens: int = 2000, temperature: float = 0.2,
                 response_format: Optional[dict] = None, timeout: int = 90,
                 extra_body: Optional[dict] = None) -> dict:
        if response_format:
            raise RuntimeError(
                "CodexCLIProvider handles code-generation only, not JSON/response_format "
                "calls — route JSON roles to the OpenAI-compatible provider.")
        if not self.available:
            raise RuntimeError(f"codex binary {self.bin!r} not found on PATH "
                               "(set PENROSE_MODULE_IMPLEMENTER_PROVIDER=openai_compat to use the HTTP model)")
        effort = str((extra_body or {}).get("reasoning_effort") or "high")
        prompt = "\n\n".join(f"[{m.get('role', 'user')}]\n{m.get('content', '')}" for m in messages)
        # Ephemeral scratch file for codex's `-o` output — subprocess IPC, immediately
        # unlinked below. NOT scientific persistence (no atomic rename into any store), so
        # it deliberately uses the plain NamedTemporaryFile idiom rather than the atomic
        # write-and-rename pattern the storage-boundary scanner (correctly) guards.
        with tempfile.NamedTemporaryFile(prefix="codex_impl_", suffix=".txt",
                                         delete=False) as _out_tmp:
            out_path = _out_tmp.name
        try:
            cmd = [self.bin, "exec", "-m", model,
                   "-c", f"model_reasoning_effort={effort}",
                   "-s", "read-only", "--skip-git-repo-check", "-o", out_path, prompt]
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(input="", timeout=timeout)
            except subprocess.TimeoutExpired as e:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()  # reap the process after terminating its whole session group
                raise TransientProviderFailure(
                    f"codex exec timed out after {timeout}s",
                    audit_detail={"provider": "codex", "model": model}) from e
            if proc.returncode:
                diagnostic = (stderr or "").strip()[:500] or "no stderr diagnostic"
                raise RuntimeError(
                    f"codex exec failed with exit code {proc.returncode}: {diagnostic}")
            text = ""
            try:
                with open(out_path, "r", encoding="utf-8") as fh:
                    text = fh.read()
            except OSError:
                pass
            if not text.strip():
                text = stdout or ""
        finally:
            try:
                os.unlink(out_path)
            except OSError:
                pass
        # codex is subscription-flat; report token estimates for logging, cost 0.
        in_tok = sum(len(str(m.get("content", ""))) for m in messages) // 4
        return {"text": text, "model": model,
                "in_tokens": in_tok, "out_tokens": len(text) // 4, "finish_reason": "stop"}


class ClaudeCLIProvider:
    """Routes a pure completion to a user's headless Claude Code subscription."""

    def __init__(self):
        self.bin = os.environ.get("PENROSE_CLAUDE_BIN", "claude")

    @property
    def available(self) -> bool:
        return bool(shutil.which(self.bin))

    def complete(self, model: str, messages: list[dict],
                 max_tokens: int = 2000, temperature: float = 0.2,
                 response_format: Optional[dict] = None, timeout: int = 90,
                 extra_body: Optional[dict] = None) -> dict:
        if not self.available:
            raise RuntimeError(
                f"claude binary {self.bin!r} not found on PATH "
                "(install Claude Code or set PENROSE_CLAUDE_BIN to its executable)")

        system = "\n\n".join(
            str(m.get("content", "") or "") for m in messages
            if m.get("role") == "system"
        )
        prompt = "\n\n".join(
            f"[{m.get('role', 'user')}]\n{m.get('content', '')}" for m in messages
            if m.get("role") != "system"
        )
        json_mode = bool(response_format and response_format.get("type") == "json_object")
        if json_mode:
            instruction = "Output ONLY a single valid JSON object. No prose, no markdown code fences."
            prompt = f"{prompt}\n\n{instruction}" if prompt else instruction

        cmd = [self.bin, "-p", "--model", model, "--system-prompt", system,
               "--output-format", "json", "--tools", ""]
        child_env = os.environ.copy()
        for key in list(child_env):
            if key.startswith("CLAUDECODE") or key == "CLAUDE_CODE_ENTRYPOINT":
                child_env.pop(key, None)
        child_env.pop("ANTHROPIC_API_KEY", None)
        child_env.pop("ANTHROPIC_AUTH_TOKEN", None)

        with tempfile.TemporaryDirectory(prefix="penrose_claude_") as tempdir:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=tempdir, env=child_env, start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(input=prompt, timeout=timeout)
            except subprocess.TimeoutExpired as e:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()  # reap the process after terminating its whole session group
                raise TransientProviderFailure(
                    f"claude -p timed out after {timeout}s "
                    "(the CLI may be awaiting interactive re-authentication; run `claude login`)",
                    audit_detail={"provider": "claude_cli", "model": model}) from e

        if proc.returncode:
            diagnostic = (stderr or "").strip()[:500] or "no stderr diagnostic"
            raise RuntimeError(
                f"claude -p failed with exit code {proc.returncode}: {diagnostic}")
        try:
            envelope = json.loads(stdout or "")
        except (json.JSONDecodeError, TypeError) as exc:
            raise RuntimeError("claude -p returned an invalid JSON envelope") from exc
        if not isinstance(envelope, dict):
            raise RuntimeError("claude -p returned an invalid JSON envelope")

        if envelope.get("is_error") is True or envelope.get("subtype") != "success":
            diagnostic_parts = []
            for value in (envelope.get("message"), envelope.get("result")):
                if value:
                    diagnostic_parts.append(
                        value if isinstance(value, str) else json.dumps(value, default=str))
            raw_diagnostic = " ".join(diagnostic_parts) or "unknown error"
            diagnostic = raw_diagnostic.lower()
            if any(marker in diagnostic for marker in (
                    "auth", "login", "log in", "oauth", "unauthorized", "401")):
                raise TransientProviderFailure(
                    "Claude CLI needs re-authentication; run `claude login`",
                    audit_detail=raw_diagnostic)
            if (_is_rate_limit_error_text(diagnostic)
                    or any(marker in diagnostic for marker in (
                        "usage limit", "quota", "limit reached"))):
                _report_rate_limit()
                raise TransientProviderFailure(
                    "Claude subscription usage limit reached; backing off",
                    audit_detail=raw_diagnostic)
            raise RuntimeError(
                f"claude -p returned an error: {redact_operator_detail(raw_diagnostic)}")

        result = envelope.get("result") or ""
        text = _strip_json_fences(str(result))
        usage = envelope.get("usage", {}) or {}
        return {"text": text, "model": model,
                "in_tokens": usage.get("input_tokens", 0),
                "out_tokens": usage.get("output_tokens", 0),
                "finish_reason": "stop"}


_PROVIDER: Optional[OpenAICompatProvider] = None
_CODEX_PROVIDER: Optional[CodexCLIProvider] = None
_CLAUDE_PROVIDER: Optional[ClaudeCLIProvider] = None
_RESOLVED_HTTP_PROVIDERS: dict[
    tuple[str, str, str, type], OpenAICompatProvider
] = {}


def _provider() -> OpenAICompatProvider:
    global _PROVIDER
    if _PROVIDER is None:
        _PROVIDER = OpenAICompatProvider()
    return _PROVIDER


def _codex_provider() -> CodexCLIProvider:
    global _CODEX_PROVIDER
    if _CODEX_PROVIDER is None:
        _CODEX_PROVIDER = CodexCLIProvider()
    return _CODEX_PROVIDER


def _claude_provider() -> ClaudeCLIProvider:
    global _CLAUDE_PROVIDER
    if _CLAUDE_PROVIDER is None:
        _CLAUDE_PROVIDER = ClaudeCLIProvider()
    return _CLAUDE_PROVIDER


_PROVIDER_KIND_FACTORIES = {
    "openai_compat": _provider,
    "codex_cli": _codex_provider,
    "claude_cli": _claude_provider,
}


def provider_for(name: str):
    """Resolve a registered provider without provider-specific control flow."""
    provider_name = str(name or "openai_compat").strip() or "openai_compat"
    try:
        factory = _PROVIDER_KIND_FACTORIES[config._provider_kind(provider_name)]
    except KeyError as exc:
        raise ValueError(
            f"unknown LLM provider kind for {provider_name!r}"
        ) from exc
    return factory()


def _provider_for_resolved_backend(
    backend: resolve.ResolvedBackend,
) -> OpenAICompatProvider | CodexCLIProvider | ClaudeCLIProvider:
    """Instantiate a provider from a resolved identity without endpoint bleed."""
    if config._provider_kind(backend.provider) != "openai_compat":
        return provider_for(backend.provider)

    # The default HTTP route retains its existing singleton and test seam. Alternate
    # OpenAI-compatible endpoints are keyed independently by their resolved identity,
    # so a verifier endpoint can never inherit the default endpoint's provider object.
    if backend.source != "verifier_endpoint":
        if backend.source == "degraded_default":
            return _provider()
        return provider_for(backend.provider)

    secret_ref = backend.api_key_ref.env_var if backend.api_key_ref else ""
    identity = (
        backend.provider,
        backend.base_url or "",
        secret_ref,
        OpenAICompatProvider,
    )
    provider = _RESOLVED_HTTP_PROVIDERS.get(identity)
    if provider is None:
        # Resolve the secret reference only at provider construction. Config-backed
        # verifier keys retain their legacy precedence over the environment.
        _verifier_base, api_key = _verifier_provider_config()
        provider = OpenAICompatProvider(
            api_key=api_key,
            base_url=backend.base_url,
        )
        _RESOLVED_HTTP_PROVIDERS[identity] = provider
    return provider


def _default_provider_config() -> tuple[str, str]:
    api_key = os.environ.get("PENROSE_LLM_API_KEY") or ""
    base_url = (os.environ.get("PENROSE_LLM_BASE_URL")
                or "https://api.artificialanalysis.ai/v1").rstrip("/")
    return base_url, api_key


def _verifier_provider_config() -> tuple[str, str]:
    base_url = (getattr(config, "VERIFIER_LLM_BASE_URL", "")
                or os.environ.get("PENROSE_LLM_VERIFIER_BASE_URL", "")).rstrip("/")
    api_key = (getattr(config, "VERIFIER_LLM_API_KEY", "")
               or os.environ.get("PENROSE_LLM_VERIFIER_API_KEY", ""))
    return base_url, api_key


def _fidelity_verifier_provider(
    verifier_backend: resolve.ResolvedBackend | str | None = None,
) -> tuple[
    OpenAICompatProvider | CodexCLIProvider | ClaudeCLIProvider,
    bool,
    str | None,
]:
    """Return provider, whether it is genuinely independent, and a cache namespace."""
    if isinstance(verifier_backend, resolve.ResolvedBackend):
        backend = verifier_backend
        independent = backend.identity().independent(
            resolve.default_generator_identity()
        )
        if backend.source == "role":
            independent = bool(
                config.REQUIRE_INDEPENDENT_VERIFIER and independent
            )
        cache_fields = backend.legacy_cache_fields()
        return (
            _provider_for_resolved_backend(backend),
            independent,
            cache_fields.get("verifier_provider"),
        )

    verifier_model = verifier_backend
    verifier_base, verifier_key = _verifier_provider_config()
    if not (verifier_base and verifier_key):
        independent = bool(
            config.REQUIRE_INDEPENDENT_VERIFIER
            and config.fidelity_endpoint_verifier_is_independent(
                verifier_base="",
                verifier_model=verifier_model or config.VERIFIER_LLM_MODEL,
                generator_base=_default_provider_config()[0],
                generator_model=config.DEFAULT_LLM_MODEL,
            )
        )
        return _provider(), independent, None
    default_base, _default_key = _default_provider_config()
    # Independence is a PROVIDER property, not a billing-key one: a different api_key at the SAME
    # base_url and the same default model is still the model judging its own work. Only a different
    # provider endpoint OR a different verifier model counts as genuinely independent.
    independent = config.fidelity_endpoint_verifier_is_independent(
        verifier_base=verifier_base,
        verifier_model=verifier_model or config.VERIFIER_LLM_MODEL,
        generator_base=default_base,
        generator_model=config.DEFAULT_LLM_MODEL,
    )
    namespace = hashlib.sha256(f"{verifier_base}\0{verifier_key}".encode()).hexdigest()[:12]
    return OpenAICompatProvider(api_key=verifier_key, base_url=verifier_base), independent, namespace


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    """Rough cost in USD; per-model pricing in config.LLM_PRICING."""
    p = config.LLM_PRICING.get(model, config.LLM_PRICING["__default__"])
    return (in_tok * p["in_per_m"] + out_tok * p["out_per_m"]) / 1e6


def call(role: str, messages: list[dict], *,
         max_tokens: Optional[int] = None, temperature: float = 0.2,
         json_mode: bool = False, use_cache: bool = True,
         timeout: Optional[int] = None, extra_body: Optional[dict] = None,
         backend: Optional[dict] = None) -> LLMResponse:
    """Run one LLM call for a named role.

    role: one of config.LLM_ROLES (claim_extractor, falsifiability_classifier,
    deep_reader, dreamer, synthesizer, qual_lens_*, module_spec_generator)

    max_tokens: optional cap. Defaults to the role's configured max_tokens.
    Cannot exceed the role cap — calling with a higher value is silently capped.

    extra_body: provider-specific extensions (e.g. Gemini 2.5 thinking_budget).
    """
    if role not in config.LLM_ROLES:
        raise KeyError(f"unknown LLM role {role!r}; defined roles: {list(config.LLM_ROLES)}")

    resolved_route = None
    resolved_backend = None
    if backend is not None:
        if not isinstance(backend, dict):
            raise TypeError("LLM backend override must be a dictionary")
        role_cfg = dict(backend)
        role_cfg = {
            **(getattr(config, "LLM_ROLE_LIMITS", {}).get(role, {})),
            **role_cfg,
        }
        model = role_cfg["model"]
        if timeout is None:
            timeout = int(
                config.LLM_TIMEOUTS.get(
                    role, config.LLM_TIMEOUTS.get("default", 90)
                )
            )
        role_cap = role_cfg.get("max_tokens", 2000)
        if max_tokens is None:
            max_tokens = role_cap
        else:
            max_tokens = min(max_tokens, role_cap)
        provider_name = str(role_cfg.get("provider") or "openai_compat")
        provider_contract = config._provider_contract(provider_name)
        billing_mode = str(
            role_cfg.get("billing_mode") or provider_contract["billing_mode"]
        )
        capabilities = dict(
            role_cfg.get("capabilities") or provider_contract["capabilities"]
        )
        sampling_params_honored = bool(
            capabilities.get("honors_sampling_params", True)
        )
        reasoning_effort = str(role_cfg.get("reasoning_effort") or "")
        max_cost_per_call = role_cfg.get("max_cost_per_call", 1.0)
        provider = provider_for(provider_name)
        independent_verifier = False
        verifier_cache_namespace = None
        verifier_provider_configured = False
        if role == "fidelity_refuter":
            provider, independent_verifier, verifier_cache_namespace = (
                _fidelity_verifier_provider(model)
            )
            verifier_provider_configured = verifier_cache_namespace is not None
        cache_extra = (
            {"verifier_provider": verifier_cache_namespace}
            if verifier_provider_configured
            else {}
        )
        cache_extra["provider"] = provider_name
        cache_extra["reasoning_effort"] = reasoning_effort
    else:
        resolved_route = resolve.resolve_chain(role)
        if not resolved_route.backends:
            raise RuntimeError(f"LLM role {role!r} has no configured backend")
        resolved_backend = resolved_route.backends[0]
        model = resolved_backend.model
        if timeout is None:
            timeout = resolved_backend.limits.timeout_seconds
        role_cap = resolved_backend.limits.max_tokens
        if max_tokens is None:
            max_tokens = role_cap
        else:
            max_tokens = min(max_tokens, role_cap)
        provider_name = resolved_backend.provider
        billing_mode = resolved_backend.billing_mode
        sampling_params_honored = (
            resolved_backend.capabilities.honors_sampling_params
        )
        reasoning_effort = resolved_backend.reasoning_effort
        max_cost_per_call = resolved_backend.limits.max_cost_per_call
        independent_verifier = False
        verifier_provider_configured = False
        if role == "fidelity_refuter":
            provider, independent_verifier, verifier_cache_namespace = (
                _fidelity_verifier_provider(resolved_backend)
            )
            verifier_provider_configured = verifier_cache_namespace is not None
        else:
            provider = _provider_for_resolved_backend(resolved_backend)
        cache_extra = resolved_backend.legacy_cache_fields()

    key = _cache_key(model, messages, max_tokens=max_tokens, temperature=temperature,
                     json_mode=json_mode, **cache_extra)
    if use_cache:
        cached = _cache_get(key)
        if cached:
            if role == "fidelity_refuter":
                cached["independent_verifier"] = bool(independent_verifier)
            return LLMResponse(**cached)

    t0 = time.time()
    verifier_fallback = False
    request_extra_body = dict(extra_body or {})
    # glm-5.2 and similar thinking models otherwise spend the content budget on hidden
    # reasoning, so thinking is OFF by default. A role may opt back in by declaring a
    # `reasoning_effort` ("high"/"max" for glm-5.2) — used e.g. by module_implementer,
    # where reasoning materially helps and is recorded in the proposal's telemetry.
    # Providers that ignore these extensions harmlessly no-op.
    if reasoning_effort:
        request_extra_body.setdefault("thinking", {"type": "enabled"})
        request_extra_body.setdefault("reasoning_effort", reasoning_effort)
    else:
        request_extra_body.setdefault("thinking", {"type": "disabled"})

    def _complete_with_default_provider():
        # The default provider only serves DEFAULT_LLM_MODEL. A fidelity_refuter call
        # carries the VERIFIER's model (a different endpoint's model); sending that model
        # name to the default endpoint yields a provider "unknown model" rejection. When we
        # fall back to the default provider we must therefore use its own model, never the
        # verifier's. (Model<->endpoint must stay coupled; see the provider-adapter design.)
        fallback_backend = (
            resolved_route.degraded_fallback
            if resolved_route is not None
            else None
        )
        fallback_model = (
            fallback_backend.model
            if fallback_backend is not None
            else config.DEFAULT_LLM_MODEL if role == "fidelity_refuter" else model
        )
        fallback_provider = (
            _provider_for_resolved_backend(fallback_backend)
            if fallback_backend is not None
            else _provider()
        )
        try:
            return fallback_provider.complete(
                fallback_model, messages,
                max_tokens=max_tokens,
                temperature=temperature,
                response_format={"type": "json_object"} if json_mode else None,
                timeout=timeout,
                extra_body=request_extra_body,
            )
        except FutureCancelledError:
            raise
        except Exception as fallback_exc:  # noqa: BLE001
            if _is_rate_limit_error_text(str(fallback_exc)):
                _report_rate_limit()
            raise

    try:
        payload = provider.complete(
            model, messages,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format={"type": "json_object"} if json_mode else None,
            timeout=timeout,
            extra_body=request_extra_body,
        )
    except FutureCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - verifier provider must degrade to the default path
        if _is_rate_limit_error_text(str(exc)):
            _report_rate_limit()
        if role != "fidelity_refuter" or not verifier_provider_configured:
            raise
        verifier_fallback = True
        independent_verifier = False
        payload = _complete_with_default_provider()
    if (
        role == "fidelity_refuter"
        and verifier_provider_configured
        and not verifier_fallback
        and not str(payload.get("text") or "").strip()
    ):
        verifier_fallback = True
        independent_verifier = False
        payload = _complete_with_default_provider()
    elapsed = time.time() - t0
    verifier_degraded = bool(verifier_provider_configured and verifier_fallback)
    estimated_cost = _estimate_cost(
        payload["model"], payload["in_tokens"], payload["out_tokens"]
    )
    cost = estimated_cost if billing_mode == "metered" else 0.0

    # per-run cap
    if billing_mode == "metered" and cost > max_cost_per_call:
        cap_for_message = (
            max_cost_per_call
            if resolved_backend is not None
            else role_cfg["max_cost_per_call"]
        )
        raise RuntimeError(
            f"role {role} call cost ${cost:.4f} exceeds per-call cap "
            f"${cap_for_message:.4f}"
        )

    _BUDGET.charge(cost)

    resp = LLMResponse(
        text=payload["text"], model=payload["model"],
        in_tokens=payload["in_tokens"], out_tokens=payload["out_tokens"],
        cost_usd=cost, elapsed_s=round(elapsed, 3), cached=False,
        finish_reason=payload.get("finish_reason"),
        independent_verifier=bool(independent_verifier),
        verifier_degraded=verifier_degraded,
        sampling_params_honored=sampling_params_honored,
    )
    if use_cache and not verifier_fallback and (resp.text or "").strip():   # never cache an empty reply (would poison retries)
        cached_payload = {"text": resp.text, "model": resp.model,
                          "in_tokens": resp.in_tokens, "out_tokens": resp.out_tokens,
                          "cost_usd": resp.cost_usd, "elapsed_s": resp.elapsed_s,
                          "cached": False, "independent_verifier": resp.independent_verifier,
                          "verifier_degraded": False}
        if not resp.sampling_params_honored:
            cached_payload["sampling_params_honored"] = False
        _cache_put(key, cached_payload)
    _report_success()
    return resp


def _strip_json_fences(text: str) -> str:
    txt = (text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z0-9_+\-]*\s*", "", txt, count=1).strip()
        txt = re.sub(r"\s*```$", "", txt, count=1).strip()
    return txt


def _outermost_json_object(text: str) -> str | None:
    """Extract the first complete outermost JSON object/array from noisy model text."""
    s = _strip_json_fences(text)
    start = -1
    opener = ""
    for i, ch in enumerate(s):
        if ch in "{[":
            start, opener = i, ch
            break
    if start < 0:
        return None
    closer = "}" if opener == "{" else "]"
    stack = []
    in_str = False
    escaped = False
    for i, ch in enumerate(s[start:], start):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                return None
            expected = "}" if stack[-1] == "{" else "]"
            if ch != expected:
                return None
            stack.pop()
            if not stack:
                return s[start:i + 1]
    if closer and stack:
        return s[start:]
    return None


def _lenient_json(text: str):
    txt = _strip_json_fences(text)
    if not txt:
        return None
    for candidate in (txt, _outermost_json_object(txt)):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            repaired = _repair_truncated_json(candidate)
            if repaired:
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError:
                    pass
    return None


def _parse_or_repair(text: str):
    """Return a parsed dict from JSON text, attempting a truncation repair, else None."""
    return _lenient_json(text)


def call_json(role: str, messages: list[dict], *, _max_attempts: int = 3,
              **kw) -> tuple[dict, LLMResponse]:
    """Convenience: role call with json_mode=True, parsed response.

    glm-5.2 is a thinking model and intermittently returns an EMPTY or truncated body
    (reasoning tokens crowd out the content). So we retry: attempt 0 may read cache;
    every retry forces a fresh call (use_cache=False) so a transient empty/bad reply
    can't be re-served. Empty replies are never cached (see call()). Repairs truncated
    JSON when possible. Raises RuntimeError only after all attempts fail."""
    kw.setdefault("max_tokens", None)
    kw.pop("use_cache", None)
    last_text, last_finish, last_err = "", None, None
    for attempt in range(max(1, _max_attempts)):
        try:
            r = call(role, messages, json_mode=True, use_cache=(attempt == 0), **kw)
        except TransientProviderFailure as e:
            # Transient network / read-timeout (e.g. a slow z.ai extraction call). A single
            # hiccup must NOT kill the whole paper -> retry with a fresh (uncached) call and
            # linear backoff; only raise if EVERY attempt fails. (P2-timeout hardening)
            last_err = e
            if attempt < _max_attempts - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except RuntimeError as e:
            # Permanent provider/auth/request failures are not retryable.
            raise
        parsed = _parse_or_repair(r.text)
        if parsed is not None:
            return parsed, r
        last_text, last_finish = (r.text or "").strip(), r.finish_reason
    hint = (" (finish_reason=length -> raise the role's max_tokens; reasoning tokens "
            "crowded out the JSON content)" if last_finish == "length" else "")
    raise RuntimeError(
        f"role {role} returned un-parseable/empty JSON after {_max_attempts} attempts "
        f"(last body {len(last_text)} chars, finish_reason={last_finish}){hint}: {last_text[:300]}"
    )


def _cache_evict(key: str) -> None:
    p = config.LLM_CACHE_DIR / f"{key}.json"
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


def _repair_truncated_json(text: str) -> Optional[str]:
    """Best-effort repair of LLM JSON truncated at max_tokens.

    Strategy: scan the text left-to-right tracking bracket depth while respecting
    string literals (so a literal "}," inside a string value can't fool us — the
    A-034 bug in the old rfind("},") approach). We remember the position of the
    last point where a complete top-level container item closed at depth 1 (i.e.
    a fully-formed element of the outer array/object). We cut there and then close
    the remaining open containers in correct nesting order.

    Works for the common case "returned 3 claims instead of 5 because token cap
    hit". Returns None if it can't produce something plausibly closeable.
    """
    s = text.strip()
    if not s:
        return None

    stack: list[str] = []          # open container chars, in nesting order
    saw_container = False          # did we ever open a {/[ ?
    in_str = False
    escaped = False
    # index (exclusive) just after the last container element that closed cleanly
    # at the top item level, plus the stack snapshot to close from there.
    cut_at = -1
    cut_stack: list[str] = []

    for i, ch in enumerate(s):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
            saw_container = True
        elif ch in "}]":
            if not stack:
                # unbalanced close outside any container; nothing sane to do
                break
            stack.pop()
            # A container just closed cleanly. If at least one container is still
            # open, we just completed a nested element (e.g. one claim object in
            # the "claims" array) — a safe point to cut and close the rest.
            if stack:
                cut_at = i + 1
                cut_stack = list(stack)
        elif ch == "," and stack and not in_str:
            # separator after a complete value inside an open container — also a
            # safe cut point (drops the trailing incomplete value after it).
            cut_at = i  # exclude the comma
            cut_stack = list(stack)

    if not saw_container:
        # no JSON container at all — nothing repairable
        return None

    # If the whole thing is already balanced (all containers closed), no repair
    # needed; hand it back for the caller to json.loads.
    if not stack and not in_str:
        return s

    if cut_at <= 0:
        # never saw a complete top-level element; can't repair safely.
        # Last resort: if we're mid-string or shallow, just close current stack.
        if in_str or not stack:
            return None
        repair = s
        for ch in reversed(stack):
            repair += "}" if ch == "{" else "]"
        # validate-ability is checked by the caller (json.loads); return best effort
        return repair

    truncated = s[:cut_at]
    repair = truncated
    for ch in reversed(cut_stack):
        repair += "}" if ch == "{" else "]"
    return repair


# --- embeddings (for P5 dedup) ---------------------------------------------- #

_EMBED_ENDPOINT = os.environ.get("PENROSE_EMBED_BASE_URL",
                                 "http://localhost:8088/v1")  # optional legacy accelerator
_EMBED_MODEL = os.environ.get("PENROSE_EMBED_MODEL", "bge-small-en-v1.5")
_LOCAL_EMBED_MODEL = os.environ.get("PENROSE_LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
_EMBED_AVAILABLE_CACHE: Optional[bool] = None
_LOCAL_EMBEDDER: Any | None = None
_LOCAL_EMBEDDER_FAILED = False


def _local_embedder() -> Any | None:
    """Return the optional in-process FastEmbed model, or None if unavailable."""
    global _LOCAL_EMBEDDER, _LOCAL_EMBEDDER_FAILED
    if _LOCAL_EMBEDDER is not None:
        return _LOCAL_EMBEDDER
    if _LOCAL_EMBEDDER_FAILED:
        return None
    try:
        from fastembed import TextEmbedding  # type: ignore

        cache_dir = config.ROOT / ".embed_cache" / "fastembed"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("FASTEMBED_CACHE_PATH", str(cache_dir))
        try:
            _LOCAL_EMBEDDER = TextEmbedding(model_name=_LOCAL_EMBED_MODEL, cache_dir=str(cache_dir))
        except TypeError:
            # Older fastembed versions use FASTEMBED_CACHE_PATH but do not accept cache_dir.
            _LOCAL_EMBEDDER = TextEmbedding(model_name=_LOCAL_EMBED_MODEL)
        return _LOCAL_EMBEDDER
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        _LOCAL_EMBEDDER_FAILED = True
        return None


def embed_local_available() -> bool:
    """True when the optional in-process FastEmbed path can be constructed."""
    return _local_embedder() is not None


def embed_local(text: str) -> Optional[list[float]]:
    """Embed a single string in-process with optional fastembed; never uses network services."""
    if not text:
        return None
    key = _cache_key("embed-local", [{"text": text}], model=_LOCAL_EMBED_MODEL)
    cached = _cache_get(key)
    if cached and "vector" in cached:
        return cached["vector"]
    model = _local_embedder()
    if model is None:
        return None
    try:
        vecs = list(model.embed([text]))
        if not vecs:
            return None
        vec = [float(x) for x in vecs[0]]
        _cache_put(key, {"vector": vec, "model": _LOCAL_EMBED_MODEL, "backend": "fastembed"})
        return vec
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _server_embed_available() -> bool:
    """Probe the optional legacy embeddings endpoint once per session."""
    global _EMBED_AVAILABLE_CACHE
    if _EMBED_AVAILABLE_CACHE is not None:
        return _EMBED_AVAILABLE_CACHE
    try:
        url = f"{_EMBED_ENDPOINT.rstrip('/')}/models"
        req = urllib.request.Request(url, headers={"User-Agent": "penrose/0.2"})
        with urllib.request.urlopen(req, timeout=3) as r:
            _EMBED_AVAILABLE_CACHE = (r.status == 200)
    except (OSError, TimeoutError, urllib.error.URLError):
        _EMBED_AVAILABLE_CACHE = False
    return _EMBED_AVAILABLE_CACHE


def embed_available() -> bool:
    """Return whether the legacy embeddings endpoint is live."""
    return _server_embed_available()


def embed(text: str) -> Optional[list[float]]:
    """Embed a single string with the optional legacy server.

    Returns None if the server backend is unavailable so callers can fall back safely.
    Embeddings are cached with the same content-hash scheme as LLM calls.
    """
    if not text:
        return None
    key = _cache_key("embed", [{"text": text}])
    cached = _cache_get(key)
    if cached and "vector" in cached:
        return cached["vector"]
    if not _server_embed_available():
        return None
    try:
        body = json.dumps({"model": _EMBED_MODEL, "input": text}).encode()
        req = urllib.request.Request(
            f"{_EMBED_ENDPOINT.rstrip('/')}/embeddings",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer local",
                     "User-Agent": "penrose/0.2"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode())
        vec = data["data"][0]["embedding"]
        _cache_put(key, {"vector": vec, "model": _EMBED_MODEL})
        return vec
    except (json.JSONDecodeError, KeyError, OSError, TimeoutError, TypeError,
            urllib.error.URLError, ValueError):
        return None


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0
