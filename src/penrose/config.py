"""Central paths + tunable constants for penrose v1.

Fee-curve constants live here with provenance + effective date. The harness
is reused for its instrument-agnostic statistics (DSR / PSR /
Sharpe / capacity); penrose's P7 supplies the strategy P&L because the paper's
instrument is volatility, not a crypto perp.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[2]            # repository root (src/penrose/config.py -> ../..)


def _load_dotenv() -> None:
    """Auto-load ROOT/.env so a fresh clone 'just works' after pasting a key —
    no manual `source` needed. Existing env vars win (never clobber a real export).
    Tiny KEY=VALUE parser; no python-dotenv dependency.

    PENROSE_SKIP_DOTENV disables this entirely so tests (and CI) are HERMETIC — they
    must not silently inherit the operator's local .env (that is the env-isolation loose
    end behind the fidelity/settings default-model test failures)."""
    if os.environ.get("PENROSE_SKIP_DOTENV"):
        return
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()
# PEN-17: generative layer master switch. OFF by default until the M1 verdict recalibration
# lands and the decision corpus is re-scored. Enable explicitly: PENROSE_GENERATIVE_LAYER=1
GENERATIVE_LAYER_ENABLED = os.environ.get("PENROSE_GENERATIVE_LAYER", "0").lower() in (
    "1", "true", "yes")
# Fixed, deterministic retry budget for the candidate generator only.  The layer remains
# opt-in; a transient generation failure exhausts this budget and fails the run cleanly.
GENERATION_LLM_MAX_ATTEMPTS = 3
# P2 claim extraction processes a complete source in deterministic tiles.  This is
# deliberately a loud, fail-closed cost bound: sources beyond it must be split or
# explicitly approved for a higher cap, never silently truncated.
MAX_TILES = int(os.environ.get("PENROSE_P2_MAX_TILES", "64"))
BRAIN_HOME = ROOT / ".brain"
BRAINSTORE_DB = ROOT / ".brainstore" / "atoms.db"
ARCHIVES = ROOT / "archives"
DREAM_ARCHIVES = ARCHIVES / "dreams"
CANDIDATE_POOL = ARCHIVES / "candidate_pool"
INBOX = ROOT / "inbox"
REPORTS = ROOT / "reports"
AUDIT = REPORTS / "audit"
RECEIPTS = REPORTS / "receipts"
REPRODUCTION_INPUTS = ROOT / ".reproduction_inputs"
MODULES = ROOT / "modules"
# Provenance shelf: machine-generated (auto-implemented, UNTRUSTED) modules live HERE, separate
# from operator-curated trusted modules at MODULES/. The leading underscore makes
# _register_known_modules skip the whole shelf (it never cross-routes auto modules anyway), so
# operator-curated and machine-generated corpora can't be confused. (ROADMAP: partition by provenance.)
AUTO_MODULES = MODULES / "_auto"
DATA_CACHE = ROOT / ".data_cache"
HOLDOUT_DIR = ROOT / ".holdout"
LLM_CACHE_DIR = ROOT / ".llm_cache"
DECISIONS_LOG = ROOT / "decisions.jsonl"               # decisions log (atoms also go to brain)
PRINCIPLES_LOG = ROOT / "principles.jsonl"
PRINCIPLES_PROPOSED = REPORTS / "principles_proposed.jsonl"  # propose-only; human P9 promotion required
PROPOSALS_LOG = PRINCIPLES_PROPOSED                    # backward-compatible alias for the proposal surface
REVIEW_QUEUE = ROOT / "review_queue.jsonl"             # P9 Action Required queue
DATA_REQUESTS = ROOT / "data_requests.jsonl"          # backlog: data a claim needs but the catalog lacks
PROCESSED_PAPERS = ROOT / "processed_papers.json"     # filenames already run, so the loop advances through inbox/
DREAM_RUNS = ROOT / "dream_runs.jsonl"                # registered generator searches + lifecycle summaries
RUNS_LOG = ROOT / "runs.jsonl"                        # append-only per-run pipeline log (skip/complete/error/finalize)
CORPUS_EPOCH_MANIFEST = ROOT / "corpus_epoch.json"    # active learning-corpus epoch pointer
# Activation refuses a reset whose projected structured replay coverage is below this floor
# unless the operator explicitly acknowledges an intentional fresh start.
CORPUS_EPOCH_MIN_REPLAY_COVERAGE = float(
    os.environ.get("PENROSE_CORPUS_EPOCH_MIN_REPLAY_COVERAGE", "0.5")
)
FAILED_PAPERS = ROOT / "failed_papers.jsonl"          # append-only log of papers that failed ingestion
PROGRESS_JSON = ROOT / "dashboard" / "progress.json"  # live per-stage progress for the dashboard activity panel
ANALYSIS_INDEX = ROOT / "reports" / "analysis_index.jsonl"  # backtested outcomes + chart paths for the Reports page
TRACES = ROOT / "reports" / "traces.jsonl"                  # structured per-claim observability trace
FIDELITY_REJECTIONS = ROOT / "reports" / "fidelity_rejections.jsonl"
CONSTRAINT_LEDGER = REPORTS / "constraint_ledger.jsonl"  # non-evidential cost-feasibility history
CONCEPTS = REPORTS / "concepts.jsonl"
CORPUS_GRAPH = REPORTS / "corpus_graph.jsonl"
CORPUS_JSON = ROOT / "dashboard" / "corpus.json"
SOURCE_TITLE_OVERLAY = ROOT / "dashboard" / "source_titles.json"  # presentation-only title backfill
CONNECTIONS_SNAPSHOTS = ROOT / "dashboard" / "connections_snapshots"
GROUNDING_EXPOSURE_EVENTS = ARCHIVES / "grounding_exposures"
GROUNDING_TELEMETRY = ROOT / "dashboard" / "grounding_telemetry.json"
SYNTHESIS_ARCHIVES = ARCHIVES / "syntheses"
ADAPTIVE_HOLDOUT_LEDGERS = SYNTHESIS_ARCHIVES / "adaptive_holdout"
# Per-vintage adaptive-holdout HMAC keys live outside both the reserve and its
# scientific budget ledger.  This local credential store is gitignored and is
# deliberately excluded from protected-state manifests; shareable evidence
# must never contain even a hash of a live key.
ADAPTIVE_HOLDOUT_SECRETS = ROOT / ".adaptive_holdout_secrets"
SYNTHESIS_RUNS = ROOT / "synthesis_runs.jsonl"
LIVE_JSON = ROOT / "dashboard" / "live.json"           # what the read-only dash server injects


def ensure_output_dirs() -> None:
    """Create first-run output directories. Safe to call repeatedly."""
    for path in (
        REPORTS,
        REPORTS / "charts",
        AUDIT,
        RECEIPTS,
        LIVE_JSON.parent,
        LLM_CACHE_DIR,
        HOLDOUT_DIR,
        HOLDOUT_DIR / "locks",
        ARCHIVES,
    ):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # The source archive is additive observability.  A read-only or
            # malformed archive root must not prevent the actual pipeline from
            # processing a submission; its own helper will report the gap.
            if path == ARCHIVES:
                print(f"[penrose] source archive unavailable; continuing: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            raise

# --- LLM provider config --------------------------------------------------- #
# All roles default to GLM 5x. Swap by editing PENROSE_LLM_* env vars or
# per-role overrides below. Single OpenAI-compatible adapter serves every
# provider via PENROSE_LLM_BASE_URL (Artificial Analysis, OpenAI, z.ai compat,
# Ollama, LiteLLM proxy, etc.).
DEFAULT_LLM_MODEL = os.environ.get("PENROSE_LLM_DEFAULT_MODEL", "glm-5.2")
VERIFIER_LLM_MODEL = os.environ.get("PENROSE_LLM_VERIFIER_MODEL", DEFAULT_LLM_MODEL)
REQUIRE_INDEPENDENT_VERIFIER = os.environ.get(
    "PENROSE_REQUIRE_INDEPENDENT_VERIFIER", "0"
).lower() in ("1", "true", "yes", "on")
WAIVE_VERIFIER_INDEPENDENCE = os.environ.get(
    "PENROSE_WAIVE_VERIFIER_INDEPENDENCE", "0"
).lower() in ("1", "true", "yes", "on")

_PROVIDER_REGISTRY: dict[str, dict] = {}


def register_provider(
    name: str,
    *,
    kind: str,
    capabilities: dict,
    billing_mode: str,
) -> None:
    """Register one provider's adapter kind, capabilities, and billing contract."""
    provider_name = str(name).strip()
    _PROVIDER_REGISTRY[provider_name] = {
        "kind": str(kind).strip(),
        "capabilities": dict(capabilities),
        "billing_mode": str(billing_mode),
    }


register_provider(
    "openai_compat",
    kind="openai_compat",
    capabilities={"json": True, "honors_sampling_params": True},
    billing_mode="metered",
)
register_provider(
    "codex",
    kind="codex_cli",
    capabilities={"json": False, "honors_sampling_params": False},
    billing_mode="subscription",
)
register_provider(
    "claude_cli",
    kind="claude_cli",
    capabilities={"json": True, "honors_sampling_params": False},
    billing_mode="subscription",
)


def _provider_record(provider: str) -> dict:
    """Return a registered provider record, preserving the legacy HTTP default."""
    return _PROVIDER_REGISTRY.get(
        str(provider),
        _PROVIDER_REGISTRY["openai_compat"],
    )


def _provider_kind(provider: str) -> str:
    """Return the registered adapter kind, rejecting names dispatch cannot resolve."""
    provider_name = str(provider)
    try:
        return str(_PROVIDER_REGISTRY[provider_name]["kind"])
    except KeyError as exc:
        raise ValueError(f"unknown LLM provider {provider_name!r}") from exc


def _provider_contract(provider: str) -> dict:
    """Return built-in billing/capability defaults for directly configured backends."""
    record = _provider_record(provider)
    return {
        "billing_mode": record["billing_mode"],
        "capabilities": dict(record["capabilities"]),
    }


def require_json_capable(provider) -> bool:
    """Return whether a provider or resolved/configured backend supports JSON."""
    capabilities = getattr(provider, "capabilities", None)
    if capabilities is not None:
        json_object = getattr(capabilities, "json_object", None)
        if json_object is not None:
            return bool(json_object)
        if isinstance(capabilities, dict) and capabilities:
            return bool(capabilities.get("json", False))

    if isinstance(provider, dict):
        configured_capabilities = provider.get("capabilities")
        if configured_capabilities:
            return bool(configured_capabilities.get("json", False))
        provider = provider.get("provider") or "openai_compat"
    return bool(
        _provider_contract(str(provider))["capabilities"].get("json", False)
    )


LLM_PROFILES = {
    "default": {
        "provider": "openai_compat",
        "model": DEFAULT_LLM_MODEL,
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

_PROTECTED_LLM_PROFILE_ROLES = {"fidelity_refuter", "module_implementer"}


def profile_backend(name: str) -> dict:
    """Return an isolated copy of a named LLM backend profile."""
    profile_name = str(name).strip()
    try:
        profile = LLM_PROFILES[profile_name]
    except KeyError as exc:
        valid = ", ".join(sorted(LLM_PROFILES))
        raise ValueError(
            f"unknown LLM profile {profile_name!r}; valid profiles: {valid}"
        ) from exc
    copied = dict(profile)
    copied["capabilities"] = dict(profile.get("capabilities") or {})
    return copied


# Sentinel for a verifier endpoint we cannot parse. It is deliberately NOT a real endpoint
# string; `fidelity_endpoint_verifier_is_independent` treats it as NON-independent (fail
# closed) — we must never certify independence for a target we can't identify.
_ENDPOINT_UNPARSEABLE = "\0unparseable-endpoint"

# Dash/hyphen confusables that NFKC does NOT fold to ASCII "-" (they are distinct code points,
# not compatibility variants): U+2010..U+2015 dashes, U+2043 hyphen bullet, U+2212 minus,
# U+FE58/FE63 small/wide hyphens, U+FF0D fullwidth hyphen-minus. Folded so a model name spelled
# with a look-alike dash cannot read as a different model.
_DASH_CONFUSABLES = {ord(c): "-" for c in
                     "‐‑‒–—―⁃−﹘﹣－"}


def _canonical_endpoint(url: str) -> str:
    """Return the HOST IDENTITY of an HTTP(S) endpoint (normalized hostname only).

    Independence is decided by comparing two endpoints' canonical forms. We deliberately
    reduce the identity to the HOST alone. The PATH, PORT, and SCHEME are all provider-internal
    and an operator can respell any of them while reaching the same provider:
      - PATH: dot-segments `/v2/../v1`, percent-encoding `%76%31`, duplicate slashes `//v1`;
      - PORT: `:443`/`:8443`, zero-padded `:0443`;
      - SCHEME: `http://` vs `https://` to the same host.
    Four prior audit rounds each found a new spelling-spoof in path/port/scheme. A verifier on
    the SAME host as the generator is the SAME provider and is NOT independent; genuine
    independence comes from a different HOST here OR a different model (see `_canonical_model`).
    We still normalize host case, trailing DNS dot, IPv6 literal form, and IDN/unicode host
    spellings; a scheme-less/protocol-relative URL is assumed https; an unparseable URL (or a
    malformed port that raises) returns the fail-closed sentinel.

    Accepted limitation: two genuinely different vendors behind the SAME host on different
    ports serving the SAME model name read as non-independent — distinguish them with a
    different model name.
    """
    value = str(url or "").strip()
    if not value:
        return ""
    if "://" not in value:
        value = "https://" + value.lstrip("/")
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower().rstrip(".")
        parsed.port  # noqa: B018 - a malformed port raises ValueError -> fail-closed sentinel
    except ValueError:
        return _ENDPOINT_UNPARSEABLE
    if not scheme or not hostname:
        return _ENDPOINT_UNPARSEABLE
    if ":" in hostname:
        # Normalize IPv6 literal forms (0:0:0:0:0:0:0:1 == ::1) so spelling can't spoof.
        try:
            import ipaddress
            return f"[{ipaddress.ip_address(hostname).compressed}]"
        except ValueError:
            return f"[{hostname}]"
    # Normalize IDN / unicode host spellings to punycode so equivalent hosts match.
    try:
        return hostname.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return hostname


def _canonical_model(model: str) -> str:
    """Return the comparison identity of a model name.

    NFKC-normalizes, strips control/format characters (NUL, zero-width space, ZWNJ, BOM),
    folds the dash/hyphen confusable family to ASCII "-", and folds fullwidth compatibility
    forms — so the SAME model spelled with invisible characters or confusable dashes cannot
    read as a DIFFERENT model and manufacture independence via the model clause.

    Residual (documented, not closed): arbitrary letter homoglyphs (e.g. Cyrillic/Greek
    look-alikes) are NOT folded — that is an open-ended confusables class, and such a spelling
    is rejected by the provider's own model lookup (unknown model -> the call fails -> not
    verified), so it is not an end-to-end self-certification path.
    """
    import unicodedata
    normalized = unicodedata.normalize("NFKC", str(model or ""))
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch)[0] != "C")
    return stripped.translate(_DASH_CONFUSABLES).strip().lower()


def fidelity_endpoint_verifier_is_independent(
    *, verifier_base: str, verifier_model: str,
    generator_base: str, generator_model: str,
) -> bool:
    """Determine independence for the optional OpenAI-compatible verifier route."""
    from .llm.resolve import backend_identities_are_independent

    return backend_identities_are_independent(
        verifier_provider="openai_compat",
        verifier_model=verifier_model,
        verifier_base=verifier_base,
        generator_provider="openai_compat",
        generator_model=generator_model,
        generator_base=generator_base,
    )


def fidelity_profile_verifier_is_independent(profile_name: str) -> bool:
    """Determine independence for a named fidelity-refuter backend profile."""
    from .llm.resolve import backend_identities_are_independent

    verifier = profile_backend(profile_name)
    generator = profile_backend("default")
    default_base = (
        os.environ.get("PENROSE_LLM_BASE_URL")
        or "https://api.artificialanalysis.ai/v1"
    )
    return backend_identities_are_independent(
        verifier_provider=str(verifier.get("provider") or "openai_compat"),
        verifier_model=str(verifier.get("model") or ""),
        verifier_base=default_base,
        generator_provider=str(generator.get("provider") or "openai_compat"),
        generator_model=str(generator.get("model") or ""),
        generator_base=default_base,
    )


def resolve_role_profile(role: str) -> str | None:
    """Resolve an optional named profile for ``role`` with protected-role precedence."""
    role_name = str(role)
    role_env = f"PENROSE_LLM_ROLE_{role_name.upper()}_PROFILE"
    if role_env in os.environ:
        profile_name = os.environ[role_env].strip()
        profile_backend(profile_name)
        return profile_name
    if role_name not in _PROTECTED_LLM_PROFILE_ROLES and "PENROSE_LLM_PROFILE" in os.environ:
        profile_name = os.environ["PENROSE_LLM_PROFILE"].strip()
        profile_backend(profile_name)
        return profile_name
    return None

# Generated code is trusted only after the sandbox/gate stack accepts it. The shipped writer
# default is an escalation chain: a GLM-class bulk response is accepted only when it passes every
# implementation gate, otherwise the next stronger backend is tried. Each provider degrades
# independently when unavailable, and an exhausted chain still routes to needs_implementer.
# PENROSE_MODULE_IMPLEMENTER overrides the entire chain. A one-release compatibility seam keeps
# the former PROVIDER/MODEL/EFFORT variables working when that chain variable is absent.
MODULE_IMPLEMENTER_CHAIN_LIMIT = 3
MODULE_IMPLEMENTER_DEFAULT_MAX_ATTEMPTS = 3


def _effective_reasoning_effort(provider: str, effort: str) -> str:
    """Record the reasoning effort a backend will ACTUALLY run at, for honest lineage.

    The OpenAI-compatible adapter honours an empty effort as disabled reasoning. The codex
    provider has no disabled mode: `CodexCLIProvider.complete` falls back to "high" when no
    effort is supplied. Freezing "" (later rendered as "disabled") for a codex backend would
    make the frozen attempt lineage claim disabled reasoning while codex ran at high — a
    replay/determinism lie. Normalise codex's empty effort to its real default here so the
    persisted record matches the call.
    """
    if provider == "codex" and not effort:
        return "high"
    return effort


def parse_module_implementer(value: str | None) -> list[dict]:
    """Parse the ordered implementer env surface into normalized backend specs.

    Accepted entries are ``model``, ``provider:model``, or ``provider:model:effort``.  Empty
    provider/effort fields select the provider-neutral HTTP adapter and disabled reasoning,
    respectively.  The model is always required.  Chains are deterministically capped at three.
    """
    raw = str(value or "").strip()
    if not raw:
        return []
    backends: list[dict] = []
    for raw_entry in raw.split(","):
        if len(backends) >= MODULE_IMPLEMENTER_CHAIN_LIMIT:
            break
        entry = raw_entry.strip()
        if not entry:
            continue
        fields = [field.strip() for field in entry.split(":")]
        if len(fields) == 1:
            provider, model, effort = "openai_compat", fields[0], ""
        elif len(fields) == 2:
            provider, model = fields
            effort = ""
        elif len(fields) == 3:
            provider, model, effort = fields
        else:
            raise ValueError(
                "PENROSE_MODULE_IMPLEMENTER entries must be model, provider:model, "
                "or provider:model:effort"
            )
        if not model:
            raise ValueError("PENROSE_MODULE_IMPLEMENTER requires a model in every entry")
        provider = provider or "openai_compat"
        backends.append({
            "provider": provider,
            "model": model,
            "reasoning_effort": _effective_reasoning_effort(provider, effort),
            "max_attempts": MODULE_IMPLEMENTER_DEFAULT_MAX_ATTEMPTS,
        })
    return backends


def normalize_module_implementer_backends(value) -> list[dict]:
    """Normalize current list form plus the legacy single-dict role form."""
    if isinstance(value, dict):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    elif value is None:
        values = []
    else:
        raise TypeError("module_implementer role must be a backend dict or ordered list")
    normalized: list[dict] = []
    for item in values:
        if len(normalized) >= MODULE_IMPLEMENTER_CHAIN_LIMIT:
            break
        if not isinstance(item, dict):
            raise TypeError("module_implementer backend entries must be dictionaries")
        model = str(item.get("model") or "").strip()
        if not model:
            continue
        try:
            attempts = int(item.get("max_attempts", MODULE_IMPLEMENTER_DEFAULT_MAX_ATTEMPTS))
        except (TypeError, ValueError):
            attempts = MODULE_IMPLEMENTER_DEFAULT_MAX_ATTEMPTS
        provider = str(item.get("provider") or "openai_compat").strip()
        normalized.append({
            "provider": provider,
            "model": model,
            "reasoning_effort": _effective_reasoning_effort(
                provider, str(item.get("reasoning_effort") or "").strip()),
            "max_attempts": max(1, attempts),
        })
    return normalized


_IMPLEMENTER_ENV = os.environ.get("PENROSE_MODULE_IMPLEMENTER")
if _IMPLEMENTER_ENV is not None:
    MODULE_IMPLEMENTER_BACKENDS = parse_module_implementer(_IMPLEMENTER_ENV)
elif "PENROSE_MODULE_IMPLEMENTER_PROVIDER" in os.environ:
    MODULE_IMPLEMENTER_PROVIDER = os.environ.get(
        "PENROSE_MODULE_IMPLEMENTER_PROVIDER", "openai_compat") or "openai_compat"
    MODULE_IMPLEMENTER_MODEL = os.environ.get(
        "PENROSE_MODULE_IMPLEMENTER_MODEL",
        "gpt-5.6-terra" if MODULE_IMPLEMENTER_PROVIDER == "codex" else DEFAULT_LLM_MODEL)
    MODULE_IMPLEMENTER_REASONING_EFFORT = os.environ.get(
        "PENROSE_MODULE_IMPLEMENTER_REASONING_EFFORT",
        "high" if MODULE_IMPLEMENTER_PROVIDER == "codex" else "")
    MODULE_IMPLEMENTER_BACKENDS = normalize_module_implementer_backends({
        "provider": MODULE_IMPLEMENTER_PROVIDER,
        "model": MODULE_IMPLEMENTER_MODEL,
        "reasoning_effort": MODULE_IMPLEMENTER_REASONING_EFFORT,
    })
else:
    MODULE_IMPLEMENTER_BACKENDS = normalize_module_implementer_backends([
        {"provider": "openai_compat", "model": DEFAULT_LLM_MODEL, "reasoning_effort": ""},
        {"provider": "codex", "model": "gpt-5.6-sol", "reasoning_effort": "high"},
        {"provider": "claude_cli", "model": "fable", "reasoning_effort": ""},
    ])
if MODULE_IMPLEMENTER_BACKENDS:
    MODULE_IMPLEMENTER_PROVIDER = MODULE_IMPLEMENTER_BACKENDS[0]["provider"]
    MODULE_IMPLEMENTER_MODEL = MODULE_IMPLEMENTER_BACKENDS[0]["model"]
    MODULE_IMPLEMENTER_REASONING_EFFORT = MODULE_IMPLEMENTER_BACKENDS[0]["reasoning_effort"]
else:
    MODULE_IMPLEMENTER_PROVIDER = ""
    MODULE_IMPLEMENTER_MODEL = ""
    MODULE_IMPLEMENTER_REASONING_EFFORT = ""
VERIFIER_LLM_BASE_URL = os.environ.get("PENROSE_LLM_VERIFIER_BASE_URL", "")
VERIFIER_LLM_API_KEY = os.environ.get("PENROSE_LLM_VERIFIER_API_KEY", "")

# Clean human-readable source titles for the UI. OFF by default so eval/replay runs stay
# deterministic and offline; enable per-run with PENROSE_SOURCE_TITLER=1. The generated
# title/summary are PURE PRESENTATION — never read by any gate/resolver/router/binding.
SOURCE_TITLER_ENABLED = os.environ.get("PENROSE_SOURCE_TITLER", "0") not in ("0", "false", "")

# When the operator deliberately routes a claim to a registered strategy_class module (e.g. a
# --claims run with an explicit applicable_strategy_class), the LLM route-fidelity check is a
# flaky guardrail against extraction accidents, not a security boundary — the module still faces
# every downstream gate (backtest, OOS, 3-fold, deflation, cost). This flag makes that check
# ADVISORY (logged, non-fatal) so operator-declared routing is authoritative. OFF by default so
# extracted-claim runs keep the guardrail and eval/golden are byte-identical. Trust model: the
# operator is trusted (they write operator modules); this never lets AUTOMATION improve survival.
TRUST_DECLARED_ROUTING = os.environ.get("PENROSE_TRUST_DECLARED_ROUTING", "0") not in ("0", "false", "")

# Venue-aware execution cost schedule (Fable+Sol design consult, both converged). A FROZEN,
# VERSIONED table of all-in round-trip fees per (venue, execution instrument). The cost gate
# resolves a claim's cost from its DECLARED execution contract against this table; the resolved
# version/hash is pinned in the replay receipt so frozen verdicts replay byte-exact.
# Invariants (falsification-first):
#   - TAKER is the only survivable default. A claim's assertion that it trades maker is NOT
#     evidence (a maker fill is a CONDITIONAL trade; a daily bar can't model queue position, so a
#     maker rate would smuggle an unfalsified fill-probability claim in as a fee). Maker rates may
#     only be applied with prospective/measured forward fill evidence -> a future "cost-contingent"
#     verdict. Until then, maker declarations resolve at TAKER + an availability hazard.
#   - UNDECLARED execution keeps the conservative flat fallback (8 bps) so omission never earns a
#     cheaper assumption and existing/eval claims are byte-identical.
#   - DECLARED-but-unknown venue/instrument falls back to >= the flat 8 bps (never claimant-supplied).
#   - A friction floor is ALWAYS added on top of the fee (spread/slippage/impact a daily bar can't
#     see); all-in = max(fee, friction_floor); entries are already all-in, floor is a minimum, then the gate's model_error_inflation applies.
# NOTE (from the consult): at TAKER, Hyperliquid perp (~9 bps) is NOT cheaper than CME (~8 bps).
# The low-fee survivor is legitimate ONLY via maker execution that has been forward-validated.
EXECUTION_COST_SCHEDULE = {
    "version": "exec-cost-v1-2026-07",
    # Entries are ALL-IN round-trip bps (exchange fee + typical spread/slippage baked in). The
    # floor is a MINIMUM all-in cost (only bites if a sub-floor venue is ever added); it is NOT
    # added on top, so a declared liquid venue is never penalised relative to the flat fallback.
    "friction_floor_bps": 2.0,
    "default_fallback_bps": 8.0,      # undeclared / declared-unknown -> conservative flat all-in
    "venues": {
        # venue -> instrument -> {maker, taker} ALL-IN round-trip bps. CME==fallback so declaring
        # a CME futures claim is byte-identical to the legacy flat 8 bps (no penalty for declaring).
        # HL main-venue crypto perp taker ~7bps, HL HIP-3 non-crypto perp ~2x (deployer fee split),
        # HL spot ~14bps taker. Maker rates require FORWARD fill-validation (never a fee cut here).
        "cme":         {"futures_continuous": {"maker": 8.0, "taker": 8.0}},
        "nymex":       {"futures_continuous": {"maker": 8.0, "taker": 8.0}},
        "cbot":        {"futures_continuous": {"maker": 8.0, "taker": 8.0}},
        "comex":       {"futures_continuous": {"maker": 8.0, "taker": 8.0}},
        "ice":         {"futures_continuous": {"maker": 8.0, "taker": 8.0}},
        "hyperliquid": {"perp": {"maker": 3.0, "taker": 7.0},          # main-venue crypto perp
                        "hip3_perp": {"maker": 6.0, "taker": 12.0},    # builder DEX (equities/commodities/fx), ~2x + thin
                        "spot": {"maker": 8.0, "taker": 14.0}},
    },
}

LLM_ROLES = {
    # cheapest bulk role: a one-shot clean display title + one-liner for a source (UI-only).
    "source_titler":            {"model": DEFAULT_LLM_MODEL, "max_tokens": 2000,
                                 "max_cost_per_call": 0.05},
    # NOTE: glm-5.2 is a THINKING model — reasoning tokens count against max_tokens. A cap
    # that's fine for the JSON content alone returns an EMPTY body once reasoning eats it
    # (seen on large papers + a big controlled-vocab prompt). Caps below leave room for
    # reasoning + content. See pipeline/extract.py and llm.call_json.
    # bulk / cheap roles — small context, low cost
    "claim_extractor":          {"model": DEFAULT_LLM_MODEL, "max_tokens": 16000,
                                 "max_cost_per_call": 0.50},
    "falsifiability_classifier":{"model": DEFAULT_LLM_MODEL, "max_tokens": 6000,
                                 "max_cost_per_call": 0.10},
    "module_spec_generator":    {"model": DEFAULT_LLM_MODEL, "max_tokens": 12000,
                                 "max_cost_per_call": 0.50},
    "module_implementer":       MODULE_IMPLEMENTER_BACKENDS,
    # adversarial VERIFY gate — checks a module faithfully implements its claim. Configure an
    # independent judge with PENROSE_LLM_VERIFIER_BASE_URL/API_KEY/MODEL; unset preserves the
    # default provider/model path.
    "fidelity_refuter":         {"model": VERIFIER_LLM_MODEL, "max_tokens": 8000,
                                 "max_cost_per_call": 0.30},
    "concept_extractor":        {"model": DEFAULT_LLM_MODEL, "max_tokens": 5000,
                                 "max_cost_per_call": 0.30},
    "concept_grounding_refuter":{"model": DEFAULT_LLM_MODEL, "max_tokens": 4000,
                                 "max_cost_per_call": 0.30},
    # frontier-tier roles — bigger context, more expensive
    "deep_reader":              {"model": DEFAULT_LLM_MODEL, "max_tokens": 10000,
                                 "max_cost_per_call": 0.80},
    "dreamer":                  {"model": DEFAULT_LLM_MODEL, "max_tokens": 8000,
                                 "max_cost_per_call": 0.50},
    "synthesizer":              {"model": DEFAULT_LLM_MODEL, "max_tokens": 5000,
                                 "max_cost_per_call": 0.40},
    "qual_lens_default":        {"model": DEFAULT_LLM_MODEL, "max_tokens": 3000,
                                 "max_cost_per_call": 0.20},
    "chat_preflight":           {"model": DEFAULT_LLM_MODEL, "max_tokens": 1500,
                                 "max_cost_per_call": 0.05},
    "chat_assistant":           {"model": DEFAULT_LLM_MODEL, "max_tokens": 2500,
                                 "max_cost_per_call": 0.10},
}

# Per-role call limits are separate from the ordered backend identity.  This keeps every backend
# spec limited to the public four-field contract while applying the same frozen generation params.
LLM_ROLE_LIMITS = {
    "module_spec_generator": {"max_tokens": 12000, "max_cost_per_call": 0.50},
    "module_implementer": {"max_tokens": 24000, "max_cost_per_call": 0.60},
}


MODULE_SPEC_GENERATOR_CHAIN_LIMIT = 3
MODULE_SPEC_GENERATOR_DEFAULT_MAX_ATTEMPTS = 3


def parse_module_spec_generator(value: str | None) -> list[dict]:
    """Parse the ordered JSON-spec-generator env surface into backend specs."""
    raw = str(value or "").strip()
    if not raw:
        return []
    backends: list[dict] = []
    for raw_entry in raw.split(","):
        if len(backends) >= MODULE_SPEC_GENERATOR_CHAIN_LIMIT:
            break
        entry = raw_entry.strip()
        if not entry:
            continue
        fields = [field.strip() for field in entry.split(":")]
        if len(fields) == 1:
            provider, model, effort = "openai_compat", fields[0], ""
        elif len(fields) == 2:
            provider, model = fields
            effort = ""
        elif len(fields) == 3:
            provider, model, effort = fields
        else:
            raise ValueError(
                "PENROSE_MODULE_SPEC_GENERATOR entries must be model, provider:model, "
                "or provider:model:effort"
            )
        if not model:
            raise ValueError(
                "PENROSE_MODULE_SPEC_GENERATOR requires a model in every entry"
            )
        provider = provider or "openai_compat"
        if not require_json_capable(provider):
            raise ValueError(
                "PENROSE_MODULE_SPEC_GENERATOR requires JSON capability; "
                f"provider {provider!r} is code-only"
            )
        backends.append({
            "provider": provider,
            "model": model,
            "reasoning_effort": _effective_reasoning_effort(provider, effort),
            "max_attempts": MODULE_SPEC_GENERATOR_DEFAULT_MAX_ATTEMPTS,
        })
    return backends


def normalize_module_spec_generator_backends(value) -> list[dict]:
    """Normalize ordered list form plus the legacy single-dict role form."""
    if isinstance(value, dict):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    elif value is None:
        values = []
    else:
        raise TypeError(
            "module_spec_generator role must be a backend dict or ordered list"
        )
    normalized: list[dict] = []
    for item in values:
        if len(normalized) >= MODULE_SPEC_GENERATOR_CHAIN_LIMIT:
            break
        if not isinstance(item, dict):
            raise TypeError(
                "module_spec_generator backend entries must be dictionaries"
            )
        model = str(item.get("model") or "").strip()
        if not model:
            continue
        provider = str(item.get("provider") or "openai_compat").strip()
        if not require_json_capable(item):
            raise ValueError(
                "module_spec_generator requires JSON capability; "
                f"provider {provider!r} is code-only"
            )
        try:
            attempts = int(
                item.get(
                    "max_attempts",
                    MODULE_SPEC_GENERATOR_DEFAULT_MAX_ATTEMPTS,
                )
            )
        except (TypeError, ValueError):
            attempts = MODULE_SPEC_GENERATOR_DEFAULT_MAX_ATTEMPTS
        normalized.append({
            "provider": provider,
            "model": model,
            "reasoning_effort": _effective_reasoning_effort(
                provider, str(item.get("reasoning_effort") or "").strip()
            ),
            "max_attempts": max(1, attempts),
        })
    return normalized


_MODULE_SPEC_GENERATOR_ENV = os.environ.get("PENROSE_MODULE_SPEC_GENERATOR")
MODULE_SPEC_GENERATOR_CHAIN_CONFIGURED = _MODULE_SPEC_GENERATOR_ENV is not None
if MODULE_SPEC_GENERATOR_CHAIN_CONFIGURED:
    MODULE_SPEC_GENERATOR_BACKENDS = parse_module_spec_generator(
        _MODULE_SPEC_GENERATOR_ENV
    )
    LLM_ROLES["module_spec_generator"] = MODULE_SPEC_GENERATOR_BACKENDS
else:
    MODULE_SPEC_GENERATOR_BACKENDS = normalize_module_spec_generator_backends(
        [
            {"provider": "openai_compat", "model": DEFAULT_LLM_MODEL, "reasoning_effort": ""},
            {"provider": "claude_cli", "model": "sonnet", "reasoning_effort": ""},
            {"provider": "claude_cli", "model": "fable", "reasoning_effort": ""},
        ]
    )
    LLM_ROLES["module_spec_generator"] = MODULE_SPEC_GENERATOR_BACKENDS


def preflight_llm_config() -> list[dict]:
    """Return the redacted resolved LLM routing table, rejecting invalid JSON routes."""
    from .llm import resolve as llm_resolve

    rows = []
    generator_identity = llm_resolve.default_generator_identity()
    for role in LLM_ROLES:
        profile_name = resolve_role_profile(role)
        route = llm_resolve.resolve_chain(role)
        backend = route.backends[0] if route.backends else None

        for resolved_backend in route.backends:
            if role != "module_implementer" and not require_json_capable(
                resolved_backend
            ):
                raise ValueError(
                    f"LLM role {role!r} requires JSON capability but resolves to "
                    f"provider {resolved_backend.provider!r}"
                )

        provider = backend.provider if backend is not None else ""
        row = {
            "role": role,
            "profile": profile_name,
            "provider": provider,
            "model": backend.model if backend is not None else "",
            "billing_mode": (
                backend.billing_mode
                if backend is not None
                else _provider_contract(provider)["billing_mode"]
            ),
        }
        if role == "fidelity_refuter" and REQUIRE_INDEPENDENT_VERIFIER:
            independent = (
                backend is not None
                and backend.identity().independent(generator_identity)
            )
            if not independent and not WAIVE_VERIFIER_INDEPENDENCE:
                raise ValueError(
                    "independent fidelity verifier required "
                    "(PENROSE_REQUIRE_INDEPENDENT_VERIFIER=1), but fidelity_refuter "
                    "resolves to the default generator backend. Configure an independent "
                    "verifier with PENROSE_LLM_VERIFIER_BASE_URL, "
                    "PENROSE_LLM_VERIFIER_API_KEY, and PENROSE_LLM_VERIFIER_MODEL "
                    "(for example, a FREE NVIDIA NIM endpoint at "
                    "https://integrate.api.nvidia.com/v1), configure a per-role verifier "
                    "profile with PENROSE_LLM_ROLE_FIDELITY_REFUTER_PROFILE, or set "
                    "PENROSE_WAIVE_VERIFIER_INDEPENDENCE=1 to explicitly accept a "
                    "non-independent verifier."
                )
            if not independent and WAIVE_VERIFIER_INDEPENDENCE:
                row["independence"] = "waived"
        rows.append(row)
    return rows

# Rough USD per million tokens (used for budget enforcement only; not invoiced).
# Replace with live pricing on first swap.
LLM_PRICING = {
    "glm-5.2":          {"in_per_m": 0.50, "out_per_m": 1.50},
    "glm-4.6":          {"in_per_m": 0.30, "out_per_m": 0.90},
    "gpt-4o":           {"in_per_m": 2.50, "out_per_m": 10.00},
    "gpt-4o-mini":      {"in_per_m": 0.15, "out_per_m": 0.60},
    "claude-3-5-haiku": {"in_per_m": 0.80, "out_per_m": 4.00},
    "claude-sonnet-4":  {"in_per_m": 3.00, "out_per_m": 15.00},
    "__default__":      {"in_per_m": 1.00, "out_per_m": 3.00},
}

LLM_BUDGET = {
    "max_usd_per_day": float(os.environ.get("PENROSE_LLM_MAX_USD_DAY", "40.0")),
    "_note": "hard daily cap (F6-lite); raises RuntimeError if exceeded",
}

LLM_TIMEOUTS = {
    "default": int(os.environ.get("PENROSE_LLM_TIMEOUT_DEFAULT", "90")),
    "claim_extractor": int(os.environ.get("PENROSE_LLM_TIMEOUT_CLAIM_EXTRACTOR", "240")),
    "fidelity_refuter": int(os.environ.get("PENROSE_LLM_TIMEOUT_FIDELITY_REFUTER", "150")),
}

CLAIM_TIME_BUDGET_SECONDS = float(os.environ.get("PENROSE_CLAIM_TIME_BUDGET_SECONDS", "0") or 0)

# Optional local data catalog for PRE-COLLECTED series that have no free live API
# (e.g. historical Kalshi macro signals). Bring-your-own: point PENROSE_DATA_DIR at a
# directory exposing a loader for the data contract. Synthetic catalog substitutions are
# opt-in via PENROSE_ALLOW_SYNTHETIC=1; otherwise absent catalog series are unavailable
# and claims that require them route to needs_data.
_LEGACY_DATA_WARNING_EMITTED = False


def _has_usable_catalog(data_dir: Path) -> bool:
    """Return whether ``data_dir/catalog.yaml`` has the accepted top-level shape."""
    try:
        document = yaml.safe_load((data_dir / "catalog.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError):
        return False
    return isinstance(document, dict) and isinstance(document.get("series"), dict)


def _resolve_data_dir() -> Path:
    """Resolve the optional local catalog, including the one-release legacy fallback."""
    configured = os.environ.get("PENROSE_DATA_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()

    repo_local = ROOT / "data"
    legacy_sibling = ROOT.parent / "penrose-data"
    if not _has_usable_catalog(repo_local) and _has_usable_catalog(legacy_sibling):
        global _LEGACY_DATA_WARNING_EMITTED
        if not _LEGACY_DATA_WARNING_EMITTED:
            warnings.warn(
                "The legacy sibling data directory is deprecated and is being used for this "
                f"release: {legacy_sibling}. Set PENROSE_DATA_DIR or move the catalog into "
                f"{repo_local}. This fallback will be removed in the next breaking release.",
                RuntimeWarning,
                stacklevel=2,
            )
            _LEGACY_DATA_WARNING_EMITTED = True
        return legacy_sibling
    return repo_local


DATA_DIR = _resolve_data_dir()


def data_unavailable_help() -> str:
    """Return the single operator next-step line for a data routing stop."""
    return (
        f"Data unavailable. Resolved data directory: {DATA_DIR}. Run 'make init' to create the "
        "repo-local starter catalog."
    )


ALLOW_SYNTHETIC = os.environ.get("PENROSE_ALLOW_SYNTHETIC", "").strip().lower() in {
    "1", "true", "yes", "on",
}

# Optional external analysis venv for vendor adapters; empty unless explicitly configured.
PMA_VENV_PY = Path(os.environ.get("PENROSE_PMA_VENV_PY", "") or (ROOT / ".nonexistent"))

SCOPE = "penrose_pm"                                     # knowledge-store source_id / scope

# --- Fee curve: Polymarket-style dynamic fee, peaks at 50c, ~0 at tails ---
# Kalshi's own fee on these macro contracts is quadratic_with_maker_fees (observed
# fee_type on the KXFED series). We model the worst-case round-trip taker fee with
# the same p(1-p) shape the harness uses, calibrated per-venue below.
FEE_CURVE = {
    "polymarket": {"fee_rate": 0.07, "C": 1.0, "_note": "crypto category ~1.75% peak"},
    "kalshi":     {"fee_rate": 0.07, "C": 1.0, "_note": "quadratic_with_maker_fees; modeled p(1-p)"},
    "_effective_date": "2026-06-18",
    "_provenance": "modeled fee curve (p(1-p) shape), calibrated per venue",
}

# Deribit BTC options round-trip cost for the tradeable-vol translation (taker
# fee capped at 12.5% of option premium + ~exchange/settlement). Modeled as a
# flat fraction of vega notional per round trip; refined with real fills later.
VOL_TRADE_COST = {
    "deribit_roundtrip_bps_of_vega": 8.0,   # bps of vega-notional per round trip
    "_note": "placeholder; replace with paper-traded fills (S8) before any capital",
}

# Capacity: linear market-impact, bps of extra slippage per $1M traded (reuses
# the harness _capacity_usd model). BTC vol (Deribit) is thinner than spot.
IMPACT_COEF_BPS_PER_1M = 25.0

# Implausibility gate. Penrose's gates test statistical SIGNIFICANCE (is the edge real given the noise) and
# tails, but a degenerate/leaky net series (near-zero volatility, a look-ahead, or a modeling artifact) is
# highly significant, so nothing catches it — a funding-carry reconstruction reached `watch` with an
# annualized Sharpe of ~18. A real tradeable edge does not have a Sharpe that high. An implausibly strong
# result is a signal that the TEST is broken, not a discovery: it routes to needs_review (never a survivor).
IMPLAUSIBILITY = {
    "max_annualized_sharpe": 6.0,   # |annualized Sharpe| above this -> implausible (real edges run ~2-3)
    "degenerate_std_ratio": 0.02,   # OOS return std < this * |mean| -> a near-constant-sign degenerate series
}

# One-release/dev-cycle rollback seam for the P8 typed-engine cutover. The
# facade validates this exact value on every call; do not normalize or silently
# fall back when an operator misspells it.
P8_ENGINE = os.environ.get("PENROSE_P8_ENGINE", "typed")

DSR_DECISION = {
    "kill_below_psr": 0.90,        # PSR/DSR below this on OOS -> kill
    "watch_band": (0.90, 0.95),    # ambiguous -> watch / Action Required
    "min_oos_bars": 30,            # OOS trades below this -> insufficient_data (used directly, no //2; A-005)
}
# A raw bar COUNT is frequency-blind: at hourly, 30 bars ~= 1.3 calendar days would clear the
# min_oos_bars count floor despite covering almost no calendar time or regime variety. This
# calendar-span floor is applied ONLY to clearly-intraday data (>= 4 bars/day); daily and lower
# frequencies (bars_per_year far below the guard) keep just the count floor and are byte-identical.
# Kept OUTSIDE DSR_DECISION so the serialized decision_band -- and every daily verdict golden -- is
# unchanged.
INTRADAY_MIN_OOS_CALENDAR_DAYS = 180
HOLDOUT_CONFIRM_PSR = DSR_DECISION["kill_below_psr"]

# A benchmark tolerance is a claimant declaration, not a mechanism for
# manufacturing the favorable frozen-portfolio terminal label.  This absolute
# Sharpe bound is deliberately conservative and is checked at Gate 0.
FROZEN_PORTFOLIO_BENCHMARK_TOLERANCE_CAP = 0.5

# Referee-owned frozen-portfolio containment.  These are deliberately not
# claimant-spec fields: they can only remove survivor status from a declared
# active-leg portfolio, never improve it.
FROZEN_PORTFOLIO_DRIFT_CAP = {
    "enabled": True,
    "max_weight_drift_l1": 0.5,
    "min_median_active_frac": 0.5,
}
FROZEN_PORTFOLIO_BATTERY = {"enabled": True}

# Power-aware verdict labeling. A null result on data too thin to
# RESOLVE a realistic edge is "below the detection floor", NOT "proven dead" — emitting one token
# ("kill") for dead / underpowered / mis-built makes a rigorous skeptic indistinguishable from a
# broken always-no machine. MDE (minimum detectable IC) ~ z / sqrt(n_oos) for a single-asset
# strategy (per-bar Sharpe ~= IC). A non-structural null with MDE above the realistic floor is
# relabeled `underpowered`, not `kill`. Structural kills (look-ahead, regime-fragile, no
# signal-alignment, walk-forward drift) are power-INDEPENDENT and stand.
POWER = {"realistic_ic_floor": 0.05,   # the effect size we want to be able to resolve (real daily IC 0.02-0.05)
         "z_certify": 1.645,           # one-sided 95% — the band a verdict must clear to certify
         # PEN-01: the all-signs-positive 3-fold test is only a STRUCTURAL kill when it had
         # adequate power against a realistic edge. Below this power, a failed 3-fold is an
         # ambiguous null (-> underpowered), unless a fold is SIGNIFICANTLY negative.
         "three_fold_min_power": 0.60,
         "structural_fold_t": -1.0}

# PEN-05: external claims must demonstrate post-sample evidence before a survivor verdict is
# trusted. If the bundle does not extend at least `min_post_years` beyond the claim's own
# sample_period end (or the claim did not declare one), a would-be survivor is capped at watch.
POST_SAMPLE = {"enabled": True, "min_post_years": 1.0}

# PEN-06: Harvey-Liu-style effective-trials prior. An external claimant's search is invisible;
# assume a conservative prior search size rather than n=1. sr_var_prior is the assumed
# cross-trial variance of PER-TRADE Sharpe (units match per_trade_sharpe in the ledger);
# it is blended with the empirical variance until >= min_scored trials exist.
DEFLATION_PRIOR = {
    "external_min_trials": 10,
    "generated_min_trials": 1,
    "sr_var_prior": 0.01,
    "min_scored_for_empirical_var": 3,
}

# Empirical robustness layer (Monte-Carlo + walk-forward). Analytic DSR/PSR are
# asymptotic; these add small-sample / fat-tail honesty (see pipeline/robustness.py).
BOOTSTRAP = {"n_boot": 2000, "ci": 0.90, "block": None, "seed": 0}
PERMUTATION = {"n_perm": 2000, "seed": 0}
# PEN-02: regime fragility must be statistically distinguishable from noise-selection.
# The drop-the-best statistic is compared against a permutation null (bucket labels shuffled).
REGIME_FRAGILITY = {"n_perm": 500, "p_kill": 0.05, "seed": 0}
FRAGILITY_GATE = {"enabled": True, "min_positive_frac": 0.5, "min_configs": 4, "max_configs": 24}
WALK_FORWARD = {"n_windows": 4, "scheme": "anchored", "is_min": 0.30}
CPCV = {"n_groups": 8, "k_test": 2, "embargo_frac": 0.01,
        "max_combos": 200, "seed": 0,
        "overfit_prob_kill": 0.50,
        "min_paths": 6}
ROBUSTNESS_GATES = {
    "kill_if_edge_ci_includes_zero": True,   # bootstrap edge CI straddles 0 -> kill
    "permutation_kill_p": 0.10,              # data-snooping p above this -> kill
    "kill_if_regime_fragile": True,          # edge concentrated in one calendar regime -> kill
    "kill_if_walk_forward_inconsistent": True,  # B-007: walk-forward drift -> kill (independent axis)
    "kill_if_cpcv_overfit": True,            # CPCV loss distribution kills only borderline survivors
}
REGIME_ADHERENCE_MIN = 0.60

# Execution-realism proxy thresholds are frozen before a candidate is tested.  The cost
# margin is the single B_L / C_U test: C_U inflates the all-in modeled cost for model error,
# and a survivor must retain at least two times that conservative cost allowance.  The
# availability and liquidity checks are separate contracts; availability is hazard-only.
COST_SENSITIVITY_GATE = {
    "enabled": True,
    "min_margin": 2.0,
    "model_error_inflation": 1.25,
}
# S8 quarantine seam.  The final slice enables this only after measuring that
# every affected verdict is an untrusted opaque-net survivor and that no dead
# claim or built-in reviewed executor moves.
EXECUTION_TYPING_GATE = {
    "enabled": False,
}
AVAILABILITY_SCREEN = {
    "enabled": True,
    "min_volume_multiple": 2.0,
}
LEAST_LIQUIDITY_ROBUSTNESS = {
    "enabled": True,
    "bottom_fraction": 0.10,
    "min_oos_observations": 20,
}

# Tail-risk / widow-maker gate: warns on bounded-up / unbounded-down payoff shapes and caps
# otherwise-supported survivors at watch by default. Operators may set cap_only=False to hard-kill.
TAIL_RISK_GATE = {
    "enabled": True,
    "max_skew": -0.5,
    "severe_skew": -3.0,
    "severe_min_n": 40,   # skew-alone flag needs an adequate sample (skew is noisy at small n)
    "min_tail_ratio": 3.0,
    "cap_only": True,
}

# E2: all penrose economics (fee curve, impact coef, vol-trade cost) are MODELED placeholders,
# not measured fills. While this is "modeled", a survivor is structurally capped at `watch`
# (never research-supported). Flip to "measured" only when real paper-traded costs exist.
COST_PROVENANCE = "modeled"

# Auto-implement a generated ModuleSpec into a working module (close the
# cold-start loop). The generated code is validated by running on the live bundle
# before it's registered; on any failure the claim stays pending_module.
AUTO_IMPLEMENT_MODULES = True
# Stop auto-implementation early when consecutive rejected attempts have the
# same normalized failure signature. This is a throughput guard, not a verdict.
IMPL_NO_PROGRESS_LIMIT = int(os.environ.get("PENROSE_IMPL_NO_PROGRESS_LIMIT", "2"))

# Relationship signal-only lane: the causality probe
# re-executes the generated predictor once per Docker container per perturbation mode, for every
# "usable" decision on the claim's outcome calendar. Slice 1's own audit found sparse/sampled
# cutpoints miss real look-ahead leaks, so exhaustive coverage is never weakened to a partial
# sample; instead, when exhaustive coverage would need more container invocations than this
# ceiling, the claim fails closed to needs_review rather than either running unboundedly long or
# silently verifying only part of the calendar. Raise this only if you accept the added wall-clock
# cost of a real production run.
RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS = int(
    os.environ.get("PENROSE_RELATIONSHIP_SIGNAL_MAX_PROBE_CUTPOINTS", "60")
)

# Relevance gate (pre-P2): cheap LLM screen of the abstract vs penrose's data domains;
# off-domain papers are skipped before the expensive stages. Fails open. (pipeline/relevance.py)
RELEVANCE_GATE = True

# Fidelity refuter (post-backtest VERIFY): adversarial check that a module faithfully
# implements its claim. An unfaithful module's verdict is untrustworthy — flag it, and
# never let an unfaithful module reach research-supported. Fails open. (pipeline/fidelity.py)
FIDELITY_CHECK = True
FIDELITY_KILL_CONFIDENCE = 0.6     # unfaithful at >= this confidence -> flag + cap verdict trust

# Advisory corpus promotion. These thresholds never participate in P8.
CORPUS_MIN_SUPPORT = int(os.environ.get("PENROSE_CORPUS_MIN_SUPPORT", "3"))
CORPUS_HALF_LIFE_YEARS = float(os.environ.get("PENROSE_CORPUS_HALF_LIFE_YEARS", "4"))
PRINCIPLE_MIN_KILLS = int(os.environ.get("PENROSE_PRINCIPLE_MIN_KILLS", "3"))

# The generator is never shown the confirmation reserve. Confirmation requires one distinct,
# held-aside epoch per candidate; no default/sentinel epoch is treated as real data.
try:
    CONFIRMATION_RESERVE = __import__("json").loads(os.environ.get(
        "PENROSE_CONFIRMATION_RESERVE",
        '{"reserve_id":"unconfigured","epochs":[]}'))
except Exception:
    CONFIRMATION_RESERVE = {"reserve_id": "invalid-reserve", "epochs": []}

# Optional isolation pool for externally published, frozen portfolios.  An empty
# declaration is deliberately inert: frozen_portfolio confirmation continues to
# use CONFIRMATION_RESERVE exactly as it did before this partition existed.
try:
    FROZEN_PORTFOLIO_RESERVE = __import__("json").loads(os.environ.get(
        "PENROSE_FROZEN_PORTFOLIO_RESERVE",
        '{"reserve_id":"unconfigured-frozen-reserve","epochs":[]}'))
except Exception:
    FROZEN_PORTFOLIO_RESERVE = {"reserve_id": "invalid-frozen-reserve", "epochs": []}

# Databento BYO market data (data/databento.py). Point-in-time, survivorship-aware data —
# upgrades backtest fidelity (attacks look-ahead). BYO: set DATABENTO_API_KEY + `pip install
# databento`, then map a logical bundle key -> a Databento request below. Empty by default;
# fill in only series your account is entitled to. Each becomes a bundle series modules can
# request; absent without a key/entitlement -> honest needs_data, never a crash. Example:
#   "spx_es_front_daily": {"dataset": "GLBX.MDP3", "symbol": "ES.c.0", "schema": "ohlcv-1d",
#                          "field": "close", "stype_in": "continuous",
#                          "start": "2018-01-01", "end": "2025-12-31"},
DATABENTO_SERIES: dict = {}

# Auto-source-and-archive (data/auto_source.py). OPT-IN, default OFF so a
# reproducibility-strict or offline run is byte-for-byte unaffected. When enabled
# (PENROSE_AUTO_SOURCE=1 — a commercial/self-hosted deployment sets this), a
# catalog MISS for a requested series is resolved through an existing vendor
# adapter (FRED / Tiingo / CoinGecko), ARCHIVED locally under
# <PENROSE_DATA_DIR>/vendor/<name>.parquet, and registered in catalog.yaml, so the
# same series is never re-queried. Fail-open at every level: a miss, disabled
# source, or failed fetch leaves today's honest `needs_data` behavior unchanged.
#   enabled        — master switch (env PENROSE_AUTO_SOURCE)
#   max_stale_days — reuse an archived parquet whose mtime is within this many days
#                    WITHOUT re-fetching (the whole point: pull once, reuse)
#   allow_sources  — only these adapters may be auto-invoked
AUTO_SOURCE = {
    "enabled": os.environ.get("PENROSE_AUTO_SOURCE", "0").lower() in ("1", "true", "yes"),
    "max_stale_days": int(os.environ.get("PENROSE_AUTO_SOURCE_MAX_STALE_DAYS", "7") or 7),
    "allow_sources": ["fred", "tiingo", "coingecko"],
}

# Calibration tolerance. The edge /
# Sharpe bands ARE the reference's own bootstrap CI half-width (see pipeline/v4a.py),
# so the only free constant is the capacity order-of-magnitude allowance.
V4A_TOLERANCE = {"capacity_orders_of_magnitude": 1.0}

# Same-platform replay tolerance for receipt reproduction. The default is tight:
# exact verdict string plus float stats close to platform byte-identical.
REPLAY_TOLERANCE = {"rel_tol": 1e-6, "abs_tol": 1e-9}

# Strategy classes (for principle extraction grouping)
STRATEGY_CLASS_VOL = "macro-signal-volatility-forecast"


def env() -> dict:
    """Environment for shelling out to optional external helpers (knowledge store home set)."""
    e = dict(os.environ)
    e["PENROSE_BRAIN_HOME"] = str(BRAIN_HOME)
    return e
