"""LLM-driven ModuleSpec generation.

When P6 routing finds no registered module for a claim's strategy class (cold-
start registry, or a genuinely novel strategy class), this generates a
ModuleSpec YAML the operator can review and implement (or hand to an agent
swarm). One-shot insertion: the spec lands in modules/_specs/, the
pipeline continues, and the operator reviews it asynchronously.
"""
from __future__ import annotations

import copy
import json
import os
import re
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .. import config, llm, semantics, storage
from ..brain import Claim
from ..data.contract import load_catalog_loader
from ..failures import (
    ArtifactWriteFailure,
    EngineInvariantError,
    SpecInvalid,
    redact_operator_detail,
)
from ..strategy_family import declared_strategy_family
from . import fidelity_memory, relationship_harness
from .p1_ingest import IngestedSource
from .series_resolution import (
    _declared_series_from_text,
    _derived_base_phrase,
    _horizon_to_int_for_spec,
    _literal_series_in_text,
    _prefix_token_match,
    _resolve_signal_alias_from_prose,
    _resolve_spot_alias_from_prose,
    _series_resolver_tokens,
    _series_text_units,
    _single_content_token_binding_allowed,
    _trim_series_phrase,
    resolve_derived_series,
    resolve_series_from_prose,
)
from .spec_builders import (
    _catalog_names,
    _cross_sectional_characteristic_from_text,
    _cross_sectional_declared_search_grid,
    _cross_sectional_n_buckets,
    _cross_sectional_rebalance,
    _cross_sectional_sort_spec,
    _cross_sectional_text,
    _declared_statistic_from_text,
    _embedded_formulaic_signal_spec,
    _embedded_frozen_portfolio_spec,
    _event_calendar_phrase,
    _event_declared_search_grid,
    _event_estimation_window,
    _event_return_phrase,
    _event_study_spec,
    _event_study_text,
    _factor_benchmark_series,
    _factor_benchmark_set_from_text,
    _factor_candidate_phrase,
    _factor_declared_search_grid,
    _factor_declared_statistic_from_text,
    _factor_spanning_spec,
    _factor_spanning_text,
    _relative_sharpe_phrases,
    _relative_sharpe_spec,
    _relative_sharpe_text,
    _forecast_declared_search_grid,
    _forecast_declared_statistic_from_text,
    _forecast_skill_phrases,
    _forecast_skill_spec,
    _forecast_skill_text,
    _formulaic_clean_value,
    _formulaic_field,
    _formulaic_position_map,
    _formulaic_signal_expr,
    _formulaic_spec,
    _formulaic_text,
    _predictive_declared_search_grid,
    _predictive_horizon_from_text,
    _predictive_regression_spec,
    _predictive_relation_phrases,
    _provided_series_stat_spec,
    _RELATION_VERBS_RE,
    _safe_key,
)


class SpecKindReviewRequired(Exception):
    """Control signal: a non-strategy claim could not be translated operably."""

    def __init__(self, routing: dict):
        self.routing = dict(routing)
        super().__init__(str(self.routing.get("reason") or "claim kind requires review"))


class SpecBindingReviewRequired(Exception):
    """Control signal: a rejected binding lacks a trustworthy data identity."""

    def __init__(self, reason: str, *, attempt_audit: dict | None = None):
        self.reason = str(reason or "catalog binding identity requires review")
        self.attempt_audit = dict(attempt_audit or {})
        super().__init__(self.reason)


class SpecModelRejected(SpecInvalid):
    """A model proposal failed the JSON/spec structural admission boundary."""

    def __init__(
        self,
        reason: object,
        *,
        failure_code: str = "model_response_invalid",
        attempt_audit: dict | None = None,
        binding_repair_contract: dict | None = None,
    ):
        safe_reason = redact_operator_detail(reason)[:500]
        self.reason = safe_reason or "module spec model proposal was rejected"
        self.failure_code = str(failure_code or "model_response_invalid")[:80]
        self.attempt_audit = dict(attempt_audit or {})
        self.binding_repair_contract = (
            json.loads(json.dumps(binding_repair_contract, sort_keys=True))
            if isinstance(binding_repair_contract, dict)
            else None
        )
        super().__init__(self.reason)


class DeclaredSeriesCoverageMismatch(SpecInvalid):
    """Required declared catalog series were lost from scalar input roles."""

    failure_code = "declared_series_coverage_mismatch"

    def __init__(
        self, *, declared_keys: list[str], resolved_identities: list[str],
        missing_keys: list[str], collapsed_identifiers: list[str],
    ):
        self.declared_keys = list(declared_keys)
        self.resolved_identities = list(resolved_identities)
        self.missing_keys = list(missing_keys)
        self.collapsed_identifiers = list(collapsed_identifiers)
        super().__init__(
            "declared_series_coverage_mismatch: "
            f"{len(self.resolved_identities)} distinct input identities for "
            f"{len(self.declared_keys)} required declared series; missing/collapsed "
            + ", ".join(self.missing_keys)
        )


class DataBindingsIncomplete(SpecInvalid):
    """The proposal omitted required binding structure without a conflicting bind."""

    failure_code = "data_bindings_incomplete"

    def __init__(
        self, *, input_labels: list[str], executable_roles: list[str],
        missing_roles: list[str], reason: str | None = None,
    ):
        self.input_labels = list(input_labels)
        self.executable_roles = list(executable_roles)
        self.missing_roles = list(missing_roles)
        self.binding_repair_contract = {
            "inputs": self.input_labels,
            "executable_roles": self.executable_roles,
            "missing_roles": self.missing_roles,
        }
        suffix = ", ".join(self.missing_roles) or "all required roles"
        super().__init__(reason or "LLM spec has unbound data role(s): " + suffix)


class DataBindingsRepairChangedInputSet(SpecInvalid):
    """An omission repair attempted to alter the frozen raw role surface."""

    failure_code = "data_bindings_repair_changed_input_set"

    def __init__(self, binding_repair_contract: dict):
        self.binding_repair_contract = dict(binding_repair_contract)
        super().__init__(
            "data binding omission repair changed the frozen inputs or executable roles"
        )


class CatalogBindingValidationFailure(SpecInvalid):
    """A binding rejection plus its safe request-only projection, when possible."""

    def __init__(
        self,
        cause: SpecInvalid,
        request_spec: dict | None,
        *,
        attempt_audit: dict | None = None,
    ):
        self.request_spec = request_spec
        self.validation_reason = redact_operator_detail(cause)
        self.failure_code = str(
            getattr(cause, "failure_code", "binding_invalid")
        )
        self.binding_repair_contract = (
            dict(getattr(cause, "binding_repair_contract", {}) or {})
            if isinstance(getattr(cause, "binding_repair_contract", None), dict)
            else None
        )
        self.attempt_audit = dict(attempt_audit or {})
        super().__init__(
            str(cause),
            audit_detail={"binding_validation_error": cause},
            cause=cause,
        )


class _SpecProposal(dict):
    """Dict-compatible proposal carrying non-persisted generation telemetry."""

    def __init__(
        self,
        value: dict,
        attempt_audit: dict,
        *,
        spec_sha256: str | None = None,
    ):
        super().__init__(value)
        self.attempt_audit = dict(attempt_audit)
        self.spec_sha256 = spec_sha256


def spec_content_sha256(payload: bytes | bytearray | memoryview | str) -> str:
    """Hash the exact canonical ModuleSpec artifact content.

    This helper deliberately accepts serialized content, not a dict.  The
    ``spec_sha256`` identity therefore always means the exact YAML artifact
    bytes, never a mixture of semantic-dict, prompt-audit, and file hashes.
    """
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    else:
        raise TypeError("spec content hash requires serialized bytes or text")
    return hashlib.sha256(raw).hexdigest()


def _lineage_text(value: object, *, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise EngineInvariantError(f"spec artifact lineage is missing {field}")
    return text


def _lineage_slug(value: object, *, field: str) -> str:
    text = _lineage_text(value, field=field)
    if (
        len(text) > 180
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", text) is None
        or text in {".", ".."}
        or ".." in text
    ):
        raise EngineInvariantError(f"spec artifact lineage has an unsafe {field}")
    return text


def _prepare_artifact_lineage(
    specs_dir: Path,
    claim_id: str,
    lineage: dict,
) -> tuple[dict, Path]:
    """Validate/freeze a parent and derive one immutable child identity."""
    if not isinstance(lineage, dict):
        raise EngineInvariantError("spec artifact lineage must be a mapping")
    required = (
        "revision",
        "parent_spec_sha256",
        "parent_spec_path",
        "retry_id",
        "evidence_sha256",
        "feedback_sha256",
        "catalog_snapshot_sha256",
    )
    missing = [field for field in required if field not in lineage]
    if missing:
        raise EngineInvariantError(
            "spec artifact lineage is incomplete",
            audit_detail={"missing_fields": missing},
        )

    revision = lineage["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise EngineInvariantError(
            "spec artifact lineage revision must be a positive integer"
        )
    retry_id = _lineage_slug(lineage["retry_id"], field="retry_id")
    parent_sha256 = _lineage_text(
        lineage["parent_spec_sha256"], field="parent_spec_sha256"
    ).lower()
    if re.fullmatch(r"[0-9a-f]{64}", parent_sha256) is None:
        raise EngineInvariantError(
            "spec artifact lineage parent_spec_sha256 must be a SHA-256 digest"
        )

    parent_path = Path(
        _lineage_text(lineage["parent_spec_path"], field="parent_spec_path")
    )
    try:
        parent_bytes = parent_path.read_bytes()
    except OSError as exc:
        raise EngineInvariantError(
            "spec artifact lineage parent could not be read",
            audit_detail={"path": str(parent_path), "error": exc},
            cause=exc,
        ) from exc
    observed_parent_sha256 = spec_content_sha256(parent_bytes)
    if observed_parent_sha256 != parent_sha256:
        raise EngineInvariantError(
            "spec artifact lineage parent hash does not match its exact bytes",
            audit_detail={
                "path": str(parent_path),
                "expected_sha256": parent_sha256,
                "observed_sha256": observed_parent_sha256,
            },
        )

    claim_dir = specs_dir / claim_id
    frozen_parent_path = claim_dir / f"parent-{parent_sha256}.yaml"
    storage.immutable_create(frozen_parent_path, parent_bytes)

    artifact_lineage = {
        "schema_version": 1,
        "artifact_revision": revision,
        "kind": "p7_ohlcv_sibling_reconciliation",
        "retry_ordinal": 1,
        "retry_id": retry_id,
        "parent_spec_sha256": parent_sha256,
        "parent_module_sha256": (
            _lineage_text(
                lineage["parent_module_sha256"], field="parent_module_sha256"
            )
            if lineage.get("parent_module_sha256") is not None
            else None
        ),
        "evidence_sha256": _lineage_text(
            lineage["evidence_sha256"], field="evidence_sha256"
        ),
        "feedback_sha256": _lineage_text(
            lineage["feedback_sha256"], field="feedback_sha256"
        ),
        "catalog_snapshot_sha256": _lineage_text(
            lineage["catalog_snapshot_sha256"],
            field="catalog_snapshot_sha256",
        ),
    }
    child_path = claim_dir / f"r{revision:03d}-p7-{retry_id}.yaml"
    return artifact_lineage, child_path


def _is_llm_budget_or_cost_cap(exc: BaseException) -> bool:
    message = str(exc or "").lower()
    return (
        "llm daily budget exceeded" in message
        or "exceeds per-call cap" in message
    )


def _frozen_claim_text(claim: Claim) -> str:
    """Use only claim-frozen text, avoiding duplicate source-span evidence."""
    statement = str(claim.statement or "")
    source_span = str(claim.source_span or "")
    if not source_span or source_span == statement:
        return statement
    return statement + "\n" + source_span


RELATIONSHIP_CLAIM_TYPE_PROMPT_VERSION = "relationship-claim-type-v1"
RELATIONSHIP_CLAIM_TYPE_SCHEMA_VERSION = 1
STATISTICAL_SPEC_PROMPT_VERSION = "statistical-module-spec-v1"
STATISTICAL_SPEC_SCHEMA_VERSION = 1
CATALOG_BINDING_PROMPT_VERSION = "catalog-requirement-v3"
CATALOG_BINDING_SCHEMA_VERSION = 10
IDENTITY_RESOLVER_METHOD = "deterministic_identity_named_key_v6"
IDENTITY_CANONICALIZER_VERSION = "identity-aliases-v3"

# `point_in_time` is the one secondary identity dimension whose REQUIREMENT values
# are routinely boolean artifacts ("True") rather than names of a real alternative
# object. A venue "coinbase" IS a distinct series; a PIT stamp of "True" asserts at
# most point-in-time correctness, which static/settlement series satisfy by
# construction (they are never restated, so the historical value IS the as-known
# value) and revised series do not. So a truthy PIT stamp is reconciled against the
# catalog's closed revision vocabulary rather than compared for raw string equality.
# Everything else stays STRICT: in-vocab values AND unrecognized out-of-vocab text
# ("first_release", "vintage", "market_close") keep exact-match semantics, so an
# unsupported revision-semantics request surfaces (needs_data / needs_review) and is
# never silently bound — this is what keeps the out-of-vocab smuggle closed on this
# axis exactly as venue/currency keep it closed by staying on raw equality.
_PIT_TRUTHY_STAMPS = frozenset({
    "true", "yes", "y", "1", "pit", "point_in_time", "point_in_time_correct",
})
_PIT_FALSY_STAMPS = frozenset({"false", "no", "n", "0"})


def _point_in_time_compatible(required_value: object, catalog_value: object) -> bool:
    """Whether a required point_in_time value is satisfied by a catalog value.

    Inputs are already separator-normalized/canonicalized. A falsy stamp is no
    constraint; a truthy stamp requires a non-restated series (static/settlement);
    any other value (real revision vocabulary or unrecognized text) is strict
    equality so a genuine as-first-published / vintage requirement can never be
    silently bound to a `revised` series.
    """
    required = _separator_normalize(required_value)
    catalog = _separator_normalize(catalog_value)
    if required in _PIT_FALSY_STAMPS:
        return True
    if required in _PIT_TRUTHY_STAMPS:
        return catalog in {"static", "settlement"}
    return required == catalog


def _secondary_dimension_matches(
        dimension: str, required_value: object, catalog_value: object) -> bool:
    """Whether a catalog entry's secondary-dimension value satisfies the requirement.

    point_in_time uses the typed compatibility predicate (a truthy stamp is a
    non-restated requirement, not a literal value); venue/currency stay on exact
    canonical equality so a real alternative object can never be silently bound.
    """
    if dimension == "point_in_time":
        return _point_in_time_compatible(required_value, catalog_value)
    return catalog_value == required_value

_IDENTITY_DIMENSIONS = (
    "entity", "instrument", "field", "frequency", "adjustment", "venue",
    "currency", "point_in_time",
)
_PRIMARY_IDENTITY_DIMENSIONS = ("entity", "instrument", "field", "frequency")
_SECONDARY_IDENTITY_DIMENSIONS = ("venue", "currency", "point_in_time")
_REQUIREMENT_TO_IDENTITY_DIMENSION = {
    "entity": "entity",
    "instrument": "instrument",
    "field": "field",
    "frequency": "frequency",
    "adjustment_roll": "adjustment",
    "venue": "venue",
    "unit_currency": "currency",
    "point_in_time": "point_in_time",
}

# Closed 1:1 aliases only. Unknown values remain their separator-normalized selves
# and therefore miss unless the catalog identity literally uses the same value.
_IDENTITY_ALIASES = {
    "frequency": {
        "1d": "daily", "daily": "daily", "1h": "hourly", "hourly": "hourly",
        "1mo": "monthly", "monthly": "monthly",
        "weekly": "weekly", "1w": "weekly", "1wk": "weekly",
        "quarterly": "quarterly", "annual": "annual", "annually": "annual",
        "yearly": "annual", "1y": "annual", "minute": "minute", "1m": "minute",
        "1min": "minute", "intraday": "intraday", "tick": "tick",
    },
    "adjustment": {
        "total_return_adjusted": "split_div_adj",
        "split_div_adjusted": "split_div_adj",
        "adjusted": "split_div_adj",
        "back_adjusted": "back_adjusted",
        "backwards_adjusted": "back_adjusted",
        "unadjusted": "unadjusted",
        "raw": "unadjusted",
        "none": "none",
    },
    "instrument": {
        # ETFs are the tradeable vehicle for broad-index exposure in this catalog, and no
        # entity currently carries BOTH an index-level and an etf series (only vix_daily and
        # putcall_equity use `index`, both distinct entities), so folding index->etf is
        # collision-free and lets broad-market-timing claims (the LLM tags "the market" as
        # instrument=index) bind to the market ETF. Revisit if a VIX/index ETF (e.g. VXX) is
        # ever added under an entity that also has a native index series.
        "etf": "etf", "index": "etf", "future": "futures_continuous",
        "futures": "futures_continuous",
        "continuous_futures": "futures_continuous", "spot": "spot",
        "perpetual": "perp", "perpetual_swap": "perp", "perp": "perp",
        "option": "option", "options": "option", "swap_funding": "swap_funding",
        "funding": "swap_funding", "government_bond": "government_bond",
        "bond": "government_bond",
    },
    "field": {
        "close": "close", "closing_price": "close", "price": "close",
        "open": "open", "high": "high", "low": "low", "volume": "volume",
        "funding_rate": "funding_rate", "yield": "yield",
        "market_cap": "market_cap", "settle": "settle", "settlement": "settle",
        "vwap": "vwap", "open_interest": "open_interest", "oi": "open_interest",
        "long_liquidation_notional": "long_liquidation_notional",
        "long_liquidations": "long_liquidation_notional",
        "long_liquidation": "long_liquidation_notional",
        "short_liquidation_notional": "short_liquidation_notional",
        "short_liquidations": "short_liquidation_notional",
        "short_liquidation": "short_liquidation_notional",
    },
    "entity": {
        "spdr s&p 500 etf trust": "sp500", "s&p 500": "sp500",
        "sp500": "sp500", "s&p500": "sp500", "s&p 500 index": "sp500",
        "e-mini s&p 500": "sp500", "spx": "sp500", "spy": "sp500",
        # Broad-US-market SINGLE-index references (SPY is the standard proxy). Deliberately
        # excludes CROSS-SECTION references ("universe_stocks", "individual_equities",
        # "us_equity_universe", "US equities (universe unspecified)") — those need a stock
        # panel, not SPY — and hedge strings ("unknown_universe_likely_sp500").
        "us equity market index": "sp500", "the market": "sp500",
        "the stock market": "sp500", "us stock market": "sp500",
        "us equity market": "sp500", "broad market": "sp500",
        "us equity index": "sp500", "broad us equity market": "sp500",
        "bitcoin": "btc", "btc": "btc",
        "ethereum": "eth", "eth": "eth",
        "sol": "sol", "solana": "sol",
        "xrp": "xrp", "ripple": "xrp",
        "avax": "avax", "avalanche": "avax",
        "link": "link", "chainlink": "link",
        "ada": "ada", "cardano": "ada",
        "dot": "dot", "polkadot": "dot",
        "bnb": "bnb", "binance coin": "bnb",
        "doge": "doge", "dogecoin": "doge",
        "ltc": "ltc", "litecoin": "ltc",
        "bch": "bch", "bitcoin cash": "bch",
        "atom": "atom", "cosmos": "atom",
        "near": "near",
        "uni": "uni", "uniswap": "uni",
        "trx": "trx", "tron": "trx",
        "xlm": "xlm", "stellar": "xlm",
        "etc": "etc", "ethereum classic": "etc",
        "fil": "fil", "filecoin": "fil",
        "icp": "icp", "internet computer": "icp",
        "algo": "algo", "algorand": "algo",
        "aave": "aave",
        "shib": "shib", "shiba inu": "shib",
        "nasdaq 100": "nasdaq100", "nasdaq-100": "nasdaq100", "nasdaq100": "nasdaq100",
        "nasdaq 100 index": "nasdaq100", "invesco qqq": "nasdaq100", "qqq": "nasdaq100",
        "gold": "gold", "spdr gold shares": "gold", "gold spot": "gold",
        "spdr gold shares etf": "gold", "gld": "gold",
        "vix": "vix", "cboe volatility index": "vix", "volatility index": "vix",
        "dow 30": "dow30", "dow jones industrial average": "dow30", "djia": "dow30",
        "russell 2000": "russell2000", "russell 2000 index": "russell2000",
        "us 10-year treasury": "us_10y", "10-year treasury": "us_10y",
        "us 10y treasury": "us_10y", "us 10-year treasury yield": "us_10y",
        "us 3-month treasury bill": "us_tbill_3m",
        "3-month t-bill": "us_tbill_3m", "us 3-month t-bill": "us_tbill_3m",
    },
    "venue": {
        "binance": "binance", "okx": "okx", "cme": "cme", "tiingo": "tiingo",
        "fred": "fred",
    },
    "currency": {
        "usd": "usd", "percent": "percent", "index_points": "index_points",
    },
    "point_in_time": {
        "revised": "revised", "static": "static", "settlement": "settlement",
    },
}


def _separator_normalize(value: object) -> str:
    return re.sub(r"[\s\-/]+", "_", str(value or "").strip().lower()).strip("_")


def _normalized_aliases() -> dict[str, dict[str, str]]:
    return {
        dimension: {
            _separator_normalize(alias): _separator_normalize(canonical)
            for alias, canonical in aliases.items()
        }
        for dimension, aliases in _IDENTITY_ALIASES.items()
    }


_NORMALIZED_IDENTITY_ALIASES = _normalized_aliases()
_IDENTITY_ALIAS_MAP_HASH = hashlib.sha256(json.dumps(
    {
        "version": IDENTITY_CANONICALIZER_VERSION,
        "aliases": _NORMALIZED_IDENTITY_ALIASES,
    },
    sort_keys=True,
    separators=(",", ":"),
).encode("utf-8")).hexdigest()

# The resolver is deliberately a metadata-only boundary. Coverage is retained
# solely for the post-identity availability check; it must never participate in
# choosing among identities. Quality, provenance, paths, status, and values stay
# outside the snapshot.
_CATALOG_DESCRIPTOR_KEYS = frozenset({
    "domain", "asset_class", "entity", "underlying", "instrument", "contract_type",
    "symbol", "venue", "session", "field", "unit", "currency", "frequency",
    "calendar", "adjustment", "roll", "continuous_contract", "normalization",
    "point_in_time", "survivorship", "kind", "description", "identity", "coverage",
})
_BINDING_REQUIREMENT_KEYS = (
    "role", "domain", "entity", "instrument", "venue", "field", "unit_currency",
    "frequency", "adjustment_roll", "point_in_time", "required_coverage",
)

_RELATIONSHIP_CLAIM_TYPE_ALLOWLIST = frozenset({
    "descriptive_statistical",
    "predictive_regression",
    "forecast_skill",
    "event_study",
    "factor_spanning",
    "structural_proposition",
    "provided_series_statistic",
    "relationship_signal",
})

RELATIONSHIP_CLAIM_TYPE_SYSTEM = (
    "You classify statistical relationship claims for a falsification engine. "
    "Select exactly one claim_type from the supplied allowlist. Never return a "
    "strategy-family type and never translate the claim into positions or P&L."
)

RELATIONSHIP_CLAIM_TYPE_USER_TMPL = """Select the statistical claim_type that preserves this
relationship claim's stated estimand and test shape.

ALLOWLIST (return exactly one):
- descriptive_statistical
- predictive_regression
- forecast_skill
- event_study
- factor_spanning
- structural_proposition
- provided_series_statistic
- relationship_signal (choose this ONLY when the claim's signal/conditioning event is a RULE
  computed from the claim's own predictor series -- e.g. "after N consecutive up days", a
  threshold crossing, a pattern -- that predictive_regression's fixed X_t->Y_t+h linear form
  cannot express, and the claim is still a forward-looking relationship test, not a strategy
  with positions/PnL. The predictor/eligibility rule is implemented in code and adjudicated by a
  trusted engine that owns the forward outcome, benchmark, and statistic.)

statement: {statement}
mechanism: {mechanism}
scope: {scope}
horizon: {horizon}
target_statistic: {target_statistic}
falsification_condition: {falsification_condition}
source_span: {source_span}
claimed_metric: {claimed_metric}

Output JSON with this exact shape:
{{"claim_type": str, "rationale": str}}
"""


def _now() -> str:
    """Wall-clock seam for deterministic reconstruction characterization."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SPEC_SYSTEM = (
    "You are a research-engine module spec generator. Given a falsifiable claim "
    "extracted from a paper, you produce a ModuleSpec — a precise, implementable "
    "description of how to test the exact claim. If claim_type is "
    "predictive_regression, specify the exact predictor, target, horizon, estimator, "
    "declared statistic, and search grid; do NOT translate it into a trading strategy. "
    "If claim_type is factor_spanning, specify the declared candidate factor, benchmark "
    "factor set, alpha/intercept statistic, and declared search grid; do NOT translate "
    "it into a trading strategy. "
    "If claim_type is relative_sharpe, specify exactly the declared candidate and benchmark "
    "return Series and the in-sample-frozen volatility-match formula; do NOT use the naive "
    "raw-return spread or translate it into a separate trading strategy. "
    "If claim_type is cross_sectional_sort, specify the declared returns panel, "
    "characteristic panel, characteristic, bucket count, rebalance cadence, hold, and "
    "declared search grid; do NOT translate it into a trading overlay. "
    "If claim_type is event_study, specify the declared return series, event calendar, "
    "event window, estimation window, baseline model, optional market series, and "
    "declared search grid; do NOT translate it into a trading strategy. "
    "If claim_type is forecast_skill, specify the declared model forecast series, "
    "realized target series, explicit benchmark forecast series OR declared implied "
    "benchmark (random_walk/historical_mean), squared-loss differential, and declared "
    "search grid; do NOT translate it into a trading strategy. "
    "If claim_type is formulaic_signal, preserve the declared DSL signal string exactly, "
    "declare the traded price series, optional funding_pnl_series, position_map, and "
    "every required input series; do NOT emit Python code. "
    "If claim_type is relationship_signal, specify EXACTLY: predictor (the single series a "
    "generated program will read to compute a causal signal), target (the series the trusted "
    "engine measures the forward outcome from -- the generated program never sees it), horizon "
    "(integer bars ahead), outcome_transform (must be exactly 'simple_return' -- no other value "
    "is supported), statistic ('mean' or 't_stat'), direction ('gt', 'lt', or 'two_sided'), "
    "sampling (must be exactly 'non_overlapping'), and optionally benchmark ('zero' or "
    "'mean_forward_return', default 'zero') and is_oos_boundary (an ISO date, if the claim "
    "declares one). Do NOT specify positions, PnL, costs, capacity, or a trading strategy -- the "
    "program you are specifying computes ONLY a predictor value and an eligibility condition; "
    "the trusted engine computes the forward outcome, benchmark, and statistic on its own. "
    "If claim_type is descriptive_statistical, specify the statistic to compute and its uncertainty; "
    "do NOT translate it into a trading strategy. If claim_type is trading_strategy, "
    "act as a translator, not a co-author: preserve the claim's signal exactly, do "
    "not add unclaimed gates or kill conditions, and choose one explicit conventional "
    "default for any unspecified required parameter. Describe the signal, positions, "
    "PnL, DSR / 3-fold / locked-holdout / fee + slippage + capacity discipline. If "
    "claim_type is structural_proposition, be "
    "honest about what cannot be operationalized. Be concrete: specify the inputs "
    "required (use the data contract vocabulary), the kill criterion, and the "
    "unknowns. State the true required data without assuming what is available; never "
    "fabricate, synthesize, derive, or proxy an input to make the spec runnable. The operator (or an "
    "agent swarm) will implement your spec; vagueness "
    "costs them time. Respond strictly in JSON."
)

TRADING_SPEC_USER_TMPL = """Generate a ModuleSpec for this claim:

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Translator-not-co-author constraints for trading_strategy claims:
- Do NOT add any significance test, data-quality filter, minimum-observation gate, or
  rejection/kill condition that the claim itself does not state. Required cost/fee
  modeling is fine; invented pass/fail gates are not.
- Preserve the claim's exact signal definition. If the claim states an absolute
  directional rule, do not convert it to a cross-sectional, relative-value, ranked,
  demeaned, normalized, or otherwise transformed signal unless the claim says to.
  Likewise, do not convert a relative/ranked claim into an absolute directional rule.
- For any required parameter the claim leaves unspecified (lookback, exit rule, sign
  convention, venue), commit to one conventional default and state it explicitly. Never
  emit a menu of alternatives in one field, and never leave a required field unresolved.
- Data fidelity is part of faithful translation. State the exact input the claim requires
  without assuming availability. Do NOT synthesize, fabricate, derive, blend, or proxy it
  from another series. A faithful-but-data-blocked spec is correct. Each price field is a
  SEPARATE series: if the signal or execution rule uses bar highs, lows, opens, or volume
  (breakouts, ranges, Donchian channels, IBS, stops, gaps), declare EACH used field as its
  own `inputs` item and binding (see the ONE FIELD PER SERIES rule in the binding contract).

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": str (echo or refine the strategy class),
  "strategy_family": {{"components": [str], "method": "single|regime_blend|ensemble|overlay"}},
  "claim_translation": str (how the academic claim becomes a tradeable, falsifiable test),
  "inputs": [str] (list of F7a data contract series names the module needs),
  "signal_logic": str (pseudocode or precise description of how the module computes positions),
  "kill_criterion": str (concrete: which metric thresholds kill the strategy),
  "expected_data_needs": str (window, frequency, granularity),
  "unknowns": [str] (assumptions the operator must verify; data that may not exist; etc.),
  "implementation_notes": str (any non-obvious gotchas the implementer should know)
}}
"""

DESCRIPTIVE_SPEC_USER_TMPL = """Generate a ModuleSpec for this descriptive statistical claim.
The implementation must compute and test the stated statistic directly. Do not invent
entry rules, positions, PnL, Sharpe, or a conditional trading strategy unless the claim
itself explicitly says to trade.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": str (echo or refine the strategy class),
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "descriptive_statistical",
  "claim_translation": str (the exact statistic/hypothesis to test, e.g. unconditional mean + CI),
  "inputs": [str] (list of F7a data contract series names the module needs),
  "statistic_logic": str (precise description of the statistic, sample, uncertainty, and test),
  "signal_logic": str ("descriptive_statistical: compute the statistic directly; no positions/PnL"),
  "kill_criterion": str (concrete: what statistical result fails to replicate the stated claim),
  "expected_data_needs": str (window, frequency, granularity),
  "unknowns": [str] (assumptions the operator must verify; data that may not exist; etc.),
  "implementation_notes": str (any non-obvious gotchas the implementer should know)
}}
"""

STRUCTURAL_SPEC_USER_TMPL = """Generate a ModuleSpec for this structural proposition.
If it cannot be operationalized without inventing a trading strategy, say so plainly
in claim_translation and unknowns.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": str (echo or refine the strategy class),
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "structural_proposition",
  "claim_translation": str (what can and cannot be falsified),
  "inputs": [str] (list of F7a data contract series names the module needs),
  "signal_logic": str ("structural_proposition: cannot create positions unless explicitly claimed"),
  "kill_criterion": str (concrete falsification criterion, or "cannot_operationalize"),
  "expected_data_needs": str (window, frequency, granularity),
  "unknowns": [str] (assumptions the operator must verify; data that may not exist; etc.),
  "implementation_notes": str (any non-obvious gotchas the implementer should know)
}}
"""

PREDICTIVE_REGRESSION_SPEC_USER_TMPL = """Generate a ModuleSpec for this predictive-regression claim.
The implementation must test the declared predictor -> target -> horizon relationship directly. Do not
invent entry rules, positions, PnL, costs, capacity, or a trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "predictive_regression",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "predictive_regression",
  "claim_translation": str (the exact predictor -> target -> horizon relationship to test),
  "inputs": [str, str] (predictor series first, target series second),
  "predictor": str (same as inputs[0]),
  "target": str (same as inputs[1]),
  "horizon": int or str (declared h-ahead target horizon),
  "estimator": str (for v1, single-predictor OLS / covariance-sign test),
  "statistic": str (declared sign, coefficient, t-statistic, R2, MSFE, or equivalent),
  "param_grid": dict (declared search grid; include coins/specs/horizons if the claim declares a search),
  "signal_logic": str ("predictive_regression: align X_t with Y_t+h; no trading overlay"),
  "kill_criterion": str (concrete: OOS/holdout predictive direction or deflated statistic fails),
  "expected_data_needs": str (window, frequency, granularity),
  "unknowns": [str] (assumptions the operator must verify; data that may not exist; etc.),
  "implementation_notes": str (no look-ahead: emit non-overlapping h-sampled rows; fit sign and z-score moments on IS rows whose target timestamps remain in-sample)
}}
"""

FACTOR_SPANNING_SPEC_USER_TMPL = """Generate a ModuleSpec for this factor-spanning claim.
The implementation must test whether the declared candidate factor earns alpha after controlling
for the declared benchmark factor set. Do not invent entry rules, positions, PnL, costs, capacity,
or a trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "factor_spanning",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "factor_spanning",
  "claim_translation": str (candidate factor F regressed on the declared benchmark factors),
  "inputs": [str, ...] (candidate factor first, then benchmark Series),
  "candidate_factor": str (same as inputs[0]),
  "benchmark_set": "capm|ff3|ff5|carhart",
  "benchmark_factors": [str, ...] (same as inputs[1:]),
  "estimator": "multivariate_ols_is_frozen_betas",
  "statistic": "alpha_t_stat",
  "param_grid": dict (declared benchmark sets/candidates tried for deflation),
  "signal_logic": str ("factor_spanning: fit F on benchmarks in-sample only; emit residual alpha series; no trading overlay"),
  "kill_criterion": str (concrete: OOS/holdout residual alpha or deflated statistic fails),
  "expected_data_needs": str (candidate and benchmark factor return Series on a common DatetimeIndex),
  "unknowns": [str] (candidate/benchmark bindings an operator must verify),
  "implementation_notes": str (freeze betas on the in-sample prefix only; never refit on OOS/holdout)
}}
"""

RELATIVE_SHARPE_SPEC_USER_TMPL = """Generate a ModuleSpec for this relative-Sharpe claim.
The implementation must test whether the declared candidate has a higher Sharpe ratio than the
declared benchmark. Do not use candidate minus benchmark: volatility-match the benchmark using
only the in-sample prefix, freeze the ratio, and emit the signed matched spread. Do not invent
entry rules, costs, capacity, or another trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "relative_sharpe",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "relative_sharpe",
  "claim_translation": str (candidate Sharpe compared with benchmark Sharpe),
  "inputs": [str, str] (candidate first, benchmark second; exactly two Series),
  "candidate": str (same as inputs[0]),
  "benchmark": str (same as inputs[1]),
  "estimator": "is_frozen_vol_match",
  "statistic": "sharpe_difference",
  "vol_match_formula": "candidate - (sigma_candidate_is / sigma_benchmark_is) * benchmark",
  "param_grid": dict (declared candidate/benchmark comparisons tried for deflation),
  "signal_logic": str (freeze sigma_candidate/sigma_benchmark on IS; emit the matched spread),
  "kill_criterion": str (concrete: OOS/holdout matched-spread or deflated statistic fails),
  "expected_data_needs": str (candidate and benchmark return Series on a common DatetimeIndex),
  "unknowns": [str] (candidate/benchmark bindings an operator must verify),
  "implementation_notes": str (never compute the vol ratio on OOS/holdout; it is not a position)
}}
"""

CROSS_SECTIONAL_SORT_SPEC_USER_TMPL = """Generate a ModuleSpec for this cross-sectional-sort claim.
The implementation must test the declared characteristic sort directly: sort entities by the
characteristic known at the rebalance date and test the top-minus-bottom spread. Do not invent
entry rules, timing overlays, costs, capacity, or a separate trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "cross_sectional_sort",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "cross_sectional_sort",
  "claim_translation": str (characteristic-sorted top-minus-bottom spread to test),
  "inputs": [] (Series inputs are not used for this claim type),
  "panel_inputs": {{"returns": str or object, "characteristic": str or object}},
  "characteristic": str (declared characteristic C),
  "n_buckets": int (e.g. 10 for deciles, 5 for quintiles),
  "rebalance": str (declared cadence, e.g. "ME"),
  "hold": str (declared holding window, e.g. "1M"),
  "statistic": str (declared mean spread/t-stat/Sharpe or equivalent),
  "param_grid": dict (declared bucket counts / characteristics tried for deflation),
  "signal_logic": str ("cross_sectional_sort: form_factor(returns_panel, characteristic_panel, ...); no trading overlay"),
  "kill_criterion": str (concrete: OOS/holdout spread or deflated statistic fails),
  "expected_data_needs": str (point-in-time characteristic Panel plus survivorship-corrected returns Panel),
  "unknowns": [str] (unconfirmed characteristic/universe/panel bindings),
  "implementation_notes": str (ranking uses only characteristics known at/before rebalance; returns panel must retain delisted entities)
}}
"""

EVENT_STUDY_SPEC_USER_TMPL = """Generate a ModuleSpec for this event-study claim.
The implementation must test cumulative abnormal returns around the declared event dates directly.
Do not invent entry rules, positions, PnL, costs, capacity, or a trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "event_study",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "event_study",
  "claim_translation": str (average CAR around the declared event calendar to test),
  "inputs": [str, ...] (return Series first; market Series second only for market_model baseline),
  "return_series": str (same as inputs[0]),
  "event_calendar": str or object (declared table/path with date_col),
  "window": [int, int] (event-window offsets in trading rows, e.g. [0, 5]),
  "estimation_window": int (pre-event bars used for the baseline),
  "baseline": "mean_adjusted|market_model",
  "market_series": str (required only when baseline is market_model),
  "statistic": "average_car",
  "param_grid": dict (declared windows/baselines tried for deflation),
  "signal_logic": str ("event_study: estimate baseline strictly before each event; emit per-event CAR; no trading overlay"),
  "kill_criterion": str (concrete: OOS/holdout average CAR or deflated statistic fails),
  "expected_data_needs": str (return Series plus declared event calendar table with one date column),
  "unknowns": [str] (unconfirmed event calendar/return-series bindings),
  "implementation_notes": str (no look-ahead: baseline estimation window ends strictly before event date)
}}
"""

FORECAST_SKILL_SPEC_USER_TMPL = """Generate a ModuleSpec for this forecast-skill claim.
The implementation must test whether the declared model forecast beats the declared
benchmark forecast on the declared realized target out-of-sample. Do not invent
entry rules, positions, PnL, costs, capacity, or a trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "forecast_skill",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "forecast_skill",
  "claim_translation": str (model forecast F compared with benchmark B on realized target Y),
  "inputs": [str, str, ...] (model forecast first, target second, explicit benchmark third only when declared),
  "model_forecast": str (same as inputs[0]),
  "target": str (same as inputs[1]),
  "benchmark": str or object (explicit Series OR {{"kind": "implied", "method": "random_walk|historical_mean"}}),
  "loss": "squared_error",
  "statistic": "loss_differential_mean",
  "param_grid": dict (declared models/benchmarks/specs tried for deflation),
  "signal_logic": str ("forecast_skill: emit (B_t-Y_t)^2 - (F_t-Y_t)^2; no trading overlay"),
  "kill_criterion": str (concrete: OOS/holdout loss differential or deflated statistic fails),
  "expected_data_needs": str (forecast and target Series on a common DatetimeIndex),
  "unknowns": [str] (unconfirmed forecast/target/benchmark bindings),
  "implementation_notes": str (constructed benchmarks must be strictly causal: random_walk=Y.shift(1), historical_mean=expanding_mean(Y).shift(1))
}}
"""

FORMULAIC_SIGNAL_SPEC_USER_TMPL = """Generate a ModuleSpec for this formulaic-signal claim.
The implementation must preserve the declared DSL formula exactly and run it through the
trusted formulaic_signal executor. Do not emit Python code or invent entry/exit rules.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "formulaic_signal",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "formulaic_signal",
  "claim_translation": str (formula S_t -> P_t -> one-bar-lagged trade_series return),
  "inputs": [str, ...] (exactly Names(signal) plus trade_series plus funding_pnl_series if declared),
  "trade_series": str (price series traded),
  "signal": str (DSL formula string; preserve exactly),
  "position_map": "sign|zscore_clip",
  "funding_pnl_series": str or null,
  "param_grid": dict (declared formula/grid parameters tried for deflation),
  "signal_logic": str ("formulaic_signal: parse DSL; P_t=position_map(S_t); net_t=P_(t-1)*ret_t - costs; optional funding cash-flow -P_(t-1)*funding_t"),
  "kill_criterion": str (concrete: OOS/holdout net return fails, 3-fold sign stability fails, or deflated statistic fails),
  "expected_data_needs": str (DatetimeIndex Series for each input),
  "unknowns": [str] (unconfirmed data bindings or formula fields),
  "implementation_notes": str (no look-ahead: executor applies one-bar delay exactly once; parser allows only the audited operator table)
}}
"""


RELATIONSHIP_SIGNAL_SPEC_USER_TMPL = """Generate a ModuleSpec for this relationship-signal claim.
The claim's conditioning event/predictor is a RULE (e.g. "after N consecutive up days") that
cannot be expressed as predictive_regression's fixed X_t->Y_t+h linear form. A generated program
will compute ONLY a causal predictor value and an eligibility mask from the predictor series
below; a trusted engine outside that program computes the forward outcome, benchmark, and
statistic from the frozen fields below. Do NOT specify positions, PnL, costs, capacity, or a
trading strategy.

statement: {statement}
mechanism:  {mechanism}
scope:      {scope}
horizon:    {horizon}
strategy_class: {strategy_class}
claim_type: {claim_type}

source_span (verbatim from paper): "{source_span}"
claimed_metric: "{claimed_metric}"

Output JSON with this exact shape:
{{
  "module_id": str (snake_case identifier for the module),
  "strategy_class": "relationship_signal",
  "strategy_family": {{"components": [str], "method": "single"}},
  "claim_type": "relationship_signal",
  "claim_translation": str (the exact predictor rule -> forward outcome relationship to test),
  "inputs": [str] (exactly [predictor, target], in that order),
  "predictor": str (the single series the generated program reads to compute its signal),
  "target": str (the series the trusted engine measures the forward outcome from; the generated
    program never receives this series),
  "horizon": int (declared h-ahead measurement horizon),
  "outcome_transform": "simple_return",
  "statistic": "mean" or "t_stat",
  "direction": "gt", "lt", or "two_sided",
  "sampling": "non_overlapping",
  "benchmark": "zero" or "mean_forward_return" (omit for the default "zero"),
  "is_oos_boundary": str (ISO date, only if the claim declares a frozen IS/OOS split; else omit),
  "signal_logic": str ("relationship_signal: predictor/eligibility rule only; engine owns the
    forward outcome/benchmark/statistic"),
  "kill_criterion": str (concrete: which statistic/threshold falsifies the claim),
  "expected_data_needs": str (window, frequency, granularity),
  "unknowns": [str] (assumptions the operator must verify; data that may not exist; etc.),
  "implementation_notes": str (the generated predictor must use ONLY data at or before each
    decision time and must dropna its own warm-up rows; it never reads the target series)
}}
"""


def classify_claim_type(claim: Claim, source: IngestedSource | None = None) -> str:
    return fidelity_memory.classify_claim_type(claim, source)


def _safe_catalog_descriptor(catalog, name: str) -> dict:
    """Return the resolver-safe descriptor for one catalog key.

    ``describe_brief`` is intentionally not used here: external loaders are free
    to put provenance/coverage prose in it.  A small allowlist makes the blind
    surface auditable and prevents a future loader field from becoming a covert
    outcome or coverage channel.
    """
    raw = {}
    try:
        if hasattr(catalog, "describe"):
            candidate = catalog.describe(name)
            raw = candidate if isinstance(candidate, dict) else {}
    except (AttributeError, TypeError, KeyError, ValueError, OSError):
        # A broken advisory descriptor is not data; fall back to the bare key.
        raw = {}
    out = {"key": str(name), "identity": {}}
    for key in sorted(_CATALOG_DESCRIPTOR_KEYS):
        value = raw.get(key)
        if key == "identity":
            if isinstance(value, dict):
                out["identity"] = {
                    dimension: str(value[dimension]).strip()
                    for dimension in _IDENTITY_DIMENSIONS
                    if isinstance(value.get(dimension), (str, int, float, bool))
                    and str(value[dimension]).strip()
                }
            continue
        if key == "coverage":
            if isinstance(value, (list, tuple)) and len(value) == 2:
                out["coverage"] = [
                    item.isoformat() if hasattr(item, "isoformat") else str(item)
                    for item in value
                ]
            elif isinstance(value, dict):
                coverage = {
                    bound: (
                        item.isoformat() if hasattr(item, "isoformat") else str(item)
                    )
                    for bound in ("start", "end")
                    if (item := value.get(bound)) not in (None, "")
                }
                if coverage:
                    out["coverage"] = coverage
            continue
        if isinstance(value, (str, int, float, bool)) and str(value).strip():
            # A description that states a date range is coverage metadata in
            # disguise.  Omit it rather than asking the model to ignore it.
            if key == "description" and re.search(
                    r"\b(?:coverage|start|end|from|through|since)\b|\b(?:19|20)\d{2}s?",
                    str(value), flags=re.I):
                continue
            out[key] = str(value)
    return out


def _catalog_snapshot() -> dict:
    """Capture the one deterministic resolver snapshot for a generation attempt."""
    try:
        catalog = load_catalog_loader(config.DATA_DIR)
        names = sorted({str(n) for n in catalog.available()}) if hasattr(catalog, "available") else []
        entries = [_safe_catalog_descriptor(catalog, name) for name in names]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, ImportError):
        # An absent/unreadable catalog means the honest request path (empty vocab ->
        # the model can only request_new); it is never a reason to abort spec-gen.
        entries = []
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return {
        "entries": entries,
        "hash": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _catalog_vocab(snapshot: dict | None = None) -> str:
    """Render the frozen, metadata-only catalog snapshot for the LLM prompt."""
    snapshot = _catalog_snapshot() if snapshot is None else snapshot
    lines = []
    for entry in snapshot.get("entries", []):
        parts = [f"key={entry.get('key', '')}"]
        for key in sorted(k for k in entry if k != "key"):
            parts.append(f"{key}={entry[key]}")
        lines.append("  - " + "; ".join(parts))
    return "\n".join(lines)


def _binding_contract() -> str:
    return """\
DATA BINDING CONTRACT (required for every logical data role):
- BIND RAW LEAF SERIES, NEVER COMPUTED QUANTITIES. A ratio (A/B), spread, ADX,
  Efficiency Ratio, breadth aggregate, or any derived signal is COMPUTED in
  `signal_logic` and is NEVER an `inputs` item and NEVER a `data_bindings` entry.
  The raw series it is computed from are the inputs: N raw leaves require exactly N
  ordered `input_N` bindings.
- Return `data_bindings`, one object per `inputs` item and per executable data field
  (`predictor`, `target`, `candidate_factor`, `candidate`, `candidate_series`,
  `strategy`, `strategy_series`, `factor`, `factor_series`, `benchmark_factors`,
  `trade_series`, `funding_pnl_series`, `return_series`, `market_series`,
  `model_forecast`, and a string benchmark, plus every DSL identifier in `signal`).
  Each object has `role`, optional advisory `declared_identifier`, and `requirement`.
- Each binding's `role` is the STRUCTURAL SLOT NAME: `input_0`, `input_1`, ...,
  one per `inputs` item in order, plus the named executable-field roles above
  (and `benchmark_factors_N` / `signal_identifier_<name>` where applicable).
  Each `input_N` role must appear exactly once; N is its 0-based position in `inputs`.
  Put any descriptive name in `declared_identifier`, NEVER in `role`.
  Example: `{"role":"input_0","declared_identifier":"strategy.underlying_price.sp_500",...}`.
- `requirement` is a structured semantic requirement. Fill EVERY dimension the claim
  determines; use `unknown` ONLY when the frozen claim truly does not determine it.
  `entity` and `instrument` are DIFFERENT and must never be swapped:
  * `entity` = the underlying asset / index / rate the claim is ABOUT (a short canonical
    name), e.g. "S&P 500", "Nasdaq 100", "gold", "Bitcoin", "Ethereum", "US 10-year
    Treasury", "VIX". NOT the vehicle, NOT a fund name.
  * `instrument` = the traded/observed FORM. Choose EXACTLY ONE value from:
    etf | index | futures_continuous | spot | perp | swap_funding | government_bond |
    macro_series | market_cap | weather_market | prediction_market.
  * `field` = which raw observed column. Choose EXACTLY ONE from:
    close | open | high | low | volume | funding_rate | open_interest |
    long_liquidation_notional | short_liquidation_notional | yield | market_cap.
    "Liquidations" without a long/short side is underspecified: declare the two raw
    directional fields separately when the rule needs their total or imbalance.
  * `frequency` = choose EXACTLY ONE from: daily | hourly | monthly.
  * `adjustment_roll` = choose EXACTLY ONE from:
    split_div_adj (dividend/split adjusted equities/ETFs) | unadjusted | back_adjusted
    (roll-adjusted continuous futures) | none.
  * `domain`, `venue`, `unit_currency`, `point_in_time` = state if the claim determines
    them, else `unknown`. `required_coverage` = {"start":"YYYY-MM-DD","end":"YYYY-MM-DD"}
    when dates are declared, else `unknown`.
  WORKED EXAMPLE — a claim about an SPY trend strategy: entity="S&P 500",
  instrument="etf", field="close", frequency="daily", adjustment_roll="split_div_adj".
  A claim about the E-mini S&P 500 futures: entity="S&P 500",
  instrument="futures_continuous", field="close". State the exact data the claim requires
  WITHOUT considering what data is available.
- ONE FIELD PER SERIES. There is NO composite OHLC/bar input. Each price field
  (open, high, low, close, volume) is a SEPARATE catalog series. If the signal OR the
  execution rule uses a field beyond close, you MUST add a distinct `inputs` item AND a
  distinct `input_N` binding for EACH used field, identical in every requirement dimension
  except `field`. Declare only the fields the claim actually uses; do NOT declare all of
  OHLCV just because a vendor supplies them.
  WORKED EXAMPLE — Donchian breakout on SPY (long when close exceeds the trailing 20-day
  HIGH, exit below the trailing 20-day LOW): inputs = [spy_close, spy_high, spy_low], with
  three bindings input_0/input_1/input_2, all entity="S&P 500", instrument="etf",
  frequency="daily", adjustment_roll="split_div_adj", differing only in field=
  close/high/low respectively. (If the rule executed at the next OPEN, also add spy_open.)
  WORKED EXAMPLE — IBS mean-reversion, IBS=(Close-Low)/(High-Low): inputs =
  [qqq_close, qqq_high, qqq_low], three bindings differing only in field=close/high/low.
  IBS does NOT use open or volume, so do not declare them.
- WORKED EXAMPLE — ETH/BTC ratio trend, R = close_ETH / close_BTC: inputs =
  [eth_close, btc_close], with TWO bindings: input_0 has entity="Ethereum",
  instrument="perp", field="close", frequency="daily"; input_1 has entity="Bitcoin",
  instrument="perp", field="close", frequency="daily". The ratio R is computed in
  `signal_logic` and is NOT an input or a binding.
- WORKED EXAMPLE — breadth over N assets = fraction above each asset's own moving
  average: N raw close series = N inputs = N `input_N` bindings, one per asset,
  identical in every requirement dimension except `entity`; the breadth aggregate is
  computed in `signal_logic`. `data_bindings` MUST contain exactly len(inputs) input
  bindings even when N is 20+.
- Do NOT emit `outcome`, `catalog_key`, proxy fields, equivalence fields, substitutes,
  or availability guesses. A deterministic resolver outside the model performs the
  only catalog lookup by exact structured identity.
- `data_bindings` is the single source of truth for data identity. Executable
  identifiers are deterministically projected from each structural-role requirement.
  Do not invent an unbound data identifier.
"""


def _nonempty_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _declared_inputs(value, *, minimum: int = 1) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= minimum
        and all(_nonempty_text(item) for item in value)
    )


def _relationship_type_resolution_enabled(use_llm: bool) -> bool:
    """Keep evaluation/offline paths from attempting a provider call."""
    return bool(use_llm and os.environ.get("PENROSE_LLM_API_KEY"))


def _relationship_type_review(claim: Claim, reason: str, claim_type: str = "") -> dict:
    return {
        "reason": reason,
        "claim_kind": str(getattr(claim, "claim_kind", "relationship") or "relationship"),
        "claim_type": str(claim_type or ""),
        "expected_kind": "relationship",
    }


def _llm_relationship_claim_type(claim: Claim, source: IngestedSource) -> tuple[str, dict]:
    """Resolve a fail-open relationship type through the closed statistical allowlist."""
    user = RELATIONSHIP_CLAIM_TYPE_USER_TMPL.format(
        statement=(claim.statement or "")[:600],
        mechanism=(claim.mechanism or "")[:300],
        scope=(claim.scope or "")[:200],
        horizon=(claim.horizon or "")[:80],
        target_statistic=(getattr(claim, "target_statistic", None) or "")[:200],
        falsification_condition=(
            getattr(claim, "falsification_condition", None) or ""
        )[:300],
        source_span=(claim.source_span or "")[:500],
        claimed_metric=(claim.claimed_metric_quote or "")[:200],
    )
    parsed, response = llm.call_json(
        "module_spec_generator",
        [
            {"role": "system", "content": RELATIONSHIP_CLAIM_TYPE_SYSTEM},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )
    claim_type = str(parsed.get("claim_type") or "").strip()
    if claim_type not in _RELATIONSHIP_CLAIM_TYPE_ALLOWLIST:
        raise ValueError(
            "relationship claim-type resolver returned an unsupported type: "
            f"{claim_type or '<missing>'}"
        )
    return claim_type, {
        "method": "llm_allowlist",
        "claim_type": claim_type,
        "model": str(getattr(response, "model", "") or config.DEFAULT_LLM_MODEL),
        "prompt_version": RELATIONSHIP_CLAIM_TYPE_PROMPT_VERSION,
        "schema_version": RELATIONSHIP_CLAIM_TYPE_SCHEMA_VERSION,
    }


def _normalized_spec(spec: dict) -> dict:
    """Freeze a JSON-normalized statistical spec for artifact/replay use."""
    return json.loads(json.dumps(spec, sort_keys=True, default=str))


def _relationship_contract_missing(spec: dict, claim_type: str) -> list[str]:
    """Return missing fields from the allowlisted statistical contract."""
    missing = [
        key for key in ("module_id", "claim_translation", "signal_logic")
        if not _nonempty_text(spec.get(key))
    ]
    if not _declared_inputs(spec.get("inputs")):
        missing.append("inputs")

    if claim_type in {
        "descriptive_statistical", "provided_series_statistic", "structural_proposition",
    }:
        if not _nonempty_text(spec.get("statistic_logic")):
            missing.append("statistic_logic")
    elif claim_type == "predictive_regression":
        for key in ("predictor", "target", "horizon", "estimator", "statistic"):
            if not _nonempty_text(spec.get(key)) and not (
                key == "horizon" and isinstance(spec.get(key), int) and spec.get(key) > 0
            ):
                missing.append(key)
        if not _declared_inputs(spec.get("inputs"), minimum=2):
            missing.append("inputs[2]")
        if not isinstance(spec.get("param_grid"), dict):
            missing.append("param_grid")
    elif claim_type == "factor_spanning":
        for key in ("candidate_factor", "estimator", "statistic"):
            if not _nonempty_text(spec.get(key)):
                missing.append(key)
        if not _declared_inputs(spec.get("inputs"), minimum=2):
            missing.append("inputs[2]")
        if not _declared_inputs(spec.get("benchmark_factors")):
            missing.append("benchmark_factors")
        if not isinstance(spec.get("param_grid"), dict):
            missing.append("param_grid")
    elif claim_type == "event_study":
        if not _nonempty_text(spec.get("return_series")):
            missing.append("return_series")
        calendar = spec.get("event_calendar")
        calendar_ok = _nonempty_text(calendar) or (
            isinstance(calendar, dict)
            and any(_nonempty_text(calendar.get(key)) for key in ("table", "path", "name"))
        )
        if not calendar_ok:
            missing.append("event_calendar")
        window = spec.get("window")
        if not (
            isinstance(window, (list, tuple))
            and len(window) == 2
            and all(isinstance(value, int) for value in window)
        ):
            missing.append("window")
        if not isinstance(spec.get("estimation_window"), int) or spec["estimation_window"] <= 0:
            missing.append("estimation_window")
        if spec.get("baseline") not in {"mean_adjusted", "market_model"}:
            missing.append("baseline")
        if not _nonempty_text(spec.get("statistic")):
            missing.append("statistic")
        if not isinstance(spec.get("param_grid"), dict):
            missing.append("param_grid")
    elif claim_type == "forecast_skill":
        for key in ("model_forecast", "target", "loss", "statistic"):
            if not _nonempty_text(spec.get(key)):
                missing.append(key)
        benchmark = spec.get("benchmark")
        benchmark_ok = _nonempty_text(benchmark) or (
            isinstance(benchmark, dict)
            and benchmark.get("kind") == "implied"
            and benchmark.get("method") in {"random_walk", "historical_mean"}
        )
        if not benchmark_ok:
            missing.append("benchmark")
        if not _declared_inputs(spec.get("inputs"), minimum=2):
            missing.append("inputs[2]")
        if not isinstance(spec.get("param_grid"), dict):
            missing.append("param_grid")
    elif claim_type == "relationship_signal":
        for key in ("predictor", "target", "outcome_transform", "statistic", "direction", "sampling"):
            if not _nonempty_text(spec.get(key)):
                missing.append(key)
        horizon = spec.get("horizon")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            missing.append("horizon")
        if not _declared_inputs(spec.get("predictor_inputs")):
            missing.append("predictor_inputs")
    return list(dict.fromkeys(missing))


# The relationship_signal lane's closed allowlists are owned by the trusted
# relationship_harness (never duplicated here, so the two can't drift). v1 has
# exactly one decision-clock convention; anything else fails closed.
_RELATIONSHIP_SIGNAL_DECISION_CLOCKS = frozenset({"daily_close_at_t"})


def _relationship_signal_allowlist_violation(spec: dict) -> str | None:
    """Return a human-readable reason string if any closed-menu field is out of
    range, else None. Fail closed on anything outside the allowlists (B3b),
    same discipline as the deterministic binding resolver: exact-match-or-refuse."""
    decision_clock = str(spec.get("decision_clock") or "daily_close_at_t")
    if decision_clock not in _RELATIONSHIP_SIGNAL_DECISION_CLOCKS:
        return f"unsupported decision_clock {decision_clock!r} (needs_review: needs_outcome_adapter)"
    transform = spec.get("outcome_transform")
    if transform not in relationship_harness._OUTCOME_TRANSFORMS:
        return f"unsupported outcome_transform {transform!r} (needs_review: needs_outcome_adapter)"
    statistic = spec.get("statistic")
    if statistic not in relationship_harness._STATISTICS:
        return f"unsupported statistic {statistic!r} (needs_review: needs_outcome_adapter)"
    direction = spec.get("direction")
    if direction not in relationship_harness._DIRECTIONS:
        return f"unsupported direction {direction!r} (needs_review: needs_outcome_adapter)"
    sampling = spec.get("sampling")
    if sampling != relationship_harness._SAMPLING:
        return f"unsupported sampling {sampling!r} (needs_review: needs_outcome_adapter)"
    benchmark = spec.get("benchmark", "zero") or "zero"
    if benchmark not in relationship_harness._BENCHMARKS:
        return f"unsupported benchmark {benchmark!r} (needs_review: needs_outcome_adapter)"
    boundary = spec.get("is_oos_boundary")
    if boundary is not None:
        try:
            import pandas as pd

            if pd.isna(pd.Timestamp(boundary)):
                raise ValueError("NaT")
        except (TypeError, ValueError):
            return f"unsupported is_oos_boundary {boundary!r} (needs_review: needs_outcome_adapter)"
    return None


def _apply_relationship_signal_derivations(spec: dict) -> dict:
    """Derive the relationship_signal wiring fields from the LLM/stub spec.

    v1 supports exactly one predictor series (matches the "predictor"/"target"
    roles the deterministic identity resolver already knows how to bind, same
    as predictive_regression -- no new binding-contract roles are introduced).
    decision_clock is a single fixed v1 convention; a claim that does not state
    otherwise gets it by default.
    """
    predictor = str(spec.get("predictor") or "").strip()
    target = str(spec.get("target") or "").strip()
    spec["predictor_inputs"] = [predictor] if predictor else []
    spec["outcome_input"] = target
    spec.setdefault("decision_clock", "daily_close_at_t")
    spec.setdefault("benchmark", "zero")
    spec.setdefault("threshold", 0.0)
    if not _declared_inputs(spec.get("inputs")):
        spec["inputs"] = [name for name in (predictor, target) if name]
    return spec


def relationship_spec_kind_routing(claim: Claim, spec: dict) -> dict | None:
    """B3b: require an operable, complete relationship spec before adjudication."""
    claim_kind = str(getattr(claim, "claim_kind", "strategy") or "strategy")
    if claim_kind != "relationship":
        return None

    claim_type = str(spec.get("claim_type") or "").strip()
    if claim_type not in fidelity_memory.RELATIONSHIP_CLAIM_TYPES:
        return {
            "reason": (
                "generated relationship spec has a strategy or unsupported claim_type: "
                f"{claim_type or '<missing>'}"
            ),
            "claim_kind": claim_kind,
            "claim_type": claim_type,
            "expected_kind": "relationship",
        }

    criterion = str(spec.get("kill_criterion") or "").strip().lower()
    inoperable = (
        not criterion
        or re.match(r"^(?:n\s*/?\s*a|not\s+applicable)\b", criterion) is not None
        or "not a trading strategy" in criterion
        or "not a tradeable strategy" in criterion
        or "cannot_operationalize" in criterion
        or "cannot operationalize" in criterion
        or "inoperable" in criterion
    )
    if inoperable:
        return {
            "reason": (
                "generated relationship spec has an inoperable statistical kill criterion: "
                f"{str(spec.get('kill_criterion') or '')[:160]}"
            ),
            "claim_kind": claim_kind,
            "claim_type": claim_type,
            "expected_kind": "relationship",
        }

    missing = _relationship_contract_missing(spec, claim_type)
    if missing:
        return {
            "reason": (
                "generated relationship spec has an incomplete statistical contract: "
                + ", ".join(missing)
            ),
            "claim_kind": claim_kind,
            "claim_type": claim_type,
            "expected_kind": "relationship",
        }

    if claim_type == "relationship_signal":
        violation = _relationship_signal_allowlist_violation(spec)
        if violation is not None:
            return {
                "reason": f"generated relationship_signal spec is outside the closed contract: {violation}",
                "claim_kind": claim_kind,
                "claim_type": claim_type,
                "expected_kind": "relationship",
            }
    return None


# Backward-compatible private name for narrow callers/tests from the original B3b.
_non_strategy_spec_kind_routing = relationship_spec_kind_routing


def generate_spec(claim: Claim, source: IngestedSource,
                  *, use_llm: bool = True,
                  prior_divergences: list[str] | None = None,
                  model_fix_feedback: list[str] | str | None = None,
                  backend: dict | None = None,
                  generation_attempt: int | None = None,
                  generation_trigger_failure_code: str | None = None,
                  binding_repair_contract: dict | None = None,
                  catalog_snapshot: dict | None = None,
                  allow_degraded_fallback: bool = True,
                  specs_dir: Path | None = None,
                  lineage: dict | None = None) -> dict:
    """Generate a ModuleSpec for a claim. Returns the spec dict + writes YAML to disk.

    The YAML lands at modules/_specs/<claim_id>.yaml. The operator reviews it
    asynchronously and (if accepted) moves it under modules/<module_id>/ and
    implements impl.py — at which point the registry picks it up on the next run.
    """
    claim_id = str(claim.claim_id)
    if (len(claim_id) > 220
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", claim_id) is None
            or claim_id in {".", ".."} or ".." in claim_id):
        raise SpecInvalid("claim_id is unsafe for the authoritative spec archive")
    specs_dir = specs_dir or (config.MODULES / "_specs")
    try:
        specs_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ArtifactWriteFailure(
            "The specification artifact directory could not be prepared.",
            audit_detail={"path": specs_dir, "error": exc},
            cause=exc,
        ) from exc
    artifact_lineage = None
    out_path = specs_dir / f"{claim_id}.yaml"
    if lineage is not None:
        artifact_lineage, out_path = _prepare_artifact_lineage(
            specs_dir, claim_id, lineage
        )

    declaration_routing = fidelity_memory.operator_claim_type_routing(claim)
    if declaration_routing is not None:
        raise SpecKindReviewRequired(declaration_routing)

    operator_declaration = fidelity_memory.operator_claim_type_declaration(claim)
    # A valid operator declaration is authoritative at spec selection too.  In
    # particular, a formula-like phrase must not steal a declared relationship
    # and route it back to a strategy executor.
    embedded_frozen_portfolio = _embedded_frozen_portfolio_spec(claim)
    embedded_formulaic = (
        None if operator_declaration is not None else _embedded_formulaic_signal_spec(claim)
    )
    claim_type = (
        "frozen_portfolio" if embedded_frozen_portfolio is not None else
        "formulaic_signal" if embedded_formulaic is not None else
        classify_claim_type(claim, source)
    )
    claim_type_resolution: dict | None = None
    relationship_fail_open = (
        getattr(claim, "claim_kind", "strategy") == "relationship"
        and embedded_formulaic is None
        and embedded_frozen_portfolio is None
        and claim_type == fidelity_memory.DEFAULT_CLAIM_TYPE
        and not fidelity_memory.confident_strategy_signature(claim, source)
    )
    if relationship_fail_open:
        if not _relationship_type_resolution_enabled(use_llm):
            raise SpecKindReviewRequired(_relationship_type_review(
                claim,
                "relationship claim_type is unresolved and LLM resolution is unavailable offline",
                claim_type,
            ))
        try:
            claim_type, claim_type_resolution = _llm_relationship_claim_type(claim, source)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise SpecKindReviewRequired(_relationship_type_review(
                claim,
                f"relationship claim-type resolver could not select a valid statistical type: "
                f"{redact_operator_detail(exc)}",
                claim_type,
            )) from exc

    if embedded_frozen_portfolio is not None:
        spec = embedded_frozen_portfolio
    elif embedded_formulaic is not None:
        spec = embedded_formulaic
    elif claim_type == "provided_series_statistic":
        # 6g: a mechanical translation, not a creative one -- never touches the LLM, so it
        # can neither invent gates (over-specification, EXP-1) nor fall back to an empty
        # stub (under-specification, EXP-1b). See _provided_series_stat_spec.
        spec = _provided_series_stat_spec(claim, source)
    elif claim_type == "predictive_regression":
        spec = _predictive_regression_spec(claim, source)
    elif claim_type == "factor_spanning":
        spec = _factor_spanning_spec(claim, source)
    elif claim_type == "relative_sharpe":
        spec = _relative_sharpe_spec(claim, source)
    elif claim_type == "cross_sectional_sort":
        spec = _cross_sectional_sort_spec(claim, source)
    elif claim_type == "event_study":
        spec = _event_study_spec(claim, source)
    elif claim_type == "forecast_skill":
        spec = _forecast_skill_spec(claim, source)
    elif claim_type == "formulaic_signal":
        # NOTE: this text-reconstruction path is the exact behavior A1/A2 (confirmation-integrity
        # work order) guard against for confirmation claims -- it is reachable in general (any
        # formulaic-signal-shaped claim without an embedded frozen spec), so it must at least be
        # callable; a prior version referenced a nonexistent `_formulaic_signal_spec` name here.
        spec = _formulaic_spec(claim, source)
    elif not use_llm:
        spec = _stub_spec(claim, source)
    else:
        generation_audit: dict = {}
        try:
            spec = _llm_spec(claim, source, claim_type=claim_type,
                             prior_divergences=prior_divergences,
                             model_fix_feedback=model_fix_feedback,
                             backend=backend,
                             binding_repair_contract=binding_repair_contract,
                             catalog_snapshot=catalog_snapshot)
            generation_audit = dict(
                getattr(spec, "attempt_audit", {}) or {}
            )
        except CatalogBindingValidationFailure as exc:
            generation_audit = dict(exc.attempt_audit)
            if not allow_degraded_fallback:
                raise SpecModelRejected(
                    exc.validation_reason,
                    failure_code=exc.failure_code,
                    attempt_audit=generation_audit,
                    binding_repair_contract=exc.binding_repair_contract,
                ) from exc
            if exc.request_spec is None:
                raise SpecBindingReviewRequired(
                    "catalog binding validation failed and the required data identity "
                    f"could not be frozen: {exc.validation_reason}",
                    attempt_audit=generation_audit,
                ) from exc
            spec = exc.request_spec
        except SpecBindingReviewRequired:
            raise
        except SpecModelRejected as exc:
            if not allow_degraded_fallback:
                raise
            generation_audit = dict(exc.attempt_audit)
            spec = _stub_spec(claim, source)
            spec["_llm_error"] = exc.reason
        except Exception as e:  # noqa: BLE001
            if (
                semantics.is_transient_provider_failure(e)
                or _is_llm_budget_or_cost_cap(e)
            ):
                raise
            # never let spec generation failure block the pipeline — fall back to stub
            spec = _stub_spec(claim, source)
            spec["_llm_error"] = redact_operator_detail(e)
    spec.setdefault("claim_type", claim_type)
    if claim_type_resolution is not None:
        spec["claim_type_resolution"] = claim_type_resolution
    # A frozen portfolio's string family is part of its hash-bound execution
    # declaration.  Cohort accounting can derive its structured view later;
    # replacing the stored literal here would make replay fail its hash check.
    if claim_type != "frozen_portfolio":
        spec["strategy_family"] = declared_strategy_family(
            claim, source, raw=spec.get("strategy_family"))

    if claim_type == "relationship_signal":
        spec = _apply_relationship_signal_derivations(spec)

    if getattr(claim, "claim_kind", "strategy") == "relationship":
        spec = _normalized_spec(spec)

    kind_routing = relationship_spec_kind_routing(claim, spec)
    if kind_routing is not None:
        # Do not archive a misleading strategy-shaped spec.  Reconstruction catches
        # this control signal and commits the canonical needs_kind_review held state.
        raise SpecKindReviewRequired(kind_routing)

    if getattr(claim, "claim_kind", "strategy") == "relationship":
        # This is the only relationship claim-type resolution allowed past B3b.
        # It is persisted in both the spec artifact and later decision/replay claim
        # parameters, so replay never re-queries classification or the LLM.
        setattr(claim, "resolved_claim_type", str(spec["claim_type"]))

    if backend is not None:
        backend_index = int(backend.get("backend_index") or 0)
        resolution = spec.get("data_binding_resolution")
        if isinstance(resolution, dict):
            resolution["provider"] = str(
                backend.get("provider") or "openai_compat"
            )
            resolution["backend_index"] = backend_index
            resolution["generation_lineage"] = {
                "provider": resolution["provider"],
                "resolved_model": str(resolution.get("model") or ""),
                "backend_index": backend_index,
                "generation_attempt": generation_attempt,
                "trigger_failure_code": generation_trigger_failure_code,
            }
        statistical = spec.get("statistical_spec_generation")
        if isinstance(statistical, dict):
            statistical["provider"] = str(
                backend.get("provider") or "openai_compat"
            )
            statistical["backend_index"] = backend_index

    if artifact_lineage is not None:
        spec["artifact_lineage"] = artifact_lineage
    spec["_generated_at"] = _now()
    spec["_claim_id"] = claim.claim_id
    spec["_source_id"] = source.source_id
    spec["_path"] = str(out_path)

    if artifact_lineage is None:
        _write_yaml(out_path, spec)
    else:
        payload = _spec_yaml_text(spec)
        storage.immutable_create(out_path, payload)
        spec["_spec_sha256"] = spec_content_sha256(payload)

    if artifact_lineage is not None:
        generation_audit = dict(locals().get("generation_audit") or {})
        generation_audit["spec_sha256"] = spec["_spec_sha256"]
        return _SpecProposal(
            spec,
            generation_audit,
            spec_sha256=spec["_spec_sha256"],
        )
    if backend is not None:
        generation_audit = dict(locals().get("generation_audit") or {})
        try:
            generation_audit["spec_sha256"] = spec_content_sha256(
                out_path.read_bytes()
            )
        except OSError:
            generation_audit["spec_sha256"] = None
        return _SpecProposal(
            spec,
            generation_audit,
            spec_sha256=generation_audit["spec_sha256"],
        )
    return spec


def _immediate_correction_guidance(prior_divergences: list[str] | None) -> str:
    items = [str(d).strip() for d in (prior_divergences or []) if str(d).strip()]
    if not items:
        return ""
    bullets = "\n".join(f"- {item[:500]}" for item in items[:8])
    return (
        "YOUR PREVIOUS SPEC FOR THIS CLAIM WAS REJECTED AS UNFAITHFUL for these "
        "specific reasons:\n"
        f"{bullets}\n"
        "Produce a corrected spec that FIXES exactly these, WITHOUT introducing any new "
        "divergence. Do not over-correct into a different claim.\n"
    )


def _binding_correction_guidance(
    model_fix_feedback: list[str] | str | None,
) -> str:
    raw_items = (
        [model_fix_feedback]
        if isinstance(model_fix_feedback, str)
        else list(model_fix_feedback or [])
    )
    items = [
        redact_operator_detail(item).strip()[:500]
        for item in raw_items
        if str(item).strip()
    ][:8]
    if not items:
        return ""
    bullets = "\n".join(f"- {item}" for item in items)
    return (
        "THE PREVIOUS MODEL PROPOSAL FAILED THE STRUCTURAL DATA-BINDING CONTRACT:\n"
        f"{bullets}\n"
        "Correct only these structural contract errors. Do not invent catalog keys, "
        "binding outcomes, candidates, descriptors, or provenance.\n"
    )


def _binding_plan(parsed: dict) -> list[tuple[str, str, tuple]]:
    """List every LLM-provided series identity surface before projecting it away."""
    plan: list[tuple[str, str, tuple]] = []
    inputs = parsed.get("inputs", [])
    if inputs is not None:
        if not isinstance(inputs, list) or not all(_nonempty_text(x) for x in inputs):
            raise SpecInvalid("LLM spec inputs must be a list of non-empty identifiers before binding")
        plan.extend((f"input_{i}", str(value).strip(), ("inputs", i))
                    for i, value in enumerate(inputs))
    scalar_fields = (
        "predictor", "target", "candidate_factor", "candidate", "candidate_series",
        "strategy", "strategy_series", "factor", "factor_series", "trade_series",
        "funding_pnl_series", "return_series", "market_series", "model_forecast",
        "benchmark_forecast", "benchmark_series",
    )
    for field in scalar_fields:
        value = parsed.get(field)
        if value is not None and value != "":
            if not _nonempty_text(value):
                raise SpecInvalid(f"LLM spec {field} must be a non-empty identifier before binding")
            plan.append((field, str(value).strip(), (field,)))
    if _nonempty_text(parsed.get("benchmark")):
        plan.append(("benchmark", str(parsed["benchmark"]).strip(), ("benchmark",)))
    factors = parsed.get("benchmark_factors")
    if factors is not None:
        if not isinstance(factors, list) or not all(_nonempty_text(x) for x in factors):
            raise SpecInvalid("LLM spec benchmark_factors must be a list of identifiers before binding")
        plan.extend((f"benchmark_factors_{i}", str(value).strip(), ("benchmark_factors", i))
                    for i, value in enumerate(factors))
    # An event calendar is a data-bearing identity too.  Dict calendar declarations
    # are left to their deterministic builders in Phase 2; a generated string is
    # never allowed to bypass the binding record.
    if _nonempty_text(parsed.get("event_calendar")):
        plan.append(("event_calendar", str(parsed["event_calendar"]).strip(), ("event_calendar",)))
    if _nonempty_text(parsed.get("signal")):
        try:
            from . import formulaic_signal
            names = sorted(formulaic_signal.referenced_names(str(parsed["signal"])))
        except (ValueError, TypeError, SyntaxError) as exc:
            # A malformed DSL cannot hide unbound identifiers: reject rather than bind blind.
            # (FormulaicSignalError subclasses ValueError; ast parsing raises SyntaxError.)
            raise SpecInvalid("LLM formulaic signal could not be parsed before binding") from exc
        for name in names:
            plan.append((f"signal_identifier_{name}", name, ("signal_identifier", name)))
    return plan


def _binding_repair_contract(plan: list[tuple[str, str, tuple]]) -> dict:
    """Freeze only the raw role surface an omission repair is allowed to fill."""
    return {
        "inputs": [
            identifier for _role, identifier, path in plan if path[0] == "inputs"
        ],
        "executable_roles": [
            role for role, _identifier, path in plan if path[0] != "inputs"
        ],
    }


def _data_bindings_incomplete_failure(
        plan: list[tuple[str, str, tuple]], missing_roles: list[str], *,
        reason: str | None = None,
) -> DataBindingsIncomplete:
    contract = _binding_repair_contract(plan)
    return DataBindingsIncomplete(
        input_labels=contract["inputs"],
        executable_roles=contract["executable_roles"],
        missing_roles=missing_roles,
        reason=reason,
    )


def data_bindings_incomplete_feedback(contract: dict | None) -> str:
    """Catalog-blind feedback for the one allowed omitted-binding repair."""
    contract = contract if isinstance(contract, dict) else {}
    inputs = contract.get("inputs")
    missing_roles = contract.get("missing_roles")
    if not isinstance(inputs, list) or not all(_nonempty_text(item) for item in inputs):
        inputs = []
    if not isinstance(missing_roles, list):
        missing_roles = [f"input_{index}" for index in range(len(inputs))]
    labels = ", ".join(str(item).strip() for item in inputs)
    roles = ", ".join(str(item).strip() for item in missing_roles if str(item).strip())
    return (
        "You emitted inputs [" + labels + "] but data_bindings is absent/incomplete"
        + (f" (missing structural roles: {roles})" if roles else "")
        + ". Emit exactly one `input_N` binding per input in order, each with a full "
        "structured requirement; a derived quantity (ratio/ADX/breadth/Efficiency "
        "Ratio) is computed in signal_logic and is never an input or a binding."
    )


def _binding_repair_contract_matches(parsed: dict, contract: dict | None) -> bool:
    if not isinstance(contract, dict):
        return True
    try:
        actual = _binding_repair_contract(_binding_plan(parsed))
    except SpecInvalid:
        return False
    return (
        actual["inputs"] == contract.get("inputs")
        and actual["executable_roles"] == contract.get("executable_roles")
    )


def _canonical_request_key(requirement: dict) -> str:
    """Stable executable placeholder for a structured request_new requirement."""
    payload = json.dumps(requirement, sort_keys=True, separators=(",", ":"))
    return "request_new_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _normalized_requirement(raw, role: str) -> dict:
    if not isinstance(raw, dict):
        raise SpecInvalid(f"data binding {role!r} lacks a structured requirement")
    out = {"role": role}
    for key in _BINDING_REQUIREMENT_KEYS:
        if key == "role":
            continue
        value = raw.get(key)
        if value in (None, ""):
            continue
        if key == "required_coverage" and isinstance(value, (dict, list, tuple)):
            out[key] = json.loads(json.dumps(value, sort_keys=True, default=str))
        elif isinstance(value, (str, int, float, bool)) and str(value).strip():
            out[key] = str(value).strip()
        else:
            raise SpecInvalid(
                f"data binding {role!r} requirement has invalid {key}"
            )
    return out


def _is_unspecified(value: object) -> bool:
    return _separator_normalize(value) in {
        "", "unknown", "unspecified", "not_specified", "n_a", "na", "null",
    }


def _canonical_identity_value(dimension: str, value: object) -> str:
    normalized = _separator_normalize(value)
    return _NORMALIZED_IDENTITY_ALIASES.get(dimension, {}).get(normalized, normalized)


def _entry_identity(entry: dict) -> dict[str, str]:
    raw = entry.get("identity") if isinstance(entry, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {
        dimension: _canonical_identity_value(dimension, raw.get(dimension))
        for dimension in _IDENTITY_DIMENSIONS
        if not _is_unspecified(raw.get(dimension))
    }


def _requirement_identity(requirement: dict) -> tuple[dict[str, str], set[str]]:
    canonical = {}
    explicit = set()
    for requirement_key, dimension in _REQUIREMENT_TO_IDENTITY_DIMENSION.items():
        value = requirement.get(requirement_key)
        if _is_unspecified(value):
            continue
        explicit.add(dimension)
        canonical[dimension] = _canonical_identity_value(dimension, value)
    return canonical, explicit


def _declared_key_matches_requirement_primary_identity(
        identity: dict[str, str], required: dict[str, str],
        explicit: set[str]) -> bool:
    """Whether a declared key can serve this role's specified primary identity."""
    required_entity = required.get("entity")
    return bool(required_entity) and all(
        identity.get(dimension) == required.get(dimension)
        for dimension in _PRIMARY_IDENTITY_DIMENSIONS
        if dimension == "entity" or dimension in explicit
    )


def _iso_date(value: object) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        try:
            return datetime.strptime(text, "%Y-%m-%d").date().isoformat()
        except ValueError:
            return None


# Sentinel: a required_coverage that IS a concrete window but is malformed (inverted
# start>end, unparseable date, wrong type). Distinct from ("","") (windowless/vague -> bind)
# and None (no constraint -> bind). A malformed concrete window routes to needs_review so a
# clerical LLM error surfaces for a human instead of silently binding.
_COVERAGE_MALFORMED = ("__malformed__", "__malformed__")


def _coverage_bounds(value: object) -> tuple[str | None, str | None] | None:
    if value in (None, "") or _is_unspecified(value):
        return None
    if isinstance(value, dict):
        raw_start, raw_end = value.get("start"), value.get("end")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        raw_start, raw_end = value
    elif isinstance(value, str):
        dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", value)
        if not dates:
            # Vague declarations such as "the claim's sample" or "last 5 years" do not
            # create a concrete coverage constraint -> windowless (bind). Only a genuinely
            # malformed CONCRETE window (below) is treated as unverifiable -> needs_review.
            return ("", "")
        raw_start, raw_end = dates[0], dates[-1]
    else:
        return _COVERAGE_MALFORMED
    start = _iso_date(raw_start) if raw_start not in (None, "") else None
    end = _iso_date(raw_end) if raw_end not in (None, "") else None
    unparseable_start = raw_start not in (None, "") and start is None
    unparseable_end = raw_end not in (None, "") and end is None
    if unparseable_start or unparseable_end:
        # An unparseable value that LOOKS like a date attempt (contains a digit, e.g.
        # "2020-13-99") is a clerical error -> malformed -> needs_review. A vague WORD
        # ("inception", "present", "full history") is not a real window -> windowless -> bind.
        date_like = (unparseable_start and re.search(r"\d", str(raw_start))) or (
            unparseable_end and re.search(r"\d", str(raw_end)))
        return _COVERAGE_MALFORMED if date_like else ("", "")
    if start is None and end is None:
        return None
    if start is not None and end is not None and start > end:
        # inverted window (start after end) is a clerical error -> surface for review.
        return _COVERAGE_MALFORMED
    return start, end


def _coverage_resolution(requirement: dict, entry: dict) -> tuple[str, dict]:
    required = _coverage_bounds(requirement.get("required_coverage"))
    if required is None:
        return "not_required", {}
    if required is _COVERAGE_MALFORMED:
        # a malformed CONCRETE window (inverted start>end, unparseable dates, wrong type) is a
        # clerical error -> surface for human review, never silently bind (graceful-failure).
        return "unverifiable", {}
    if required == ("", ""):
        # A stated-but-window-less coverage (e.g. "full available history", "unknown",
        # "last 5 years") is NOT a concrete constraint to fail against -> treat as no
        # constraint and bind. The real power gates (n_trades / min-obs / DSR) in the backtest
        # remain the survival boundary; identity matching (the anti-smuggling core) is
        # untouched. Only a CONCRETE required date window the series lacks routes to needs_data.
        return "not_required", {}
    available = _coverage_bounds(entry.get("coverage"))
    detail = {
        "required_coverage": {
            "start": required[0],
            "end": required[1],
        },
        "available_coverage": entry.get("coverage"),
    }
    if available is None or available == ("", ""):
        return "insufficient", detail
    required_start, required_end = required
    available_start, available_end = available
    if required_start is not None and (
            available_start is None or available_start > required_start):
        return "insufficient", detail
    if required_end is not None and (
            available_end is None or available_end < required_end):
        return "insufficient", detail
    return "satisfied", detail


def _distinguishing_dimensions(matches: list[tuple[str, dict, dict]]) -> list[str]:
    return [
        dimension
        for dimension in _IDENTITY_DIMENSIONS
        if len({identity.get(dimension) for _key, identity, _entry in matches}) > 1
    ]


def _resolve_identity(requirement: dict, snapshot: dict) -> dict:
    """Resolve a frozen semantic requirement by exact structured identity only."""
    if not isinstance(requirement, dict):
        return {
            "outcome": "needs_review",
            "candidates": [],
            "distinguishing_dims": [],
            "reason": "requirement_not_structured",
        }
    required, explicit = _requirement_identity(requirement)
    missing_primary = [
        dimension for dimension in _PRIMARY_IDENTITY_DIMENSIONS
        if dimension not in explicit
    ]
    if missing_primary:
        return {
            "outcome": "needs_review",
            "candidates": [],
            "distinguishing_dims": missing_primary,
            "reason": "underspecified_primary_identity",
        }

    entries = []
    for entry in snapshot.get("entries", []) if isinstance(snapshot, dict) else []:
        if not isinstance(entry, dict) or not _nonempty_text(entry.get("key")):
            continue
        identity = _entry_identity(entry)
        # Missing/partial identity blocks are never exact-match targets.
        if not all(identity.get(dimension) for dimension in _PRIMARY_IDENTITY_DIMENSIONS):
            continue
        entries.append((str(entry["key"]), identity, entry))
    entries.sort(key=lambda item: item[0])

    constrained = list(_PRIMARY_IDENTITY_DIMENSIONS)
    if "adjustment" in explicit:
        constrained.append("adjustment")
    matches = [
        item for item in entries
        if all(item[1].get(dimension) == required.get(dimension)
               for dimension in constrained)
    ]
    if not matches:
        return {"outcome": "request_new", "reason": "no_exact_identity_match"}

    if len(matches) > 1:
        eligible_secondary = [
            dimension for dimension in _SECONDARY_IDENTITY_DIMENSIONS
            if dimension in explicit
            and any(_secondary_dimension_matches(
                        dimension, required.get(dimension), identity.get(dimension))
                    for _key, identity, _entry in matches)
        ]
        if eligible_secondary:
            narrowed = [
                item for item in matches
                if all(_secondary_dimension_matches(
                           dimension, required.get(dimension), item[1].get(dimension))
                       for dimension in eligible_secondary)
            ]
            if narrowed:
                matches = narrowed

    if len(matches) > 1:
        return {
            "outcome": "needs_review",
            "candidates": sorted({key for key, _identity, _entry in matches}),
            "distinguishing_dims": _distinguishing_dimensions(matches),
            "reason": "ambiguous_exact_identity",
        }

    catalog_key, identity, entry = matches[0]
    # Secondary dimensions normally disambiguate competing primary matches.
    # Once only one primary match remains, an explicitly requested secondary
    # value must still agree: a unique wrong venue/currency/PIT is unavailable,
    # not an implicit permission to bind a different object.
    for dimension in _SECONDARY_IDENTITY_DIMENSIONS:
        if (
                dimension in explicit
                and identity.get(dimension)
                and not _secondary_dimension_matches(
                    dimension, required.get(dimension), identity.get(dimension))):
            return {
                "outcome": "request_new",
                "reason": "explicit_secondary_dimension_unavailable",
                "identity_match": catalog_key,
                "dimension": dimension,
            }
    coverage_status, coverage_detail = _coverage_resolution(requirement, entry)
    if coverage_status == "unverifiable":
        return {
            "outcome": "needs_review",
            "candidates": [catalog_key],
            "distinguishing_dims": [],
            "reason": "required_coverage_unverifiable",
        }
    if coverage_status == "insufficient":
        return {
            "outcome": "request_new",
            "reason": "required_coverage_unavailable",
            "identity_match": catalog_key,
            **coverage_detail,
        }
    return {"outcome": "exact_catalog", "catalog_key": catalog_key}


def _token_pattern(value: object) -> re.Pattern[str] | None:
    """Match a separator-normalized token without accepting a token substring."""
    normalized = _separator_normalize(value)
    if not normalized:
        return None
    parts = [re.escape(part) for part in normalized.split("_") if part]
    if not parts:
        return None
    return re.compile(
        r"(?<![A-Za-z0-9_])" + r"[\s_\-/]+".join(parts) + r"(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )


def _literal_catalog_key_pattern(key: str) -> re.Pattern[str]:
    """Match a catalog key verbatim, not a whitespace-separated description."""
    return re.compile(
        r"(?<![A-Za-z0-9_])" + re.escape(key) + r"(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )


def _named_catalog_keys(claim_text: str, snapshot: dict) -> list[dict]:
    """Return claim-text literal catalog keys from this frozen snapshot only."""
    text = str(claim_text or "")
    matches = []
    entries = snapshot.get("entries", []) if isinstance(snapshot, dict) else []
    keys = sorted({
        str(entry["key"])
        for entry in entries
        if isinstance(entry, dict) and _nonempty_text(entry.get("key"))
    })
    for key in keys:
        key_matches = list(_literal_catalog_key_pattern(key).finditer(text))
        if key_matches:
            match = key_matches[0]
            matches.append({
                "key": key,
                "span": [match.start(), match.end()],
                "matched_text": match.group(0),
                "all_spans": [
                    [candidate.start(), candidate.end()] for candidate in key_matches
                ],
            })
    return matches


def _text_has_identity_alias(
        claim_text: str, dimension: str, canonical_value: str,
        *, excluded_spans: list[list[int]] | None = None,
        snapshot: dict | None = None) -> dict | None:
    """Find text evidence for one canonical identity value outside literal keys."""
    excluded_spans = excluded_spans or []
    # Positive grounding is intentionally limited to the closed alias table;
    # snapshot values must not become an open-ended prose vocabulary.
    del snapshot
    aliases = _NORMALIZED_IDENTITY_ALIASES.get(dimension, {})
    candidates = sorted(
        alias for alias, value in aliases.items() if value == canonical_value
    )
    for alias in candidates:
        pattern = _token_pattern(alias)
        if pattern is None:
            continue
        for match in pattern.finditer(str(claim_text or "")):
            span = [match.start(), match.end()]
            if any(span[0] < end and start < span[1] for start, end in excluded_spans):
                continue
            return {"span": span, "matched_text": match.group(0)}
    return None


def _named_key_resolution(
        requirement: dict, snapshot: dict, claim_text: str,
        semantic_resolution: dict, *, all_required_entities: set[str],
        declared_series: object = None, source_text_sha256: str | None = None) -> dict | None:
    """Resolve exact author-declared keys through structured identity checks.

    Literal keys in frozen claim text remain a secondary provenance source for
    older concise claims.  The primary channel is extractor-verified,
    claim-local declared-series evidence.  Neither channel nominates a key:
    snapshot membership and every binding decision remain deterministic here.
    """
    entries_by_key = {
        str(entry["key"]): entry for entry in snapshot.get("entries", [])
        if isinstance(entry, dict) and _nonempty_text(entry.get("key"))
    }
    named_by_key: dict[str, dict] = {}
    if isinstance(declared_series, list):
        for item in declared_series:
            if not isinstance(item, dict):
                continue
            identifier = item.get("identifier")
            quote = item.get("quote")
            if not isinstance(identifier, str) or not isinstance(quote, str):
                continue
            # Claim-local quote provenance is established at construction.
            # Re-assert only snapshot membership and token-boundedness here so
            # malformed persisted claims cannot bind.
            if identifier not in entries_by_key:
                continue
            if _literal_catalog_key_pattern(identifier).search(quote) is None:
                continue
            named_by_key.setdefault(identifier, {
                "key": identifier,
                "identifier": identifier,
                "quote": quote,
                "provenance": "declared_series",
            })
    for item in _named_catalog_keys(claim_text, snapshot):
        named_by_key.setdefault(item["key"], {
            "key": item["key"],
            "identifier": item["key"],
            "quote": item["matched_text"],
            "provenance": "claim_text",
        })
    named = [named_by_key[key] for key in sorted(named_by_key)]
    if not named:
        return None
    required, explicit = _requirement_identity(requirement)
    required_entity = required.get("entity")
    named_with_identity = [
        (
            item,
            entries_by_key[item["key"]],
            _entry_identity(entries_by_key[item["key"]]),
        )
        for item in named
    ]
    eligible = [
        candidate for candidate in named_with_identity
        if _declared_key_matches_requirement_primary_identity(
            candidate[2], required, explicit
        )
    ]
    declared_candidates = sorted({
        item["identifier"] for item, _entry, _identity in eligible
        if item["provenance"] == "declared_series"
    })

    def with_declared_candidates(resolution: dict) -> dict:
        if not declared_candidates:
            return resolution
        return {**resolution, "declared_candidates": declared_candidates}

    semantic_outcome = semantic_resolution.get("outcome")
    semantic_key = str(semantic_resolution.get("catalog_key") or "")

    # A named key rescues a semantic near-miss/request or the dedicated
    # spot/perp grounding hold.  It never bypasses an independently ambiguous
    # or underspecified requirement.  An ambiguous semantic identity with
    # multiple author-declared full-identity matches remains needs_review;
    # label that declared-key ambiguity explicitly without choosing either key.
    if (
            semantic_outcome == "needs_review"
            and semantic_resolution.get("reason")
            != "instrument_ungrounded_among_variants"):
        unbound = sorted({
            item["key"] for item, _entry, identity in named_with_identity
            if identity.get("entity")
            not in all_required_entities
        })
        if unbound:
            return with_declared_candidates({
                "outcome": "needs_review",
                "reason": "named_key_unbound_entity",
                "candidates": unbound,
            })
        if (
                semantic_resolution.get("reason") == "ambiguous_exact_identity"
                and len(eligible) > 1):
            return with_declared_candidates({
                "outcome": "needs_review",
                "reason": "named_key_ambiguous",
                "candidates": [
                    item["key"] for item, _entry, _identity in eligible
                ],
            })
        return with_declared_candidates(dict(semantic_resolution))

    # A clean semantic identity remains authoritative unless an author-named
    # same-role object differs.  A same-entity key for another declared role
    # (for example BTC high while resolving BTC close) is not a contradiction.
    if semantic_outcome == "exact_catalog":
        matching = [item for item, _entry, _identity in eligible]
        if any(item["key"] != semantic_key for item in matching):
            return with_declared_candidates({
                "outcome": "needs_review",
                "reason": "named_key_vs_semantic_conflict",
            })
        same_entity = [
            item for item, _entry, identity in named_with_identity
            if identity.get("entity")
            == required_entity
        ] if required_entity else []
        # A named object for this entity that cannot serve any declared role
        # requirement remains a contradiction.  Do not let a clean semantic
        # result silently ignore an author-declared incompatible series.
        if same_entity and not matching:
            return with_declared_candidates({
                "outcome": "needs_review",
                "reason": "named_key_vs_semantic_conflict",
            })
        unbound = sorted({
            item["key"] for item, _entry, identity in named_with_identity
            if identity.get("entity")
            not in all_required_entities
        })
        if unbound:
            return with_declared_candidates({
                "outcome": "needs_review",
                "reason": "named_key_unbound_entity",
                "candidates": unbound,
            })
        # If it is the same object, preserve the declared provenance and run
        # the structured comparison below.  With no candidate for this role,
        # the clean semantic identity remains the binding.
        if not matching:
            return None

    unbound = sorted({
        item["key"] for item, _entry, identity in named_with_identity
        if identity.get("entity")
        not in all_required_entities
    })
    if unbound:
        return with_declared_candidates({
            "outcome": "needs_review",
            "reason": "named_key_unbound_entity",
            "candidates": unbound,
        })

    if not required_entity:
        return with_declared_candidates({
            "outcome": "needs_review",
            "reason": "named_key_entity_conflict",
        })
    if not eligible:
        return with_declared_candidates({
            "outcome": "needs_review",
            "reason": "named_key_entity_conflict",
        })
    if len(eligible) > 1:
        return with_declared_candidates({
            "outcome": "needs_review",
            "reason": "named_key_ambiguous",
            "candidates": [item["key"] for item, _entry, _identity in eligible],
        })

    evidence, entry, identity = eligible[0]
    compared_dimensions = []
    for dimension in _IDENTITY_DIMENSIONS:
        if dimension not in explicit:
            continue
        derived_value = required[dimension]
        key_value = identity.get(dimension)
        compared_dimensions.append({
            "dimension": dimension,
            "derived": derived_value,
            "key_value": key_value,
        })
        if not key_value or not _secondary_dimension_matches(
                dimension, derived_value, key_value):
            return with_declared_candidates({
                "outcome": "needs_review",
                "reason": "declared_key_requirement_conflict",
                "dimension": dimension,
                "derived": derived_value,
                "key_value": key_value,
                "quote": evidence["quote"],
                "compared_dimensions": compared_dimensions,
            })
    coverage_status, coverage_detail = _coverage_resolution(requirement, entry)
    if coverage_status == "unverifiable":
        return with_declared_candidates({
            "outcome": "needs_review",
            "reason": "required_coverage_unverifiable",
            "candidates": [evidence["key"]],
            "distinguishing_dims": [],
        })
    if coverage_status == "insufficient":
        return with_declared_candidates({
            "outcome": "request_new",
            "reason": "required_coverage_unavailable",
            "identity_match": evidence["key"],
            **coverage_detail,
        })
    return {
        "outcome": "exact_catalog",
        "catalog_key": evidence["key"],
        "binding_basis": "declared_key",
        "named_key_evidence": {
            "identifier": evidence["identifier"],
            "quote": evidence["quote"],
            "source_text_sha256": source_text_sha256 or hashlib.sha256(
                str(claim_text or "").encode("utf-8")
            ).hexdigest(),
            "snapshot_hash": snapshot.get("hash"),
            "compared_dimensions": compared_dimensions,
        },
    }


def _spot_perp_grounding_resolution(
        requirement: dict, snapshot: dict, claim_text: str,
        resolution: dict) -> dict | None:
    """Require text evidence before choosing spot over perp (or vice versa)."""
    if resolution.get("outcome") != "exact_catalog":
        return None
    required, _explicit = _requirement_identity(requirement)
    entity = required.get("entity")
    instrument = required.get("instrument")
    if not entity or instrument not in {"spot", "perp"}:
        return None
    variants = {
        _entry_identity(entry).get("instrument")
        for entry in snapshot.get("entries", []) if isinstance(entry, dict)
        and _entry_identity(entry).get("entity") == entity
    }
    if not {"spot", "perp"}.issubset(variants):
        return None
    if _text_has_identity_alias(claim_text, "instrument", instrument) is not None:
        return None
    return {
        "outcome": "needs_review",
        "reason": "instrument_ungrounded_among_variants",
    }


def _recover_binding_roles(
        plan: list[tuple[str, str, tuple]], raw_bindings: list, *,
        collapsed_redundant_bindings: list[str] | None = None,
        reconciled_input_roles: list[str] | None = None,
        refused_input_slots: list[dict] | None = None,
        ignored_input_bindings: list[dict] | None = None,
        surplus_input_bindings: list[dict] | None = None,
        collapsed_input_bindings: list[dict] | None = None,
        fallback_input_recovery: list[bool] | None = None) -> dict:
    """Match each binding to exactly one structural executable-data slot."""
    expected = {role: (identifier, path) for role, identifier, path in plan}
    if len(expected) != len(plan):
        raise SpecInvalid("LLM spec has duplicate logical data-binding roles")

    input_slots = [
        (role, identifier)
        for role, identifier, path in plan
        if path[0] == "inputs"
    ]
    input_roles = [role for role, _identifier in input_slots]
    input_bindings = []
    named_bindings = []
    for raw in raw_bindings:
        if not isinstance(raw, dict) or not _nonempty_text(raw.get("role")):
            raise SpecInvalid("data_bindings entries require a role")
        raw_role = str(raw["role"]).strip()
        if re.fullmatch(r"input_\d+", raw_role):
            input_bindings.append((raw, raw_role))
        else:
            named_bindings.append((raw, raw_role))

    def requirement_identity(raw: dict, role: str) -> tuple:
        requirement = _normalized_requirement(raw.get("requirement"), role)
        return tuple(
            requirement.get(key)
            for key in _REQUIREMENT_TO_IDENTITY_DIMENSION
        )

    by_role = {}

    if input_slots:
        labels = [raw_role for _raw, raw_role in input_bindings]
        trusted_labels = len(labels) == len(input_roles) and set(labels) == set(input_roles)
        if trusted_labels:
            for raw, raw_role in input_bindings:
                raw["role"] = raw_role
                by_role[raw_role] = raw
        else:
            slot_identifiers = [identifier for _role, identifier in input_slots]
            if len(set(slot_identifiers)) != len(slot_identifiers):
                raise SpecInvalid(
                    "LLM spec input identifiers must be pairwise-distinct for role recovery"
                )
            if fallback_input_recovery is not None:
                fallback_input_recovery.append(True)

            pool = [
                (
                    index,
                    raw,
                    raw_role,
                    str(raw.get("declared_identifier") or "").strip(),
                )
                for index, (raw, raw_role) in enumerate(input_bindings)
            ]
            matched_pool_indexes = set()
            local_collapsed_redundant = []
            local_collapsed = []
            local_refused = []

            for role, identifier in input_slots:
                matches = [
                    item for item in pool
                    if item[3] == identifier
                ]
                matched_pool_indexes.update(item[0] for item in matches)
                refusal_reason = None
                if not matches:
                    refusal_reason = (
                        f"input slot {role!r} (declared {identifier!r}) "
                        "had no matching data binding"
                    )
                else:
                    normalized_matches = [
                        (
                            item,
                            {
                                key: value
                                for key, value in _normalized_requirement(
                                    item[1].get("requirement"), role
                                ).items()
                                if key != "role"
                            },
                        )
                        for item in matches
                    ]
                    full_requirements = {
                        json.dumps(
                            requirement,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        for _item, requirement in normalized_matches
                    }
                    if len(full_requirements) > 1:
                        refusal_reason = (
                            f"input slot {role!r} (declared {identifier!r}) "
                            "had conflicting duplicate data bindings"
                        )
                    else:
                        selected = min(
                            normalized_matches,
                            key=lambda item: (
                                item[0][2],
                                json.dumps(
                                    item[1],
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                            ),
                        )[0]
                        raw, _raw_role = selected[1], selected[2]
                        raw["role"] = role
                        by_role[role] = raw
                        if reconciled_input_roles is not None:
                            reconciled_input_roles.append(role)
                        if len(matches) > 1:
                            local_collapsed.append({
                                "role": role,
                                "declared_identifier": identifier,
                                "collapsed_count": len(matches) - 1,
                            })
                            selected_index = selected[0]
                            local_collapsed_redundant.extend(
                                item[2] for item in matches
                                if item[0] != selected_index
                            )

                if refusal_reason is not None:
                    requirement = {
                        key: role if key == "role" else "unknown"
                        for key in _BINDING_REQUIREMENT_KEYS
                    }
                    by_role[role] = {
                        "role": role,
                        "declared_identifier": identifier,
                        "requirement": requirement,
                    }
                    local_refused.append({
                        "role": role,
                        "declared_identifier": identifier,
                        "reason": refusal_reason,
                    })

            local_ignored = [
                {
                    "role": raw_role,
                    "declared_identifier": declared_identifier or None,
                }
                for index, _raw, raw_role, declared_identifier in pool
                if index not in matched_pool_indexes
            ]
            local_surplus = [
                raw
                for index, raw, _raw_role, _declared_identifier in pool
                if index not in matched_pool_indexes
            ]
            if collapsed_redundant_bindings is not None:
                collapsed_redundant_bindings.extend(
                    sorted(local_collapsed_redundant)
                )
            if refused_input_slots is not None:
                refused_input_slots.extend(sorted(
                    local_refused,
                    key=lambda item: (
                        item["role"],
                        item["declared_identifier"],
                        item["reason"],
                    ),
                ))
            if ignored_input_bindings is not None:
                ignored_input_bindings.extend(sorted(
                    local_ignored,
                    key=lambda item: (
                        item["role"],
                        item["declared_identifier"] or "",
                    ),
                ))
            if surplus_input_bindings is not None:
                # Sorted for parity with ignored_input_bindings above; the consumer
                # re-sorts by resolved catalog_key, so this is presentation-only and
                # order can never affect promotion output.
                surplus_input_bindings.extend(sorted(
                    local_surplus,
                    key=lambda raw: (
                        str(raw.get("role") or ""),
                        str(raw.get("declared_identifier") or ""),
                    ),
                ))
            if collapsed_input_bindings is not None:
                collapsed_input_bindings.extend(sorted(
                    local_collapsed,
                    key=lambda item: (
                        item["role"],
                        item["declared_identifier"],
                        item["collapsed_count"],
                    ),
                ))

        # Two distinct input slots must not carry the SAME specified requirement
        # identity (that would silently resolve both slots to one series). Entirely
        # unknown identities are exempt: they cannot resolve to a real catalog series
        # (they route to needs_review), so multiple refused inputs are legitimate at
        # this guard and block together downstream. Specified collisions are still
        # caught, both here and by the post-resolution exact-catalog-key guard below.
        specified_identities = [
            identity
            for role in input_roles
            for identity in (requirement_identity(by_role[role], role),)
            if any(value not in (None, "", "unknown") for value in identity)
        ]
        if len(set(specified_identities)) != len(specified_identities):
            raise SpecInvalid(
                "distinct input slots require pairwise-distinct requirement identities"
            )
    elif input_bindings:
        # With no structural input slots, retain the prior unknown-role fallback
        # behavior; an input-looking label cannot create a slot by itself.
        for raw, raw_role in input_bindings:
            declared_identifier = str(raw.get("declared_identifier") or "").strip()
            matching_roles = [
                role for role, (identifier, _path) in expected.items()
                if role not in by_role and identifier == declared_identifier
            ]
            if len(matching_roles) != 1:
                raise SpecInvalid(f"unexpected or duplicate data binding role: {raw_role!r}")
            role = matching_roles[0]
            raw["role"] = role
            by_role[role] = raw

    for raw, raw_role in named_bindings:
        declared_identifier = str(raw.get("declared_identifier") or "").strip()
        if raw_role in expected:
            role = raw_role
            if role in by_role:
                # A second binding for an already-mapped named role collapses ONLY when
                # it carries the same resolved requirement identity (a redundant restatement
                # -- e.g. a signal formula that references `close` more than once, so the LLM
                # emits signal_identifier_close twice). A duplicate that would resolve to a
                # DIFFERENT identity is a genuine conflict and still fails closed: we cannot
                # know which requirement the role should carry.
                if requirement_identity(by_role[role], role) == requirement_identity(raw, raw_role):
                    if collapsed_redundant_bindings is not None:
                        collapsed_redundant_bindings.append(raw_role)
                    continue
                raise SpecInvalid(f"unexpected or duplicate data binding role: {raw_role!r}")
        else:
            matching_roles = [
                role for role, (identifier, path) in expected.items()
                if path[0] != "inputs"
                and role not in by_role
                and identifier == declared_identifier
            ]
            if len(matching_roles) != 1:
                identity = requirement_identity(raw, raw_role)
                redundant_input = any(
                    expected[mapped_role][1][0] == "inputs"
                    and declared_identifier
                    and str(mapped.get("declared_identifier") or "").strip()
                    == declared_identifier
                    and requirement_identity(mapped, mapped_role) == identity
                    for mapped_role, mapped in by_role.items()
                )
                if redundant_input:
                    if collapsed_redundant_bindings is not None:
                        collapsed_redundant_bindings.append(raw_role)
                    continue
                raise SpecInvalid(f"unexpected or duplicate data binding role: {raw_role!r}")
            role = matching_roles[0]
        raw["role"] = role
        by_role[role] = raw
    if set(by_role) != set(expected):
        missing = sorted(set(expected) - set(by_role))
        raise _data_bindings_incomplete_failure(plan, missing)
    return by_role


def _required_declared_catalog_keys(
        claim_data_provenance: dict | None, entries_by_key: dict[str, dict],
) -> list[str]:
    """Return verified declared keys that the claim presents as required inputs.

    The optional marker is honored for externally supplied claims so an explicit
    alternative, mention, or optional series cannot inflate the coverage floor.
    The caller applies the conservative legacy no-marker policy before treating
    these candidates as the structural coverage floor.
    """
    declared = (claim_data_provenance or {}).get("declared_series")
    if not isinstance(declared, list):
        return []
    excluded_usage = {"alternative", "alternatives", "mention", "mentioned", "optional"}
    keys = set()
    for item in declared:
        if not isinstance(item, dict):
            continue
        identifier = item.get("identifier")
        usage = str(item.get("usage") or "").strip().lower()
        if item.get("required") is False or usage in excluded_usage:
            continue
        if isinstance(identifier, str) and identifier in entries_by_key:
            keys.add(identifier)
    return sorted(keys)


def _role_stripped_requirement_identity(binding: dict) -> str:
    """One stable identity for a resolved input, independent of slot aliases."""
    catalog_key = binding.get("catalog_key")
    if catalog_key:
        return "catalog:" + str(catalog_key)
    requirement = {
        key: value for key, value in (binding.get("requirement") or {}).items()
        if key != "role"
    }
    canonical, _explicit = _requirement_identity(requirement)
    return "requirement:" + json.dumps(
        canonical, sort_keys=True, separators=(",", ":")
    )


def _validate_declared_series_coverage(
        plan: list[tuple[str, str, tuple]], by_role: dict[str, dict],
        entries_by_key: dict[str, dict], claim_data_provenance: dict | None,
) -> dict:
    """Prevent a composite model input from replacing declared scalar series."""
    input_roles = [role for role, _identifier, path in plan if path[0] == "inputs"]
    declared_candidates = _required_declared_catalog_keys(
        claim_data_provenance, entries_by_key
    )
    # Retain both sides of the binding comparison even when the multi-entity
    # coverage guard is inapplicable.  The bounded omission-repair path uses
    # this deterministic audit surface to require exact declared-key equality;
    # it must not inherit this guard's intentional same-entity ambiguity.
    resolved_input_keys = sorted({
        str(by_role[role]["catalog_key"])
        for role in input_roles
        if by_role[role].get("catalog_key") is not None
    })
    if not input_roles:
        return {
            "status": "exempt_no_scalar_input_roles",
            "required_declared_keys": declared_candidates,
            "resolved_input_keys": resolved_input_keys,
        }
    if not declared_candidates:
        return {
            "status": "not_applicable",
            "required_declared_keys": [],
            "resolved_input_keys": resolved_input_keys,
        }
    raw_declarations = (claim_data_provenance or {}).get("declared_series")
    explicitly_required = any(
        isinstance(item, dict)
        and (item.get("required") is True or str(item.get("usage") or "").lower() == "required")
        for item in (raw_declarations if isinstance(raw_declarations, list) else [])
    )
    declared_entities = {
        _entry_identity(entries_by_key[key]).get("entity")
        for key in declared_candidates
    }
    # Legacy extracted declarations have no usage marker.  In that representation
    # a one-underlying list is ambiguous between required fields and alternatives;
    # leave that established ambiguity on the normal binding-review path.  A
    # multi-underlying declaration is a scalar multi-input claim and cannot be
    # collapsed into a synthetic joined entity.
    if not explicitly_required and len(declared_entities - {None, ""}) < 2:
        return {
            "status": "not_applicable",
            "required_declared_keys": declared_candidates,
            "resolved_input_keys": resolved_input_keys,
        }
    # Once a declaration is structurally required, every verified declared key
    # stays in the coverage floor.  An input requirement that omits an entity
    # cannot turn that entity into an unrelated alternative: alternatives,
    # mentions, and optional declarations were excluded above explicitly.
    declared_keys = declared_candidates
    identities = sorted({_role_stripped_requirement_identity(by_role[role])
                         for role in input_roles})
    resolved_keys = set(resolved_input_keys)
    missing_keys = sorted(set(declared_keys) - resolved_keys)
    if len(identities) < len(declared_keys) or missing_keys:
        raise DeclaredSeriesCoverageMismatch(
            declared_keys=declared_keys,
            resolved_identities=identities,
            missing_keys=missing_keys,
            # A declared catalog key that lacks a matching scalar input is the
            # constituent collapsed into a synthetic composite (if any).
            collapsed_identifiers=missing_keys,
        )
    return {
        "status": "covered",
        "required_declared_keys": declared_keys,
        "resolved_input_keys": resolved_input_keys,
        "distinct_input_identities": identities,
    }


def _validate_and_project_bindings(
        parsed: dict, snapshot: dict, response, *,
        claim_type: str | None = None, claim_text: str = "",
        claim_data_provenance: dict | None = None,
        source_text_sha256: str | None = None) -> dict:
    """Resolve LLM requirements and derive all executable identifiers.

    LLM-emitted outcomes and catalog keys are ignored. Only the frozen structured
    requirement reaches the exact-identity resolver. This construction-time
    projection is never applied to an archived spec during replay.
    """
    plan = _binding_plan(parsed)
    raw_bindings = parsed.get("data_bindings")
    if not isinstance(raw_bindings, list) or not raw_bindings:
        raise _data_bindings_incomplete_failure(
            plan, [role for role, _identifier, _path in plan],
            reason="LLM spec lacks required data_bindings list",
        )
    collapsed_redundant_bindings = []
    reconciled_input_roles = []
    refused_input_slots = []
    ignored_input_bindings = []
    surplus_input_bindings = []
    collapsed_input_bindings = []
    fallback_input_recovery = []
    raw_by_role = _recover_binding_roles(
        plan,
        raw_bindings,
        collapsed_redundant_bindings=collapsed_redundant_bindings,
        reconciled_input_roles=reconciled_input_roles,
        refused_input_slots=refused_input_slots,
        ignored_input_bindings=ignored_input_bindings,
        surplus_input_bindings=surplus_input_bindings,
        collapsed_input_bindings=collapsed_input_bindings,
        fallback_input_recovery=fallback_input_recovery,
    )
    by_role = {}
    entries_by_key = {
        str(entry["key"]): entry for entry in snapshot.get("entries", [])
        if isinstance(entry, dict) and _nonempty_text(entry.get("key"))
    }
    normalized_requirements = {
        role: _normalized_requirement(raw_by_role[role].get("requirement"), role)
        for role, _executable_identifier, _path in plan
    }
    all_required_entities = {
        required["entity"]
        for requirement in normalized_requirements.values()
        for required, _explicit in [_requirement_identity(requirement)]
        if required.get("entity")
    }
    for role, executable_identifier, _path in plan:
        raw = raw_by_role[role]
        declared_identifier = str(raw.get("declared_identifier") or "").strip() or None
        requirement = normalized_requirements[role]
        semantic_resolution = _resolve_identity(requirement, snapshot)
        grounding = _spot_perp_grounding_resolution(
            requirement, snapshot, claim_text, semantic_resolution
        )
        if grounding is not None:
            semantic_resolution = grounding
        resolution = _named_key_resolution(
            requirement,
            snapshot,
            claim_text,
            semantic_resolution,
            all_required_entities=all_required_entities,
            declared_series=(claim_data_provenance or {}).get("declared_series"),
            source_text_sha256=source_text_sha256,
        ) or semantic_resolution
        outcome = resolution["outcome"]
        catalog_key = resolution.get("catalog_key")
        resolved_key = (
            str(catalog_key) if outcome == "exact_catalog"
            else _canonical_request_key(requirement)
        )
        descriptor = (
            dict(entries_by_key[str(catalog_key)])
            if outcome == "exact_catalog" and str(catalog_key) in entries_by_key
            else None
        )
        by_role[role] = {
            "role": role,
            "declared_identifier": declared_identifier,
            "requirement": requirement,
            "outcome": outcome,
            "catalog_key": catalog_key if outcome == "exact_catalog" else None,
            "request_key": resolved_key if outcome != "exact_catalog" else None,
            "candidates": list(resolution.get("candidates") or []),
            "distinguishing_dims": list(resolution.get("distinguishing_dims") or []),
            "resolution_reason": resolution.get("reason"),
            "identity_match": resolution.get("identity_match"),
            "catalog_descriptor": descriptor,
            "binding_basis": resolution.get("binding_basis") or (
                "semantic_identity" if outcome == "exact_catalog" else None
            ),
        }
        if resolution.get("named_key_evidence") is not None:
            by_role[role]["named_key_evidence"] = resolution["named_key_evidence"]
        if resolution.get("declared_candidates") is not None:
            by_role[role]["declared_candidates"] = resolution["declared_candidates"]
        if resolution.get("dimension") is not None:
            by_role[role]["conflict_dimension"] = resolution["dimension"]
        if resolution.get("derived") is not None:
            by_role[role]["conflict_derived"] = resolution["derived"]
        if "key_value" in resolution:
            by_role[role]["conflict_key_value"] = resolution["key_value"]
        if resolution.get("quote") is not None:
            by_role[role]["conflict_quote"] = resolution["quote"]
        if resolution.get("compared_dimensions") is not None:
            by_role[role]["compared_dimensions"] = resolution["compared_dimensions"]
    recovery_reasons = {
        item["role"]: item["reason"] for item in refused_input_slots
    }
    for role, reason in recovery_reasons.items():
        by_role[role]["binding_recovery_reason"] = reason

    blocking_reasons = [item["reason"] for item in refused_input_slots]
    fallback_used = bool(fallback_input_recovery)
    if (
        fallback_used
        and str(claim_type or parsed.get("claim_type") or "").strip()
        == "relationship_signal"
    ):
        def resolved_identity(role: str) -> tuple[str, str] | None:
            binding = by_role.get(role)
            if not isinstance(binding, dict):
                return None
            outcome = str(binding.get("outcome") or "")
            catalog_key = binding.get("catalog_key")
            if catalog_key:
                # Exact-catalog keys are already role-independent (they name the
                # series), so two aliases for one series compare equal.
                return outcome, "catalog:" + str(catalog_key)
            # For non-exact outcomes the request_key is derived from the FULL
            # requirement, which carries the binding's `role` -- so input_1 and
            # target would hash differently even for the SAME uncatalogued series.
            # Compare on the role-independent structured identity instead, so an
            # alias pair for one series is coherent and routes as request_new/
            # needs_data rather than being spuriously flipped to needs_review.
            requirement = {
                key: value
                for key, value in (binding.get("requirement") or {}).items()
                if key != "role"
            }
            canonical, _explicit = _requirement_identity(requirement)
            if not canonical and not outcome:
                return None
            return outcome, "identity:" + json.dumps(
                canonical, sort_keys=True, separators=(",", ":")
            )

        predictor_identity = resolved_identity("predictor")
        target_identity = resolved_identity("target")
        alias_violations = []
        if resolved_identity("input_0") != predictor_identity:
            alias_violations.append(
                "input_0 does not resolve to the same catalog identity/key as predictor"
            )
        if resolved_identity("input_1") != target_identity:
            alias_violations.append(
                "input_1 does not resolve to the same catalog identity/key as target"
            )
        if predictor_identity is None or predictor_identity == target_identity:
            alias_violations.append(
                "predictor and target do not resolve to distinct catalog identities/keys"
            )
        if alias_violations:
            alias_reason = (
                "relationship_signal fallback alias coherence failed: "
                + "; ".join(alias_violations)
            )
            blocking_reasons.append(alias_reason)
            for role in ("input_0", "input_1"):
                binding = by_role.get(role)
                if not isinstance(binding, dict):
                    continue
                binding["outcome"] = "needs_review"
                binding["catalog_key"] = None
                binding["request_key"] = _canonical_request_key(
                    binding["requirement"]
                )
                binding["resolution_reason"] = (
                    "relationship_signal_fallback_alias_incoherent"
                )
                binding["binding_recovery_reason"] = alias_reason
                binding["catalog_descriptor"] = None

    if blocking_reasons:
        # A refused structural input blocks the whole claim. In particular, do not
        # let an independent request_new binding take precedence over needs_review.
        for binding in by_role.values():
            if binding.get("outcome") == "request_new":
                binding["outcome"] = "needs_review"
                binding["resolution_reason"] = "claim_blocked_by_input_binding_refusal"
    declared_series_coverage = _validate_declared_series_coverage(
        plan, by_role, entries_by_key, claim_data_provenance
    )
    resolved_input_keys = {}
    for role, _executable_identifier, path in plan:
        if path[0] != "inputs":
            continue
        catalog_key = by_role[role]["catalog_key"]
        if catalog_key is None:
            continue
        if catalog_key in resolved_input_keys:
            raise SpecInvalid(
                "distinct input slots resolved to the same exact catalog key"
            )
        resolved_input_keys[catalog_key] = role
    projected = dict(parsed)
    projected_inputs = [by_role[f"input_{i}"]["catalog_key"] or by_role[f"input_{i}"]["request_key"]
                        for i in range(len(parsed.get("inputs") or []))]
    # Scalar/list executable surfaces are projected from the same frozen bindings.
    for role, _identifier, path in plan:
        value = by_role[role]["catalog_key"] or by_role[role]["request_key"]
        if path[0] == "inputs":
            continue
        if path[0] == "benchmark_factors":
            factors = list(projected.get("benchmark_factors") or [])
            factors[path[1]] = value
            projected["benchmark_factors"] = factors
        elif path[0] == "signal_identifier":
            # Signal rewriting happens below after every identifier is known.
            pass
        else:
            projected[path[0]] = value
        if value not in projected_inputs:
            projected_inputs.append(value)
    projected["inputs"] = projected_inputs
    promoted_input_bindings = []
    effective_claim_type = str(
        claim_type or parsed.get("claim_type") or ""
    ).strip()
    if effective_claim_type == "trading_strategy" and surplus_input_bindings:
        exact_surplus = []
        for raw in surplus_input_bindings:
            original_role = str(raw.get("role") or "").strip()
            declared_identifier = (
                str(raw.get("declared_identifier") or "").strip() or None
            )
            try:
                requirement = _normalized_requirement(
                    raw.get("requirement"), original_role
                )
            except SpecInvalid:
                # Surplus bindings were historically fail-soft. A malformed one
                # remains ignored; only a structured exact match can add an input.
                continue
            resolution = _resolve_identity(requirement, snapshot)
            if resolution.get("outcome") != "exact_catalog":
                continue
            exact_surplus.append({
                "role": original_role,
                "declared_identifier": declared_identifier,
                "catalog_key": str(resolution["catalog_key"]),
                "requirement": requirement,
            })
        exact_surplus.sort(key=lambda item: (
            item["catalog_key"],
            item["role"],
            item["declared_identifier"] or "",
            json.dumps(item["requirement"], sort_keys=True, separators=(",", ":")),
        ))
        for promotion in exact_surplus:
            catalog_key = promotion["catalog_key"]
            if catalog_key in projected_inputs:
                continue
            projected_inputs.append(catalog_key)
            promoted_input_bindings.append(promotion)
            ignored_record = {
                "role": promotion["role"],
                "declared_identifier": promotion["declared_identifier"],
            }
            if ignored_record in ignored_input_bindings:
                ignored_input_bindings.remove(ignored_record)
        projected["inputs"] = projected_inputs
    # Formula identifiers are an executable surface even though they are embedded
    # in text. Rewrite the old executable references to their authoritative binding
    # resolutions, using longest-first whole-identifier replacement.
    if _nonempty_text(projected.get("signal")):
        replacements = {
            identifier: by_role[role]["catalog_key"] or by_role[role]["request_key"]
            for role, identifier, path in plan if path[0] == "signal_identifier"
        }
        signal = str(projected["signal"])
        for old, new in sorted(replacements.items(), key=lambda item: -len(item[0])):
            signal = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, signal)
        projected["signal"] = signal
    projected["data_binding_resolution"] = {
        "schema_version": CATALOG_BINDING_SCHEMA_VERSION,
        "prompt_version": CATALOG_BINDING_PROMPT_VERSION,
        "schema": IDENTITY_RESOLVER_METHOD,
        "resolver_method": IDENTITY_RESOLVER_METHOD,
        "model": str(getattr(response, "model", "") or config.DEFAULT_LLM_MODEL),
        "catalog_snapshot_hash": snapshot["hash"],
        "alias_map_hash": _IDENTITY_ALIAS_MAP_HASH,
        "canonicalizer_version": IDENTITY_CANONICALIZER_VERSION,
        "proxy_bound": False,
        "declared_series_coverage": declared_series_coverage,
        "bindings": [by_role[role] for role, _identifier, _path in plan],
    }
    if collapsed_redundant_bindings:
        projected["data_binding_resolution"]["collapsed_redundant_bindings"] = (
            collapsed_redundant_bindings
        )
    if reconciled_input_roles:
        projected["data_binding_resolution"]["reconciled_input_roles"] = (
            reconciled_input_roles
        )
    if fallback_used:
        projected["data_binding_resolution"]["input_role_recovery_fallback"] = True
    if refused_input_slots:
        projected["data_binding_resolution"]["refused_input_slots"] = (
            refused_input_slots
        )
    if ignored_input_bindings:
        projected["data_binding_resolution"]["ignored_input_bindings"] = (
            ignored_input_bindings
        )
    if promoted_input_bindings:
        projected["data_binding_resolution"]["promoted_input_bindings"] = (
            promoted_input_bindings
        )
    if collapsed_input_bindings:
        projected["data_binding_resolution"]["collapsed_input_bindings"] = (
            collapsed_input_bindings
        )
    if blocking_reasons:
        projected["binding_validation_failure"] = {
            "routing": "needs_review",
            "reason": "; ".join(sorted(set(blocking_reasons))),
        }
    projected.pop("data_bindings", None)
    return projected


def _request_projection_after_binding_failure(
        parsed: dict, snapshot: dict, response, cause: SpecInvalid) -> dict | None:
    """Freeze unknown requirements when structural binding output is absent.

    Structural disagreement (missing/duplicate roles or malformed requirements)
    returns ``None`` because the required identity cannot be determined safely. A
    wholly absent binding list is frozen as unknown requirements, which the resolver
    routes to needs_review. LLM outcome/key fields are never inspected here.
    """
    fallback = copy.deepcopy(parsed)
    try:
        plan = _binding_plan(fallback)
    except SpecInvalid:
        return None
    expected = {role: identifier for role, identifier, _path in plan}
    raw_bindings = fallback.get("data_bindings")
    if raw_bindings is None or raw_bindings == []:
        raw_bindings = []
        for role, identifier, _path in plan:
            requirement = {
                key: role if key == "role" else "unknown"
                for key in _BINDING_REQUIREMENT_KEYS
            }
            raw_bindings.append({
                "role": role,
                "declared_identifier": identifier,
                "requirement": requirement,
            })
        fallback["data_bindings"] = raw_bindings
    if not isinstance(raw_bindings, list) or len(raw_bindings) != len(expected):
        return None
    try:
        recovered = _recover_binding_roles(plan, raw_bindings)
    except SpecInvalid:
        return None
    for role, raw in recovered.items():
        try:
            _normalized_requirement(raw.get("requirement"), role)
        except SpecInvalid:
            return None
    try:
        projected = _validate_and_project_bindings(fallback, snapshot, response)
    except SpecInvalid:
        return None
    projected["binding_validation_failure"] = {
        "routing": "needs_review",
        "reason": redact_operator_detail(cause),
    }
    return projected


def _finalize_llm_spec(parsed: dict, response, source: IngestedSource,
                       claim_type: str) -> dict:
    """Apply non-binding ModuleSpec defaults after a binding decision is frozen."""
    required = ["module_id", "strategy_class", "strategy_family", "claim_translation", "inputs",
                "signal_logic", "kill_criterion", "unknowns"]
    for key in required:
        if key not in parsed:
            parsed[key] = "" if key not in {"inputs", "unknowns"} else []
    llm_claim_type = parsed.get("claim_type")
    if llm_claim_type and llm_claim_type != claim_type:
        print(f"[penrose] spec LLM proposed claim_type={llm_claim_type!r}; "
              f"keeping deterministic {claim_type!r}")
    parsed["claim_type"] = claim_type
    parsed["version"] = CATALOG_BINDING_SCHEMA_VERSION
    parsed["status"] = "spec-only"
    parsed["source"] = source.source_id
    return parsed


def _base_prompt(claim: Claim, source: IngestedSource, claim_type: str,
                 prior_divergences: list[str] | None = None,
                 model_fix_feedback: list[str] | str | None = None,
                 catalog_snapshot: dict | None = None) -> str:
    tmpl = {
        "descriptive_statistical": DESCRIPTIVE_SPEC_USER_TMPL,
        "structural_proposition": STRUCTURAL_SPEC_USER_TMPL,
        "predictive_regression": PREDICTIVE_REGRESSION_SPEC_USER_TMPL,
        "factor_spanning": FACTOR_SPANNING_SPEC_USER_TMPL,
        "relative_sharpe": RELATIVE_SHARPE_SPEC_USER_TMPL,
        "cross_sectional_sort": CROSS_SECTIONAL_SORT_SPEC_USER_TMPL,
        "event_study": EVENT_STUDY_SPEC_USER_TMPL,
        "forecast_skill": FORECAST_SKILL_SPEC_USER_TMPL,
        "formulaic_signal": FORMULAIC_SIGNAL_SPEC_USER_TMPL,
        "relationship_signal": RELATIONSHIP_SIGNAL_SPEC_USER_TMPL,
    }.get(claim_type, TRADING_SPEC_USER_TMPL)
    user = tmpl.format(
        statement=claim.statement[:600],
        mechanism=(claim.mechanism or "")[:300],
        scope=(claim.scope or "")[:200],
        horizon=(claim.horizon or "")[:80],
        strategy_class=claim.applicable_strategy_class or "unspecified",
        claim_type=claim_type,
        source_span=claim.source_span[:400],
        claimed_metric=(claim.claimed_metric_quote or "")[:200],
    )
    guidance = fidelity_memory.rejection_guidance(
        claim.applicable_strategy_class or "unspecified", claim_type)
    if guidance:
        user = guidance + "\n" + user
    correction = _immediate_correction_guidance(prior_divergences)
    if correction:
        user = correction + "\n" + user
    binding_correction = _binding_correction_guidance(model_fix_feedback)
    if binding_correction:
        user = binding_correction + "\n" + user
    # Requirement extraction is intentionally catalog-blind. The frozen snapshot
    # is passed only to the deterministic resolver after the model returns.
    del catalog_snapshot
    user = user + "\n\n" + _binding_contract()
    return user


def _llm_spec(claim: Claim, source: IngestedSource, *, claim_type: str | None = None,
              prior_divergences: list[str] | None = None,
              model_fix_feedback: list[str] | str | None = None,
              backend: dict | None = None,
              binding_repair_contract: dict | None = None,
              catalog_snapshot: dict | None = None) -> dict:
    claim_type = claim_type or classify_claim_type(claim)
    # Exactly one snapshot is captured for this generation attempt. It is never
    # exposed to the model and is used only by the post-call identity resolver.
    snapshot = catalog_snapshot if catalog_snapshot is not None else _catalog_snapshot()
    user = _base_prompt(
        claim, source, claim_type, prior_divergences=prior_divergences,
        model_fix_feedback=model_fix_feedback,
        catalog_snapshot=snapshot,
    )
    messages = [
        {"role": "system", "content": SPEC_SYSTEM},
        {"role": "user", "content": user},
    ]
    prompt_sha256 = hashlib.sha256(
        (SPEC_SYSTEM + "\0" + user).encode("utf-8")
    ).hexdigest()
    attempt_audit = {
        "prompt_sha256": prompt_sha256,
        "response_sha256": None,
        "catalog_snapshot_hash": snapshot.get("hash"),
        "prompt_version": CATALOG_BINDING_PROMPT_VERSION,
        "binding_schema_version": CATALOG_BINDING_SCHEMA_VERSION,
        "model": None,
        "failure_code": None,
    }
    call_kwargs = {"temperature": 0.1}
    if backend is not None:
        call_kwargs["backend"] = backend
    try:
        parsed, response = llm.call_json(
            "module_spec_generator",
            messages,
            **call_kwargs,
        )
    except RuntimeError as exc:
        if _is_llm_budget_or_cost_cap(exc):
            raise
        attempt_audit["failure_code"] = "model_response_error"
        raise SpecModelRejected(
            exc,
            failure_code="model_response_error",
            attempt_audit=attempt_audit,
        ) from exc
    response_text = getattr(response, "text", None)
    if response_text is not None:
        attempt_audit["response_sha256"] = hashlib.sha256(
            str(response_text).encode("utf-8")
        ).hexdigest()
    attempt_audit["model"] = str(
        getattr(response, "model", "")
        or (backend or {}).get("model")
        or config.DEFAULT_LLM_MODEL
    )
    if not isinstance(parsed, dict):
        attempt_audit["failure_code"] = "non_object_json"
        raise SpecModelRejected(
            "module spec LLM returned a non-object response",
            failure_code="non_object_json",
            attempt_audit=attempt_audit,
        )
    if not _binding_repair_contract_matches(parsed, binding_repair_contract):
        cause = DataBindingsRepairChangedInputSet(binding_repair_contract or {})
        attempt_audit["failure_code"] = cause.failure_code
        raise CatalogBindingValidationFailure(
            cause,
            None,
            attempt_audit=attempt_audit,
        ) from cause
    try:
        parsed = _validate_and_project_bindings(
            parsed,
            snapshot,
            response,
            claim_type=claim_type,
            claim_text=_frozen_claim_text(claim),
            claim_data_provenance=getattr(claim, "data_provenance", {}) or {},
            source_text_sha256=source.text_sha256,
        )
    except SpecInvalid as exc:
        request_spec = _request_projection_after_binding_failure(
            parsed, snapshot, response, exc
        )
        if request_spec is not None:
            request_spec = _finalize_llm_spec(
                request_spec, response, source, claim_type
            )
        attempt_audit["failure_code"] = str(
            getattr(exc, "failure_code", "binding_invalid")
        )
        raise CatalogBindingValidationFailure(
            exc,
            request_spec,
            attempt_audit=attempt_audit,
        ) from exc
    binding_failure = parsed.get("binding_validation_failure")
    if (
        isinstance(binding_failure, dict)
        and binding_failure.get("routing") == "needs_review"
    ):
        reason = str(
            binding_failure.get("reason")
            or "catalog binding identity requires review"
        )
        request_spec = _finalize_llm_spec(
            parsed, response, source, claim_type
        )
        attempt_audit["failure_code"] = "binding_invalid"
        cause = SpecInvalid(reason)
        raise CatalogBindingValidationFailure(
            cause,
            request_spec,
            attempt_audit=attempt_audit,
        ) from cause
    # Audit D-4 (2026-07-05): claim_type is a GATE-SELECTION switch (fidelity override +
    # variable-coverage skip). It must come ONLY from the deterministic classifier —
    # never from the LLM's spec JSON, which an over-eager model could set to
    # provided_series_statistic and loosen two gates at once. Log any disagreement.
    parsed = _finalize_llm_spec(parsed, response, source, claim_type)
    # Version only newly LLM-generated bound specs.  Existing YAML is never
    # normalized/upgraded on replay, so its archived bytes remain authoritative.
    if getattr(claim, "claim_kind", "strategy") == "relationship":
        parsed["statistical_spec_generation"] = {
            "model": str(getattr(response, "model", "") or config.DEFAULT_LLM_MODEL),
            "prompt_version": STATISTICAL_SPEC_PROMPT_VERSION,
            "schema_version": STATISTICAL_SPEC_SCHEMA_VERSION,
        }
    if backend is not None:
        backend_index = int(backend.get("backend_index") or 0)
        resolution = parsed.get("data_binding_resolution")
        if isinstance(resolution, dict):
            resolution["provider"] = str(
                backend.get("provider") or "openai_compat"
            )
            resolution["backend_index"] = backend_index
        statistical = parsed.get("statistical_spec_generation")
        if isinstance(statistical, dict):
            statistical["provider"] = str(
                backend.get("provider") or "openai_compat"
            )
            statistical["backend_index"] = backend_index
        return _SpecProposal(parsed, attempt_audit)
    return parsed


_BUCKET_WORDS = [
    (r"\bdecile(?:s)?\b|\btop\s+10%\b|\bbottom\s+10%\b", 10),
    (r"\bvigintile(?:s)?\b|\btop\s+5%\b|\bbottom\s+5%\b", 20),
    (r"\boctile(?:s)?\b", 8),
    (r"\bsextile(?:s)?\b", 6),
    (r"\bquintile(?:s)?\b|\btop\s+20%\b|\bbottom\s+20%\b", 5),
    (r"\bquartile(?:s)?\b|\btop\s+25%\b|\bbottom\s+25%\b", 4),
    (r"\btercile(?:s)?\b|\btertile(?:s)?\b|\btop\s+third\b|\bbottom\s+third\b", 3),
]


def _claimed_bucket_count(text: str) -> int | None:
    """The bucket scheme the claim EXPLICITLY names, or None if it names none (so silence never triggers a
    substitution rejection in the fidelity correspondence check)."""
    low = str(text or "").lower()
    for pat, n in _BUCKET_WORDS:
        if re.search(pat, low):
            return n
    m = re.search(r"\b(\d+)\s+(?:bucket|portfolio|group|fractile)s?\b", low)
    if m:
        try:
            return max(2, int(m.group(1)))
        except ValueError:
            pass
    return None


def _claimed_rebalance(text: str) -> str | None:
    """The rebalance cadence the claim EXPLICITLY names, or None if silent."""
    low = str(text or "").lower()
    if re.search(r"\bmonthly\b|\beach\s+month\b", low):
        return "ME"
    if re.search(r"\bquarterly\b|\beach\s+quarter\b", low):
        return "QE"
    if re.search(r"\bannually\b|\byearly\b|\beach\s+year\b|\bannual\s+rebalanc", low):
        return "YE"
    if re.search(r"\bweekly\b|\beach\s+week\b", low):
        return "W"
    if re.search(r"\bdaily\b|\beach\s+day\b", low):
        return "D"
    return None


def _claimed_event_window(text: str) -> tuple[int, int] | None:
    """Return the event window explicitly named by the claim, or None if silent."""
    low = str(text or "").lower()
    for pat in (
        r"\[\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\]\s*(?:day|days)?\s*window",
        r"window\s*\[\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\]",
        r"\bevent\s+window\s*(?:of|=|:)?\s*\[\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\]",
    ):
        m = re.search(pat, low)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            if start <= end:
                return start, end
    m = re.search(r"\b(?:over|during)\s+(?:the\s+)?(\d+)\s*(?:day|trading[- ]day)s?\s+after\b", low)
    if m:
        return 0, max(0, int(m.group(1)) - 1)
    return None


def _claimed_baseline(text: str) -> str | None:
    """Return the baseline explicitly named by the claim, or None if silent."""
    low = str(text or "").lower()
    if re.search(r"\bmarket[- ]model\b|\bmarket\s+adjusted\b|\bcapm[- ]adjusted\b", low):
        return "market_model"
    if re.search(r"\bmean[- ]adjusted\b|\bconstant[- ]mean\b|\bhistorical\s+mean\b", low):
        return "mean_adjusted"
    return None


def _forecast_benchmark_method(text: str) -> str:
    low = str(text or "").lower()
    if re.search(r"\bhistorical\s+mean\b|\bexpanding\s+mean\b", low):
        return "historical_mean"
    if re.search(r"\brandom[- ]walk\b|\bnaive\b|\bpersistence\b|\blast\s+value\b", low):
        return "random_walk"
    return ""


def _stub_spec(claim: Claim, source: IngestedSource) -> dict:
    claim_type = classify_claim_type(claim)
    if claim_type == "descriptive_statistical":
        translation = (
            "OFFLINE STUB — operator must compute and test the descriptive statistic "
            "stated by the claim directly. Re-run with PENROSE_LLM_API_KEY set to get "
            "an LLM-generated translation."
        )
        signal_logic = "descriptive_statistical: compute the stated statistic directly; no positions/PnL."
        kill_criterion = "The stated statistic does not replicate with appropriate uncertainty bounds."
    elif claim_type == "structural_proposition":
        translation = "OFFLINE STUB — operator must determine whether this structural proposition is operationalizable."
        signal_logic = "structural_proposition: cannot create positions unless explicitly claimed."
        kill_criterion = "cannot_operationalize unless a direct falsification test is specified"
    else:
        translation = (
            "OFFLINE STUB — operator must translate this claim to a tradeable test. "
            "Re-run with PENROSE_LLM_API_KEY set to get an LLM-generated translation."
        )
        signal_logic = "OFFLINE STUB — not generated."
        kill_criterion = "OOS DSR/PSR < 0.90 OR 3-fold sign-unstable OR edge_t < 1.0"
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": claim.applicable_strategy_class or "unspecified",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": claim_type,
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": translation,
        "inputs": [],
        "signal_logic": signal_logic,
        "kill_criterion": kill_criterion,
        "unknowns": ["auto-generated stub spec; operator review required"],
        "_llm_mode": "stub",
    }


def _spec_yaml_text(spec: dict) -> str:
    # strip internal keys starting with _ for the YAML body; keep _path separate
    body = {k: v for k, v in spec.items() if not k.startswith("_")}
    header = (
        f"# auto-generated ModuleSpec (F10) — review and implement\n"
        f"# claim: {spec.get('_claim_id', '?')} · source: {spec.get('_source_id', '?')}\n"
        f"# generated: {spec.get('_generated_at', '?')}\n\n"
    )
    return header + yaml.safe_dump(body, sort_keys=False, default_flow_style=False)


def _write_yaml(path: Path, spec: dict) -> None:
    try:
        path.write_text(_spec_yaml_text(spec))
    except OSError as exc:
        raise ArtifactWriteFailure(
            "The specification artifact could not be written.",
            audit_detail={"path": path, "error": exc},
            cause=exc,
        ) from exc
