"""Deterministic executor for an exactly declared frozen portfolio.

This is deliberately a dark, opt-in executor in Slice 1.  It has no dispatch
registration: callers must construct it from an embedded, canonical spec.
"""
from __future__ import annotations

import math
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ..commons import sha256_json


ANN = 252
EWMAC_SPEEDS = ((8, 32), (16, 64), (32, 128), (64, 256))
FORECAST_CLIP = 2.0
# Increment whenever a reviewed executor primitive changes.  It is committed
# into canonical_spec so a replay cannot run altered primitives under an old
# frozen_spec_hash.
REVIEWED_PRIMITIVE_SET_VERSION = 1
VOL_WIN = 32
VOL_TARGET = 0.15
MAX_LEV = 4.0
RET_CLIP = 0.5
RULE_CLASSES = frozenset({"ewmac_set", "buy_and_hold"})
LINEAGE_STATUSES = frozenset({"preregistered", "public_source", "research_ledger", "unknown"})
SEARCH_SOURCES = frozenset({"claimant", "research_ledger"})
VERIFIABLE_WEIGHT_RULES = frozenset({"equal_weight"})

# Referee-owned, deterministic adverse probes.  These constants are not part
# of a frozen declaration and callers cannot select a subset or alter them.
BATTERY_VERSION = 1
BATTERY_START_JITTER_BARS = (21, 63, 126)
BATTERY_COST_MULTIPLIER = 1.5
BATTERY_LAG_PLUS_ONE = 1

# The payload is a deliberate Gate-0 seam.  Narrative/provenance and derived
# inputs stay outside this immutable execution-and-semantics commitment.
HASH_FIELDS = (
    "schema_version", "reviewed_primitive_set_version", "strategy_class", "strategy_family", "legs", "combination",
    "missing_instrument", "rebalance", "risk_scaling", "data_convention", "costs",
    "calendar", "data_cutoff", "benchmark_metric", "risk_free_leg",
    "selection_lineage", "search",
    # ``freeze`` is deliberately absent from schema-v1 canonical payloads.  That
    # preserves the published v1 acceptance hashes while making the v2
    # chronology commitment part of the frozen declaration.
    "freeze",
)
_REQUIRED_FIELDS = frozenset(field for field in HASH_FIELDS if field not in {
    "reviewed_primitive_set_version", "benchmark_metric", "risk_free_leg", "freeze",
})
_NARRATIVE_FIELDS = frozenset({"provenance", "notes", "source_span", "derived_inputs", "inputs"})
# These are generated artifact-envelope annotations, not claimant declaration
# keys.  They never enter the canonical payload and are needed for replaying a
# persisted generated spec through the same executor.
_ARTIFACT_METADATA_FIELDS = frozenset({
    "_path", "_claim_id", "_source_id", "_generated_at",
})
_DERIVED_HASH_FIELDS = frozenset({"reviewed_primitive_set_version"})
_ALLOWED_TOP_LEVEL = _REQUIRED_FIELDS | {"claim_type", "benchmark_metric", "risk_free_leg", "frozen_spec_hash", "freeze"} | _NARRATIVE_FIELDS | _ARTIFACT_METADATA_FIELDS | _DERIVED_HASH_FIELDS
FREEZE_EVIDENCE_TIERS = frozenset({
    "preregistered", "public_source", "research_ledger", "unknown",
})


class FrozenPortfolioError(ValueError):
    """A frozen portfolio declaration is incomplete or invalid."""


def _finite_number(value: Any, path: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrozenPortfolioError(f"{path} must be a finite JSON number")
    out = float(value)
    if not math.isfinite(out) or (positive and out <= 0.0):
        raise FrozenPortfolioError(f"{path} must be a finite{' positive' if positive else ''} number")
    return out


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FrozenPortfolioError(f"{path} must be non-empty text")
    return value.strip()


def _mapping(value: Any, path: str, keys: set[str]) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise FrozenPortfolioError(f"{path} must contain exactly {sorted(keys)}")
    return value


def _date(value: Any, path: str) -> str:
    text = _text(value, path)
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise FrozenPortfolioError(f"{path} must be YYYY-MM-DD") from exc


def _optional_sha256(value: Any, path: str) -> str:
    text = _text(value, path)
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise FrozenPortfolioError(f"{path} must be a lower-case SHA-256 digest")
    return text


def _normalize_freeze(value: Any, *, cutoff_end: str, design_end: str) -> dict:
    """Normalize the v2 chronology commitment without inventing evidence.

    No freeze declaration is intentionally represented as the weakest tier,
    rather than inferred from an artifact mtime or a local clock.  It remains
    executable but cannot enter confirmation admission.
    """
    if value is None:
        return {
            "evidence_tier": "unknown", "freeze_ref": "unknown",
            "freeze_date": None, "holdout": None,
        }
    freeze = _mapping(value, "freeze", {
        "evidence_tier", "freeze_ref", "freeze_date", "holdout",
    })
    tier = freeze["evidence_tier"]
    if tier not in FREEZE_EVIDENCE_TIERS:
        raise FrozenPortfolioError("freeze.evidence_tier is not a reviewed enum")
    ref = _text(freeze["freeze_ref"], "freeze.freeze_ref")
    raw_holdout = freeze["holdout"]
    if raw_holdout is None:
        if tier != "unknown":
            raise FrozenPortfolioError("freeze.holdout is required for a survival-qualifying tier")
        holdout = None
    else:
        raw = _mapping(raw_holdout, "freeze.holdout", {"start", "end"})
        start = _date(raw["start"], "freeze.holdout.start")
        end = _date(raw["end"], "freeze.holdout.end")
        if start > end:
            raise FrozenPortfolioError("freeze.holdout.start must be on or before freeze.holdout.end")
        if cutoff_end > start:
            raise FrozenPortfolioError("data_cutoff.end must be on or before freeze.holdout.start")
        if design_end > start:
            raise FrozenPortfolioError("selection_lineage.design_window.end must be on or before freeze.holdout.start")
        holdout = {"start": start, "end": end}
    if freeze["freeze_date"] is None:
        if tier != "unknown":
            raise FrozenPortfolioError("freeze.freeze_date is required for a survival-qualifying tier")
        freeze_date = None
    else:
        freeze_date = _date(freeze["freeze_date"], "freeze.freeze_date")
        if holdout is not None and freeze_date > holdout["start"]:
            raise FrozenPortfolioError("freeze.freeze_date must be on or before freeze.holdout.start")
    return {"evidence_tier": tier, "freeze_ref": ref,
            "freeze_date": freeze_date, "holdout": holdout}


def _normalize_legs(value: Any) -> list[dict]:
    if not isinstance(value, list) or len(value) < 2:
        raise FrozenPortfolioError("legs must be an ordered list with at least two legs")
    out: list[dict] = []
    leg_ids: set[str] = set()
    keys: set[str] = set()
    for index, raw in enumerate(value):
        leg = _mapping(raw, f"legs[{index}]", {"leg_id", "catalog_key", "reviewed_rule_class", "weight"})
        leg_id = _text(leg["leg_id"], f"legs[{index}].leg_id")
        catalog_key = _text(leg["catalog_key"], f"legs[{index}].catalog_key")
        rule = _text(leg["reviewed_rule_class"], f"legs[{index}].reviewed_rule_class")
        if rule not in RULE_CLASSES:
            raise FrozenPortfolioError(f"legs[{index}].reviewed_rule_class is not reviewed")
        if leg_id in leg_ids or catalog_key in keys:
            raise FrozenPortfolioError("legs must have unique leg_id and catalog_key values")
        leg_ids.add(leg_id)
        keys.add(catalog_key)
        out.append({
            "leg_id": leg_id,
            "catalog_key": catalog_key,
            "reviewed_rule_class": rule,
            "weight": _finite_number(leg["weight"], f"legs[{index}].weight"),
        })
    return out


def _normalize_v2_lineage(value: Any, cutoff_end: str, legs: list[dict]) -> tuple[dict, list[str]]:
    """Validate v2 provenance without deriving a universe or any weight."""
    if not isinstance(value, dict):
        raise FrozenPortfolioError("selection_lineage must be an object")
    base = {"status", "universe_rule", "weights_provenance", "design_window"}
    status = value.get("status")
    if status not in LINEAGE_STATUSES:
        raise FrozenPortfolioError("selection_lineage.status is not a reviewed enum")
    evidence_field = {
        "preregistered": "registry_receipt",
        "public_source": "freeze_ref",
        "research_ledger": "ledger_hash",
        "unknown": None,
    }[status]
    expected = base | ({evidence_field} if evidence_field else set())
    if set(value) != expected:
        if evidence_field and set(value) == base:
            raise FrozenPortfolioError(f"selection_lineage.{evidence_field} is required for status {status}")
        raise FrozenPortfolioError(f"selection_lineage must contain exactly {sorted(expected)}")
    normalized: dict[str, Any] = {"status": status}
    if evidence_field:
        normalized[evidence_field] = _text(value[evidence_field], f"selection_lineage.{evidence_field}")

    universe = _mapping(value["universe_rule"], "selection_lineage.universe_rule", {"kind", "rule"}) \
        if isinstance(value.get("universe_rule"), dict) and value["universe_rule"].get("kind") == "ex_ante_rule" \
        else _mapping(value["universe_rule"], "selection_lineage.universe_rule", {"kind"})
    if universe["kind"] == "ex_ante_rule":
        normalized["universe_rule"] = {"kind": "ex_ante_rule", "rule": _text(universe["rule"], "selection_lineage.universe_rule.rule")}
        tags: list[str] = []
    elif universe["kind"] == "enumerated":
        normalized["universe_rule"] = {"kind": "enumerated"}
        tags = ["enumerated_universe"]
    else:
        raise FrozenPortfolioError("selection_lineage.universe_rule.kind is not a reviewed enum")

    weights_raw = value["weights_provenance"]
    weights = _mapping(weights_raw, "selection_lineage.weights_provenance", {"kind", "rule"}) \
        if isinstance(weights_raw, dict) and weights_raw.get("kind") == "rule_derived" \
        else _mapping(weights_raw, "selection_lineage.weights_provenance", {"kind"})
    if weights["kind"] == "asserted":
        normalized["weights_provenance"] = {"kind": "asserted"}
        tags.append("weights_asserted_not_derived")
    elif weights["kind"] == "rule_derived":
        rule = _text(weights["rule"], "selection_lineage.weights_provenance.rule")
        normalized["weights_provenance"] = {"kind": "rule_derived", "rule": rule}
        if rule == "equal_weight":
            declared = [leg["weight"] for leg in legs]
            if any(not math.isclose(weight, declared[0], rel_tol=0.0, abs_tol=1e-12) for weight in declared[1:]):
                raise FrozenPortfolioError("selection_lineage.weights_provenance.equal_weight contradicts declared weights")
        else:
            tags.append("weights_asserted_not_derived")
    else:
        raise FrozenPortfolioError("selection_lineage.weights_provenance.kind is not a reviewed enum")

    window = _mapping(value["design_window"], "selection_lineage.design_window", {"start", "end"})
    design_start = _date(window["start"], "selection_lineage.design_window.start")
    design_end = _date(window["end"], "selection_lineage.design_window.end")
    if design_start > design_end or design_end > cutoff_end:
        raise FrozenPortfolioError("selection_lineage.design_window must end on or before data_cutoff.end")
    normalized["design_window"] = {"start": design_start, "end": design_end}
    return normalized, tags


def lineage_tags(spec: dict) -> list[str]:
    """Return disclosure-only v2 lineage tags in deterministic order."""
    canonical = canonical_spec(spec)
    if canonical["schema_version"] != 2:
        return []
    lineage = canonical["selection_lineage"]
    tags = []
    if lineage["universe_rule"]["kind"] == "enumerated":
        tags.append("enumerated_universe")
    weights = lineage["weights_provenance"]
    if weights["kind"] == "asserted" or weights.get("rule") not in VERIFIABLE_WEIGHT_RULES:
        tags.append("weights_asserted_not_derived")
    return tags


def canonical_spec(spec: dict) -> dict:
    """Validate and normalize the Slice-1 declaration into its hashed payload."""
    if not isinstance(spec, dict):
        raise FrozenPortfolioError("frozen_portfolio_spec must be an object")
    unknown = set(spec) - _ALLOWED_TOP_LEVEL
    missing = _REQUIRED_FIELDS - set(spec)
    if unknown:
        raise FrozenPortfolioError(f"frozen_portfolio_spec has unknown fields: {sorted(unknown)}")
    if missing:
        raise FrozenPortfolioError(f"frozen_portfolio_spec is missing fields: {sorted(missing)}")
    schema_version = spec.get("schema_version")
    if isinstance(schema_version, bool) or schema_version not in {1, 2}:
        raise FrozenPortfolioError("schema_version must be integer 1 or 2")
    if spec.get("strategy_class") != "frozen_portfolio":
        raise FrozenPortfolioError("strategy_class must be frozen_portfolio")
    if "claim_type" in spec and spec["claim_type"] != "frozen_portfolio":
        raise FrozenPortfolioError("claim_type must be frozen_portfolio")

    combination = _mapping(spec["combination"], "combination", {"method", "normalization"})
    if combination.get("method") != "declared_weights" or combination.get("normalization") not in {
        "none", "sum_abs_to_one",
    }:
        raise FrozenPortfolioError("combination must declare supported literal weights")
    rebalance = _mapping(spec["rebalance"], "rebalance", {"clock", "phase", "execution_lag_bars"})
    if rebalance.get("clock") != "daily" or rebalance.get("phase") is not None or rebalance.get("execution_lag_bars") != 1:
        raise FrozenPortfolioError("rebalance must be daily with null phase and one-bar lag")
    missing_instrument = spec.get("missing_instrument")
    if missing_instrument == "require_all_legs":
        missing_policy: str | dict[str, Any] = "require_all_legs"
        min_active = None
    else:
        policy = _mapping(
            missing_instrument, "missing_instrument", {"policy", "min_active"},
        )
        policy_name = policy.get("policy")
        if policy_name not in {"min_active_renormalize", "min_active_hold_weight"}:
            raise FrozenPortfolioError("missing_instrument.policy is not reviewed")
        min_active_raw = policy.get("min_active")
        if isinstance(min_active_raw, bool) or not isinstance(min_active_raw, int):
            raise FrozenPortfolioError("missing_instrument.min_active must be a non-bool integer")
        missing_policy = {"policy": policy_name, "min_active": min_active_raw}
        min_active = min_active_raw

    risk = _mapping(spec["risk_scaling"], "risk_scaling", {"method", "vol_target", "vol_window", "max_leverage"})
    if risk.get("method") != "per_leg_volatility_target" or risk.get("vol_window") != VOL_WIN:
        raise FrozenPortfolioError("risk_scaling must pin the reviewed per-leg volatility rule")
    data_convention = _mapping(spec["data_convention"], "data_convention", {
        "roll_convention", "price_adjustment", "bad_print_guard",
    })
    bad_print_guard = _mapping(data_convention["bad_print_guard"], "data_convention.bad_print_guard", {"ret_clip"})
    costs = _mapping(spec["costs"], "costs", {"execution"})
    execution = _mapping(costs["execution"], "costs.execution", {"venue", "instrument", "order_mode"})
    calendar = _mapping(spec["calendar"], "calendar", {"common_date_policy", "timezone"})
    if calendar.get("timezone") != "UTC":
        raise FrozenPortfolioError("calendar must use UTC")
    expected_calendar_policy = (
        "intersection_all_legs"
        if missing_policy == "require_all_legs"
        else "union_active_legs"
    )
    if calendar.get("common_date_policy") != expected_calendar_policy:
        raise FrozenPortfolioError(
            "calendar.common_date_policy contradicts missing_instrument policy",
        )
    cutoff = _mapping(spec["data_cutoff"], "data_cutoff", {"start", "end"})
    start, end = _date(cutoff["start"], "data_cutoff.start"), _date(cutoff["end"], "data_cutoff.end")
    if start >= end:
        raise FrozenPortfolioError("data_cutoff.start must be before data_cutoff.end")
    search = _mapping(spec["search"], "search", {"cohort_id", "denominator", "source"})
    if isinstance(search["denominator"], bool) or not isinstance(search["denominator"], int) or search["denominator"] < 1:
        raise FrozenPortfolioError("search.denominator must be a positive integer declaration")

    legs = _normalize_legs(spec["legs"])
    if min_active is not None and not 2 <= min_active <= len(legs):
        raise FrozenPortfolioError("missing_instrument.min_active must be between 2 and n_legs")
    if min_active is not None and any(leg["weight"] == 0.0 for leg in legs):
        raise FrozenPortfolioError("min_active legs must have non-zero finite weights")
    if combination["normalization"] == "sum_abs_to_one":
        if not math.isclose(sum(abs(leg["weight"]) for leg in legs), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise FrozenPortfolioError("sum_abs_to_one weights must sum to one in absolute value")
    if schema_version == 1:
        lineage = _mapping(spec["selection_lineage"], "selection_lineage", {
            "status", "universe_rule", "weights_provenance", "design_window",
        })
        normalized_lineage = {key: _text(lineage[key], f"selection_lineage.{key}") for key in lineage}
        normalized_search_source = _text(search["source"], "search.source")
        normalized_freeze = None
    else:
        normalized_lineage, _tags = _normalize_v2_lineage(spec["selection_lineage"], end, legs)
        if search["source"] not in SEARCH_SOURCES:
            raise FrozenPortfolioError("search.source is not a reviewed enum")
        normalized_search_source = search["source"]
        normalized_freeze = _normalize_freeze(
            spec.get("freeze"), cutoff_end=end,
            design_end=normalized_lineage["design_window"]["end"],
        )
    normalized: dict[str, Any] = {
        "schema_version": schema_version,
        "reviewed_primitive_set_version": REVIEWED_PRIMITIVE_SET_VERSION,
        "strategy_class": "frozen_portfolio",
        "strategy_family": _text(spec["strategy_family"], "strategy_family"),
        "legs": legs,
        "combination": {"method": "declared_weights", "normalization": combination["normalization"]},
        "missing_instrument": missing_policy,
        "rebalance": {"clock": "daily", "phase": None, "execution_lag_bars": 1},
        "risk_scaling": {
            "method": "per_leg_volatility_target",
            "vol_target": _finite_number(risk["vol_target"], "risk_scaling.vol_target", positive=True),
            "vol_window": VOL_WIN,
            "max_leverage": _finite_number(risk["max_leverage"], "risk_scaling.max_leverage", positive=True),
        },
        "data_convention": {
            "roll_convention": _text(data_convention["roll_convention"], "data_convention.roll_convention"),
            "price_adjustment": _text(data_convention["price_adjustment"], "data_convention.price_adjustment"),
            "bad_print_guard": {"ret_clip": _finite_number(bad_print_guard["ret_clip"], "data_convention.bad_print_guard.ret_clip", positive=True)},
        },
        "costs": {"execution": {key: _text(execution[key], f"costs.execution.{key}") for key in execution}},
        "calendar": {"common_date_policy": expected_calendar_policy, "timezone": "UTC"},
        "data_cutoff": {"start": start, "end": end},
        "benchmark_metric": None,
        "risk_free_leg": None,
        "selection_lineage": normalized_lineage,
        "search": {
            "cohort_id": _text(search["cohort_id"], "search.cohort_id"),
            "denominator": search["denominator"],
            "source": normalized_search_source,
        },
        "freeze": normalized_freeze,
    }
    if spec.get("risk_free_leg") is not None:
        normalized["risk_free_leg"] = _text(spec["risk_free_leg"], "risk_free_leg")
    if spec.get("benchmark_metric") is not None:
        benchmark = _mapping(spec["benchmark_metric"], "benchmark_metric", {"metric", "claimed", "comparison", "tolerance"})
        if benchmark["metric"] != "sharpe_ann" or benchmark["comparison"] not in {"at_least", "at_most", "equals"}:
            raise FrozenPortfolioError("benchmark_metric must declare a Sharpe comparison")
        normalized["benchmark_metric"] = {
            "metric": "sharpe_ann",
            "claimed": _finite_number(benchmark["claimed"], "benchmark_metric.claimed"),
            "comparison": benchmark["comparison"],
            "tolerance": _finite_number(benchmark["tolerance"], "benchmark_metric.tolerance"),
        }
        if normalized["benchmark_metric"]["tolerance"] < 0.0:
            raise FrozenPortfolioError("benchmark_metric.tolerance must be non-negative")
    # Schema v1 was published before the freeze block existed.  Do not add a
    # null field to its bytes: those frozen acceptance hashes are a replay
    # compatibility contract.  V2 always carries an explicit (possibly
    # unknown) freeze state, so absence can never be mistaken for evidence.
    fields = HASH_FIELDS if schema_version == 2 else tuple(
        key for key in HASH_FIELDS if key != "freeze"
    )
    return {key: normalized.get(key) for key in fields}


def frozen_spec_hash(spec: dict) -> str:
    return sha256_json(canonical_spec(spec))


def design_payload_sha256(spec: dict) -> str:
    """Hash execution/selection/search semantics without the evidence locator.

    The locator may name bytes which themselves record this digest, so including
    it would create a self-referential commitment.  The freeze tier, date and
    holdout boundary remain bound.
    """
    canonical = canonical_spec(spec)
    if canonical.get("schema_version") != 2:
        return sha256_json(canonical)
    payload = dict(canonical)
    freeze = dict(payload["freeze"])
    freeze.pop("freeze_ref", None)
    payload["freeze"] = freeze
    return sha256_json(payload)


def frozen_portfolio_lineage_key(spec: dict) -> str:
    """Return the cosmetic-invariant semantic lineage used by confirmation burn."""
    canonical = canonical_spec(spec)
    pairs = sorted({
        (leg["catalog_key"], leg["reviewed_rule_class"])
        for leg in canonical["legs"]
    })
    payload = {
        "strategy_family": canonical["strategy_family"],
        "legs": [[catalog_key, rule] for catalog_key, rule in pairs],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _referee_perturbations_for_legs(legs: list[dict]) -> tuple[dict, ...]:
    return tuple(
        [{"name": f"start_jitter_{bars}", "start_offset_bars": bars}
         for bars in BATTERY_START_JITTER_BARS]
        + [{"name": "lag_plus_one", "execution_lag_bars": 1 + BATTERY_LAG_PLUS_ONE},
           {"name": "costs_x1.5", "cost_multiplier": BATTERY_COST_MULTIPLIER}]
        + [{"name": f"jackknife_drop_{leg['leg_id']}", "exclude_leg_id": leg["leg_id"]}
           for leg in legs]
    )


def referee_perturbations(spec: dict) -> tuple[dict, ...]:
    """Return the complete, immutable-by-convention referee battery in leg order."""
    return _referee_perturbations_for_legs(canonical_spec(spec)["legs"])


def _clean(loaded) -> pd.Series | None:
    if loaded is None or not getattr(loaded, "available", False):
        return None
    data = getattr(loaded, "data", None)
    if data is None or len(data) == 0:
        return None
    out = pd.to_numeric(pd.Series(data), errors="coerce").astype(float)
    index = pd.to_datetime(out.index, errors="coerce", utc=True)
    out.index = index.tz_localize(None)
    out = out[~out.index.isna()]
    return out[~out.index.duplicated(keep="last")].sort_index()


def _raw_signal(price: pd.Series) -> pd.Series:
    """Reviewed recursive multi-speed EWMAC forecast copied from the panel module."""
    ret = price.pct_change(fill_method=None)
    pvol = (ret.ewm(span=VOL_WIN, adjust=False, min_periods=VOL_WIN).std() * price).shift(1)
    forecasts = []
    for fast, slow in EWMAC_SPEEDS:
        ema_fast = price.ewm(span=fast, adjust=False, min_periods=fast).mean()
        ema_slow = price.ewm(span=slow, adjust=False, min_periods=slow).mean()
        forecasts.append(((ema_fast - ema_slow) / pvol).replace([np.inf, -np.inf], np.nan).clip(-FORECAST_CLIP, FORECAST_CLIP))
    return pd.concat(forecasts, axis=1).mean(axis=1, skipna=True).clip(-FORECAST_CLIP, FORECAST_CLIP)


def _instrument_net(price: pd.Series, cost_frac: float, rule_class: str, risk_scaling: dict,
                    ret_clip: float, execution_lag_bars: int = 1) -> tuple[pd.Series, pd.Series, pd.Series]:
    ret = price.pct_change(fill_method=None).clip(-ret_clip, ret_clip)
    ann_vol = (ret.ewm(span=int(risk_scaling["vol_window"]), adjust=False, min_periods=int(risk_scaling["vol_window"])).std() * np.sqrt(ANN)).shift(1)
    raw = _raw_signal(price) if rule_class == "ewmac_set" else pd.Series(1.0, index=price.index)
    lev = (float(risk_scaling["vol_target"]) / ann_vol).clip(upper=float(risk_scaling["max_leverage"]))
    pos = (raw * lev).replace([np.inf, -np.inf], np.nan)
    held = pos.shift(execution_lag_bars)
    turnover = held.diff().abs()
    net = held * ret - float(cost_frac) * turnover
    return net, held, turnover


def _reproduction(net: pd.Series, benchmark: dict | None) -> dict | None:
    if benchmark is None:
        return None
    std = float(net.std(ddof=1))
    realized = float(net.mean() / std * np.sqrt(ANN)) if math.isfinite(std) and std > 0.0 else float("nan")
    claimed, tolerance, comparison = benchmark["claimed"], benchmark["tolerance"], benchmark["comparison"]
    reproduced = (
        realized >= claimed - tolerance if comparison == "at_least" else
        realized <= claimed + tolerance if comparison == "at_most" else
        abs(realized - claimed) <= tolerance
    )
    return {
        "claimed": claimed,
        "realized_sharpe_ann": realized,
        "comparison": comparison,
        "tolerance": tolerance,
        "reproduced": bool(reproduced),
    }


@dataclass
class FrozenPortfolioModule:
    """Trusted executor for one exact, canonical frozen portfolio declaration."""

    spec: dict
    claim_id: str
    strategy_class: str

    __auto_generated__ = False
    __file__ = __file__

    def __post_init__(self) -> None:
        self.__module_id__ = str(self.spec.get("module_id") or f"frozen_portfolio_{self.claim_id}")
        self.__strategy_class__ = self.strategy_class or "frozen_portfolio"
        self.__strategy_class_aliases__ = [self.__strategy_class__]
        self.__description__ = "Deterministic exact-declaration frozen portfolio executor."

    def run(self, bundle, claim, cost_frac):  # noqa: ARG002 - contract-compatible signature
        return self._run(bundle, claim, cost_frac, perturbation=None)

    def run_perturbed(self, bundle, claim, cost_frac, perturbation):
        """Run one engine-owned adverse probe without changing the declaration."""
        if not isinstance(perturbation, dict):
            return {"ok": False, "reason": "frozen_portfolio_invalid: perturbation must be an object"}
        try:
            canonical = canonical_spec(self.spec)
        except FrozenPortfolioError as exc:
            return {"ok": False, "reason": f"frozen_portfolio_invalid: {exc}"}
        allowed = _referee_perturbations_for_legs(canonical["legs"])
        if perturbation not in allowed:
            return {"ok": False, "reason": "frozen_portfolio_invalid: unknown referee perturbation"}
        return self._run(bundle, claim, cost_frac, perturbation=dict(perturbation))

    def run_confirmation_window(self, bundle, claim, cost_frac, window):
        """Execute an immutable declaration and score only ``window`` bars.

        The executor receives whatever causal pre-window history the
        confirmation bundle exposes, but does not alter the frozen declaration
        or its hash.  Signals are formed on that history and the returned net
        path is then restricted to the committed holdout boundary.
        """
        if not isinstance(window, dict) or set(window) != {"start", "end"}:
            return {"ok": False, "reason": "frozen_portfolio_invalid: confirmation window must contain start and end"}
        try:
            start = _date(window["start"], "confirmation_window.start")
            end = _date(window["end"], "confirmation_window.end")
            if start > end:
                raise FrozenPortfolioError("confirmation_window.start must be on or before confirmation_window.end")
        except FrozenPortfolioError as exc:
            return {"ok": False, "reason": f"frozen_portfolio_invalid: {exc}"}
        return self._run(bundle, claim, cost_frac, perturbation=None,
                         confirmation_window={"start": start, "end": end})

    def _run(self, bundle, claim, cost_frac, perturbation, confirmation_window=None):
        try:
            canonical = canonical_spec(self.spec)
            expected_hash = str(self.spec.get("frozen_spec_hash") or "")
            actual_hash = sha256_json(canonical)
            if expected_hash != actual_hash:
                return {"ok": False, "reason": "frozen_portfolio_invalid: frozen_spec_hash mismatch"}
            costs = _finite_number(cost_frac or 0.0, "cost_frac")
            probe = perturbation or {}
            start_offset = int(probe.get("start_offset_bars", 0))
            execution_lag = int(probe.get("execution_lag_bars", 1))
            cost_multiplier = float(probe.get("cost_multiplier", 1.0))
            exclude_leg_id = probe.get("exclude_leg_id")
            if (start_offset < 0 or execution_lag < 1 or not math.isfinite(cost_multiplier)
                    or cost_multiplier <= 0.0):
                raise FrozenPortfolioError("invalid referee perturbation")
            if exclude_leg_id is not None and exclude_leg_id not in {leg["leg_id"] for leg in canonical["legs"]}:
                raise FrozenPortfolioError("referee perturbation excludes unknown leg")
            nets: list[pd.Series] = []
            held_positions: list[pd.Series] = []
            turnovers: list[pd.Series] = []
            missing: list[str] = []
            start, end = canonical["data_cutoff"]["start"], canonical["data_cutoff"]["end"]
            if confirmation_window is not None:
                # Do not truncate at data_cutoff here: pre-window history is
                # needed solely to warm causal state.  The only scored bars are
                # selected after execution below.
                start, end = None, confirmation_window["end"]
            for leg in canonical["legs"]:
                price = _clean(bundle.get(leg["catalog_key"]))
                if price is None:
                    missing.append(leg["catalog_key"])
                    continue
                price = price.loc[:end] if start is None else price.loc[start:end]
                if start_offset:
                    price = price.iloc[start_offset:]
                if len(price) < 2:
                    missing.append(leg["catalog_key"])
                    continue
                net, held, turnover = _instrument_net(
                    price, costs * cost_multiplier, leg["reviewed_rule_class"], canonical["risk_scaling"],
                    canonical["data_convention"]["bad_print_guard"]["ret_clip"],
                    execution_lag,
                )
                nets.append(net.rename(leg["leg_id"]))
                held_positions.append(held.rename(leg["leg_id"]))
                turnovers.append(turnover.rename(leg["leg_id"]))
            if missing:
                return {"ok": False, "reason": "data_unavailable: frozen_portfolio missing declared leg(s)"}
            if exclude_leg_id is not None:
                keep = [i for i, leg in enumerate(canonical["legs"]) if leg["leg_id"] != exclude_leg_id]
                nets = [nets[i] for i in keep]
                held_positions = [held_positions[i] for i in keep]
                turnovers = [turnovers[i] for i in keep]
                legs = [canonical["legs"][i] for i in keep]
            else:
                legs = canonical["legs"]
            all_matrix = pd.concat(nets, axis=1).replace([np.inf, -np.inf], np.nan)
            policy = canonical["missing_instrument"]
            if exclude_leg_id is not None and isinstance(policy, dict):
                policy = dict(policy)
                policy["min_active"] = min(int(policy["min_active"]), len(legs))
            if policy == "require_all_legs":
                # Keep this Slice-1 branch byte-for-byte identical: its net is
                # a compatibility contract for every existing frozen spec.
                matrix = pd.concat(nets, axis=1).replace([np.inf, -np.inf], np.nan).dropna(how="any")
                if matrix.empty:
                    return {"ok": False, "reason": "data_unavailable: frozen_portfolio no common finite history"}
                weights = pd.Series([leg["weight"] for leg in legs], index=matrix.columns, dtype=float)
                if bool(np.all(weights.to_numpy() == 1.0 / len(weights))):
                    # Match the reviewed panel primitive bit-for-bit for the exact
                    # equal-weight declaration; this is not an active-universe mean.
                    net = matrix.mean(axis=1).astype(float).rename("frozen_portfolio_net")
                else:
                    net = matrix.mul(weights, axis=1).sum(axis=1).astype(float).rename("frozen_portfolio_net")
                effective_weights = pd.DataFrame(
                    np.tile(weights.to_numpy(), (len(net.index), 1)),
                    index=net.index, columns=weights.index, dtype=float,
                )
            else:
                weights = pd.Series(
                    [leg["weight"] for leg in legs],
                    index=all_matrix.columns, dtype=float,
                )
                active = all_matrix.notna()
                keep = active.sum(axis=1) >= policy["min_active"]
                matrix = all_matrix.loc[keep]
                if matrix.empty:
                    return {"ok": False, "reason": "data_unavailable: frozen_portfolio no minimum-active finite history"}
                active = active.loc[matrix.index]
                active_abs_weight = active.mul(weights.abs(), axis=1).sum(axis=1)
                if not np.isfinite(active_abs_weight.to_numpy()).all() or (active_abs_weight <= 0.0).any():
                    raise FrozenPortfolioError("active gross weight is zero")
                if policy["policy"] == "min_active_renormalize":
                    effective_weights = active.mul(weights, axis=1).div(active_abs_weight, axis=0)
                    if bool(np.all(weights.to_numpy() == 1.0 / len(weights))):
                        # This is the reviewed panel's mean-of-active primitive.
                        net = matrix.mean(axis=1, skipna=True).astype(float).rename("frozen_portfolio_net")
                    else:
                        net = (matrix.fillna(0.0) * effective_weights).sum(axis=1).astype(float).rename("frozen_portfolio_net")
                else:
                    all_abs_weight = float(weights.abs().sum())
                    if not math.isfinite(all_abs_weight) or all_abs_weight <= 0.0:
                        raise FrozenPortfolioError("declared gross weight is zero")
                    effective_weights = active.mul(weights, axis=1) / all_abs_weight
                    net = (matrix.fillna(0.0) * effective_weights).sum(axis=1).astype(float).rename("frozen_portfolio_net")
            active_counts = all_matrix.notna().sum(axis=1)
            active_on_net = active_counts.reindex(net.index)
            n_legs = len(legs)
            declared_abs_weight = float(weights.abs().sum())
            if not math.isfinite(declared_abs_weight) or declared_abs_weight <= 0.0:
                raise FrozenPortfolioError("declared gross weight is zero")
            declared_normalized = weights / declared_abs_weight
            effective_abs_weight = effective_weights.abs().sum(axis=1)
            if not np.isfinite(effective_abs_weight.to_numpy()).all() or (effective_abs_weight <= 0.0).any():
                raise FrozenPortfolioError("effective gross weight is zero")
            effective_normalized = effective_weights.div(effective_abs_weight, axis=0)
            weight_drift_l1 = effective_normalized.sub(declared_normalized, axis=1).abs().sum(axis=1)
            full_dates = active_counts.index[active_counts == n_legs]
            first_full_date = None if len(full_dates) == 0 else pd.Timestamp(full_dates[0]).date().isoformat()
            contributions = (
                effective_weights * all_matrix.reindex(net.index).fillna(0.0)
            ).sum(axis=0)
            contribution_abs = contributions.abs()
            contribution_total = float(contribution_abs.sum())
            if contribution_total > 0.0 and math.isfinite(contribution_total):
                contribution_share = contribution_abs / contribution_total
                hhi = float((contribution_share ** 2).sum())
                n_effective = float(1.0 / hhi) if hhi > 0.0 else 0.0
                top3 = [
                    {"leg_id": str(leg_id), "share": float(share)}
                    for leg_id, share in contribution_share.sort_values(ascending=False, kind="mergesort").iloc[:3].items()  # referee-disclosure-ordering
                ]
            else:
                hhi, n_effective, top3 = 0.0, 0.0, []
            active_summary = {
                "n_legs_declared": n_legs,
                "n_legs_bound": len(nets),
                "min_active_required": n_legs if policy == "require_all_legs" else policy["min_active"],
                "active_min": int(active_on_net.min()),
                "active_median": float(active_on_net.median()),
                "active_max": int(active_on_net.max()),
                "frac_dates_full": float((active_on_net == n_legs).mean()),
                "first_full_date": first_full_date,
                "n_legs_never_active": int((all_matrix.notna().sum(axis=0) == 0).sum()),
            }
            weight_drift = {
                "max_l1": float(weight_drift_l1.max()),
                "median_l1": float(weight_drift_l1.median()),
                "frac_dates_drifted": float((weight_drift_l1 > 0.0).mean()),
            }
            if canonical.get("risk_free_leg"):
                risk_free = _clean(bundle.get(canonical["risk_free_leg"]))
                if risk_free is None:
                    return {"ok": False, "reason": "data_unavailable: frozen_portfolio missing declared risk_free_leg"}
                risk_free = risk_free.loc[start:end].reindex(net.index)
                if risk_free.isna().any() or not np.isfinite(risk_free).all():
                    return {"ok": False, "reason": "data_unavailable: frozen_portfolio risk_free_leg has no common finite history"}
                net = (net - risk_free.astype(float)).rename("frozen_portfolio_net")
            held_matrix = pd.concat(held_positions, axis=1).reindex(net.index)
            if policy == "require_all_legs":
                # Slice-1 compatibility branch: do not alter existing reported
                # exposure or trade-count arithmetic.
                positions = held_matrix.abs().mul(weights.abs(), axis=1).sum(axis=1).rename("frozen_portfolio_position")
                n_trades = int(sum((turnover.reindex(net.index).fillna(0.0).abs() > 1e-9).sum() for turnover in turnovers))
            else:
                positions = held_matrix.abs().mul(effective_weights.abs(), axis=1).sum(axis=1).rename("frozen_portfolio_position")
                n_trades = int((positions.diff().abs().fillna(0.0) > 1e-9).sum())
            if confirmation_window is not None:
                scored = net.loc[confirmation_window["start"]:confirmation_window["end"]]
                positions = positions.loc[confirmation_window["start"]:confirmation_window["end"]]
                if scored.empty:
                    return {"ok": False, "reason": "data_unavailable: frozen_portfolio confirmation window has no finite history"}
                net, positions = scored, positions
            return {
                "ok": True,
                "net": net,
                "positions": positions,
                "bars_per_year": ANN,
                "n_trades": n_trades,
                "n_instruments": len(legs),
                "frozen_portfolio": {
                    "frozen_spec_hash": actual_hash,
                    "lineage_tags": lineage_tags(self.spec),
                    "n_legs_declared": n_legs,
                    "n_legs_bound": len(nets),
                    "reproduction": _reproduction(net, canonical.get("benchmark_metric")),
                    "active_leg_policy": (
                        {"policy": "require_all_legs", "min_active": len(legs)}
                        if policy == "require_all_legs" else dict(policy)
                    ),
                    "active_summary": active_summary,
                    "weight_drift": weight_drift,
                    "concentration": {"hhi": hhi, "n_effective": n_effective, "top3": top3},
                },
            }
        except FrozenPortfolioError as exc:
            return {"ok": False, "reason": f"frozen_portfolio_invalid: {exc}"}
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            return {"ok": False, "reason": f"frozen_portfolio_invalid: {type(exc).__name__}: {exc}"}
        except Exception as exc:  # noqa: BLE001 - declared bundle/executor boundary must never leak a traceback
            return {"ok": False, "reason": f"frozen_portfolio_invalid: {type(exc).__name__}"}


def build_module(spec: dict, claim) -> FrozenPortfolioModule:
    return FrozenPortfolioModule(
        spec=dict(spec or {}),
        claim_id=str(getattr(claim, "claim_id", "") or "unknown"),
        strategy_class="frozen_portfolio",
    )
