"""Deterministic per-claim-type ModuleSpec builders."""
from __future__ import annotations

import re

from .. import config
from ..brain import Claim
from ..strategy_family import declared_strategy_family
from .p1_ingest import IngestedSource
from .series_resolution import (
    _declared_series_from_text,
    _literal_series_in_text,
    _resolve_signal_alias_from_prose,
    _series_resolver_tokens,
    _trim_series_phrase,
    resolve_derived_series,
    resolve_series_from_prose,
)


def load_catalog_loader(data_dir):
    from .spec_gen import load_catalog_loader as shared
    return shared(data_dir)


def _claimed_baseline(text: str) -> str | None:
    from .spec_gen import _claimed_baseline as shared
    return shared(text)


def _claimed_bucket_count(text: str) -> int | None:
    from .spec_gen import _claimed_bucket_count as shared
    return shared(text)


def _claimed_event_window(text: str) -> tuple[int, int] | None:
    from .spec_gen import _claimed_event_window as shared
    return shared(text)


def _claimed_rebalance(text: str) -> str | None:
    from .spec_gen import _claimed_rebalance as shared
    return shared(text)


def _forecast_benchmark_method(text: str) -> str:
    from .spec_gen import _forecast_benchmark_method as shared
    return shared(text)


def _embedded_formulaic_signal_spec(claim: Claim) -> dict | None:
    try:
        raw = (getattr(claim, "data_provenance", {}) or {}).get("formulaic_signal_spec")
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(raw, dict) or raw.get("claim_type") != "formulaic_signal":
        return None
    try:
        from . import formulaic_signal

        signal = str(raw.get("signal") or "").strip()
        trade_series = str(raw.get("trade_series") or "").strip()
        formulaic_signal.validate_signal(signal)
        names = formulaic_signal.referenced_names(signal)
    except Exception:  # noqa: BLE001
        return None
    if not trade_series:
        return None
    if not names:
        return None  # S72-1: a constant-only signal references no series -> not executable; refuse the spec
    position_map = str(raw.get("position_map") or "sign").strip().lower()
    if position_map not in {"sign", "zscore_clip"}:
        return None
    out = dict(raw)
    out["claim_type"] = "formulaic_signal"
    out["signal"] = signal
    out["trade_series"] = trade_series
    out["position_map"] = position_map
    out["inputs"] = sorted(names | {trade_series})
    out["param_grid"] = dict(out.get("param_grid") or out.get("grid") or {})
    out["grid"] = dict(out.get("grid") or out["param_grid"])
    out.setdefault("strategy_class", "formulaic_signal")
    out.setdefault("claim_statement", claim.statement)
    out.setdefault("claim_source_span", claim.source_span)
    out.setdefault("claim_mechanism", claim.mechanism)
    out.setdefault("_llm_mode", "embedded-formulaic-signal")
    return out


def _embedded_frozen_portfolio_spec(claim: Claim) -> dict | None:
    """Return the canonical, operator-authored frozen portfolio declaration.

    Slice 1 deliberately has no prose reconstruction fallback.  A malformed
    declaration is visible to the later Gate-0 seam rather than being guessed
    into a runnable portfolio.
    """
    provenance = getattr(claim, "data_provenance", {}) or {}
    if not isinstance(provenance, dict):
        return None
    if provenance.get("claim_type") != "frozen_portfolio":
        return None
    raw = provenance.get("frozen_portfolio_spec")
    if not isinstance(raw, dict):
        return None
    out = dict(raw)
    out["claim_type"] = "frozen_portfolio"
    try:
        from .frozen_portfolio import FrozenPortfolioError, canonical_spec

        canonical = canonical_spec(out)
    except FrozenPortfolioError:
        # Gate 0 owns semantic completeness.  Preserve an incomplete operator
        # declaration so it routes to needs_review rather than silently taking
        # a prose/LLM fallback path.
        return out
    out.update({key: value for key, value in canonical.items() if value is not None})
    out["inputs"] = [leg["catalog_key"] for leg in canonical["legs"]]
    if canonical.get("risk_free_leg"):
        out["inputs"].append(canonical["risk_free_leg"])
    from ..commons import sha256_json

    # A submitted commitment is evidence, not a value to silently repair.  Gate
    # 0 compares it with this canonical payload and fail-closes on a mismatch.
    if "frozen_spec_hash" not in raw:
        out["frozen_spec_hash"] = sha256_json(canonical)
    return out


_RELATION_VERBS_RE = re.compile(
    r"\b(?:predicts?|forecasts?|forecasting|leads?|explains?)\b",
    flags=re.IGNORECASE,
)


def _predictive_relation_phrases(claim: Claim, source: IngestedSource | None = None) -> tuple[str, str, str]:
    texts = [
        getattr(claim, "statement", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ]
    combined = " ".join(t for t in texts if t)
    for raw in texts + [combined]:
        if not raw:
            continue
        m = _RELATION_VERBS_RE.search(raw)
        if not m:
            continue
        left = raw[:m.start()]
        right = raw[m.end():]
        left_units = re.split(r"[.;:\n]", left)
        predictor = _trim_series_phrase(left_units[-1] if left_units else left)
        target = _trim_series_phrase(right)
        if predictor and target:
            return predictor, target, raw
    return "", "", combined


def _catalog_names() -> list[str]:
    try:
        catalog = load_catalog_loader(config.DATA_DIR)
        return list(catalog.available()) if hasattr(catalog, "available") else []
    except Exception:  # noqa: BLE001
        return []


def _provided_series_stat_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic (non-LLM) ModuleSpec for a `provided_series_statistic` claim (6g):
    "test the statistic of a provided/pre-computed series." This claim class needs no
    creative translation -- pool the claim's own declared series and apply exactly the
    claim's own stated decision rule. Building it as a template rather than an LLM
    generation is what makes both failure modes structurally impossible: there is no
    generation step to invent a p<=0.05 gate, a data-quality kill, or a menu of deflation
    methods (over-specification, EXP-1), and no generation step to fall back to an empty
    stub (under-specification, EXP-1b).
    """
    inputs = _declared_series_from_text(claim, source)
    decision_rule = (claim.claimed_metric_quote or claim.statement or "").strip()
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": claim.applicable_strategy_class or "unspecified",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "provided_series_statistic",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic one-sample test on the claim's own declared/provided series: pool "
            "ALL declared series into one sample (no re-grouping, no sub-bucketing), compute "
            "the sample mean and its one-sample test/CI, and apply EXACTLY the claim's stated "
            "decision rule. No positions, no PnL simulation, and no extra pass/fail filters "
            "or deflation method beyond what the claim itself declares."
        ),
        "inputs": inputs,
        "statistic_logic": (
            "one_sample_mean_test: pool the declared series into one sample; compute the mean, "
            "its standard error, and a one-sample test against the claim's own stated decision "
            "rule. If the claim declares a single cohort/deflation family, use exactly that one "
            "method; never offer a menu of methods, and never add extra pass/fail filters the "
            "claim did not state."
        ),
        "signal_logic": "provided_series_statistic: compute the statistic directly; no positions/PnL.",
        "kill_criterion": (
            f"the claim's own stated decision rule is not met: {decision_rule}"[:400]
            if decision_rule else
            "the claim's own stated decision rule is not met (see claim_statement)"
        ),
        "expected_data_needs": "as declared by the claim; no additional window/frequency invented",
        "unknowns": (
            [] if inputs else
            ["no catalog series literally matched the claim text; operator must confirm the "
             "series names before implementing"]
        ),
        "implementation_notes": (
            "Deterministically generated (no LLM) for a provided-series-statistics claim: this "
            "claim type is a mechanical translation, not a creative one -- preserve the stated "
            "decision rule exactly."
        ),
        "_llm_mode": "deterministic-template",
    }


def _predictive_horizon_from_text(claim: Claim) -> int | str:
    text = " ".join([
        getattr(claim, "horizon", "") or "",
        getattr(claim, "statement", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(claim, "source_span", "") or "",
    ]).lower()
    for pat in (
        r"\b(\d+)\s*(?:d|day|days|period|periods)[- ]ahead\b",
        r"\bh\s*=\s*(\d+)\b",
        r"\b(\d+)\s*(?:d|day|days)\s+horizon\b",
    ):
        m = re.search(pat, text)
        if m:
            return int(m.group(1))
    return (getattr(claim, "horizon", "") or "1").strip() or 1


def _declared_statistic_from_text(claim: Claim) -> str:
    text = " ".join([
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(claim, "statement", "") or "",
        getattr(claim, "source_span", "") or "",
    ])
    cues = []
    for pat, label in (
        (r"\bt\s*[-=]\s*-?\d+(?:\.\d+)?\b|\bt[- ]stat(?:istic)?\b", "t_statistic"),
        (r"\br\s*(?:\^2|2)\b|\br-squared\b", "r2"),
        (r"\bmsfe\b", "msfe"),
        (r"\bcoefficient\b|\bbeta\b", "coefficient"),
        (r"\bsign\b|negative|positive", "directional_sign"),
    ):
        if re.search(pat, text, flags=re.IGNORECASE):
            cues.append(label)
    return ", ".join(cues) if cues else "directional predictive relationship"


def _predictive_declared_search_grid(claim: Claim) -> dict:
    text = " ".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(claim, "source_span", "") or "",
    ]).lower()
    widths = []
    for pat in (
        r"\b(\d+)\s*[- ]?(?:coin|coins|asset|assets|market|markets)\b",
        r"\b(\d+)\s*[- ]?(?:spec|specification|specifications|model|models)\b",
        r"\b(?:search|grid|tested across|across)\s+(\d+)\b",
    ):
        for m in re.finditer(pat, text):
            try:
                widths.append(int(m.group(1)))
            except ValueError:
                pass
    total = 1
    for width in widths:
        if 1 < width <= 10000:
            total *= width
    if total <= 1:
        return {}
    return {"declared_regression_search": list(range(min(total, 10000)))}


def _factor_spanning_text(claim: Claim, source: IngestedSource | None = None) -> str:
    return "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])


def _factor_benchmark_set_from_text(text: str) -> str:
    low = str(text or "").lower()
    if re.search(r"\bff\s*5\b|\bfama[- ]french\s+5\b|\bfive[- ]factor\b|\brmw\b|\bcma\b", low):
        return "ff5"
    if re.search(r"\bcarhart\b", low):
        return "carhart"
    if re.search(r"\bff\s*3\b|\bfama[- ]french\s+3\b|\bthree[- ]factor\b|\bsmb\b|\bhml\b", low):
        return "ff3"
    if re.search(r"\bcapm\b|\bmarket\s+factor\b|\bmkt[- ]rf\b", low):
        return "capm"
    return "ff3"


def _factor_benchmark_series(benchmark_set: str) -> list[str]:
    return {
        "capm": ["us_equity_ff3_mkt_rf"],
        "ff3": ["us_equity_ff3_mkt_rf", "us_equity_ff3_smb", "us_equity_ff3_hml"],
        "ff5": [
            "us_equity_ff5_mkt_rf",
            "us_equity_ff5_smb",
            "us_equity_ff5_hml",
            "us_equity_ff5_rmw",
            "us_equity_ff5_cma",
        ],
        "carhart": [
            "us_equity_ff3_mkt_rf",
            "us_equity_ff3_smb",
            "us_equity_ff3_hml",
            "us_equity_momentum_wml",
        ],
    }.get(benchmark_set, [])


def _factor_candidate_phrase(claim: Claim, source: IngestedSource | None = None) -> str:
    texts = [
        getattr(claim, "statement", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ]
    combined = " ".join(t for t in texts if t)
    patterns = (
        r"(?P<candidate>.+?)\s+(?:earns?|has|delivers?|shows?)\s+(?:a\s+)?(?:positive\s+)?alpha\b",
        r"(?:alpha|intercept)\s+(?:of|for)\s+(?P<candidate>.+?)\s+(?:after|controlling|net\b)",
        r"regress(?:ing|ion)?\s+(?P<candidate>.+?)\s+on\s+.+?\bfactors?\b",
    )
    for raw in texts + [combined]:
        if not raw:
            continue
        for pat in patterns:
            m = re.search(pat, raw, flags=re.IGNORECASE)
            if m:
                return _trim_series_phrase(m.group("candidate"))
    return _trim_series_phrase(combined)


def _factor_declared_statistic_from_text(claim: Claim) -> str:
    text = _factor_spanning_text(claim)
    cues = []
    for pat, label in (
        (r"\bt\s*[-=]\s*-?\d+(?:\.\d+)?\b|\bt[- ]stat(?:istic)?\b", "alpha_t_stat"),
        (r"\bintercept\b", "intercept"),
        (r"\balpha\b", "alpha"),
        (r"\br\s*(?:\^2|2)\b|\br-squared\b", "r2"),
    ):
        if re.search(pat, text, flags=re.IGNORECASE):
            cues.append(label)
    return ", ".join(cues) if cues else "alpha_t_stat"


def _factor_declared_search_grid(claim: Claim, benchmark_set: str) -> dict:
    text = _factor_spanning_text(claim).lower()
    grid: dict[str, list] = {}
    candidate_counts = []
    for pat in (
        r"\b(\d+)\s*[- ]?(?:candidate\s+)?factors?\b",
        r"\b(\d+)\s*[- ]?(?:anomal(?:y|ies)|signals?)\b",
        r"\b(?:search|grid|tested across|across)\s+(\d+)\b",
    ):
        for m in re.finditer(pat, text):
            try:
                candidate_counts.append(int(m.group(1)))
            except ValueError:
                pass
    if candidate_counts:
        n = max(1, min(max(candidate_counts), 10000))
        if n > 1:
            grid["candidate_factors"] = list(range(n))
    declared_sets = []
    for name, pat in (
        ("capm", r"\bcapm\b"),
        ("ff3", r"\bff\s*3\b|\bfama[- ]french\s+3\b|\bthree[- ]factor\b"),
        ("ff5", r"\bff\s*5\b|\bfama[- ]french\s+5\b|\bfive[- ]factor\b"),
        ("carhart", r"\bcarhart\b"),
    ):
        if re.search(pat, text):
            declared_sets.append(name)
    if not declared_sets:
        declared_sets = [benchmark_set]
    if len(declared_sets) > 1:
        grid["benchmark_sets"] = declared_sets
    return grid


def _factor_spanning_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for factor-spanning claims."""
    full_text = _factor_spanning_text(claim, source)
    catalog_names = _catalog_names()
    benchmark_set = _factor_benchmark_set_from_text(full_text)
    benchmark_factors = _factor_benchmark_series(benchmark_set)
    candidate_phrase = _factor_candidate_phrase(claim, source)
    binding_provenance: dict[str, dict] = {}
    benchmark_set_prov = {
        "kind": "benchmark_set",
        "benchmark_set": benchmark_set,
        "series": list(benchmark_factors),
        "description": benchmark_set,
        "score": 1.0,
        "confirmed": True,
        "why": f"declared benchmark family resolved to {benchmark_set}",
    }
    binding_provenance["benchmark_set"] = benchmark_set_prov
    for name in benchmark_factors:
        binding_provenance[name] = {
            "kind": "default_benchmark",
            "series": name,
            "score": 1.0,
            "confirmed": True,
            "why": f"default {benchmark_set} benchmark factor",
        }

    benchmark_set_names = set(benchmark_factors)
    candidate = _literal_series_in_text(candidate_phrase, catalog_names)
    if candidate in benchmark_set_names:
        candidate = ""
    if candidate:
        binding_provenance["candidate_factor"] = {
            "kind": "literal",
            "series": candidate,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(candidate),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": candidate_phrase,
            "why": f"literal catalog series {candidate} appeared in candidate phrase",
        }
    else:
        candidate_resolution = (
            resolve_series_from_prose(candidate_phrase, catalog_names)
            or resolve_series_from_prose(full_text, catalog_names)
        )
        if candidate_resolution and candidate_resolution.get("series") not in benchmark_set_names:
            candidate = candidate_resolution["series"]
            binding_provenance["candidate_factor"] = {
                "kind": "prose",
                "description": candidate_phrase,
                **candidate_resolution,
            }
    if not candidate:
        binding_provenance["candidate_factor"] = {
            "kind": "unresolved",
            "description": candidate_phrase,
            "confirmed": False,
            "why": "candidate factor prose did not resolve to a catalog series",
        }

    inputs = ([candidate] if candidate else []) + benchmark_factors
    statistic = _factor_declared_statistic_from_text(claim)
    param_grid = _factor_declared_search_grid(claim, benchmark_set)
    unknowns = []
    if not candidate:
        unknowns.append(
            "candidate factor series was not resolved from literal/prose bindings; "
            "operator must confirm candidate_factor"
        )
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "factor_spanning",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "factor_spanning",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            f"Deterministic factor-spanning test: regress candidate factor F on the declared "
            f"{benchmark_set.upper()} benchmark factors using the in-sample prefix only, freeze "
            "the beta vector, and test whether the benchmark-hedged residual alpha survives "
            "OOS and holdout through the normal P7/P8 stack."
        ),
        "inputs": inputs,
        "candidate_factor": candidate,
        "benchmark_set": benchmark_set,
        "benchmark_factors": benchmark_factors,
        "binding_provenance": binding_provenance,
        "estimator": "multivariate_ols_is_frozen_betas",
        "statistic": statistic,
        "param_grid": param_grid,
        "signal_logic": (
            "factor_spanning: fit F_t = alpha + beta'B_t on IS only; emit "
            "F_t - beta_IS'B_t as net residual alpha; no trading overlay"
        ),
        "kill_criterion": (
            "OOS/holdout residual alpha fails, 3-fold sign stability fails, or the deflated "
            "alpha statistic fails the verdict band"
        ),
        "expected_data_needs": "candidate and benchmark factor return Series on a common DatetimeIndex",
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Use plain Series only. "
            "Freeze all benchmark betas on the in-sample prefix and never refit on OOS "
            "or holdout rows. bars_per_year is the emitted factor-return observation rate."
        ),
        "_llm_mode": "deterministic-template",
    }


def _relative_sharpe_text(claim: Claim, source: IngestedSource | None = None) -> str:
    return "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])


def _relative_sharpe_phrases(
    claim: Claim, source: IngestedSource | None = None,
) -> tuple[str, str]:
    texts = [
        getattr(claim, "statement", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ]
    patterns = (
        r"(?P<candidate>[^.;:]+?)\s+(?:has|achieves?|delivers?|earns?|shows?|produces?)\s+"
        r"(?:a\s+)?higher\s+(?:sharpe(?:\s+ratio)?|risk[- ]adjusted\s+"
        r"(?:return|returns|performance))\s+than\s+(?P<benchmark>[^.;:,]+)",
        r"(?P<candidate>[^.;:]+?)\s+(?:outperforms?|beats?)\s+(?P<benchmark>[^.;:,]+?)\s+"
        r"on\s+(?:a\s+)?risk[- ]adjusted\s+basis",
        r"(?:the\s+)?sharpe(?:\s+ratio)?\s+of\s+(?P<candidate>[^.;:,]+?)\s+"
        r"(?:exceeds|is\s+higher\s+than)\s+(?:that\s+of\s+)?(?P<benchmark>[^.;:,]+)",
        r"(?P<candidate>[^.;:]+?)\s+(?:versus|vs\.?|compared\s+(?:with|to)|relative\s+to)\s+"
        r"(?P<benchmark>[^.;:,]+)",
    )
    for raw in texts:
        if not raw:
            continue
        for pattern in patterns:
            match = re.search(pattern, raw, flags=re.IGNORECASE)
            if match:
                return (
                    _trim_series_phrase(match.group("candidate")),
                    _trim_series_phrase(match.group("benchmark")),
                )
    return "", ""


def _relative_sharpe_leg(
    phrase: str, full_text: str, catalog_names: list[str], other: str = "",
) -> tuple[str, dict]:
    value = _literal_series_in_text(phrase, catalog_names)
    if value and value != other:
        return value, {
            "kind": "literal",
            "series": value,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(value),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": phrase,
            "why": f"literal catalog series {value} appeared in the declared leg phrase",
        }
    resolution = resolve_series_from_prose(phrase, catalog_names)
    if resolution is None and phrase:
        resolution = resolve_series_from_prose(full_text, catalog_names)
    if resolution and resolution.get("series") != other:
        return str(resolution["series"]), {
            "kind": "prose",
            "description": phrase,
            **resolution,
        }
    return "", {
        "kind": "unresolved",
        "description": phrase,
        "confirmed": False,
        "why": "declared relative-Sharpe leg did not resolve to a catalog series",
    }


def _relative_sharpe_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for benchmark-relative Sharpe claims."""
    full_text = _relative_sharpe_text(claim, source)
    candidate_phrase, benchmark_phrase = _relative_sharpe_phrases(claim, source)
    catalog_names = _catalog_names()
    candidate, candidate_prov = _relative_sharpe_leg(
        candidate_phrase, full_text, catalog_names,
    )
    benchmark, benchmark_prov = _relative_sharpe_leg(
        benchmark_phrase, full_text, catalog_names, other=candidate,
    )
    unknowns = []
    if not candidate:
        unknowns.append(
            "candidate return series was not resolved from literal/prose bindings; "
            "operator must confirm candidate"
        )
    if not benchmark:
        unknowns.append(
            "benchmark return series was not resolved from literal/prose bindings; "
            "operator must confirm benchmark"
        )
    inputs = [value for value in (candidate, benchmark) if value]
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "relative_sharpe",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "relative_sharpe",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic relative-Sharpe test: volatility-match the declared benchmark "
            "to the declared candidate using only the in-sample prefix, freeze that ratio, "
            "and test the signed candidate-minus-matched-benchmark series through P7/P8."
        ),
        "inputs": inputs,
        "candidate": candidate,
        "benchmark": benchmark,
        "binding_provenance": {
            "candidate": candidate_prov,
            "benchmark": benchmark_prov,
        },
        "estimator": "is_frozen_vol_match",
        "statistic": "sharpe_difference",
        "vol_match_formula": (
            "candidate - (sigma_candidate_is / sigma_benchmark_is) * benchmark"
        ),
        "param_grid": {},
        "signal_logic": (
            "relative_sharpe: on IS only compute sigma_candidate/sigma_benchmark; "
            "freeze the ratio and emit candidate_t - ratio_IS*benchmark_t; no trading overlay"
        ),
        "kill_criterion": (
            "OOS/holdout volatility-matched spread fails, 3-fold sign stability fails, "
            "or the deflated risk-adjusted statistic fails the verdict band"
        ),
        "expected_data_needs": (
            "exactly one candidate return Series and one benchmark return Series on a common "
            "DatetimeIndex"
        ),
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Freeze the volatility-match "
            "ratio on the in-sample prefix only and never recompute it on OOS or holdout. "
            "The coefficient is audit metadata, not a tradeable position."
        ),
        "_llm_mode": "deterministic-template",
    }


def _cross_sectional_text(claim: Claim, source: IngestedSource | None = None) -> str:
    return "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])


def _cross_sectional_characteristic_from_text(text: str) -> str:
    patterns = (
        r"\bsort(?:ed|s|ing)?\s+(?:stocks?|assets?|firms?|entities|securities)?\s*(?:by|on)\s+(?P<c>[^.;,()]+)",
        r"\brank(?:ed|s|ing)?\s+(?:stocks?|assets?|firms?|entities|securities)?\s*(?:by|on)\s+(?P<c>[^.;,()]+)",
        r"\b(?P<c>book[- ]to[- ]market|momentum|size|market\s+cap(?:italization)?|quality|profitability|investment|accruals?|asset\s+growth|leverage)\b",
    )
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            phrase = _trim_series_phrase(m.group("c"))
            phrase = re.split(
                r"\b(?:into|to\s+form|earns?|earn|has|shows?|delivers?|produces?|with)\b",
                phrase,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            return phrase.strip(" -")
    return ""


def _safe_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_") or "characteristic"


def _cross_sectional_n_buckets(text: str) -> int:
    return _claimed_bucket_count(text) or 10


def _cross_sectional_rebalance(text: str) -> str:
    return _claimed_rebalance(text) or "ME"


def _cross_sectional_declared_search_grid(claim: Claim, n_buckets: int) -> dict:
    text = _cross_sectional_text(claim).lower()
    grid: dict[str, list] = {}
    bucket_counts = []
    if re.search(r"\bdecile", text):
        bucket_counts.append(10)
    if re.search(r"\bquintile", text):
        bucket_counts.append(5)
    for m in re.finditer(r"\b(\d+)\s+(?:bucket|portfolio|group|fractile)s?\b", text):
        try:
            bucket_counts.append(max(2, int(m.group(1))))
        except ValueError:
            pass
    bucket_counts = sorted(set(bucket_counts))
    if len(bucket_counts) > 1:
        grid["n_buckets"] = bucket_counts
    elif bucket_counts and bucket_counts[0] != n_buckets:
        grid["n_buckets"] = [n_buckets, bucket_counts[0]]

    characteristic_counts = []
    for pat in (
        r"\b(\d+)\s*(?:candidate\s+)?characteristics?\b",
        r"\b(\d+)\s*(?:anomal(?:y|ies)|signals?)\b",
        r"\b(?:search|grid|tested across|across)\s+(\d+)\b",
    ):
        for m in re.finditer(pat, text):
            try:
                characteristic_counts.append(int(m.group(1)))
            except ValueError:
                pass
    if characteristic_counts:
        n = max(1, min(max(characteristic_counts), 10000))
        if n > 1:
            grid["characteristics"] = list(range(n))
    return grid


def _cross_sectional_sort_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for cross-sectional sort claims."""
    full_text = _cross_sectional_text(claim, source)
    characteristic = _cross_sectional_characteristic_from_text(full_text)
    n_buckets = _cross_sectional_n_buckets(full_text)
    rebalance = _cross_sectional_rebalance(full_text)
    hold = "1M" if rebalance in {"ME", "M"} else "1Q" if rebalance in {"QE", "Q"} else "1Y" if rebalance in {"YE", "Y"} else rebalance
    returns_table = "returns_panel"
    characteristic_key = _safe_key(characteristic) if characteristic else "characteristic"
    characteristic_table = f"{characteristic_key}_panel"
    binding_provenance = {
        "returns_panel": {
            "kind": "declared_panel",
            "panel": returns_table,
            "confirmed": False,
            "why": "returns panel table must be supplied by the operator/catalog",
        },
        "characteristic": {
            "kind": "prose" if characteristic else "unresolved",
            "description": characteristic or "unresolved characteristic",
            "characteristic": characteristic,
            "confirmed": bool(characteristic),
            "why": (
                "characteristic phrase extracted from the structural sort claim"
                if characteristic else
                "characteristic prose did not resolve"
            ),
        },
        "characteristic_panel": {
            "kind": "declared_panel",
            "panel": characteristic_table,
            "confirmed": False,
            "why": "point-in-time characteristic panel table must be supplied by the operator/catalog",
        },
    }
    unknowns = [
        "returns and characteristic panel tables must be confirmed; returns must declare survivorship=corrected"
    ]
    if not characteristic:
        unknowns.append("characteristic was not resolved from the sort claim")
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "cross_sectional_sort",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "cross_sectional_sort",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic cross-sectional sort test: sort the declared entity universe by "
            f"{characteristic or 'the declared characteristic'} at each {rebalance} rebalance, "
            f"form the top-minus-bottom {n_buckets}-bucket spread using only characteristics "
            "known as of the rebalance date, and send that spread through P7/P8."
        ),
        "inputs": [],
        "panel_inputs": {
            "returns": {"table": returns_table, "survivorship": "corrected"},
            "characteristic": {"table": characteristic_table},
        },
        "characteristic": characteristic,
        "n_buckets": n_buckets,
        "rebalance": rebalance,
        "hold": hold,
        "binding_provenance": binding_provenance,
        "estimator": "characteristic_sorted_top_minus_bottom",
        "statistic": "mean_spread",
        "param_grid": _cross_sectional_declared_search_grid(claim, n_buckets),
        "signal_logic": (
            "cross_sectional_sort: form_factor(returns_panel, characteristic_panel, "
            "n_buckets, rebalance, hold); no trading overlay"
        ),
        "kill_criterion": (
            "OOS/holdout top-minus-bottom spread fails, 3-fold sign stability fails, "
            "or the deflated spread statistic fails the verdict band"
        ),
        "expected_data_needs": (
            "survivorship-corrected returns Panel and point-in-time characteristic Panel "
            "with dates x entity columns"
        ),
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Reuse data.xsection.form_factor; "
            "it ranks using sig.loc[:rebalance] only. The returns panel must retain delisted "
            "entities during their live windows."
        ),
        "_llm_mode": "deterministic-template",
    }


def _event_study_text(claim: Claim, source: IngestedSource | None = None) -> str:
    return "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])


def _event_estimation_window(text: str) -> int:
    low = str(text or "").lower()
    for pat in (
        r"\bestimation\s+window\s*(?:of|=|:)?\s*(\d+)",
        r"\b(\d+)\s*(?:day|trading[- ]day)s?\s+estimation\s+window\b",
        r"\busing\s+(\d+)\s*(?:pre[- ]event|prior)\s*(?:day|trading[- ]day)s?\b",
    ):
        m = re.search(pat, low)
        if m:
            return max(5, int(m.group(1)))
    return 60


def _event_return_phrase(claim: Claim, source: IngestedSource | None = None) -> str:
    texts = [
        getattr(claim, "statement", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ]
    for raw in texts:
        if not raw:
            continue
        m = re.search(
            r"\babnormal\s+returns?\s+(?:of|for|on)\s+(?P<asset>[^.;,()\[\]]+)",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            return _trim_series_phrase(m.group("asset"))
    return _trim_series_phrase(" ".join(t for t in texts if t))


def _event_calendar_phrase(text: str) -> str:
    patterns = (
        r"\b(?P<event>earnings\s+announcements?|fomc\s+announcements?|index\s+additions?|halvings?|listings?)\b",
        r"\b(?:around|following|after)\s+(?P<event>[^.;,()\[\]]+?)\s+(?:events?|announcements?)\b",
        r"\b(?P<event>[^.;,()\[\]]+?)\s+(?:event\s+calendar|events?|announcements?)\b",
    )
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return _trim_series_phrase(m.group("event"))
    return "event_calendar"


def _event_declared_search_grid(claim: Claim, window: tuple[int, int], baseline: str) -> dict:
    text = _event_study_text(claim).lower()
    grid: dict[str, list] = {}
    windows = []
    for m in re.finditer(r"\[\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\]", text):
        start, end = int(m.group(1)), int(m.group(2))
        if start <= end:
            windows.append([start, end])
    windows = [w for i, w in enumerate(windows) if w not in windows[:i]]
    if len(windows) > 1:
        grid["windows"] = windows
    baselines = []
    if re.search(r"\bmean[- ]adjusted\b|\bconstant[- ]mean\b|\bhistorical\s+mean\b", text):
        baselines.append("mean_adjusted")
    if re.search(r"\bmarket[- ]model\b|\bmarket\s+adjusted\b|\bcapm[- ]adjusted\b", text):
        baselines.append("market_model")
    baselines = [b for i, b in enumerate(baselines) if b not in baselines[:i]]
    if len(baselines) > 1:
        grid["baselines"] = baselines
    event_counts = []
    for pat in (
        r"\b(\d+)\s*(?:event\s+)?windows?\b",
        r"\b(\d+)\s*baselines?\b",
        r"\b(?:search|grid|tested across|across)\s+(\d+)\b",
    ):
        for m in re.finditer(pat, text):
            event_counts.append(max(1, min(int(m.group(1)), 10000)))
    if event_counts and max(event_counts) > 1:
        grid["declared_event_study_specs"] = list(range(max(event_counts)))
    if not grid and (list(window) != [0, 5] or baseline != "mean_adjusted"):
        return {}
    return grid


def _event_study_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for event-study claims."""
    full_text = _event_study_text(claim, source)
    catalog_names = _catalog_names()
    return_phrase = _event_return_phrase(claim, source)
    binding_provenance: dict[str, dict] = {}
    return_series = _literal_series_in_text(return_phrase, catalog_names)
    if return_series:
        binding_provenance["return_series"] = {
            "kind": "literal",
            "series": return_series,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(return_series),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": return_phrase,
            "why": f"literal catalog series {return_series} appeared in return-series phrase",
        }
    else:
        resolution = (
            resolve_series_from_prose(return_phrase, catalog_names)
            or resolve_series_from_prose(full_text, catalog_names)
        )
        if resolution:
            return_series = resolution["series"]
            binding_provenance["return_series"] = {
                "kind": "prose",
                "description": return_phrase,
                **resolution,
            }
    if not return_series:
        binding_provenance["return_series"] = {
            "kind": "unresolved",
            "description": return_phrase,
            "confirmed": False,
            "why": "return-series prose did not resolve to a catalog series",
        }

    window = _claimed_event_window(full_text) or (0, 5)
    baseline = _claimed_baseline(full_text) or "mean_adjusted"
    estimation_window = _event_estimation_window(full_text)
    calendar_phrase = _event_calendar_phrase(full_text)
    calendar_table = f"{_safe_key(calendar_phrase)}_event_calendar"
    binding_provenance["event_calendar"] = {
        "kind": "declared_table",
        "table": calendar_table,
        "description": calendar_phrase,
        "confirmed": False,
        "why": "event calendar table must be supplied by the operator/catalog",
    }
    inputs = [return_series] if return_series else []
    market_series = ""
    if baseline == "market_model":
        market_series = _literal_series_in_text(full_text, catalog_names)
        if market_series and market_series == return_series:
            market_series = ""
        if market_series:
            inputs.append(market_series)
    unknowns = ["event calendar table must be confirmed and supplied with a date column"]
    if not return_series:
        unknowns.append("return series was not resolved from literal/prose bindings")
    if baseline == "market_model" and not market_series:
        unknowns.append("market_model baseline requires a market_series binding")
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "event_study",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "event_study",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic event-study test: estimate the declared baseline strictly "
            "before each event, compute abnormal returns over the declared event window, "
            "emit one CAR observation per event, and test average CAR through P7/P8."
        ),
        "inputs": inputs,
        "return_series": return_series,
        "event_calendar": {"table": calendar_table, "date_col": "date"},
        "window": list(window),
        "estimation_window": int(estimation_window),
        "baseline": baseline,
        "market_series": market_series,
        "binding_provenance": binding_provenance,
        "statistic": "average_car",
        "param_grid": _event_declared_search_grid(claim, window, baseline),
        "signal_logic": (
            "event_study: fit mean_adjusted or market_model baseline on rows strictly "
            "before event date; emit CAR_e over window; no trading overlay"
        ),
        "kill_criterion": (
            "OOS/holdout average CAR fails, 3-fold sign stability fails, or the deflated "
            "CAR statistic fails the verdict band"
        ),
        "expected_data_needs": "return Series plus declared event-calendar table with a date column",
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Baseline estimation uses "
            "only the fixed pre-event window ending strictly before the event date. "
            "bars_per_year is events per year, not 252 calendar bars."
        ),
        "_llm_mode": "deterministic-template",
    }


def _forecast_skill_text(claim: Claim, source: IngestedSource | None = None) -> str:
    return "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])


def _forecast_skill_phrases(claim: Claim, source: IngestedSource | None = None) -> tuple[str, str, str, str]:
    texts = [
        getattr(claim, "statement", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ]
    combined = " ".join(t for t in texts if t)
    model_phrase = ""
    target_phrase = ""
    benchmark_phrase = ""
    for raw in texts + [combined]:
        if not raw:
            continue
        m = re.search(
            r"(?P<model>[^.;:\n]+?)\s+(?:forecasts?|predicts?|prediction\s+of)\s+"
            r"(?P<target>[^.;:\n]+?)\s+(?:better\s+than|beats?|outperforms?|relative\s+to|against)\s+"
            r"(?P<bench>[^.;:\n]+)",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            return (
                _trim_series_phrase(m.group("model")),
                _trim_series_phrase(m.group("target")),
                _trim_series_phrase(m.group("bench")),
                raw,
            )
        m = re.search(
            r"(?P<model>[^.;:\n]+?)\s+(?:beats?|outperforms?)\s+(?:the\s+)?"
            r"(?P<bench>random[- ]walk|benchmark|naive|historical\s+mean)[^.;:\n]*?"
            r"(?:forecast(?:s|ing)?|for|on|of)\s+(?P<target>[^.;:\n]+)",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            return (
                _trim_series_phrase(m.group("model")),
                _trim_series_phrase(m.group("target")),
                _trim_series_phrase(m.group("bench")),
                raw,
            )
        if not target_phrase:
            m = re.search(
                r"(?:forecast(?:s|ing)?|predict(?:s|ing)?)\s+(?P<target>[^.;:\n]+?)\s+"
                r"(?:out[- ]of[- ]sample|oos|with|using|by)\b",
                raw,
                flags=re.IGNORECASE,
            )
            if m:
                target_phrase = _trim_series_phrase(m.group("target"))
    if not model_phrase:
        model_phrase = _trim_series_phrase(combined)
    if not target_phrase:
        target_phrase = _trim_series_phrase(combined)
    return model_phrase, target_phrase, benchmark_phrase or combined, combined


def _forecast_declared_statistic_from_text(claim: Claim) -> str:
    text = _forecast_skill_text(claim)
    cues = []
    for pat, label in (
        (r"\bdiebold[- ]mariano\b", "diebold_mariano"),
        (r"\bclark[- ]west\b", "clark_west"),
        (r"\bmsfe\b", "msfe"),
        (r"\bmspe\b", "mspe"),
        (r"\brmse\b", "rmse"),
        (r"\bout[- ]of[- ]sample\s+r\s*(?:\^2|2)\b|\boos\s+r\s*(?:\^2|2)\b", "oos_r2"),
    ):
        if re.search(pat, text, flags=re.IGNORECASE):
            cues.append(label)
    return ", ".join(cues) if cues else "loss_differential_mean"


def _forecast_declared_search_grid(claim: Claim, benchmark_method: str, explicit_benchmark: str) -> dict:
    text = _forecast_skill_text(claim).lower()
    grid: dict[str, list] = {}
    counts = []
    for pat in (
        r"\b(\d+)\s*[- ]?(?:forecasting\s+)?models?\b",
        r"\b(\d+)\s*[- ]?(?:spec|specification|specifications)\b",
        r"\b(?:search|grid|tested across|across)\s+(\d+)\b",
    ):
        for m in re.finditer(pat, text):
            counts.append(max(1, min(int(m.group(1)), 10000)))
    if counts and max(counts) > 1:
        grid["declared_forecast_models"] = list(range(max(counts)))
    benchmarks = []
    if explicit_benchmark:
        benchmarks.append(explicit_benchmark)
    if benchmark_method:
        benchmarks.append(benchmark_method)
    if re.search(r"\brandom[- ]walk\b|\bnaive\b|\bpersistence\b", text) and "random_walk" not in benchmarks:
        benchmarks.append("random_walk")
    if re.search(r"\bhistorical\s+mean\b|\bexpanding\s+mean\b", text) and "historical_mean" not in benchmarks:
        benchmarks.append("historical_mean")
    if len(benchmarks) > 1:
        grid["benchmarks"] = benchmarks
    return grid


def _forecast_skill_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for forecast-skill claims."""
    full_text = _forecast_skill_text(claim, source)
    catalog_names = _catalog_names()
    model_phrase, target_phrase, benchmark_phrase, relation_text = _forecast_skill_phrases(claim, source)
    binding_provenance: dict[str, dict] = {}

    model_forecast = _literal_series_in_text(model_phrase, catalog_names)
    if model_forecast:
        binding_provenance["model_forecast"] = {
            "kind": "literal",
            "series": model_forecast,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(model_forecast),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": model_phrase,
            "why": f"literal catalog series {model_forecast} appeared in model-forecast phrase",
        }
    else:
        model_resolution = (
            resolve_series_from_prose(model_phrase, catalog_names)
            or _resolve_signal_alias_from_prose(model_phrase, catalog_names)
            or resolve_series_from_prose(relation_text, catalog_names)
            or _resolve_signal_alias_from_prose(relation_text, catalog_names)
        )
        if model_resolution:
            model_forecast = model_resolution["series"]
            binding_provenance["model_forecast"] = {
                "kind": "prose",
                "description": model_phrase,
                **model_resolution,
            }
    if not model_forecast:
        binding_provenance["model_forecast"] = {
            "kind": "unresolved",
            "description": model_phrase,
            "confirmed": False,
            "why": "model-forecast prose did not resolve to a catalog series",
        }

    target = _literal_series_in_text(target_phrase, catalog_names)
    if target:
        binding_provenance["target"] = {
            "kind": "literal",
            "series": target,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(target),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": target_phrase,
            "why": f"literal catalog series {target} appeared in target phrase",
        }
    else:
        target_resolution = (
            resolve_series_from_prose(target_phrase, catalog_names)
            or resolve_series_from_prose(relation_text, catalog_names)
            or resolve_series_from_prose(full_text, catalog_names)
        )
        if target_resolution:
            target = target_resolution["series"]
            binding_provenance["target"] = {
                "kind": "prose",
                "description": target_phrase,
                **target_resolution,
            }
    if not target:
        binding_provenance["target"] = {
            "kind": "unresolved",
            "description": target_phrase,
            "confirmed": False,
            "why": "target prose did not resolve to a catalog series",
        }

    benchmark_method = _forecast_benchmark_method(benchmark_phrase or full_text)
    explicit_benchmark = ""
    benchmark = {}
    if not benchmark_method:
        benchmark_resolution = resolve_series_from_prose(benchmark_phrase, catalog_names)
        if benchmark_resolution and benchmark_resolution.get("series") not in {model_forecast, target}:
            explicit_benchmark = benchmark_resolution["series"]
            binding_provenance["benchmark"] = {
                "kind": "prose",
                "description": benchmark_phrase,
                **benchmark_resolution,
            }
    if explicit_benchmark:
        benchmark = explicit_benchmark
    elif benchmark_method:
        benchmark = {"kind": "implied", "method": benchmark_method}
        binding_provenance["benchmark"] = {
            "kind": "implied",
            "method": benchmark_method,
            "confirmed": True,
            "why": f"declared implied benchmark resolved to {benchmark_method}",
        }
    else:
        binding_provenance["benchmark"] = {
            "kind": "unresolved",
            "description": benchmark_phrase,
            "confirmed": False,
            "why": "benchmark must be an explicit series or a declared implied random_walk/historical_mean",
        }

    inputs = []
    if model_forecast:
        inputs.append(model_forecast)
    if target:
        inputs.append(target)
    if explicit_benchmark:
        inputs.append(explicit_benchmark)
    unknowns = []
    if not model_forecast or not target:
        unknowns.append(
            "model forecast and target series were not both resolved from literal/prose bindings"
        )
    if not benchmark:
        unknowns.append(
            "benchmark forecast was not resolved; declare an explicit benchmark series or "
            "an implied random_walk/historical_mean benchmark"
        )
    statistic = _forecast_declared_statistic_from_text(claim)
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "forecast_skill",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "forecast_skill",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic forecast-skill test: compare the declared model forecast F_t "
            "with the declared benchmark forecast B_t on the declared realized target Y_t, "
            "emit the squared-loss differential (B_t-Y_t)^2 - (F_t-Y_t)^2, and test "
            "whether positive forecast skill survives OOS and holdout through P7/P8."
        ),
        "inputs": inputs,
        "model_forecast": model_forecast,
        "target": target,
        "benchmark": benchmark,
        "binding_provenance": binding_provenance,
        "loss": "squared_error",
        "statistic": statistic,
        "param_grid": _forecast_declared_search_grid(claim, benchmark_method, explicit_benchmark),
        "signal_logic": (
            "forecast_skill: emit (B_t - Y_t)^2 - (F_t - Y_t)^2 as the loss "
            "differential; positive means model beats benchmark; no trading overlay"
        ),
        "kill_criterion": (
            "OOS/holdout loss differential fails, 3-fold sign stability fails, or the "
            "deflated Diebold-Mariano-style statistic fails the verdict band"
        ),
        "expected_data_needs": (
            "model forecast and realized target Series on a common DatetimeIndex; explicit "
            "benchmark Series only when the claim declares one"
        ),
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Constructed benchmarks are "
            "strictly causal: random_walk uses Y.shift(1), historical_mean uses "
            "expanding_mean(Y).shift(1). v1 uses the DM loss differential; Clark-West for "
            "nested forecasts is a future refinement."
        ),
        "_llm_mode": "deterministic-template",
    }


def _formulaic_text(claim: Claim, source: IngestedSource | None = None) -> str:
    return "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])


def _formulaic_clean_value(value: str) -> str:
    text = str(value or "").strip().strip(",").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"', "`"}:
        return text[1:-1].strip()
    return text


def _formulaic_field(text: str, field: str) -> str:
    pat = rf"\b{re.escape(field)}\s*[:=]\s*(?P<value>[^\n;]+)"
    m = re.search(pat, text, flags=re.IGNORECASE)
    return _formulaic_clean_value(m.group("value")) if m else ""


def _formulaic_signal_expr(text: str) -> str:
    m = re.search(
        r"\bsignal\s*(?:formula|dsl)?\s*[:=]\s*(?P<value>[^\n;]+)",
        text,
        flags=re.IGNORECASE,
    )
    return _formulaic_clean_value(m.group("value")) if m else ""


def _formulaic_position_map(text: str) -> str:
    raw = _formulaic_field(text, "position_map").lower().replace("-", "_")
    if raw.startswith("zscore_clip"):
        return "zscore_clip"
    return "sign"


def _formulaic_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for explicitly declared formulaic-signal claims."""
    full_text = _formulaic_text(claim, source)
    signal = _formulaic_signal_expr(full_text)
    trade_series = _formulaic_field(full_text, "trade_series")
    funding_pnl_series = _formulaic_field(full_text, "funding_pnl_series")
    position_map = _formulaic_position_map(full_text)
    formula_names: set[str] = set()
    unknowns: list[str] = []
    try:
        from . import formulaic_signal

        formula_names = formulaic_signal.referenced_names(signal)
    except Exception as exc:  # noqa: BLE001
        unknowns.append(f"signal formula did not parse under formulaic_signal DSL: {exc}")
    inputs = {str(x or "").strip() for x in formula_names if str(x or "").strip()}
    if trade_series:
        inputs.add(trade_series)
    else:
        unknowns.append("trade_series was not declared")
    if funding_pnl_series:
        inputs.add(funding_pnl_series)
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "formulaic_signal",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "formulaic_signal",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic formulaic signal test: parse the declared DSL formula into S_t, "
            "map to P_t, apply one-bar-lagged exposure to trade_series returns, subtract "
            "turnover costs, and include optional funding cash-flow in the executor."
        ),
        "inputs": sorted(inputs),
        "trade_series": trade_series,
        "signal": signal,
        "position_map": position_map,
        "funding_pnl_series": funding_pnl_series or None,
        "binding_provenance": {
            "signal_names": sorted(formula_names),
            "trade_series": {"series": trade_series, "confirmed": bool(trade_series)},
            "funding_pnl_series": {
                "series": funding_pnl_series or None,
                "confirmed": bool(funding_pnl_series),
            },
        },
        "param_grid": {},
        "signal_logic": (
            "formulaic_signal: parse DSL; P_t=position_map(S_t); "
            "net_t=P_(t-1)*ret_t - turnover_costs; if funding_pnl_series is declared, "
            "net_t += -P_(t-1)*funding_t"
        ),
        "kill_criterion": (
            "OOS/holdout net return fails, 3-fold sign stability fails, or the deflated "
            "net-return statistic fails the verdict band"
        ),
        "expected_data_needs": "DatetimeIndex Series for every input, with trade_series as prices",
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Parser whitelist is ast "
            "Expression/BinOp/UnaryOp/Call/Name/Constant with the audited operator table. "
            "No look-ahead: executor applies the one-bar position delay exactly once."
        ),
        "_llm_mode": "deterministic-template",
    }


def _predictive_regression_spec(claim: Claim, source: IngestedSource) -> dict:
    """Deterministic ModuleSpec for predictive-regression claims.

    The template binds claim prose to catalog series only through deterministic,
    recorded literal/prose/derived-series proposals. The operator can review
    predictor/target ordering before the trusted deterministic executor runs; no
    trading overlay or LLM-generated code is introduced.
    """
    horizon = _predictive_horizon_from_text(claim)
    catalog_names = _catalog_names()
    predictor_phrase, target_phrase, relation_text = _predictive_relation_phrases(claim, source)
    full_text = "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])
    binding_provenance: dict[str, dict] = {}

    predictor = _literal_series_in_text(predictor_phrase, catalog_names)
    if predictor:
        binding_provenance["predictor"] = {
            "kind": "literal",
            "series": predictor,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(predictor),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": predictor_phrase,
            "why": f"literal catalog series {predictor} appeared in predictor phrase",
        }
    else:
        predictor_resolution = (
            resolve_series_from_prose(predictor_phrase, catalog_names)
            or _resolve_signal_alias_from_prose(predictor_phrase, catalog_names)
            or resolve_series_from_prose(relation_text, catalog_names)
            or _resolve_signal_alias_from_prose(relation_text, catalog_names)
            or resolve_series_from_prose(full_text, catalog_names)
            or _resolve_signal_alias_from_prose(full_text, catalog_names)
        )
        if predictor_resolution:
            predictor = predictor_resolution["series"]
            binding_provenance["predictor"] = {
                "kind": "prose",
                "description": predictor_phrase,
                **predictor_resolution,
            }
    if not predictor:
        binding_provenance["predictor"] = {
            "kind": "unresolved",
            "description": predictor_phrase,
            "confirmed": False,
            "why": "predictor prose did not resolve to a catalog series",
        }

    target = _literal_series_in_text(target_phrase, catalog_names)
    if target:
        binding_provenance["target"] = {
            "kind": "literal",
            "series": target,
            "score": 1.0,
            "matched_tokens": _series_resolver_tokens(target),
            "full_coverage": True,
            "unmatched_name_tokens": [],
            "description": target_phrase,
            "why": f"literal catalog series {target} appeared in target phrase",
        }
    else:
        target_resolution = (
            resolve_derived_series(target_phrase, catalog_names, horizon)
            or resolve_derived_series(relation_text, catalog_names, horizon)
            or resolve_derived_series(full_text, catalog_names, horizon)
        )
        if target_resolution:
            target = target_resolution
            binding_provenance["target"] = {
                **target_resolution,
                "kind": "derived",
                "description": target_phrase,
            }
        else:
            prose_target = (
                resolve_series_from_prose(target_phrase, catalog_names)
                or resolve_series_from_prose(relation_text, catalog_names)
            )
            if prose_target:
                target = prose_target["series"]
                binding_provenance["target"] = {
                    "kind": "prose",
                    "description": target_phrase,
                    **prose_target,
                }
    if not target:
        binding_provenance["target"] = {
            "kind": "unresolved",
            "description": target_phrase,
            "confirmed": False,
            "why": "target prose did not resolve to a catalog series",
        }

    inputs = []
    if predictor:
        inputs.append(predictor)
    if target:
        inputs.append(target)
    statistic = _declared_statistic_from_text(claim)
    param_grid = _predictive_declared_search_grid(claim)
    unknowns = []
    if not predictor or not target:
        unknowns.append(
            "predictor and target series were not both resolved from literal/prose bindings; "
            "operator must confirm inputs[0]=predictor and inputs[1]=target"
        )
    return {
        "module_id": f"auto_{claim.claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": "predictive_regression",
        "strategy_family": declared_strategy_family(claim, source),
        "claim_type": "predictive_regression",
        "source": source.source_id,
        "claim_statement": claim.statement,
        "claim_source_span": claim.source_span,
        "claim_mechanism": claim.mechanism,
        "claim_translation": (
            "Deterministic predictive-regression test: align the declared predictor X_t "
            f"with declared target Y_t+h at horizon {horizon}, fit the relationship sign "
            "and standardization moments on the in-sample prefix only, and test whether "
            "the predictive direction survives OOS and holdout through the normal P7/P8 stack."
        ),
        "inputs": inputs[:2],
        "predictor": predictor,
        "target": target,
        "binding_provenance": binding_provenance,
        "horizon": horizon,
        "estimator": "single_predictor_ols_covariance_sign",
        "statistic": statistic,
        "param_grid": param_grid,
        "signal_logic": (
            "predictive_regression: emit s*zscore_IS(X_t)*zscore_IS(Y_t+h), with "
            "positions=s*zscore_IS(X_t); no trading overlay"
        ),
        "kill_criterion": (
            "OOS/holdout predictive direction fails, 3-fold sign stability fails, or "
            "the deflated predictive-return statistic fails the verdict band"
        ),
        "expected_data_needs": "predictor and target Series on a common DatetimeIndex",
        "unknowns": unknowns,
        "implementation_notes": (
            "Deterministic trusted module; no Docker/impl_gen. Emit non-overlapping "
            "h-sampled observations at aligned positions 0, h, 2h, ...; freeze sign "
            "and z-score moments on in-sample rows whose target timestamps remain "
            "in-sample. bars_per_year is the emitted observation rate, with no second "
            "division by horizon."
        ),
        "_llm_mode": "deterministic-template",
    }
