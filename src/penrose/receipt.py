"""Layer-2 reconstruction receipts.

Receipts are observability artifacts. Builders and writers must fail open at
call sites; nothing here is allowed to participate in verdict logic.
"""
from __future__ import annotations

import json
import math
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from . import __version__, config, storage
from .audit import config_fingerprint, platform_tuple
from .commons import (
    build_receipt as build_commons_receipt,
    canonical_json,
    config_hash,
    data_footprint_from_row,
    gate_config_block,
    merkle_root,
    sha256_json,
)

SCHEMA_VERSION = 1
REPRODUCIBILITY_CLASSES = {"OPEN", "GATED", "PRIVATE"}
KEYLESS_OR_FETCHABLE_OPEN = {
    "fred",
    "stooq",
    "kenfrench",
    "coinbase",
    "coinbase-live",
    "kraken",
    "kraken-live",
    "binance",
    "binance-derived",
    "deribit",
    "deribit-live",
}
GATED_MARKERS = {
    "crsp",
    "taq",
    "databento",
    "polygon",
    "tiingo",
    "alpaca",
    "alphavantage",
    "kalshi",
    "vendor",
    "paid",
    "licensed",
    "rate-limited",
    "rate_limited",
}
PRIVATE_MARKERS = {
    "byo",
    "local",
    "private",
    "file:",
    "path:",
    "pysystemtrade",
    "penrose_data_dir",
}
DEFLOATING_STAT_KEYS = (
    "psr",
    "dsr",
    "oos_sharpe",
    "edge_t",
    "three_fold",
    "capacity_usd",
    "n_trades",
    "n_oos",
    "n_trials",
    "holdout",
    "tail",
    "regime",
    "resolution",
    "cost_sensitivity",
    "cpcv",
    "corpus_isolation",
    "power_sufficient",
    "mde_ic",
    "bootstrap_edge_ci",
    "permutation_p",
    "walk_forward_is",
    "cpcv_overfit_prob",
    "tail_risk",
)
REPLAY_STAT_KEYS = ("psr", "dsr", "oos_sharpe", "edge_t", "n_trials", "n_oos", "holdout")
DEFAULT_REPLAY_TOLERANCE = {"rel_tol": 1e-6, "abs_tol": 1e-9}
REPLAY_FIDELITY_FIELDS = (
    "cost_frac",
    "cost_frac_source",
    "search_cohort_id",
    "search_denominator",
    "pre_holdout_verdict",
    "holdout_outcome",
    "holdout_consumed",
)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_plain(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _has_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj
    return hasattr(obj, key)


def _first_present(*items: tuple[Any, str, str]) -> tuple[Any, str]:
    for obj, key, source in items:
        if _has_key(obj, key):
            value = _get(obj, key)
            if value is not None:
                return value, source
    return None, "absent"


def _float_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _decision_metrics(decision: Any) -> dict:
    metrics = _get(decision, "metrics", {}) or {}
    return metrics if isinstance(metrics, dict) else {}


def _cost_frac_from_inputs(
    *,
    explicit: float | None,
    run_log: dict | None,
    decision: Any,
) -> tuple[float, str]:
    explicit_cost = _float_or_none(explicit)
    if explicit_cost is not None:
        return explicit_cost, "explicit_arg"
    if isinstance(run_log, dict) and "cost_frac" in run_log:
        run_cost = _float_or_none(run_log.get("cost_frac"))
        if run_cost is not None:
            return run_cost, "run_log.cost_frac"
    metrics = _decision_metrics(decision)
    for key in ("cost_frac", "configured_cost_frac"):
        if key in metrics:
            metric_cost = _float_or_none(metrics.get(key))
            if metric_cost is not None:
                return metric_cost, f"decision.metrics.{key}"
    cost_sensitivity = metrics.get("cost_sensitivity")
    if isinstance(cost_sensitivity, dict) and "configured_cost_frac" in cost_sensitivity:
        metric_cost = _float_or_none(cost_sensitivity.get("configured_cost_frac"))
        if metric_cost is not None:
            return metric_cost, "decision.metrics.cost_sensitivity.configured_cost_frac"
    return 0.0, "absent_default_0.0"


def _holdout_outcome_from_inputs(decision: Any, rec: dict | None) -> tuple[dict, str]:
    metrics = _decision_metrics(decision)
    if "holdout" in metrics and isinstance(metrics.get("holdout"), dict):
        return _plain(metrics.get("holdout") or {}), "decision.metrics.holdout"
    stages = (rec or {}).get("stages") if isinstance((rec or {}).get("stages"), dict) else {}
    if "holdout" in stages and isinstance(stages.get("holdout"), dict):
        return _plain(stages.get("holdout") or {}), "rec.stages.holdout"
    if isinstance(rec, dict) and isinstance(rec.get("holdout"), dict):
        return _plain(rec.get("holdout") or {}), "rec.holdout"
    return {}, "absent_empty"


def _holdout_was_consumed(holdout_outcome: dict) -> bool:
    if not isinstance(holdout_outcome, dict) or not holdout_outcome:
        return False
    if holdout_outcome.get("refused") is True or holdout_outcome.get("not_consulted") is True:
        return False
    return any(key in holdout_outcome for key in ("holdout_sharpe", "holdout_psr", "nbars"))


def _pre_holdout_verdict(decision: Any, rec: dict | None, holdout_outcome: dict) -> str:
    metrics = _decision_metrics(decision)
    for key in ("pre_holdout_verdict", "pre_holdout"):
        value = metrics.get(key)
        if value:
            return str(value)
    if isinstance(rec, dict):
        for key in ("pre_holdout_verdict", "pre_holdout"):
            value = rec.get(key)
            if isinstance(value, dict):
                value = value.get("verdict")
            if value:
                return str(value)
    final_verdict = str(_get(decision, "verdict") or "")
    if _holdout_was_consumed(holdout_outcome) and final_verdict == "research-supported":
        return "watch"
    return final_verdict


def _series_name(value: Any) -> str:
    if isinstance(value, dict):
        return str(
            value.get("series")
            or value.get("base_series")
            or value.get("id")
            or value.get("name")
            or value.get("key")
            or ""
        ).strip()
    return str(value or "").strip()


def spec_input_names(spec: dict | None) -> list[str]:
    """Return declared input series/panel names from a runnable spec."""
    if not isinstance(spec, dict):
        return []
    names: list[str] = []
    for raw in spec.get("inputs") or []:
        name = _series_name(raw)
        if name:
            names.append(name)
    for key in ("predictor", "target", "candidate_factor", "return_series", "market_series",
                "model_forecast", "benchmark_forecast", "benchmark_series", "trade_series",
                "funding_pnl_series"):
        name = _series_name(spec.get(key))
        if name:
            names.append(name)
    for raw in spec.get("benchmark_factors") or []:
        name = _series_name(raw)
        if name:
            names.append(name)
    panel_inputs = spec.get("panel_inputs") if isinstance(spec.get("panel_inputs"), dict) else {}
    for raw in panel_inputs.values():
        name = _series_name(raw)
        if name:
            names.append(name)
    event_calendar = _series_name(spec.get("event_calendar"))
    if event_calendar:
        names.append(event_calendar)
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _text_blob(*values: Any) -> str:
    return " ".join(str(v or "").lower() for v in values)


def classify_reproducibility(spec: dict | None = None, provenance: dict | None = None,
                             bundle: Any = None) -> str:
    """Conservative receipt reproducibility classifier.

    False OPEN is the dangerous error, so unknown non-empty provenance markers
    that look local/private win PRIVATE; known licensed/rate-limited markers win
    GATED; otherwise shipped keyless/fetchable inputs are OPEN.
    """
    provenance = provenance if isinstance(provenance, dict) else {}
    blob = _text_blob(spec, provenance)
    if any(marker in blob for marker in PRIVATE_MARKERS):
        return "PRIVATE"
    if any(marker in blob for marker in GATED_MARKERS):
        return "GATED"

    vendors = set()
    footprint = data_footprint_from_row({"data_provenance": provenance})
    vendors.update(str(v).lower() for v in footprint.get("vendors") or [])
    bundle_map = provenance.get("bundle") if isinstance(provenance.get("bundle"), dict) else {}
    for name, info in bundle_map.items():
        if isinstance(info, dict):
            vendors.add(str(info.get("vendor") or info.get("source") or info.get("provenance") or name).lower())
        else:
            vendors.add(str(info).lower())
    if bundle is not None:
        series_map = getattr(bundle, "series", {}) or {}
        series_items = (
            dict.items(series_map) if isinstance(series_map, dict) else series_map.items()
        )
        for name, series in series_items:
            prov = str(getattr(series, "provenance", "") or getattr(series, "note", "") or name).lower()
            vendors.add(prov)

    if any(any(marker in vendor for marker in PRIVATE_MARKERS) for vendor in vendors):
        return "PRIVATE"
    if any(any(marker in vendor for marker in GATED_MARKERS) for vendor in vendors):
        return "GATED"

    inputs = spec_input_names(spec)
    # F1: no declared inputs means the reconstruction is unknown here (e.g. a claim killed before
    # spec-gen). We cannot prove public reproducibility from nothing, so never stamp OPEN.
    if not inputs:
        return "GATED"
    try:
        from .data import vendors as vendor_registry

        default_series = getattr(vendor_registry, "DEFAULT_SERIES", {}) or {}
    except Exception:  # noqa: BLE001
        default_series = {}
    for name in inputs:
        default_spec = default_series.get(name)
        if isinstance(default_spec, dict):
            vendor = str(default_spec.get("vendor") or "").lower()
            if vendor in KEYLESS_OR_FETCHABLE_OPEN:
                continue
            if vendor:
                return "GATED"
        # F3: an input is OPEN only if it RESOLVES to a keyless-open vendor — never because its
        # NAME merely contains an exchange substring (e.g. a BYO file named "kraken_export").
        if name in (getattr(bundle, "series", {}) or {}):
            series = getattr(bundle, "series", {}).get(name)
            prov = str(getattr(series, "provenance", "") or "").lower()
            if any(marker in prov for marker in PRIVATE_MARKERS):
                return "PRIVATE"
            if any(marker in prov for marker in GATED_MARKERS):
                return "GATED"
            if any(vendor in prov for vendor in KEYLESS_OR_FETCHABLE_OPEN):
                continue
            return "GATED"
        # Unknown declared input, not resolvable to a keyless-open vendor -> not provably public.
        return "GATED"
    return "OPEN"


def _series_merkle_roots(bundle: Any = None, names: list[str] | None = None) -> dict[str, str]:
    if bundle is None:
        return {}
    series_map = getattr(bundle, "series", {}) or {}
    keys = names or sorted(str(k) for k in series_map.keys())
    roots: dict[str, str] = {}
    for key in sorted(str(k) for k in keys):
        series = series_map.get(key)
        data = getattr(series, "data", None)
        if data is None:
            continue
        try:
            roots[key] = merkle_root(data)
        except Exception:  # noqa: BLE001
            continue
    return roots


def data_fingerprint(footprint: dict, series_roots: dict[str, str]) -> str:
    return sha256_json({"data_footprint": footprint or {}, "series_merkle_roots": series_roots or {}})


def claim_section(claim: Any, source: Any = None, spec: dict | None = None) -> dict:
    return {
        "source_id": str(_get(claim, "source_id") or _get(source, "source_id") or ""),
        "title": str(_get(source, "title") or _get(claim, "source_title") or ""),
        "url": str(_get(source, "url") or _get(claim, "url") or ""),
        "source_span": str(_get(claim, "source_span") or ""),
        "claimed_metric_quote": str(_get(claim, "claimed_metric_quote") or ""),
        "claim_type": str(_get(claim, "resolved_claim_type") or (spec or {}).get("claim_type") or ""),
        "claim_id": str(_get(claim, "claim_id") or ""),
        "statement": str(_get(claim, "statement") or ""),
    }


def _confidence(prov: dict) -> float:
    raw = prov.get("confidence", prov.get("score", prov.get("match_score", None)))
    try:
        return round(float(raw), 6)
    except (TypeError, ValueError):
        if prov.get("confirmed") is True:
            return 1.0
        if str(prov.get("kind") or "").lower() == "unresolved":
            return 0.0
        return 0.5


def d_list_from_spec(spec: dict | None) -> list[dict]:
    if not isinstance(spec, dict):
        return []
    provenance = spec.get("binding_provenance") if isinstance(spec.get("binding_provenance"), dict) else {}
    items: list[dict] = []
    for role in sorted(provenance.keys(), key=str):
        prov = provenance.get(role)
        if not isinstance(prov, dict):
            continue
        value = prov.get("series") or prov.get("value") or prov.get("matched") or spec.get(role)
        items.append({
            "anchor_id": f"D{len(items) + 1}",
            "what": str(prov.get("what") or f"{role} -> {value or 'unresolved'}"),
            "why": str(prov.get("why") or prov.get("reason") or ""),
            "confidence": _confidence(prov),
        })
    if not items and spec:
        for key in ("claim_translation", "signal_logic", "statistic_logic", "kill_criterion"):
            if spec.get(key):
                items.append({
                    "anchor_id": f"D{len(items) + 1}",
                    "what": key,
                    "why": str(spec.get(key)),
                    "confidence": 0.5,
                })
    return items


def next_missing_decision_anchor(d_list: list[dict]) -> str:
    max_seen = 0
    for item in d_list or []:
        m = re.match(r"^D(\d+)$", str((item or {}).get("anchor_id") or ""))
        if m:
            max_seen = max(max_seen, int(m.group(1)))
    return f"D{max_seen + 1}"


def append_missing_decision(d_list: list[dict], what: str, why: str,
                            confidence: float = 0.0) -> list[dict]:
    out = [dict(item) for item in (d_list or [])]
    out.append({
        "anchor_id": next_missing_decision_anchor(out),
        "what": str(what),
        "why": str(why),
        "confidence": float(confidence),
    })
    return out


def reconstruction_section(
    spec: dict | None,
    rec: dict | None = None,
    *,
    claim: Any = None,
    decision: Any = None,
    cost_frac: float | None = None,
    cost_frac_source: str | None = None,
) -> dict:
    stages = (rec or {}).get("stages") if isinstance((rec or {}).get("stages"), dict) else {}
    cohort_id, cohort_source = _first_present(
        (claim, "search_cohort_id", "claim.search_cohort_id"),
        (spec or {}, "search_cohort_id", "spec.search_cohort_id"),
    )
    denominator, denominator_source = _first_present(
        (claim, "search_denominator", "claim.search_denominator"),
        (spec or {}, "search_denominator", "spec.search_denominator"),
    )
    holdout_outcome, holdout_source = _holdout_outcome_from_inputs(decision, rec)
    holdout_consumed = _holdout_was_consumed(holdout_outcome)
    out = {
        "runnable_spec": _plain(spec or {}),
        "cost_frac": float(cost_frac if cost_frac is not None else 0.0),
        "cost_frac_source": str(cost_frac_source or "unknown"),
        "search_cohort_id": _plain(cohort_id),
        "search_cohort_source": cohort_source,
        "search_denominator": _plain(denominator),
        "search_denominator_source": denominator_source,
        "pre_holdout_verdict": _pre_holdout_verdict(decision, rec, holdout_outcome),
        "holdout_outcome": holdout_outcome,
        "holdout_outcome_source": holdout_source,
        "holdout_consumed": holdout_consumed,
        "executor": {
            "module_id": ((stages.get("P6") or {}).get("module_id") if isinstance(stages.get("P6"), dict) else None),
            "p6": stages.get("P6"),
        },
        "gate_config": gate_config_block(),
        "d_list": d_list_from_spec(spec),
        "missing_decision_next_anchor": next_missing_decision_anchor(d_list_from_spec(spec)),
    }
    reconciliation = stages.get("P7_spec_reconciliation")
    if not isinstance(reconciliation, dict):
        metrics = _get(decision, "metrics", {}) or {}
        reconciliation = (
            metrics.get("P7_spec_reconciliation")
            if isinstance(metrics, dict)
            else None
        )
    if isinstance(reconciliation, dict):
        out["p7_spec_reconciliation"] = _plain(reconciliation)
    return out


def verdict_section(decision: Any) -> dict:
    metrics = _get(decision, "metrics", {}) or {}
    if not isinstance(metrics, dict):
        metrics = {}
    return {
        "verdict": str(_get(decision, "verdict") or ""),
        "kill_reason": _get(decision, "kill_reason"),
        "rationale": str(_get(decision, "rationale") or ""),
        "deflating_stat_block": {
            key: _plain(metrics.get(key))
            for key in DEFLOATING_STAT_KEYS
            if metrics.get(key) is not None
        },
    }


def build_receipt(
    *,
    claim: Any,
    decision: Any,
    rec: dict | None = None,
    spec: dict | None = None,
    source: Any = None,
    provenance: dict | None = None,
    bundle: Any = None,
    audit_log: Any = None,
    audit_head_hash: str | None = None,
    run_log: dict | None = None,
    cost_frac: float | None = None,
) -> dict:
    provenance = provenance if isinstance(provenance, dict) else {}
    input_names = spec_input_names(spec)
    roots = _series_merkle_roots(bundle, input_names)
    footprint = data_footprint_from_row({"data_provenance": provenance})
    dfp = data_fingerprint(footprint, roots)
    claim_block = claim_section(claim, source, spec)
    cost_frac, cost_frac_source = _cost_frac_from_inputs(
        explicit=cost_frac, run_log=run_log, decision=decision)
    reconstruction = reconstruction_section(
        spec, rec, claim=claim, decision=decision, cost_frac=cost_frac,
        cost_frac_source=cost_frac_source)
    rid = sha256_json({
        "CLAIM": claim_block,
        "RECONSTRUCTION": reconstruction,
        "data_fingerprint": dfp,
        "version": __version__,
    })
    reproduction_class = classify_reproducibility(spec, provenance, bundle)
    head = audit_head_hash
    if head is None and audit_log is not None and hasattr(audit_log, "head_hash"):
        head = audit_log.head_hash()
    commons = build_commons_receipt(decision, spec or {}, footprint, roots)
    archive = (run_log or {}).get("source_archive") if isinstance(run_log, dict) else None
    source_archive_block = dict(archive) if isinstance(archive, dict) else None
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "receipt_id": rid,
        "CLAIM": claim_block,
        "RECONSTRUCTION": reconstruction,
        "VERDICT": verdict_section(decision),
        "REPRODUCTION": {
            "reproducibility_class": reproduction_class,
            "penrose_version": __version__,
            "config_fingerprint": config_fingerprint(),
            "config_hash": config_hash(),
            "data_fingerprint": dfp,
            "data_footprint": footprint,
            "series_merkle_roots": roots,
            "seed": {
                "bootstrap": (getattr(config, "BOOTSTRAP", {}) or {}).get("seed"),
                "permutation": (getattr(config, "PERMUTATION", {}) or {}).get("seed"),
                "regime_fragility": (getattr(config, "REGIME_FRAGILITY", {}) or {}).get("seed"),
                "cpcv": (getattr(config, "CPCV", {}) or {}).get("seed"),
            },
            "platform_tuple": platform_tuple(),
            "determinism_scope": "same-platform byte-identical; cross-platform tolerance-checked",
            "audit_head_hash": str(head or (run_log or {}).get("audit_head_hash") or ""),
            "audit_path": str((run_log or {}).get("audit_path") or ""),
            "command": f"penrose reproduce {rid}",
            "degraded_llm": bool((run_log or {}).get("degraded_llm")),
            "source_archive": source_archive_block,
        },
        "SOURCE_ARCHIVE": source_archive_block,
        "source_archive": source_archive_block,
        "COMMONS_RECEIPT": commons,
        "signature": None,
        "signature_note": "unsigned v1; content address is the integrity check",
    }
    return receipt


def receipt_path(receipt_id: str, receipts_dir: str | Path | None = None) -> Path:
    rid = str(receipt_id or "").strip()
    if not re.match(r"^[0-9a-f]{64}$", rid):
        raise ValueError("invalid receipt_id")
    return Path(receipts_dir or (config.REPORTS / "receipts")) / f"{rid}.json"


def write_receipt(receipt: dict, receipts_dir: str | Path | None = None) -> Path:
    rid = str(receipt.get("receipt_id") or "")
    path = receipt_path(rid, receipts_dir)
    payload = (json.dumps(_plain(receipt), indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    # Receipts are content-addressed artifacts.  A repeated write of the same
    # receipt is already durable; preserve the legacy replacement behavior for
    # the (allowed) case where receipt_id does not cover a changed field.
    if path.exists():
        if path.read_bytes() == payload:
            return path
        storage.atomic_replace(path, payload)
        return path
    storage.locked_append(path, serialized=payload)
    return path


def emit_receipts_for_run(
    *,
    claims: list[Any],
    decisions: list[Any],
    claim_records: list[dict],
    specs: dict[str, dict] | None = None,
    source: Any = None,
    provenance: dict | None = None,
    bundle: Any = None,
    audit_log: Any = None,
    run_log: dict | None = None,
    cost_frac: float | None = None,
) -> list[str]:
    """Best-effort receipt emission. Exceptions are swallowed by design."""
    emitted: list[str] = []
    try:
        claims_by_id = {str(_get(c, "claim_id") or ""): c for c in claims or []}
        rec_by_id = {str(r.get("claim_id") or ""): r for r in claim_records or [] if isinstance(r, dict)}
        specs = specs or {}
        for dec in decisions or []:
            claim_id = str(_get(dec, "claim_id") or "")
            claim = claims_by_id.get(claim_id)
            if claim is None:
                continue
            rec = rec_by_id.get(claim_id, {})
            decision_spec = _get(dec, "claim_spec")
            if not isinstance(decision_spec, dict):
                decision_spec = specs.get(claim_id) or {}
            receipt = build_receipt(
                claim=claim,
                decision=dec,
                rec=rec,
                spec=decision_spec,
                source=source,
                provenance=provenance,
                bundle=bundle,
                audit_log=audit_log,
                run_log=run_log,
                cost_frac=cost_frac,
            )
            write_receipt(receipt)
            emitted.append(receipt["receipt_id"])
    except Exception as exc:  # noqa: BLE001
        print(f"[penrose] receipt emission failed: {exc}", file=sys.stderr)
    return emitted


def load_receipt(receipt_id: str, receipts_dir: str | Path | None = None) -> dict:
    path = receipt_path(receipt_id, receipts_dir)
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"CANNOT REPRODUCE: receipt not found: {receipt_id}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"CANNOT REPRODUCE: receipt is not valid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise ValueError("CANNOT REPRODUCE: receipt is not a JSON object")
    return raw


def _replay_tolerance() -> dict:
    raw = getattr(config, "REPLAY_TOLERANCE", None) or getattr(config, "REPRODUCE_TOLERANCE", None) or {}
    return {
        "rel_tol": float(raw.get("rel_tol", DEFAULT_REPLAY_TOLERANCE["rel_tol"])),
        "abs_tol": float(raw.get("abs_tol", DEFAULT_REPLAY_TOLERANCE["abs_tol"])),
    }


@contextmanager
def _receipt_seed_context(seed_block: dict | None):
    seed_block = seed_block if isinstance(seed_block, dict) else {}
    mapping = {
        "bootstrap": "BOOTSTRAP",
        "permutation": "PERMUTATION",
        "regime_fragility": "REGIME_FRAGILITY",
        "cpcv": "CPCV",
    }
    prior: dict[str, dict] = {}
    try:
        for seed_key, cfg_name in mapping.items():
            cfg = getattr(config, cfg_name, None)
            if not isinstance(cfg, dict):
                continue
            prior[cfg_name] = dict(cfg)
            if seed_key in seed_block:
                updated = dict(cfg)
                updated["seed"] = seed_block.get(seed_key)
                setattr(config, cfg_name, updated)
        yield
    finally:
        for cfg_name, value in prior.items():
            setattr(config, cfg_name, value)


def _claim_from_receipt(receipt: dict, spec: dict):
    from .brain import Claim

    claim_block = receipt.get("CLAIM") if isinstance(receipt.get("CLAIM"), dict) else {}
    claim_type = str(claim_block.get("claim_type") or spec.get("claim_type") or "unknown")
    reconstruction = receipt.get("RECONSTRUCTION") if isinstance(receipt.get("RECONSTRUCTION"), dict) else {}
    claim = Claim(
        claim_id=str(claim_block.get("claim_id") or spec.get("_claim_id") or receipt.get("receipt_id") or ""),
        statement=str(claim_block.get("statement") or ""),
        mechanism=str(spec.get("mechanism") or claim_type or "reconstruction"),
        scope=str(spec.get("scope") or ""),
        horizon=str(spec.get("horizon") or spec.get("h") or ""),
        source_id=str(claim_block.get("source_id") or ""),
        source_span=str(claim_block.get("source_span") or ""),
        claimed_metric_quote=str(claim_block.get("claimed_metric_quote") or ""),
        applicable_strategy_class=str(spec.get("strategy_class") or claim_type or ""),
        source_type=str(spec.get("source_type") or "external_source"),
        search_cohort_id=reconstruction.get("search_cohort_id") or spec.get("search_cohort_id"),
        search_denominator=reconstruction.get("search_denominator") or spec.get("search_denominator"),
        data_provenance=(receipt.get("REPRODUCTION") or {}).get("data_footprint") or {},
        declared_regime=spec.get("declared_regime"),
        sample_period=spec.get("sample_period"),
        expected_edge=spec.get("expected_edge"),
    )
    try:
        setattr(claim, "resolved_claim_type", claim_type)
    except Exception:  # noqa: BLE001
        pass
    return claim


def _resolve_replay_bundle(spec: dict) -> tuple[Any | None, list[str]]:
    from .data import client as dataclient

    bundle = dataclient.fetch_bundle()
    missing: list[str] = []
    resolver = getattr(bundle, "get", None)
    if not callable(resolver):
        return bundle, spec_input_names(spec)
    for name in spec_input_names(spec):
        series = resolver(name)
        if series is None or getattr(series, "available", True) is False:
            missing.append(name)
    if hasattr(bundle, "reset_access"):
        bundle.reset_access()
    return bundle, missing


def _fresh_data_fingerprint(bundle: Any, spec: dict, footprint: dict | None = None) -> tuple[str, dict, dict[str, str]]:
    names = spec_input_names(spec)
    roots = _series_merkle_roots(bundle, names)
    if not isinstance(footprint, dict):
        provenance = {}
        try:
            if hasattr(bundle, "provenance_summary"):
                provenance = {"bundle": bundle.provenance_summary()}
        except Exception:  # noqa: BLE001
            provenance = {}
        footprint = data_footprint_from_row({"data_provenance": provenance})
    return data_fingerprint(footprint, roots), footprint, roots


def _stat_diff(expected: Any, actual: Any, tol: dict) -> dict | None:
    if expected is None and actual is None:
        return None
    try:
        e = float(expected)
        a = float(actual)
        if math.isnan(e) and math.isnan(a):
            return None  # both NaN (e.g. a degenerate stat) is a MATCH, not a mismatch (NaN != NaN)
        if math.isfinite(e) and math.isfinite(a):
            if math.isclose(e, a, rel_tol=tol["rel_tol"], abs_tol=tol["abs_tol"]):
                return None
            return {"expected": expected, "actual": actual, "delta": a - e}
    except (TypeError, ValueError):
        pass
    if expected == actual:
        return None
    return {"expected": expected, "actual": actual}


def _compare_replay(receipt: dict, replay_decision: Any) -> tuple[bool, dict, dict]:
    stored_verdict = receipt.get("VERDICT") if isinstance(receipt.get("VERDICT"), dict) else {}
    stored_stats = stored_verdict.get("deflating_stat_block") if isinstance(stored_verdict.get("deflating_stat_block"), dict) else {}
    replay_stats_all = getattr(replay_decision, "metrics", {}) or {}
    replay_stats = {key: _plain(replay_stats_all.get(key)) for key in REPLAY_STAT_KEYS if replay_stats_all.get(key) is not None}
    diffs: dict[str, dict] = {}
    if str(stored_verdict.get("verdict") or "") != str(getattr(replay_decision, "verdict", "") or ""):
        diffs["verdict"] = {
            "expected": stored_verdict.get("verdict"),
            "actual": getattr(replay_decision, "verdict", None),
        }
    tol = _replay_tolerance()
    for key in REPLAY_STAT_KEYS:
        diff = _stat_diff(stored_stats.get(key), replay_stats_all.get(key), tol)
        if diff is not None:
            diffs[key] = diff
    return not diffs, diffs, replay_stats


def _missing_replay_fidelity_fields(reconstruction: dict) -> list[str]:
    if not isinstance(reconstruction, dict):
        return list(REPLAY_FIDELITY_FIELDS)
    missing = [field for field in REPLAY_FIDELITY_FIELDS if field not in reconstruction]
    if "holdout_outcome" in reconstruction and not isinstance(reconstruction.get("holdout_outcome"), dict):
        missing.append("holdout_outcome(dict)")
    if "holdout_consumed" in reconstruction and not isinstance(reconstruction.get("holdout_consumed"), bool):
        missing.append("holdout_consumed(bool)")
    if "cost_frac" in reconstruction and _float_or_none(reconstruction.get("cost_frac")) is None:
        missing.append("cost_frac(finite)")
    return missing


def _integrity_only_result(receipt: dict, receipt_id: str, reason: str | None = None) -> dict:
    verdict = (receipt.get("VERDICT") or {}).get("verdict")
    stats = (receipt.get("VERDICT") or {}).get("deflating_stat_block") or {}
    out = {
        "status": "REPRODUCED",
        "mode": "integrity-only",
        "verdict": verdict,
        "stats": stats,
        "receipt_id": receipt_id,
    }
    if reason:
        out["reason"] = reason
    return out


def verify_receipt_id(receipt: dict) -> bool:
    try:
        expected = sha256_json({
            "CLAIM": receipt.get("CLAIM") or {},
            "RECONSTRUCTION": receipt.get("RECONSTRUCTION") or {},
            "data_fingerprint": ((receipt.get("REPRODUCTION") or {}).get("data_fingerprint")),
            "version": ((receipt.get("REPRODUCTION") or {}).get("penrose_version")),
        })
        return expected == receipt.get("receipt_id")
    except Exception:  # noqa: BLE001
        return False


def verify_verdict_integrity(receipt: dict) -> bool:
    """`receipt_id` intentionally covers CLAIM+RECONSTRUCTION only (a receipt IS its reconstruction), so
    the VERDICT is NOT protected by it. The VERDICT is instead covered by the COMMONS_RECEIPT hash — so
    verify that hash and that the top-level VERDICT.verdict matches the commons verdict. Without this a
    stored verdict is tamperable undetected (kill -> watch) while `verify_receipt_id` still passes (F2)."""
    try:
        from .commons import _receipt_without_hash  # authoritative hash recipe; keep the two in sync
        commons = receipt.get("COMMONS_RECEIPT")
        if not isinstance(commons, dict) or not commons.get("receipt_hash"):
            return False
        if commons.get("receipt_hash") != sha256_json(_receipt_without_hash(commons)):
            return False
        top_verdict = (receipt.get("VERDICT") or {}).get("verdict")
        return str(top_verdict or "") == str(commons.get("verdict") or "")
    except Exception:  # noqa: BLE001
        return False


def replay_receipt(receipt_id: str) -> dict:
    """Re-run an OPEN receipt through the real deterministic P7/P8 replay path.

    Full replay attestation requires the v1 fidelity fields in RECONSTRUCTION. Older
    or incomplete receipts fall back to the same structural integrity check used by
    ``--no-replay`` rather than silently replaying under guessed conditions.
    """
    try:
        receipt = load_receipt(receipt_id)
        if not verify_receipt_id(receipt):
            return {"status": "MISMATCH", "reason": "receipt_id content hash does not match receipt body"}
        if not verify_verdict_integrity(receipt):
            return {"status": "MISMATCH",
                    "reason": "verdict integrity check failed (commons receipt hash or verdict mismatch)"}
        repro = receipt.get("REPRODUCTION") if isinstance(receipt.get("REPRODUCTION"), dict) else {}
        klass = str(repro.get("reproducibility_class") or "")
        if klass != "OPEN":
            return {
                "status": "CANNOT REPRODUCE",
                "reason": f"reproducibility_class != OPEN ({klass or 'unknown'}); data not fetchable here",
            }
        spec = ((receipt.get("RECONSTRUCTION") or {}).get("runnable_spec")
                if isinstance(receipt.get("RECONSTRUCTION"), dict) else {})
        if not isinstance(spec, dict) or not spec:
            return {"status": "CANNOT REPRODUCE", "reason": "missing runnable reconstruction spec"}
        reconstruction = receipt.get("RECONSTRUCTION") if isinstance(receipt.get("RECONSTRUCTION"), dict) else {}
        missing_fidelity = _missing_replay_fidelity_fields(reconstruction)
        if missing_fidelity:
            return _integrity_only_result(
                receipt,
                receipt_id,
                "full replay attestation requires receipt fidelity fields; "
                f"missing/invalid: {', '.join(missing_fidelity)}",
            )
        bundle, missing = _resolve_replay_bundle(spec)
        if missing:
            return {
                "status": "CANNOT REPRODUCE",
                "reason": "input series cannot be fetched",
                "series": missing,
            }
        fresh_fp, fresh_footprint, fresh_roots = _fresh_data_fingerprint(
            bundle, spec, repro.get("data_footprint"))
        stored_fp = str(repro.get("data_fingerprint") or "")
        if fresh_fp != stored_fp:
            return {
                "status": "DATA_DRIFT",
                "reason": "fresh data fingerprint differs from receipt",
                "stored_data_fingerprint": stored_fp,
                "fresh_data_fingerprint": fresh_fp,
                "fresh_data_footprint": fresh_footprint,
                "fresh_series_merkle_roots": fresh_roots,
                "receipt_id": receipt_id,
            }
        claim = _claim_from_receipt(receipt, spec)
        current_cfg = config_fingerprint()
        notes = []
        if current_cfg != repro.get("config_fingerprint"):
            notes.append({
                "config_fingerprint": {
                    "stored": repro.get("config_fingerprint"),
                    "current": current_cfg,
                }
            })
        from .pipeline import run as runmod

        stored_cost_frac = float(reconstruction.get("cost_frac"))
        holdout_outcome = dict(reconstruction.get("holdout_outcome") or {})
        with _receipt_seed_context(repro.get("seed")):
            replayed = runmod.replay_reconstruction_spec(
                spec, claim, bundle, cost_frac=stored_cost_frac,
                holdout_outcome=holdout_outcome)
        dec = replayed["decision"]
        ok, diffs, replay_stats = _compare_replay(receipt, dec)
        out = {
            "status": "REPRODUCED" if ok else "MISMATCH",
            "verdict": getattr(dec, "verdict", None),
            "stats": replay_stats,
            "receipt_id": receipt_id,
            "replayed_values": {"verdict": getattr(dec, "verdict", None), **replay_stats},
        }
        if notes:
            out["notes"] = notes
        if not ok:
            out["diffs"] = diffs
            out["reason"] = "replayed verdict/stat block differs from receipt"
        return out
    except (FileNotFoundError, ValueError) as exc:
        return {"status": "CANNOT REPRODUCE", "reason": str(exc).replace("CANNOT REPRODUCE: ", "")}
    except Exception as exc:  # noqa: BLE001
        return {"status": "CANNOT REPRODUCE", "reason": f"{type(exc).__name__}: {exc}",
                "type": type(exc).__name__}


def reproduce_receipt(receipt_id: str, *, replay: bool = True) -> dict:
    """Graceful reproduction view for CLI/tests.

    Full replay is used by default for OPEN receipts. ``replay=False`` preserves
    the fast integrity-only check for offline use.
    """
    if replay:
        return replay_receipt(receipt_id)
    try:
        receipt = load_receipt(receipt_id)
        if not verify_receipt_id(receipt):
            return {"status": "MISMATCH", "reason": "receipt_id content hash does not match receipt body"}
        if not verify_verdict_integrity(receipt):
            return {"status": "MISMATCH",
                    "reason": "verdict integrity check failed (commons receipt hash or verdict mismatch)"}
        repro = receipt.get("REPRODUCTION") if isinstance(receipt.get("REPRODUCTION"), dict) else {}
        klass = str(repro.get("reproducibility_class") or "")
        if klass != "OPEN":
            return {
                "status": "CANNOT REPRODUCE",
                "reason": f"reproducibility_class != OPEN ({klass or 'unknown'}); data not fetchable here",
            }
        verdict = (receipt.get("VERDICT") or {}).get("verdict")
        stats = (receipt.get("VERDICT") or {}).get("deflating_stat_block") or {}
        return {"status": "REPRODUCED", "mode": "integrity-only",
                "verdict": verdict, "stats": stats, "receipt_id": receipt_id}
    except (FileNotFoundError, ValueError) as exc:
        return {"status": "CANNOT REPRODUCE", "reason": str(exc).replace("CANNOT REPRODUCE: ", "")}
    except Exception as exc:  # noqa: BLE001
        return {"status": "CANNOT REPRODUCE", "reason": f"{type(exc).__name__}: {exc}"}


def canonical_receipt_json(receipt: dict) -> str:
    return canonical_json(receipt)
