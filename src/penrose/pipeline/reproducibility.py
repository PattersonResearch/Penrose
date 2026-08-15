"""Producer-side evidence capture and deterministic P7/P8 replay."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
import types
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import commons, config, regime as regime_lib, storage
from ..brain import Claim
from ..data.contract import DataBundle, Series
from ..engine_identity import engine_commit_sha, engine_source_sha256
from .execution_cost import ResolvedCost
from . import (
    cross_sectional_alpha,
    factor_spanning,
    relative_sharpe,
    forecast_skill,
    formulaic_signal,
    p7_backtest,
    predictive_regression,
    provided_series,
    robustness,
    stages,
)


SERIES_SCHEMA_VERSION = 1
REPRODUCTION_SCHEMA_VERSION = 1
REPRODUCTION_CALLABLE = "reproduce"
SUPPORTED_CLAIM_TYPES = frozenset({
    "provided_series_statistic",
    "predictive_regression",
    "factor_spanning",
    "relative_sharpe",
    "forecast_skill",
    "formulaic_signal",
    "cross_sectional_alpha",
})


def _validate_frozen_module_source(source: str) -> None:
    """Reject generic modules whose local dependency closure is not in W10."""
    tree = ast.parse(source)
    allowed_roots = {"numpy", "pandas", "scipy", "penrose"} | set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".", 1)[0] for alias in node.names}
            if not roots <= allowed_roots:
                raise ValueError(f"strategy module import is not pinned in W10: {sorted(roots - allowed_roots)}")
        elif isinstance(node, ast.ImportFrom):
            if node.level or str(node.module or "").split(".", 1)[0] not in allowed_roots:
                raise ValueError("strategy module has a relative or unpinned local import")
        elif isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                parts = []
                value = node.func
                while isinstance(value, ast.Attribute):
                    parts.append(value.attr)
                    value = value.value
                if isinstance(value, ast.Name):
                    parts.append(value.id)
                name = ".".join(reversed(parts))
            if name in {"open", "__import__", "importlib.import_module"} or name.endswith(
                (".read_text", ".read_bytes", ".read_csv", ".read_json", ".read_parquet")
            ):
                raise ValueError("strategy module reads an unfrozen external dependency")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ) + "\n").encode("utf-8")


def _encode_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return {"__penrose_scalar__": "missing"}
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return {"__penrose_scalar__": "nan"}
        if math.isinf(number):
            return {"__penrose_scalar__": "inf" if number > 0 else "-inf"}
        return {"__penrose_scalar__": "float64", "hex": number.hex()}
    if isinstance(value, str):
        return value
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return {"__penrose_scalar__": "timestamp", "value": pd.Timestamp(value).isoformat()}
    raise ValueError(f"unsupported series scalar type: {type(value).__name__}")


def _decode_value(value: Any) -> Any:
    if not isinstance(value, dict) or "__penrose_scalar__" not in value:
        return value
    kind = value.get("__penrose_scalar__")
    if kind == "missing":
        return np.nan
    if kind == "nan":
        return float("nan")
    if kind == "inf":
        return float("inf")
    if kind == "-inf":
        return float("-inf")
    if kind == "float64":
        return float.fromhex(str(value.get("hex") or ""))
    if kind == "timestamp":
        return pd.Timestamp(value.get("value"))
    raise ValueError("unsupported canonical scalar marker")


def canonical_series_payload(name: str, data: pd.Series) -> tuple[bytes, dict[str, Any]]:
    """Serialize the exact admitted observation stream without sorting or cleanup."""
    if not isinstance(data, pd.Series):
        raise ValueError(f"series {name} is not a pandas Series")
    timestamps = [pd.Timestamp(value).isoformat() for value in data.index]
    if len(timestamps) != len(set(timestamps)):
        raise ValueError(f"series {name} contains duplicate canonical timestamps")
    index_tz = getattr(data.index, "tz", None)
    metadata = {
        "name": None if data.name is None else str(data.name),
        "dtype": str(data.dtype),
        "index_dtype": str(data.index.dtype),
        "index_name": None if data.index.name is None else str(data.index.name),
        "index_timezone": None if index_tz is None else str(index_tz),
        "ordering": "admission_order",
        "missing_value_encoding": "penrose.scalar.v1",
    }
    observations = [
        [timestamp, _encode_value(value)]
        for timestamp, value in zip(timestamps, data.array)
    ]
    document = {
        "schema_version": SERIES_SCHEMA_VERSION,
        "series_metadata": metadata,
        "observations": observations,
    }
    return _json_bytes(document), document


def series_from_canonical(value: bytes | dict[str, Any]) -> pd.Series:
    document = json.loads(value) if isinstance(value, (bytes, bytearray)) else value
    if document.get("schema_version") != SERIES_SCHEMA_VERSION:
        raise ValueError("unsupported canonical series schema")
    observations = document.get("observations")
    metadata = document.get("series_metadata")
    if not isinstance(observations, list) or not isinstance(metadata, dict):
        raise ValueError("invalid canonical series document")
    timestamps = [str(item[0]) for item in observations]
    if any(not isinstance(item, list) or len(item) != 2 for item in observations):
        raise ValueError("invalid canonical observation")
    if len(timestamps) != len(set(timestamps)):
        raise ValueError("canonical series contains duplicate timestamps")
    timezone = metadata.get("index_timezone")
    if timezone:
        index = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).tz_convert(str(timezone))
    else:
        index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    unit_match = re.search(r"datetime64\[(s|ms|us|ns)", str(metadata.get("index_dtype") or ""))
    if unit_match and hasattr(index, "as_unit"):
        index = index.as_unit(unit_match.group(1))
    index.name = metadata.get("index_name")
    result = pd.Series(
        [_decode_value(item[1]) for item in observations],
        index=index,
        name=metadata.get("name"),
    )
    dtype = str(metadata.get("dtype") or "")
    if dtype:
        try:
            result = result.astype(dtype)
        except (TypeError, ValueError):
            # The encoded scalars are still exact; a future pandas dtype spelling
            # must not silently alter them merely to satisfy a cosmetic cast.
            pass
    return result


def _series_root(document: dict[str, Any]) -> str:
    return commons.merkle_root({
        str(timestamp): value for timestamp, value in document["observations"]
    })


def admit_bundle_series(bundle: DataBundle) -> dict[str, dict[str, Any]]:
    """Replace available inputs with decodes of immutable canonical snapshots."""
    captured = dict(getattr(bundle, "_reproduction_capture", {}) or {})
    series_map = getattr(bundle, "series", {})
    series_items = (
        dict.items(series_map) if isinstance(series_map, dict) else series_map.items()
    )
    for name, item in list(series_items):
        if name in captured or not isinstance(item, Series) or not item.available:
            continue
        payload, document = canonical_series_payload(str(name), item.data)
        digest = hashlib.sha256(payload).hexdigest()
        path = Path(config.REPRODUCTION_INPUTS) / digest[:2] / f"{digest}.series.json"
        storage.immutable_create(path, payload)
        rebuilt = Series(
            name=item.name,
            data=series_from_canonical(document),
            provenance=item.provenance,
            unit=item.unit,
            available=item.available,
            note=item.note,
        )
        bundle.series[name] = rebuilt
        entry: dict[str, Any] = {
            "name": str(name),
            "path": str(path),
            "format": "penrose.series.v1",
            "raw_file_sha256": digest,
            "series_merkle_root": _series_root(document),
            "exact_canonical_observations": len(document["observations"]),
            "series_metadata": document["series_metadata"],
        }
        if item.provenance:
            entry["source"] = str(item.provenance)
        if item.note:
            entry["transformations"] = [str(item.note)]
        if item.unit:
            entry["unit"] = str(item.unit)
        captured[str(name)] = entry
    object.__setattr__(bundle, "_reproduction_capture", captured)
    return captured


def build_data_manifest(
    capture: dict[str, dict[str, Any]],
    consumed_names: list[str],
    *,
    observed_accesses: list[dict[str, str]] | None = None,
    declared_names: list[str] | None = None,
    trusted_parent_accesses: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    consumed = sorted(set(consumed_names))
    missing = sorted(set(consumed) - set(capture))
    if missing:
        raise ValueError(f"consumed series were not captured at admission: {missing}")
    series = [dict(capture[name]) for name in consumed]
    if not series:
        raise ValueError("a reproducible decision must consume at least one captured series")

    def canonical_accesses(
        values: list[dict[str, str]] | None, *, label: str,
    ) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        targets: dict[str, str] = {}
        for value in values or []:
            requested = str(value.get("requested_name") or "")
            resolved = str(value.get("resolved_key") or "")
            if not requested or resolved not in consumed:
                raise ValueError(f"{label} access mapping is outside the consumed series set")
            pair = (requested, resolved)
            if pair in seen:
                continue
            prior = targets.get(requested)
            if prior is not None and prior != resolved:
                raise ValueError(f"{label} access mapping conflicts for {requested!r}")
            targets[requested] = resolved
            seen.add(pair)
            rows.append({"requested_name": requested, "resolved_key": resolved})
        return sorted(rows, key=lambda row: (row["requested_name"], row["resolved_key"]))

    observed = canonical_accesses(observed_accesses, label="runner-observed")
    parent = canonical_accesses(trusted_parent_accesses, label="trusted-parent")
    observed_resolved = sorted({row["resolved_key"] for row in observed})
    parent_resolved = sorted({row["resolved_key"] for row in parent})
    if sorted(set(observed_resolved) | set(parent_resolved)) != consumed:
        # Backward-compatible producer calls may not yet supply detailed mappings.
        # Canonical exact mappings preserve those callers without widening the set.
        mapped = set(observed_resolved) | set(parent_resolved)
        parent = canonical_accesses(
            [*parent, *(
                {"requested_name": name, "resolved_key": name}
                for name in consumed if name not in mapped
            )],
            label="trusted-parent",
        )
        parent_resolved = sorted({row["resolved_key"] for row in parent})
    declared = sorted(set(declared_names)) if declared_names is not None else None
    if declared is not None and not set(observed_resolved).issubset(declared):
        raise ValueError("runner-observed series are not a subset of declared bindings")
    aliases = [
        {"requested_name": requested, "resolved_key": resolved}
        for requested, resolved in sorted({
            (row["requested_name"], row["resolved_key"])
            for row in [*observed, *parent]
        })
    ]
    for item in series:
        requested = sorted({
            row["requested_name"] for row in aliases
            if row["resolved_key"] == item["name"]
        })
        if requested:
            item["requested_names"] = requested
    return {
        "schema_version": SERIES_SCHEMA_VERSION,
        "series": series,
        "series_access": {
            "runner_observed": observed,
            "trusted_parent": parent,
            "declared_resolved": declared,
            "effective_resolved": consumed,
            "requested_to_resolved": aliases,
            "honesty_subset": (
                set(observed_resolved).issubset(declared)
                if declared is not None else None
            ),
        },
    }


def _dependency_lock() -> tuple[Path, str]:
    path = Path(__file__).resolve().parents[1] / "sandbox_image" / "requirements.lock"
    payload = path.read_bytes()
    return path, hashlib.sha256(payload).hexdigest()


def _claim_parameters(claim: Any) -> dict[str, Any]:
    value = asdict(claim) if is_dataclass(claim) else dict(vars(claim))
    for name in ("resolved_claim_type", "strategy_family", "preregistered_single_cohort"):
        if hasattr(claim, name):
            value[name] = getattr(claim, name)
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def persisted_spec(spec: dict | None) -> dict | None:
    """Return the replay-relevant spec without producer-local metadata."""
    if not isinstance(spec, dict):
        return None
    value = json.loads(json.dumps(spec, sort_keys=True, default=str))
    value.pop("_generated_at", None)
    value.pop("_path", None)
    return value


def build_reproduction(
    *,
    claim: Any,
    spec: dict | None,
    family: str,
    resolved_cost: ResolvedCost,
    generation_source: str,
    preregistered_single_cohort: bool,
    declared_grid_size: int,
    authoritative_claim_type: str,
    trial_stats: dict[str, Any],
    holdout: dict[str, Any],
    synthetic: bool,
    backtest: dict[str, Any],
    fidelity: dict[str, Any] | None,
    manifest: dict[str, Any],
    module: Any | None = None,
) -> dict[str, Any]:
    if not isinstance(resolved_cost, ResolvedCost):
        raise TypeError("build_reproduction requires ResolvedCost")
    frozen_module = None
    if authoritative_claim_type not in SUPPORTED_CLAIM_TYPES:
        module_path = Path(getattr(module, "__file__", "") or "")
        if not module_path.is_file() or module_path.is_symlink():
            raise ValueError(
                f"claim type {authoritative_claim_type!r} has no capturable strategy module"
            )
        source = module_path.read_bytes()
        if len(source) > 1024 * 1024:
            raise ValueError("strategy module exceeds the bounded reproduction contract")
        try:
            source_text = source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("strategy module is not UTF-8 source") from exc
        _validate_frozen_module_source(source_text)
        frozen_module = {
            "source": source_text,
            "sha256": hashlib.sha256(source).hexdigest(),
            "module_id": str(getattr(module, "__module_id__", "") or ""),
            "strategy_class": str(getattr(module, "__strategy_class__", "") or ""),
        }
    if not isinstance(spec, dict) and frozen_module is None:
        raise ValueError("a structured reconstruction spec is required for reproduction")
    if not trial_stats:
        raise ValueError("P7 trial statistics were not captured")
    lock_path, lock_hash = _dependency_lock()
    gate_config = commons._normalize({  # normalized before ledger persistence
        **commons.gate_config_block(),
        "P8_ENGINE": config.P8_ENGINE,
    })
    parameters = {
        "schema_version": REPRODUCTION_SCHEMA_VERSION,
        "claim": _claim_parameters(claim),
        "spec": persisted_spec(spec),
        "cost_frac": resolved_cost.cost_frac,
        "cost_provenance": commons._normalize(resolved_cost.provenance),
        "cost_schedule_version": resolved_cost.schedule_version,
        "family": str(family),
        "generation_source": str(generation_source),
        "search_cohort_id": getattr(claim, "search_cohort_id", None),
        "search_denominator": getattr(claim, "search_denominator", None),
        "preregistered_single_cohort": bool(preregistered_single_cohort),
        "declared_grid_size": int(declared_grid_size),
        "claim_type": str(authoritative_claim_type),
        "trial_stats": dict(trial_stats),
        "gate_config": gate_config,
        "split_policy": {"is_frac": p7_backtest.IS_FRAC, "oos_frac": p7_backtest.OOS_FRAC},
        "holdout": commons._normalize(dict(holdout or {})),
        "synthetic": bool(synthetic),
        "parameter_fragility_ran": "parameter_fragility" in backtest,
        "parameter_fragility": commons._normalize(backtest.get("parameter_fragility")),
        "fidelity": commons._normalize(fidelity) if isinstance(fidelity, dict) else None,
        "fidelity_kill_confidence": float(config.FIDELITY_KILL_CONFIDENCE),
        "engine": {
            "commit_sha": engine_commit_sha(config.ROOT),
            "source_sha256": engine_source_sha256(),
        },
        "dependency_lock": {
            "path": lock_path.name,
            "sha256": lock_hash,
            "sandbox": "W10",
        },
        "frozen_strategy_module": frozen_module,
    }
    inputs = [
        {"name": item["name"], "path": f"inputs/{item['name']}.series.json", "format": item["format"]}
        for item in manifest["series"]
    ]
    return {
        "schema_version": REPRODUCTION_SCHEMA_VERSION,
        "kind": "python_entrypoint",
        "runtime": "python",
        "entrypoint": {"path": "reproduction.py", "callable": REPRODUCTION_CALLABLE},
        "inputs": inputs,
        "parameters": parameters,
        "output": {"field": "verdict", "format": "penrose.verdict.v1"},
    }


def _build_module(
    claim_type: str, spec: dict[str, Any], claim: Claim,
    frozen_module: dict[str, Any] | None,
):
    builders = {
        "provided_series_statistic": provided_series.build_module,
        "predictive_regression": predictive_regression.build_module,
        "factor_spanning": factor_spanning.build_module,
        "relative_sharpe": relative_sharpe.build_module,
        "forecast_skill": forecast_skill.build_module,
        "formulaic_signal": formulaic_signal.build_module,
        "cross_sectional_alpha": cross_sectional_alpha.build_module,
    }
    if claim_type in builders:
        return builders[claim_type](spec, claim)
    if not isinstance(frozen_module, dict):
        raise ValueError(f"unsupported reproduction claim type: {claim_type}")
    source = str(frozen_module.get("source") or "")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != frozen_module.get("sha256"):
        raise ValueError("frozen strategy module hash mismatch")
    module = types.ModuleType("penrose_frozen_strategy")
    module.__file__ = "/mod/frozen_strategy.py"
    exec(compile(source, module.__file__, "exec"), module.__dict__)  # noqa: S102 - signed W10 input
    if not callable(getattr(module, "run", None)):
        raise ValueError("frozen strategy module has no run callable")
    return module


def _apply_fidelity(decision: Any, fidelity: dict[str, Any] | None, threshold: float) -> None:
    if not isinstance(fidelity, dict):
        return
    if not fidelity.get("verified", False) and decision.verdict == "research-supported":
        decision.verdict = "watch"
    if not fidelity.get("faithful", False) and fidelity.get("confidence", 0) >= threshold:
        decision.verdict = "cannot_replicate"
        decision.kill_reason = "unfaithful_module"


def replay_verdict(
    inputs: dict[str, Any], parameters: dict[str, Any], *, _return_access: bool = False,
) -> str | dict[str, Any]:
    """Recompute the final verdict from canonical inputs through pinned P7/P8."""
    expected_engine = (parameters.get("engine") or {}).get("source_sha256")
    if expected_engine != engine_source_sha256():
        raise RuntimeError("pinned engine source hash does not match the W10 engine")
    split = parameters.get("split_policy") or {}
    if split != {"is_frac": p7_backtest.IS_FRAC, "oos_frac": p7_backtest.OOS_FRAC}:
        raise RuntimeError("pinned P7 split policy does not match the W10 engine")
    cost_provenance = parameters.get("cost_provenance")
    schedule_version = parameters.get("cost_schedule_version")
    if not isinstance(cost_provenance, dict) or not isinstance(
        schedule_version, str
    ):
        raise RuntimeError("reproduction is missing the pinned resolved cost")
    resolved_cost = ResolvedCost(
        cost_frac=float(parameters["cost_frac"]),
        provenance=dict(cost_provenance),
        schedule_version=schedule_version,
    )
    current_schedule_version = str(
        config.EXECUTION_COST_SCHEDULE.get("version") or ""
    )
    if resolved_cost.schedule_version != current_schedule_version:
        raise RuntimeError(
            "pinned execution-cost schedule version does not match the W10 engine"
        )
    prior_config: dict[str, Any] = {}
    try:
        for name, value in (parameters.get("gate_config") or {}).items():
            if not hasattr(config, name):
                raise RuntimeError(f"pinned gate {name} is unavailable")
            prior_config[name] = getattr(config, name)
            setattr(config, name, value)
        claim_values = dict(parameters.get("claim") or {})
        allowed = {field.name for field in fields(Claim)}
        claim = Claim(**{key: value for key, value in claim_values.items() if key in allowed})
        for name in ("resolved_claim_type", "strategy_family", "preregistered_single_cohort"):
            if name in claim_values:
                setattr(claim, name, claim_values[name])
        spec = dict(parameters.get("spec") or {})
        claim_type = str(parameters.get("claim_type") or "")
        bundle = DataBundle()
        for name, document in inputs.items():
            series = series_from_canonical(document)
            bundle.series[name] = Series(name, series, "canonical-reproduction-input", "")
        module = _build_module(
            claim_type, spec, claim, parameters.get("frozen_strategy_module"),
        )
        bundle.reset_access()
        result = module.run(bundle, claim, resolved_cost.cost_frac)
        if not isinstance(result, dict) or not result.get("ok"):
            raise RuntimeError(str((result or {}).get("reason") or "replay module failed"))
        from ..receipt import spec_input_names
        from . import sibling_scope

        declared_series = set(spec_input_names(spec))
        observed_series = {
            str(row.get("resolved_key") or "")
            for row in bundle.access_records()
            if str(row.get("resolved_key") or "")
        }
        undeclared = sibling_scope.undeclared_resolved_reads(
            observed_series, declared_series
        )
        if declared_series and undeclared:
            raise RuntimeError(
                "replay module observed undeclared series reads: "
                + ", ".join(undeclared)
            )
        from .execution_typing import resolve_typed_authority

        typing_resolution = resolve_typed_authority(
            spec,
            result,
            bundle,
            resolved_cost,
        )
        if typing_resolution.failure is not None:
            raise RuntimeError(
                f"execution typing: {typing_resolution.failure.message}"
            )
        typed_derivation = typing_resolution.derivation
        scored_net = (
            typed_derivation.engine_net
            if typed_derivation is not None
            else result["net"]
        )
        scored_positions = (
            typed_derivation.engine_positions
            if typed_derivation is not None
            else result["positions"]
        )
        scored_payoff = (
            typed_derivation.payoff
            if typed_derivation is not None
            else result.get("payoff")
        )
        scored_position_signed = (
            typed_derivation.executed_restricted
            if typed_derivation is not None
            else result.get("position_signed")
        )
        regime_schemes = {}
        for key in ("btc_vol_regime", "btc_trend_regime"):
            item = bundle.series.get(key)
            if item is not None:
                bundle._note_access(key, requested_name=key)
                regime_schemes[key] = item.data
        if result.get("regime_schemes"):
            regime_schemes.update(result["regime_schemes"])
        elif result.get("prices") is not None:
            regime_schemes.update(regime_lib.regime_schemes(result["prices"]))
        bt = p7_backtest.run_backtest(
            claim.claim_id,
            scored_net,
            scored_positions,
            result["bars_per_year"],
            log=False,
            payoff=scored_payoff,
            position_signed=scored_position_signed,
            cost_frac=resolved_cost.cost_frac,
            wf_frame=result.get("wf_frame"),
            family=str(parameters.get("family") or ""),
            generation_source=str(parameters.get("generation_source") or "paper"),
            search_cohort_id=parameters.get("search_cohort_id"),
            search_denominator=parameters.get("search_denominator"),
            preregistered_single_cohort=bool(parameters.get("preregistered_single_cohort")),
            declared_grid_size=int(parameters.get("declared_grid_size") or 1),
            regime_schemes=regime_schemes or None,
            declared_regime=claim.declared_regime,
            frozen_trial_stats=dict(parameters.get("trial_stats") or {}),
            **(
                {"execution_context": result["execution_context"]}
                if "execution_context" in result else {}
            ),
        )
        bt.setdefault("claim_type", claim_type)
        if typing_resolution.audit is not None:
            bt["execution_typing"] = typing_resolution.audit
        for key in ("event_market", "cost_provenance", "capacity_provenance"):
            if key in result:
                bt[key] = result[key]
        if claim.source_type == "external_source":
            sample_end = (claim.sample_period or {}).get("end") if claim.sample_period else None
            data_end = None
            post_years = None
            try:
                data_end_ts = scored_net.dropna().index.max()
                data_end = str(data_end_ts.date())
                if sample_end:
                    post_years = (
                        data_end_ts.tz_localize(None) - pd.Timestamp(sample_end)
                    ).days / 365.25
            except (AttributeError, TypeError, ValueError):
                post_years = None
            bt["post_sample"] = {
                "sample_end": sample_end,
                "data_end": data_end,
                "post_years": post_years,
                "declared": claim.sample_period is not None,
            }
        holdout = dict(parameters.get("holdout") or {})
        synthetic = bool(parameters.get("synthetic"))
        decision = stages.p8_verdict(
            claim, bt, holdout, synthetic, module=module,
        )
        if parameters.get("parameter_fragility_ran"):
            captured_fragility = parameters.get("parameter_fragility")
            if isinstance(captured_fragility, dict) and captured_fragility.get("ran") is False:
                bt["parameter_fragility"] = captured_fragility
            else:
                bt["parameter_fragility"] = robustness.parameter_fragility(
                    module, bundle, claim, resolved_cost.cost_frac, spec,
                    p7_backtest.OOS_FRAC,
                )
            decision = stages.p8_verdict(
                claim, bt, holdout, synthetic, module=module,
            )
        _apply_fidelity(
            decision,
            parameters.get("fidelity"),
            float(parameters.get("fidelity_kill_confidence") or 0.0),
        )
        verdict = str(decision.verdict)
        if _return_access:
            return {
                "verdict": verdict,
                "series_access": bundle.access_records(),
            }
        return verdict
    finally:
        for name, value in prior_config.items():
            setattr(config, name, value)


def replay_verdict_with_access(
    inputs: dict[str, Any], parameters: dict[str, Any],
) -> dict[str, Any]:
    """Replay through the inner DataBundle and expose its canonical read receipt."""
    result = replay_verdict(inputs, parameters, _return_access=True)
    if not isinstance(result, dict):  # pragma: no cover - defensive type boundary
        raise RuntimeError("replay did not return access metadata")
    return result
