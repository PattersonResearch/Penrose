"""Run a paper end-to-end through P1–P9.

Backtests PROPOSE; humans COMMIT. This orchestrator runs P1–P8 and writes
proposals to the review queue + decisions log + brain-via-archives; it does NOT
promote anything to the brain as committed knowledge. Promotion happens only in
p9_review.approve(), which constructs the read-write PromotionClient.

Usage:
    python -m penrose.pipeline.run                 # scans inbox/, falls back to staged paper
    python -m penrose.pipeline.run --paper path.pdf
    python -m penrose.pipeline.run --paper path.pdf --no-llm   # force fallback (claims.py)
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import logging
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .. import __version__
from .. import config
from .. import regime as regime_lib
from .. import source_archive
from .. import storage
from .. import worker_control
from ..audit import AuditLog, config_fingerprint, platform_tuple
from ..runtime import ModuleRegistry, RuntimeContext, StorePaths
from ..brain import (
    BrainReader,
    Claim,
    EXECUTION_EVIDENCE_SUPPORTS_RESEARCH,
    default_revisit_at,
    derive_execution_evidence,
    source_is_unanchored,
    validate_source_type,
)
from ..failures import (
    EngineInvariantError,
    engine_invariant_failure,
)
from ..corpus_epoch_meta import stamp_epoch
from ..data import client as dataclient
from ..data_access import DataAccessAuthority, active_data_access
from ..data.venue import venue_of
from ..report import write_report
from ..trace import project_trace_record
from . import decisions, run_cohorts, stages, p7_backtest
from . import reproducibility
from .execution_cost import ResolvedCost
# NB: claims.py is per-paper P2 output and gitignored (cold-start = none), so it is NOT imported
# here — a fresh clone has no claims.py. extract.fallback_claims loads it lazily when present.
from . import (
    p1_ingest, extract, spec_gen, impl_gen, relevance, charts, fidelity, sandbox,
    fidelity_memory, provided_series, event_market, predictive_regression, factor_spanning,
    relative_sharpe,
    cross_sectional_sort, event_study, forecast_skill, formulaic_signal,
    cross_sectional_alpha, frozen_portfolio, robustness, relationship_signal,
)
from .human_review import human_review_explanation
from .binding_reviews import (
    _identity_resolution_binding_review,
    _spec_binding_input_names,
    _resolved_spec_series,
    _explicitly_studies_venue_basis,
    _venue_binding_review,
    _predictive_regression_binding_review,
    _factor_spanning_binding_review,
    _relative_sharpe_binding_review,
    _panel_declared,
    _cross_sectional_sort_binding_review,
    _event_study_binding_review,
    _forecast_benchmark_method,
    _forecast_skill_binding_review,
    _formulaic_signal_binding_review,
    _frozen_portfolio_binding_review,
    _cross_sectional_alpha_binding_review,
)
from .run_services import (
    ArtifactCommitDeps,
    ArtifactCommitter,
    BacktestControl,
    BacktestDeps,
    BacktestService,
    ClaimExtraction,
    ClaimExtractionDeps,
    ClaimScreening,
    ClaimScreeningDeps,
    DeterministicExecutor,
    ReconstructionControl,
    ReconstructionDeps,
    ReconstructionService,
    build_spec_reconciliation_sidecar,
    RunFinalizer,
    RunFinalizerDeps,
    SourceSession,
    SourceSessionDeps,
    VerdictControl,
    VerdictDeps,
    VerdictService,
)
from .run_cohorts import (
    _authoritative_claim_type,
    _cleanup_run_cohorts,
    _cohort_id,
    _data_domain,
    _generation_source_for,
    _is_preregistered_single_cohort,
    _register_run_cohorts,
    _stamp_resolved_claim_type,
)
from .run_data_requests import (
    _MISSING_SERIES_IDENTIFIER_RE,
    _MISSING_SERIES_STOPWORDS,
    MissingSeriesParse,
    _auto_fetch_and_retry_missing_series,
    _catalog_series_names,
    _is_data_unavailable_reason,
    _missing_spec_inputs_from_bundle,
    _open_data_requests,
    _parse_missing_series,
    _series_ref_name,
    _valid_missing_series_identifier,
)
from .run_audit import (
    _audit_call,
    _audit_data_sources,
    _audit_gate_events,
    _audit_reproducibility_class,
    _audit_seeds,
    _audit_warn,
    _emit_audit_run_events,
    _finalize_audit_run,
)
from .decisions import (
    _JSONL_DEFER,
    _cannot_replicate_unfaithful_spec,
    _decision_log_metadata,
    _decision_log_row,
    _decision_row_source_id,
    _duplicate,
    _engine_error,
    _legacy_scientific_artifact_lock,
    _needs_data,
    _needs_implementer,
    _needs_kind_review,
    _needs_review,
    _p3_engine_error,
    _p3_inconsistent_needs_review,
    _p3_terminal_outcome,
    _screening_rejection,
    _skip,
)

MAX_CLAIM_WORKERS = worker_control.MAX_REQUESTED_WORKERS
_PROGRESS_LOCK = threading.Lock()
_HOLDOUT_LOCK = threading.Lock()
_REGISTRY_LOCK = threading.Lock()


@dataclass(frozen=True)
class _ClaimRunServices:
    """Call-time service graph for the per-claim P3-P8 flow."""

    screening: ClaimScreening
    reconstruction: ReconstructionService
    backtest: BacktestService
    verdict: VerdictService
    artifacts: ArtifactCommitter
    register_generated_module_parallel: Callable[[], None]


@dataclass(frozen=True)
class _ParallelPhase1Result:
    """Deterministic aggregate returned by the parallel P3-P6 facade."""

    decisions: tuple[object, ...]
    ready_for_backtest: tuple[dict, ...]
    generated_specs: tuple[object, ...]
    claims: tuple[dict, ...]
    degraded_llm: bool


@dataclass(frozen=True)
class _SerialPhase1Result:
    """Deterministic aggregate returned by the serial P3-P6 facade."""

    decisions: tuple[object, ...]
    ready_for_backtest: tuple[dict, ...]
    generated_specs: tuple[object, ...]


@dataclass(frozen=True)
class _ParallelPhase2Result:
    """Deterministic aggregate returned by the parallel P7-P8/artifact facade."""

    provenance: dict


@dataclass(frozen=True)
class _SerialPhase2Result:
    """Run-level data state returned by the serial P7-P8/artifact facade."""

    provenance: dict
    synthetic: bool


@dataclass(frozen=True)
class _ReadyCandidateResult:
    """Mutable run state returned after one candidate's P7-P8/artifact path."""

    provenance: dict
    synthetic: bool


def _build_run_finalizer() -> RunFinalizer:
    """Snapshot the finalization dependencies at the run's original seam."""
    return RunFinalizer(RunFinalizerDeps(
        progress=_progress,
        propose_principle=stages.propose_principle,
        append_operational_jsonl=_append_operational_jsonl,
        now=_now,
        write_report=write_report,
        write_live=_write_live,
        supersede_decisions=decisions._supersede_decision_rows,
        finalize_audit_run=_finalize_audit_run,
        emit_receipts_safe=_emit_receipts_safe,
        record_processed_source=_record_processed_source,
        archive_normalized_claims_safe=_archive_normalized_claims_safe,
        finish_offdomain=_finish_offdomain,
        review_queue=config.REVIEW_QUEUE,
        runs_log=config.RUNS_LOG,
    ))


def _build_claim_extraction() -> ClaimExtraction:
    """Build P2 extraction with call-time dependencies for monkeypatch parity."""
    return ClaimExtraction(ClaimExtractionDeps(
        progress=_progress,
        perf_counter=_perf_counter,
        record_duration=_record_stage_duration,
        extract_claims=extract.extract_claims,
        fallback_claims=extract.fallback_claims,
    ))


def _p6_binding_review(claim, spec, claim_bundle):
    return (
        _identity_resolution_binding_review(claim, spec)
        or _predictive_regression_binding_review(claim, spec)
        or _factor_spanning_binding_review(claim, spec)
        or _relative_sharpe_binding_review(claim, spec)
        or _cross_sectional_sort_binding_review(claim, spec)
        or _event_study_binding_review(claim, spec)
        or _forecast_skill_binding_review(claim, spec)
        or _cross_sectional_alpha_binding_review(claim, spec)
        or _formulaic_signal_binding_review(claim, spec)
        or _frozen_portfolio_binding_review(claim, spec)
        or _venue_binding_review(claim, spec, claim_bundle)
    )


def _claim_kind_routing(claim, *, source=None, claim_type: str | None = None) -> dict | None:
    """Return a kind hold or narrowly-authorized reconciliation payload.

    A positive generic trading signature is stronger evidence than an extracted
    coarse ``relationship`` label.  The caller applies that one reconciliation
    before P3; every other disagreement remains fail-closed for review.
    """
    claim_kind = getattr(claim, "claim_kind", "strategy")
    declaration_routing = fidelity_memory.operator_claim_type_routing(claim)
    if declaration_routing is not None:
        return declaration_routing
    if claim_kind == "strategy":
        return None
    if claim_kind == "needs_kind_review":
        return {
            "reason": "the extracted claim_kind is needs_kind_review",
            "claim_kind": claim_kind,
            "claim_type": str(getattr(claim, "resolved_claim_type", "") or ""),
            "expected_kind": "needs_kind_review",
        }

    if claim_kind == "relationship":
        # B3a is deliberately coarse.  The deterministic classifier's terminal
        # trading_strategy default is absence of evidence, not evidence that the
        # extractor's relationship kind is wrong.  B3b validates the generated
        # statistical spec before any executor can be selected.
        if not fidelity_memory.confident_strategy_signature(claim, source):
            return None
        claim_type = claim_type or fidelity_memory.classify_claim_type(claim, source)
        if claim_type == fidelity_memory.DEFAULT_CLAIM_TYPE:
            return {
                "action": "reconcile_confident_trading_strategy",
                "reason": (
                    f"claim_kind={claim_kind!r} conflicts with confident strategy "
                    f"signature claim_type={claim_type!r}"
                ),
                "claim_kind": claim_kind,
                "claim_type": claim_type,
                "expected_kind": "strategy",
                "confidence_signal": "confident_strategy_signature",
            }
        return {
            "reason": (
                f"claim_kind={claim_kind!r} conflicts with confident strategy "
                f"signature claim_type={claim_type!r}"
            ),
            "claim_kind": claim_kind,
            "claim_type": claim_type,
            "expected_kind": "strategy",
        }

    claim_type = claim_type or _authoritative_claim_type(claim, source=source)
    expected_kind = fidelity_memory.expected_kind_for_claim_type(claim_type)
    return {
        "reason": (
            f"claim_kind={claim_kind!r} conflicts with claim_type={claim_type!r} "
            f"(expected kind {expected_kind!r})"
        ),
        "claim_kind": claim_kind,
        "claim_type": claim_type,
        "expected_kind": expected_kind,
    }


def _register_generated_module_parallel() -> None:
    with _REGISTRY_LOCK:
        _register_known_modules()


def _extract_concept(analysis_record, *, use_llm):
    from ..concepts import extract_and_append

    return extract_and_append(analysis_record, use_llm=use_llm)


def _visible_explanation_inputs(*args, **kwargs):
    from .. import explanations

    return explanations.visible_inputs(*args, **kwargs)


def _analyze_explanations(*args, **kwargs):
    from .. import explanations

    return explanations.analyze(*args, **kwargs)


def _build_claim_run_services(
    context: RuntimeContext | None = None, *, holdout_burn_capability=None,
) -> _ClaimRunServices:
    """Build the call-time P3-P8 dependency graph without running any stage."""
    context = context or RuntimeContext.from_config()
    catalog_snapshot_missing = object()
    frozen_catalog_snapshot: object = catalog_snapshot_missing
    catalog_snapshot_lock = threading.Lock()

    def run_catalog_snapshot() -> dict:
        nonlocal frozen_catalog_snapshot
        if frozen_catalog_snapshot is catalog_snapshot_missing:
            with catalog_snapshot_lock:
                if frozen_catalog_snapshot is catalog_snapshot_missing:
                    frozen_catalog_snapshot = spec_gen._catalog_snapshot()
        return frozen_catalog_snapshot

    screening = ClaimScreening(ClaimScreeningDeps(
        classify_claim=extract.classify_claim,
        classify_claim_stub=extract.classify_claim_stub,
        p3_engine_error=_p3_engine_error,
        p3_terminal_outcome=_p3_terminal_outcome,
        claim_kind_routing=_claim_kind_routing,
        needs_kind_review=_needs_kind_review,
        authoritative_claim_type=_authoritative_claim_type,
        fee_curve=stages.p4_fee_curve,
        dedup=stages.p5_dedup,
        duplicate=_duplicate,
        reject=_screening_rejection,
    ))
    reconstruction = ReconstructionService({
        "provided_series_statistic": DeterministicExecutor(
            provided_series.build_module, "deterministic_provided_series"),
        "event_market_strategy": DeterministicExecutor(
            event_market.build_module, "deterministic_event_market"),
        "predictive_regression": DeterministicExecutor(
            predictive_regression.build_module, "deterministic_regression"),
        "factor_spanning": DeterministicExecutor(
            factor_spanning.build_module, "deterministic_factor_spanning"),
        "relative_sharpe": DeterministicExecutor(
            relative_sharpe.build_module, "deterministic_relative_sharpe"),
        "cross_sectional_sort": DeterministicExecutor(
            cross_sectional_sort.build_module, "deterministic_cross_sectional_sort"),
        "event_study": DeterministicExecutor(
            event_study.build_module, "deterministic_event_study"),
        "forecast_skill": DeterministicExecutor(
            forecast_skill.build_module, "deterministic_forecast_skill"),
        "cross_sectional_alpha": DeterministicExecutor(
            cross_sectional_alpha.build_module, "deterministic_cross_sectional_alpha"),
        "formulaic_signal": DeterministicExecutor(
            formulaic_signal.build_module, "deterministic_formulaic_signal"),
        "frozen_portfolio": DeterministicExecutor(
            frozen_portfolio.build_module, "deterministic_frozen_portfolio"),
    }, ReconstructionDeps(
        registry_get=REGISTRY.get,
        timed_stage_call=_timed_stage_call,
        claim_budget_exceeded=_claim_budget_exceeded,
        skip=_skip,
        assess_route_fidelity=_assess_fidelity_safe,
        generate_spec=functools.partial(
            spec_gen.generate_spec,
            specs_dir=context.paths.modules / "_specs",
        ),
        spec_kind_routing=spec_gen.relationship_spec_kind_routing,
        record_spec_inputs=_record_spec_inputs,
        authoritative_claim_type=_authoritative_claim_type,
        binding_review=_p6_binding_review,
        missing_spec_inputs=_missing_spec_inputs_from_bundle,
        assess_spec_fidelity=_assess_spec_fidelity_safe,
        fidelity_confidently_unfaithful=_fidelity_confidently_unfaithful,
        persist_fidelity_rejection=_persist_fidelity_rejection,
        cannot_replicate_unfaithful_spec=_cannot_replicate_unfaithful_spec,
        p3_engine_error=_p3_engine_error,
        needs_kind_review=_needs_kind_review,
        needs_implementer=_needs_implementer,
        auto_implement=impl_gen.try_implement,
        docker_available=sandbox.docker_available,
        ensure_docker_image=sandbox.ensure_image,
        needs_review=_needs_review,
        needs_data=_needs_data,
        human_review_explanation=human_review_explanation,
        append_operational_jsonl=_append_operational_jsonl,
        review_queue=config.REVIEW_QUEUE,
        now=_now,
        short_name=_short_name,
        fidelity_check=bool(getattr(config, "FIDELITY_CHECK", False)),
        auto_implement_modules=bool(config.AUTO_IMPLEMENT_MODULES),
        max_spec_attempts=SPEC_SELF_CORRECTION_MAX_ATTEMPTS,
        spec_backends=tuple(config.MODULE_SPEC_GENERATOR_BACKENDS),
        catalog_snapshot=run_catalog_snapshot,
    ))
    backtest = BacktestService(BacktestDeps(
        run_module_once=_run_module_once,
        is_data_unavailable_reason=_is_data_unavailable_reason,
        auto_fetch_and_retry=_auto_fetch_and_retry_missing_series,
        needs_review=_needs_review,
        needs_data=_needs_data,
        needs_implementer=_needs_implementer,
        engine_error=_engine_error,
        variable_coverage_check=fidelity.variable_coverage_check,
        family=_family,
        structured_family=run_cohorts._structured_strategy_family,
        regime_schemes=regime_lib.regime_schemes,
        run_backtest=p7_backtest.run_backtest,
        generation_source=_generation_source_for,
        preregistered_single_cohort=_is_preregistered_single_cohort,
        declared_grid_size=p7_backtest.declared_grid_size,
        authoritative_claim_type=_authoritative_claim_type,
        claim_budget_exceeded=_claim_budget_exceeded,
        skip=_skip,
        timestamp=pd.Timestamp,
        admit_bundle_series=reproducibility.admit_bundle_series,
        catalog_snapshot=run_catalog_snapshot,
    ))
    consult_holdout = functools.partial(
        _maybe_consult_holdout,
        context=context,
        burn_capability=holdout_burn_capability,
    )
    verdict = VerdictService(VerdictDeps(
        p8_verdict=stages.p8_verdict,
        attach_parameter_fragility=_maybe_attach_parameter_fragility,
        attach_frozen_portfolio_battery=_maybe_attach_frozen_portfolio_battery,
        holdout_lock=_HOLDOUT_LOCK,
        consult_holdout=consult_holdout,
        corpus_isolation=stages.corpus_isolation,
        progress=_progress,
        short_name=_short_name,
        timed_stage_call=_timed_stage_call,
        assess_fidelity=_assess_fidelity_safe,
        proxy_provisional=decisions._proxy_provisional,
        fidelity_check=bool(getattr(config, "FIDELITY_CHECK", False)),
        fidelity_kill_confidence=float(config.FIDELITY_KILL_CONFIDENCE),
    ))
    artifacts = ArtifactCommitter(ArtifactCommitDeps(
        visible_inputs=_visible_explanation_inputs,
        analyze_explanations=_analyze_explanations,
        queue_and_log=decisions._queue_and_log,
        render_chart=charts.render_backtest_chart,
        stamp_epoch=stamp_epoch,
        append_scientific_jsonl=decisions._append_scientific_jsonl,
        extract_concept=_extract_concept,
        data_domain=_data_domain,
        short_name=_short_name,
        now=_now,
        analysis_index=config.ANALYSIS_INDEX,
        visible_frac=p7_backtest.IS_FRAC + p7_backtest.OOS_FRAC,
    ))
    return _ClaimRunServices(
        screening=screening,
        reconstruction=reconstruction,
        backtest=backtest,
        verdict=verdict,
        artifacts=artifacts,
        register_generated_module_parallel=_register_generated_module_parallel,
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _perf_counter() -> float:
    return time.perf_counter()


def _monotonic() -> float:
    return time.monotonic()


@contextmanager
def _defer_jsonl_events():
    prior = getattr(_JSONL_DEFER, "events", None)
    events: list[tuple[Path, dict]] = []
    _JSONL_DEFER.events = events
    try:
        yield events
    finally:
        _JSONL_DEFER.events = prior


def _append_operational_jsonl(path, obj) -> None:
    """Append an operational row using shared locking without changing its bytes."""
    deferred = getattr(_JSONL_DEFER, "events", None)
    if deferred is not None:
        deferred.append((Path(path), obj))
        return
    path = Path(path)
    payload = (json.dumps(obj, default=str) + "\n").encode("utf-8")
    storage.locked_append(path, serialized=payload)


def _append_persisted_jsonl(path, obj) -> None:
    """Flush deferred events to the writer selected by the store classification."""
    operational_paths = {
        Path(config.REVIEW_QUEUE),
        Path(config.DATA_REQUESTS),
        Path(config.DREAM_RUNS),
        Path(config.RUNS_LOG),
        Path(config.FAILED_PAPERS),
    }
    if Path(path) in operational_paths:
        _append_operational_jsonl(path, obj)
    else:
        decisions._append_scientific_jsonl(path, obj)


def _emit_jsonl_events(events: list[tuple[Path, dict]]) -> None:
    for path, obj in events:
        _append_persisted_jsonl(path, obj)


def _effective_traces_path() -> Path:
    default = config.ROOT / "reports" / "traces.jsonl"
    configured = Path(getattr(config, "TRACES", default))
    if configured != default:
        return configured
    if Path(config.DECISIONS_LOG) != config.ROOT / "decisions.jsonl":
        return Path(config.DECISIONS_LOG).parent / "reports" / "traces.jsonl"
    if Path(config.REPORTS) != config.ROOT / "reports":
        return Path(config.REPORTS) / "traces.jsonl"
    return configured


def _emit_trace(claim, dec, rec, run_log) -> None:
    try:
        decisions._append_scientific_jsonl(
            _effective_traces_path(), project_trace_record(claim, dec, rec, run_log)
        )
    except Exception:  # noqa: BLE001 — observability must never change control flow
        pass


def _record_stage_duration(record: dict, stage: str, started_at: float) -> None:
    """Accumulate volatile wall-clock duration for an actually executed stage."""
    if not isinstance(record, dict):
        return
    elapsed_ms = (_perf_counter() - started_at) * 1000.0
    durations = record.setdefault("_stage_durations_ms", {})
    durations[str(stage)] = round(float(durations.get(str(stage), 0.0)) + elapsed_ms, 3)


def _timed_stage_call(record: dict, stage: str, fn, *args, **kwargs):
    started_at = _perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        _record_stage_duration(record, stage, started_at)


def _specs_by_claim_id(specs: list[dict] | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for spec in specs or []:
        if not isinstance(spec, dict):
            continue
        claim_id = str(spec.get("_claim_id") or "").strip()
        if claim_id:
            out[claim_id] = spec
    return out


def _emit_receipts_safe(
    *,
    claims: list[Claim],
    decisions: list,
    run_log: dict,
    specs_generated: list[dict],
    source,
    provenance: dict,
    bundle,
    audit_log: AuditLog | None,
    cost_frac: float | None = None,
) -> None:
    try:
        from ..receipt import emit_receipts_for_run

        receipt_ids = emit_receipts_for_run(
            claims=claims,
            decisions=decisions,
            claim_records=run_log.get("claims", []),
            specs=_specs_by_claim_id(specs_generated),
            source=source,
            provenance=provenance,
            bundle=bundle,
            audit_log=audit_log,
            run_log=run_log,
            cost_frac=cost_frac,
        )
        if receipt_ids:
            run_log["receipts"] = receipt_ids
    except Exception as exc:  # noqa: BLE001 - receipts are additive observability only
        print(f"[penrose] receipt emission failed: {exc}", file=sys.stderr)


def _llm_available() -> bool:
    """True iff an LLM API key is configured."""
    return bool(os.environ.get("PENROSE_LLM_API_KEY"))


def resolve_worker_count(requested: int | str | None) -> int:
    return worker_control.resolve_worker_count(requested)


def _claim_worker_resolution(value: int | str | None = None) -> worker_control.WorkerCountResolution:
    raw = os.environ.get("PENROSE_MAX_CLAIM_WORKERS") if value is None else value
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        # Operator specified nothing -> conservative parallel default = min(4, auto): 4 on capable
        # hardware, auto-reduced on constrained machines so a small box is never swamped. `auto`
        # (the full hardware max, up to the cap) and an explicit `--workers N`/1 remain available.
        raw = worker_control.default_worker_count()
    return worker_control.resolve_worker_count_details(raw)


def _log_claim_worker_resolution(resolution: worker_control.WorkerCountResolution) -> None:
    print(
        "[penrose] claim workers: "
        f"resolved={resolution.count} requested={resolution.requested!r} "
        f"bound={resolution.bound} "
        f"ceilings(cpu={resolution.cpu_ceiling}, ram={resolution.ram_ceiling}, cap={resolution.hard_cap})",
        file=sys.stderr,
    )


def _isolated_bundle_access(bundle):
    """Shallow clone a bundle for one claim run, with independent access tracking.

    Series values are shared read-only; the series mapping and `_accessed` set are per-claim.
    Auto-fetch additions therefore cannot leak into another claim's provenance cap.
    """
    try:
        clone = copy.copy(bundle)
    except Exception:  # noqa: BLE001
        clone = bundle
    if hasattr(bundle, "series"):
        try:
            object.__setattr__(clone, "series", dict(getattr(bundle, "series", {}) or {}))
        except Exception:  # noqa: BLE001
            pass
    if hasattr(bundle, "fallback_substitutions"):
        try:
            object.__setattr__(
                clone, "fallback_substitutions",
                list(getattr(bundle, "fallback_substitutions", []) or []),
            )
        except Exception:  # noqa: BLE001
            pass
    for attr, value in (
        ("_accessed", set()), ("_access_records", set()),
        ("_norm_index", None), ("_norm_index_keys", None),
        ("_reproduction_capture", {}),
    ):
        try:
            object.__setattr__(clone, attr, value)
        except Exception:  # noqa: BLE001
            pass
    return clone


def _accessed_keys(bundle, *, conservative_for_auto: bool = False) -> list[str]:
    # Auto modules execute in a subprocess and therefore cannot update this
    # parent set.  Their runner-validated reads arrive on BacktestResult; never
    # turn an empty parent set into "all admitted series".
    keys = getattr(bundle, "_accessed", None) or []
    return sorted(str(k) for k in keys)


def _run_claim_tasks(items, worker_count: int, fn, on_error=None, governor=None):
    # P-1: a worker must NEVER propagate. In the parallel path a raised worker aborts `as_completed`
    # and discards EVERY sibling worker's deferred writes (their successful decisions vanish from the
    # ledger — worse than serial, where prior claims are already committed). `on_error` converts an
    # unguarded worker crash into a per-claim engine_error result so isolation matches the serial intent.
    def _safe(item):
        try:
            if worker_count <= 1 or governor is None:
                return fn(item)
            acquired = False
            try:
                governor.acquire()
                acquired = True
            except Exception as exc:  # noqa: BLE001
                print(f"[penrose] worker governor failed open: {exc}", file=sys.stderr)
                return fn(item)
            try:
                return fn(item)
            finally:
                if acquired:
                    try:
                        governor.release()
                    except Exception as exc:  # noqa: BLE001
                        print(f"[penrose] worker governor release failed open: {exc}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            if on_error is None:
                raise
            return on_error(item, exc)

    if worker_count <= 1 or len(items) <= 1:
        return [_safe(item) for item in items]
    out = []
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = {pool.submit(_safe, item): item for item in items}
        for fut in as_completed(futures):
            out.append(fut.result())
    return sorted(out, key=lambda r: r.get("claim_i", 0))


def _run_parallel_phase1(
        *, claims: list[Claim], claim_workers: int, claim_governor,
        claim_screening: ClaimScreening, reconstruction: ReconstructionService,
        register_generated_module_parallel: Callable[[], None], bundle, run_log: dict,
        source, reader: BrainReader, use_llm: bool, synthetic: bool, cost_frac: float,
        title: str) -> _ParallelPhase1Result:
    """Run the parallel P3-P6 branch without changing its scheduling contract."""
    def _phase1_one(item: tuple[int, Claim]) -> dict:
        _ci, claim = item
        claim_started = _monotonic()
        rec: dict = {"claim_id": claim.claim_id, "statement": claim.statement, "stages": {}}
        rec["stages"]["P1"] = {"sanitized": True}
        local_bundle = _isolated_bundle_access(bundle)
        local_run_log = {**run_log, "claims": []}
        local_decisions = []
        local_ready = []
        local_specs = []
        with _defer_jsonl_events() as events:
            for _once in (None,):
                _progress("evaluate", detail=f"P3–P6 routing: {_short_name(claim)}",
                          paper=title, claim_i=_ci, claim_n=len(claims))
                screening_outcome = claim_screening.screen(
                    claim=claim,
                    source=source,
                    reader=reader,
                    use_llm=use_llm,
                    synthetic=synthetic,
                    record=rec,
                    run_log=local_run_log,
                )
                if screening_outcome is not None:
                    local_decisions.append(screening_outcome)
                    continue

                reconstruction_result = reconstruction.reconstruct(
                    claim=claim,
                    source=source,
                    bundle=local_bundle,
                    record=rec,
                    run_log=local_run_log,
                    use_llm=use_llm,
                    cost_frac=cost_frac,
                    claim_started=claim_started,
                    register_generated_module=register_generated_module_parallel,
                )
                local_specs.extend(reconstruction_result.generated_specs)
                if reconstruction_result.control is ReconstructionControl.TERMINAL:
                    local_decisions.append(reconstruction_result.decision)
                    continue
                module = reconstruction_result.module
                spec = reconstruction_result.spec
                if _claim_budget_exceeded(claim_started):
                    local_decisions.append(_skip(
                        claim, "timeout",
                        "skipped: per-claim time budget exceeded before backtest",
                        rec, local_run_log))
                    continue
                local_ready.append({
                    "claim": claim,
                    "module": module,
                    "rec": rec,
                    "claim_i": _ci,
                    "spec": spec,
                })
        return {"claim_i": _ci, "decisions": local_decisions, "ready": local_ready,
                "specs": local_specs, "claims": list(local_run_log.get("claims", [])),
                "events": list(events),
                "degraded_llm": bool(local_run_log.get("degraded_llm"))}

    phase1_items = list(enumerate(claims, 1))

    def _phase1_on_error(item, exc):  # P-1: isolate a worker crash to its own claim
        _eci, _eclaim = item
        _erec = {"claim_id": _eclaim.claim_id, "statement": _eclaim.statement, "stages": {}}
        return {"claim_i": _eci, "ready": [], "specs": [], "claims": [], "events": [],
                "decisions": [_engine_error(
                    _eclaim, "parallel worker (phase1)", exc, _erec, run_log)]}

    decisions = []
    generated_specs = []
    ready_for_backtest = []
    claim_records = []
    degraded_llm = False
    for result in _run_claim_tasks(
            phase1_items, claim_workers, _phase1_one, _phase1_on_error, claim_governor):
        _emit_jsonl_events(result.get("events", []))
        decisions.extend(result.get("decisions", []))
        generated_specs.extend(result.get("specs", []))
        ready_for_backtest.extend(result.get("ready", []))
        claim_records.extend(result.get("claims", []))
        if result.get("degraded_llm"):
            degraded_llm = True
    ready_for_backtest.sort(key=lambda item: item.get("claim_i", 0))
    return _ParallelPhase1Result(
        decisions=tuple(decisions),
        ready_for_backtest=tuple(ready_for_backtest),
        generated_specs=tuple(generated_specs),
        claims=tuple(claim_records),
        degraded_llm=degraded_llm,
    )


def _run_serial_phase1(
        *, claims: list[Claim], claim_screening: ClaimScreening,
        reconstruction: ReconstructionService, bundle, run_log: dict, source,
        reader: BrainReader, use_llm: bool, synthetic: bool, cost_frac: float,
        title: str) -> _SerialPhase1Result:
    """Run the serial P3-P6 branch without changing its immediate-write contract."""
    decisions = []
    generated_specs = []
    ready_for_backtest = []
    for _ci, claim in enumerate(claims, 1):
        claim_started = _monotonic()
        _progress("evaluate", detail=f"P3–P6 routing: {_short_name(claim)}",
                  paper=title, claim_i=_ci, claim_n=len(claims))
        rec: dict = {"claim_id": claim.claim_id, "statement": claim.statement, "stages": {}}
        rec["stages"]["P1"] = {"sanitized": True}

        # ---- P3: falsifiability ------------------------------------------- #
        screening_outcome = claim_screening.screen(
            claim=claim,
            source=source,
            reader=reader,
            use_llm=use_llm,
            synthetic=synthetic,
            record=rec,
            run_log=run_log,
        )
        if screening_outcome is not None:
            decisions.append(screening_outcome)
            continue

        # ---- P6: module routing (+ spec + auto-implement) ----------------- #
        reconstruction_result = reconstruction.reconstruct(
            claim=claim,
            source=source,
            bundle=bundle,
            record=rec,
            run_log=run_log,
            use_llm=use_llm,
            cost_frac=cost_frac,
            claim_started=claim_started,
            register_generated_module=_register_known_modules,
        )
        generated_specs.extend(reconstruction_result.generated_specs)
        if reconstruction_result.control is ReconstructionControl.TERMINAL:
            decisions.append(reconstruction_result.decision)
            continue
        module = reconstruction_result.module
        spec = reconstruction_result.spec
        if _claim_budget_exceeded(claim_started):
            decisions.append(_skip(claim, "timeout",
                                   "skipped: per-claim time budget exceeded before backtest",
                                   rec, run_log))
            continue
        ready_for_backtest.append({
            "claim": claim,
            "module": module,
            "rec": rec,
            "claim_i": _ci,
            "spec": spec,
        })

    return _SerialPhase1Result(
        decisions=tuple(decisions),
        ready_for_backtest=tuple(ready_for_backtest),
        generated_specs=tuple(generated_specs),
    )


def _attach_reproduction_metadata(
    *, decision, claim, module, spec, source, cost_frac: float,
    backtest_result: BacktestResult, verdict_result, backtest: dict,
) -> None:
    """Freeze producer evidence from the final scored P7 run only."""
    module_path = Path(getattr(module, "__file__", "") or "")
    if not module_path.is_file() or not backtest_result.trial_stats:
        return
    setattr(decision, "claim_spec", reproducibility.persisted_spec(spec) or {})
    setattr(decision, "claim_statement", str(claim.statement or ""))

    # Recompute dynamic metadata even if an earlier auto-implementation attempt
    # left an unavailable badge on a reused decision carrier.
    for name in ("data_manifest", "reproduction"):
        try:
            delattr(decision, name)
        except AttributeError:
            pass

    consumed_names = sorted(set(backtest_result.consumed_series))
    consumed = set(consumed_names)
    capture = dict(backtest_result.reproduction_capture or {})
    observed = [
        dict(row) for row in backtest_result.series_accesses
        if isinstance(row, dict)
    ]
    parent = [
        dict(row) for row in backtest_result.trusted_parent_accesses
        if isinstance(row, dict)
    ]
    resolved = {
        str(row.get("resolved_key") or "") for row in [*observed, *parent]
        if str(row.get("resolved_key") or "")
    }
    capture_complete = bool(consumed) and resolved == consumed
    for name in consumed:
        item = capture.get(name)
        capture_complete = capture_complete and isinstance(item, dict)
        if not isinstance(item, dict):
            continue
        capture_complete = capture_complete and (
            item.get("format") == "penrose.series.v1"
            and isinstance(item.get("raw_file_sha256"), str)
            and len(item["raw_file_sha256"]) == 64
            and isinstance(item.get("series_merkle_root"), str)
            and len(item["series_merkle_root"]) == 64
        )
    if observed:
        observed_hashes = dict(backtest_result.consumed_series_hashes or {})
        observed_resolved = {
            str(row.get("resolved_key") or "") for row in observed
            if str(row.get("resolved_key") or "")
        }
        capture_complete = capture_complete and set(observed_hashes) == observed_resolved
        capture_complete = capture_complete and all(
            observed_hashes.get(name) == capture.get(name, {}).get("raw_file_sha256")
            for name in observed_resolved
        )
    if backtest_result.reproducibility_unavailable_reason or not capture_complete:
        setattr(decision, "reproducibility", {
            "status": "unavailable",
            "reason": "series_access_not_captured",
        })
        return

    manifest = reproducibility.build_data_manifest(
        capture,
        consumed_names,
        observed_accesses=observed,
        declared_names=(
            list(backtest_result.declared_series)
            if backtest_result.declared_series is not None else None
        ),
        trusted_parent_accesses=parent,
    )
    claim_type = _authoritative_claim_type(claim, spec, source)
    reproduction = reproducibility.build_reproduction(
        claim=claim,
        spec=spec,
        family=str(backtest_result.family or ""),
        resolved_cost=backtest_result.resolved_cost,
        generation_source=_generation_source_for(claim, spec, source),
        preregistered_single_cohort=_is_preregistered_single_cohort(claim, source),
        declared_grid_size=p7_backtest.declared_grid_size(spec),
        authoritative_claim_type=claim_type,
        trial_stats=backtest_result.trial_stats or {},
        holdout=verdict_result.holdout,
        synthetic=bool(verdict_result.synthetic),
        backtest=backtest,
        fidelity=backtest.get("fidelity"),
        manifest=manifest,
        module=module,
    )
    setattr(decision, "reproducibility", {"status": "available"})
    setattr(decision, "data_manifest", manifest)
    setattr(decision, "reproduction", reproduction)


def _evaluate_ready_candidate(
        ready: dict, *, reconstruction: ReconstructionService,
        backtest_service: BacktestService, verdict_service: VerdictService,
        artifact_committer: ArtifactCommitter, bundle, run_log: dict,
        append_decision: Callable[[object], None], provenance: dict, synthetic: bool,
        source, reader: BrainReader, cost_frac: float, use_llm: bool, title: str,
        claim_n: int, source_id: str, claim_started: float,
        auto_fetch_attempted: set[str]) -> _ReadyCandidateResult:
    """Run one candidate with at most one local P7-to-P6 reconciliation retry."""
    claim = ready["claim"]
    module = ready["module"]
    rec = ready["rec"]
    claim_i = ready["claim_i"]
    spec = ready.get("spec")
    original_cohort = (
        getattr(claim, "search_cohort_id", None),
        getattr(claim, "search_denominator", None),
    )
    retry_count = 0
    reconciliation_sidecar: dict | None = None

    while True:
        # ---- P7: backtest (pre-existing OR just auto-implemented module) -- #
        _progress("evaluate", detail=f"P7 backtest: {_short_name(claim)}",
                  paper=title, claim_i=claim_i, claim_n=claim_n)
        backtest_result = backtest_service.execute(
            claim=claim,
            source=source,
            module=module,
            spec=spec,
            bundle=bundle,
            record=rec,
            run_log=run_log,
            cost_frac=cost_frac,
            claim_started=claim_started,
            provenance=provenance,
            synthetic=synthetic,
            auto_fetch_attempted=auto_fetch_attempted,
            retry_allowed=(retry_count == 0),
            reconciliation_attempted=(retry_count > 0),
        )
        provenance = backtest_result.provenance
        synthetic = backtest_result.synthetic
        if backtest_result.control is BacktestControl.RETRY_RECONSTRUCTION:
            if retry_count >= 1:
                if isinstance(reconciliation_sidecar, dict):
                    reconciliation_sidecar["outcome"] = "retry_access_failed"
                    reconciliation_sidecar["refusal_reason"] = (
                        "P7 reconciliation retry exhausted"
                    )
                append_decision(_needs_review(
                    claim,
                    "P7 reconciliation retry exhausted",
                    rec,
                    run_log,
                ))
                return _ReadyCandidateResult(
                    provenance=provenance, synthetic=synthetic
                )
            stages_seen = rec.get("stages") if isinstance(rec, dict) else {}
            if (
                not isinstance(stages_seen, dict)
                or "P7" in stages_seen
                or "P8" in stages_seen
                or rec.get("decision") is not None
            ):
                append_decision(_needs_review(
                    claim,
                    "P7 reconciliation refused after a P7/P8 stage or decision already existed",
                    rec,
                    run_log,
                ))
                return _ReadyCandidateResult(
                    provenance=provenance, synthetic=synthetic
                )
            retry_count += 1
            request = backtest_result.reconciliation_request
            parent_spec, parent_module = spec, module
            stages_seen = rec.setdefault("stages", {})
            if (
                "P6" in stages_seen
                and "P6_parent_pre_reconciliation" not in stages_seen
            ):
                stages_seen["P6_parent_pre_reconciliation"] = copy.deepcopy(
                    stages_seen["P6"]
                )
            if (
                "inputs_requested" in rec
                and "inputs_requested_parent_pre_reconciliation" not in rec
            ):
                rec["inputs_requested_parent_pre_reconciliation"] = copy.deepcopy(
                    rec["inputs_requested"]
                )
            replacement = reconstruction.reconstruct_from_feedback_once(
                claim=claim,
                source=source,
                parent_spec=parent_spec,
                parent_module=parent_module,
                request=request,
                bundle=bundle,
                cost_frac=cost_frac,
                use_llm=use_llm,
                catalog_snapshot=reconstruction.frozen_catalog_snapshot(),
                record=rec,
            )
            reconciliation_sidecar = build_spec_reconciliation_sidecar(
                request=request,
                parent_spec=parent_spec,
                parent_module=parent_module,
                result=replacement,
            )
            rec.setdefault("stages", {})[
                "P7_spec_reconciliation"
            ] = reconciliation_sidecar
            if not replacement.ready:
                append_decision(_needs_review(
                    claim,
                    "P7 reconciliation failed: " + str(replacement.reason),
                    rec,
                    run_log,
                ))
                return _ReadyCandidateResult(
                    provenance=provenance, synthetic=synthetic
                )
            if (
                getattr(claim, "search_cohort_id", None),
                getattr(claim, "search_denominator", None),
            ) != original_cohort:
                claim.search_cohort_id, claim.search_denominator = original_cohort
                append_decision(_needs_review(
                    claim,
                    "P7 reconciliation refused: search cohort identity changed",
                    rec,
                    run_log,
                ))
                return _ReadyCandidateResult(
                    provenance=provenance, synthetic=synthetic
                )
            spec, module = replacement.spec, replacement.module
            ready["spec"], ready["module"] = spec, module
            continue
        if backtest_result.control is BacktestControl.TERMINAL:
            append_decision(backtest_result.decision)
            return _ReadyCandidateResult(
                provenance=provenance, synthetic=synthetic
            )
        break

    if isinstance(reconciliation_sidecar, dict):
        retry_access = (
            (rec.get("stages") or {}).get("P7_series_access")
            if isinstance(rec.get("stages"), dict)
            else None
        )
        if isinstance(retry_access, dict) and retry_access.get("honesty_subset") is True:
            reconciliation_sidecar["outcome"] = "passed"
            reconciliation_sidecar["retry_p7_access"] = copy.deepcopy(retry_access)
            reconciliation_sidecar.pop("refusal_reason", None)

    mres = backtest_result.module_result
    bt = backtest_result.backtest
    family = backtest_result.family
    structured_family = backtest_result.structured_family
    is_auto = backtest_result.is_auto
    verdict_result = verdict_service.evaluate(
        claim=claim,
        backtest=bt,
        module_result=mres,
        module=module,
        bundle=bundle,
        spec=spec,
        record=rec,
        run_log=run_log,
        reader=reader,
        cost_frac=backtest_result.resolved_cost.cost_frac,
        bundle_synthetic=synthetic,
        is_auto=is_auto,
        use_llm=use_llm,
        paper_title=title,
        claim_i=claim_i,
        claim_n=claim_n,
    )
    if verdict_result.fidelity_rejection is not None:
        _persist_fidelity_rejection(
            claim, spec, verdict_result.fidelity_rejection
        )
    if verdict_result.control is VerdictControl.TERMINAL:
        append_decision(_engine_error(
            claim, "P8 verdict", verdict_result.error, rec, run_log,
        ))
        return _ReadyCandidateResult(provenance=provenance, synthetic=synthetic)

    dec = verdict_result.decision
    syn_here = verdict_result.synthetic
    _attach_reproduction_metadata(
        decision=dec,
        claim=claim,
        module=module,
        spec=spec,
        source=source,
        cost_frac=backtest_result.resolved_cost.cost_frac,
        backtest_result=backtest_result,
        verdict_result=verdict_result,
        backtest=bt,
    )
    if (
        isinstance(reconciliation_sidecar, dict)
        and reconciliation_sidecar.get("outcome") == "passed"
        and isinstance(spec, dict)
    ):
        # The final receipt must freeze the accepted child, not fall back to the
        # parent spec retained in the run-level generated-spec list.
        setattr(dec, "claim_spec", reproducibility.persisted_spec(spec))
    artifact_committer.commit(
        claim=claim,
        decision=dec,
        backtest=bt,
        module_result=mres,
        bundle=bundle,
        record=rec,
        run_log=run_log,
        append_decision=append_decision,
        source_id=source_id,
        source_title=title,
        family=family,
        structured_family=structured_family,
        provenance=provenance,
        datasets=list(backtest_result.consumed_series),
        synthetic=syn_here,
        use_llm=use_llm,
    )
    return _ReadyCandidateResult(provenance=provenance, synthetic=synthetic)


def _run_parallel_phase2(
        *, ready_for_backtest: list[dict], claim_workers: int, claim_governor,
        reconstruction: ReconstructionService,
        backtest_service: BacktestService, verdict_service: VerdictService,
        artifact_committer: ArtifactCommitter, bundle, run_log: dict,
        decisions: list, provenance: dict, synthetic: bool, source, reader: BrainReader,
        cost_frac: float, use_llm: bool, title: str, claims: list[Claim],
        source_id: str) -> _ParallelPhase2Result:
    """Run parallel P7-P8 and commit each worker's deferred artifacts in claim order."""
    def _phase2_one(_ready: dict) -> dict:
        claim = _ready["claim"]
        module = _ready["module"]
        rec = _ready["rec"]
        _ci = _ready["claim_i"]
        spec = _ready.get("spec")
        local_bundle = _isolated_bundle_access(bundle)
        local_run_log = {**run_log, "claims": []}
        local_auto_fetch_attempted: set[str] = set()
        local_decisions = []
        claim_started = _monotonic()
        local_provenance = provenance
        local_synthetic = synthetic
        with _defer_jsonl_events() as events:
            for _once in (None,):
                candidate_result = _evaluate_ready_candidate(
                    _ready,
                    reconstruction=reconstruction,
                    backtest_service=backtest_service,
                    verdict_service=verdict_service,
                    artifact_committer=artifact_committer,
                    bundle=local_bundle,
                    run_log=local_run_log,
                    append_decision=local_decisions.append,
                    provenance=local_provenance,
                    synthetic=local_synthetic,
                    source=source,
                    reader=reader,
                    cost_frac=cost_frac,
                    use_llm=use_llm,
                    title=title,
                    claim_n=len(claims),
                    source_id=source_id,
                    claim_started=claim_started,
                    auto_fetch_attempted=local_auto_fetch_attempted,
                )
                local_provenance = candidate_result.provenance
                local_synthetic = candidate_result.synthetic
        return {"claim_i": _ci, "decisions": local_decisions,
                "claims": list(local_run_log.get("claims", [])), "events": list(events),
                "provenance": local_provenance}

    def _phase2_on_error(item, exc):  # P-1: isolate a worker crash to its own claim
        return {"claim_i": item["claim_i"], "claims": [], "events": [],
                "decisions": [_engine_error(item["claim"], "parallel worker (phase2)", exc,
                                              item["rec"], run_log)]}

    try:
        phase2_results = _run_claim_tasks(
            ready_for_backtest, claim_workers, _phase2_one, _phase2_on_error, claim_governor)
        for result in phase2_results:
            _emit_jsonl_events(result.get("events", []))
            result_decisions = result.get("decisions", [])
            result_claims = result.get("claims", [])
            decisions.extend(result_decisions)
            run_log["claims"].extend(result_claims)
            # Merge each worker's provenance (auto-fetched series land in the worker's bundle CLONE,
            # so the run-level summary must aggregate them or a parallel run under-reports what data
            # it used vs serial). Union of per-series keys; base keys are shared so update is safe.
            if isinstance(result.get("provenance"), dict):
                provenance.update(result["provenance"])
    finally:
        _cleanup_run_cohorts(ready_for_backtest)
    return _ParallelPhase2Result(
        provenance=provenance,
    )


def _run_serial_phase2(
        *, ready_for_backtest: list[dict], reconstruction: ReconstructionService,
        backtest_service: BacktestService,
        verdict_service: VerdictService, artifact_committer: ArtifactCommitter,
        bundle, run_log: dict, decisions: list, provenance: dict, synthetic: bool,
        source, reader: BrainReader, cost_frac: float, use_llm: bool, title: str,
        claims: list[Claim], source_id: str) -> _SerialPhase2Result:
    """Run serial P7-P8 and commit each claim's artifacts immediately."""
    auto_fetch_attempted_series: set[str] = set()
    try:
        for _ready in ready_for_backtest:
            claim_started = _monotonic()
            candidate_result = _evaluate_ready_candidate(
                _ready,
                reconstruction=reconstruction,
                backtest_service=backtest_service,
                verdict_service=verdict_service,
                artifact_committer=artifact_committer,
                bundle=bundle,
                run_log=run_log,
                append_decision=decisions.append,
                provenance=provenance,
                synthetic=synthetic,
                source=source,
                reader=reader,
                cost_frac=cost_frac,
                use_llm=use_llm,
                title=title,
                claim_n=len(claims),
                source_id=source_id,
                claim_started=claim_started,
                auto_fetch_attempted=auto_fetch_attempted_series,
            )
            provenance = candidate_result.provenance
            synthetic = candidate_result.synthetic
    finally:
        _cleanup_run_cohorts(ready_for_backtest)

    return _SerialPhase2Result(
        provenance=provenance,
        synthetic=synthetic,
    )


def _processed_set() -> set[str]:
    """Filenames already processed (so the loop advances through inbox/ instead of
    re-running pdfs[0] forever). Reset by `make reset`."""
    p = config.PROCESSED_PAPERS
    if not p.exists():
        return set()
    try:
        return set(json.loads(p.read_text()).get("processed", []))
    except Exception:  # noqa: BLE001
        return set()


def _record_processed_source(source_id: str, paper_path: Path, text_sha256: str) -> None:
    existing = {}
    if config.PROCESSED_PAPERS.exists():
        try:
            raw = json.loads(config.PROCESSED_PAPERS.read_text())
            existing = raw if isinstance(raw, dict) else {}
        except Exception:  # noqa: BLE001
            existing = {}
    processed = set(existing.get("processed", []) or [])
    processed.add(paper_path.name)
    sources = dict(existing.get("sources", {}) or {})
    sources[source_id] = {
        "paper": paper_path.name,
        "content_sha256": text_sha256,
        "completed_at": _now(),
    }
    config.PROCESSED_PAPERS.parent.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_PAPERS.write_text(json.dumps({
        **existing,
        "processed": sorted(processed),
        "sources": sources,
        "updated_at": _now(),
    }, indent=2))


def _processed_source_entry(source_id: str) -> dict:
    if not config.PROCESSED_PAPERS.exists():
        return {}
    try:
        raw = json.loads(config.PROCESSED_PAPERS.read_text())
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(raw, dict):
        return {}
    sources = raw.get("sources", {}) or {}
    entry = sources.get(source_id, {})
    return entry if isinstance(entry, dict) else {}


def _inbox_pdfs() -> list[Path]:
    inbox = config.INBOX
    pdfs = sorted([p for p in inbox.iterdir() if p.suffix.lower() == ".pdf"]) if inbox.exists() else []
    if not pdfs:  # repo-root fallback (test convenience)
        pdfs = sorted(config.ROOT.glob("*.pdf"))
    return pdfs


def _find_paper(cli_path: str | None) -> Path | None:
    """Explicit --paper always wins. Otherwise return the first UNPROCESSED inbox paper
    (None when every paper has been run — the loop's natural stop condition)."""
    if cli_path:
        p = Path(cli_path)
        if not p.exists():
            print(f"penrose: paper not found: {p}")
            print("  Check the path, or drop a PDF into inbox/ and run `penrose run` (no --paper).")
            raise SystemExit(1)
        return p
    done = _processed_set()
    for p in _inbox_pdfs():
        if p.name not in done:
            return p
    return None


# --- module registry (cold-start: empty by default) ------------------------- #
# In v1 the operator registers modules they've authored (e.g. macro_vol_btc)
# before running the paper those modules target. A new paper with no module
# triggers ModuleSpec generation at P6.
REGISTRY: dict[str, object] = {}   # strategy_class -> module object with .run()
_REGISTRY_ALIAS_OWNERS: dict[str, str] = {}
_REGISTRY_CANONICAL_OWNERS: dict[str, str] = {}
_REGISTRY_CANONICAL_MODULES: dict[str, object] = {}

SPEC_SELF_CORRECTION_MAX_ATTEMPTS = 3


def _canonical_strategy_class(alias: str) -> str:
    return str(alias or "").replace("-", "_")


def _register_known_modules(
    registry: ModuleRegistry | None = None,
    *,
    context: RuntimeContext | None = None,
) -> None:
    """Best-effort registration of operator-supplied modules present on disk.

    Each module lives at modules/<id>/impl.py with a `run(bundle, claim, cost)`
    method. Module's `__strategy_class__` (and optional `__strategy_class_aliases__`)
    declare which claims it handles.
    """
    context = context or RuntimeContext.from_config()
    paths = context.paths
    if registry is None:
        # Compatibility adapter: the old pipeline owns these dictionaries and
        # continues to observe the same objects and ordering.
        registry = ModuleRegistry(
            modules=REGISTRY,
            alias_owners=_REGISTRY_ALIAS_OWNERS,
            canonical_owners=_REGISTRY_CANONICAL_OWNERS,
            canonical_modules=_REGISTRY_CANONICAL_MODULES,
        )
    modules_dir = paths.modules
    if not modules_dir.exists():
        return
    for mod_dir in modules_dir.iterdir():
        if not mod_dir.is_dir() or mod_dir.name.startswith("_"):
            continue
        impl = mod_dir / "impl.py"
        if not impl.exists():
            continue
        try:
            import importlib.util
            # D-002: decide whether this is an auto-generated (UNTRUSTED) module STATICALLY,
            # before any exec. `exec_module` runs the file's top-level code in penrose's process,
            # outside the Docker sandbox — a persisted malicious auto-impl would fire on every
            # run. Auto-generated modules are skipped here entirely (they're paper-specific and
            # never registered for cross-claim routing anyway, A-019; they execute ONLY in the
            # sandbox at backtest time). Only trusted operator modules are import-exec'd.
            if impl.is_symlink():
                print(f"[penrose] module {mod_dir.name} rejected: unsafe module path", file=sys.stderr)
                continue
            meta = impl_gen.ast_module_meta(impl.read_text())
            if meta["auto_generated"]:
                continue
            source_trust = sandbox.declared_source_trust(meta)
            if source_trust is sandbox.ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED:
                import types

                # Community code is registered from literal AST metadata only. Top-level code
                # is never imported on the host; every execution goes through Docker.
                module = types.SimpleNamespace(
                    __file__=str(impl),
                    __name__=f"community.{mod_dir.name}",
                    __auto_generated__=False,
                    __penrose_trust_level__=source_trust.value,
                    __module_id__=meta.get("module_id"),
                    __strategy_class__=meta.get("strategy_class"),
                    __strategy_class_aliases__=meta.get("aliases", []),
                )
            else:
                spec = importlib.util.spec_from_file_location(
                    f"modules.{mod_dir.name}.impl", impl)
                module = importlib.util.module_from_spec(spec)
                source_root = str(paths.root / "src")
                inserted = source_root not in sys.path
                if inserted:
                    sys.path.insert(0, source_root)
                try:
                    spec.loader.exec_module(module)
                finally:
                    if inserted:
                        try:
                            sys.path.remove(source_root)
                        except ValueError:
                            pass
            if getattr(module, "__auto_generated__", False):
                continue                          # belt-and-suspenders (should be caught above)
            primary = getattr(module, "__strategy_class__", None)
            aliases = set(getattr(module, "__strategy_class_aliases__", []) or [])
            if primary:
                aliases.add(primary)
            executable = (
                source_trust is sandbox.ModuleTrustLevel.GENERATED_COMMUNITY_UNTRUSTED
                or hasattr(module, "run")
            )
            if executable and aliases:
                owner = str(getattr(module, "__module_id__", "") or mod_dir.name)
                for alias in aliases:
                    canonical = _canonical_strategy_class(alias)
                    existing_owner = (
                        registry.canonical_owners.get(canonical)
                        or registry.alias_owners.get(alias)
                    )
                    if (existing_owner is not None and existing_owner != owner
                            and _canonical_strategy_class(existing_owner) == _canonical_strategy_class(owner)):
                        registry.alias_owners[alias] = existing_owner
                        registry.modules[alias] = registry.canonical_modules.get(canonical, module)
                        continue
                    # Trusted-first-wins: never let a later trusted module silently clobber an
                    # alias another already claimed (a real operator foot-gun — dir-iteration
                    # order would otherwise decide routing nondeterministically). First registrant
                    # keeps the alias; the collision is surfaced, not hidden.
                    if existing_owner is not None and existing_owner != owner:
                        print(f"[penrose] strategy_class alias collision: {alias!r} already owned by "
                              f"{existing_owner}; "
                              f"{mod_dir.name} not registered for it", file=sys.stderr)
                        continue
                    registry.canonical_owners[canonical] = owner
                    registry.canonical_modules[canonical] = module
                    registry.alias_owners[alias] = owner
                    registry.modules[alias] = module
        except Exception as e:  # noqa: BLE001
            print(f"[penrose] module {mod_dir.name} failed to load: {e}", file=sys.stderr)


def _family(claim, module, source=None, spec: dict | None = None) -> str:
    """C1: the multiple-testing family = strategy class + data domain. DSR deflation counts only
    sibling strategies in the same family, so unrelated domains don't raise each other's bar."""
    if (
        _authoritative_claim_type(claim, spec, source) == "provided_series_statistic"
        and _is_preregistered_single_cohort(claim, source)
    ):
        return f"provided_series_statistic::{getattr(claim, 'claim_id', 'unknown')}"
    if _authoritative_claim_type(claim, spec, source) == "predictive_regression":
        return f"predictive_regression::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "factor_spanning":
        return f"factor_spanning::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "relative_sharpe":
        return f"relative_sharpe::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "cross_sectional_sort":
        return f"cross_sectional_sort::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "event_study":
        return f"event_study::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "forecast_skill":
        return f"forecast_skill::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "formulaic_signal":
        return f"formulaic_signal::{_data_domain(claim)}"
    if _authoritative_claim_type(claim, spec, source) == "cross_sectional_alpha":
        return f"cross_sectional_alpha::{_data_domain(claim)}"
    if source_is_unanchored(getattr(claim, "source_type", "external_source")):
        return f"generated::{_data_domain(claim)}"
    cls = (getattr(claim, "applicable_strategy_class", "") or
           getattr(module, "__strategy_class__", "") or "unknown")
    # PEN-07: only the operator-registered controlled vocabulary may define a family. A
    # self-declared novel class would mint a fresh n=1 family per paper (denominator reset).
    if _canonical_strategy_class(cls) not in _REGISTRY_CANONICAL_OWNERS:
        return f"external::{_data_domain(claim)}"
    return f"{cls}::{_data_domain(claim)}"


def _holdout_unreachable_reason(claim: Claim, bt: dict | None = None) -> str | None:
    bt = bt or {}
    measured_costs = (
        getattr(config, "COST_PROVENANCE", "modeled") == "measured"
        or str(bt.get("cost_provenance") or "").strip().lower() == "measured"
    )
    execution_evidence = derive_execution_evidence(
        measured_costs=measured_costs,
        declared=bt.get("execution_evidence"),
    )
    if execution_evidence not in EXECUTION_EVIDENCE_SUPPORTS_RESEARCH:
        if execution_evidence == "replayed":
            return (
                "holdout not consulted: research-supported unreachable under replayed "
                "execution evidence - preserved for prospective or measured fills"
            )
        return ("holdout not consulted: research-supported unreachable under modeled costs - "
                "preserved for a measured-cost run")
    if source_is_unanchored(claim.source_type):
        return ("holdout not consulted: research-supported unreachable for unanchored source - "
                "preserved for external confirmation")
    return None


def _maybe_consult_holdout(
    claim: Claim,
    bt: dict,
    mres: dict,
    dec,
    synthetic: bool,
    *,
    module=None,
    context: RuntimeContext | None = None,
    burn_capability=None,
):
    holdout = {}
    if not (dec.verdict == "watch"
            and (bt.get("dsr") or 0) >= config.DSR_DECISION["watch_band"][1]):
        return dec, holdout
    reason = _holdout_unreachable_reason(claim, bt)
    if reason:
        holdout = {"not_consulted": True, "reason": reason}
        dec.metrics["holdout"] = holdout
        dec.rationale = f"{dec.rationale}; {reason}"
        return dec, holdout
    holdout = p7_backtest.final_holdout_eval(
        claim.claim_id,
        mres["net"],
        mres["bars_per_year"],
        context=context,
        burn_capability=burn_capability,
    )
    dec = stages.p8_verdict(
        claim, bt, holdout, synthetic, module=module,
    )   # may upgrade -> research-supported
    return dec, holdout


def _submission_archive_descriptor(
    paper_path: Path,
    *,
    claims_override: list[Claim] | None,
    original_submission: dict | None,
) -> tuple[str, dict]:
    """Resolve the raw submission boundary without decoding or mutating it."""
    descriptor = original_submission if isinstance(original_submission, dict) else {}
    explicit_kind = str(descriptor.get("submission_kind") or "").strip()
    suffix = paper_path.suffix.lower()
    kind = explicit_kind or (
        "claims_json" if claims_override is not None and suffix == ".json" else "paper"
    )
    if kind not in {"paper", "claims_json", "mcp_inline"}:
        kind = "paper"

    if "path" in descriptor and descriptor.get("path") is not None:
        return kind, {"original_path": Path(descriptor["path"])}
    if "payload" in descriptor:
        return kind, {"original_bytes": source_archive.serialize_submission_payload(
            descriptor.get("payload")
        ), "original_ext": ".json"}
    if "bytes" in descriptor and descriptor.get("bytes") is not None:
        extension = descriptor.get("ext")
        if not extension and kind != "paper":
            extension = ".json"
        return kind, {
            "original_bytes": descriptor.get("bytes"),
            "original_ext": extension,
        }
    return kind, {"original_path": paper_path}


def _archive_submission_safe(
    *,
    source_id: str,
    source_type: str,
    run_id: str,
    paper_path: Path,
    claims_override: list[Claim] | None,
    original_submission: dict | None,
    ingested,
    run_log: dict,
) -> dict | None:
    """Record the raw source while keeping all archive failures out of control flow."""
    submission_kind, raw_descriptor = _submission_archive_descriptor(
        paper_path, claims_override=claims_override, original_submission=original_submission
    )
    common = {
        "source_id": source_id,
        "source_type": source_type,
        "run_id": run_id,
        "submission_kind": submission_kind,
        "ingested": ingested,
        "corpus_epoch_id": run_log.get("corpus_epoch_id"),
        "ingested_at": run_log.get("run_at"),
    }
    archive = None
    try:
        archive = source_archive.archive_submission(**common, **raw_descriptor)
    except Exception as exc:  # noqa: BLE001 — archive must never abort a run
        print(f"[penrose] source archive unavailable; continuing: {type(exc).__name__}: {exc}",
              file=sys.stderr)

    # A structured override is normally backed by the exact --claims file or
    # MCP payload.  If that boundary is unavailable, retain a deterministic
    # normalized fallback and say so explicitly rather than pretending it is
    # the original submission.
    if archive is None and claims_override is not None:
        try:
            fallback = source_archive.serialize_normalized_claims(claims_override)
            archive = source_archive.archive_submission(
                **common,
                original_bytes=fallback,
                original_ext=".json",
                metadata_note=(
                    "original structured submission unavailable; normalized claims fallback "
                    "archived"
                ),
                original_available=False,
            )
        except Exception as exc:  # noqa: BLE001 — fallback remains best effort
            print(f"[penrose] source archive fallback unavailable; continuing: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)

    if isinstance(archive, dict):
        run_log["source_archive"] = {
            **archive,
            "submission_kind": submission_kind,
        }
        return archive

    run_log["source_archive"] = {
        "status": "unavailable",
        "submission_kind": submission_kind,
    }
    return None


def _archive_normalized_claims_safe(archive: dict | None, claims: list[Claim]) -> None:
    if not isinstance(archive, dict) or not archive.get("archive_dir"):
        return
    try:
        source_archive.archive_normalized_claims(archive["archive_dir"], claims)
    except Exception as exc:  # noqa: BLE001 — normalized archival is observability only
        print(f"[penrose] source archive unavailable; continuing: {type(exc).__name__}: {exc}",
              file=sys.stderr)


def run_source(paper_path: Path, *, use_llm: bool | None = None,
               claims_override: list[Claim] | None = None,
               source_type: str = "external_source",
               bundle_override=None,
               force: bool = False,
               max_claims: int | None = None,
               supersede_claim_ids: frozenset[str] | None = None,
               max_claim_workers: int | str | None = None,
               principal: str = "cli",
               original_submission: dict | None = None,
               holdout_burn_capability=None,
               context: RuntimeContext | None = None) -> dict:
    """Run one paper end-to-end. Returns the run log (also written to runs.jsonl)."""
    context = context or RuntimeContext.from_config()
    # Confirmation authority is a capability for the dedicated confirmation
    # replay only.  Refuse ordinary adjudication before it can fetch one bar.
    authority = getattr(context, "data_access", None)
    if isinstance(authority, DataAccessAuthority) and authority.mode == "confirmation":
        active_data_access(authority)
        if source_type != "confirmation":
            raise EngineInvariantError(
                "confirmation data access is restricted to a confirmation run"
            )
    def _emit_session_envelope(audit_log, run_log, validated_source_type):
        _audit_call(
            audit_log.envelope,
            __version__,
            config_fingerprint(),
            _audit_data_sources(run_log),
            _audit_seeds(),
            platform_tuple(),
            _audit_reproducibility_class(validated_source_type),
        )

    session = SourceSession.start(
        paper_path,
        source_type=source_type,
        claims_override=claims_override,
        force=force,
        max_claim_workers=max_claim_workers,
        principal=principal,
        original_submission=original_submission,
        deps=SourceSessionDeps(
            ensure_output_dirs=config.ensure_output_dirs,
            validate_source_type=validate_source_type,
            reader_factory=BrainReader,
            resolve_workers=_claim_worker_resolution,
            log_worker_resolution=_log_claim_worker_resolution,
            configure_governor=worker_control.configure_claim_governor,
            set_pipeline_status=_set_pipeline_status,
            progress=_progress,
            sanitize=p1_ingest.sanitize,
            now=_now,
            new_run_suffix=lambda: uuid.uuid4().hex,
            audit_factory=AuditLog,
            stamp_epoch=stamp_epoch,
            archive_submission=_archive_submission_safe,
            emit_audit_envelope=_emit_session_envelope,
            audit_root=lambda: Path(config.AUDIT),
        ),
    )
    paper_path = session.paper_path
    source_type = session.source_type
    reader = session.reader
    run_log = session.run_log
    claim_workers = session.claim_workers
    claim_governor = session.claim_governor
    source = session.source
    source_id = session.source_id
    title = session.title
    run_id = session.run_id
    audit_path = session.audit_path
    audit_log = session.audit_log
    source_archive_info = session.source_archive_info

    run_finalizer = _build_run_finalizer()

    # ---- P1: ingest -------------------------------------------------------- #
    prior = _processed_source_entry(source_id)
    if (
        not force
        and prior.get("completed_at")
        and prior.get("content_sha256") == source.text_sha256
    ):
        msg = "already processed (unchanged); use --force to re-run"
        print(f"[penrose] {source_id}: {msg}", file=sys.stderr)
        run_log["idempotency"]["skipped"] = True
        run_log["note"] = msg
        return run_finalizer.finalize_idempotent(
            source_archive_info=source_archive_info,
            normalized_claims=(
                list(claims_override) if claims_override is not None else []
            ),
            audit_log=audit_log,
            audit_path=audit_path,
            run_log=run_log,
            source_id=source_id,
            paper_path=paper_path,
            text_sha256=source.text_sha256,
        )

    # Keep the original per-kind archive for existing consumers.  The new
    # content-addressed archive above is additive and owns exact raw bytes.
    archive_kind = ("dreams" if source_type == "generated_hypothesis"
                    else "syntheses" if source_type in {"synthesized_hypothesis", "confirmation"}
                    else "papers")
    arch = config.ARCHIVES / archive_kind / source_id
    try:
        arch.mkdir(parents=True, exist_ok=True)
        metadata_path = arch / "metadata.json"
        try:
            with metadata_path.open("x") as metadata_file:
                _meta = {
                    "source_id": source_id, "title": source.title,
                    "ingested_at": _now(), "sha": source.text_sha256,
                    "n_pages": source.n_pages, "injection_flags": source.injection_flags,
                }
                # Presentation-only display fields, added ONLY when the (opt-in) titler produced
                # something distinct — so default/eval runs stay byte-identical (golden-stable).
                _dt = getattr(source, "display_title", "") or ""
                _ds = getattr(source, "display_summary", "") or ""
                if _dt and _dt != source.title:
                    _meta["display_title"] = _dt
                if _ds:
                    _meta["display_summary"] = _ds
                metadata_file.write(json.dumps(_meta, indent=2, sort_keys=True))
        except FileExistsError:
            pass
    except Exception as exc:  # noqa: BLE001 — legacy archive is additive too
        print(f"[penrose] source archive unavailable; continuing: {type(exc).__name__}: {exc}",
              file=sys.stderr)

    no_llm_requested = use_llm is False
    if use_llm is None:
        use_llm = _llm_available()

    # ---- relevance gate (pre-P2): skip off-domain papers before the expensive stages --- #
    # A paper with no claim testable against our data domains (e.g. nuclear physics) would
    # otherwise burn LLM budget and clutter the data-request backlog. Fails open.
    if claims_override is None and use_llm and getattr(config, "RELEVANCE_GATE", True):
        _progress("relevance", paper=title)
        rel = relevance.screen(source.title, source.text)
        run_log["relevance"] = rel
        if not rel.get("relevant", True):
            print(f"[penrose] off-domain, skipping P2+: {rel.get('reason')}", file=sys.stderr)
            if source_archive_info is None:
                source_archive_info = _archive_submission_safe(
                    source_id=source_id,
                    source_type=source_type,
                    run_id=run_id,
                    paper_path=paper_path,
                    claims_override=[],
                    original_submission=original_submission,
                    ingested=source,
                    run_log=run_log,
                )
            # A non-result cannot supersede a prior adjudication. See
            # docs/adr/0001-append-only-decision-supersession.md.
            return run_finalizer.finalize_offdomain(
                source_archive_info=source_archive_info,
                source=source,
                source_id=source_id,
                relevance=rel,
                run_log=run_log,
                audit_log=audit_log,
                audit_path=audit_path,
                paper_path=paper_path,
            )

    # register operator-supplied modules FIRST, so P2 can reuse their strategy classes
    # (controlled-vocabulary routing — the LLM names an existing class when a claim fits,
    # instead of inventing a unique one that never routes). Cold-start aware.
    _register_known_modules()
    run_log["registry"] = list(REGISTRY.keys())
    known = _known_classes()

    # ---- P2: claim extraction --------------------------------------------- #
    extraction = _build_claim_extraction().extract(
        source=source,
        title=title,
        source_type=source_type,
        run_log=run_log,
        claims_override=claims_override,
        use_llm=use_llm,
        known_classes=known,
    )
    claims = extraction.claims
    p2_prov = extraction.provenance

    run_log["p2"] = p2_prov
    if source_archive_info is None and claims_override is None:
        source_archive_info = _archive_submission_safe(
            source_id=source_id,
            source_type=source_type,
            run_id=run_id,
            paper_path=paper_path,
            claims_override=list(claims),
            original_submission=original_submission,
            ingested=source,
            run_log=run_log,
        )
    if not claims:
        run_log["note"] = "no claims extracted; pipeline ends here"
        if (no_llm_requested and claims_override is None and
                p2_prov.get("mode") == "manual" and p2_prov.get("error")):
            print(
                f"[penrose] --no-llm uses a hand-authored claims.py fixture for extraction; "
                f"this source ({source_id}) has none, so 0 claims were extracted. Provide a "
                "claims.py fixture for it, or drop --no-llm and set an LLM API key to "
                "extract claims from prose.",
                file=sys.stderr,
            )
        # Suspicious zero extraction must fail loudly; see
        # docs/adr/0001-append-only-decision-supersession.md.
        if _zero_extraction_is_suspicious(source, p2_prov):
            _zero_extraction_engine_error(source, source_id, p2_prov, run_log)
            run_log["engine_error"] = True
        # A non-result cannot supersede a prior adjudication; see the ADR above.
        return run_finalizer.finalize_zero_claim(
            source_archive_info=source_archive_info,
            audit_log=audit_log,
            audit_path=audit_path,
            run_log=run_log,
            source_id=source_id,
            paper_path=paper_path,
            text_sha256=source.text_sha256,
        )
    requested_supersede_claim_ids = (
        frozenset(str(claim_id) for claim_id in supersede_claim_ids)
        if supersede_claim_ids is not None else None
    )
    supersede_claim_ids = None
    if max_claims is not None:
        max_claims = max(0, int(max_claims))
        run_log["max_claims"] = max_claims
        was_truncated = len(claims) > max_claims
        claims = claims[:max_claims]
        if was_truncated:
            supersede_claim_ids = frozenset(
                str(claim.claim_id) for claim in claims
            )
    if requested_supersede_claim_ids is not None:
        # Targeted re-adjudication is append-only, but must not supersede an
        # unrelated decision merely because it shares a source.  Intersect
        # with the claims actually admitted to this run so an invalid caller
        # cannot name an absent identity as superseded.
        supersede_claim_ids = requested_supersede_claim_ids & frozenset(
            str(claim.claim_id) for claim in claims
        )
    _archive_normalized_claims_safe(source_archive_info, list(claims))

    # ---- one data pull shared across claims ------------------------------- #
    bundle = bundle_override if bundle_override is not None else dataclient.fetch_bundle(context=context)
    provenance = bundle.provenance_summary()
    # Record the data-access provenance (mode + frozen reserve-manifest hash) for replay
    # verification ONLY when a confirmation reserve is actually in force. With no reserve
    # declared (the default) there is nothing to exclude and nothing to verify, so we emit
    # no stamp -- keeping ordinary run artifacts byte-identical to the pre-reserve behavior.
    _access_prov = getattr(bundle, "access_provenance", None)
    if callable(_access_prov) and (config.CONFIRMATION_RESERVE.get("epochs") or []):
        run_log["data_access"] = _access_prov()
    synthetic = bundle.any_synthetic()
    cost_frac = config.VOL_TRADE_COST["deribit_roundtrip_bps_of_vega"] / 1e4
    run_log["cost_frac"] = cost_frac

    decisions = []
    specs_generated = []
    ready_for_backtest = []

    claims_for_phase1 = claims
    claim_services = _build_claim_run_services(
        context, holdout_burn_capability=holdout_burn_capability)
    claim_screening = claim_services.screening
    reconstruction = claim_services.reconstruction
    backtest_service = claim_services.backtest
    verdict_service = claim_services.verdict
    artifact_committer = claim_services.artifacts
    register_generated_module_parallel = claim_services.register_generated_module_parallel

    if claim_workers > 1 and len(claims) > 1:
        parallel_phase1 = _run_parallel_phase1(
            claims=claims,
            claim_workers=claim_workers,
            claim_governor=claim_governor,
            claim_screening=claim_screening,
            reconstruction=reconstruction,
            register_generated_module_parallel=register_generated_module_parallel,
            bundle=bundle,
            run_log=run_log,
            source=source,
            reader=reader,
            use_llm=use_llm,
            synthetic=synthetic,
            cost_frac=cost_frac,
            title=title,
        )
        decisions.extend(parallel_phase1.decisions)
        specs_generated.extend(parallel_phase1.generated_specs)
        ready_for_backtest.extend(parallel_phase1.ready_for_backtest)
        run_log["claims"].extend(parallel_phase1.claims)
        if parallel_phase1.degraded_llm:
            run_log["degraded_llm"] = True
        claims_for_phase1 = []

    serial_phase1 = _run_serial_phase1(
        claims=claims_for_phase1,
        claim_screening=claim_screening,
        reconstruction=reconstruction,
        bundle=bundle,
        run_log=run_log,
        source=source,
        reader=reader,
        use_llm=use_llm,
        synthetic=synthetic,
        cost_frac=cost_frac,
        title=title,
    )
    decisions.extend(serial_phase1.decisions)
    specs_generated.extend(serial_phase1.generated_specs)
    ready_for_backtest.extend(serial_phase1.ready_for_backtest)

    _register_run_cohorts(ready_for_backtest, source_id, source)

    if claim_workers > 1 and ready_for_backtest:
        parallel_phase2 = _run_parallel_phase2(
            ready_for_backtest=ready_for_backtest,
            claim_workers=claim_workers,
            claim_governor=claim_governor,
            reconstruction=reconstruction,
            backtest_service=backtest_service,
            verdict_service=verdict_service,
            artifact_committer=artifact_committer,
            bundle=bundle,
            run_log=run_log,
            decisions=decisions,
            provenance=provenance,
            synthetic=synthetic,
            source=source,
            reader=reader,
            cost_frac=cost_frac,
            use_llm=use_llm,
            title=title,
            claims=claims,
            source_id=source_id,
        )
        provenance = parallel_phase2.provenance
        ready_for_backtest = []

    serial_phase2 = _run_serial_phase2(
        ready_for_backtest=ready_for_backtest,
        reconstruction=reconstruction,
        backtest_service=backtest_service,
        verdict_service=verdict_service,
        artifact_committer=artifact_committer,
        bundle=bundle,
        run_log=run_log,
        decisions=decisions,
        provenance=provenance,
        synthetic=synthetic,
        source=source,
        reader=reader,
        cost_frac=cost_frac,
        use_llm=use_llm,
        title=title,
        claims=claims,
        source_id=source_id,
    )
    provenance = serial_phase2.provenance
    synthetic = serial_phase2.synthetic

    return run_finalizer.finalize(
        claims=claims,
        decisions=decisions,
        run_log=run_log,
        specs_generated=specs_generated,
        source=source,
        source_id=source_id,
        paper_title=title,
        run_id=run_id,
        paper_path=paper_path,
        provenance=provenance,
        bundle=bundle,
        audit_log=audit_log,
        audit_path=audit_path,
        cost_frac=cost_frac,
        synthetic=synthetic,
        p2_mode=p2_prov.get("mode", "unknown"),
        use_llm=use_llm,
        supersede_claim_ids=supersede_claim_ids,
    )


# --- helpers --------------------------------------------------------------- #

def _short_name(claim) -> str:
    """A short human-readable label so a proposal can be referenced by name, not just id."""
    s = (getattr(claim, "applicable_strategy_class", "") or "").strip()
    if s and s.lower() not in ("", "unknown", "none"):
        return s[:60]
    words = (getattr(claim, "statement", "") or "").split()
    return (" ".join(words[:8])[:60]) or claim.claim_id


def _record_spec_inputs(rec: dict, spec: dict | None) -> None:
    try:
        inputs = (spec or {}).get("inputs", [])
        if not isinstance(inputs, list):
            return
        out: list[str] = []
        seen: set[str] = set()
        for raw in inputs:
            name = str(raw or "").strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
        if out:
            rec["inputs_requested"] = out
    except Exception:  # noqa: BLE001 — trace metadata only
        pass


def _run_module_once(module, bundle, claim, cost_frac, is_auto: bool):
    if is_auto or sandbox.requires_sandbox(module):
        # Generated/community code -> Docker sandbox, NEVER host import/execution.
        return sandbox.run_in_container(getattr(module, "__file__", ""), bundle, claim, cost_frac)
    try:
        return module.run(bundle, claim, cost_frac)   # operator/trusted module, in-process
    except TypeError:
        # legacy signature: run(bundle, channel, cost_frac)
        try:
            return _run_legacy_module(module, bundle, claim, cost_frac)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "reason": f"engine_error: legacy module raised {type(e).__name__}: {e}"}
    except Exception as e:  # noqa: BLE001 — a buggy module must not abort the whole paper (A-027)
        return {"ok": False, "reason": f"engine_error: module raised {type(e).__name__}: {e}"}


def _maybe_attach_parameter_fragility(bt: dict, module, bundle, claim, cost_frac, spec, dec) -> bool:
    """Attach parameter-fragility metrics only for provisional survivor candidates."""
    try:
        if getattr(dec, "verdict", None) not in ("watch", "research-supported"):
            return False
        gate = getattr(config, "FRAGILITY_GATE", {})
        if not gate.get("enabled", True):
            return False
        min_configs = int(gate.get("min_configs", 4))
        if p7_backtest.declared_grid_size(spec) < min_configs:
            return False
        if not getattr(module, "__supports_param_override__", False):
            return False
        bt["parameter_fragility"] = robustness.parameter_fragility(
            module, bundle, claim, cost_frac, spec, p7_backtest.OOS_FRAC)
        return True
    except Exception as exc:  # noqa: BLE001
        bt["parameter_fragility"] = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
        return True


def _maybe_attach_frozen_portfolio_battery(bt: dict, module, bundle, claim, cost_frac, spec, dec) -> bool:
    """Attach one fixed, log-only adverse battery for a frozen survivor."""
    if (bt.get("claim_type") != "frozen_portfolio"
            or getattr(dec, "verdict", None) not in ("watch", "research-supported")
            or not config.FROZEN_PORTFOLIO_BATTERY.get("enabled", True)):
        return False
    try:
        if not hasattr(module, "run_perturbed"):
            return False
        probes = frozen_portfolio.referee_perturbations(spec or getattr(module, "spec", {}))
        from . import p7_backtest as _p7
        # This is log-only like replay: obtain a fresh base net for the fixed
        # OOS comparison, never alter P7's scored net or its trial ledger.
        base_result = module.run(bundle, claim, cost_frac)
        base_net = base_result.get("net") if isinstance(base_result, dict) and base_result.get("ok") else None
        base_net = pd.Series(base_net) if base_net is not None else None
        n = len(base_net) if base_net is not None else 0
        i, o = int(n * _p7.IS_FRAC), int(n * (_p7.IS_FRAC + _p7.OOS_FRAC))
        base_holdout_start = base_net.index[o] if base_net is not None and n > o else None
        base_oos = base_net.iloc[i:o].dropna().astype(float) if base_net is not None else pd.Series(dtype=float)
        base_edge = float(base_oos.mean()) if len(base_oos) else 0.0
        rows = []
        for probe in probes:
            row = {"name": probe["name"]}
            result = module.run_perturbed(bundle, claim, cost_frac, probe)
            net = result.get("net") if isinstance(result, dict) and result.get("ok") else None
            probe_n = len(net) if net is not None else 0
            probe_i, probe_o = int(probe_n * _p7.IS_FRAC), int(probe_n * (_p7.IS_FRAC + _p7.OOS_FRAC))
            window = pd.Series(net).iloc[probe_i:probe_o] if net is not None else pd.Series(dtype=float)
            # Probes are diagnostic only and must remain blind to the base
            # run's locked-holdout calendar region, even when a perturbation
            # changes the probe's own length.
            if base_holdout_start is not None:
                window = window.loc[window.index < base_holdout_start]
            window = window.dropna().astype(float)
            edge = float(window.mean()) if len(window) else None
            sharpe = robustness._sharpe(window.to_numpy(dtype=float), float(result.get("bars_per_year", 252))) if len(window) else 0.0
            passed = bool(edge is not None and edge > 0.0 and sharpe > 0.0)
            row.update(oos_n=int(len(window)), oos_mean_edge=edge, oos_sharpe=float(sharpe), passed=passed)
            if not passed and isinstance(result, dict) and not result.get("ok"):
                row["reason"] = result.get("reason")
            rows.append(row)
        fixed = rows[:len(frozen_portfolio.BATTERY_START_JITTER_BARS) + 2]
        jackknife = rows[len(fixed):]
        worst = min(rows, key=lambda row: (float(row["oos_mean_edge"]) if row["oos_mean_edge"] is not None else float("-inf"), row["name"]))
        jackknife_min = min(jackknife, key=lambda row: (float(row["oos_mean_edge"]) if row["oos_mean_edge"] is not None else float("-inf"), row["name"])) if jackknife else None
        jackknife_fragile = bool(base_edge <= 0.0 or jackknife_min is None or jackknife_min["oos_mean_edge"] is None
                                 or jackknife_min["oos_mean_edge"] < 0.25 * base_edge)
        bt["frozen_portfolio_battery"] = {
            "ran": True,
            "battery_version": frozen_portfolio.BATTERY_VERSION,
            "perturbations": rows,
            "battery_fragile": not all(row["passed"] for row in fixed),
            "jackknife_fragile": jackknife_fragile,
            "worst_perturbation": worst["name"],
            "jackknife_min_drop": jackknife_min,
            "base_oos_mean_edge": base_edge,
        }
        return True
    except Exception as exc:  # noqa: BLE001 - adverse lens must fail gracefully
        bt["frozen_portfolio_battery"] = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
        return True


def module_for_replay(
    spec: dict, claim, *, context: RuntimeContext | None = None,
):
    """Build the same deterministic executor the run path uses for a stored spec."""
    spec_kind_routing = spec_gen.relationship_spec_kind_routing(claim, spec)
    if spec_kind_routing is not None:
        raise ValueError(f"needs_kind_review: {spec_kind_routing['reason']}")
    claim_type = _authoritative_claim_type(claim, spec)
    kind_routing = _claim_kind_routing(claim, claim_type=claim_type)
    if kind_routing is not None:
        raise ValueError(f"needs_kind_review: {kind_routing['reason']}")
    if claim_type == "provided_series_statistic":
        return provided_series.build_module(spec, claim)
    if claim_type == "event_market_strategy":
        return event_market.build_module(spec, claim)
    if claim_type == "predictive_regression":
        return predictive_regression.build_module(spec, claim)
    if claim_type == "factor_spanning":
        return factor_spanning.build_module(spec, claim)
    if claim_type == "relative_sharpe":
        return relative_sharpe.build_module(spec, claim)
    if claim_type == "cross_sectional_sort":
        return cross_sectional_sort.build_module(spec, claim)
    if claim_type == "event_study":
        return event_study.build_module(spec, claim)
    if claim_type == "forecast_skill":
        return forecast_skill.build_module(spec, claim)
    if claim_type == "cross_sectional_alpha":
        return cross_sectional_alpha.build_module(spec, claim)
    if claim_type == "formulaic_signal":
        return formulaic_signal.build_module(spec, claim)
    if claim_type == "frozen_portfolio":
        return frozen_portfolio.build_module(spec, claim)
    if claim_type == "relationship_signal":
        return relationship_signal.build_module(spec, claim)
    if context is None:
        _register_known_modules()
        registry = REGISTRY
    else:
        _register_known_modules(registry=context.module_registry, context=context)
        registry = context.module_registry.modules
    module = registry.get(getattr(claim, "applicable_strategy_class", ""))
    if module is None:
        raise ValueError(f"no executor for claim_type={claim_type!r}")
    return module


def replay_reconstruction_spec(
    spec: dict,
    claim,
    bundle,
    *,
    cost_frac: float = 0.0,
    resolved_cost: ResolvedCost | None = None,
    holdout_outcome: dict | None = None,
    context: RuntimeContext | None = None,
) -> dict:
    """Replay P7/P8 through the production module/backtest/verdict functions.

    A stored holdout outcome may be reapplied, but replay never consults or burns the
    single-use holdout lock.
    """
    resolved = resolved_cost or ResolvedCost(
        cost_frac=float(cost_frac),
        provenance={},
        schedule_version=str(
            config.EXECUTION_COST_SCHEDULE.get("version") or ""
        ),
    )
    if not isinstance(resolved, ResolvedCost):
        raise TypeError("replay_reconstruction_spec requires ResolvedCost")
    module = module_for_replay(spec, claim, context=context)
    local_bundle = _isolated_bundle_access(bundle)
    if hasattr(local_bundle, "reset_access"):
        local_bundle.reset_access()
    is_auto = bool(getattr(module, "__auto_generated__", False))
    mres = _run_module_once(
        module, local_bundle, claim, resolved.cost_frac, is_auto
    )
    if not isinstance(mres, dict) or not mres.get("ok"):
        reason = (mres or {}).get("reason") if isinstance(mres, dict) else "module returned non-dict"
        raise RuntimeError(str(reason or "module returned not-ok"))
    from .execution_typing import resolve_typed_authority, spec_declares_typing

    missing = [
        k
        for k in (
            ("net", "bars_per_year")
            if spec_declares_typing(spec)
            else ("net", "positions", "bars_per_year")
        )
        if k not in mres
    ]
    if missing:
        raise RuntimeError(f"module result missing keys {missing}")
    typing_resolution = resolve_typed_authority(
        spec, mres, local_bundle, resolved
    )
    if typing_resolution.failure is not None:
        raise RuntimeError(
            f"execution typing: {typing_resolution.failure.message}"
        )
    typed_derivation = typing_resolution.derivation
    scored_net = (
        typed_derivation.engine_net
        if typed_derivation is not None
        else mres["net"]
    )
    scored_positions = (
        typed_derivation.engine_positions
        if typed_derivation is not None
        else mres["positions"]
    )
    scored_payoff = (
        typed_derivation.payoff
        if typed_derivation is not None
        else mres.get("payoff")
    )
    scored_position_signed = (
        typed_derivation.executed_restricted
        if typed_derivation is not None
        else mres.get("position_signed")
    )

    family = _family(claim, module, None, spec)
    reg_schemes = {}
    for _rk in ("btc_vol_regime", "btc_trend_regime"):
        _rs = getattr(local_bundle, "series", {}).get(_rk)
        if (_rs is not None and getattr(_rs, "available", False)
                and getattr(_rs, "data", None) is not None):
            reg_schemes[_rk] = _rs.data
    if mres.get("regime_schemes"):
        if not isinstance(mres["regime_schemes"], dict):
            raise RuntimeError("module regime_schemes must be a mapping")
        reg_schemes.update(mres["regime_schemes"])
    elif mres.get("prices") is not None:
        try:
            reg_schemes.update(regime_lib.regime_schemes(mres["prices"]))
        except Exception:  # noqa: BLE001
            pass
    reg_schemes = reg_schemes or None

    bt = p7_backtest.run_backtest(
        claim.claim_id, scored_net, scored_positions, mres["bars_per_year"],
        payoff=scored_payoff, position_signed=scored_position_signed,
        # REPRODUCTION must never mutate the deflation trial ledger (would corrupt future runs' DSR).
        log=False,
        cost_frac=resolved.cost_frac, wf_frame=mres.get("wf_frame"), family=family,
        generation_source=_generation_source_for(claim, spec, None),
        search_cohort_id=claim.search_cohort_id,
        search_denominator=claim.search_denominator,
        preregistered_single_cohort=_is_preregistered_single_cohort(claim, None),
        declared_grid_size=p7_backtest.declared_grid_size(spec),
        regime_schemes=reg_schemes,
        declared_regime=claim.declared_regime,
        **(
            {"execution_context": mres["execution_context"]}
            if "execution_context" in mres else {}
        ),
        context=context)
    claim_type = _authoritative_claim_type(claim, spec, None)
    bt.setdefault("claim_type", claim_type)
    if typing_resolution.audit is not None:
        bt["execution_typing"] = typing_resolution.audit
    for _mk in (
        "event_market", "cost_provenance", "capacity_provenance",
        "book_replay", "execution_evidence", "frozen_portfolio",
    ):
        if _mk in mres and (_mk != "frozen_portfolio" or claim_type == "frozen_portfolio"):
            bt[_mk] = mres[_mk]
    if claim.source_type == "external_source":
        sample_end = (claim.sample_period or {}).get("end") if claim.sample_period else None
        data_end = None
        post_years = None
        try:
            data_end_ts = scored_net.dropna().index.max()
            data_end = str(data_end_ts.date())
            if sample_end:
                post_years = (data_end_ts.tz_localize(None) - pd.Timestamp(sample_end)).days / 365.25
        except Exception:  # noqa: BLE001
            post_years = None
        bt["post_sample"] = {
            "sample_end": sample_end,
            "data_end": data_end,
            "post_years": post_years,
            "declared": claim.sample_period is not None,
        }

    syn_here = local_bundle.any_synthetic() if is_auto else local_bundle.accessed_synthetic()
    holdout = dict(holdout_outcome or {})
    dec = stages.p8_verdict(
        claim, bt, holdout, syn_here, module=module,
    )
    _attached_fragility = _maybe_attach_parameter_fragility(
        bt, module, local_bundle, claim, resolved.cost_frac, spec, dec
    )
    _attached_battery = _maybe_attach_frozen_portfolio_battery(
        bt, module, local_bundle, claim, resolved.cost_frac, spec, dec
    )
    if _attached_fragility or _attached_battery:
        _first_dec = dec
        dec = stages.p8_verdict(
            claim, bt, holdout, syn_here, module=module,
        )
        VerdictService._assert_nonincreasing_reverdict(_first_dec, dec)
    # REPRODUCTION must NEVER consult the single-use locked holdout: it is a one-time discovery event
    # (O_CREAT|O_EXCL burn-once), already spent during the original run. Replaying compares the
    # discovery-side computation; a verdict that depended on the holdout is a known replay limitation,
    # not grounds to re-burn the firewall.
    dec.metrics["corpus_isolation"] = stages.corpus_isolation(claim, BrainReader())
    # Return the per-verdict synthetic flag computed on the ISOLATED bundle: a replay
    # consumer (rescore_replay analysis record) cannot recompute it from the outer bundle,
    # whose access set never saw the module's reads through local_bundle. Mislabeling this
    # would let synthetic-tainted replayed evidence pass the non-synthetic corpus filter.
    return {"decision": dec, "backtest": bt, "holdout": holdout, "module_result": mres,
            "synthetic": bool(syn_here)}


# Trivial/blank inputs may legitimately have no claims; non-trivial inputs fail loudly.
# See docs/adr/0001-append-only-decision-supersession.md.
MIN_CHARS_FOR_LOUD_ZERO_EXTRACTION = 80


def _zero_extraction_is_suspicious(source, p2_prov: dict) -> bool:
    """Flag extraction fallback or non-trivial empty LLM output without raising.

    See ``docs/adr/0001-append-only-decision-supersession.md``.
    """
    try:
        mode = str((p2_prov or {}).get("mode") or "")
        if mode == "fallback-after-error":
            return True
        n_chars = int(getattr(source, "n_chars", 0) or 0)
        return mode == "llm" and n_chars >= MIN_CHARS_FOR_LOUD_ZERO_EXTRACTION
    except Exception:  # noqa: BLE001 — the loud-failure guard must itself never crash the run
        return False


def _zero_extraction_engine_error(source, source_id: str, p2_prov: dict, run_log: dict):
    """Loud, human-readable engine_error decision for a suspicious zero-claim extraction.

    Written as a SOURCE-level decision (there is no Claim object — extraction itself is
    what failed) so the run can never look like a silent success. Deliberately does NOT
    call _supersede_decision_rows: no claim was re-adjudicated here, so no prior decision
    for this source is superseded by this non-result (that ordering is FIX 1)."""
    from ..brain import Decision, default_revisit_at
    claim_id = f"{source_id}-c0"
    mode = str((p2_prov or {}).get("mode") or "unknown")
    detail = str((p2_prov or {}).get("extraction_error") or (p2_prov or {}).get("error") or "").strip()
    retry_note = ""
    if (p2_prov or {}).get("retry_on_zero"):
        retry_note = " after retry-on-zero extraction hardening ran once"
    rationale = (
        f"engine error: P2 claim extraction returned ZERO claims for a non-trivial source "
        f"({getattr(source, 'n_chars', 0)} chars, p2_mode={mode}){retry_note}"
        + (f": {detail}" if detail else "")
        + ". Very likely an extraction failure (LLM/network hiccup, or a vocabulary-"
          "confusion misjudgment reading the source as an admin/report document rather "
          "than a research paper) — not an empty paper. Needs operator review; re-run "
          "once the cause is addressed."
    )
    dec = Decision(decision_id=f"{claim_id}-err", claim_id=claim_id, verdict="engine_error",
                   kill_reason=None, rationale=rationale[:600],
                   metrics={"stage": "P2 extraction", "p2_mode": mode,
                           "n_chars": getattr(source, "n_chars", 0)})
    rec = {"claim_id": claim_id,
           "source_id": source_id,
           "stages": {"P2": p2_prov,
                      "P8": {"verdict": "engine_error", "stage": "P2 extraction"}}}
    run_log["claims"].append(rec)
    logged_at = _now()
    dec.revisit_at = default_revisit_at(logged_at)
    meta = stamp_epoch({"source_id": source_id,
                        "run_id": (run_log.get("idempotency") or {}).get("run_id", ""),
                        "logged_at": logged_at})
    decisions._append_scientific_jsonl(config.DECISIONS_LOG, asdict(dec) | meta)
    _emit_trace({"claim_id": claim_id, "source_id": source_id}, dec, rec, run_log)
    _append_operational_jsonl(config.REVIEW_QUEUE,
                  {"type": "engine_error", "queued_at": _now(), "status": "pending",
                   "proposal_id": f"{claim_id}-err", "name": source_id,
                   "claim_id": claim_id, "claim_statement": "(P2 extraction produced no claims)",
                   "rationale": dec.rationale, **asdict(dec)})
    print(f"[penrose] engine error (P2 extraction) for {source_id}: zero claims extracted "
          f"(p2_mode={mode}); see decisions.jsonl / review_queue.jsonl ({claim_id}-err)",
          file=sys.stderr)
    return dec


def _known_classes(limit: int = 20, registry: ModuleRegistry | None = None) -> dict:
    """{primary strategy class: short description} for registered modules — passed to P2
    so the LLM reuses an existing class when a claim fits (controlled-vocabulary routing).

    EXCLUDES auto-generated modules (they're paper-specific and proliferate; left in, the
    prompt grows unboundedly and exhausts glm's thinking budget -> empty extractions) and
    caps the count so the P2 prompt stays small. Auto modules are still registered for
    exact-match routing in P6 — they just aren't advertised as reusable vocabulary."""
    return (registry or ModuleRegistry(modules=REGISTRY)).known_classes(limit)


def _run_legacy_module(module, bundle, claim, cost_frac):
    """Backward-compat: original macro_vol_btc signature was run(bundle, channel, cost).
    Infer the channel from the claim TEXT (not just the id) so routed LLM claims pick
    the right channel."""
    text = " ".join([getattr(claim, "claim_id", ""), getattr(claim, "statement", ""),
                     getattr(claim, "mechanism", "")]).lower()
    # C-008: a bare "rate" substring misroutes "unemployment rate" / "exchange rate" /
    # "volatility rate" to the fed channel. Require a monetary-policy qualifier instead, so only
    # an actual policy-rate claim routes to "fed".
    _fed_terms = ("fed", "monetary", "kxfed", "fed funds", "interest rate",
                  "policy rate", "rate hike", "rate cut", "fomc")
    channel = "fed" if any(k in text for k in _fed_terms) else "recession"
    return module.run(bundle, channel, cost_frac)


def _fidelity_unknown(error: Exception) -> dict:
    return {
        "faithful": False,
        "verified": False,
        "checked": False,
        "confidence": 0.0,
        "divergences": [],
        "independent_verifier": False,
        "error": f"{type(error).__name__}: {error}"[:240],
        "note": f"fidelity check unavailable: {type(error).__name__}: {error}"[:240],
    }


def _assess_fidelity_safe(claim, module_code: str, spec: dict | None = None) -> dict:
    try:
        fid = fidelity.assess(claim, module_code, spec=spec)
    except Exception as e:  # noqa: BLE001 — fidelity must not abort a source run
        return _fidelity_unknown(e)
    if not isinstance(fid, dict):
        return _fidelity_unknown(TypeError("fidelity assessor returned non-dict"))
    if "checked" not in fid:
        fid = dict(fid)
        note = str(fid.get("note", "") or "").lower()
        fid["checked"] = not (
            "not checked" in note
            or "inconclusive" in note
            or "errored" in note
            or "unavailable" in note
        )
    if "independent_verifier" not in fid:
        fid = dict(fid)
        fid["independent_verifier"] = False
    return fid


def _spec_fidelity_payload(spec: dict) -> str:
    return json.dumps({
        "module_spec_only": True,
        "strategy_class": spec.get("strategy_class"),
        "claim_type": spec.get("claim_type"),
        "claim_translation": spec.get("claim_translation"),
        "inputs": spec.get("inputs"),
        "signal_logic": spec.get("signal_logic"),
        "statistic_logic": spec.get("statistic_logic"),
        "kill_criterion": spec.get("kill_criterion"),
        "unknowns": spec.get("unknowns"),
    }, sort_keys=True, default=str)


def _assess_spec_fidelity_safe(claim, spec: dict) -> dict:
    try:
        fid = fidelity.assess(claim, _spec_fidelity_payload(spec), spec=spec)
    except Exception as e:  # noqa: BLE001 — pre-check must fail open into the normal path
        return _fidelity_unknown(e)
    if not isinstance(fid, dict):
        return _fidelity_unknown(TypeError("fidelity assessor returned non-dict"))
    if "checked" not in fid:
        fid = dict(fid)
        note = str(fid.get("note", "") or "").lower()
        fid["checked"] = not (
            "not checked" in note
            or "inconclusive" in note
            or "errored" in note
            or "unavailable" in note
        )
    if "independent_verifier" not in fid:
        fid = dict(fid)
        fid["independent_verifier"] = False
    return fid


def _fidelity_confidently_unfaithful(fid: dict) -> bool:
    return (
        isinstance(fid, dict)
        and fid.get("checked", True) is not False
        and fid.get("faithful") is False
        and float(fid.get("confidence", 0) or 0) >= config.FIDELITY_KILL_CONFIDENCE
    )


def _persist_fidelity_rejection(claim, spec: dict | None, fid: dict) -> None:
    try:
        claim_type = _authoritative_claim_type(claim, spec)
        strategy_class = (
            (spec or {}).get("strategy_class")
            or getattr(claim, "applicable_strategy_class", "")
            or "unspecified"
        )
        divergences = list(fid.get("divergences") or [])
        if not divergences and fid.get("note"):
            divergences = [fid.get("note")]
        fidelity_memory.append_rejection(
            strategy_class=strategy_class,
            claim_type=claim_type,
            divergences=divergences,
            note=str(fid.get("note", "")),
        )
    except Exception:  # noqa: BLE001
        pass


def _claim_budget_exceeded(started_at: float) -> bool:
    budget = float(getattr(config, "CLAIM_TIME_BUDGET_SECONDS", 0) or 0)
    return budget > 0 and (_monotonic() - started_at) > budget


def _set_pipeline_status(status: str) -> None:
    """Update only the pipeline_status (+ updated_at) in live.json, preserving the
    rest. Lets the dashboard dot show running(green)/action_required(amber)/idle."""
    try:
        cur = json.loads(config.LIVE_JSON.read_text()) if config.LIVE_JSON.exists() else {}
    except Exception:  # noqa: BLE001
        cur = {}
    cur["pipeline_status"] = status
    cur["updated_at"] = _now()
    config.LIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.LIVE_JSON.write_text(json.dumps(cur, indent=2, default=str))


# Ordered macro-stages for the dashboard activity bar (the per-claim loop = "evaluate").
_STAGE_ORDER = ["ingest", "relevance", "extract", "evaluate", "finalize"]
_STAGE_LABEL = {
    "ingest": "P1 · ingesting & sanitizing",
    "relevance": "relevance gate",
    "extract": "P2 · extracting claims",
    "evaluate": "P3–P8 · evaluating claims",
    "finalize": "P8/P9 · principle + report",
}


def _progress(stage: str | None, detail: str = "", *, paper: str = "",
              claim_i: int | None = None, claim_n: int | None = None) -> None:
    """Write live per-stage progress for the dashboard activity panel. stage=None -> idle/done.
    Best-effort: never let progress I/O break a run."""
    try:
        with _PROGRESS_LOCK:
            if stage is None:
                payload = {"running": False, "updated_at": _now()}
            else:
                payload = {
                    "running": True,
                    "paper": paper,
                    "stage": stage,
                    "stage_no": (_STAGE_ORDER.index(stage) + 1) if stage in _STAGE_ORDER else 0,
                    "stage_total": len(_STAGE_ORDER),
                    "stage_label": _STAGE_LABEL.get(stage, stage),
                    "detail": detail,
                    "claim_i": claim_i,
                    "claim_n": claim_n,
                    "updated_at": _now(),
                }
            config.PROGRESS_JSON.parent.mkdir(parents=True, exist_ok=True)
            config.PROGRESS_JSON.write_text(json.dumps(payload, indent=2, default=str))
    except Exception:  # noqa: BLE001
        pass


def _pending_count() -> int:
    try:
        from .. import views
        return views.active_review_count()
    except Exception:  # noqa: BLE001
        pass
    return 0


def _finish_offdomain(source, source_id, rel, run_log) -> dict:
    """Short-circuit for a paper the relevance gate flagged off-domain: no P2+, no LLM spend.
    Write a minimal report + live.json so the dashboard explains the skip, mark the run, return."""
    reason = rel.get("reason", "no testable claim against penrose data domains")
    report = (f"**{source.title}**\n\nsource_id: {source_id}\n\n"
              f"Skipped before claim extraction — the relevance gate found no claim testable "
              f"against penrose's data domains.\n\nReason: {reason}\n")
    (config.REPORTS).mkdir(parents=True, exist_ok=True)
    report_path = config.REPORTS / f"{source_id}.md"
    report_path.write_text(report)
    run_log["report"] = str(report_path)
    run_log["off_domain"] = True
    live = {
        "pipeline_status": "action_required" if (_pending_count() or _open_data_requests()) else "idle",
        "updated_at": _now(),
        "source_id": source_id,
        "source_title": f"{source_id} — {source.title}",
        "source_archive": run_log.get("source_archive"),
        "notice": f"Off-domain paper — skipped before extraction. {reason}",
        "data_provenance": {},
        "synthetic_warning": False,
        "p2_mode": "skipped-off-domain",
        "stats": {"sources": 1, "claims": 0, "kills": 0, "watch": 0, "supported": 0,
                  "pending_module": 0, "needs_data": 0, "needs_implementer": 0,
                  "proxy_provisional": 0,
                  "principles": 0,
                  "modules": len(REGISTRY), "specs_pending": 0},
        "data_requests": _open_data_requests(),
        "decisions": [],
    }
    config.LIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.LIVE_JSON.write_text(json.dumps(live, indent=2, default=str))
    return run_log


def _write_live(source_title, source_id, decisions, provenance, principle,
                synthetic, specs_generated, p2_mode, use_llm,
                source_archive=None) -> None:
    # synthetic warning fires only if a backtest actually CONSUMED synthetic data —
    # not just because the generic data bundle contains a synthetic series. A paper
    # whose claims were all killed/deferred before P7 never touched it.
    backtested_any = any(((getattr(d, "metrics", {}) or {}).get("dsr") is not None
                          or (getattr(d, "metrics", {}) or {}).get("oos_sharpe") is not None)
                         for d in decisions)
    synthetic_used = bool(synthetic and backtested_any)
    live = {
        "pipeline_status": "action_required" if (_pending_count() or _open_data_requests()) else "idle",
        "updated_at": _now(),
        "source_id": source_id,
        "status_badge": "RESEARCH ENGINE — NO LIVE TRADING",
        "source_title": f"{source_id} — {source_title}",
        "source_archive": source_archive,
        "data_provenance": provenance,
        "synthetic_warning": synthetic_used,
        "p2_mode": p2_mode,
        "llm_active": bool(use_llm),
        "stats": {
            "sources": 1,
            "claims": sum(getattr(d, "verdict", "") != "duplicate" for d in decisions),
            "kills": sum(getattr(d, "verdict", "") == "kill" for d in decisions),
            "watch": sum(getattr(d, "verdict", "") == "watch" for d in decisions),
            "supported": sum(getattr(d, "verdict", "") == "research-supported" for d in decisions),
            "pending_module": sum(getattr(d, "verdict", "") == "pending_module" for d in decisions),
            "needs_data": sum(getattr(d, "verdict", "") == "needs_data" for d in decisions),
            "needs_implementer": sum(
                getattr(d, "verdict", "") == "needs_implementer" for d in decisions
            ),
            "proxy_provisional": sum(
                getattr(d, "verdict", "") == "proxy_provisional" for d in decisions
            ),
            "engine_errors": sum(getattr(d, "verdict", "") == "engine_error" for d in decisions),
            "principles": 1 if principle else 0,
            "modules": len(REGISTRY),
            "specs_pending": specs_generated if isinstance(specs_generated, int) else len(specs_generated),
        },
        "data_requests": _open_data_requests(),
        "decisions": [
            {"claim_id": getattr(d, "claim_id", ""), "verdict": getattr(d, "verdict", ""),
             "kill_reason": getattr(d, "kill_reason", None),
             "rationale": getattr(d, "rationale", ""),
             "metrics": getattr(d, "metrics", {})}
            for d in decisions
        ],
    }
    duplicate_count = sum(getattr(d, "verdict", "") == "duplicate" for d in decisions)
    if duplicate_count:
        live["stats"]["duplicates"] = duplicate_count
    config.LIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.LIVE_JSON.write_text(json.dumps(live, indent=2, default=str))


def _run_and_report(paper: Path, use_llm: bool, *, force: bool = False,
                    max_claims: int | None = None,
                    max_claim_workers: int | str | None = None) -> None:
    try:
        out = run_source(
            paper, use_llm=use_llm, force=force, max_claims=max_claims,
            max_claim_workers=max_claim_workers)
    except BaseException:  # noqa: BLE001 — incl. KeyboardInterrupt/SystemExit (B-015): never leave 'running'
        _set_pipeline_status("error")
        _progress(None)
        raise
    summary = {
        "run_at": out["run_at"], "source_id": out.get("source_id"),
        "claims_extracted": len(out.get("claims", [])),
        "specs_generated": out.get("specs_generated", 0),
        "report": out.get("report"),
        "p2_mode": out.get("p2", {}).get("mode"),
    }
    informs = [
        row.get("inform") for row in out.get("decisions", [])
        if row.get("verdict") == "duplicate" and row.get("inform")
    ]
    if informs:
        summary["informs"] = informs
    if any(row.get("verdict") == "needs_data" for row in (out.get("decisions") or [])):
        summary["data_help"] = config.data_unavailable_help()
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="penrose-run")
    ap.add_argument("--paper", help="path to PDF; default = next UNPROCESSED inbox/ paper")
    ap.add_argument("--all", action="store_true",
                    help="process EVERY unprocessed inbox paper this invocation")
    ap.add_argument("--no-llm", action="store_true",
                    help="force fallback (claims.py / stub P3) even if API key is set")
    ap.add_argument("--force", action="store_true",
                    help="re-run even if this source was already processed; prior rows are superseded")
    ap.add_argument("--max-claims", type=int,
                    help=("process at most N extracted claims from this source; setting "
                          "PENROSE_CLAIM_TIME_BUDGET_SECONDS makes budget skips wall-clock-dependent"))
    ap.add_argument("--workers",
                    help=("per-claim worker threads; default PENROSE_MAX_CLAIM_WORKERS or 1, "
                          f"accepts an int or auto; ints clamped to {MAX_CLAIM_WORKERS}"))
    args = ap.parse_args()
    use_llm = (not args.no_llm)

    if args.paper:
        _run_and_report(Path(args.paper) if Path(args.paper).exists()
                        else _find_paper(args.paper), use_llm, force=args.force,
                        max_claims=args.max_claims, max_claim_workers=args.workers)
        return

    if args.all:
        done = _processed_set()
        pending = [p for p in _inbox_pdfs() if p.name not in done]
        if not pending:
            print(json.dumps({"status": "all_processed", "inbox": len(_inbox_pdfs())}))
            return
        for i, paper in enumerate(pending, 1):
            print(f"[penrose] ({i}/{len(pending)}) {paper.name}", file=sys.stderr)
            try:
                _run_and_report(
                    paper, use_llm, force=args.force, max_claims=args.max_claims,
                    max_claim_workers=args.workers)
            except FutureCancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — one bad paper must not stop the batch
                # Record the failure VISIBLY (not silent data loss, A-025), then keep
                # this invocation moving to the next paper.
                failure = engine_invariant_failure(e, boundary="pipeline.batch")
                correlation_id = failure.audit_detail["correlation_id"]
                logging.getLogger("penrose.audit").error(
                    "batch engine error paper=%s correlation_id=%s",
                    paper.name,
                    correlation_id,
                    exc_info=(type(e), e, e.__traceback__),
                )
                _append_operational_jsonl(config.FAILED_PAPERS,
                              {"paper": paper.name, "error": failure.operator_message,
                               "routing_state": "engine_error",
                               "correlation_id": correlation_id, "at": _now()})
                print(json.dumps({
                    "paper": paper.name,
                    "error": failure.operator_message,
                    "routing_state": "engine_error",
                    "correlation_id": correlation_id,
                }), file=sys.stderr)
        return

    paper = _find_paper(None)
    if paper is None:
        print(json.dumps({"status": "all_processed",
                          "inbox": len(_inbox_pdfs()),
                          "note": "every inbox paper already run; `make reset` to reprocess"}))
        return
    _run_and_report(
        paper, use_llm, force=args.force, max_claims=args.max_claims,
        max_claim_workers=args.workers)


if __name__ == "__main__":
    main()
