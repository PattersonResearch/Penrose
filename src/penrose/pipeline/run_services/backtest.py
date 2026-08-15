"""P7 module execution and backtest dispatch with no verdict authority."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ... import config
from ...commons import sha256_json
from .. import convergence
from ..execution_cost import ResolvedCost, _claim_execution, _norm
from ..run_data_requests import _structured_proxy_requirements


SPEC_RECONCILIATION_SCHEMA_VERSION = 1
_EXECUTION_CONTEXT_FIELDS = ("venue", "instrument", "order_mode")
SPEC_RECONCILIATION_PROMPT_VERSION = "p7-ohlcv-sibling-reconciliation-v1"
SPEC_RECONCILIATION_PROMPT = (
    "Reconcile the listed undeclared OHLC/volume sibling reads against the frozen "
    "claim. For each read, if the field is genuinely required by the claim's signal "
    "or execution, add a SEPARATE logical input slot and a SEPARATE field binding. "
    "Otherwise reconstruct without that read. Do not declare a series merely because "
    "the previous module read it. Do not change the claim, claim type, estimand, family, "
    "search grid, execution contract, or gates."
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class BacktestControl(Enum):
    READY_FOR_VERDICT = "ready_for_verdict"
    TERMINAL = "terminal"
    RETRY_RECONSTRUCTION = "retry_reconstruction"


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _frozen_execution_context(claim: Any, spec: dict | None) -> dict | None:
    """Project the frozen execution declaration onto P7's trusted context."""

    execution = _claim_execution(claim)
    if not execution and isinstance(spec, Mapping):
        execution = _claim_execution(spec)
        if not execution:
            execution_contract = spec.get("execution_contract")
            execution = (
                execution_contract
                if isinstance(execution_contract, Mapping)
                else {}
            )
    context = {
        key: execution[key]
        for key in _EXECUTION_CONTEXT_FIELDS
        if key in execution and execution[key] is not None
    }
    return context or None


def _execution_context_disagrees(
    declared: dict | None,
    module_context: Any,
) -> bool:
    """Compare only execution-typing fields echoed by both trusted and module views."""

    if not declared or not isinstance(module_context, Mapping):
        return False
    shared = (
        set(declared)
        & set(module_context)
        & set(_EXECUTION_CONTEXT_FIELDS)
    )
    return any(
        _norm(declared[key]) != _norm(module_context[key])
        for key in shared
    )


def _retry_id_inputs(
    *,
    schema_version: int,
    ordinal: int,
    claim_sha256: str,
    parent_spec_sha256: str,
    parent_module_sha256: str,
    catalog_snapshot_sha256: str,
    evidence_sha256: str,
    feedback_sha256: str,
) -> dict:
    return {
        "schema_version": schema_version,
        "ordinal": ordinal,
        "claim_sha256": claim_sha256,
        "parent_spec_sha256": parent_spec_sha256,
        "parent_module_sha256": parent_module_sha256,
        "catalog_snapshot_sha256": catalog_snapshot_sha256,
        "evidence_sha256": evidence_sha256,
        "feedback_sha256": feedback_sha256,
        "reconciliation_prompt_version": SPEC_RECONCILIATION_PROMPT_VERSION,
    }


@dataclass(frozen=True)
class SpecReconciliationRequest:
    """Frozen, machine-derived P7 request for one reconstruction retry."""

    schema_version: int
    claim_sha256: str
    parent_spec_sha256: str
    parent_module_sha256: str
    catalog_snapshot_sha256: str
    evidence: dict
    evidence_sha256: str
    feedback_text: str
    feedback_sha256: str
    retry_id: str
    ordinal: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != SPEC_RECONCILIATION_SCHEMA_VERSION:
            raise ValueError("unsupported spec reconciliation schema version")
        if self.ordinal != 1:
            raise ValueError("spec reconciliation ordinal must be exactly one")
        digests = (
            self.claim_sha256,
            self.parent_spec_sha256,
            self.parent_module_sha256,
            self.catalog_snapshot_sha256,
            self.evidence_sha256,
            self.feedback_sha256,
            self.retry_id,
        )
        if any(
            not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None
            for value in digests
        ):
            raise ValueError("spec reconciliation hashes must be SHA-256 digests")
        if not isinstance(self.evidence, dict):
            raise ValueError("spec reconciliation evidence must be a mapping")
        if sha256_json(self.evidence) != self.evidence_sha256:
            raise ValueError("spec reconciliation evidence hash does not match")
        if self.feedback_text != SPEC_RECONCILIATION_PROMPT:
            raise ValueError("spec reconciliation feedback must use the frozen prompt")
        if _text_sha256(self.feedback_text) != self.feedback_sha256:
            raise ValueError("spec reconciliation feedback hash does not match")
        expected_retry_id = sha256_json(_retry_id_inputs(
            schema_version=self.schema_version,
            ordinal=self.ordinal,
            claim_sha256=self.claim_sha256,
            parent_spec_sha256=self.parent_spec_sha256,
            parent_module_sha256=self.parent_module_sha256,
            catalog_snapshot_sha256=self.catalog_snapshot_sha256,
            evidence_sha256=self.evidence_sha256,
            feedback_sha256=self.feedback_sha256,
        ))
        if self.retry_id != expected_retry_id:
            raise ValueError("spec reconciliation retry id is not deterministic")


@dataclass(frozen=True)
class BacktestResult:
    """Typed replacement for the legacy P7 ``continue`` branches."""

    control: BacktestControl
    decision: Any | None = None
    module_result: dict | None = None
    backtest: dict | None = None
    family: str | None = None
    structured_family: dict | None = None
    is_auto: bool = False
    provenance: dict | None = None
    synthetic: bool = False
    reproduction_capture: dict | None = None
    consumed_series: tuple[str, ...] = ()
    series_accesses: tuple[dict[str, str], ...] = ()
    trusted_parent_accesses: tuple[dict[str, str], ...] = ()
    declared_series: tuple[str, ...] | None = None
    consumed_series_hashes: dict[str, str] | None = None
    reproducibility_unavailable_reason: str | None = None
    trial_stats: dict | None = None
    reconciliation_request: SpecReconciliationRequest | None = None
    resolved_cost: ResolvedCost | None = None

    def __post_init__(self) -> None:
        if self.control is BacktestControl.READY_FOR_VERDICT:
            if (
                self.decision is not None
                or self.module_result is None
                or self.backtest is None
                or self.family is None
                or self.structured_family is None
                or not isinstance(self.resolved_cost, ResolvedCost)
            ):
                raise ValueError(
                    "ready backtest requires module result, backtest, families, "
                    "and resolved cost"
                )
        elif self.control is BacktestControl.RETRY_RECONSTRUCTION:
            if (
                self.decision is not None
                or self.module_result is not None
                or self.backtest is not None
                or self.family is not None
                or self.structured_family is not None
                or self.trial_stats is not None
                or not isinstance(
                    self.reconciliation_request, SpecReconciliationRequest
                )
            ):
                raise ValueError(
                    "reconstruction retry requires exactly one request and no "
                    "decision, backtest, module result, families, or trial statistics"
                )
        elif self.decision is None:
            raise ValueError("terminal backtest requires a decision")
        if (
            self.control is not BacktestControl.RETRY_RECONSTRUCTION
            and self.reconciliation_request is not None
        ):
            raise ValueError("only a reconstruction retry may carry a request")


@dataclass(frozen=True)
class BacktestDeps:
    """Call-time execution dependencies retained by the ``run_source`` facade."""

    run_module_once: Callable[..., Any]
    is_data_unavailable_reason: Callable[[Any], bool]
    auto_fetch_and_retry: Callable[..., dict]
    needs_review: Callable[..., Any]
    needs_data: Callable[..., Any]
    needs_implementer: Callable[..., Any]
    engine_error: Callable[..., Any]
    variable_coverage_check: Callable[[str, dict | None], dict]
    family: Callable[..., str]
    structured_family: Callable[..., dict]
    regime_schemes: Callable[[Any], dict]
    run_backtest: Callable[..., dict]
    generation_source: Callable[..., str]
    preregistered_single_cohort: Callable[..., bool]
    declared_grid_size: Callable[[dict | None], int]
    authoritative_claim_type: Callable[..., str]
    claim_budget_exceeded: Callable[[float], bool]
    skip: Callable[..., Any]
    timestamp: Callable[[Any], Any]
    admit_bundle_series: Callable[[Any], dict] = lambda bundle: {}
    catalog_snapshot: Callable[[], dict] | None = None


class BacktestService:
    """Execute one reconstructed module and prepare its P7 result for P8."""

    def __init__(self, deps: BacktestDeps):
        self._deps = deps

    def execute(
        self,
        *,
        claim: Any,
        source: Any,
        module: Any,
        spec: dict | None,
        bundle: Any,
        record: dict,
        run_log: dict,
        cost_frac: float,
        claim_started: float,
        provenance: dict,
        synthetic: bool,
        auto_fetch_attempted: set[str],
        retry_allowed: bool = False,
        reconciliation_attempted: bool = False,
    ) -> BacktestResult:
        deps = self._deps
        # Venue-aware execution cost: if (and ONLY if) the claim declares an execution contract,
        # resolve its all-in cost and use it for BOTH the module net (run_module_once below) and
        # the backtest/gate (run_backtest later) -- one value, threaded consistently (Sol's
        # requirement; changing only the gate would desync the net series from the cost check).
        # Undeclared claims keep the run-level cost_frac verbatim -> byte-identical to today.
        from ..execution_cost import _claim_execution

        if _claim_execution(claim):
            resolved = ResolvedCost.from_claim(claim)
            record.setdefault("stages", {})[
                "execution_cost"
            ] = resolved.provenance
        else:
            # Preserve the injectable legacy run cost exactly for undeclared
            # claims while still threading one typed object from this point on.
            resolved = ResolvedCost(
                cost_frac=float(cost_frac),
                provenance={},
                schedule_version=str(
                    config.EXECUTION_COST_SCHEDULE.get("version") or ""
                ),
            )
        module_path = Path(getattr(module, "__file__", "") or "")
        capture: dict = {}
        if module_path.is_file():
            try:
                capture = deps.admit_bundle_series(bundle)
            except (OSError, TypeError, ValueError) as exc:
                return self._terminal(
                    deps.engine_error(claim, "data admission", exc, record, run_log),
                    provenance,
                    synthetic,
                    bool(getattr(module, "__auto_generated__", False)),
                )
        bundle.reset_access()
        is_auto = bool(getattr(module, "__auto_generated__", False))
        mres = deps.run_module_once(
            module, bundle, claim, resolved.cost_frac, is_auto
        )

        if not isinstance(mres, dict) or not mres.get("ok"):
            mres = (
                mres
                if isinstance(mres, dict)
                else {"ok": False, "reason": "module returned non-dict"}
            )
            if mres.get("needs_implementer"):
                return self._terminal(
                    deps.needs_implementer(
                        claim,
                        mres.get("reason") or "module implementation violated its output contract",
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
            if mres.get("needs_review"):
                return self._terminal(
                    deps.needs_review(
                        claim,
                        mres.get("reason") or "module requested review",
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
            if not deps.is_data_unavailable_reason(mres.get("reason")):
                return self._terminal(
                    deps.engine_error(
                        claim,
                        "module run",
                        RuntimeError(
                            str(mres.get("reason") or "module returned not-ok")
                        ),
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )

            retry = deps.auto_fetch_and_retry(
                module,
                bundle,
                claim,
                cost_frac,
                is_auto,
                mres,
                auto_fetch_attempted,
            )
            if retry.get("attempted"):
                record["stages"]["P7_auto_fetch"] = {
                    "attempted": retry.get("attempted", []),
                    "added": retry.get("added", []),
                    "status": retry.get("status", "miss"),
                }
            if retry.get("retried"):
                provenance = bundle.provenance_summary()
                synthetic = bundle.any_synthetic()
                mres = retry.get("mres")
                if isinstance(mres, dict) and mres.get("ok"):
                    pass
                elif isinstance(mres, dict) and mres.get("needs_implementer"):
                    return self._terminal(
                        deps.needs_implementer(
                            claim,
                            retry.get("reason")
                            or mres.get("reason")
                            or "module implementation violated its output contract",
                            record,
                            run_log,
                        ),
                        provenance,
                        synthetic,
                        is_auto,
                        mres=mres,
                    )
                elif not isinstance(mres, dict) or not deps.is_data_unavailable_reason(
                    mres.get("reason")
                ):
                    return self._terminal(
                        deps.engine_error(
                            claim,
                            "module run",
                            RuntimeError(
                                str(
                                    retry.get("reason")
                                    or "module retry returned not-ok"
                                )
                            ),
                            record,
                            run_log,
                        ),
                        provenance,
                        synthetic,
                        is_auto,
                        mres=mres if isinstance(mres, dict) else None,
                    )
                else:
                    return self._terminal(
                        deps.needs_data(
                            claim,
                            retry.get("reason", mres.get("reason")),
                            record,
                            run_log,
                            auto_fetch_attempted=retry.get("attempted"),
                        ),
                        provenance,
                        synthetic,
                        is_auto,
                        mres=mres,
                    )
            else:
                return self._terminal(
                    deps.needs_data(
                        claim,
                        mres.get("reason"),
                        record,
                        run_log,
                        auto_fetch_attempted=retry.get("attempted"),
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )

        if not isinstance(mres, dict) or not mres.get("ok"):
            return self._terminal(
                deps.needs_data(claim, mres.get("reason"), record, run_log),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
            )

        observed_accesses = tuple(
            dict(row) for row in (mres.get("_series_accesses") or [])
            if isinstance(row, dict)
        )
        observed_series = tuple(sorted({
            str(row.get("resolved_key") or "") for row in observed_accesses
            if str(row.get("resolved_key") or "")
        }))
        declared_series = self._declared_series(spec, bundle)
        if declared_series is not None:
            from .. import sibling_scope

            undeclared = sibling_scope.undeclared_resolved_reads(
                observed_series, declared_series
            )
        else:
            undeclared = []
        if undeclared:
            reconciliation_request = None
            if deps.catalog_snapshot is not None:
                try:
                    catalog_snapshot = deps.catalog_snapshot()
                    classification = sibling_scope.classify_undeclared_reads(
                        undeclared,
                        declared_series,
                        catalog_snapshot,
                    )
                    if (
                        retry_allowed
                        and isinstance(classification, dict)
                        and classification.get("eligible") is True
                    ):
                        reconciliation_request = self._reconciliation_request(
                            claim=claim,
                            module=module,
                            spec=spec,
                            catalog_snapshot=catalog_snapshot,
                            observed_series=observed_series,
                            declared_series=declared_series,
                            undeclared=undeclared,
                            classification=classification,
                        )
                except Exception:  # noqa: BLE001 - classifier boundary must fail closed to today's needs_review
                    reconciliation_request = None
            if reconciliation_request is not None:
                return BacktestResult(
                    BacktestControl.RETRY_RECONSTRUCTION,
                    is_auto=is_auto,
                    provenance=provenance,
                    synthetic=synthetic,
                    reconciliation_request=reconciliation_request,
                )
            if reconciliation_attempted:
                sidecar = (
                    record.get("stages", {}).get("P7_spec_reconciliation")
                    if isinstance(record.get("stages"), dict)
                    else None
                )
                if isinstance(sidecar, dict):
                    sidecar["outcome"] = "retry_access_failed"
                    sidecar["refusal_reason"] = (
                        "sandbox observed undeclared series reads after P7 "
                        "reconciliation retry: " + ", ".join(undeclared)
                    )
            return self._terminal(
                deps.needs_review(
                    claim,
                    (
                        "sandbox observed undeclared series reads after P7 reconciliation retry: "
                        if reconciliation_attempted
                        else "sandbox observed undeclared series reads: "
                    )
                    + ", ".join(undeclared),
                    record,
                    run_log,
                    metrics={
                        "observed_series": list(observed_series),
                        "declared_series": sorted(declared_series),
                    },
                ),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
            )
        access_summary = {
            "runner_observed": [dict(row) for row in observed_accesses],
            "declared_resolved": (
                sorted(declared_series) if declared_series is not None else None
            ),
            "honesty_subset": (
                set(observed_series).issubset(declared_series)
                if declared_series is not None else None
            ),
        }
        record["stages"]["P7_series_access"] = access_summary
        if reconciliation_attempted:
            sidecar = record["stages"].get("P7_spec_reconciliation")
            if isinstance(sidecar, dict):
                sidecar["outcome"] = "passed"
                sidecar["retry_p7_access"] = {
                    "runner_observed": [
                        dict(row) for row in access_summary["runner_observed"]
                    ],
                    "declared_resolved": (
                        list(access_summary["declared_resolved"])
                        if isinstance(access_summary["declared_resolved"], list)
                        else None
                    ),
                    "honesty_subset": access_summary["honesty_subset"],
                }
                sidecar.pop("refusal_reason", None)

        # Measure and seal the proxy gap after the module has loaded its inputs
        # but before any P7 statistic sees net returns. Coverage routing and the
        # later relabel decision are both fixed here, without statistic access.
        convergence_gap = convergence.proxy_convergence_gap(
            spec, bundle, observed_accesses
        )
        if convergence_gap is not None:
            record["stages"]["P6_convergence"] = {
                "convergence_gap": convergence_gap,
            }
            floor_failures = convergence.proxy_coverage_floor_failures(
                spec,
                convergence_gap,
                getattr(claim, "sample_period", None),
            )
            if floor_failures:
                structured_requests = _structured_proxy_requirements(spec)
                if structured_requests:
                    record["data_binding_requests"] = structured_requests
                record["stages"]["P6_convergence"].update({
                    "coverage_floor_passed": False,
                    "coverage_floor_failed_roles": list(floor_failures),
                })
                missing = [item["request_key"] for item in structured_requests]
                reason = "data_unavailable: " + ", ".join(missing)
                return self._terminal(
                    deps.needs_data(claim, reason, record, run_log),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
            record["stages"]["P6_convergence"].update({
                "coverage_floor_passed": True,
                "proxy_provisional_required": True,
            })

        try:
            module_code = Path(getattr(module, "__file__", "") or "").read_text()
        except Exception:  # noqa: BLE001 - preserve coverage fallback
            module_code = ""
        coverage = deps.variable_coverage_check(module_code, spec)
        if coverage.get("needs_review"):
            record["stages"]["P6_variable_coverage"] = coverage
            return self._terminal(
                deps.needs_review(
                    claim,
                    coverage.get("reason"),
                    record,
                    run_log,
                    metrics={"variable_coverage": coverage},
                ),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
            )

        from ..execution_typing import spec_declares_typing

        execution_typing_opted_in = spec_declares_typing(spec)
        if (
            isinstance(spec, Mapping)
            and "execution_typing" in spec
            and not execution_typing_opted_in
        ):
            return self._terminal(
                deps.needs_review(
                    claim,
                    (
                        "execution typing: execution_typing must be exactly 1 "
                        f"to opt in, got {spec.get('execution_typing')!r}"
                    ),
                    record,
                    run_log,
                ),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
            )
        required_module_keys = (
            ("net", "bars_per_year")
            if execution_typing_opted_in
            else ("net", "positions", "bars_per_year")
        )
        missing = [key for key in required_module_keys if key not in mres]
        if missing:
            if execution_typing_opted_in:
                return self._terminal(
                    deps.needs_review(
                        claim,
                        (
                            "execution typing: module result missing required keys "
                            f"{missing}"
                        ),
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
            return self._terminal(
                deps.needs_data(
                    claim,
                    f"data_unavailable: module result missing keys {missing}",
                    record,
                    run_log,
                ),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
            )

        from ..execution_typing import resolve_typed_authority

        try:
            typing_resolution = resolve_typed_authority(
                spec, mres, bundle, resolved
            )
        except Exception as exc:  # noqa: BLE001 - typed authority/audit boundary
            if execution_typing_opted_in:
                return self._terminal(
                    deps.needs_review(
                        claim,
                        "execution typing: engine net derivation failed",
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
            execution_typing_audit = {
                "authority": "module",
                "engine_net_available": False,
                "reason": "audit_derivation_error",
                "error_type": type(exc).__name__,
            }
            typed_derivation = None
            typing_failure = None
        else:
            execution_typing_audit = typing_resolution.audit
            typed_derivation = typing_resolution.derivation
            typing_failure = typing_resolution.failure
        if typing_failure is not None:
            return self._terminal(
                deps.needs_review(
                    claim,
                    f"execution typing: {typing_failure.message}",
                    record,
                    run_log,
                    **(
                        {
                            "metrics": {
                                "execution_typing": execution_typing_audit
                            }
                        }
                        if execution_typing_audit is not None
                        else {}
                    ),
                ),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
            )

        family = deps.family(claim, module, source, spec)
        structured_family = deps.structured_family(claim, source, spec)
        regime_schemes: dict = {}
        for regime_key in ("btc_vol_regime", "btc_trend_regime"):
            regime_series = bundle.series.get(regime_key)
            if (
                regime_series is not None
                and getattr(regime_series, "available", False)
                and getattr(regime_series, "data", None) is not None
            ):
                if hasattr(bundle, "_note_access"):
                    bundle._note_access(regime_key)
                regime_schemes[regime_key] = regime_series.data
        if mres.get("regime_schemes"):
            if not isinstance(mres["regime_schemes"], dict):
                return self._terminal(
                    deps.needs_data(
                        claim,
                        "data_unavailable: module regime_schemes must be a mapping",
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                    family=family,
                    structured_family=structured_family,
                )
            regime_schemes.update(mres["regime_schemes"])
        elif mres.get("prices") is not None:
            try:
                regime_schemes.update(deps.regime_schemes(mres["prices"]))
            except Exception:  # noqa: BLE001 - label construction deliberately fails open
                pass
        p7_regime_schemes = regime_schemes or None

        trial_stats: dict = {}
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
        scored_bars_per_year = mres["bars_per_year"]
        if typed_derivation is not None:
            from ..predictive_regression import _observations_per_year

            scored_bars_per_year = max(
                1.0,
                _observations_per_year(
                    pd.DatetimeIndex(scored_net.index),
                    len(scored_net),
                ),
            )
            try:
                annualization_matches = math.isclose(
                    float(mres["bars_per_year"]),
                    scored_bars_per_year,
                    rel_tol=1e-9,
                    abs_tol=0.0,
                )
            except (TypeError, ValueError, OverflowError):
                annualization_matches = False
            if not annualization_matches:
                return self._terminal(
                    deps.needs_review(
                        claim,
                        (
                            "execution typing: module bars_per_year disagrees "
                            "with engine-derived annualization"
                        ),
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
        frozen_execution_context = None
        if typed_derivation is not None:
            frozen_execution_context = _frozen_execution_context(claim, spec)
            if _execution_context_disagrees(
                frozen_execution_context,
                mres.get("execution_context"),
            ):
                return self._terminal(
                    deps.needs_review(
                        claim,
                        (
                            "execution typing: module execution_context "
                            "disagrees with the declared claim execution context"
                        ),
                        record,
                        run_log,
                    ),
                    provenance,
                    synthetic,
                    is_auto,
                    mres=mres,
                )
        try:
            bt = deps.run_backtest(
                claim.claim_id,
                scored_net,
                scored_positions,
                scored_bars_per_year,
                payoff=scored_payoff,
                position_signed=scored_position_signed,
                cost_frac=resolved.cost_frac,
                wf_frame=(
                    None
                    if typed_derivation is not None
                    else mres.get("wf_frame")
                ),
                family=family,
                generation_source=deps.generation_source(claim, spec, source),
                search_cohort_id=claim.search_cohort_id,
                search_denominator=claim.search_denominator,
                preregistered_single_cohort=deps.preregistered_single_cohort(
                    claim, source
                ),
                declared_grid_size=deps.declared_grid_size(spec),
                regime_schemes=p7_regime_schemes,
                declared_regime=claim.declared_regime,
                trial_stats_capture=trial_stats,
                **(
                    (
                        {"execution_context": frozen_execution_context}
                        if frozen_execution_context is not None
                        else {}
                    )
                    if typed_derivation is not None
                    else (
                        {"execution_context": mres["execution_context"]}
                        if "execution_context" in mres
                        else {}
                    )
                ),
            )
        except Exception as exc:  # noqa: BLE001 - preserve per-claim engine error
            return self._terminal(
                deps.engine_error(claim, "P7 backtest", exc, record, run_log),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
                family=family,
                structured_family=structured_family,
            )

        claim_type = deps.authoritative_claim_type(claim, spec, source)
        bt.setdefault("claim_type", claim_type)
        if execution_typing_audit is not None:
            bt["execution_typing"] = execution_typing_audit
        for metadata_key in (
            "event_market",
            "cost_provenance",
            "capacity_provenance",
            "frozen_portfolio",
        ):
            if metadata_key in mres and (
                metadata_key != "frozen_portfolio" or claim_type == "frozen_portfolio"
            ):
                bt[metadata_key] = mres[metadata_key]
        if claim.source_type == "external_source":
            sample_end = (
                (claim.sample_period or {}).get("end")
                if claim.sample_period
                else None
            )
            data_end = None
            post_years = None
            try:
                data_end_ts = scored_net.dropna().index.max()
                data_end = str(data_end_ts.date())
                if sample_end:
                    post_years = (
                        data_end_ts.tz_localize(None) - deps.timestamp(sample_end)
                    ).days / 365.25
            except Exception:  # noqa: BLE001 - malformed/empty indices remain conservative
                post_years = None
            bt["post_sample"] = {
                "sample_end": sample_end,
                "data_end": data_end,
                "post_years": post_years,
                "declared": claim.sample_period is not None,
            }
        record["stages"]["P7"] = bt

        if deps.claim_budget_exceeded(claim_started):
            return self._terminal(
                deps.skip(
                    claim,
                    "timeout",
                    "skipped: per-claim time budget exceeded before verdict",
                    record,
                    run_log,
                ),
                provenance,
                synthetic,
                is_auto,
                mres=mres,
                bt=bt,
                family=family,
                structured_family=structured_family,
            )

        parent_accesses = tuple(
            dict(row) for row in (
                bundle.access_records()
                if callable(getattr(bundle, "access_records", None)) else []
            )
            if isinstance(row, dict)
        )
        parent_series = tuple(sorted({
            str(row.get("resolved_key") or "") for row in parent_accesses
            if str(row.get("resolved_key") or "")
        }))
        consumed_series = tuple(sorted(set(observed_series) | set(parent_series)))
        consumed_hashes = dict(mres.get("_consumed_series_hashes") or {})
        scored_unavailable = self._scored_reproducibility_unavailable(
            capture=dict(getattr(bundle, "_reproduction_capture", capture) or {}),
            consumed_series=consumed_series,
            observed_series=observed_series,
            consumed_hashes=consumed_hashes,
            sandboxed=bool(
                is_auto
                or mres.get("_sandbox")
                or "_series_accesses" in mres
                or "_consumed_series" in mres
            ),
        )
        # The P7 result is the only reproduction receipt allowed to reach P8.
        # Discard an unavailable marker from an earlier auto-impl validation
        # attempt when this scored run has a complete, hash-matched read set.
        mres["_series_accesses"] = [dict(row) for row in observed_accesses]
        mres["_consumed_series"] = list(observed_series)
        mres["_consumed_series_hashes"] = consumed_hashes
        if scored_unavailable is None:
            mres.pop("_reproducibility_unavailable_reason", None)
        else:
            mres["_reproducibility_unavailable_reason"] = scored_unavailable

        return BacktestResult(
            BacktestControl.READY_FOR_VERDICT,
            module_result=mres,
            backtest=bt,
            family=family,
            structured_family=structured_family,
            is_auto=is_auto,
            provenance=provenance,
            synthetic=synthetic,
            reproduction_capture=dict(getattr(bundle, "_reproduction_capture", capture) or {}),
            consumed_series=consumed_series,
            series_accesses=observed_accesses,
            trusted_parent_accesses=parent_accesses,
            declared_series=(
                tuple(sorted(declared_series)) if declared_series is not None else None
            ),
            consumed_series_hashes=consumed_hashes,
            reproducibility_unavailable_reason=scored_unavailable,
            trial_stats=trial_stats,
            resolved_cost=resolved,
        )

    @staticmethod
    def _scored_reproducibility_unavailable(
        *,
        capture: dict,
        consumed_series: tuple[str, ...],
        observed_series: tuple[str, ...],
        consumed_hashes: dict[str, str],
        sandboxed: bool,
    ) -> str | None:
        """Recompute capture status solely from the final scored P7 receipt."""
        if not consumed_series:
            return "series_access_not_captured"
        for name in consumed_series:
            item = capture.get(name)
            if not isinstance(item, dict):
                return "series_access_not_captured"
            if not (
                item.get("format") == "penrose.series.v1"
                and isinstance(item.get("raw_file_sha256"), str)
                and len(item["raw_file_sha256"]) == 64
                and isinstance(item.get("series_merkle_root"), str)
                and len(item["series_merkle_root"]) == 64
            ):
                return "series_access_not_captured"
        if sandboxed:
            if set(consumed_hashes) != set(observed_series):
                return "series_access_not_captured"
            if any(
                consumed_hashes.get(name)
                != capture.get(name, {}).get("raw_file_sha256")
                for name in observed_series
            ):
                return "series_access_not_captured"
        return None

    @staticmethod
    def _declared_series(spec: dict | None, bundle: Any) -> set[str] | None:
        """Resolve declared bindings without contaminating runtime read tracking."""
        if not isinstance(spec, dict):
            return None
        from ...receipt import spec_input_names

        names = spec_input_names(spec)
        if not names:
            return None
        getter = getattr(bundle, "get", None)
        if not callable(getter):
            available = getattr(bundle, "series", {})
            keys = set(available) if isinstance(available, dict) else set()
            return {str(name) for name in names if str(name) in keys}
        prior_accessed = set(getattr(bundle, "_accessed", None) or set())
        prior_records = set(getattr(bundle, "_access_records", None) or set())
        try:
            object.__setattr__(bundle, "_accessed", set())
            object.__setattr__(bundle, "_access_records", set())
            for name in names:
                getter(name)
            return set(getattr(bundle, "_accessed", None) or set())
        finally:
            object.__setattr__(bundle, "_accessed", prior_accessed)
            object.__setattr__(bundle, "_access_records", prior_records)

    @staticmethod
    def _reconciliation_request(
        *,
        claim: Any,
        module: Any,
        spec: dict | None,
        catalog_snapshot: object,
        observed_series: tuple[str, ...],
        declared_series: set[str],
        undeclared: list[str],
        classification: dict,
    ) -> SpecReconciliationRequest:
        if not isinstance(spec, dict):
            raise ValueError("reconciliation requires a frozen parent spec")
        spec_path = Path(str(spec.get("_path") or ""))
        module_path = Path(str(getattr(module, "__file__", "") or ""))
        if not spec_path.is_file() or not module_path.is_file():
            raise ValueError("reconciliation parent artifacts are unavailable")
        if not isinstance(catalog_snapshot, dict):
            raise ValueError("reconciliation catalog snapshot is unavailable")
        catalog_snapshot_sha256 = str(catalog_snapshot.get("hash") or "").lower()
        if _SHA256_RE.fullmatch(catalog_snapshot_sha256) is None:
            raise ValueError("reconciliation catalog snapshot hash is invalid")
        if sha256_json(catalog_snapshot.get("entries")) != catalog_snapshot_sha256:
            raise ValueError("reconciliation catalog snapshot hash does not match")

        claim_payload = (
            asdict(claim)
            if is_dataclass(claim)
            else dict(vars(claim))
        )
        for name in (
            "resolved_claim_type",
            "strategy_family",
            "preregistered_single_cohort",
        ):
            if hasattr(claim, name):
                claim_payload[name] = getattr(claim, name)
        claim_sha256 = sha256_json(claim_payload)
        parent_spec_sha256 = hashlib.sha256(spec_path.read_bytes()).hexdigest()
        parent_module_sha256 = hashlib.sha256(module_path.read_bytes()).hexdigest()
        evidence = {
            "schema_version": SPEC_RECONCILIATION_SCHEMA_VERSION,
            "trigger": "undeclared_ohlcv_sibling_reads",
            "observed_series": list(observed_series),
            "declared_series": sorted(declared_series),
            "undeclared_series": list(undeclared),
            "classification": classification,
        }
        evidence_sha256 = sha256_json(evidence)
        feedback_sha256 = _text_sha256(SPEC_RECONCILIATION_PROMPT)
        retry_inputs = _retry_id_inputs(
            schema_version=SPEC_RECONCILIATION_SCHEMA_VERSION,
            ordinal=1,
            claim_sha256=claim_sha256,
            parent_spec_sha256=parent_spec_sha256,
            parent_module_sha256=parent_module_sha256,
            catalog_snapshot_sha256=catalog_snapshot_sha256,
            evidence_sha256=evidence_sha256,
            feedback_sha256=feedback_sha256,
        )
        return SpecReconciliationRequest(
            schema_version=SPEC_RECONCILIATION_SCHEMA_VERSION,
            ordinal=1,
            claim_sha256=claim_sha256,
            parent_spec_sha256=parent_spec_sha256,
            parent_module_sha256=parent_module_sha256,
            catalog_snapshot_sha256=catalog_snapshot_sha256,
            evidence=evidence,
            evidence_sha256=evidence_sha256,
            feedback_text=SPEC_RECONCILIATION_PROMPT,
            feedback_sha256=feedback_sha256,
            retry_id=sha256_json(retry_inputs),
        )

    @staticmethod
    def _terminal(
        decision: Any,
        provenance: dict,
        synthetic: bool,
        is_auto: bool,
        *,
        mres: dict | None = None,
        bt: dict | None = None,
        family: str | None = None,
        structured_family: dict | None = None,
    ) -> BacktestResult:
        return BacktestResult(
            BacktestControl.TERMINAL,
            decision=decision,
            module_result=mres,
            backtest=bt,
            family=family,
            structured_family=structured_family,
            is_auto=is_auto,
            provenance=provenance,
            synthetic=synthetic,
        )
