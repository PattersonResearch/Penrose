"""P6 spec-to-module reconstruction with no verdict authority."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from ...failures import EngineInvariantError, redact_operator_detail
from .. import impl_gen
from ..spec_gen import (
    SpecBindingReviewRequired,
    SpecKindReviewRequired,
    SpecModelRejected,
    data_bindings_incomplete_feedback,
    spec_content_sha256,
)
from ..run_data_requests import _structured_request_new_requirements
from .backtest import (
    SPEC_RECONCILIATION_PROMPT,
    SPEC_RECONCILIATION_PROMPT_VERSION,
    SpecReconciliationRequest,
)


def _binding_quality_escalatable(spec: object) -> bool:
    """True when every blocking binding is a weak-model quality failure a stronger
    backend could plausibly bind, and there is at least one such blocker.

    Rescuable classes (a weak model failed to declare a resolvable identity):
      - ``request_new`` with reason ``no_exact_identity_match`` (declared identity
        matched nothing — a garbage/incomplete identity, not proven absence).
      - ``needs_review`` with reason ``underspecified_primary_identity`` (the model
        emitted an all-unknown requirement / request-new placeholder).

    Any OTHER blocking reason makes this False so the claim FLOORS honestly rather
    than escalating: proven coverage/dimension absence
    (``required_coverage_unavailable`` / ``explicit_secondary_dimension_unavailable``
    carry a real ``identity_match``) and genuine catalog ambiguity
    (``ambiguous_exact_identity`` / ``named_key_ambiguous`` / conflicts) are
    properties of the claim+catalog, not of model capability — a stronger model
    could only "fix" them by under-specifying or hallucinating disambiguation.
    """
    resolution = spec.get("data_binding_resolution") if isinstance(spec, dict) else None
    if not isinstance(resolution, dict):
        return False
    blocking = [
        binding for binding in (resolution.get("bindings") or [])
        if isinstance(binding, dict)
        and binding.get("outcome") in {"request_new", "needs_review"}
    ]
    if not blocking:
        return False
    for binding in blocking:
        outcome = binding.get("outcome")
        reason = binding.get("resolution_reason")
        if outcome == "request_new" and reason == "no_exact_identity_match":
            continue
        if outcome == "needs_review" and reason == "underspecified_primary_identity":
            continue
        return False
    return True


@dataclass(frozen=True)
class DeterministicExecutor:
    builder: Callable[[dict, Any], Any]
    flag: str


class ReconstructionControl(Enum):
    READY_FOR_BACKTEST = "ready_for_backtest"
    TERMINAL = "terminal"


def _binding_repair_contract_from_spec(spec: dict) -> dict:
    """Read the raw role surface retained by deterministic binding projection."""
    resolution = spec.get("data_binding_resolution")
    bindings = resolution.get("bindings") if isinstance(resolution, dict) else None
    if isinstance(bindings, list):
        input_rows: dict[int, str] = {}
        executable_roles: list[str] = []
        for binding in bindings:
            if not isinstance(binding, dict):
                continue
            role = str(binding.get("role") or "")
            if role.startswith("input_") and role[6:].isdigit():
                identifier = binding.get("declared_identifier")
                if isinstance(identifier, str) and identifier.strip():
                    input_rows[int(role[6:])] = identifier.strip()
            elif role:
                executable_roles.append(role)
        if input_rows and sorted(input_rows) == list(range(len(input_rows))):
            return {
                "inputs": [input_rows[index] for index in range(len(input_rows))],
                "executable_roles": executable_roles,
            }
    inputs = spec.get("inputs")
    return {
        "inputs": list(inputs) if isinstance(inputs, list) else [],
        "executable_roles": [
            field for field in (
                "predictor", "target", "candidate_factor", "candidate",
                "candidate_series", "strategy", "strategy_series", "factor",
                "factor_series", "trade_series", "funding_pnl_series",
                "return_series", "market_series", "model_forecast",
                "benchmark_forecast", "benchmark_series", "benchmark",
                "event_calendar",
            ) if spec.get(field) not in (None, "")
        ],
    }


def _binding_repair_contract_matches(spec: dict, contract: dict | None) -> bool:
    if not isinstance(contract, dict):
        return True
    actual = _binding_repair_contract_from_spec(spec)
    return (
        actual["inputs"] == contract.get("inputs")
        and actual["executable_roles"] == contract.get("executable_roles")
    )


def _binding_repair_has_declared_series_anchor(spec: dict) -> bool:
    """Return whether an omission repair exactly binds declared scalar keys.

    Coverage deliberately leaves unmarked, same-entity multi-field declarations
    ``not_applicable`` because they may otherwise be alternatives.  A repair
    needs a stricter, separate test: its resolved input catalog-key set must
    equal the non-empty verified required declared-key set.
    """
    resolution = spec.get("data_binding_resolution")
    coverage = (
        resolution.get("declared_series_coverage")
        if isinstance(resolution, dict)
        else None
    )
    if not isinstance(coverage, dict):
        return False
    required_keys = coverage.get("required_declared_keys")
    resolved_keys = coverage.get("resolved_input_keys")
    if not isinstance(required_keys, list) or not isinstance(resolved_keys, list):
        return False
    if not required_keys or not resolved_keys:
        return False
    if not all(isinstance(key, str) and key for key in required_keys + resolved_keys):
        return False
    return set(required_keys) == set(resolved_keys)


@dataclass(frozen=True)
class ReconstructionResult:
    """Typed replacement for the legacy P6 ``continue`` branches."""

    control: ReconstructionControl
    module: Any | None = None
    spec: dict | None = None
    generated_specs: tuple[dict, ...] = ()
    decision: Any | None = None

    def __post_init__(self) -> None:
        if self.control is ReconstructionControl.READY_FOR_BACKTEST:
            if self.module is None or self.decision is not None:
                raise ValueError("ready reconstruction requires a module and no decision")
        elif self.decision is None:
            raise ValueError("terminal reconstruction requires a decision")


class FeedbackReconstructionControl(Enum):
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class FeedbackReconstructionResult:
    """Non-decision result for the one permitted P7-to-P6 reconciliation."""

    control: FeedbackReconstructionControl
    module: Any | None = None
    spec: dict | None = None
    reason: str | None = None
    failure_outcome: str | None = None
    child_artifacts: dict | None = None

    def __post_init__(self) -> None:
        if self.control is FeedbackReconstructionControl.READY:
            if self.module is None or not isinstance(self.spec, dict) or self.reason is not None:
                raise ValueError("ready feedback reconstruction requires spec and module only")
        elif not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("failed feedback reconstruction requires one reason")
        elif self.module is not None:
            raise ValueError("failed feedback reconstruction cannot carry a module")
        if self.failure_outcome not in (None, "spec_refused", "build_failed"):
            raise ValueError("feedback reconstruction failure outcome is invalid")
        if self.ready and self.failure_outcome is not None:
            raise ValueError("ready feedback reconstruction cannot carry a failure outcome")
        if self.child_artifacts is not None and not isinstance(self.child_artifacts, dict):
            raise ValueError("feedback reconstruction child artifacts must be a mapping")

    @property
    def ready(self) -> bool:
        return self.control is FeedbackReconstructionControl.READY


def _failure_outcome_from_reason(reason: str | None) -> str:
    """Backward-compatible deterministic classification for test/service seams."""
    text = str(reason or "").lower()
    if any(
        token in text
        for token in (
            "build",
            "implement",
            "docker",
            "fresh module",
        )
    ):
        return "build_failed"
    return "spec_refused"


def build_spec_reconciliation_sidecar(
    *,
    request: SpecReconciliationRequest,
    parent_spec: dict,
    parent_module: Any,
    result: FeedbackReconstructionResult,
) -> dict:
    """Build the frozen, machine-derived audit surface for one bounded retry."""
    if not isinstance(request, SpecReconciliationRequest):
        raise ValueError("P7 reconciliation sidecar requires a frozen request")
    if not isinstance(parent_spec, dict):
        raise ValueError("P7 reconciliation sidecar requires a parent spec")
    parent_spec_path = str(parent_spec.get("_path") or "")
    parent_module_path = str(getattr(parent_module, "__file__", "") or "")
    outcome = (
        "retry_access_failed"
        if result.ready
        else (
            result.failure_outcome
            or _failure_outcome_from_reason(result.reason)
        )
    )
    child = None
    if isinstance(result.child_artifacts, dict):
        child = {
            "revision": result.child_artifacts.get("revision"),
            "spec_path": result.child_artifacts.get("spec_path"),
            "spec_sha256": result.child_artifacts.get("spec_sha256"),
            "module_path": result.child_artifacts.get("module_path"),
            "module_sha256": result.child_artifacts.get("module_sha256"),
        }
    sidecar = {
        "retry_id": request.retry_id,
        "ordinal": request.ordinal,
        "max": 1,
        "trigger": "undeclared_ohlcv_sibling_read",
        "frozen_claim_sha256": request.claim_sha256,
        "catalog_snapshot_sha256": request.catalog_snapshot_sha256,
        "parent": {
            "spec_path": parent_spec_path,
            "spec_sha256": request.parent_spec_sha256,
            "module_path": parent_module_path,
            "module_sha256": request.parent_module_sha256,
        },
        "evidence": json.loads(json.dumps(request.evidence, sort_keys=True)),
        "evidence_sha256": request.evidence_sha256,
        "feedback": {
            "prompt_version": SPEC_RECONCILIATION_PROMPT_VERSION,
            "text": SPEC_RECONCILIATION_PROMPT,
            "sha256": request.feedback_sha256,
        },
        "child": child,
        "outcome": outcome,
        "retry_p7_access": None,
    }
    if outcome != "passed":
        sidecar["refusal_reason"] = (
            str(result.reason)
            if result.reason
            else "child reconstruction awaits the one bounded P7 honesty re-check"
        )
    return sidecar


@dataclass(frozen=True)
class ReconstructionDeps:
    """Call-time P6 dependencies retained by the stable ``run_source`` facade."""

    registry_get: Callable[[str], Any | None]
    timed_stage_call: Callable[..., Any]
    claim_budget_exceeded: Callable[[float], bool]
    skip: Callable[..., Any]
    assess_route_fidelity: Callable[..., dict]
    generate_spec: Callable[..., dict]
    spec_kind_routing: Callable[[Any, dict], dict | None]
    record_spec_inputs: Callable[[dict, dict], None]
    authoritative_claim_type: Callable[..., str]
    binding_review: Callable[[Any, dict, Any], dict | None]
    missing_spec_inputs: Callable[[dict, Any], list[str] | None]
    assess_spec_fidelity: Callable[..., dict]
    fidelity_confidently_unfaithful: Callable[[dict], bool]
    persist_fidelity_rejection: Callable[[Any, dict, dict], None]
    cannot_replicate_unfaithful_spec: Callable[..., Any]
    p3_engine_error: Callable[..., Any]
    needs_kind_review: Callable[..., Any]
    needs_implementer: Callable[..., Any]
    auto_implement: Callable[..., dict]
    docker_available: Callable[[], bool]
    ensure_docker_image: Callable[[], bool]
    needs_review: Callable[..., Any]
    needs_data: Callable[..., Any]
    human_review_explanation: Callable[[str, dict], dict]
    append_operational_jsonl: Callable[[Any, dict], None]
    review_queue: Any
    now: Callable[[], str]
    short_name: Callable[[Any], str]
    fidelity_check: bool
    auto_implement_modules: bool
    max_spec_attempts: int
    spec_backends: tuple[dict, ...] = ()
    catalog_snapshot: Callable[[], dict] | None = None


_DETERMINISTIC_NOTES = (
    ("deterministic_regression", "deterministic predictive-regression executor; backtesting"),
    ("deterministic_factor_spanning", "deterministic factor-spanning executor; backtesting"),
    ("deterministic_relative_sharpe", "deterministic relative-Sharpe executor; backtesting"),
    ("deterministic_cross_sectional_sort", "deterministic cross-sectional-sort executor; backtesting"),
    ("deterministic_event_study", "deterministic event-study executor; backtesting"),
    ("deterministic_forecast_skill", "deterministic forecast-skill executor; backtesting"),
    ("deterministic_cross_sectional_alpha", "deterministic cross-sectional-alpha executor; backtesting"),
    ("deterministic_formulaic_signal", "deterministic formulaic-signal executor; backtesting"),
    ("deterministic_frozen_portfolio", "deterministic frozen-portfolio executor; backtesting"),
    ("deterministic_event_market", "deterministic event-market executor; backtesting"),
    ("deterministic_provided_series", "deterministic provided-series executor; backtesting"),
    ("relationship_signal_module",
     "generated causal predictor, adjudicated by the trusted relationship harness; backtesting"),
)
_DETERMINISTIC_STAGE_FLAGS = (
    "deterministic_provided_series",
    "deterministic_event_market",
    "deterministic_regression",
    "deterministic_factor_spanning",
    "deterministic_relative_sharpe",
    "deterministic_cross_sectional_sort",
    "deterministic_event_study",
    "deterministic_forecast_skill",
    "deterministic_cross_sectional_alpha",
    "deterministic_formulaic_signal",
    "deterministic_frozen_portfolio",
    # Deliberately NOT listed here: "relationship_signal_module" IS a genuine
    # auto-implementation (the predictor is LLM-generated), so `auto_implemented`
    # must stay True for it. It is listed in `_DETERMINISTIC_NOTES` only, so the
    # proposal note text is accurate without affecting that bookkeeping.
)

_RECONCILIATION_PROTECTED_SPEC_FIELDS = (
    "claim_id",
    "statement",
    "source_span",
    "statement_source_span",
    "claim_type",
    "strategy_family",
    "family",
    "estimand",
    "target_statistic",
    "claimed_value",
    "claimed_value_quote",
    "search_denominator",
    "search_grid",
    "parameter_grid",
    "param_grid",
    "declared_grid",
    "declared_grid_size",
    "parameters",
    "execution",
    "execution_contract",
    "gate_relevant_fields",
    "gates",
    "kill_criterion",
    "falsification_condition",
)

# Every input-bearing spec field OTHER than ``inputs`` that ``spec_input_names``
# folds into the P7 honesty gate's DECLARED surface (receipt.py). The reconciliation
# may ONLY widen declared data access through ``inputs`` (and only to retry-eligible
# OHLCV siblings, enforced below); it may never add or repoint one of these scalar /
# panel / calendar series. Freezing them byte-equal parent==child closes the
# same-name binding-repoint hole where a child keeps a field's name but resolves it
# to a different instrument. The ADD surface is independently mirrored against
# ``spec_input_names`` so the validator can never enforce a NARROWER surface than the
# gate it feeds, even if that gate's field set later grows.
_RECONCILIATION_FROZEN_INPUT_FIELDS = (
    "predictor",
    "target",
    "candidate_factor",
    "return_series",
    "market_series",
    "model_forecast",
    "benchmark_forecast",
    "benchmark_series",
    "trade_series",
    "funding_pnl_series",
    "benchmark_factors",
    "panel_inputs",
    "event_calendar",
)


def _claim_reconciliation_sha256(claim: Any) -> str:
    payload = asdict(claim) if is_dataclass(claim) else dict(vars(claim))
    for name in (
        "resolved_claim_type",
        "strategy_family",
        "preregistered_single_cohort",
    ):
        if hasattr(claim, name):
            payload[name] = getattr(claim, name)
    from ...commons import sha256_json

    return sha256_json(payload)


def _input_bindings(spec: dict) -> tuple[list[str], dict[str, list[dict]], str | None]:
    inputs = spec.get("inputs")
    if not isinstance(inputs, list) or any(
        not isinstance(value, str) or not value.strip() for value in inputs
    ):
        return [], {}, "child inputs must be separate non-empty string slots"
    if len(inputs) != len(set(inputs)):
        return [], {}, "child inputs collapse or duplicate separate series slots"
    resolution = spec.get("data_binding_resolution")
    if not isinstance(resolution, dict):
        return [], {}, "child lacks deterministic data binding resolution"
    bindings = resolution.get("bindings")
    if not isinstance(bindings, list):
        return [], {}, "child deterministic data bindings are unavailable"
    by_role: dict[str, list[dict]] = {}
    for row in bindings:
        if not isinstance(row, dict):
            return [], {}, "child data binding row is malformed"
        role = str(row.get("role") or "")
        by_role.setdefault(role, []).append(row)
    for index, key in enumerate(inputs):
        role = f"input_{index}"
        rows = by_role.get(role, [])
        if len(rows) != 1:
            return [], {}, f"child input {key!r} lacks one separate {role} binding"
        row = rows[0]
        if row.get("outcome") != "exact_catalog" or row.get("catalog_key") != key:
            return [], {}, (
                f"child input {key!r} is not an exact catalog binding in {role}"
            )
    return list(inputs), by_role, None


def validate_reconciliation_delta(
    parent_spec: dict,
    child_spec: dict,
    request: SpecReconciliationRequest,
    catalog_snapshot: dict,
) -> str | None:
    """Return a deterministic closed-delta refusal reason, else ``None``."""
    if not isinstance(parent_spec, dict) or not isinstance(child_spec, dict):
        return "reconciliation requires parent and child specifications"
    if not isinstance(catalog_snapshot, dict):
        return "reconciliation catalog snapshot is unavailable"
    from ...commons import sha256_json

    snapshot_hash = str(catalog_snapshot.get("hash") or "")
    if (
        snapshot_hash != request.catalog_snapshot_sha256
        or sha256_json(catalog_snapshot.get("entries")) != snapshot_hash
    ):
        return "reconciliation catalog snapshot hash changed"

    for field in _RECONCILIATION_PROTECTED_SPEC_FIELDS:
        if parent_spec.get(field) != child_spec.get(field):
            return f"reconciliation changed protected spec field {field}"

    # The only declared-data surface the child may widen is ``inputs`` (to
    # retry-eligible OHLCV siblings, checked below). Every other input-bearing field
    # that the P7 honesty gate reads through ``spec_input_names`` must be byte-equal,
    # so a child cannot add or repoint a scalar/panel/calendar series past a validator
    # that only inspected ``inputs``.
    for field in _RECONCILIATION_FROZEN_INPUT_FIELDS:
        if parent_spec.get(field) != child_spec.get(field):
            return f"reconciliation changed input-bearing spec field {field}"

    if child_spec.get("_claim_id") != parent_spec.get("_claim_id"):
        return "reconciliation changed the frozen claim id"
    if child_spec.get("_source_id") != parent_spec.get("_source_id"):
        return "reconciliation changed the frozen source id"

    lineage = child_spec.get("artifact_lineage")
    expected_lineage = {
        "parent_spec_sha256": request.parent_spec_sha256,
        "parent_module_sha256": request.parent_module_sha256,
        "evidence_sha256": request.evidence_sha256,
        "feedback_sha256": request.feedback_sha256,
        "catalog_snapshot_sha256": request.catalog_snapshot_sha256,
        "retry_id": request.retry_id,
        "retry_ordinal": request.ordinal,
    }
    if not isinstance(lineage, dict) or any(
        lineage.get(key) != value for key, value in expected_lineage.items()
    ):
        return "reconciliation child artifact lineage does not match the frozen request"

    child_resolution = child_spec.get("data_binding_resolution")
    if (
        not isinstance(child_resolution, dict)
        or child_resolution.get("catalog_snapshot_hash")
        != request.catalog_snapshot_sha256
    ):
        return "reconciliation child was not resolved against the frozen catalog snapshot"

    evidence = request.evidence
    parent_declared = {
        str(value) for value in (evidence.get("declared_series") or [])
        if str(value)
    }
    retry_eligible = {
        str(value) for value in (evidence.get("undeclared_series") or [])
        if str(value)
    }
    inputs, _bindings, binding_error = _input_bindings(child_spec)
    if binding_error is not None:
        return binding_error
    child_inputs = set(inputs)
    if not parent_declared.issubset(child_inputs):
        return "reconciliation removed a parent-declared catalog input"
    added = child_inputs - parent_declared
    if not added.issubset(retry_eligible):
        return (
            "reconciliation added an input outside the retry-eligible sibling evidence: "
            + ", ".join(sorted(added - retry_eligible))
        )

    # Authoritative gate-mirror: the child's declared surface is exactly what the P7
    # honesty check reads via ``spec_input_names``. Compute the widened set through the
    # SAME function so the validator can never enforce a narrower surface than the gate.
    # Every added declared name must be a retry-eligible OHLCV sibling; nothing declared
    # by the parent may be dropped (a legitimate reconstruct-without simply never adds
    # the sibling -- it never removes a parent-declared series).
    from ...receipt import spec_input_names

    parent_names = {str(name) for name in spec_input_names(parent_spec)}
    child_names = {str(name) for name in spec_input_names(child_spec)}
    if not parent_names.issubset(child_names):
        return "reconciliation removed a parent-declared series"
    added_names = child_names - parent_names
    if not added_names.issubset(retry_eligible):
        return (
            "reconciliation added a declared series outside the retry-eligible "
            "sibling evidence: " + ", ".join(sorted(added_names - retry_eligible))
        )

    entries = {
        str(row.get("key")): row
        for row in (catalog_snapshot.get("entries") or [])
        if isinstance(row, dict) and row.get("key") is not None
    }
    classified = {
        str(row.get("undeclared_key")): row
        for row in ((evidence.get("classification") or {}).get("rows") or [])
        if isinstance(row, dict)
    }
    for key in sorted(added):
        row = classified.get(key)
        identity = (entries.get(key) or {}).get("identity")
        if (
            not isinstance(row, dict)
            or row.get("eligible") is not True
            or not isinstance(identity, dict)
            or str(identity.get("field") or "").lower()
            not in {"open", "high", "low", "close", "volume"}
        ):
            return f"reconciliation added non-sibling or exotic input {key}"
    return None


class ReconstructionService:
    """Bind a screened claim to an existing, deterministic, or generated module."""

    def __init__(
        self,
        executors: Mapping[str, DeterministicExecutor],
        deps: ReconstructionDeps | None = None,
    ):
        self._executors = dict(executors)
        self._deps = deps

    def build_deterministic(
        self, claim_type: str, spec: dict, claim: Any
    ) -> tuple[Any, dict] | None:
        executor = self._executors.get(claim_type)
        if executor is None:
            return None
        module = executor.builder(spec, claim)
        return module, {
            "ok": True,
            "module": module,
            "module_id": module.__module_id__,
            "validation": {"deterministic": claim_type},
            executor.flag: True,
        }

    def frozen_catalog_snapshot(self) -> dict:
        deps = self._deps
        if deps is None or deps.catalog_snapshot is None:
            raise RuntimeError("reconstruction catalog snapshot is unavailable")
        return deps.catalog_snapshot()

    def reconstruct_from_feedback_once(
        self,
        *,
        claim: Any,
        source: Any,
        parent_spec: dict,
        parent_module: Any,
        request: SpecReconciliationRequest,
        bundle: Any,
        cost_frac: float,
        use_llm: bool,
        catalog_snapshot: dict,
        record: dict | None = None,
    ) -> FeedbackReconstructionResult:
        """Generate and validate exactly one child spec without writing a decision."""
        deps = self._deps
        if deps is None:
            return self._feedback_failed("feedback reconstruction dependencies are unavailable")
        original_cohort = (
            getattr(claim, "search_cohort_id", None),
            getattr(claim, "search_denominator", None),
        )
        child_spec: dict | None = None
        build_started = False
        try:
            if not isinstance(request, SpecReconciliationRequest):
                return self._feedback_failed("P7 reconciliation request is invalid")
            if not isinstance(parent_spec, dict):
                return self._feedback_failed("P7 reconciliation parent spec is unavailable")
            parent_spec_path = Path(str(parent_spec.get("_path") or ""))
            parent_module_path = Path(str(getattr(parent_module, "__file__", "") or ""))
            if not parent_spec_path.is_file() or not parent_module_path.is_file():
                return self._feedback_failed("P7 reconciliation parent artifacts are unavailable")
            if spec_content_sha256(parent_spec_path.read_bytes()) != request.parent_spec_sha256:
                return self._feedback_failed("P7 reconciliation parent spec hash changed")
            if (
                hashlib.sha256(parent_module_path.read_bytes()).hexdigest()
                != request.parent_module_sha256
            ):
                return self._feedback_failed("P7 reconciliation parent module hash changed")
            if _claim_reconciliation_sha256(claim) != request.claim_sha256:
                return self._feedback_failed("P7 reconciliation frozen claim changed")

            revision = 1
            parent_lineage = parent_spec.get("artifact_lineage")
            if isinstance(parent_lineage, dict):
                revision = int(parent_lineage.get("artifact_revision") or 1)
            lineage = {
                "revision": revision + 1,
                "parent_spec_sha256": request.parent_spec_sha256,
                "parent_spec_path": str(parent_spec_path),
                "parent_module_sha256": request.parent_module_sha256,
                "retry_id": request.retry_id,
                "evidence_sha256": request.evidence_sha256,
                "feedback_sha256": request.feedback_sha256,
                "catalog_snapshot_sha256": request.catalog_snapshot_sha256,
            }
            backend = self._retry_backend(parent_spec)
            generate_kwargs = {
                "use_llm": use_llm,
                "model_fix_feedback": request.feedback_text,
                "catalog_snapshot": catalog_snapshot,
                "allow_degraded_fallback": False,
                "lineage": lineage,
            }
            if backend is not None:
                generate_kwargs["backend"] = backend

            # This is deliberately the sole call in this entry: no normal P6
            # multi-spec self-correction ladder is reachable from here.
            child_spec = deps.generate_spec(
                claim,
                source,
                **generate_kwargs,
            )
            if not isinstance(child_spec, dict) or child_spec.get("_llm_mode") == "stub":
                return self._feedback_failed(
                    "P7 reconciliation spec generation refused or returned a degraded stub",
                    child_spec,
                    outcome="spec_refused",
                )

            delta_error = validate_reconciliation_delta(
                parent_spec, child_spec, request, catalog_snapshot
            )
            if delta_error is not None:
                return self._feedback_failed(delta_error, child_spec)

            kind_routing = deps.spec_kind_routing(claim, child_spec)
            if kind_routing is not None:
                return self._feedback_failed(
                    "P7 reconciliation changed or invalidated claim-kind routing",
                    child_spec,
                )
            deps.record_spec_inputs(record or {"stages": {}}, child_spec)
            child_claim_type = deps.authoritative_claim_type(claim, child_spec, source)
            parent_claim_type = deps.authoritative_claim_type(claim, parent_spec, source)
            if child_claim_type != parent_claim_type:
                return self._feedback_failed(
                    "P7 reconciliation changed authoritative claim type", child_spec
                )

            structured_requests = _structured_request_new_requirements(child_spec)
            if structured_requests:
                return self._feedback_failed(
                    "P7 reconciliation requested unavailable data: "
                    + ", ".join(item["request_key"] for item in structured_requests),
                    child_spec,
                )
            binding_review = deps.binding_review(claim, child_spec, bundle)
            if binding_review:
                return self._feedback_failed(
                    "P7 reconciliation failed ordinary binding validation: "
                    + str(binding_review.get("reason") or "binding review required"),
                    child_spec,
                )
            missing_inputs = deps.missing_spec_inputs(child_spec, bundle)
            if missing_inputs:
                return self._feedback_failed(
                    "P7 reconciliation data unavailable: " + ", ".join(missing_inputs),
                    child_spec,
                )

            if use_llm and deps.fidelity_check:
                fidelity = deps.assess_spec_fidelity(claim, child_spec)
                if deps.fidelity_confidently_unfaithful(fidelity):
                    divergences = fidelity.get("divergences") or []
                    return self._feedback_failed(
                        "P7 reconciliation failed ordinary spec fidelity: "
                        + ("; ".join(map(str, divergences)) or str(fidelity.get("note") or "")),
                        child_spec,
                    )

            if not deps.auto_implement_modules:
                return self._feedback_failed(
                    "P7 reconciliation cannot force a fresh module because auto-implementation is disabled",
                    child_spec,
                    outcome="build_failed",
                )
            if not (deps.docker_available() and deps.ensure_docker_image()):
                return self._feedback_failed(
                    "P7 reconciliation fresh module build requires Docker sandbox",
                    child_spec,
                    outcome="build_failed",
                )
            child_spec_sha256 = str(
                getattr(child_spec, "spec_sha256", "")
                or child_spec.get("_spec_sha256")
                or ""
            )
            if not child_spec_sha256:
                child_spec_path = Path(str(child_spec.get("_path") or ""))
                child_spec_sha256 = spec_content_sha256(child_spec_path.read_bytes())
            build_id = hashlib.sha256(
                "\0".join(
                    (
                        request.retry_id,
                        child_spec_sha256,
                        request.parent_module_sha256,
                        impl_gen.IMPLEMENTER_PROMPT_TEMPLATE_SHA256,
                    )
                ).encode("utf-8")
            ).hexdigest()
            build_started = True
            impl = deps.auto_implement(
                child_spec,
                claim,
                bundle,
                cost_frac,
                use_llm=use_llm,
                build_id=build_id,
            )
            if not isinstance(impl, dict) or not impl.get("ok"):
                return self._feedback_failed(
                    "P7 reconciliation fresh module build failed: "
                    + str((impl or {}).get("reason") or "implementer refused"),
                    child_spec,
                    outcome="build_failed",
                )
            child_module = impl.get("module")
            child_module_path = Path(str(getattr(child_module, "__file__", "") or ""))
            if (
                child_module is None
                or not child_module_path.is_file()
                or child_module_path == parent_module_path
                or getattr(child_module, "__module_id__", None)
                == getattr(parent_module, "__module_id__", None)
            ):
                return self._feedback_failed(
                    "P7 reconciliation did not mint a distinct fresh module",
                    child_spec,
                    outcome="build_failed",
                )
            child_artifacts = self._feedback_child_artifacts(
                child_spec, child_module
            )
            if record is not None:
                record.setdefault("stages", {})["P6"] = self._successful_stage(
                    impl, child_spec
                )
            return FeedbackReconstructionResult(
                FeedbackReconstructionControl.READY,
                module=child_module,
                spec=child_spec,
                child_artifacts=child_artifacts,
            )
        except Exception as exc:  # noqa: BLE001 - one hostile LLM/implementer boundary, fail-soft
            return self._feedback_failed(
                "P7 reconciliation failed safely: " + redact_operator_detail(exc),
                child_spec,
                outcome="build_failed" if build_started else "spec_refused",
            )
        finally:
            # Cohort identity belongs to phase-2 admission, not reconstruction.
            claim.search_cohort_id, claim.search_denominator = original_cohort

    def _retry_backend(self, parent_spec: dict) -> dict | None:
        deps = self._deps
        if deps is None or not deps.spec_backends:
            return None
        resolution = parent_spec.get("data_binding_resolution")
        selected_index = (
            resolution.get("backend_index")
            if isinstance(resolution, dict)
            else None
        )
        if isinstance(selected_index, int) and 1 <= selected_index <= len(deps.spec_backends):
            return {**deps.spec_backends[selected_index - 1], "backend_index": selected_index}
        return {**deps.spec_backends[0], "backend_index": 1}

    @staticmethod
    def _feedback_failed(
        reason: str,
        spec: dict | None = None,
        *,
        outcome: str = "spec_refused",
    ) -> FeedbackReconstructionResult:
        return FeedbackReconstructionResult(
            FeedbackReconstructionControl.FAILED,
            spec=spec,
            reason=str(reason or "P7 reconciliation failed"),
            failure_outcome=outcome,
            child_artifacts=ReconstructionService._feedback_child_artifacts(spec),
        )

    @staticmethod
    def _feedback_child_artifacts(
        spec: dict | None, module: Any | None = None
    ) -> dict | None:
        if not isinstance(spec, dict):
            return None
        spec_path = Path(str(spec.get("_path") or ""))
        spec_sha256 = str(
            getattr(spec, "spec_sha256", "")
            or spec.get("_spec_sha256")
            or ""
        )
        if not spec_sha256 and spec_path.is_file():
            spec_sha256 = spec_content_sha256(spec_path.read_bytes())
        lineage = spec.get("artifact_lineage")
        revision = (
            lineage.get("artifact_revision")
            if isinstance(lineage, dict)
            else None
        )
        module_path = Path(str(getattr(module, "__file__", "") or ""))
        return {
            "revision": revision,
            "spec_path": str(spec_path) if str(spec_path) not in ("", ".") else None,
            "spec_sha256": spec_sha256 or None,
            "module_path": (
                str(module_path) if module is not None and module_path.is_file() else None
            ),
            "module_sha256": (
                hashlib.sha256(module_path.read_bytes()).hexdigest()
                if module is not None and module_path.is_file()
                else None
            ),
        }

    def reconstruct(
        self,
        *,
        claim: Any,
        source: Any,
        bundle: Any,
        record: dict,
        run_log: dict,
        use_llm: bool,
        cost_frac: float,
        claim_started: float,
        register_generated_module: Callable[[], None],
    ) -> ReconstructionResult:
        deps = self._deps
        if deps is None:
            raise RuntimeError("ReconstructionService.reconstruct requires dependencies")

        generated_specs: list[dict] = []
        cls = claim.applicable_strategy_class or ""
        # A registered strategy-class module is a P&L executor. Relationship
        # claims must reach their claim-type-specific statistical reconstruction
        # even when extraction happened to retain a strategy-class label.
        module = (
            deps.registry_get(cls)
            if getattr(claim, "claim_kind", "strategy") == "strategy"
            else None
        )
        spec = None

        if module is not None and use_llm and deps.fidelity_check:
            try:
                module_code = Path(getattr(module, "__file__", "") or "").read_text()
            except Exception:  # noqa: BLE001 - preserve route-fidelity fallback
                module_code = ""
            route_fidelity = deps.timed_stage_call(
                record, "P6_route_fidelity", deps.assess_route_fidelity, claim, module_code
            )
            if not route_fidelity.get("verified", False):
                from ... import config

                trusted = bool(getattr(config, "TRUST_DECLARED_ROUTING", False))
                record["stages"]["P6_route_fidelity"] = {
                    # trusted_override=True means the operator authorized declared routing, so a
                    # failed route-fidelity is advisory: the module is kept and still faces every
                    # downstream gate. Without the flag this stays a fail-closed discard.
                    "reused": bool(trusted),
                    "reason": route_fidelity.get("note", "")[:140],
                    "confidence": route_fidelity.get("confidence", 0),
                    "trusted_override": trusted,
                }
                if not trusted:
                    module = None

        if deps.claim_budget_exceeded(claim_started):
            return self._terminal(
                deps.skip(
                    claim,
                    "timeout",
                    "skipped: per-claim time budget exceeded before module routing",
                    record,
                    run_log,
                ),
                generated_specs,
                spec,
            )

        if module is not None:
            record["stages"]["P6"] = {
                "module_id": getattr(module, "__module_id__", "unknown"),
                "spec_generated": False,
            }
            return self._ready(module, spec, generated_specs)

        pre_fid: dict = {}
        prior_divergences: list[str] | None = None
        last_feedback: list[str] | str | None = None
        last_failure_code: str | None = None
        binding_repair_contract: dict | None = None
        binding_repair_corrected = False
        binding_repair_escalated = False
        missing_inputs: list[str] | None = []
        binding_review: dict | None = None
        max_attempts = deps.max_spec_attempts if use_llm and deps.fidelity_check else 1
        chain = [dict(item) for item in deps.spec_backends]
        slots = (
            [
                (backend_index, backend)
                for backend_index, backend in enumerate(chain, 1)
                for _ in range(
                    int(backend.get("max_attempts", deps.max_spec_attempts))
                    if use_llm and deps.fidelity_check
                    else 1
                )
            ]
            if chain
            else [(1, None)] * max_attempts
        )
        snapshot = (
            deps.catalog_snapshot()
            if chain and deps.catalog_snapshot is not None
            else None
        )
        attempt_rows: list[dict] = []
        global_attempt = 0
        selected_backend: dict | None = None
        if chain:
            record["stages"]["P6_spec_generation_attempts"] = attempt_rows
            record["stages"]["P6_spec_generation"] = {
                "configured_backends": [dict(item) for item in chain],
                "backend_count": len(chain),
                "attempt_count": 0,
                "selected_backend": None,
            }

        def backend_attempt_at(slot_cursor: int) -> int:
            backend_index = slots[slot_cursor][0]
            return 1 + sum(
                1
                for earlier_index, _backend in slots[:slot_cursor]
                if earlier_index == backend_index
            )

        def new_attempt_row(
            backend_index: int, backend: dict, attempt: int
        ) -> dict:
            return {
                "backend_index": backend_index,
                "provider": str(backend.get("provider") or "openai_compat"),
                "configured_model": str(backend.get("model") or ""),
                "model": None,
                "reasoning_effort": (
                    str(backend.get("reasoning_effort") or "") or "disabled"
                ),
                "attempt": attempt,
                "global_attempt": global_attempt,
                "prompt_sha256": None,
                "response_sha256": None,
                "catalog_snapshot_hash": (
                    snapshot.get("hash") if isinstance(snapshot, dict) else None
                ),
                "prompt_version": None,
                "binding_schema_version": None,
                "failure_class": None,
                "failure_code": None,
                "failure": None,
                "fidelity": {"blocked": False, "confidence": 0},
                "outcome": "model_rejected",
                "spec_sha256": None,
            }

        def merge_attempt_audit(row: dict, audit: object) -> None:
            if not isinstance(audit, dict):
                return
            for key in (
                "model",
                "prompt_sha256",
                "response_sha256",
                "catalog_snapshot_hash",
                "prompt_version",
                "binding_schema_version",
                "failure_code",
                "spec_sha256",
            ):
                if audit.get(key) is not None:
                    row[key] = audit[key]

        def record_escalation(row: dict, next_backend_index: int) -> None:
            escalation = dict(row)
            escalation["fidelity"] = dict(row.get("fidelity") or {})
            escalation.update({
                "failure_class": "backend_escalation",
                "failure_code": "next_backend",
                "failure": (
                    f"escalated from backend {row['backend_index']} "
                    f"to backend {next_backend_index}"
                ),
                "outcome": "escalated",
            })
            attempt_rows.append(escalation)

        def sync_generation_summary() -> None:
            if not chain:
                return
            stage = record["stages"]["P6_spec_generation"]
            stage["attempt_count"] = global_attempt
            stage["selected_backend"] = (
                dict(selected_backend) if selected_backend is not None else None
            )

        cursor = 0
        while cursor < len(slots):
            backend_index, backend = slots[cursor]
            spec_attempt = global_attempt + 1
            backend_attempt = backend_attempt_at(cursor)
            row: dict | None = None
            if chain:
                global_attempt += 1
                spec_attempt = global_attempt
                row = new_attempt_row(backend_index, backend, backend_attempt)
                attempt_rows.append(row)
                sync_generation_summary()
            else:
                global_attempt = spec_attempt
            generate_kwargs = {
                "use_llm": use_llm,
                "prior_divergences": prior_divergences,
            }
            if backend is not None:
                generate_kwargs.update({
                    "backend": {**backend, "backend_index": backend_index},
                    "catalog_snapshot": snapshot,
                    "model_fix_feedback": last_feedback,
                    "generation_attempt": spec_attempt,
                    "generation_trigger_failure_code": last_failure_code,
                    "binding_repair_contract": binding_repair_contract,
                    # Escalate through every rung on a rejectable failure, but the
                    # LAST rung may still emit spec_gen's degraded stub so a claim whose
                    # only obstacle is an unavailable optional series (e.g. a liquidity
                    # series -> modeled execution) runs rather than failing closed. Only
                    # a genuinely exhausted last rung reaches needs_review.
                    "allow_degraded_fallback": cursor == len(slots) - 1,
                })
            try:
                spec = deps.timed_stage_call(
                    record,
                    "P6",
                    deps.generate_spec,
                    claim,
                    source,
                    **generate_kwargs,
                )
            except SpecKindReviewRequired as exc:
                sync_generation_summary()
                return self._terminal(
                    deps.needs_kind_review(
                        claim, exc.routing, record, run_log
                    ),
                    generated_specs,
                    None,
                )
            except SpecBindingReviewRequired as exc:
                if row is not None:
                    merge_attempt_audit(
                        row, getattr(exc, "attempt_audit", None)
                    )
                    row.update({
                        "failure_class": type(exc).__name__,
                        "failure_code": "binding_invalid",
                        "failure": str(exc.reason)[:240],
                        "outcome": "binding_invalid",
                    })
                sync_generation_summary()
                return self._terminal(
                    deps.needs_review(
                        claim,
                        exc.reason,
                        record,
                        run_log,
                        metrics={"binding_uncertainty": exc.reason},
                        review=deps.human_review_explanation(
                            "catalog_binding_identity", {"reason": exc.reason}
                        ),
                    ),
                    generated_specs,
                    None,
                )
            except SpecModelRejected as exc:
                if row is not None:
                    merge_attempt_audit(row, exc.attempt_audit)
                    row.update({
                        "failure_class": type(exc).__name__,
                        "failure_code": exc.failure_code,
                        "failure": exc.reason[:240],
                        "outcome": (
                            "binding_invalid"
                            if exc.failure_code == "binding_invalid"
                            else "model_rejected"
                        ),
                    })
                coverage_structural_failure = exc.failure_code in {
                    "declared_series_coverage_mismatch",
                }
                omission_failure = exc.failure_code in {
                    "data_bindings_incomplete",
                    "data_bindings_repair_changed_input_set",
                }
                structural_failure = coverage_structural_failure or omission_failure
                same_backend_cursor = (
                    cursor + 1
                    if (
                        structural_failure
                        and backend_attempt == 1
                        and cursor + 1 < len(slots)
                        and slots[cursor + 1][0] == backend_index
                    )
                    else None
                )
                if exc.failure_code == "binding_invalid":
                    sync_generation_summary()
                    return self._terminal(
                        deps.needs_review(
                            claim,
                            exc.reason,
                            record,
                            run_log,
                            metrics={"binding_uncertainty": exc.reason},
                            review=deps.human_review_explanation(
                                "catalog_binding_identity", {"reason": exc.reason}
                            ),
                        ),
                        generated_specs,
                        None,
                    )
                # Coverage remains a strict same-model-only boundary. A pure omitted
                # binding list may receive one catalog-blind correction, then one
                # bounded backend escalation because no binding identity survived.
                if coverage_structural_failure:
                    if same_backend_cursor is not None:
                        last_feedback = exc.reason
                        last_failure_code = exc.failure_code
                        cursor = same_backend_cursor
                        sync_generation_summary()
                        continue
                    sync_generation_summary()
                    return self._terminal(
                        deps.needs_review(
                            claim,
                            exc.reason,
                            record,
                            run_log,
                            metrics={"binding_uncertainty": exc.reason},
                            review=deps.human_review_explanation(
                                "catalog_binding_identity", {"reason": exc.reason}
                            ),
                        ),
                        generated_specs,
                        None,
                    )
                if omission_failure:
                    contract = getattr(exc, "binding_repair_contract", None)
                    if isinstance(contract, dict):
                        binding_repair_contract = dict(contract)
                    if binding_repair_contract is None:
                        sync_generation_summary()
                        return self._terminal(
                            deps.needs_review(
                                claim, exc.reason, record, run_log,
                                metrics={"binding_uncertainty": exc.reason},
                                review=deps.human_review_explanation(
                                    "catalog_binding_identity", {"reason": exc.reason}
                                ),
                            ), generated_specs, None,
                        )
                    if not binding_repair_corrected and same_backend_cursor is not None:
                        last_feedback = data_bindings_incomplete_feedback(
                            binding_repair_contract
                        )
                        last_failure_code = exc.failure_code
                        binding_repair_corrected = True
                        cursor = same_backend_cursor
                        sync_generation_summary()
                        continue
                    next_backend_cursor = next(
                        (
                            index for index in range(cursor + 1, len(slots))
                            if slots[index][0] > backend_index
                        ),
                        None,
                    )
                    if not binding_repair_escalated and next_backend_cursor is not None:
                        if row is not None:
                            record_escalation(row, slots[next_backend_cursor][0])
                        binding_repair_escalated = True
                        # Cross-backend hop: generate FRESH on the stronger rung. The
                        # data_bindings-incomplete correction feedback fights the binding
                        # contract and makes the stronger model OMIT data_bindings
                        # entirely (verified: Fable binds eth/btc and btc-OHLC cleanly
                        # fresh but returns "lacks data_bindings list" under this
                        # feedback). The same-backend correction above still carries it.
                        last_feedback = None
                        last_failure_code = None
                        binding_repair_contract = None
                        cursor = next_backend_cursor
                        sync_generation_summary()
                        continue
                    sync_generation_summary()
                    return self._terminal(
                        deps.needs_review(
                            claim, exc.reason, record, run_log,
                            metrics={"binding_uncertainty": exc.reason},
                            review=deps.human_review_explanation(
                                "catalog_binding_identity", {"reason": exc.reason}
                            ),
                        ), generated_specs, None,
                    )
                next_backend_cursor = next(
                    (
                        index
                        for index in range(cursor + 1, len(slots))
                        if slots[index][0] > backend_index
                    ),
                    None,
                )
                hop_budget_exceeded = (
                    next_backend_cursor is not None
                    and deps.claim_budget_exceeded(claim_started)
                )
                if (
                    next_backend_cursor is not None
                    and not hop_budget_exceeded
                ):
                    if row is not None and next_backend_cursor != same_backend_cursor:
                        record_escalation(
                            row, slots[next_backend_cursor][0]
                        )
                    if structural_failure:
                        # Cross-backend hop on a binding/structural failure: generate
                        # FRESH on the stronger rung (same rationale as the binding-repair
                        # hop above). A stronger model binds the exact catalog series
                        # cleanly from scratch; the weak rung's binding rejection reason
                        # only steers it into omitting the data_bindings list.
                        last_feedback = None
                        last_failure_code = None
                        prior_divergences = None
                        binding_repair_contract = None
                    else:
                        last_feedback = exc.reason
                        last_failure_code = exc.failure_code
                    cursor = next_backend_cursor
                    sync_generation_summary()
                    continue
                if (
                    next_backend_cursor is not None
                    and hop_budget_exceeded
                ):
                    sync_generation_summary()
                    return self._terminal(
                        deps.skip(
                            claim,
                            "timeout",
                            "skipped: per-claim time budget exceeded before module routing",
                            record,
                            run_log,
                        ),
                        generated_specs,
                        spec,
                    )
                same_backend_retry = (
                    cursor + 1 < len(slots)
                    and slots[cursor + 1][0] == backend_index
                )
                if same_backend_retry:
                    last_feedback = exc.reason
                    cursor += 1
                    sync_generation_summary()
                    continue
                sync_generation_summary()
                return self._terminal(
                    deps.needs_review(
                        claim,
                        "all configured module spec generators failed: " + exc.reason,
                        record,
                        run_log,
                        metrics={"spec_generation_failure": exc.failure_code},
                        review=deps.human_review_explanation(
                            "module_spec_generation",
                            {"reason": exc.reason},
                        ),
                    ),
                    generated_specs,
                    None,
                )
            except Exception as exc:  # noqa: BLE001 - preserve per-claim routing
                if row is not None:
                    row.update({
                        "failure_class": type(exc).__name__,
                        "failure_code": "engine_error",
                        "failure": str(exc)[:240],
                        "outcome": "model_rejected",
                    })
                sync_generation_summary()
                return self._terminal(
                    deps.p3_engine_error(claim, exc, record, run_log),
                    generated_specs,
                    spec,
                )

            if row is not None:
                merge_attempt_audit(
                    row, getattr(spec, "attempt_audit", None)
                )
                if spec.get("_llm_mode") == "stub" and row.get("failure_code"):
                    row.update({
                        "failure_class": "SpecModelRejected",
                        "failure": str(spec.get("_llm_error") or "")[:240],
                        "outcome": (
                            "binding_invalid"
                            if row.get("failure_code") == "binding_invalid"
                            else "model_rejected"
                        ),
                    })
                elif row.get("failure_code") == "binding_invalid":
                    row.update({
                        "failure_class": "SpecModelRejected",
                        "outcome": "binding_invalid",
                    })
                else:
                    row["outcome"] = "accepted"
                    if row.get("spec_sha256") is None:
                        row["spec_sha256"] = hashlib.sha256(
                            json.dumps(
                                spec,
                                sort_keys=True,
                                separators=(",", ":"),
                                default=str,
                            ).encode("utf-8")
                        ).hexdigest()

            if (
                binding_repair_contract is not None
                and not _binding_repair_contract_matches(
                    spec, binding_repair_contract
                )
            ):
                reason = (
                    "data binding omission repair changed the frozen inputs or "
                    "executable roles"
                )
                if row is not None:
                    row.update({
                        "failure_class": "SpecModelRejected",
                        "failure_code": "data_bindings_repair_changed_input_set",
                        "failure": reason,
                        "outcome": "model_rejected",
                    })
                next_backend_cursor = next(
                    (
                        index for index in range(cursor + 1, len(slots))
                        if slots[index][0] > backend_index
                    ),
                    None,
                )
                if not binding_repair_escalated and next_backend_cursor is not None:
                    if row is not None:
                        record_escalation(row, slots[next_backend_cursor][0])
                    binding_repair_escalated = True
                    last_feedback = data_bindings_incomplete_feedback(
                        binding_repair_contract
                    )
                    last_failure_code = "data_bindings_repair_changed_input_set"
                    cursor = next_backend_cursor
                    sync_generation_summary()
                    continue
                sync_generation_summary()
                return self._terminal(
                    deps.needs_review(
                        claim, reason, record, run_log,
                        metrics={"binding_uncertainty": reason},
                        review=deps.human_review_explanation(
                            "catalog_binding_identity", {"reason": reason}
                        ),
                    ), generated_specs, None,
                )

            if (
                binding_repair_contract is not None
                and not _binding_repair_has_declared_series_anchor(spec)
            ):
                reason = (
                    "data binding omission repair is unanchored: repaired "
                    "input catalog keys must exactly match the non-empty "
                    "required declared-series key set"
                )
                if row is not None:
                    row.update({
                        "failure_class": "SpecModelRejected",
                        "failure_code": "data_bindings_repair_unanchored",
                        "failure": reason,
                        "outcome": "model_rejected",
                    })
                sync_generation_summary()
                return self._terminal(
                    deps.needs_review(
                        claim, reason, record, run_log,
                        metrics={"binding_uncertainty": reason},
                        review=deps.human_review_explanation(
                            "catalog_binding_identity", {"reason": reason}
                        ),
                    ), generated_specs, None,
                )

            kind_routing = deps.spec_kind_routing(claim, spec)
            if kind_routing is not None:
                sync_generation_summary()
                return self._terminal(
                    deps.needs_kind_review(claim, kind_routing, record, run_log),
                    generated_specs,
                    None,
                )

            if use_llm and spec.get("_llm_mode") == "stub":
                run_log["degraded_llm"] = True
                record["degraded_llm"] = True
            deps.record_spec_inputs(record, spec)
            deps.authoritative_claim_type(claim, spec, source)
            generated_specs.append(spec)

            resolution = spec.get("data_binding_resolution")
            if isinstance(resolution, dict):
                resolution_attempts = record["stages"].setdefault(
                    "P6_binding_resolution_attempts", []
                )
                resolution_attempts.append({
                    "attempt": spec_attempt,
                    "re_resolution": bool(resolution_attempts),
                    "catalog_snapshot_hash": resolution.get("catalog_snapshot_hash"),
                    "resolver_method": resolution.get("resolver_method"),
                    "schema_version": resolution.get("schema_version"),
                    "prompt_version": resolution.get("prompt_version"),
                })
                record["n_binding_resolutions"] = len(resolution_attempts)
                record["n_binding_reresolutions"] = max(0, len(resolution_attempts) - 1)

            structured_requests = _structured_request_new_requirements(spec)
            binding_review = (
                deps.binding_review(claim, spec, bundle)
                if not structured_requests
                else None
            )

            # Weak-model binding rescue: if this rung produced a spec whose ONLY
            # obstacle is a quality failure a stronger backend could plausibly bind
            # (request_new/no_exact_identity_match or underspecified identity), and a
            # strictly-later backend rung remains, escalate to it instead of
            # terminating. Genuine data absence and genuine catalog ambiguity are NOT
            # escalatable (see _binding_quality_escalatable) and still floor honestly.
            # Terminal blocker stage-records are written only AFTER we decide not to
            # escalate, so a rescued run keeps no stale "blocked" metadata.
            escalate_binding_quality = (
                use_llm
                and (
                    bool(structured_requests)
                    or (
                        isinstance(binding_review, dict)
                        and binding_review.get("kind")
                        == "deterministic_identity_ambiguous"
                    )
                )
                and _binding_quality_escalatable(spec)
            )
            if escalate_binding_quality:
                next_backend_cursor = next(
                    (
                        index
                        for index in range(cursor + 1, len(slots))
                        if slots[index][0] > backend_index
                    ),
                    None,
                )
                if next_backend_cursor is not None and not deps.claim_budget_exceeded(
                    claim_started
                ):
                    if row is not None:
                        row.update({
                            "failure_class": "binding_quality_escalation",
                            "failure_code": "binding_unbound",
                            "failure": (
                                "spec inputs emitted request-new placeholders or an "
                                "underspecified identity; escalating to a stronger "
                                "backend to bind existing catalog data"
                            ),
                            "outcome": "binding_unbound",
                        })
                        record_escalation(row, slots[next_backend_cursor][0])
                    # Generate FRESH on the stronger rung: pass NO corrective feedback
                    # or accumulated repair context. Empirically, steering the stronger
                    # model with "declare the full structured requirement identity ..."
                    # feedback FIGHTS the binding contract already in the prompt and
                    # makes it emit an incomplete data_bindings list — the strong model
                    # binds the exact catalog series cleanly when left to generate from
                    # scratch (verified: Fable binds eth/btc, btc OHLC fresh, but omits
                    # data_bindings under the identity-steering feedback). We must also
                    # never feed the declared catalog keys as feedback (that would
                    # smuggle key nomination past the deterministic contract, ae8b7f1).
                    last_feedback = None
                    last_failure_code = None
                    prior_divergences = None
                    binding_repair_contract = None
                    cursor = next_backend_cursor
                    sync_generation_summary()
                    continue

            if structured_requests:
                missing_inputs = [item["request_key"] for item in structured_requests]
                record["data_binding_requests"] = structured_requests
                record["stages"]["P6_data_availability"] = {
                    "blocked": True,
                    "inputs_requested": list(record.get("inputs_requested", [])),
                    "missing_series": missing_inputs,
                    "spec_path": str(spec.get("_path", "")),
                }
                decision = deps.needs_data(
                    claim,
                    "data_unavailable: " + ", ".join(missing_inputs),
                    record,
                    run_log,
                )
                sync_generation_summary()
                return self._terminal(decision, generated_specs, spec)

            if binding_review:
                if binding_review.get("kind") == "cross_venue_funding_price_binding":
                    record["stages"]["P6_data_binding"] = {
                        "blocked": True,
                        **(binding_review.get("detail") or {}),
                    }
                explanation = binding_review.get("explanation") or {}
                record["stages"]["P6"] = {
                    "module_id": None,
                    "spec_generated": True,
                    "auto_implemented": False,
                    "spec_path": str(spec.get("_path", "")),
                    "binding_uncertainty": binding_review.get("reason"),
                    "human_review": explanation,
                    "note": f"{binding_review.get('kind')} -> needs_review",
                }
                decision = deps.needs_review(
                    claim,
                    binding_review.get("reason"),
                    record,
                    run_log,
                    metrics={
                        "claim_type": spec.get("claim_type"),
                        "binding_uncertainty": binding_review.get("reason"),
                        "binding_detail": binding_review.get("detail", {}),
                        "spec_path": str(spec.get("_path", "")),
                    },
                    review=explanation,
                )
                sync_generation_summary()
                return self._terminal(decision, generated_specs, spec)

            try:
                missing_inputs = deps.missing_spec_inputs(spec, bundle)
            except Exception:  # noqa: BLE001 - availability check deliberately fails open
                missing_inputs = None
            if missing_inputs:
                record["stages"]["P6_data_availability"] = {
                    "blocked": True,
                    "inputs_requested": list(record.get("inputs_requested", [])),
                    "missing_series": missing_inputs,
                    "spec_path": str(spec.get("_path", "")),
                }
                decision = deps.needs_data(
                    claim,
                    "data_unavailable: " + ", ".join(missing_inputs),
                    record,
                    run_log,
                )
                sync_generation_summary()
                return self._terminal(decision, generated_specs, spec)

            pre_fid = (
                deps.timed_stage_call(
                    record,
                    "P6_pre_fidelity",
                    deps.assess_spec_fidelity,
                    claim,
                    spec,
                )
                if use_llm and deps.fidelity_check
                else {}
            )
            if use_llm and deps.fidelity_check:
                record["stages"].setdefault("P6_pre_fidelity_attempts", []).append(
                    {
                        "attempt": spec_attempt,
                        "blocked": deps.fidelity_confidently_unfaithful(pre_fid),
                        "faithful": pre_fid.get("faithful"),
                        "confidence": pre_fid.get("confidence", 0),
                        "divergences": pre_fid.get("divergences", []),
                        "spec_path": str(spec.get("_path", "")),
                    }
                )
                if row is not None:
                    row["fidelity"] = {
                        "blocked": deps.fidelity_confidently_unfaithful(pre_fid),
                        "confidence": pre_fid.get("confidence", 0),
                    }
            if not deps.fidelity_confidently_unfaithful(pre_fid):
                if row is not None and row["outcome"] == "accepted":
                    selected_backend = {
                        "backend_index": backend_index,
                        "provider": row["provider"],
                        "configured_model": row["configured_model"],
                        "model": row["model"] or row["configured_model"],
                        "reasoning_effort": row["reasoning_effort"],
                        "attempt": backend_attempt,
                        "spec_sha256": row["spec_sha256"],
                    }
                sync_generation_summary()
                break
            if row is not None:
                row.update({
                    "failure_class": "fidelity_gate_rejection",
                    "failure_code": "confidently_unfaithful",
                    "failure": (
                        "; ".join(
                            str(item)
                            for item in (pre_fid.get("divergences") or [])
                        )
                        or str(pre_fid.get("note") or "")
                    )[:240],
                    "outcome": "fidelity_rejected",
                })
            deps.persist_fidelity_rejection(claim, spec, pre_fid)
            next_cursor = cursor + 1
            if next_cursor >= len(slots):
                sync_generation_summary()
                return self._terminal(
                    deps.cannot_replicate_unfaithful_spec(
                        claim, spec, pre_fid, record, run_log
                    ),
                    generated_specs,
                    spec,
                )
            prior_divergences = list(pre_fid.get("divergences") or [])
            if not prior_divergences and pre_fid.get("note"):
                prior_divergences = [str(pre_fid.get("note"))]
            if slots[next_cursor][0] > backend_index:
                if deps.claim_budget_exceeded(claim_started):
                    sync_generation_summary()
                    return self._terminal(
                        deps.skip(
                            claim,
                            "timeout",
                            "skipped: per-claim time budget exceeded before module routing",
                            record,
                            run_log,
                        ),
                        generated_specs,
                        spec,
                    )
                if row is not None:
                    record_escalation(row, slots[next_cursor][0])
            cursor = next_cursor
            sync_generation_summary()

        claim_type = deps.authoritative_claim_type(claim, spec, source)
        deterministic = self.build_deterministic(claim_type, spec, claim)
        if deterministic is not None:
            module, impl = deterministic
        elif not deps.auto_implement_modules:
            impl = {"ok": False, "reason": "auto-impl disabled"}
        elif not (deps.docker_available() and deps.ensure_docker_image()):
            impl = {
                "ok": False,
                "reason": (
                    "auto-impl requires Docker sandbox (not available); "
                    "operator must implement, or start Docker"
                ),
            }
        else:
            impl = deps.timed_stage_call(
                record,
                "P6",
                deps.auto_implement,
                spec,
                claim,
                bundle,
                cost_frac,
                use_llm=use_llm,
            )

        if impl.get("ok"):
            if impl.get("implementation"):
                spec["_implementation"] = impl["implementation"]
            deterministic_module = any(impl.get(flag) for flag in _DETERMINISTIC_STAGE_FLAGS)
            if not deterministic_module:
                register_generated_module()
            module = impl["module"]
            record["stages"]["P6"] = self._successful_stage(impl, spec)
            return self._ready(module, spec, generated_specs)

        if impl.get("needs_review"):
            audit = impl.get("no_progress") or {}
            explanation = deps.human_review_explanation(
                "auto_impl_no_progress",
                {
                    "reason": impl.get("reason"),
                    "attempts": audit.get("attempts_tried")
                    or audit.get("consecutive_attempts"),
                },
            )
            # Structured auto-implementation telemetry for the proposal + aggregate stats.
            auto_impl = dict(impl.get("auto_impl") or {})
            if auto_impl:
                auto_impl["attempts"] = (
                    audit.get("attempts_tried") or audit.get("consecutive_attempts"))
                auto_impl["note"] = (audit.get("category") or str(impl.get("reason") or ""))[:200]
            record["stages"]["P6"] = {
                "module_id": None,
                "spec_generated": True,
                "auto_implemented": False,
                "auto_impl_reason": str(impl.get("reason", ""))[:240],
                "auto_impl_no_progress": audit,
                "auto_impl": auto_impl or None,
                "human_review": explanation,
                "spec_path": str(spec.get("_path", "")),
                "note": "ModuleSpec generated; auto-impl no-progress guard -> needs_review",
            }
            record["stages"]["P6_auto_impl_no_progress"] = audit
            decision = deps.needs_review(
                claim,
                impl.get("reason"),
                record,
                run_log,
                metrics={"auto_impl_no_progress": audit, "auto_impl": auto_impl or None},
                review=explanation,
            )
            return self._terminal(decision, generated_specs, spec)

        if impl.get("needs_implementer"):
            implementation = dict(impl.get("implementation") or {})
            if implementation:
                spec["_implementation"] = implementation
            explanation = deps.human_review_explanation(
                "needs_implementer", {"reason": impl.get("reason")}
            )
            record["stages"]["P6"] = {
                "module_id": None,
                "spec_generated": True,
                "auto_implemented": False,
                "auto_impl_reason": str(impl.get("reason", ""))[:240],
                "implementation": implementation,
                "human_review": explanation,
                "spec_path": str(spec.get("_path", "")),
                "note": "ModuleSpec generated; capable implementer required",
            }
            decision = deps.needs_implementer(
                claim,
                impl.get("reason"),
                record,
                run_log,
                metrics={"implementation": implementation},
                review=explanation,
            )
            return self._terminal(decision, generated_specs, spec)

        auto_impl = dict(impl.get("auto_impl") or {})
        record["stages"]["P6"] = {
            "module_id": None,
            "spec_generated": True,
            "auto_implemented": False,
            "auto_impl_reason": str(impl.get("reason", ""))[:140],
            **({"auto_impl": auto_impl} if auto_impl else {}),
            "spec_path": str(spec.get("_path", "")),
            "note": "ModuleSpec generated; auto-impl declined -> pending operator",
        }
        deps.append_operational_jsonl(
            deps.review_queue,
            {
                "type": "module_spec",
                "queued_at": deps.now(),
                "status": "pending",
                "proposal_id": f"{claim.claim_id}-spec",
                "name": deps.short_name(claim),
                "claim_id": claim.claim_id,
                "strategy_class": cls,
                "spec_path": str(spec.get("_path", "")),
                "statement": claim.statement,
                "meaning": claim.mechanism,
                **({"auto_impl": auto_impl} if auto_impl else {}),
            },
        )
        decision = deps.skip(
            claim,
            "module_unavailable",
            "spec generated; auto-impl declined ("
            + str(impl.get("reason", ""))[:60]
            + "); awaiting operator",
            record,
            run_log,
        )
        return self._terminal(decision, generated_specs, spec)

    @staticmethod
    def _ready(module: Any, spec: dict | None, specs: list[dict]) -> ReconstructionResult:
        return ReconstructionResult(
            ReconstructionControl.READY_FOR_BACKTEST,
            module=module,
            spec=spec,
            generated_specs=tuple(specs),
        )

    @staticmethod
    def _terminal(decision: Any, specs: list[dict], spec: dict | None) -> ReconstructionResult:
        return ReconstructionResult(
            ReconstructionControl.TERMINAL,
            spec=spec,
            generated_specs=tuple(specs),
            decision=decision,
        )

    @staticmethod
    def _successful_stage(impl: dict, spec: dict) -> dict:
        note = "spec auto-implemented + validated on the live bundle; backtesting"
        for flag, flag_note in _DETERMINISTIC_NOTES:
            if impl.get(flag):
                note = flag_note
                break
        return {
            "module_id": impl["module_id"],
            "spec_generated": True,
            "auto_implemented": not any(
                impl.get(flag) for flag in _DETERMINISTIC_STAGE_FLAGS
            ),
            # Keep pre-Slice-1 records byte-identical: this additive flag is
            # recorded only for the frozen-portfolio executor it describes.
            **{
                flag: bool(impl.get(flag))
                for flag in _DETERMINISTIC_STAGE_FLAGS
                if flag != "deterministic_frozen_portfolio" or impl.get(flag)
            },
            "spec_path": str(spec.get("_path", "")),
            "validation": impl.get("validation", {}),
            **({"auto_impl": impl.get("auto_impl")} if impl.get("auto_impl") else {}),
            **({"implementation": impl.get("implementation")}
               if impl.get("implementation") else {}),
            "note": note,
        }
