"""P8 verdict and post-holdout fidelity evaluation without artifact commits."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from ... import config
from ...failures import EngineInvariantError


class VerdictControl(Enum):
    READY_FOR_COMMIT = "ready_for_commit"
    TERMINAL = "terminal"


@dataclass(frozen=True)
class VerdictResult:
    """Typed result for P8 readiness or its existing engine-error route."""

    control: VerdictControl
    decision: Any | None
    holdout: dict
    synthetic: bool
    fidelity_rejection: dict | None = None
    error: BaseException | None = None

    def __post_init__(self) -> None:
        if self.control is VerdictControl.READY_FOR_COMMIT:
            if self.decision is None or self.error is not None:
                raise ValueError("ready verdict requires a decision and no error")
        elif self.error is None or self.decision is not None:
            raise ValueError("terminal verdict requires an error and no decision")


@dataclass(frozen=True)
class VerdictDeps:
    p8_verdict: Callable[..., Any]
    attach_parameter_fragility: Callable[..., bool]
    attach_frozen_portfolio_battery: Callable[..., bool]
    holdout_lock: Any
    consult_holdout: Callable[..., tuple[Any, dict]]
    corpus_isolation: Callable[..., dict]
    progress: Callable[..., None]
    short_name: Callable[[Any], str]
    timed_stage_call: Callable[..., dict]
    assess_fidelity: Callable[..., dict]
    proxy_provisional: Callable[..., Any]
    fidelity_check: bool
    fidelity_kill_confidence: float


class VerdictService:
    """Apply P8, the holdout seam, and the post-holdout fidelity cap."""

    def __init__(self, deps: VerdictDeps):
        self._deps = deps

    @staticmethod
    def _assert_nonincreasing_reverdict(first: Any, second: Any) -> None:
        lattice = {
            "kill": 0,
            "portfolio_underdetermined_as_stated": 1,
            "reproduces_as_stated": 2,
            "watch": 3,
            "research-supported": 4,
        }
        before, after = getattr(first, "verdict", None), getattr(second, "verdict", None)
        if before not in lattice or after not in lattice or lattice[after] > lattice[before]:
            raise EngineInvariantError(
                f"P8 re-verdict attempted to rescue {before!r} to {after!r}"
            )

    def evaluate(
        self,
        *,
        claim: Any,
        backtest: dict,
        module_result: dict,
        module: Any,
        bundle: Any,
        spec: dict | None,
        record: dict,
        run_log: dict,
        reader: Any,
        cost_frac: float,
        bundle_synthetic: bool,
        is_auto: bool,
        use_llm: bool,
        paper_title: str,
        claim_i: int,
        claim_n: int,
    ) -> VerdictResult:
        deps = self._deps
        synthetic = (
            bundle_synthetic if is_auto else bundle.accessed_synthetic()
        )
        holdout: dict = {}
        try:
            decision = deps.p8_verdict(
                claim, backtest, holdout, synthetic, module=module,
            )
            attached_fragility = deps.attach_parameter_fragility(
                backtest,
                module,
                bundle,
                claim,
                cost_frac,
                spec,
                decision,
            )
            attached_battery = deps.attach_frozen_portfolio_battery(
                backtest, module, bundle, claim, cost_frac, spec, decision,
            )
            if attached_fragility or attached_battery:
                first = decision
                decision = deps.p8_verdict(
                    claim, backtest, holdout, synthetic, module=module,
                )
                self._assert_nonincreasing_reverdict(first, decision)
            with deps.holdout_lock:
                decision, holdout = deps.consult_holdout(
                    claim,
                    backtest,
                    module_result,
                    decision,
                    synthetic,
                    module=module,
                )
            decision.metrics["corpus_isolation"] = deps.corpus_isolation(claim, reader)
            convergence_stage = record.get("stages", {}).get("P6_convergence")
            if isinstance(convergence_stage, dict) and isinstance(
                    convergence_stage.get("convergence_gap"), dict):
                decision.metrics["convergence_gap"] = copy.deepcopy(
                    convergence_stage["convergence_gap"]
                )
        except Exception as exc:  # noqa: BLE001 - preserve existing per-claim boundary
            return VerdictResult(
                VerdictControl.TERMINAL,
                decision=None,
                holdout={},
                synthetic=synthetic,
                error=exc,
            )

        record["stages"]["holdout"] = holdout
        fidelity_rejection = None
        if use_llm and deps.fidelity_check:
            deps.progress(
                "evaluate",
                detail=f"fidelity check: {deps.short_name(claim)}",
                paper=paper_title,
                claim_i=claim_i,
                claim_n=claim_n,
            )
            try:
                module_code = Path(
                    getattr(module, "__file__", "") or ""
                ).read_text()
            except Exception:  # noqa: BLE001 - preserve fidelity fallback
                module_code = ""
            fidelity = deps.timed_stage_call(
                record,
                "P6_fidelity",
                deps.assess_fidelity,
                claim,
                module_code,
                spec,
            )
            verifier_degraded = bool(fidelity.get("verifier_degraded", False))
            independence_required_unmet = bool(
                fidelity.get("independence_required_unmet", False)
            )
            check_was_independent = bool(fidelity.get("independent_verifier", False))
            if verifier_degraded or independence_required_unmet:
                fidelity = dict(fidelity)
                fidelity["verified"] = False
                fidelity["independent_verifier"] = False
            backtest["fidelity"] = fidelity
            decision.metrics["fidelity"] = fidelity
            decision.metrics["independent_verifier"] = bool(
                fidelity.get("independent_verifier", False)
            ) and not verifier_degraded and not independence_required_unmet
            decision.metrics["verifier_degraded"] = verifier_degraded
            decision.metrics["independence_required_unmet"] = independence_required_unmet
            if (
                config.REQUIRE_INDEPENDENT_VERIFIER
                and config.WAIVE_VERIFIER_INDEPENDENCE
                and not check_was_independent
            ):
                decision.metrics["verifier_independence"] = "waived"
            if fidelity.get("checked") is False:
                decision.metrics["fidelity_provenance"] = "unknown"
            else:
                base_provenance = decision.metrics.get(
                    "fidelity_provenance", "unknown"
                )
                decision.metrics["fidelity_provenance"] = (
                    f"{base_provenance}; independent_verifier="
                    f"{str(decision.metrics['independent_verifier']).lower()}"
                )
            if (
                not fidelity.get("verified", False)
                or verifier_degraded
                or independence_required_unmet
            ):
                decision.metrics["fidelity_unverified"] = True
                decision.rationale += (
                    f". FIDELITY UNVERIFIED: "
                    f"{fidelity.get('note', 'inconclusive')}."
                )
                if decision.verdict == "research-supported":
                    decision.verdict = "watch"
                    decision.rationale += " Strongest verdict withheld."
            if (
                not fidelity.get("faithful", False)
                and fidelity.get("confidence", 0)
                >= deps.fidelity_kill_confidence
            ):
                fidelity_rejection = fidelity
                decision.metrics["fidelity_suspect"] = True
                decision.metrics["original_verdict"] = decision.verdict
                decision.verdict = "cannot_replicate"
                decision.kill_reason = "unfaithful_module"
                decision.rationale += (
                    ". CANNOT_REPLICATE — module unfaithful to the claim "
                    f"(conf {fidelity['confidence']:.2f}): "
                    f"{fidelity.get('note', '')}"
                )

        convergence_stage = record.get("stages", {}).get("P6_convergence")
        proxy_required = (
            isinstance(convergence_stage, dict)
            and convergence_stage.get("proxy_provisional_required") is True
            and isinstance(convergence_stage.get("convergence_gap"), dict)
            and self._proxy_bound(spec)
        )
        if proxy_required:
            execution_evidence = getattr(decision, "execution_evidence", "modeled")
            decision = deps.proxy_provisional(
                claim,
                {
                    "would_be_verdict": decision.verdict,
                    "kill_reason": decision.kill_reason,
                    "metrics": copy.deepcopy(decision.metrics),
                    "execution_evidence": execution_evidence,
                },
                convergence_stage["convergence_gap"],
                record,
                run_log,
                persist=False,
            )
        else:
            record["stages"]["P8"] = {
                "verdict": decision.verdict,
                "execution_evidence": getattr(
                    decision, "execution_evidence", "modeled"
                ),
                "kill_reason": decision.kill_reason,
                "rationale": decision.rationale,
            }
        return VerdictResult(
            VerdictControl.READY_FOR_COMMIT,
            decision=decision,
            holdout=holdout,
            synthetic=synthetic,
            fidelity_rejection=fidelity_rejection,
        )

    @staticmethod
    def _proxy_bound(spec: dict | None) -> bool:
        resolution = spec.get("data_binding_resolution") if isinstance(spec, dict) else None
        return isinstance(resolution, dict) and any(
            isinstance(binding, dict)
            and binding.get("outcome") == "proxy_candidate"
            for binding in (resolution.get("bindings") or [])
        )
