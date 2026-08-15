"""Per-claim decision and analysis artifact commits for :func:`run_source`."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ArtifactCommitDeps:
    """Call-time dependencies that preserve the orchestrator's writer seams."""

    visible_inputs: Callable[..., dict]
    analyze_explanations: Callable[..., list]
    queue_and_log: Callable[..., None]
    render_chart: Callable[..., Any]
    stamp_epoch: Callable[[dict], Any]
    append_scientific_jsonl: Callable[[Any, dict], None]
    extract_concept: Callable[..., dict | None]
    data_domain: Callable[[Any], str]
    short_name: Callable[[Any], str]
    now: Callable[[], str]
    analysis_index: Any
    visible_frac: float


class ArtifactCommitter:
    """Commit one successful claim's artifacts in the legacy write order.

    The append functions are supplied by the caller deliberately: in parallel
    runs they buffer into the caller-owned deferral scope, while serial runs
    write immediately.  This service neither opens nor flushes that scope.
    """

    def __init__(self, deps: ArtifactCommitDeps):
        self._deps = deps

    def commit(
        self,
        *,
        claim: Any,
        decision: Any,
        backtest: dict,
        module_result: dict,
        bundle: Any,
        record: dict,
        run_log: dict,
        append_decision: Callable[[Any], None],
        source_id: str,
        source_title: str,
        family: str,
        structured_family: Any,
        provenance: dict,
        datasets: list[str],
        synthetic: bool,
        use_llm: bool,
    ) -> None:
        deps = self._deps

        # Scientist depth is advisory and fail-soft: it refines the concept but
        # cannot alter P8 or prevent the decision artifacts from being written.
        try:
            inputs = deps.visible_inputs(
                module_result["net"],
                market=module_result.get("market_returns"),
                momentum=module_result.get("momentum_proxy"),
                simpler_net=module_result.get("simpler_net"),
                visible_frac=deps.visible_frac,
            )
            competing = deps.analyze_explanations(
                inputs["net"],
                module_result["bars_per_year"],
                market=inputs["market"],
                momentum=inputs["momentum"],
                crisis_windows=module_result.get("crisis_windows"),
                simpler_net=inputs["simpler_net"],
            )
        except Exception:  # noqa: BLE001 - preserve advisory failure boundary
            competing = []
        record["competing_explanations"] = competing

        p6 = (record.get("stages") or {}).get("P6") or {}
        implementation = p6.get("implementation") if isinstance(p6, dict) else None
        if isinstance(implementation, dict):
            decision.metrics["implementation"] = implementation
        reconciliation = (
            (record.get("stages") or {}).get("P7_spec_reconciliation")
            if isinstance(record.get("stages"), dict)
            else None
        )
        if isinstance(reconciliation, dict):
            decision.metrics["P7_spec_reconciliation"] = copy.deepcopy(
                reconciliation
            )

        append_decision(decision)
        if getattr(decision, "evidence_type", None) == "constraint:cost":
            setattr(decision, "constraint_family", family)
            setattr(decision, "constraint_direction", "positive")
        deps.queue_and_log(claim, decision, run_log, record)
        chart = deps.render_chart(
            claim.claim_id,
            deps.short_name(claim),
            module_result["net"],
            backtest,
            decision.verdict,
        )
        analysis_record = {
            "claim_id": claim.claim_id,
            "source_id": source_id,
            "source_title": source_title,
            "statement": claim.statement[:240],
            "mechanism": claim.mechanism,
            "verdict": decision.verdict,
            "execution_evidence": getattr(decision, "execution_evidence", "modeled"),
            "kill_reason": decision.kill_reason,
            "metrics": {
                key: backtest.get(key)
                for key in (
                    "dsr",
                    "psr",
                    "oos_sharpe",
                    "n_trades",
                    "n_oos",
                    "three_fold",
                    "regime",
                    "capacity_usd",
                    "edge_t",
                )
            } | (
                {"n_trials": backtest["n_trials"]}
                if backtest.get("n_trials") is not None
                else {}
            ),
            "fidelity": decision.metrics.get("fidelity"),
            "fidelity_provenance": decision.metrics.get("fidelity_provenance"),
            "competing_explanations": competing,
            "data_provenance": {
                **(getattr(claim, "data_provenance", {}) or {}),
                "data_domain": deps.data_domain(claim),
                "strategy_family": family,
                "strategy_family_structured": structured_family,
                "datasets": datasets,
                "periods": (
                    [
                        {
                            "start": str(bundle.requested_window[0]),
                            "end": str(bundle.requested_window[1]),
                        }
                    ]
                    if getattr(bundle, "requested_window", None)
                    else []
                ),
                "fallback_substitutions": list(
                    getattr(bundle, "fallback_substitutions", [])
                ),
                "bundle": provenance,
            },
            "source_type": claim.source_type,
            "declared_regime": claim.declared_regime,
            "synthetic": synthetic,
            "chart": chart,
            "run_at": deps.now(),
        }
        if isinstance(reconciliation, dict):
            analysis_record["P7_spec_reconciliation"] = copy.deepcopy(
                reconciliation
            )
        deps.stamp_epoch(analysis_record)
        deps.append_scientific_jsonl(deps.analysis_index, analysis_record)

        # Concept extraction has no path back into the verdict and cannot abort
        # a source.  Preserve the original bounded diagnostic on failure.
        try:
            concept = deps.extract_concept(analysis_record, use_llm=bool(use_llm))
            if concept:
                record["concept_id"] = concept["concept_id"]
        except Exception as exc:  # noqa: BLE001 - preserve fail-soft WP1 seam
            record["concept_error"] = f"{type(exc).__name__}: {exc}"[:160]
