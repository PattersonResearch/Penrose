"""Normal successful-run finalization for :func:`pipeline.run.run_source`."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from ...failures import EngineInvariantError


@dataclass(frozen=True)
class RunFinalizerDeps:
    """Call-time dependencies for the normal end-of-run commit sequence."""

    progress: Callable[..., None]
    propose_principle: Callable[[list], Any]
    append_operational_jsonl: Callable[[Any, dict], None]
    now: Callable[[], str]
    write_report: Callable[..., Any]
    write_live: Callable[..., None]
    supersede_decisions: Callable[..., int]
    finalize_audit_run: Callable[..., None]
    emit_receipts_safe: Callable[..., None]
    record_processed_source: Callable[[str, Any, str], None]
    archive_normalized_claims_safe: Callable[[Any, list], None]
    finish_offdomain: Callable[[Any, str, dict, dict], dict]
    review_queue: Any
    runs_log: Any


class RunFinalizer:
    """Commit a normally completed source in the legacy order.

    Early-return finalizers and claim-loop cleanup deliberately remain owned by
    the orchestrator.  This service adds no transaction, rollback, or exception
    boundary: hard and soft failures are exactly those of its injected writers.
    """

    def __init__(self, deps: RunFinalizerDeps):
        self._deps = deps

    def finalize_idempotent(
        self,
        *,
        source_archive_info: Any,
        normalized_claims: list,
        audit_log: Any,
        audit_path: Any,
        run_log: dict,
        source_id: str,
        paper_path: Any,
        text_sha256: str,
    ) -> dict:
        """Finalize an unchanged source in its established durability order."""
        deps = self._deps
        deps.archive_normalized_claims_safe(source_archive_info, normalized_claims)
        deps.finalize_audit_run(audit_log, audit_path, run_log, [])
        deps.append_operational_jsonl(deps.runs_log, run_log)
        deps.record_processed_source(source_id, paper_path, text_sha256)
        deps.progress(None)
        return run_log

    def finalize_offdomain(
        self,
        *,
        source_archive_info: Any,
        source: Any,
        source_id: str,
        relevance: dict,
        run_log: dict,
        audit_log: Any,
        audit_path: Any,
        paper_path: Any,
    ) -> dict:
        """Finalize an off-domain source, preserving its progress-before-report order."""
        deps = self._deps
        deps.archive_normalized_claims_safe(source_archive_info, [])
        deps.progress(None)
        out = deps.finish_offdomain(source, source_id, relevance, run_log)
        deps.finalize_audit_run(audit_log, audit_path, run_log, [])
        deps.append_operational_jsonl(deps.runs_log, run_log)
        deps.record_processed_source(source_id, paper_path, source.text_sha256)
        return out

    def finalize_zero_claim(
        self,
        *,
        source_archive_info: Any,
        audit_log: Any,
        audit_path: Any,
        run_log: dict,
        source_id: str,
        paper_path: Any,
        text_sha256: str,
    ) -> dict:
        """Finalize a zero-claim source after any loud error is already durable."""
        deps = self._deps
        deps.archive_normalized_claims_safe(source_archive_info, [])
        deps.finalize_audit_run(audit_log, audit_path, run_log, [])
        deps.append_operational_jsonl(deps.runs_log, run_log)
        deps.record_processed_source(source_id, paper_path, text_sha256)
        deps.progress(None)
        return run_log

    @staticmethod
    def _principle_eligible(decision: Any) -> bool:
        if decision.verdict == "duplicate":
            return False
        metrics = getattr(decision, "metrics", {}) or {}
        if (
            metrics.get("fidelity_suspect")
            or metrics.get("fidelity_unverified")
            or metrics.get("verifier_degraded")
            or metrics.get("independence_required_unmet")
        ):
            return False
        if decision.verdict == "kill" and metrics.get("replicated_in_sample") is False:
            return False
        return True

    def finalize(
        self,
        *,
        claims: list,
        decisions: list,
        run_log: dict,
        specs_generated: list[dict],
        source: Any,
        source_id: str,
        paper_title: str,
        run_id: str,
        paper_path: Any,
        provenance: dict,
        bundle: Any,
        audit_log: Any,
        audit_path: Any,
        cost_frac: float | None,
        synthetic: bool,
        p2_mode: str,
        use_llm: bool,
        supersede_claim_ids: frozenset[str] | None = None,
    ) -> dict:
        deps = self._deps

        decision_claim_ids = [
            str(decision.claim_id)
            for decision in decisions
            if hasattr(decision, "claim_id")
        ]
        if len(decision_claim_ids) != len(set(decision_claim_ids)):
            raise EngineInvariantError(
                "run finalization received more than one decision for a claim"
            )
        claim_order = {
            getattr(claim, "claim_id", ""): index
            for index, claim in enumerate(claims)
        }
        decisions.sort(
            key=lambda decision: claim_order.get(
                getattr(decision, "claim_id", ""), len(claim_order)
            )
        )

        deps.progress("finalize", paper=paper_title)
        trustworthy = [
            decision for decision in decisions
            if self._principle_eligible(decision)
        ]
        principle = deps.propose_principle(trustworthy)
        run_log["principle_proposed"] = asdict(principle) if principle else None
        if principle:
            deps.append_operational_jsonl(
                deps.review_queue,
                {"type": "principle", "queued_at": deps.now(), **asdict(principle)},
            )

        run_log["specs_generated"] = len(specs_generated)
        run_log["claims_extracted"] = len(claims)
        run_log["decisions"] = []
        for decision in decisions:
            if not hasattr(decision, "claim_id"):
                continue
            row = {
                "claim_id": decision.claim_id,
                "verdict": decision.verdict,
                "execution_evidence": getattr(
                    decision, "execution_evidence", "modeled"
                ),
                "kill_reason": getattr(decision, "kill_reason", None),
            }
            # Synthesis freezes this decision as the confirmation power contract.
            # Preserve measured discovery Sharpe rather than making a watch survivor
            # look effect-free at the confirmation firewall.
            metrics = getattr(decision, "metrics", {}) or {}
            for key in ("holdout_sharpe", "oos_sharpe", "full_sharpe"):
                if metrics.get(key) is not None:
                    row[key] = metrics[key]
            if decision.verdict == "duplicate":
                row["inform"] = getattr(decision, "rationale", "")
            run_log["decisions"].append(row)
        run_log["decision_metrics"] = {
            decision.claim_id: {
                "resolution": (getattr(decision, "metrics", {}) or {}).get("resolution")
            }
            for decision in decisions
            if hasattr(decision, "claim_id")
        }

        report_path = deps.write_report(
            source_id, source.title, claims, decisions, provenance, principle
        )
        run_log["report"] = str(report_path)
        run_log["provenance"] = provenance
        deps.write_live(
            source.title,
            source_id,
            decisions,
            provenance,
            principle,
            synthetic,
            specs_generated,
            p2_mode,
            use_llm,
            source_archive=run_log.get("source_archive"),
        )
        duplicate_claim_ids = {
            str(decision.claim_id) for decision in decisions
            if hasattr(decision, "claim_id") and decision.verdict == "duplicate"
        }
        if duplicate_claim_ids:
            adjudicated_claim_ids = frozenset(
                str(decision.claim_id) for decision in decisions
                if hasattr(decision, "claim_id") and decision.verdict != "duplicate"
            )
            if supersede_claim_ids is not None:
                adjudicated_claim_ids &= supersede_claim_ids
            # Duplicate is a terminal provenance row, not a re-adjudication:
            # recording it must never supersede the prior decision it references.
            superseded = deps.supersede_decisions(
                source_id, run_id, adjudicated_claim_ids
            )
        elif supersede_claim_ids is None:
            superseded = deps.supersede_decisions(source_id, run_id)
        else:
            superseded = deps.supersede_decisions(
                source_id, run_id, supersede_claim_ids
            )
        run_log["idempotency"]["superseded_decisions"] = superseded
        deps.finalize_audit_run(audit_log, audit_path, run_log, decisions)
        deps.emit_receipts_safe(
            claims=claims,
            decisions=decisions,
            run_log=run_log,
            specs_generated=specs_generated,
            source=source,
            provenance=provenance,
            bundle=bundle,
            audit_log=audit_log,
            cost_frac=cost_frac,
        )
        deps.append_operational_jsonl(deps.runs_log, run_log)
        deps.record_processed_source(source_id, paper_path, source.text_sha256)
        deps.progress(None)
        return run_log
