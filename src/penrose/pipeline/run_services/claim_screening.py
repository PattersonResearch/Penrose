"""Pre-reconstruction P3-P5 screening shared by serial and parallel paths."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ClaimScreeningDeps:
    classify_claim: Callable[[Any], dict]
    classify_claim_stub: Callable[[Any], dict]
    p3_engine_error: Callable[[Any, BaseException, dict, dict], Any]
    p3_terminal_outcome: Callable[[Any, dict, bool, dict, dict], Any | None]
    claim_kind_routing: Callable[..., dict | None]
    needs_kind_review: Callable[[Any, dict, dict, dict], Any]
    authoritative_claim_type: Callable[..., str]
    fee_curve: Callable[..., dict]
    dedup: Callable[[Any, Any], dict]
    duplicate: Callable[[Any, Any, Any, Any, dict, dict], Any]
    reject: Callable[[Any, str, Any, Any, bool, dict, dict], Any]


class ClaimScreening:
    """Apply the existing P3, P4, and P5 gates in their original order."""

    def __init__(self, deps: ClaimScreeningDeps):
        self._deps = deps

    def screen(
        self,
        *,
        claim: Any,
        source: Any,
        reader: Any,
        use_llm: bool,
        synthetic: bool,
        record: dict,
        run_log: dict,
    ) -> Any | None:
        # Strategy claims retain the legacy P3-P5 path exactly. Only explicitly
        # non-strategy kinds pay this routing check, and held claims stop before
        # any classifier, spec generation, module selection, or backtest work.
        if getattr(claim, "claim_kind", "strategy") != "strategy":
            kind_routing = self._deps.claim_kind_routing(claim, source=source)
            if kind_routing is not None:
                if kind_routing.get("action") == "reconcile_confident_trading_strategy":
                    self._reconcile_confident_trading_strategy(
                        claim, kind_routing, record
                    )
                else:
                    return self._deps.needs_kind_review(
                        claim, kind_routing, record, run_log
                    )

        try:
            p3 = (
                self._deps.classify_claim(claim)
                if use_llm
                else self._deps.classify_claim_stub(claim)
            )
        except Exception as exc:  # noqa: BLE001 - preserve per-claim engine-error routing
            return self._deps.p3_engine_error(claim, exc, record, run_log)
        record["stages"]["P3"] = p3
        outcome = self._deps.p3_terminal_outcome(
            claim, p3, synthetic, record, run_log
        )
        if outcome is not None:
            return outcome

        self._deps.authoritative_claim_type(claim, source=source)
        p4 = self._deps.fee_curve(claim, expected_edge=claim.expected_edge)
        record["stages"]["P4"] = p4
        if p4["killed"]:
            return self._deps.reject(
                claim,
                "rejected_infeasible",
                p4["reason"],
                p4["note"],
                synthetic,
                record,
                run_log,
            )

        p5 = self._deps.dedup(claim, reader)
        record["stages"]["P5"] = p5
        if p5.get("duplicate"):
            return self._deps.duplicate(
                claim, p5.get("prior"), p5.get("mode"), p5, record, run_log
            )
        return None

    @staticmethod
    def _reconcile_confident_trading_strategy(
        claim: Any, routing: dict, record: dict
    ) -> None:
        """Adopt the one high-confidence strategy signature P3 authorizes.

        This is deliberately not a generic kind conflict resolver.  The routing
        seam only emits this action after its existing
        ``confident_strategy_signature`` check and only for the generic
        ``trading_strategy`` type.  Keeping the audit payload on the Claim lets
        every later terminal decision carry the same evidence in its metrics.
        """
        from_kind = str(getattr(claim, "claim_kind", "") or "")
        from_type = str(getattr(claim, "resolved_claim_type", "") or "")
        to_type = str(routing.get("claim_type") or "trading_strategy")
        reconciliation = {
            "from": {"claim_kind": from_kind, "claim_type": from_type or None},
            "to": {"claim_kind": "strategy", "claim_type": to_type},
            "confidence_signal": str(
                routing.get("confidence_signal") or "confident_strategy_signature"
            ),
            "reason": str(routing.get("reason") or "")[:300],
        }
        claim.claim_kind = "strategy"
        # ``resolved_claim_type`` is the pipeline's canonical fine-grained
        # claim_type seam; overwrite any stale coarse-route value explicitly.
        claim.resolved_claim_type = to_type
        claim.kind_auto_reconciliation = reconciliation
        record["stages"]["P3_kind_reconciliation"] = reconciliation
