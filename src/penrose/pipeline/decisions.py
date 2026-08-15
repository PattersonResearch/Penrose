"""Terminal verdict construction and append-only scientific-ledger persistence.

``decisions.jsonl`` is append-only and BYTE_INVARIANT. A persisted decision row
is never mutated in place; corrections are appended as supersession markers via
``_supersede_decision_rows``. The writer preserves exact byte serialization.
"""
from __future__ import annotations

import json
import copy
import re
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .. import config, constraint_ledger
from .. import semantics
from .. import storage
from ..brain import default_revisit_at
from ..corpus_epoch_meta import stamp_epoch
from ..failures import ArtifactWriteFailure, redact_operator_detail
from ..strategy_family import normalize_strategy_family
from . import extract
from .human_review import human_review_explanation
from . import run_cohorts
from .run_data_requests import _parse_missing_series


_JSONL_DEFER = threading.local()
_JSONL_WRITE_LOCK = threading.Lock()
_SCREENING_REJECTION_VERDICTS = frozenset({
    "rejected_unfalsifiable",
    "rejected_infeasible",
})


def _run_helper(name):
    """Resolve a shared low-level helper through the legacy run-module seam."""
    def dispatch(*args, **kwargs):
        from . import run as run_module

        return getattr(run_module, name)(*args, **kwargs)

    return dispatch


_append_operational_jsonl = _run_helper("_append_operational_jsonl")
_emit_trace = _run_helper("_emit_trace")
_now = _run_helper("_now")
_short_name = _run_helper("_short_name")
_family = _run_helper("_family")


def _append_scientific_jsonl(path, obj) -> None:
    """Append one scientific row with legacy bytes and strict JSONL framing."""
    deferred = getattr(_JSONL_DEFER, "events", None)
    if deferred is not None:
        deferred.append((Path(path), obj))
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, default=str) + "\n").encode("utf-8")
    try:
        with _JSONL_WRITE_LOCK:
            storage.locked_append(
                path,
                serialized=payload,
                require_clean_jsonl_tail=True,
            )
    except ArtifactWriteFailure:
        raise


def _p3_engine_error(claim, err: BaseException, rec, run_log):
    run_log["degraded_llm"] = True
    rec["degraded_llm"] = True
    stage = "P3 LLM transient failure" if semantics.is_transient_provider_failure(err) else "P3 LLM failure"
    safe_error = redact_operator_detail(f"{type(err).__name__}: {err}")
    print(f"[penrose] {stage} for {claim.claim_id}: {safe_error}",
          file=sys.stderr)
    return _engine_error(claim, stage, err, rec, run_log)


def _decision_row_source_id(row: dict) -> str:
    source_id = str(row.get("source_id") or "")
    if source_id:
        return source_id
    claim_id = str(row.get("claim_id") or "")
    m = re.match(r"^(.+)-c\d+(?:$|-)", claim_id)
    return m.group(1) if m else ""


@contextmanager
def _legacy_scientific_artifact_lock(path: Path):
    """Use shared storage while preserving this writer's raw OSError boundary."""
    try:
        with storage.artifact_lock(path):
            yield
    except ArtifactWriteFailure as exc:
        if isinstance(exc.cause, OSError):
            raise exc.cause from None
        raise


def _supersede_decision_rows(
    source_id: str,
    run_id: str,
    claim_ids: set[str] | frozenset[str] | None = None,
) -> int:
    """Append supersession markers; never rewrite decision history.

    ``claim_ids`` limits a truncated run to claims it actually attempted. See
    ``docs/adr/0001-append-only-decision-supersession.md``.
    """
    path = config.DECISIONS_LOG
    if not path.exists():
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    marked = 0
    with _legacy_scientific_artifact_lock(path):
        rows: list[dict] = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # unparseable lines are left alone; never touched, never lost

        # Latest known state per identity (decision_id, falling back to claim_id for
        # legacy rows lacking one) -- so a decision that already has a fresher row in the
        # file (this run's own re-verdict, or an earlier marker) is never re-marked.
        latest: dict[str, dict] = {}
        order: list[str] = []
        for row in rows:
            ident = str(row.get("decision_id") or row.get("claim_id") or "")
            if not ident:
                continue
            if ident not in latest:
                order.append(ident)
            latest[ident] = row

        to_mark: list[dict] = []
        for ident in order:
            row = latest[ident]
            if _decision_row_source_id(row) != source_id:
                continue
            if claim_ids is not None and str(row.get("claim_id") or "") not in claim_ids:
                continue
            if row.get("run_id") == run_id:
                continue  # this run's own row -- nothing to supersede
            if row.get("verdict") == "superseded":
                continue  # already marked; do not re-mark
            to_mark.append(row)

        if to_mark:
            now = _now()
            lines_to_append = []
            for row in to_mark:
                marker = dict(row)
                marker["verdict"] = "superseded"
                marker["kill_reason"] = None
                marker["prior_verdict"] = row.get("verdict")
                marker["prior_run_id"] = row.get("run_id")
                marker["rationale"] = (
                    f"superseded by run {run_id} for source {source_id}; the prior decision "
                    f"row (verdict={row.get('verdict')!r}) is preserved above, never deleted"
                )
                marker["run_id"] = run_id
                marker["superseded_by_run_id"] = run_id
                marker["type"] = "supersession_marker"
                marker["logged_at"] = now
                lines_to_append.append(json.dumps(marker, default=str))
                marked += 1
            # APPEND ONLY -- never rewrite the physical decision ledger. The
            # storage lock is deliberately reentrant for this same-thread,
            # same-artifact nested append.
            payload = ("\n".join(lines_to_append) + "\n").encode("utf-8")
            storage.locked_append(
                path,
                serialized=payload,
                require_clean_jsonl_tail=True,
            )
    return marked


def _screening_rejection(claim, verdict, reason, note, synthetic, rec, run_log):
    """Record a terminal pre-backtest screening outcome without minting a kill."""
    from ..brain import Decision
    if verdict not in _SCREENING_REJECTION_VERDICTS:
        raise ValueError(f"unsupported screening rejection verdict: {verdict!r}")
    dec = Decision(decision_id=f"{claim.claim_id}-d1", claim_id=claim.claim_id,
                   verdict=verdict, kill_reason=reason,
                   rationale=(note or "") + (" (synthetic signal)" if synthetic else ""),
                   metrics={"synthetic_signal": synthetic})
    if verdict == "rejected_infeasible":
        p4 = ((rec.get("stages") or {}).get("P4") or {})
        configured = p4.get("configured_cost_frac")
        if configured is None:
            configured = config.VOL_TRADE_COST["deribit_roundtrip_bps_of_vega"] / 1e4
        breakeven = p4.get("breakeven_cost_frac")
        if breakeven is None:
            breakeven = getattr(claim, "expected_edge", None)
        margin = p4.get("margin")
        if margin is None and breakeven is not None and configured:
            margin = round(float(breakeven) / float(configured), 4)
        constraint_ledger.stamp_estimated_constraint(
            dec,
            breakeven_cost_frac=breakeven,
            configured_cost_frac=configured,
            margin=margin,
        )
        setattr(dec, "constraint_family", _family(claim, None))
        setattr(dec, "constraint_direction", "positive")
    rec["stages"]["P8"] = {"verdict": verdict, "kill_reason": reason}
    run_log["claims"].append(rec)
    _queue_and_log(claim, dec, run_log, rec)
    return dec


def _p3_inconsistent_needs_review(claim, p3, rec, run_log):
    """Fail soft when P3's terminal route contradicts its own rationale."""
    snippet = extract.p3_inconsistency_snippet(p3)
    reason = (
        "P3 internally inconsistent: returned unfalsifiable while its own rationale "
        "affirmed testability"
    )
    why = (
        "P3 returned unfalsifiable but its own rationale asserts the claim is testable "
        f"(\"{snippet}\"); routed to needs_review for human adjudication rather than "
        "an unsafe terminal rejection."
    )
    review = {
        "what": "P3 returned an internally inconsistent unfalsifiable classification.",
        "why": why,
        "action": (
            "Human-adjudicate the P3 classification; retain the terminal rejection if the claim "
            "is genuinely unfalsifiable, or correct the classification and re-run if it is testable."
        ),
    }
    return _needs_review(
        claim,
        reason,
        rec,
        run_log,
        metrics={
            "p3_route": "unfalsifiable",
            "p3_internally_inconsistent": True,
            "p3_rationale_snippet": snippet,
        },
        review=review,
    )


def _p3_terminal_outcome(claim, p3, synthetic, rec, run_log):
    """Return the existing P3 terminal outcome, or a fail-soft review outcome."""
    if not p3.get("killed"):
        return None
    if extract.p3_is_internally_inconsistent(p3):
        return _p3_inconsistent_needs_review(claim, p3, rec, run_log)
    return _screening_rejection(
        claim,
        "rejected_unfalsifiable",
        p3.get("reason"),
        p3.get("note"),
        synthetic,
        rec,
        run_log,
    )


def _skip(claim, reason, note, rec, run_log):
    """Spec generated, no module yet — awaiting implementation. This is NOT a backtest
    verdict: it is a distinct 'pending_module' state. Logged to the decisions ledger for
    provenance, but deliberately NOT re-queued — the ModuleSpec proposal is the single
    Action Required item for this claim (prevents the duplicate + empty 'watch' entries)."""
    from ..brain import Decision
    dec = Decision(decision_id=f"{claim.claim_id}-d1", claim_id=claim.claim_id,
                   verdict="pending_module", kill_reason=None, rationale=note,
                   metrics={"skip_reason": reason})
    rec["stages"]["P8"] = {"verdict": "pending_module", "skip_reason": reason}
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG,
                  _decision_log_row(dec, claim, run_log))   # log, do NOT queue
    _emit_trace(claim, dec, rec, run_log)
    return dec


def _duplicate(claim, prior, mode, note, rec, run_log):
    """Record terminal duplicate provenance without creating an adjudication."""
    from ..brain import Decision

    prior = prior if isinstance(prior, dict) else {}
    prior_verdict = str(prior.get("verdict") or "unknown")
    prior_id = str(prior.get("decision_id") or "unknown")
    prior_date = str(prior.get("logged_at") or prior.get("date") or "").strip()
    if "T" in prior_date:
        prior_date = prior_date.split("T", 1)[0]
    dated = f", {prior_date}" if prior_date else ""
    similarity = None
    if isinstance(note, dict):
        similarity = note.get("similarity", note.get("best_similarity"))
        note_text = str(note.get("note") or "")
        best_hit = note.get("best_hit")
    else:
        note_text = str(note or "")
        best_hit = None
    mode_text = str(mode or "unknown")
    match_detail = f"Matched dedup mode: {mode_text}"
    if similarity is not None:
        try:
            match_detail += f" (similarity {float(similarity):.4f})"
        except (TypeError, ValueError):
            match_detail += f" (similarity {similarity})"
    rationale = (
        f"already adjudicated -> {prior_verdict} (decision {prior_id}{dated}); "
        f"use --force to re-run. {match_detail}. "
        "Same claim with different data would be a distinct, linked re-adjudication "
        "(planned, not yet implemented)."
    )
    metrics = {
        "prior_decision_id": prior_id,
        "prior_verdict": prior_verdict,
        "dedup_mode": mode_text,
    }
    if prior_date:
        metrics["prior_decision_date"] = prior_date
    if similarity is not None:
        metrics["similarity"] = similarity
    if best_hit:
        metrics["best_hit"] = best_hit
    if prior.get("atom"):
        metrics["prior_atom"] = prior.get("atom")
    if note_text:
        metrics["dedup_note"] = note_text

    dec = Decision(
        decision_id=f"{claim.claim_id}-duplicate",
        claim_id=claim.claim_id,
        verdict="duplicate",
        kill_reason=None,
        rationale=rationale,
        metrics=metrics,
    )
    rec["stages"]["P8"] = {
        "verdict": "duplicate",
        "prior_decision_id": prior_id,
        "prior_verdict": prior_verdict,
        "mode": mode_text,
    }
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    return dec


def _cannot_replicate_unfaithful_spec(claim, spec: dict, fid: dict, rec, run_log):
    """Early fidelity block for a generated spec.

    This is not a statistical verdict and never promotes credibility. It only saves the
    wasted auto-impl/backtest when the refuter has already found a high-confidence
    translation failure in the spec itself.
    """
    from ..brain import Decision

    note = fid.get("note") or "; ".join(fid.get("divergences") or []) or "unfaithful spec"
    dec = Decision(
        decision_id=f"{claim.claim_id}-d1",
        claim_id=claim.claim_id,
        verdict="cannot_replicate",
        kill_reason="unfaithful_spec",
        rationale=(f"CANNOT_REPLICATE — generated ModuleSpec is unfaithful to the claim "
                   f"(conf {float(fid.get('confidence', 0) or 0):.2f}): {str(note)[:240]}"),
        metrics={
            "fidelity": fid,
            "fidelity_suspect": True,
            "independent_verifier": bool(fid.get("independent_verifier", False)),
            "fidelity_provenance": (
                "spec-fidelity; independent_verifier="
                f"{str(bool(fid.get('independent_verifier', False))).lower()}"
            ),
            "spec_path": str(spec.get("_path", "")),
            "claim_type": spec.get("claim_type"),
        },
        revisit_at=None,
    )
    rec["stages"]["P6_pre_fidelity"] = {
        "blocked": True,
        "confidence": fid.get("confidence", 0),
        "divergences": fid.get("divergences", []),
        "spec_path": str(spec.get("_path", "")),
    }
    rec["stages"]["P8"] = {"verdict": "cannot_replicate", "kill_reason": "unfaithful_spec"}
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    return dec


def _needs_data(claim, reason, rec, run_log, auto_fetch_attempted=None):
    """Module returned data_unavailable -> record a structured data REQUEST
    and return a `needs_data` blocker decision. Not a kill (the claim isn't falsified, just
    untestable until the catalog gains the series). Logged, not queued to review — the data
    request itself is the actionable artifact, surfaced via the dashboard data-requests panel."""
    from ..brain import Decision
    structured_requests = rec.get("data_binding_requests") if isinstance(rec, dict) else None
    if isinstance(structured_requests, list) and structured_requests:
        # A catalog-constrained request_new is already canonical structured data.
        # Never reconstruct it from a prose reason, which loses its semantic
        # dimensions and can accidentally turn it into an alias candidate.
        requests = [item for item in structured_requests if isinstance(item, dict)]
        missing = [str(item.get("request_key") or "").strip() for item in requests]
        missing = [item for item in missing if item]
        parse_warning = None
    else:
        parsed_missing = _parse_missing_series(reason)
        missing = list(parsed_missing)
        parse_warning = getattr(parsed_missing, "parse_warning", None)
        requests = []
    attempted = [str(x) for x in (auto_fetch_attempted or []) if str(x)]
    if not missing:
        review_reason = (
            "spec did not name any operationalizable data series; likely a "
            "spec-quality defect, not a data gap"
        )
        metrics = {"missing_series": []}
        if parse_warning:
            metrics["parse_warning"] = parse_warning
        if attempted:
            metrics["auto_fetch_attempted"] = attempted
        return _needs_review(
            claim,
            review_reason,
            rec,
            run_log,
            metrics=metrics,
            review={
                "what": "The generated spec does not identify a sourceable data input.",
                "why": review_reason,
                "action": (
                    "Correct the spec so it names genuine data series and keeps model "
                    "parameters in configuration, then re-run."
                ),
            },
        )
    req = {"request_id": f"{claim.claim_id}-data",
           "claim_id": claim.claim_id,
           "source_id": getattr(claim, "source_id", ""),
           "strategy_class": getattr(claim, "applicable_strategy_class", "") or "",
           "statement": getattr(claim, "statement", "")[:240],
           "missing_series": missing,
           "raw_reason": str(reason or "")[:240],
           "status": "open",
           "requested_at": _now()}
    if parse_warning:
        req["parse_warning"] = parse_warning
    if requests:
        req["structured_requirements"] = requests
    if attempted:
        req["auto_fetch_attempted"] = attempted
    _append_operational_jsonl(config.DATA_REQUESTS, req)
    needs = ", ".join(missing[:4]) + ("…" if len(missing) > 4 else "")
    if not needs:
        needs = "no valid structured series parsed"
    auto_fetch_note = ""
    if attempted:
        auto_fetch_note = " Auto-fetch attempted: " + ", ".join(attempted[:4])
        if len(attempted) > 4:
            auto_fetch_note += "…"
        auto_fetch_note += "."
    metrics = {"missing_series": missing}
    if parse_warning:
        metrics["parse_warning"] = parse_warning
    if requests:
        metrics["structured_requirements"] = requests
    if attempted:
        metrics["auto_fetch_attempted"] = attempted
    dec = Decision(decision_id=f"{claim.claim_id}-d1", claim_id=claim.claim_id,
                   verdict="needs_data", kill_reason=None,
                   rationale=f"untestable until the data catalog provides: {needs}. "
                             f"Logged to the F7b data-request backlog; re-runnable once sourced."
                             f"{auto_fetch_note}",
                   metrics=metrics)
    rec["stages"]["P8"] = {"verdict": "needs_data", "missing_series": missing}
    if parse_warning:
        rec["stages"]["P8"]["parse_warning"] = parse_warning
    if attempted:
        rec["stages"]["P8"]["auto_fetch_attempted"] = attempted
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG,
                  _decision_log_row(dec, claim, run_log))   # log, do NOT queue
    _emit_trace(claim, dec, rec, run_log)
    return dec


def _needs_review(claim, reason, rec, run_log, metrics=None, review=None):
    """Soft-stop for implementation-fidelity defects that need a human/agent fix.

    This is not a falsification verdict. It means the implementation cannot be trusted to
    answer the claim, so P7/P8 are not allowed to manufacture a kill from it.
    """
    from ..brain import Decision
    note = str(reason or "implementation needs review")[:300]
    if review is None:
        review = human_review_explanation("generic", {"reason": note})
    review = {
        "what": str((review or {}).get("what") or "Routed to human review.")[:500],
        "why": str((review or {}).get("why") or note)[:1000],
        "action": str((review or {}).get("action") or "Inspect the review item, correct the blocker, then re-run.")[:500],
    }
    reconciliation = (
        (rec.get("stages") or {}).get("P7_spec_reconciliation")
        if isinstance(rec, dict) and isinstance(rec.get("stages"), dict)
        else None
    )
    decision_metrics = dict(metrics or {})
    if isinstance(reconciliation, dict):
        decision_metrics["P7_spec_reconciliation"] = copy.deepcopy(reconciliation)
    dec = Decision(decision_id=f"{claim.claim_id}-review", claim_id=claim.claim_id,
                   verdict="needs_review", kill_reason=None,
                   rationale=(
                       f"needs_review: {review['what']} Why: {review['why']} "
                       f"Action: {review['action']} Existing reason: {note}"
                   ),
                   metrics={**decision_metrics, "human_review": review})
    rec["stages"]["P8"] = {"verdict": "needs_review", "reason": note,
                           "human_review": review}
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    _append_operational_jsonl(config.REVIEW_QUEUE,
                  {"type": "needs_review", "queued_at": _now(), "status": "pending",
                   "proposal_id": dec.decision_id, "name": _short_name(claim),
                   "claim_id": claim.claim_id, "claim_statement": claim.statement,
                   "rationale": dec.rationale, "human_review": review, **asdict(dec)})
    return dec


def _needs_implementer(claim, reason, rec, run_log, metrics=None, review=None):
    """Hold a generated-module claim outside adjudication until a capable backend is set."""
    from ..brain import Decision

    note = str(reason or "no capable module implementer configured")[:300]
    review = review or human_review_explanation("needs_implementer", {"reason": note})
    review = {
        "what": str(review.get("what") or "Auto-implementation requires a capable model.")[:500],
        "why": str(review.get("why") or note)[:1000],
        "action": str(review.get("action") or (
            "Set PENROSE_MODULE_IMPLEMENTER=provider:model:effort, then re-run."
        ))[:500],
    }
    decision_metrics = {
        **(metrics or {}),
        "routing_state": "needs_implementer",
        "human_review": review,
    }
    dec = Decision(
        decision_id=f"{claim.claim_id}-implementer",
        claim_id=claim.claim_id,
        verdict="needs_implementer",
        kill_reason=None,
        rationale=(
            f"needs_implementer: {review['what']} Why: {review['why']} "
            f"Action: {review['action']} Existing reason: {note}"
        ),
        metrics=decision_metrics,
    )
    rec["stages"]["P8"] = {
        "verdict": "needs_implementer",
        "reason": note,
        "human_review": review,
    }
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    _append_operational_jsonl(
        config.REVIEW_QUEUE,
        {
            "type": "needs_implementer",
            "queued_at": _now(),
            "status": "pending",
            "proposal_id": dec.decision_id,
            "name": _short_name(claim),
            "claim_id": claim.claim_id,
            "claim_statement": claim.statement,
            "rationale": dec.rationale,
            "human_review": review,
            **asdict(dec),
        },
    )
    return dec


def _proxy_provisional(
    claim,
    proxy_test_outcome,
    convergence_gap,
    rec,
    run_log,
    metrics=None,
    review=None,
    *,
    persist=True,
):
    """Persist a quarantined proxy diagnostic without adjudicating the frozen claim.

    The proxy's mechanical result is audit-only; the outcome-blind review queue
    receives the frozen convergence gap, never ``proxy_test_outcome``. ``persist``
    is false at the P8 wrapper so the standard artifact committer remains the
    single writer; direct terminal callers retain the original persistence mode.
    """
    from ..brain import Decision

    outcome = copy.deepcopy(proxy_test_outcome)
    execution_evidence = outcome.pop("execution_evidence", "modeled")
    gap = copy.deepcopy(convergence_gap)
    if not isinstance(outcome, dict):
        raise ValueError("proxy_test_outcome must be a mapping")
    if not isinstance(gap, dict):
        raise ValueError("convergence_gap must be a mapping")
    dimensions = gap.get("dimensions")
    severity = str(gap.get("severity") or "")
    if not isinstance(dimensions, list) or severity not in {"minor", "material"}:
        raise ValueError(
            "convergence_gap requires dimensions[] and severity minor or material"
        )
    would_be_verdict = str(outcome.get("would_be_verdict") or "")
    if not would_be_verdict or would_be_verdict == "proxy_provisional":
        raise ValueError("proxy_test_outcome requires a non-proxy would_be_verdict")
    outcome.setdefault("kill_reason", None)
    if not isinstance(outcome.get("metrics"), dict):
        raise ValueError("proxy_test_outcome.metrics must be a mapping")

    review = review or {
        "what": "The frozen claim was exercised with non-equivalent proxy data.",
        "why": "A non-nil data convergence gap prevents scientific adjudication.",
        "action": "Source the frozen claim's required data and rerun the same hypothesis.",
    }
    review = {
        "what": str(review.get("what") or "Proxy-data result requires convergence review.")[:500],
        "why": str(review.get("why") or "The data convergence gap is non-nil.")[:1000],
        "action": str(review.get("action") or "Source exact data and rerun.")[:500],
    }
    dec = Decision(
        decision_id=f"{claim.claim_id}-proxy-provisional",
        claim_id=claim.claim_id,
        verdict="proxy_provisional",
        kill_reason=None,
        rationale=(
            f"proxy_provisional: {review['what']} Why: {review['why']} "
            f"Action: {review['action']}"
        ),
        metrics={
            **(metrics or {}),
            "routing_state": "proxy_provisional",
            "human_review": review,
        },
        execution_evidence=execution_evidence,
    )
    dec.adjudication_status = "non_adjudicable"
    dec.proxy_test_outcome = outcome
    dec.convergence_gap = gap
    rec["stages"]["P8"] = {
        "verdict": "proxy_provisional",
        "adjudication_status": "non_adjudicable",
        "convergence_gap": gap,
        "human_review": review,
    }
    if not persist:
        return dec
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    _append_operational_jsonl(
        config.REVIEW_QUEUE,
        {
            "type": "proxy_convergence",
            "queued_at": _now(),
            "status": "pending",
            "proposal_id": dec.decision_id,
            "name": _short_name(claim),
            "claim_id": claim.claim_id,
            "claim_statement": claim.statement,
            "rationale": dec.rationale,
            "human_review": review,
            "adjudication_status": "non_adjudicable",
            "convergence_gap": gap,
            **asdict(dec),
        },
    )
    return dec


def _needs_kind_review(claim, routing, rec, run_log):
    """Hold an ambiguously typed claim outside reconstruction and adjudication."""
    from ..brain import Decision

    routing = dict(routing or {})
    reason = str(routing.get("reason") or "claim kind requires review")[:300]
    claim_kind = str(getattr(claim, "claim_kind", "needs_kind_review") or "")
    claim_type = str(routing.get("claim_type") or "")
    expected_kind = str(routing.get("expected_kind") or "")
    review = {
        "what": "The claim's coarse kind is ambiguous or conflicts with its claim type.",
        "why": reason,
        "action": (
            "Review the source claim, set a supported claim_kind and matching claim_type, "
            "then re-run."
        ),
    }
    metrics = {
        "routing_state": "needs_kind_review",
        "claim_kind": claim_kind,
        "claim_type": claim_type or None,
        "expected_kind": expected_kind or None,
        "kind_rationale": getattr(claim, "kind_rationale", None),
        "human_review": review,
    }
    dec = Decision(
        decision_id=f"{claim.claim_id}-kind-review",
        claim_id=claim.claim_id,
        verdict="needs_kind_review",
        kill_reason=None,
        rationale=(
            f"needs_kind_review: {review['what']} Why: {review['why']} "
            f"Action: {review['action']}"
        ),
        metrics=metrics,
    )
    rec["stages"]["P3_kind_routing"] = {
        "verdict": "needs_kind_review",
        "claim_kind": claim_kind,
        "claim_type": claim_type or None,
        "expected_kind": expected_kind or None,
        "reason": reason,
    }
    rec["stages"]["P8"] = {
        "verdict": "needs_kind_review",
        "reason": reason,
    }
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    _append_operational_jsonl(
        config.REVIEW_QUEUE,
        {
            "type": "needs_kind_review",
            "queued_at": _now(),
            "status": "pending",
            "proposal_id": dec.decision_id,
            "name": _short_name(claim),
            "claim_id": claim.claim_id,
            "claim_statement": claim.statement,
            "rationale": dec.rationale,
            "human_review": review,
            **asdict(dec),
        },
    )
    return dec


def _engine_error(claim, stage: str, err: BaseException, rec, run_log):
    """Internal failures are review items, not data blockers and not verdict kills."""
    from ..brain import Decision
    err_text = redact_operator_detail(f"{type(err).__name__}: {err}")
    rationale = (
        f"engine error during {stage}: {err_text}"[:300]
        + " — needs operator attention; claim untested."
    )
    dec = Decision(decision_id=f"{claim.claim_id}-err", claim_id=claim.claim_id,
                   verdict="engine_error", kill_reason=None, rationale=rationale,
                   metrics={"stage": stage, "error": err_text[:500]})
    rec["stages"]["P8"] = {"verdict": "engine_error", "stage": stage, "error": err_text[:240]}
    run_log["claims"].append(rec)
    _append_scientific_jsonl(config.DECISIONS_LOG, _decision_log_row(dec, claim, run_log))
    _emit_trace(claim, dec, rec, run_log)
    _append_operational_jsonl(config.REVIEW_QUEUE,
                  {"type": "engine_error", "queued_at": _now(), "status": "pending",
                   "proposal_id": f"{claim.claim_id}-err", "name": _short_name(claim),
                   "claim_id": claim.claim_id, "claim_statement": claim.statement,
                   "rationale": dec.rationale, **asdict(dec)})
    print(f"[penrose] engine error ({stage}) for {claim.claim_id}: {err_text}", file=sys.stderr)
    return dec


def _decision_log_metadata(claim, run_log, decision=None) -> dict:
    source_id = getattr(claim, "source_id", "") or run_log.get("source_id", "")
    idempotency = run_log.get("idempotency", {}) if isinstance(run_log, dict) else {}
    logged_at = _now()
    if decision is not None:
        decision.revisit_at = default_revisit_at(logged_at)
    out = {
        "source_id": source_id,
        "run_id": idempotency.get("run_id", ""),
        "logged_at": logged_at,
        "strategy_class": getattr(claim, "applicable_strategy_class", "") or "",
    }
    # Keep legacy strategy decision bytes unchanged.  Non-strategy kinds are the
    # new routing fact B3a introduced, so persist them for downstream UX instead
    # of asking readers to reconstruct kind from prose.
    claim_kind = str(getattr(claim, "claim_kind", "strategy") or "strategy")
    if claim_kind != "strategy":
        out["claim_kind"] = claim_kind
    try:
        family = normalize_strategy_family(getattr(claim, "strategy_family", None))
        if family is None:
            family = run_cohorts._structured_strategy_family(claim)
        out["strategy_family"] = family
    except Exception:  # noqa: BLE001
        pass
    return stamp_epoch(out)


def _decision_log_row(dec, claim, run_log) -> dict:
    # P3's narrow confident-strategy reconciliation is a scientific routing
    # fact, not an implementation detail.  Attach it to every later terminal
    # outcome (P4/P5/P6/P8 alike) before the same Decision is returned/logged.
    reconciliation = getattr(claim, "kind_auto_reconciliation", None)
    if isinstance(reconciliation, dict):
        metrics = getattr(dec, "metrics", None)
        if isinstance(metrics, dict):
            metrics.setdefault("kind_auto_reconciliation", copy.deepcopy(reconciliation))
    metadata = _decision_log_metadata(claim, run_log, decision=dec)
    row = asdict(dec) | metadata
    # Producer reproducibility is forward-only.  Dynamic attributes avoid
    # changing the dataclass/legacy row shape for every historical decision.
    for name in (
        "reproducibility", "data_manifest", "reproduction",
        "claim_spec", "claim_statement", "evidence_type", "basis",
        "breakeven_cost_frac", "configured_cost_frac", "margin", "severity",
        "cost_model_version", "adjudication_status", "proxy_test_outcome",
        "convergence_gap", "availability_unverified", "execution_hazards",
    ):
        value = getattr(dec, name, None)
        if value is not None:
            row[name] = value
    return row


def _queue_and_log(claim, dec, run_log, rec=None) -> None:
    decision_row = _decision_log_row(dec, claim, run_log)
    _append_scientific_jsonl(config.DECISIONS_LOG, decision_row)
    constraint_ledger.append_from_decision(
        dec, decision_row, writer=_append_scientific_jsonl,
    )
    _emit_trace(claim, dec, rec, run_log)
    if dec.verdict == "proxy_provisional":
        review_row = {
            "type": "proxy_convergence",
            "queued_at": _now(),
            "status": "pending",
            "proposal_id": dec.decision_id,
            "name": _short_name(claim),
            "claim_id": claim.claim_id,
            "claim_statement": claim.statement,
            "rationale": dec.rationale,
            "human_review": dec.metrics.get("human_review"),
            "adjudication_status": getattr(dec, "adjudication_status", None),
            "convergence_gap": copy.deepcopy(getattr(dec, "convergence_gap", None)),
            **asdict(dec),
        }
    else:
        review_row = {
            "type": "decision", "queued_at": _now(), "status": "pending",
            "proposal_id": dec.decision_id, "name": _short_name(claim),
            "claim_statement": claim.statement, "meaning": claim.mechanism,
            **asdict(dec),
        }
    _append_operational_jsonl(config.REVIEW_QUEUE, review_row)
    if not any(c.get("claim_id") == claim.claim_id for c in run_log["claims"]):
        run_log["claims"].append({"claim_id": claim.claim_id, "verdict": dec.verdict})
