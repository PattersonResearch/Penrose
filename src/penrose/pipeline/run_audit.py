"""Audit-event emission for the run orchestration path."""
from __future__ import annotations

import sys
from pathlib import Path

from .. import config
from ..audit import AuditLog


def _audit_warn(exc: BaseException) -> None:
    print(f"[penrose] audit emission failed: {exc}", file=sys.stderr)


def _audit_call(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - audit must never change verdict control flow
        _audit_warn(exc)


def _audit_seeds() -> dict:
    return {
        "bootstrap": (getattr(config, "BOOTSTRAP", {}) or {}).get("seed"),
        "permutation": (getattr(config, "PERMUTATION", {}) or {}).get("seed"),
        "regime_fragility": (getattr(config, "REGIME_FRAGILITY", {}) or {}).get("seed"),
        "cpcv": (getattr(config, "CPCV", {}) or {}).get("seed"),
    }


def _audit_reproducibility_class(source_type: str) -> str:
    # Coarse RUN-LEVEL hint only, stamped at envelope time before any claim has a resolved spec — so it
    # cannot know the real data class and must NOT false-OPEN (the dangerous direction). The authoritative,
    # per-claim reproducibility_class is computed on each receipt (receipt.classify_reproducibility).
    return "GATED"


def _audit_data_sources(run_log: dict) -> dict:
    archive = run_log.get("source_archive") if isinstance(run_log.get("source_archive"), dict) else {}
    idempotency = run_log.get("idempotency") or {}
    return {
        "source_id": run_log.get("source_id"),
        "source_title": run_log.get("source_title"),
        "paper_path": run_log.get("paper_path"),
        # The legacy idempotency hash is the extracted-text hash.  Keep it
        # available under its honest name and expose the raw submission hash
        # from the content-addressed archive when present.
        "content_sha256": archive.get("content_sha256") or idempotency.get("content_sha256"),
        "text_sha256": idempotency.get("content_sha256"),
        "archive_dir": archive.get("archive_dir"),
        "provenance": run_log.get("provenance"),
    }


def _audit_gate_events(audit_log: AuditLog, dec, rec: dict) -> None:
    metrics = getattr(dec, "metrics", {}) or {}
    p7 = ((rec or {}).get("stages") or {}).get("P7") or {}
    gates = []
    if metrics.get("dsr") is not None or metrics.get("psr") is not None:
        gates.append(("deflation", {
            "psr": metrics.get("psr"),
            "dsr": metrics.get("dsr"),
            "n_trials": metrics.get("n_trials"),
            "verdict": getattr(dec, "verdict", None),
            "kill_reason": getattr(dec, "kill_reason", None),
        }))
    if metrics.get("holdout") is not None:
        gates.append(("holdout", {
            "holdout": metrics.get("holdout"),
            "verdict": getattr(dec, "verdict", None),
        }))
    if metrics.get("power_sufficient") is not None or metrics.get("resolution") is not None:
        gates.append(("power", {
            "power_sufficient": metrics.get("power_sufficient"),
            "mde_ic": metrics.get("mde_ic"),
            "mde_sharpe_ann": metrics.get("mde_sharpe_ann"),
            "resolution": metrics.get("resolution"),
            "verdict": getattr(dec, "verdict", None),
        }))
    if metrics.get("tail") is not None or metrics.get("tail_asymmetric") is not None:
        gates.append(("tail", {
            "tail": metrics.get("tail"),
            "tail_asymmetric": metrics.get("tail_asymmetric"),
            "verdict": getattr(dec, "verdict", None),
        }))
    if metrics.get("implausible") is not None or p7.get("implausible") is not None:
        gates.append(("implausibility", {
            "implausible": metrics.get("implausible", p7.get("implausible")),
            "verdict": getattr(dec, "verdict", None),
        }))
    if metrics.get("fidelity") is not None or metrics.get("fidelity_suspect") is not None:
        gates.append(("fidelity", {
            "fidelity": metrics.get("fidelity"),
            "fidelity_suspect": metrics.get("fidelity_suspect"),
            "fidelity_unverified": metrics.get("fidelity_unverified"),
            "verdict": getattr(dec, "verdict", None),
            "kill_reason": getattr(dec, "kill_reason", None),
        }))
    for gate, detail in gates:
        _audit_call(
            audit_log.stage,
            "gate",
            "gate_outcome",
            inputs={"claim_id": getattr(dec, "claim_id", None), "gate": gate},
            outputs=detail,
            detail={"claim_id": getattr(dec, "claim_id", None), "gate": gate, **detail},
        )


def _emit_audit_run_events(audit_log: AuditLog | None, run_log: dict, decisions: list | None = None) -> None:
    if audit_log is None:
        return
    _audit_call(audit_log.stage, "P1", "enter",
                inputs={"paper_path": run_log.get("paper_path")},
                detail={"paper_path": run_log.get("paper_path")})
    if run_log.get("p1") is not None:
        _audit_call(audit_log.stage, "P1", "exit",
                    outputs=run_log.get("p1"), detail=run_log.get("p1"))
    archive = run_log.get("source_archive")
    if isinstance(archive, dict):
        _audit_call(
            audit_log.stage,
            "P1",
            "source_archive",
            inputs={"content_sha256": archive.get("content_sha256")},
            detail={
                "content_sha256": archive.get("content_sha256"),
                "archive_dir": archive.get("archive_dir"),
                "submission_kind": archive.get("submission_kind"),
                "status": archive.get("status"),
            },
        )
    if run_log.get("relevance") is not None:
        _audit_call(audit_log.stage, "relevance", "enter",
                    inputs={"source_id": run_log.get("source_id")},
                    detail={"source_id": run_log.get("source_id")})
        _audit_call(audit_log.stage, "relevance", "exit",
                    outputs=run_log.get("relevance"), detail=run_log.get("relevance"))
    if run_log.get("p2") is not None:
        _audit_call(audit_log.stage, "P2", "enter",
                    inputs={"source_id": run_log.get("source_id")},
                    detail={"source_id": run_log.get("source_id")})
        _audit_call(audit_log.stage, "P2", "exit",
                    outputs=run_log.get("p2"), detail=run_log.get("p2"),
                    duration_ms=(run_log.get("_stage_durations_ms") or {}).get("P2"))
    decision_by_claim = {
        getattr(dec, "claim_id", ""): dec for dec in (decisions or [])
        if getattr(dec, "claim_id", "")
    }
    for rec in run_log.get("claims", []) or []:
        claim_id = rec.get("claim_id")
        stages_seen = rec.get("stages") or {}
        if not isinstance(stages_seen, dict):
            continue
        for stage, payload in stages_seen.items():
            durations = rec.get("_stage_durations_ms") or {}
            duration_ms = durations.get(str(stage))
            if duration_ms is None and str(stage) == "P6_pre_fidelity_attempts":
                duration_ms = durations.get("P6_pre_fidelity")
            _audit_call(audit_log.stage, str(stage), "enter",
                        inputs={"claim_id": claim_id},
                        detail={"claim_id": claim_id})
            _audit_call(audit_log.stage, str(stage), "exit",
                        outputs=payload, duration_ms=duration_ms,
                        detail={"claim_id": claim_id, "payload": payload})
        dec = decision_by_claim.get(claim_id)
        if dec is not None:
            _audit_gate_events(audit_log, dec, rec)


def _finalize_audit_run(audit_log: AuditLog | None, audit_path: Path | None,
                        run_log: dict, decisions: list | None = None) -> None:
    if audit_log is None or audit_path is None:
        return
    try:
        _emit_audit_run_events(audit_log, run_log, decisions)
        run_log["audit_head_hash"] = audit_log.head_hash()
        run_log["audit_path"] = str(audit_path)
    except Exception as exc:  # noqa: BLE001 - audit must never change verdict control flow
        _audit_warn(exc)
