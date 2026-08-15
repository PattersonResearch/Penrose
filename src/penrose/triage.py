"""Read-only no-verdict triage.

This module turns the latest non-adjudicable decisions into an operator roadmap.
It deliberately has no execution or persistence entry points: a remediation command is
text for a human to copy, never an action this module can perform.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Callable

from . import config, views
from .decisions_io import latest_live_decisions
from .evidence_cards import NON_ADJUDICABLE_VERDICTS
from .failures import PenroseFailure
from .pipeline.run_data_requests import _parse_missing_series


_ENGINE_ERROR_CLASS = re.compile(r"engine_error:\s*([A-Za-z_][A-Za-z0-9_]*)\s*:")
_CONTRACT_DEFECT = re.compile(
    r"\b(incomplete|contract|spec(?:ification)?|implementation|implementer|"
    r"module|uncovered variable|no progress)\b",
    re.IGNORECASE,
)


def _text(value: object) -> str:
    return str(value).strip() if value is not None else ""


def _reason(row: dict) -> str:
    """Return a recorded machine/human reason without interpreting an LLM response."""
    for key in ("reason", "rationale", "kill_reason", "detail"):
        value = _text(row.get(key))
        if value:
            return value
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    for key in ("reason", "error", "error_detail"):
        value = _text(metrics.get(key))
        if value:
            return value
    return ""


def _latest_by_claim(rows: list[dict]) -> list[dict]:
    """Collapse an already canonical live-decision feed to one latest row per claim."""
    latest: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        claim_id = _text(row.get("claim_id"))
        if not claim_id:
            continue
        if claim_id not in latest:
            order.append(claim_id)
        latest[claim_id] = row
    return [latest[claim_id] for claim_id in order]


def _active_missing_series() -> dict[str, list[str]]:
    """Use the canonical open-request reader; failures remain an honest empty join."""
    # ``active_data_requests`` is the established fail-open boundary for this
    # optional join. Keeping the exception policy there avoids adding a new broad
    # handler to this read-only composition layer.
    requests = views.active_data_requests()
    out: dict[str, list[str]] = {}
    for request in requests:
        claim_id = _text(request.get("claim_id"))
        if not claim_id:
            continue
        values = [_text(value) for value in (request.get("missing_series") or [])]
        out[claim_id] = [value for value in values if value]
    return out


def _requested_series(row: dict, active_by_claim: dict[str, list[str]]) -> list[str]:
    """Return declared missing identities using the established request/parser precedence."""
    claim_id = _text(row.get("claim_id"))
    active = active_by_claim.get(claim_id) or []
    if active:
        return sorted(set(active))
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    declared = metrics.get("missing_series")
    if isinstance(declared, list) and declared:
        return sorted({_text(value) for value in declared if _text(value)})
    parsed = _parse_missing_series(_reason(row))
    return sorted({_text(value) for value in parsed if _text(value)})


def _engine_error_class(row: dict, reason: str) -> str:
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    for source in (row, metrics):
        for key in ("error_class", "exception_class", "exception_type", "error_type"):
            value = _text(source.get(key))
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
                return value
    match = _ENGINE_ERROR_CLASS.search(reason)
    return match.group(1) if match else "UnknownError"


def _cause_code(row: dict, *, series: str | None = None) -> str:
    """Map only recorded routing state and machine failure signals to a stable key."""
    verdict = _text(row.get("verdict"))
    reason = _reason(row)
    if verdict == "needs_implementer":
        return "implementer_absent"
    if verdict == "needs_data":
        return f"missing_series:{series or 'unresolved'}"
    if verdict == "needs_review" and _CONTRACT_DEFECT.search(reason):
        return "incomplete_contract"
    if verdict == "needs_kind_review":
        return "kind_ambiguous"
    if verdict == "engine_error":
        return f"engine_error:{_engine_error_class(row, reason)}"
    return f"other:{verdict}"


def diagnose_no_verdict_queue(decisions: list[dict] | None = None) -> list[dict]:
    """Read the latest no-verdict backlog without modifying a decision or a claim.

    ``kill`` and ``underpowered`` cannot enter this function's output: the queue is
    structurally filtered by ``NON_ADJUDICABLE_VERDICTS`` before any cause is derived.
    A multi-series data blocker produces one item per named series so each requested
    identity can be independently grouped in the acquisition roadmap.
    """
    rows = list(decisions) if decisions is not None else latest_live_decisions(config.DECISIONS_LOG)
    active_by_claim = _active_missing_series()
    queue: list[dict] = []
    for row in _latest_by_claim(rows):
        verdict = _text(row.get("verdict"))
        if verdict not in NON_ADJUDICABLE_VERDICTS:
            continue
        claim_id = _text(row.get("claim_id"))
        reason = _reason(row)
        name = _text(row.get("name") or row.get("statement") or row.get("claim_statement"))
        if verdict == "needs_data":
            series = _requested_series(row, active_by_claim) or ["unresolved"]
        else:
            series = [None]
        for identity in series:
            queue.append({
                "claim_id": claim_id,
                "verdict": verdict,
                "cause_code": _cause_code(row, series=identity),
                "cause_detail": reason,
                "name": name,
                "reason": reason,
            })
    return sorted(queue, key=lambda item: (
        item["cause_code"], item["claim_id"], item["verdict"], item["name"], item["reason"],
    ))


def _remediation(cause_code: str) -> tuple[str, str]:
    """Return copy-pasteable commands that reference only real Penrose entrypoints.

    Each command is text for a human to run; this module never executes one. Configuring
    an implementer or registering an already-named series is auto-safe (it satisfies a
    frozen dependency without changing the claim); every other lane's human note flags
    that a substantive change is a NEW human-approved trial, not a free retry.
    """
    if cause_code == "implementer_absent":
        return (
            "PENROSE_MODULE_IMPLEMENTER=codex:gpt-5.6-terra:high penrose run --paper <source>",
            "Configure a capable implementer via PENROSE_MODULE_IMPLEMENTER, then reprocess the "
            "affected source; this report will not run one. Gates still authorize every module.",
        )
    if cause_code.startswith("missing_series:"):
        return (
            "penrose data-requests  # then register the named series in the data catalog (catalog.yaml)",
            "Register the pre-declared series identity with provenance, then decide on any new run "
            "separately. Fulfilling a named, already-frozen request is auto-safe.",
        )
    if cause_code == "incomplete_contract":
        return (
            "penrose verdicts  # inspect the frozen spec / implementation contract defect",
            "Review the frozen contract defect; any substantive specification change is a new "
            "human-approved trial, not a free retry.",
        )
    if cause_code == "kind_ambiguous":
        return (
            "penrose verdicts  # inspect the claim and resolve its kind",
            "Resolve the claimed kind with human review; do not reinterpret the claim to improve "
            "an outcome.",
        )
    if cause_code.startswith("engine_error:"):
        return (
            "penrose status  # inspect the recorded engine failure and infrastructure",
            "Inspect the recorded error class and infrastructure; this report does not retry work.",
        )
    return (
        "penrose status  # review the routing state and its recorded reason",
        "Review the routing state and its recorded reason before proposing any separate action.",
    )


def cluster_by_cause(items: list[dict]) -> list[dict]:
    """Group a queue by its deterministic cause code, with no list truncation."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        cause_code = _text(item.get("cause_code"))
        if cause_code:
            grouped[cause_code].append(item)
    clusters: list[dict] = []
    for cause_code in sorted(grouped):
        group = grouped[cause_code]
        remediation_cli, remediation_human = _remediation(cause_code)
        clusters.append({
            "cause_code": cause_code,
            "count": len(group),
            "claim_ids": sorted({_text(item.get("claim_id")) for item in group if _text(item.get("claim_id"))}),
            "remediation_cli": remediation_cli,
            "remediation_human": remediation_human,
        })
    return clusters


def unblock_roadmap(clusters: list[dict]) -> list[dict]:
    """Rank blocked capacity only; it never schedules or executes remediation."""
    return sorted((dict(cluster) for cluster in clusters),
                  key=lambda cluster: (-int(cluster.get("count") or 0), _text(cluster.get("cause_code"))))


def untested_ledger(items: list[dict]) -> dict:
    """Return every no-verdict item and deterministic totals, without display caps."""
    totals: dict[str, int] = {}
    for item in items:
        cause_code = _text(item.get("cause_code"))
        totals[cause_code] = totals.get(cause_code, 0) + 1
    return {
        "total": len(items),
        "totals_by_cause_code": {key: totals[key] for key in sorted(totals)},
        "items": [dict(item) for item in items],
        "dropped_for_display": 0,
    }


def _llm_narration_enabled(use_llm: bool) -> bool:
    """Mirror spec generation's offline guard before any provider can be constructed."""
    return bool(use_llm and os.environ.get("PENROSE_LLM_API_KEY"))


def narrate_cluster(
    cluster: dict,
    *,
    use_llm: bool,
    provider: Callable[..., object] | object | None = None,
) -> str:
    """Return optional advisory narration without mutating a cluster or routing key.

    Keeping narration as a return value (rather than inserting it into ``cluster``)
    makes the deterministic clusters and roadmap byte-identical whether narration is
    enabled or not. ``provider`` is injectable for callers that explicitly opt into
    narration; absent one, the configured OpenAI-compatible provider is used.
    """
    if not _llm_narration_enabled(use_llm):
        return ""
    prompt = (
        "Give one concise advisory diagnosis for this Penrose no-verdict cluster. "
        "Do not recommend rerunning, changing a claim, relaxing a gate, or changing a verdict.\n"
        + repr({
            "cause_code": cluster.get("cause_code"),
            "count": cluster.get("count"),
            "claim_ids": cluster.get("claim_ids"),
        })
    )
    try:
        if provider is None:
            from .llm import OpenAICompatProvider
            provider = OpenAICompatProvider()
        complete = getattr(provider, "complete", None)
        if not callable(complete):
            return ""
        payload = complete(
            config.DEFAULT_LLM_MODEL,
            [{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0,
        )
        choices = payload.get("choices") if isinstance(payload, dict) else []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
        return _text(message.get("content") if isinstance(message, dict) else "")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, PenroseFailure):
        # Advisory narration must not affect the roadmap. These are the documented
        # provider/configuration and malformed-response failure modes.
        return ""
