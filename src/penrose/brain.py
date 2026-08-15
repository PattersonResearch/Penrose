"""penrose brain layer — atoms in penrose's native BrainStore.

The two-credential firewall is modeled here as two client classes:

  * BrainReader      — read-only. Retrieval, dedup, dreaming, chat pre-flight.
                       Physically cannot call put/link.
  * PromotionClient  — read-write. ONLY constructed inside P9 after a human
                       approves a proposal. This is the single knowledge-write path.

The external brain runtime is retired; this module routes the public API to the
in-repo SQLite BrainStore. Atoms keep slug `atoms/penrose/<kind>/<id>`,
frontmatter with type=atom, kind, scope/source_id=penrose_pm, trust, status, and
typed edges.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar, Optional

from . import brainstore, config
from .proposals import read_proposals

SOURCE_TYPES = frozenset({
    "external_source", "generated_hypothesis", "synthesized_hypothesis",
    "confirmation", "chat",
})
UNANCHORED_SOURCE_TYPES = frozenset({"generated_hypothesis", "synthesized_hypothesis", "chat"})


def validate_source_type(value: str) -> str:
    if value not in SOURCE_TYPES:
        raise ValueError(f"unsupported source_type {value!r}; expected one of {sorted(SOURCE_TYPES)}")
    return value


def source_is_unanchored(value: str) -> bool:
    return validate_source_type(value) in UNANCHORED_SOURCE_TYPES


DEFAULT_REVISIT_HORIZON_DAYS = 90


RESEARCH_VERDICTS = frozenset({
    "kill", "underpowered", "watch", "research-supported",
})
ROUTING_STATES = frozenset({
    "needs_data", "pending_module", "cannot_replicate", "needs_review",
    "needs_kind_review", "needs_implementer", "proxy_provisional",
    "engine_error", "off_domain", "cannot_confirm", "insufficient_data",
    "rejected_unfalsifiable", "rejected_infeasible",
    "reproduces_as_stated", "portfolio_underdetermined_as_stated",
})
PROVENANCE_STATES = frozenset({"duplicate"})
DECISION_STATES = RESEARCH_VERDICTS | ROUTING_STATES | PROVENANCE_STATES

# Ordered weakest-to-strongest.  This is an independent evidence axis: it must
# never be inferred from, or collapsed into, a statistical/routing verdict.
EXECUTION_EVIDENCE_LEVELS = (
    "modeled", "replayed", "prospective", "measured",
)
EXECUTION_EVIDENCE_SUPPORTS_RESEARCH = frozenset({"prospective", "measured"})


def validate_execution_evidence(value: str) -> str:
    normalized = str(value or "modeled").strip().lower()
    if normalized not in EXECUTION_EVIDENCE_LEVELS:
        raise ValueError(
            f"unsupported execution_evidence {value!r}; expected one of "
            f"{list(EXECUTION_EVIDENCE_LEVELS)}"
        )
    return normalized


def derive_execution_evidence(*, measured_costs: bool, declared: Any = None) -> str:
    """Derive today's axis while retaining safe seams for later replay/forward producers."""
    if measured_costs:
        return "measured"
    evidence = validate_execution_evidence(declared or "modeled")
    if evidence == "measured":
        raise ValueError(
            "execution_evidence='measured' requires measured cost/fill provenance"
        )
    return evidence


def default_revisit_at(logged_at: str, *, horizon_days: int = DEFAULT_REVISIT_HORIZON_DAYS) -> str:
    """Return a date horizon measured from the decision row's logged timestamp."""
    timestamp = datetime.fromisoformat(str(logged_at).replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return (timestamp + timedelta(days=int(horizon_days))).date().isoformat()


def _frontmatter(d: dict) -> str:
    lines = ["---"]
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, (list, dict)):
            lines.append(f"{k}: {json.dumps(v)}")
        else:
            lines.append(f"{k}: {v}")
    lines.append("---")
    return "\n".join(lines)


def slug(kind: str, ident: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in ident.lower())
    return f"atoms/penrose/{kind}/{safe}"


class BrainReader:
    """Read-only access. Raises if anyone tries to use it to write."""

    def get(self, slug_: str) -> Optional[str]:
        return brainstore.get(slug_)

    def search(self, query: str, limit: int = 10) -> str:
        return brainstore.search(query, n=limit)

    def graph(self, slug_: str, depth: int = 2) -> str:
        return brainstore.graph(slug_, depth=depth)

    def list(self, prefix: str = "atoms/penrose", n: int = 200) -> str:
        return brainstore.list(prefix=prefix, n=n)


class PromotionClient(BrainReader):
    """Read-write. Constructed ONLY after human approval at P9."""

    def __init__(self, approved_by: str):
        if not str(approved_by or "").strip():
            raise PermissionError("PromotionClient requires an approver (P9 gate).")
        self.approved_by = approved_by

    def put_atom(self, kind: str, ident: str, body: str, **frontmatter: Any) -> dict:
        fm = {"type": "atom", "kind": kind, "scope": config.SCOPE,
              "source_id": config.SCOPE, "status": "active",
              "reviewed_by": self.approved_by, **frontmatter}
        s = slug(kind, ident)
        content = _frontmatter(fm) + "\n\n" + body.strip() + "\n"
        ok = brainstore._put(s, content)
        return {"slug": s, "ok": ok, "out": "", "err": "" if ok else "brainstore put failed"}

    def link(self, from_slug: str, to_slug: str, link_type: str) -> bool:
        return brainstore._link(from_slug, to_slug, link_type)


# --- atom dataclasses (the penrose_pm schema) --------------------------------

# Fields the engine sets internally and no submission door (--paper extraction, --claims file,
# MCP) may accept from user input. The cli claims-file loader rejects these by name; keep this
# list next to the dataclass so a new engine-managed field is added here in the same commit.
ENGINE_MANAGED_FIELDS = frozenset({"cohort_authoritative"})


@dataclass
class Claim:
    claim_id: str
    statement: str
    mechanism: str
    scope: str
    horizon: str
    source_id: str
    source_span: str            # verbatim quote from the paper (P2 anti-hallucination)
    claimed_metric_quote: str
    applicable_strategy_class: str = config.STRATEGY_CLASS_VOL
    source_type: str = "external_source"   # external_source | generated_hypothesis | chat
    search_cohort_id: Optional[str] = None
    search_denominator: Optional[int] = None
    raw_hypothesis_id: Optional[str] = None
    data_provenance: dict = field(default_factory=dict)
    declared_regime: Optional[dict] = None
    sample_period: Optional[dict] = None
    expected_edge: Optional[float] = None
    # General re-adjudication seam. True ONLY when engine code (confirmation.py today;
    # structured replay reuses this same flag for historical claims under their original registered
    # denominators) has independently computed and declared this claim's search_cohort_id /
    # search_denominator. pipeline/run.py::_register_run_cohorts honors it: such a claim keeps its
    # declared cohort/denominator instead of being overwritten with a per-run family-size count.
    # No submission path may ever set this from user-supplied text/JSON: the P2 extraction path
    # builds Claims from named fields explicitly (never `Claim(**parsed_dict)`), and the
    # `penrose run --claims` loader rejects any claims-file object carrying a field listed in
    # ENGINE_MANAGED_FIELDS below (audit finding R-1: the loader's `Claim(**payload)` would
    # otherwise accept it, because it is a known dataclass field).
    cohort_authoritative: bool = False
    # --- claim-kind taxonomy (extraction sets these explicitly; see extract.py P2) ---
    # claim_kind is the canonical routing fact: 'strategy' (falsified by realized P&L),
    # 'relationship' (a statistical assertion falsified by re-estimating a statistic), or
    # 'needs_kind_review' (ambiguous — held out of adjudication, NEVER silently run as a
    # strategy). The default 'strategy' serves NON-extraction constructors (operator and
    # generated-hypothesis claims, which are strategies by construction); the extraction path
    # always sets claim_kind explicitly and its own safe fallback is 'needs_kind_review', so
    # no extracted claim is ever silently defaulted to strategy.
    claim_kind: str = "strategy"
    kind_rationale: Optional[str] = None       # verbatim phrase that decides the kind
    decision_relevance: Optional[str] = None   # one line: if falsified, what changes for a PM?
    # relationship-only (populated when claim_kind == 'relationship'; None for strategies)
    target_statistic: Optional[str] = None
    claimed_value_quote: Optional[str] = None
    falsification_condition: Optional[str] = None

    def __post_init__(self) -> None:
        self.source_type = validate_source_type(self.source_type)
        if self.claim_kind not in ("strategy", "relationship", "needs_kind_review"):
            raise ValueError(
                "claim_kind must be 'strategy', 'relationship', or 'needs_kind_review'")
        if self.expected_edge is not None:
            edge = float(self.expected_edge)
            if not math.isfinite(edge) or edge < 0:
                raise ValueError("expected_edge must be a non-negative finite fraction")
            self.expected_edge = edge
        if self.sample_period is not None:
            if not isinstance(self.sample_period, dict):
                raise ValueError("sample_period must be a mapping with start and end ISO dates")
            start = self.sample_period.get("start")
            end = self.sample_period.get("end")
            iso = re.compile(r"^\d{4}-\d{2}-\d{2}$")
            if not isinstance(start, str) or not iso.match(start):
                raise ValueError("sample_period.start must be an ISO date YYYY-MM-DD")
            if not isinstance(end, str) or not iso.match(end):
                raise ValueError("sample_period.end must be an ISO date YYYY-MM-DD")
            if start >= end:
                raise ValueError("sample_period.start must be before sample_period.end")
            self.sample_period = {"start": start, "end": end}
        if self.declared_regime is not None:
            if not isinstance(self.declared_regime, dict):
                raise ValueError("declared_regime must be a mapping with scheme and label")
            scheme = self.declared_regime.get("scheme")
            label = self.declared_regime.get("label")
            if not isinstance(scheme, str) or not scheme.strip():
                raise ValueError("declared_regime.scheme must be a non-empty string")
            if not isinstance(label, str) or not label.strip():
                raise ValueError("declared_regime.label must be a non-empty string")
            self.declared_regime = {"scheme": scheme.strip().lower(),
                                    "label": label.strip().lower()}


@dataclass
class Decision:
    decision_id: str
    claim_id: str
    verdict: str                # research verdict | routing state | provenance state
    kill_reason: Optional[str]  # S6 enum value
    rationale: str
    metrics: dict = field(default_factory=dict)
    revisit_at: Optional[str] = None
    verified_by_human: bool = False
    execution_evidence: str = "modeled"

    # Forward-only public record fields. They are deliberately ClassVars rather than
    # dataclass fields: legacy ``asdict(Decision)`` bytes must not acquire null keys.
    # Producers set immutable snapshots on the instance only when the new schema applies;
    # ``pipeline.decisions._decision_log_row`` persists those populated values.
    adjudication_status: ClassVar[Optional[str]] = None
    proxy_test_outcome: ClassVar[Optional[dict]] = None
    convergence_gap: ClassVar[Optional[dict]] = None

    def __post_init__(self) -> None:
        if self.verdict not in DECISION_STATES:
            raise ValueError(
                f"unsupported decision state {self.verdict!r}; expected one of "
                f"{sorted(DECISION_STATES)}"
            )
        self.execution_evidence = validate_execution_evidence(self.execution_evidence)


@dataclass
class Principle:
    principle_id: str
    statement: str
    supporting_kills: list[str]
    applicable_strategy_classes: list[str]
    n_observations: int
    confidence: float
    status: str = "proposed"
