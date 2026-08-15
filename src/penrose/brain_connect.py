"""Brain connection-discovery — find structure across the verdict corpus (kills, principles, links).

HARD RULE — INFORM, NEVER GATE (user directive, 2026-06-20). This module is READ-ONLY and ADVISORY.
It consumes verdict records and emits connections (clusters / cross-domain links / principles /
contrastive observations / similarity edges) as METADATA. It MUST NEVER feed back into the verdict
path (p8_verdict / run): a new claim is always tested independently on its own data; the corpus only
contextualizes the result for the human, it never pre-rejects an idea. Guardrails baked in:
  * Principles are drawn ONLY from genuine STRUCTURAL kills (in_sample_only / regime_fragile /
    walk_forward_drift / no_signal_alignment). NEVER from `underpowered`
    (below_detection_floor): "we couldn't resolve it" must not become "this neighborhood is dead."
  * Every principle carries n, the power of its supporting kills, a date, and a confidence that
    DECAYS with age — a kill is conditional ("died under THESE conditions"), not eternal.
  * Similarity links FLAG + surface the DIFFERENCES; they never imply "skip testing this."
This file deliberately imports nothing from pipeline.stages / pipeline.run, so it CANNOT be wired
into the verdict logic by accident.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Mapping, Optional

from .strategy_family import family_key, normalize_strategy_family

PRINCIPLE_IDENTITY_SCHEMA = "penrose.principle-lineage.v1"
PRINCIPLE_EVIDENCE_SCHEMA = "penrose.principle-evidence.v1"
PRINCIPLE_VERSION_SCHEMA = "penrose.principle-version.v1"
PRINCIPLE_DISTILLER_VERSION = "brain-connect-principles-v1"
PRINCIPLE_RULESET_VERSION = "structural-kill-hierarchy-v1"
# Genuine STRUCTURAL kills — power-INDEPENDENT (an edge that is actually broken). Only these inform
# suppressive priors. `below_detection_floor` (underpowered) is excluded ON PURPOSE.
STRUCTURAL_KILLS = {"in_sample_only", "regime_fragile", "walk_forward_drift",
                    "no_signal_alignment", "tail_asymmetric"}

# Coarse research-domain inference from a claim's text — for CROSS-DOMAIN links (a failure mode that
# crosses research areas is more interesting than one confined to a single paper).
_DOMAIN_KEYWORDS = [
    ("crypto-volatility", ("volatility", "realized vol", "implied vol", "vrp", "dvol", "garch")),
    ("funding-carry", ("funding", "perpetual", "perp", "basis", "carry")),
    ("pm-microstructure", ("order book", "liquidation", "resolution", "halt", "margin", "depth", "perpetual futures on")),
    ("prediction-market", ("kalshi", "polymarket", "prediction market", "binary", "election")),
    ("crypto-equity", ("equity", "equities", "correlation", "asset class", "inflation", "breakeven")),
    ("trend-following", ("trend-following", "trend following", "ewmac", "moving-average crossover", "moving average crossover")),
    ("cross-sectional-factor", ("momentum", "reversal", "value", "accruals", "size", "factor", "anomaly", "long-short")),
    ("macro-signal", ("fed", "cpi", "recession", "macro", "rate")),
]


def infer_domain(text: str, fallback: str = "other") -> str:
    t = (text or "").lower()
    for dom, kws in _DOMAIN_KEYWORDS:
        if any(k in t for k in kws):
            return dom
    return fallback


@dataclass
class Record:
    """One normalized verdict from the corpus."""
    id: str
    domain: str
    verdict: str
    kill_reason: Optional[str]
    statement: str
    structural: bool                 # is this a genuine structural kill (informs priors)?
    power_sufficient: Optional[bool]
    date: str = ""                   # ISO; for confidence decay
    synthetic: bool = False
    claim_id: Optional[str] = None
    strategy_family: Optional[dict] = None
    cohort_id: Optional[str] = None    # additive (wave-3 work order): from evidence_cards, may be None
    source_id: Optional[str] = None    # additive (wave-3 work order): from evidence_cards, may be None


@dataclass
class Connections:
    failure_clusters: list = field(default_factory=list)
    cross_domain: list = field(default_factory=list)
    principles: list = field(default_factory=list)
    contrastive: list = field(default_factory=list)
    similarity_links: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _year(date: object) -> Optional[int]:
    m = re.search(r"\b((?:19|20|21)\d\d)\b", str(date or ""))
    return int(m.group(1)) if m else None


def _evidence_through_year(
    records: list[Record],
    *,
    current_year: int | None = None,
    evidence_through: str | int | None = None,
) -> int:
    """Resolve the declared decay cutoff without consulting the machine clock.

    ``current_year`` remains as a compatibility alias for existing callers. When neither cutoff
    is declared, the latest dated record in the effective corpus is the deterministic replay
    boundary. Undated corpora use 1970; their undated evidence is therefore age zero rather than
    acquiring a machine-date-dependent age.
    """
    declared = evidence_through if evidence_through is not None else current_year
    declared_year = _year(declared)
    if declared_year is not None:
        return declared_year
    years = [year for year in (_year(record.date) for record in records) if year is not None]
    return max(years, default=1970)


def failure_clusters(records: list[Record]) -> list[dict]:
    """Group genuine structural kills by (kill_reason, domain). Foundation of everything else."""
    groups = defaultdict(list)
    for r in records:
        if r.structural:
            groups[(r.kill_reason, r.domain)].append(r.id)
    out = [{"kill_reason": kr, "domain": dom, "n": len(ids), "members": ids}
           for (kr, dom), ids in groups.items() if len(ids) >= 2]
    return sorted(out, key=lambda c: -c["n"])


def cross_domain_links(records: list[Record]) -> list[dict]:
    """Same structural failure mode appearing across DIFFERENT domains — the surprising connections.
    'regime fragility killed both a crypto-vol claim and a PM-microstructure claim.'"""
    by_reason = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.structural:
            by_reason[r.kill_reason][r.domain].append(r.id)
    out = []
    for kr, doms in by_reason.items():
        if len(doms) >= 2:
            out.append({"kill_reason": kr, "domains": sorted(doms),
                        "n_domains": len(doms),
                        "examples": {d: ids[:3] for d, ids in doms.items()},
                        "total": sum(len(v) for v in doms.values())})
    return sorted(out, key=lambda c: -c["n_domains"])


def _support_key(r: Record) -> str:
    return str(r.claim_id or r.id)


def _support_sort_key(r: Record) -> tuple[str, str]:
    return (str(r.claim_id or r.id), str(r.id))


def _unique_structural_records(records: list[Record]) -> list[Record]:
    by_support: dict[str, Record] = {}
    for r in records:
        if not r.structural:
            continue
        support = _support_key(r)
        if support and support not in by_support:
            by_support[support] = r
    return sorted(by_support.values(), key=_support_sort_key)


def _sanitize_id(value: str) -> str:
    return re.sub(r"[^a-z0-9_+.-]+", "-", str(value or "").lower()).strip("-")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _record_evidence(record: Record) -> dict:
    """Canonical decision bytes used by both principle and corpus evidence roots.

    ``Record.id`` is the latest-live decision identity supplied by the corpus reader. The
    remaining fields are the normalized bytes/verdict that can affect this advisory projection.
    Operational ordering and the machine clock are deliberately absent.
    """
    return {
        "decision_identity": str(record.id),
        "claim_id": str(record.claim_id or record.id),
        "verdict": str(record.verdict),
        "kill_reason": record.kill_reason,
        "statement": str(record.statement),
        "domain": str(record.domain),
        "structural": bool(record.structural),
        "power_sufficient": record.power_sufficient,
        "date": str(record.date),
        "synthetic": bool(record.synthetic),
        "strategy_family": normalize_strategy_family(record.strategy_family),
        "cohort_id": record.cohort_id,
        "source_id": record.source_id,
    }


def evidence_root(records: Iterable[Record]) -> str:
    """Hash an effective latest-live decision set independently of input ordering.

    Each leaf binds a decision identity to the hash of its normalized decision bytes. Sorting by
    identity and leaf hash makes the root portable across machines and immune to set/dict order.
    Callers are responsible for supplying the effective latest-live set; Penrose's corpus readers
    do so before invoking discovery.
    """
    leaves = []
    for record in records:
        evidence = _record_evidence(record)
        leaves.append({
            "decision_identity": evidence["decision_identity"],
            "record_sha256": _content_hash(evidence),
        })
    leaves.sort(key=lambda leaf: (leaf["decision_identity"], leaf["record_sha256"]))
    return _content_hash({"schema": PRINCIPLE_EVIDENCE_SCHEMA, "decisions": leaves})


def _principle_lineage_identity(
    *,
    level: str,
    label: str,
    kill_reason: str,
    strategy_family: dict | None,
) -> dict:
    family = normalize_strategy_family(strategy_family)
    return {
        "schema": PRINCIPLE_IDENTITY_SCHEMA,
        "type": str(level),
        "method": family.get("method") if family is not None else (
            str(label) if level == "method" else None
        ),
        "kill_reason": str(kill_reason),
        "domain_or_family": family if family is not None else str(label),
    }


def _principle_version_id(
    *,
    statement: str,
    supporting_evidence_root: str,
    min_kills: int,
    half_life_years: float,
) -> str:
    ruleset_hash = _content_hash({
        "version": PRINCIPLE_RULESET_VERSION,
        "structural_kills": sorted(STRUCTURAL_KILLS),
        "hierarchy": ["exact", "method", "component", "domain"],
    })
    digest = _content_hash({
        "schema": PRINCIPLE_VERSION_SCHEMA,
        "canonical_statement": statement,
        "evidence_root": supporting_evidence_root,
        "distiller_version": PRINCIPLE_DISTILLER_VERSION,
        "ruleset_version": PRINCIPLE_RULESET_VERSION,
        "ruleset_sha256": ruleset_hash,
        "thresholds": {
            "minimum_structural_kills": int(min_kills),
            "confidence_half_life_years": float(half_life_years),
        },
    })
    return f"principle-version-{digest}"


def _plural_method(method: str) -> str:
    return method + "s"


def _principle_confidence(
    rs: list[Record], evidence_through_year: int, half_life_years: float
) -> tuple[int, float]:
    years = [y for y in (_year(r.date) for r in rs) if y]
    newest = max(years) if years else evidence_through_year
    age = max(0, evidence_through_year - newest)
    confidence = round(0.5 * (0.5 ** (age / half_life_years)), 3)
    return newest, confidence


def _independent_evidence(rs: list[Record]) -> int:
    """Independent-evidence basis for a principle's supporting records: distinct known
    `cohort_id`s plus one bucket per distinct `source_id` among records with an UNKNOWN cohort (an
    unknown source collapses into one shared bucket too). Mirrors
    `evidence_cards.dependence_vector`'s conservative posture so a many-claim single-search cohort
    backs a principle as ONE independent study, not N -- additive alongside
    `supporting_kill_count`, whose distinct-claim semantics are unchanged."""
    known_cohorts = {r.cohort_id for r in rs if r.cohort_id}
    known_cohort_sources = {r.source_id for r in rs if r.cohort_id}
    unknown = [r for r in rs if not r.cohort_id]
    # Audit U-2 (mirrors evidence_cards.dependence_vector): a source already backing a known
    # cohort must not re-mint itself as a second unit via its unregistered claims.
    unknown_sources = {r.source_id for r in unknown} - known_cohort_sources
    return len(known_cohorts) + len(unknown_sources)


def _principle_row(
    *,
    level: str,
    label: str,
    kill_reason: str,
    rs: list[Record],
    current_year: int,
    half_life_years: float,
    min_kills: int,
    strategy_family: dict | None = None,
    domain: str | None = None,
) -> dict:
    rs = sorted(rs, key=_support_sort_key)
    newest, confidence = _principle_confidence(rs, current_year, half_life_years)
    example_claim_ids = sorted({_support_key(r) for r in rs if _support_key(r)})[:5]
    supporting = [r.id for r in rs]
    if level == "exact":
        components = "+".join(strategy_family["components"]) if strategy_family else label
        method = strategy_family["method"] if strategy_family else "single"
        statement = (
            f"{components} {_plural_method(method)} fail with '{kill_reason}': "
            f"{len(rs)} independent claims died this way. Treat matching composite claims as "
            "a review prior, then independently test the next claim."
        )
        meaning = (
            f"{components} {_plural_method(method)} repeatedly die with {kill_reason}; "
            "treat the exact family as a review prior, then independently test the next claim."
        )
        readable_key = f"principle-family-{_sanitize_id(label)}-{_sanitize_id(kill_reason)}"
    elif level == "method":
        statement = (
            f"{_plural_method(label)} fail with '{kill_reason}': {len(rs)} independent claims "
            "died this way. Treat matching method claims as a review prior, then independently "
            "test the next claim."
        )
        meaning = (
            f"{_plural_method(label)} repeatedly die with {kill_reason}; treat the method as a "
            "review prior, then independently test the next claim."
        )
        readable_key = f"principle-method-{_sanitize_id(label)}-{_sanitize_id(kill_reason)}"
    elif level == "component":
        statement = (
            f"{label}-containing strategies fail with '{kill_reason}': {len(rs)} independent "
            "claims died this way. Treat matching component claims as a review prior, then "
            "independently test the next claim."
        )
        meaning = (
            f"{label}-containing strategies repeatedly die with {kill_reason}; treat the component "
            "as a review prior, then independently test the next claim."
        )
        readable_key = f"principle-component-{_sanitize_id(label)}-{_sanitize_id(kill_reason)}"
    else:
        statement = (
            f"In the {label} domain, claims that fail with '{kill_reason}' recur: "
            f"{len(rs)} independent claims died this way. Treat new {label} claims as "
            f"likely to share this failure mode - but TEST them; this is a prior, not a verdict."
        )
        meaning = (
            f"{label} claims repeatedly die with {kill_reason}; treat the pattern as a review prior, "
            "then independently test the next claim."
        )
        readable_key = f"principle-{_sanitize_id(label)}-{_sanitize_id(kill_reason)}"
    lineage = _principle_lineage_identity(
        level=level,
        label=label,
        kill_reason=kill_reason,
        strategy_family=strategy_family,
    )
    pid = f"principle-{_content_hash(lineage)}"
    supporting_evidence_root = evidence_root(rs)
    row = {
        "principle_id": pid,
        "principle_key": readable_key,
        "principle_version_id": _principle_version_id(
            statement=statement,
            supporting_evidence_root=supporting_evidence_root,
            min_kills=min_kills,
            half_life_years=half_life_years,
        ),
        "evidence_root": supporting_evidence_root,
        "supersedes": None,
        "statement": statement,
        "domain": domain or label,
        "kill_reason": kill_reason,
        "family_level": level,
        "n_observations": len(rs),
        "supporting_kill_count": len(rs),
        "independent_evidence": _independent_evidence(rs),
        "example_claim_ids": example_claim_ids,
        "meaning": meaning,
        "supporting": supporting,
        "newest_evidence_year": newest,
        "evidence_through": str(current_year),
        "confidence": confidence,
        "caveat": "Advisory only (inform-never-gate). Built from structural kills, excludes "
                  "underpowered. Confidence decays with age; a stale kill does not bar a new test.",
    }
    if strategy_family is not None:
        row["strategy_family"] = strategy_family
    return row


def _family_or_none(r: Record) -> dict | None:
    return normalize_strategy_family(r.strategy_family)


def propose_principles(records: list[Record], current_year: int | None = None,
                       min_kills: Optional[int] = None, half_life_years: float = 4.0,
                       min_obs: Optional[int] = None,
                       evidence_through: str | int | None = None,
                       prior_principles: Iterable[Mapping[str, Any]] | None = None) -> list[dict]:
    """Power-aware principles from STRUCTURAL kills only. Confidence decays with the age of the
    supporting evidence (kills are conditional, not eternal). NO LLM here - a deterministic,
    auditable statement; an LLM phrasing pass can sit on top later, gated by reproduce-not-trust.

    This is a cross-run proposal distiller: it groups all recorded structural kills by the same
    reason and domain/class across the full corpus. The result is advisory only. Promotion into
    ``principles.jsonl`` or the trusted BrainStore remains a human P9 action.
    """
    current_year = _evidence_through_year(
        records, current_year=current_year, evidence_through=evidence_through)
    threshold = min_kills if min_kills is not None else (min_obs if min_obs is not None else 3)
    try:
        threshold = max(3, int(threshold))
    except (TypeError, ValueError):
        threshold = 3
    principles = []
    assigned: set[str] = set()
    structural = _unique_structural_records(records)

    exact_groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    fallback_groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in structural:
        # `r.structural` is the correct (and only needed) guardrail: an `underpowered` verdict
        # has structural=False and is already excluded. A genuine STRUCTURAL kill (e.g. 3-fold
        # sign-instability) is power-INDEPENDENT evidence the edge is broken, so it counts toward a
        # principle even on a thin sample. (Do NOT also exclude on power_sufficient — that wrongly
        # drops legitimate structural kills and was a real bug found in testing.)
        fam = _family_or_none(r)
        if fam is None:
            fallback_groups[(str(r.kill_reason), r.domain)].append(r)
            continue
        exact_groups[(str(r.kill_reason), family_key(fam))].append(r)

    for (kr, key), rs in sorted(exact_groups.items()):
        if len(rs) < threshold:
            continue
        fam = _family_or_none(rs[0])
        if fam is None:
            continue
        principles.append(_principle_row(
            level="exact", label=key, kill_reason=kr, rs=rs,
            current_year=current_year, half_life_years=half_life_years,
            min_kills=threshold,
            strategy_family=fam, domain=key,
        ))
        assigned.update(_support_key(r) for r in rs)

    method_groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in structural:
        if _support_key(r) in assigned:
            continue
        fam = _family_or_none(r)
        if fam is not None:
            method_groups[(str(r.kill_reason), fam["method"])].append(r)

    for (kr, method), rs in sorted(method_groups.items()):
        if len(rs) < threshold:
            continue
        principles.append(_principle_row(
            level="method", label=method, kill_reason=kr, rs=rs,
            current_year=current_year, half_life_years=half_life_years,
            min_kills=threshold,
            domain=method,
        ))
        assigned.update(_support_key(r) for r in rs)

    component_candidates: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for r in structural:
        if _support_key(r) in assigned:
            continue
        fam = _family_or_none(r)
        if fam is None:
            continue
        for component in fam["components"]:
            component_candidates[(str(r.kill_reason), component)].append(r)
    while True:
        available = {
            key: [r for r in rs if _support_key(r) not in assigned]
            for key, rs in component_candidates.items()
        }
        eligible = [
            (key, sorted(rs, key=_support_sort_key))
            for key, rs in available.items()
            if len(rs) >= threshold
        ]
        if not eligible:
            break
        (kr, component), rs = sorted(eligible, key=lambda item: (-len(item[1]), item[0]))[0]
        principles.append(_principle_row(
            level="component", label=component, kill_reason=kr, rs=rs,
            current_year=current_year, half_life_years=half_life_years,
            min_kills=threshold,
            domain=component,
        ))
        assigned.update(_support_key(r) for r in rs)

    for (kr, dom), rs in sorted(fallback_groups.items()):
        if len(rs) < threshold:
            continue
        principles.append(_principle_row(
            level="domain", label=dom, kill_reason=kr, rs=rs,
            current_year=current_year, half_life_years=half_life_years,
            min_kills=threshold,
            domain=dom,
        ))

    prior_versions = {
        str(row.get("principle_id")): str(row.get("principle_version_id"))
        for row in (prior_principles or [])
        if isinstance(row, Mapping)
        and row.get("principle_id")
        and row.get("principle_version_id")
    }
    for principle in principles:
        prior_version = prior_versions.get(principle["principle_id"])
        if prior_version and prior_version != principle["principle_version_id"]:
            principle["supersedes"] = prior_version

    return sorted(principles, key=lambda p: (
        -p["n_observations"], p["family_level"], p["domain"], p["kill_reason"]
    ))


def propose_contrastive_observations(
    records: list[Record],
    current_year: int | None = None,
    min_kills: int = 3,
    min_survivors: int = 2,
) -> list[dict]:
    """Describe a kill/non-kill contrast for human review without prescribing a rule.

    ``current_year`` is retained only for call compatibility; contrastive observations carry no
    confidence decay and do not use it.
    """
    del current_year
    kills_by_reason_domain = defaultdict(list)
    watch_or_supported_by_domain = defaultdict(list)
    tested_by_domain = Counter()
    for r in records:
        if r.verdict in {"kill", "underpowered", "watch", "research-supported"}:
            tested_by_domain[r.domain] += 1
        if r.structural and r.kill_reason:
            kills_by_reason_domain[(r.kill_reason, r.domain)].append(r.id)
        if r.verdict in ("watch", "research-supported"):
            watch_or_supported_by_domain[r.domain].append(r.id)

    observations = []
    for (reason, kdom), kill_ids in sorted(kills_by_reason_domain.items()):
        n_kills = len(kill_ids)
        if n_kills < min_kills:
            continue
        comparison_domains = {
            dom: sorted(ids)
            for dom, ids in watch_or_supported_by_domain.items()
            if dom != kdom and len(ids) >= min_survivors
        }
        if not comparison_domains:
            continue
        n_tested = max(n_kills, int(tested_by_domain[kdom]))
        kill_rate = n_kills / n_tested
        comparison_text = ", ".join(
            f"{domain} ({len(ids)} watch/research-supported)"
            for domain, ids in sorted(comparison_domains.items())
        )
        observation_id = f"contrastive-observation-{kdom}-{reason}"
        observations.append({
            # ``principle_id`` and ``survivor_domains`` are compatibility aliases for existing
            # read-only consumers. The semantic identity is the observation kind/id.
            "principle_id": observation_id,
            "observation_id": observation_id,
            "kind": "contrastive_observation",
            "type": "contrastive_observation",
            "statement": (
                f"In the {kdom} class, {n_kills} of {n_tested} tested claims "
                f"({kill_rate:.1%}) died via '{reason}'; the comparison observations in "
                f"{comparison_text} did not. This is an observation, not a recommendation."
            ),
            "kill_reason": reason,
            "kill_domain": kdom,
            "n_kills": n_kills,
            "n_kill_domain_tested": n_tested,
            "kill_rate": round(kill_rate, 4),
            "comparison_domains": {d: ids[:3] for d, ids in comparison_domains.items()},
            "survivor_domains": {d: ids[:3] for d, ids in comparison_domains.items()},
            "n_survivor_domains": len(comparison_domains),
            "caveat": (
                "Human-facing description only. Watch/research-supported means not falsified at "
                "that verdict, not true; this observation must not rank or select generated candidates."
            ),
        })
    return sorted(observations, key=lambda row: (-row["n_kills"], row["observation_id"]))


def propose_contrastive_principles(records: list[Record], current_year: int | None = None,
                                   min_kills: int = 3, min_survivors: int = 2) -> list[dict]:
    """Compatibility alias; emitted rows are descriptive contrastive observations."""
    return propose_contrastive_observations(
        records,
        current_year=current_year,
        min_kills=min_kills,
        min_survivors=min_survivors,
    )


def similarity_links(records: list[Record], threshold: float = 0.6, max_links: int = 50) -> list[dict]:
    """Advisory text-similarity edges between claim statements. FLAGS related prior verdicts and
    surfaces the DIFFERENCE — never implies 'skip testing'. (Lightweight difflib; embeddings later.)"""
    out = []
    n = len(records)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = records[i], records[j]
            if not a.statement or not b.statement:
                continue
            sim = difflib.SequenceMatcher(None, a.statement.lower(), b.statement.lower()).ratio()
            if sim >= threshold:
                out.append({"a": a.id, "b": b.id, "similarity": round(sim, 3),
                            "a_verdict": a.verdict, "b_verdict": b.verdict,
                            "note": "RELATED prior verdict — review the difference; does NOT mean skip testing."})
    return sorted(out, key=lambda l: -l["similarity"])[:max_links]


def discover(
    records: list[Record],
    current_year: int | None = None,
    *,
    evidence_through: str | int | None = None,
    prior_principles: Iterable[Mapping[str, Any]] | None = None,
) -> Connections:
    """Run the full advisory connection-discovery over a verdict corpus."""
    records = [record for record in records if record.verdict != "duplicate"]
    current_year = _evidence_through_year(
        records, current_year=current_year, evidence_through=evidence_through)
    structural = [r for r in records if r.structural]
    c = Connections(
        failure_clusters=failure_clusters(records),
        cross_domain=cross_domain_links(records),
        principles=propose_principles(
            records,
            current_year=current_year,
            prior_principles=prior_principles,
        ),
        contrastive=propose_contrastive_observations(records, current_year=current_year),
        similarity_links=similarity_links(records),
        stats={"n_records": len(records), "n_structural_kills": len(structural),
               "n_underpowered": sum(1 for r in records if r.power_sufficient is False),
               "verdicts": dict(Counter(r.verdict for r in records)),
               "domains": dict(Counter(r.domain for r in records))},
    )
    return c
