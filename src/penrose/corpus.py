"""Deterministic, provenance-linked abstraction corpus (advisory; inform-never-gate)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from . import config, evidence_cards, storage
from .brain import source_is_unanchored
from .corpus_epoch_meta import stamp_epoch
from .runtime import RuntimeContext


# A reserve vintage is reusable only behind a predeclared, finite attempt
# budget.  Keep the default deliberately small and apply it at validation time
# so an omitted field can never become an unbounded reserve by accident.
DEFAULT_CONFIRMATION_EPOCH_MAX_TESTS = 20
DEFAULT_CONFIRMATION_POWER_POLICY = {
    "power_alpha": 0.05,
    "target_power": 0.80,
    "winner_curse_haircut": 0.75,
    "annual_sharpe_cap": 1.5,
    "min_raw_bars": 60,
}


def _anchored_safe(source_type) -> bool:
    """True only for a recognized, anchored source_type. Unknown/malformed -> False (excluded):
    fail-soft (never raises during a corpus rebuild) and fail-closed (firewall-safe). Mirrors the
    defensive posture in retrieval._eligible."""
    try:
        return not source_is_unanchored(str(source_type or "external_source"))
    except Exception:  # noqa: BLE001
        return False


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def _identity_slug(value) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"[^a-z0-9_-]+", "-", text)
    return text.strip("-_")


def _normalize_family_identity(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    components_raw = raw.get("components")
    if not isinstance(components_raw, (list, tuple)):
        return None
    components = sorted({
        component for component in (_identity_slug(x) for x in components_raw)
        if component
    })
    if not components:
        return None
    return {
        "components": components,
        "method": _identity_slug(raw.get("method")) or None,
        "driver": _identity_slug(raw.get("driver")) or None,
    }


def _family_identity(c: dict) -> dict | None:
    p = c.get("data_provenance") if isinstance(c.get("data_provenance"), dict) else {}
    raw_candidates = [
        p.get("family_identity"),
        c.get("family_identity"),
    ]
    for key in ("claim_spec", "spec"):
        container = c.get(key)
        if isinstance(container, dict):
            raw_candidates.append(container.get("family_identity"))
    for raw in raw_candidates:
        normalized = _normalize_family_identity(raw)
        if normalized is not None:
            return normalized
    return None


def _identity_components_key(identity: dict) -> str:
    return "+".join(identity["components"])


def _identity_specific_key(identity: dict) -> str:
    parts = [_identity_components_key(identity)]
    if identity.get("method"):
        parts.append(identity["method"])
    if identity.get("driver"):
        parts.append(identity["driver"])
    return "|".join(parts)


def _domain(c: dict) -> str:
    identity = _family_identity(c)
    if identity is not None:
        return _identity_specific_key(identity)
    p = c.get("data_provenance") or {}
    return str(p.get("data_domain") or p.get("domain") or "general")


def _family(c: dict) -> str:
    identity = _family_identity(c)
    if identity is not None:
        return _identity_specific_key(identity)
    p = c.get("data_provenance") or {}
    return str(p.get("strategy_family") or p.get("family") or _domain(c))


def _family_keys(c: dict) -> list[tuple[str, str | None]]:
    identity = _family_identity(c)
    if identity is None:
        return [(_family(c), None)]
    ordered = []
    if identity.get("method") or identity.get("driver"):
        ordered.append((_identity_specific_key(identity), "specific"))
    ordered.append((_identity_components_key(identity), "components"))
    ordered.extend((component, "component") for component in identity["components"])
    seen = set()
    out = []
    for key, granularity in ordered:
        if key and key not in seen:
            seen.add(key)
            out.append((key, granularity))
    return out


def _direction(c: dict) -> str:
    direction = str(c.get("evidence_direction", "unknown")).lower()
    return direction if direction in {"positive", "negative"} else "unknown"


def _id(prefix: str, parts) -> str:
    h = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]
    return f"{prefix}-{h}"


def _claim_key(c: dict) -> str:
    text = str(c.get("reusable_principle") or c.get("statement") or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _year(value: object) -> int | None:
    match = re.search(r"\b((?:19|20|21)\d\d)\b", str(value or ""))
    return int(match.group(1)) if match else None


def _evidence_through_year(
    rows: list[dict],
    *,
    current_year: int | None = None,
    evidence_through: str | int | None = None,
) -> int:
    """Resolve confidence decay from declared or corpus-derived evidence, never wall clock."""
    declared = evidence_through if evidence_through is not None else current_year
    declared_year = _year(declared)
    if declared_year is not None:
        return declared_year
    years = [year for year in (_year(row.get("created_at")) for row in rows)
             if year is not None]
    return max(years, default=1970)


def _confidence(rows: list[dict], evidence_through_year: int) -> float:
    vals = []
    for row in rows:
        try:
            year = int(str(row.get("created_at", ""))[:4])
        except (TypeError, ValueError):
            year = evidence_through_year
        vals.append(0.5 ** (
            max(0, evidence_through_year - year) / config.CORPUS_HALF_LIFE_YEARS))
    return round(sum(vals) / max(1, len(vals)), 4)


def _distinct_claim_ids(rows: list[dict]) -> set[str]:
    """Support must count independent EVIDENCE (distinct source claims), not rows: a single claim
    re-scored/re-extracted many times (a repeated test claim, a re-run) must not mint a
    "principle" on its own. Rows without a source_claim_id contribute to provenance but never to
    support."""
    return {str(r.get("source_claim_id")) for r in rows if r.get("source_claim_id")}


def _family_projection(value: object) -> dict | None:
    """Project a recorded strategy family through the corpus's canonical family parser."""
    if value in (None, ""):
        return None
    provenance = (
        {"family_identity": value}
        if isinstance(value, dict)
        else {"strategy_family": value}
    )
    return {"data_provenance": provenance}


def near_triad_families(
    cards: list[dict] | None = None,
    *,
    min_support: int | None = None,
    constraint_entries: list[dict] | None = None,
    context: RuntimeContext | None = None,
) -> list[dict]:
    """Return advisory sourcing priorities that are one or more kills short of a triad.

    The default input is the latest-live evidence-card view. Admission delegates to
    ``evidence_cards.corpus_eligibility`` and support delegates to this module's canonical
    family expansion and distinct-source-claim counter. Constraint-ledger rows only annotate
    this advisory view; they never contribute support or alter corpus minting.
    """
    if cards is None:
        cards = evidence_cards.build_cards(context=context)
    threshold = int(min_support or config.CORPUS_MIN_SUPPORT)
    if threshold <= 1:
        return []

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for card in cards:
        eligible, _reason = evidence_cards.corpus_eligibility(card)
        if not eligible or card.get("verdict") != "kill":
            continue
        projection = _family_projection(card.get("strategy_family") or card.get("family"))
        if projection is None:
            continue
        row = {
            **projection,
            "source_claim_id": card.get("claim_id"),
            "evidence_direction": "negative",
        }
        direction = _direction(row)
        for family, _granularity in _family_keys(row):
            grouped[(family, direction)].append(row)

    if constraint_entries is None:
        # Keep the empirical corpus boundary one-way: only this advisory helper imports the
        # non-evidential ledger, while build/build_files remain completely ledger-independent.
        from . import constraint_ledger

        constraint_entries = constraint_ledger.read_effective(
            context.paths.constraint_ledger if context is not None else None
        )
    measured_families: set[str] = set()
    for entry in constraint_entries:
        if not isinstance(entry, dict) or entry.get("basis") != "measured":
            continue
        projection = _family_projection(entry.get("family"))
        if projection is not None:
            measured_families.update(family for family, _ in _family_keys(projection))

    priorities = []
    for (family, direction), rows in sorted(grouped.items()):
        claim_ids = sorted(_distinct_claim_ids(rows))
        support_count = len(claim_ids)
        if not 0 < support_count < threshold:
            continue
        deprioritized = family in measured_families
        priorities.append({
            "family": family,
            "direction": direction,
            "support_count": support_count,
            "needed": threshold - support_count,
            "example_claim_ids": claim_ids,
            "measured_cost_infeasible": deprioritized,
            "deprioritized": deprioritized,
        })

    priorities.sort(key=lambda row: (
        -row["support_count"],
        row["deprioritized"],
        row["family"],
        row["direction"],
    ))
    return priorities


def _representative_rows(rows: list[dict]) -> list[dict]:
    """One row per distinct source_claim_id, for a deduplicated confidence basis: the newest by
    created_at, tie-broken deterministically by the lexicographically-smallest concept_id. Rows
    without a source_claim_id are dropped (they carry no independent-evidence weight either)."""
    by_claim: dict[str, dict] = {}
    for row in rows:
        claim_id = row.get("source_claim_id")
        if not claim_id:
            continue
        claim_id = str(claim_id)
        current = by_claim.get(claim_id)
        if current is None:
            by_claim[claim_id] = row
            continue
        candidate_key = (str(row.get("created_at", "")), str(row.get("concept_id", "")))
        current_key = (str(current.get("created_at", "")), str(current.get("concept_id", "")))
        if candidate_key[0] > current_key[0] or (
                candidate_key[0] == current_key[0] and candidate_key[1] < current_key[1]):
            by_claim[claim_id] = row
    return [by_claim[k] for k in sorted(by_claim)]


def _dependence_fields(distinct_claims: set[str], cohort_index: dict[str, dict]) -> dict:
    """The dependence vector for a group of distinct claims, reusing
    `evidence_cards.dependence_vector`'s exact math over pseudo-cards built from `cohort_index`
    (claim_id -> {"cohort_id", "source_id"}). A claim absent from `cohort_index` (no caller-
    supplied join, or a claim the join genuinely has no cohort/source data for) contributes
    (cohort_id=None, source_id=None) -- the same conservative "unknown, collapse to one shared
    bucket" posture `evidence_cards.dependence_vector` already implements."""
    pseudo_cards = [
        {"claim_id": cid, "cohort_id": (cohort_index.get(cid) or {}).get("cohort_id"),
         "source_id": (cohort_index.get(cid) or {}).get("source_id")}
        for cid in distinct_claims
    ]
    return evidence_cards.dependence_vector(pseudo_cards)


def _independence_bucket_key(claim_id: str, cohort_index: dict[str, dict]) -> str:
    info = cohort_index.get(claim_id) or {}
    cohort_id = info.get("cohort_id")
    if cohort_id:
        return f"cohort:{cohort_id}"
    return f"source:{info.get('source_id')}"  # an unknown source_id (None) is still ONE bucket


def _independence_representative_rows(rows: list[dict], cohort_index: dict[str, dict]) -> list[dict]:
    """One row per INDEPENDENT EVIDENCE UNIT (cohort, or an unknown-cohort/source bucket) -- a
    further collapse beyond `_representative_rows`'s one-row-per-claim. `_confidence`'s average
    must not be swamped by a many-claim single-search cohort (a 45-member cohort must count as
    ONE unit here, exactly as `evidence_cards.dependence_vector` counts it as one
    `independence_basis` unit). Same tie-break as `_representative_rows`: newest by `created_at`,
    then lexicographically-smallest `concept_id`."""
    per_claim = _representative_rows(rows)  # one row per distinct source_claim_id, newest wins
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in per_claim:
        key = _independence_bucket_key(str(row.get("source_claim_id")), cohort_index)
        buckets[key].append(row)
    units = []
    for bucket_rows in buckets.values():
        max_created = max(str(r.get("created_at", "")) for r in bucket_rows)
        candidates = [r for r in bucket_rows if str(r.get("created_at", "")) == max_created]
        units.append(min(candidates, key=lambda r: str(r.get("concept_id", ""))))
    return units


def _footprint(rows: list[dict]) -> dict:
    domains, datasets, periods = set(), set(), []
    for row in rows:
        p = row.get("data_provenance") or {}
        row_domains = p.get("data_domains") or (
            [p.get("data_domain")] if p.get("data_domain") else [])
        domains.update(map(str, row_domains))
        datasets.update(map(str, p.get("datasets") or []))
        periods.extend(x for x in (p.get("periods") or []) if isinstance(x, dict))
    periods = sorted({(str(x.get("start", "")), str(x.get("end", ""))) for x in periods})
    return {"data_domains": sorted(domains), "datasets": sorted(datasets),
            "periods": [{"start": a, "end": b} for a, b in periods if a and b]}


def node_maturity(level: object, support_count: object = None) -> str:
    """Return the internal generation maturity for one corpus node.

    Levels encode their support floor: observations are single-support seeds, recurring specific
    claims have support >=2, and production family/cross-family abstractions have support >=3.
    ``support_count`` is accepted to make that derivation explicit at call sites; it never
    promotes a lower-level node or changes the family-principle minting threshold.
    """
    del support_count
    if level in {"family_principle", "cross_family_mechanism"}:
        return "established"
    if level == "specific_claim":
        return "provisional"
    return "seed"


def build(concepts: list[dict], *, min_support: int | None = None,
          current_year: int | None = None, cohort_index: dict[str, dict] | None = None,
          corpus_epoch_id: str | None = None,
          evidence_through: str | int | None = None) -> dict:
    """``cohort_index`` (claim_id -> {"cohort_id", "source_id"}, from
    `evidence_cards.claim_cohort_index`) is optional and defaults to empty: a caller that doesn't
    supply one gets the fully-conservative posture (every claim's cohort/source are unknown, so
    each family/specific_claim collapses to `independence_basis == 1` -- nothing is known to
    justify counting distinct claims as distinct studies). `build_files` (the production entry
    point) always supplies the real join."""
    min_support = int(min_support or config.CORPUS_MIN_SUPPORT)
    cohort_index = cohort_index or {}
    if corpus_epoch_id is not None:
        concepts = [c for c in concepts if c.get("corpus_epoch_id") == corpus_epoch_id]
    current_year = _evidence_through_year(
        concepts, current_year=current_year, evidence_through=evidence_through)
    nodes, edges = [], []
    for c in sorted(concepts, key=lambda x: str(x.get("concept_id"))):
        nodes.append({**c, "node_id": c.get("concept_id"), "level": "observation",
                      "family": _family(c), "maturity": node_maturity("observation", 1)})
    recurring = defaultdict(list)
    for c in concepts:
        if _direction(c) == "unknown":
            continue
        recurring[(_claim_key(c), _direction(c))].append(c)
    specific_claims = []
    for (key, direction), rows in sorted(recurring.items()):
        rows = sorted(rows, key=lambda x: str(x.get("concept_id")))
        # S6F-1: "recurring" means across INDEPENDENT claims, not repeated observations of the
        # same claim (a re-run, a re-scored decision) -- support_count is the distinct-claim count.
        distinct_claims = _distinct_claim_ids(rows)
        if not key or len(distinct_claims) < 2:
            continue
        dep = _dependence_fields(distinct_claims, cohort_index)
        node = {"node_id": _id("specific", [key, direction]),
                "level": "specific_claim", "direction": direction,
                "statement": str(rows[0].get("reusable_principle")
                                 or rows[0].get("statement", "")),
                "support_count": len(distinct_claims),
                "maturity": node_maturity("specific_claim", len(distinct_claims)),
                "families": sorted({_family(r) for r in rows}),
                "provenance": [r.get("concept_id") for r in rows],
                "n_claims": dep["n_claims"], "n_cohorts_known": dep["n_cohorts_known"],
                "unknown_cohort_claims": dep["unknown_cohort_claims"],
                "n_sources": dep["n_sources"], "independence_basis": dep["independence_basis"],
                "caveat": "Recurring observation, not an independent verdict."}
        specific_claims.append(node); nodes.append(node)
        edges += [{"from": r.get("concept_id"), "to": node["node_id"], "type": "recurs_as"}
                  for r in rows]
    grouped = defaultdict(lambda: {"rows": [], "granularities": set()})
    for c in concepts:
        if _direction(c) == "unknown":
            continue
        for family, granularity in _family_keys(c):
            group = grouped[(family, _direction(c))]
            group["rows"].append(c)
            if granularity:
                group["granularities"].add(granularity)
    families = []
    granularity_rank = {"specific": 0, "components": 1, "component": 2}
    for (family, direction), group in sorted(grouped.items()):
        rows = group["rows"]
        rows = sorted(rows, key=lambda x: str(x.get("concept_id")))
        # S6F-1: support_count is the number of DISTINCT source claims, not len(rows) -- 150
        # reruns of one test claim (or one real claim scored many times) must not mint a
        # support-150 "principle". _confidence gets the same deduplicated (one row per claim) basis.
        distinct_claims = _distinct_claim_ids(rows)
        if len(distinct_claims) < min_support:
            continue
        dep = _dependence_fields(distinct_claims, cohort_index)
        node = {"node_id": _id("family", [family, direction]),
                "level": "family_principle", "family": family, "direction": direction,
                "statement": f"{direction.title()} evidence recurs in {family} under recorded boundaries.",
                "support_count": len(distinct_claims),
                "maturity": node_maturity("family_principle", len(distinct_claims)),
                # S6F-2: confidence's basis is the INDEPENDENCE basis (cohort-aware), not the
                # distinct-claim count -- a 45-member single-search cohort must decay-average as
                # ONE unit, never 45 (see _independence_representative_rows). support_count above
                # stays the distinct-claim count deliberately: it is the floor, not the basis.
                "confidence": _confidence(
                    _independence_representative_rows(rows, cohort_index), current_year),
                "provenance": [r.get("concept_id") for r in rows],
                "data_provenance": _footprint(rows),
                "n_claims": dep["n_claims"], "n_cohorts_known": dep["n_cohorts_known"],
                "unknown_cohort_claims": dep["unknown_cohort_claims"],
                "n_sources": dep["n_sources"], "independence_basis": dep["independence_basis"],
                "caveat": "Advisory prior only; every new claim is tested independently."}
        if group["granularities"]:
            node["granularity"] = sorted(group["granularities"],
                                         key=lambda x: granularity_rank[x])[0]
        families.append(node); nodes.append(node)
        edges += [{"from": r.get("concept_id"), "to": node["node_id"], "type": "supports"}
                  for r in rows]
    mechanisms = []
    by_direction = defaultdict(list)
    for node in families:
        by_direction[node["direction"]].append(node)
    for direction, rows in sorted(by_direction.items()):
        domains = {next((_domain(c) for c in concepts if c.get("concept_id") in r["provenance"]),
                        r["family"]) for r in rows}
        if len(domains) < 2:
            continue
        node = {"node_id": _id("cross-family", [direction, sorted(domains)]),
                "level": "cross_family_mechanism", "direction": direction,
                "statement": f"A {direction} mechanism recurs across distinct data families.",
                "families": sorted(r["family"] for r in rows), "data_domains": sorted(domains),
                # S6E-1: count DISTINCT supporting kills (union of provenance), not sum(support_count) — a kill
                # can back both its specific and component family_principle, so summing double-counts it.
                "support_count": len({pid for r in rows for pid in (r.get("provenance") or [])}),
                "maturity": node_maturity(
                    "cross_family_mechanism",
                    len({pid for r in rows for pid in (r.get("provenance") or [])}),
                ),
                "provenance": [r["node_id"] for r in rows],
                "data_provenance": _footprint(rows),
                "caveat": "Candidate synthesis input, not a verdict."}
        mechanisms.append(node); nodes.append(node)
        edges += [{"from": r["node_id"], "to": node["node_id"], "type": "abstracts_to"}
                  for r in rows]
    generated_at = max((str(c.get("created_at", "")) for c in concepts),
                       default="1970-01-01T00:00:00+00:00")
    graph = {"schema_version": 1, "generated_at": generated_at,
             "levels": {"observation": len(concepts), "specific_claim": len(specific_claims),
                        "family_principle": len(families),
                        "cross_family_mechanism": len(mechanisms)},
             "nodes": nodes, "edges": edges}
    if corpus_epoch_id is not None:
        graph["corpus_epoch_id"] = corpus_epoch_id
    else:
        stamp_epoch(graph)
    return graph


def reserve_intersects(provenance: dict, reserve: dict | None = None) -> bool:
    reserve = reserve or config.CONFIRMATION_RESERVE
    epochs = reserve.get("epochs") or [reserve]
    for epoch in epochs:
        for key in ("data_domains", "datasets"):
            left = provenance.get(key) or ([provenance.get(key[:-1])] if provenance.get(key[:-1]) else [])
            if set(map(str, left)) & set(map(str, epoch.get(key, []))):
                return True
        for left in provenance.get("periods", []) or []:
            for right in epoch.get("periods", []) or [epoch]:
                ls, le = str(left.get("start", "")), str(left.get("end", ""))
                rs, re = str(right.get("start", "")), str(right.get("end", ""))
                if ls and le and rs and re and max(ls, rs) <= min(le, re):
                    return True
    return False


def validate_reserve_epoch_id(value: object) -> str:
    """Return one filesystem-safe reserve epoch id without normalizing it.

    Confirmation uses the id as the basename for checkpoints and semantic burn
    locks.  Keep this contract deliberately ASCII and identical at reserve
    validation and the final filesystem boundary: aliases, separators,
    controls, Unicode lookalikes, and overlong names are refusals, never values
    to trim or rewrite.
    """
    if (not isinstance(value, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", value)
            or value in {".", ".."}
            or ".." in value):
        raise ValueError(
            "reserve epoch_id must be 1-96 ASCII filename characters without aliases or traversal"
        )
    return value


def _structurally_valid_reserve_epochs(reserve: dict | None = None) -> list[dict]:
    reserve = config.CONFIRMATION_RESERVE if reserve is None else reserve
    if not isinstance(reserve, dict):
        return []
    out = []
    for epoch in reserve.get("epochs") or []:
        if not isinstance(epoch, dict):
            continue
        start, end = str(epoch.get("start", "")), str(epoch.get("end", ""))
        try:
            epoch_id = validate_reserve_epoch_id(epoch.get("epoch_id"))
        except ValueError:
            # One unsafe id invalidates the reserve rather than silently
            # dropping that epoch and confirming against a different set.
            return []
        max_tests = epoch.get("max_tests", DEFAULT_CONFIRMATION_EPOCH_MAX_TESTS)
        if (isinstance(max_tests, bool) or not isinstance(max_tests, int)
                or max_tests <= 0):
            return []
        policy = dict(DEFAULT_CONFIRMATION_POWER_POLICY)
        for key in policy:
            if key in epoch:
                policy[key] = epoch[key]
        try:
            for key in ("power_alpha", "target_power", "winner_curse_haircut", "annual_sharpe_cap"):
                value = float(policy[key])
                if (not math.isfinite(value) or value <= 0
                        or (key == "target_power" and value >= 1)):
                    return []
                policy[key] = value
            policy["min_raw_bars"] = int(policy["min_raw_bars"])
            if policy["min_raw_bars"] < 60:
                return []
        except (TypeError, ValueError):
            return []
        # Slice 6 derives candidate power from the immutable discovery effect; raw bundle
        # size is an evaluator gate, so an epoch cannot predeclare an easier effect floor.
        if epoch_id and start and end and start <= end:
            out.append({**epoch, "epoch_id": epoch_id, "start": start, "end": end,
                        "max_tests": max_tests, "power_contract_epoch": policy})
    # Filesystems in common deployments may compare names case-insensitively.
    # Preserve the operator's original spelling, but refuse a reserve whose
    # semantic burn/checkpoint names alias under ASCII case folding.
    if len({x["epoch_id"].casefold() for x in out}) != len(out):
        return []
    ordered = sorted(out, key=lambda x: (x["start"], x["end"], x["epoch_id"]))
    for left, right in zip(ordered, ordered[1:]):
        if right["start"] <= left["end"]:
            return []
    return out


def _reserve_power_value(epoch: dict) -> int | None:
    value = epoch.get("min_effective_obs")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def reserve_epoch_status(
    reserve: dict | None = None,
    *,
    min_effective_obs_floor: int | None = None,
) -> dict:
    """Describe reserve configuration without treating inadequate epochs as usable."""
    reserve = config.CONFIRMATION_RESERVE if reserve is None else reserve
    raw_epochs = reserve.get("epochs") if isinstance(reserve, dict) else None
    raw_epochs = raw_epochs if isinstance(raw_epochs, list) else []
    epochs = _structurally_valid_reserve_epochs(reserve)
    try:
        floor = int(
            config.DSR_DECISION["min_oos_bars"]
            if min_effective_obs_floor is None
            else min_effective_obs_floor
        )
    except (KeyError, TypeError, ValueError):
        floor = 0
    adequate = [epoch for epoch in epochs
                if (_reserve_power_value(epoch) or 0) >= max(1, floor)]
    if not raw_epochs:
        status = "unconfigured"
    elif not epochs:
        status = "invalid"
    elif not adequate:
        status = "inadequate"
    else:
        status = "adequate"
    return {
        "status": status,
        "epochs": epochs,
        "adequate_epochs": adequate,
        "invalid_power_epochs": [epoch["epoch_id"] for epoch in epochs
                                  if epoch not in adequate],
        "min_effective_obs_floor": floor,
    }


def configured_reserve_epochs(
    reserve: dict | None = None,
    *,
    min_effective_obs_floor: int | None = None,
) -> list[dict]:
    """Return only structurally valid reserve epochs with adequate declared power."""
    return reserve_epoch_status(
        reserve, min_effective_obs_floor=min_effective_obs_floor
    )["adequate_epochs"]


def provenance_checkable(provenance: dict, reserve: dict | None = None,
                         *, require_power: bool = True) -> bool:
    """True when lineage contains enough dimensions to prove reserve independence."""
    epochs = (configured_reserve_epochs(reserve) if require_power
              else _structurally_valid_reserve_epochs(reserve))
    if not epochs or not provenance.get("periods"):
        return False
    if any(epoch.get("datasets") for epoch in epochs) and not provenance.get("datasets"):
        return False
    if any(epoch.get("data_domains") for epoch in epochs):
        domains = provenance.get("data_domains") or (
            [provenance.get("data_domain")] if provenance.get("data_domain") else [])
        if not domains:
            return False
    return True


def _safe_cohort_index(*, context: RuntimeContext | None = None) -> dict[str, dict]:
    """The real claim_id -> {cohort_id, source_id} join, fail-soft: an evidence-cards join failure
    (a corrupt ledger, an unreadable spec) must never block a corpus rebuild -- it only means every
    claim falls back to the fully-conservative "unknown" posture `build`'s default already uses."""
    try:
        return evidence_cards.claim_cohort_index(context=context)
    except Exception:  # noqa: BLE001
        return {}


def _kill_cluster_family(row: dict) -> str:
    """Return the corpus-family label for one distilled structural-kill cluster.

    ``learning.distill_principles`` is the sole clusterer.  Its exact-family rows
    carry the normalized structured identity; its deliberate method/component/
    domain rollups use ``domain`` as the family label.  Keeping that mapping here
    makes the node projection a formatting step, not a competing clustering rule.
    """
    identity = row.get("strategy_family")
    if isinstance(identity, dict):
        projection = _family_projection(identity)
        if projection is not None:
            return _family(projection)
    return str(row.get("domain") or "general")


def _adjudicated_kill_principle_nodes(
    *,
    decisions_path: Path,
    analysis_path: Path,
    corpus_epoch_id: str | None,
    context: RuntimeContext,
    min_support: int,
    evidence_through: str | int | None,
    generation_grounding: dict | None = None,
) -> list[dict]:
    """Project the shared generation distillation's structural-kill principles into nodes.

    This deliberately never reads ``principles_proposed``:
    a proposed principle remains P9-review-only.  Structural kills themselves are
    adjudicated evidence, so a recurring kill boundary can be generation grounding
    without promoting an unreviewed proposal.  Production generation supplies the
    evidence-root-matched shared grounding artifact.  The direct distillation fallback is
    retained only for explicit replay cutoffs and minimal legacy callers that do not expose
    the Phase 3 connection paths.
    Contrastive observations are deliberately absent: they are human-facing descriptions,
    never synthesis grounding or candidate-ranking input.
    """
    if generation_grounding is not None:
        clusters = generation_grounding.get("principles") or []
    else:
        from .learning import distill_principles, load_decision_records

        records = load_decision_records(
            decisions_path,
            analysis_path,
            corpus_epoch_id=corpus_epoch_id,
            context=context,
        )
        clusters = distill_principles(
            records=records,
            min_kills=min_support,
            evidence_through=evidence_through,
        )
    nodes = []
    for cluster in clusters:
        try:
            support_count = int(cluster.get("supporting_kill_count", 0))
        except (TypeError, ValueError):
            continue
        # Defense in depth: the clusterer has this floor too, but a malformed
        # proposal-shaped row must never lower the corpus grounding gate.
        if support_count < min_support:
            continue
        principle_id = str(cluster.get("principle_id") or "").strip()
        if not principle_id:
            continue
        supporting = sorted({str(x) for x in cluster.get("supporting", []) if x})
        claim_ids = sorted({str(x) for x in cluster.get("example_claim_ids", []) if x})
        nodes.append({
            "node_id": principle_id,
            "level": "family_principle",
            "family": _kill_cluster_family(cluster),
            "direction": "negative",
            "statement": str(cluster.get("statement") or "")[:1000],
            "support_count": support_count,
            "maturity": node_maturity("family_principle", support_count),
            "confidence": cluster.get("confidence", 0.0),
            "evidence_through": cluster.get("evidence_through"),
            "principle_version_id": cluster.get("principle_version_id"),
            "principle_evidence_root": cluster.get("evidence_root"),
            "provenance": supporting,
            "data_provenance": {
                "evidence_kind": "adjudicated_structural_kill_cluster",
                "source_claim_ids": claim_ids,
                "corpus_evidence_root": (
                    generation_grounding.get("corpus_evidence_root")
                    if generation_grounding is not None else None
                ),
                "principle_version_id": cluster.get("principle_version_id"),
            },
            "kill_reason": cluster.get("kill_reason"),
            "family_level": cluster.get("family_level"),
            "independent_evidence": cluster.get("independent_evidence"),
            "caveat": str(cluster.get("caveat") or
                          "Adjudicated kill boundary; every new claim is tested independently."),
        })
    return sorted(nodes, key=lambda node: str(node["node_id"]))


def build_files(
    concepts_path: Path | None = None,
    *,
    corpus_epoch_id: str | None = None,
    context: RuntimeContext | None = None,
    evidence_through: str | int | None = None,
    generation_grounding: dict | None = None,
) -> dict:
    if not configured_reserve_epochs():
        raise RuntimeError(
            "`generate specs` needs a confirmation reserve: corpus-derived specs must be confirmed "
            "on data the generator never saw, so declare distinct blind epochs in "
            "PENROSE_CONFIRMATION_RESERVE (each with a unique epoch_id + non-overlapping start/end "
            "+ adequate min_effective_obs). Run `penrose generate` to see readiness. If you just "
            "want testable hypotheses the referee routes, use `penrose generate claims`.")
    context = context or RuntimeContext.from_config()
    paths = context.paths
    concepts = [
        c for c in _read(Path(concepts_path or paths.concepts))
        if provenance_checkable(c.get("data_provenance") or {})
        and not reserve_intersects(c.get("data_provenance") or {})
        and _anchored_safe(c.get("source_type"))
    ]
    graph = build(
        concepts,
        cohort_index=_safe_cohort_index(context=context),
        corpus_epoch_id=corpus_epoch_id,
        evidence_through=evidence_through,
    )
    if generation_grounding is None and evidence_through is None:
        required = ("decisions_log", "analysis_index")
        if all(hasattr(paths, name) for name in required) and (
            hasattr(paths, "connections_json") or hasattr(paths, "root")
        ):
            from .generation_grounding import load_generation_grounding
            generation_grounding = load_generation_grounding(
                context=context,
                corpus_epoch_id=corpus_epoch_id,
            )
    # The concepts projection remains useful but is lossy: conservative extraction
    # often leaves otherwise-related adjudicated kills without matching concept prose.
    # Add the exact structural-kill clusters emitted by `distill` as standard,
    # negative family-principle nodes.  Do not read proposals here: P9 review is
    # still required for any unadjudicated proposal to become trusted knowledge.
    kill_nodes = _adjudicated_kill_principle_nodes(
        decisions_path=Path(getattr(paths, "decisions_log", config.DECISIONS_LOG)),
        analysis_path=Path(getattr(paths, "analysis_index", config.ANALYSIS_INDEX)),
        corpus_epoch_id=corpus_epoch_id,
        context=context,
        min_support=int(config.CORPUS_MIN_SUPPORT),
        evidence_through=evidence_through,
        generation_grounding=generation_grounding,
    )
    existing_ids = {str(node.get("node_id")) for node in graph["nodes"]}
    kill_nodes = [node for node in kill_nodes if node["node_id"] not in existing_ids]
    if kill_nodes:
        graph["nodes"].extend(kill_nodes)
        # ``build`` always emits this counter.  The conditional preserves the
        # byte-level compatibility envelope used by older projection callers
        # that supply a deliberately minimal graph fixture.
        if isinstance(graph.get("levels"), dict):
            graph["levels"]["family_principle"] = (
                int(graph["levels"].get("family_principle", 0)) + len(kill_nodes)
            )
    if generation_grounding is not None:
        from .generation_grounding import grounding_receipt
        graph["generation_grounding"] = grounding_receipt(generation_grounding)
    corpus_payload = json.dumps(graph, indent=2, default=str).encode("utf-8")
    storage.atomic_replace(paths.corpus_json, corpus_payload)
    graph_payload = "".join(
        json.dumps(edge) + "\n" for edge in graph["edges"]
    ).encode("utf-8")
    storage.atomic_replace(paths.corpus_graph, graph_payload)
    return graph
