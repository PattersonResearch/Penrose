"""Evidence cards: one representation, dependence-aware support (wave 3 work order).

The corpus now holds batches where many decisions are TRIALS in one registered search cohort on
one universe/window (the flagship example: ~83 WorldQuant/Kakushadze 101-alpha claims, 45 kills,
one declared search) -- under naive distinct-claim counting they can masquerade as 45 independent
studies. This module builds ONE flat, on-demand "card" per latest-live decision identity, joining
every canonical store this repo already has (never a new persisted one -- see `build_cards`'s
docstring), and reports the full dependence vector a group of cards implies (`aggregate_support`),
so a caller can tell "45 claims" apart from "1 independently-supported study, replicated 45 times".

Nothing here writes state. Nothing here gates a verdict. Purely advisory, additive.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from .brain import PROVENANCE_STATES
from .decisions_io import _decision_identity, _read_jsonl_rows, latest_live_decisions
from .failures import ROUTING_STATES as FAILURE_ROUTING_STATES
from .pipeline.run import _decision_row_source_id
from .runtime import RuntimeContext

CARD_SCHEMA_VERSION = 1
# Routing/failure outcomes and provenance-only decisions are not adjudications. Compose the
# canonical taxonomies here so corpus admission and independence tallies share one authority.
NON_ADJUDICABLE_VERDICTS = FAILURE_ROUTING_STATES | PROVENANCE_STATES
# ``not_adjudicable`` includes routing/failure outcomes: a joined analysis row
# can never turn an unresolved or failed adjudication into corpus evidence.
CORPUS_ELIGIBILITY_REASONS = (
    "no_analysis",
    "not_adjudicable",
    "synthetic",
    "synthetic_unknown",
    "unverified_fidelity",
    "non_adjudicable_status",
    "adjudication_status_unknown",
    "convergence_status_unknown",
    "non_nil_convergence_gap",
)
_NEW_ADJUDICATION_FIELDS = frozenset({
    "adjudication_status", "proxy_test_outcome", "convergence_gap",
})


def _legacy_corpus_eligibility(card: dict) -> tuple[bool, str]:
    """Preserve the exact pre-proxy corpus boundary for legacy cards."""
    if not isinstance(card, dict) or card.get("analysis_backed") is not True:
        return False, "no_analysis"
    if card.get("verdict") in NON_ADJUDICABLE_VERDICTS:
        return False, "not_adjudicable"
    synthetic = card.get("synthetic")
    if synthetic is True:
        return False, "synthetic"
    if synthetic is not False:
        return False, "synthetic_unknown"
    fidelity = card.get("fidelity")
    if not isinstance(fidelity, dict) or fidelity.get("faithful") is not True:
        return False, "unverified_fidelity"
    return True, ""


def _new_schema_eligibility(card: dict) -> tuple[bool, str]:
    """Validate only the forward adjudication fields, preserving legacy no-op behavior."""
    if not isinstance(card, dict) or not _NEW_ADJUDICATION_FIELDS.intersection(card):
        return True, ""

    adjudication_status = card.get("adjudication_status")
    if adjudication_status == "non_adjudicable":
        return False, "non_adjudicable_status"
    if adjudication_status != "adjudicable":
        return False, "adjudication_status_unknown"

    gap = card.get("convergence_gap")
    if not isinstance(gap, dict):
        return False, "convergence_status_unknown"
    dimensions = gap.get("dimensions")
    severity = gap.get("severity")
    if not isinstance(dimensions, list) or severity not in {"nil", "minor", "material"}:
        return False, "convergence_status_unknown"
    statuses = []
    for dimension in dimensions:
        if not isinstance(dimension, dict) or dimension.get("status") not in {"nil", "non_nil"}:
            return False, "convergence_status_unknown"
        statuses.append(dimension["status"])
    if severity != "nil" or any(status != "nil" for status in statuses):
        return False, "non_nil_convergence_gap"
    return True, ""


def new_schema_nonadjudicable(card: dict) -> bool:
    """Return whether forward adjudication fields fail the shared fail-closed gate.

    Cards without any forward adjudication field are legacy rows and deliberately
    return ``False`` so scientific consumers preserve their historical behavior.
    """
    eligible, _ = _new_schema_eligibility(card)
    return not eligible


def scientific_eligibility(card: dict) -> tuple[bool, str]:
    """Fail-closed gate for treating a card as adjudicable scientific evidence.

    Legacy cards retain the strict historical corpus rules. Once any new adjudication
    field is present, status and convergence must both be explicit and prove an
    adjudicable, nil-gap row; missing or unknown values fail closed.
    """
    eligible, reason = _legacy_corpus_eligibility(card)
    if not eligible:
        return eligible, reason
    return _new_schema_eligibility(card)


def corpus_eligibility(card: dict) -> tuple[bool, str]:
    """Return whether a card is eligible for the strict corpus/ledger boundary."""
    return scientific_eligibility(card)


# --------------------------------------------------------------------------------------------- #
# shared readers (fail-open, one corrupt line never discards the rest of a corpus)
# --------------------------------------------------------------------------------------------- #

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        text = path.read_text()
    except Exception:  # noqa: BLE001 - file-level read failure fails open
        return []
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            import json
            value = json.loads(line)
        except Exception:  # noqa: BLE001 - one corrupt line is skipped, never the whole corpus
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def _norm(value):
    if isinstance(value, str):
        value = value.strip()
    return value if value not in ("", None) else None


def _as_int(value) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _ledger_by_claim(ledger_path: Path) -> dict[str, dict]:
    """strategy (== claim_id) -> last ledger row. Never raises on a ragged/corrupt ledger."""
    if not ledger_path.exists():
        return {}
    out: dict[str, dict] = {}
    try:
        import csv
        with ledger_path.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                strat = str(row.get("strategy") or "").strip()
                if strat:
                    out[strat] = row  # last row for a strategy wins
    except Exception:  # noqa: BLE001
        return {}
    return out


def _analysis_by_claim(path: Path, corpus_epoch_id: str | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in _read_jsonl(path):
        if corpus_epoch_id is not None and row.get("corpus_epoch_id") != corpus_epoch_id:
            continue
        cid = row.get("claim_id")
        if cid:
            out[str(cid)] = row  # last occurrence wins, same posture as learning.py's own index
    return out


def _concepts_by_claim(path: Path, corpus_epoch_id: str | None = None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in _read_jsonl(path):
        if corpus_epoch_id is not None and row.get("corpus_epoch_id") != corpus_epoch_id:
            continue
        cid = row.get("source_claim_id")
        if cid:
            out[str(cid)].append(row)
    return dict(out)


def _spec_for_claim(claim_id: str, specs_dir: Path) -> tuple[dict | None, str | None]:
    path = specs_dir / f"{claim_id}.yaml"
    if not path.exists():
        return None, None
    try:
        import yaml
        doc = yaml.safe_load(path.read_text())
    except Exception:  # noqa: BLE001 - a corrupt/unreadable spec is a missing join, not a crash
        return None, None
    return (doc if isinstance(doc, dict) else None), str(path)


def _family_label(row: dict, ledger_row: dict) -> str | None:
    fam = _norm(ledger_row.get("family"))
    if fam:
        return fam
    sf = row.get("strategy_family")
    if isinstance(sf, dict) and sf.get("components"):
        return "+".join(sorted(str(x) for x in sf["components"]))
    sc = row.get("strategy_class")
    return str(sc) if sc else None


_RUN_ID_UUID_SUFFIX = re.compile(r"-[0-9a-f]{32}$")


def _stable_run_key(run_id: str | None) -> str | None:
    """Collapse a per-invocation run_id to its resume-stable study prefix.

    Every run_id minter in this codebase produces `<stable-study-prefix>-<uuid4 hex>`.
    The uuid identifies an INVOCATION, not a study -- a batch resumed across two invocations
    (for example with --skip-adjudicated or chunked runs) mints two run_ids for ONE study, and
    counting them as two cohorts would INFLATE
    independence_basis, the forbidden direction. Stripping the uuid suffix keeps the study
    prefix, which is stable across resumes and distinct across genuinely different sources.
    A run_id without the 32-hex suffix is used as-is."""
    run_id = _norm(run_id)
    if run_id is None:
        return None
    return _RUN_ID_UUID_SUFFIX.sub("", run_id) or run_id


def _cohort_id(row: dict, ledger_row: dict) -> str | None:
    """Ledger `search_cohort_id` is authoritative when present. The fallback is the decision
    row's run_id collapsed to its resume-stable study prefix (see `_stable_run_key` -- audit
    U-1: the raw per-invocation run_id would split one resumed study into N cohorts and
    inflate independence). It only matters for legacy rows the ledger never registered a
    cohort for (e.g. the WQ 101-alpha batch -- 83 claims, one study prefix, zero ledger
    rows), and callers group by family/source first, so the fallback can only ever
    disambiguate within an already-narrowed group."""
    return _norm(ledger_row.get("search_cohort_id")) or _stable_run_key(row.get("run_id"))


def _dataset_footprint(spec: dict | None, analysis_row: dict) -> list[str] | None:
    if isinstance(spec, dict) and isinstance(spec.get("inputs"), list) and spec["inputs"]:
        return sorted(str(x) for x in spec["inputs"])
    dp = analysis_row.get("data_provenance") if isinstance(analysis_row.get("data_provenance"), dict) else None
    if dp:
        bundle = dp.get("bundle")
        if isinstance(bundle, dict) and bundle:
            return sorted(str(k) for k in bundle)
        domains = dp.get("data_domains")
        if isinstance(domains, list) and domains:
            return sorted(str(x) for x in domains)
    return None


def _period_for(concepts: list[dict]) -> dict | None:
    for c in concepts:
        dp = c.get("data_provenance") if isinstance(c.get("data_provenance"), dict) else {}
        periods = dp.get("periods")
        if isinstance(periods, list) and periods:
            first = periods[0]
            if isinstance(first, dict) and first.get("start") and first.get("end"):
                return {"start": str(first["start"]), "end": str(first["end"])}
    return None


# --------------------------------------------------------------------------------------------- #
# B1 -- build_cards
# --------------------------------------------------------------------------------------------- #

def _epoch_matches(row: dict, corpus_epoch_id: str | None) -> bool:
    return corpus_epoch_id is None or row.get("corpus_epoch_id") == corpus_epoch_id


def _latest_live_decisions_for_epoch(path: Path, corpus_epoch_id: str) -> list[dict]:
    rows = [
        row for row in _read_jsonl_rows(path)
        if _epoch_matches(row, corpus_epoch_id)
    ]
    latest: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        ident = _decision_identity(row)
        if not ident:
            continue
        if ident not in latest:
            order.append(ident)
        latest[ident] = row
    return [latest[ident] for ident in order if latest[ident].get("verdict") != "superseded"]


def build_cards(decisions: list[dict] | None = None, *, decisions_path=None, analysis_path=None,
                ledger_path=None, specs_dir=None, concepts_path=None,
                corpus_epoch_id: str | None = None,
                context: RuntimeContext | None = None) -> list[dict]:
    """PURE on-demand builder: one card per latest-live decision identity
    (`decisions_io.latest_live_decisions` is the only decision read this module makes -- an
    aggregation surface must never see dead/superseded rows as live evidence). No new persisted
    store: every call recomputes from the canonical stores that already exist. Every missing join
    is an explicit ``None`` (or ``[]`` for the concepts list-relation, ``None`` values aside).

    ``decisions`` lets a caller supply an already-loaded latest-live list (e.g. a fixture, or a
    caller that already paid for the read); otherwise this reads `decisions_path` (default
    ``config.DECISIONS_LOG``) itself.
    """
    context = context or RuntimeContext.from_config()
    paths = context.paths
    resolved_decisions = Path(decisions_path) if decisions_path else paths.decisions_log
    if decisions is None:
        if corpus_epoch_id is None:
            decisions = latest_live_decisions(resolved_decisions)
        else:
            decisions = _latest_live_decisions_for_epoch(resolved_decisions, corpus_epoch_id)
    elif corpus_epoch_id is not None:
        decisions = [row for row in decisions if _epoch_matches(row, corpus_epoch_id)]
    analysis_idx = _analysis_by_claim(
        Path(analysis_path) if analysis_path else paths.analysis_index,
        corpus_epoch_id,
    )
    ledger_idx = _ledger_by_claim(Path(ledger_path) if ledger_path else paths.backtest_ledger)
    specs_dir = Path(specs_dir) if specs_dir else (paths.modules / "_specs")
    concepts_idx = _concepts_by_claim(
        Path(concepts_path) if concepts_path else paths.concepts,
        corpus_epoch_id,
    )

    cards = []
    for row in decisions:
        claim_id = str(row.get("claim_id") or "")
        if not claim_id:
            continue
        analysis_row = analysis_idx.get(claim_id) or {}
        analysis_backed = bool(analysis_idx.get(claim_id))
        ledger_row = ledger_idx.get(claim_id) or {}
        spec, spec_path = _spec_for_claim(claim_id, specs_dir)
        concepts = concepts_idx.get(claim_id, [])

        source_id = (_decision_row_source_id(row) or None) or _norm(row.get("source_id")) or \
            _norm(analysis_row.get("source_id"))
        search_denominator = _as_int(ledger_row.get("search_denominator"))
        if search_denominator is None:
            metrics_row = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
            search_denominator = _as_int(metrics_row.get("n_trials"))

        metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else None
        if not metrics and isinstance(analysis_row.get("metrics"), dict):
            metrics = analysis_row.get("metrics")

        card = {
            "card_schema": CARD_SCHEMA_VERSION,
            "claim_id": claim_id,
            "analysis_backed": analysis_backed,
            "decision_id": row.get("decision_id"),
            "verdict": row.get("verdict"),
            "kill_reason": row.get("kill_reason"),
            "statement": _norm(row.get("statement")) or _norm(analysis_row.get("statement")),
            "source_title": _norm(analysis_row.get("source_title")),
            "source_id": source_id,
            "corpus_epoch_id": row.get("corpus_epoch_id"),
            "family": _family_label(row, ledger_row),
            "cohort_id": _cohort_id(row, ledger_row),
            "search_denominator": search_denominator,
            "metrics": metrics,
            "fidelity": analysis_row.get("fidelity") if isinstance(analysis_row.get("fidelity"), dict) else None,
            "synthetic": bool(analysis_row["synthetic"]) if "synthetic" in analysis_row else None,
            "spec_path": spec_path,
            "spec_inputs": (sorted(str(x) for x in spec["inputs"])
                           if isinstance(spec, dict) and isinstance(spec.get("inputs"), list) else None),
            "dataset_footprint": _dataset_footprint(spec, analysis_row),
            "period": _period_for(concepts),
            "concepts": concepts,
            "logged_at": row.get("logged_at"),
        }
        # Forward-only schema fields are absent from legacy cards, not materialized as nulls.
        for name in _NEW_ADJUDICATION_FIELDS:
            if name in row:
                card[name] = row[name]
        cards.append(card)
    return cards


# --------------------------------------------------------------------------------------------- #
# B1 -- aggregate_support / the dependence vector
# --------------------------------------------------------------------------------------------- #

def _adjudicable_for_tally(card: dict) -> bool:
    """Keep verdict-less corpus pseudo-cards; exclude only explicit non-adjudications."""
    if new_schema_nonadjudicable(card):
        return False
    return "verdict" not in card or card.get("verdict") not in NON_ADJUDICABLE_VERDICTS


def _n_trials(cards: list[dict]) -> int:
    """Ledger-backed trial count: per known cohort, the max declared denominator (mirrors
    p7_backtest's own per-cohort-max-then-sum posture) or, absent a declared denominator, the
    distinct-claim count of that cohort; every unknown-cohort claim counts as its own trial (a
    trial count is a raw testing-attempt tally, distinct from `independence_basis`, which asks how
    many INDEPENDENT studies those trials belong to)."""
    by_cohort: dict[str, list[dict]] = defaultdict(list)
    unknown: list[dict] = []
    for c in cards:
        if not _adjudicable_for_tally(c):
            continue
        if c.get("cohort_id"):
            by_cohort[c["cohort_id"]].append(c)
        else:
            unknown.append(c)
    total = 0
    for group in by_cohort.values():
        denoms = [c["search_denominator"] for c in group if isinstance(c.get("search_denominator"), int)]
        total += max(denoms) if denoms else len({c["claim_id"] for c in group if c.get("claim_id")})
    total += len({c["claim_id"] for c in unknown if c.get("claim_id")})
    return total


def _count_nonoverlapping_periods(periods: list[dict]) -> int | None:
    intervals = sorted({(p["start"], p["end"]) for p in periods if p.get("start") and p.get("end")})
    if not intervals:
        return None
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return len(merged)


def dependence_vector(cards: list[dict]) -> dict:
    """Core dependence math over a group of cards ALREADY narrowed to one grouping key (one
    family, one source, ...). See `aggregate_support` for the grouping step.

    - ``n_claims``: distinct claim_ids -- the FLOOR, never the confidence basis on its own.
    - ``n_cohorts_known``: distinct non-null cohort_ids.
    - ``unknown_cohort_claims``: distinct claims whose cohort_id is null.
    - ``n_sources``: distinct known source_ids across the whole group.
    - ``independence_basis``: n_cohorts_known + (1 per DISTINCT source among the unknown-cohort
      claims, where an unknown source itself collapses into one shared bucket too -- an unknown
      cohort must NEVER inflate independence). This is the number of independent evidence units.
    - ``n_trials``: see `_n_trials`.
    - ``n_independent_datasets`` / ``n_nonoverlapping_periods``: null when no card in the group
      carries that provenance at all; otherwise the distinct count.
    """
    cards = [c for c in cards if _adjudicable_for_tally(c)]
    claim_ids = {c["claim_id"] for c in cards if c.get("claim_id")}
    known_cohorts = {c["cohort_id"] for c in cards if c.get("cohort_id")}
    known_cohort_sources = {c.get("source_id") for c in cards if c.get("cohort_id")}
    unknown_cards = [c for c in cards if not c.get("cohort_id")]
    unknown_cohort_claims = len({c["claim_id"] for c in unknown_cards if c.get("claim_id")})
    # Audit U-2: a source that ALREADY backs a known cohort in this group must not re-mint
    # itself as a second independent unit through its unregistered claims -- its unknown-cohort
    # claims are dependent evidence from the same study. Only sources with NO known cohort
    # contribute an unknown bucket (a shared `None` collapses too).
    unknown_sources = {c.get("source_id") for c in unknown_cards} - known_cohort_sources
    independence_basis = len(known_cohorts) + len(unknown_sources)

    footprints = {tuple(c["dataset_footprint"]) for c in cards if c.get("dataset_footprint")}
    periods = [c["period"] for c in cards if c.get("period")]

    return {
        "n_trials": _n_trials(cards),
        "n_claims": len(claim_ids),
        "n_cohorts_known": len(known_cohorts),
        "unknown_cohort_claims": unknown_cohort_claims,
        "n_sources": len({c["source_id"] for c in cards if c.get("source_id")}),
        "n_independent_datasets": len(footprints) if footprints else None,
        "n_nonoverlapping_periods": _count_nonoverlapping_periods(periods) if periods else None,
        "independence_basis": independence_basis,
    }


_GROUP_KEY_ALIASES = {"family": "family", "source": "source_id", "cohort": "cohort_id"}


def aggregate_support(cards: list[dict], by: str = "family") -> dict[str, dict]:
    """Group cards by ``by`` (``"family"``, ``"source"``, or any other literal card field name)
    and report the full dependence vector per group. Cards with a null grouping key are excluded
    (there is nothing to attribute their support to)."""
    field = _GROUP_KEY_ALIASES.get(by, by)
    groups: dict[str, list[dict]] = defaultdict(list)
    for c in cards:
        if not _adjudicable_for_tally(c):
            continue
        key = c.get(field)
        if key is not None:
            groups[key].append(c)
    return {key: dependence_vector(group) for key, group in groups.items()}


def claim_cohort_index(cards: list[dict] | None = None, **build_kwargs) -> dict[str, dict]:
    """claim_id -> {"cohort_id", "source_id"} for every card. Convenience for a caller (e.g.
    `corpus.py`) that needs a cohort/source lookup keyed by claim_id, without recomputing the full
    card join logic itself."""
    if cards is None:
        cards = build_cards(**build_kwargs)
    return {
        c["claim_id"]: {"cohort_id": c.get("cohort_id"), "source_id": c.get("source_id")}
        for c in cards if c.get("claim_id")
    }
