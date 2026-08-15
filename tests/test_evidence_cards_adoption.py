"""The three evidence consumers adopt canonical evidence cards.

  1. dream.build_evidence_packet reads cards, same eligibility filters, applied to card fields.
  2. corpus.py: family/specific nodes gain the dependence vector; _confidence's basis becomes
     independence_basis (cohort-aware), not distinct-claim count.
  3. learning.py Records gain cohort_id/source_id (additive); distilled principles report
     independent_evidence alongside the unchanged supporting_kill_count.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from penrose import brain_connect, corpus, dream, evidence_cards, learning  # noqa: E402
from penrose.brain_connect import Record  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# --------------------------------------------------------------------------------------------- #
# 1. dream.build_evidence_packet
# --------------------------------------------------------------------------------------------- #

def _old_eligible(analysis_rows: list[dict]) -> list[str]:
    """Reimplementation of the PRE-cards eligibility filter (raw ANALYSIS_INDEX, dedup by
    claim_id keeping the LAST occurrence), to compare against the new cards-based packet."""
    latest = list({r.get("claim_id"): r for r in analysis_rows if r.get("claim_id")}.values())
    out = []
    for r in latest:
        verdict = r.get("verdict")
        fidelity = r.get("fidelity") or {}
        if verdict in {"cannot_replicate", "pending_module"}:
            continue
        if r.get("synthetic"):
            continue
        if fidelity and fidelity.get("faithful") is False:
            continue
        out.append(r.get("claim_id"))
    return out


def test_dream_packet_parity_old_vs_new_on_matching_fixture(tmp_path, monkeypatch):
    """A fixture where analysis_index and decisions.jsonl describe the SAME live claims (no
    superseded rows, one analysis row per claim_id) -- here the old raw-index dedup and the new
    latest-live-decision-identity dedup necessarily agree, so eligibility must match exactly."""
    analysis_rows = [
        {"claim_id": "c1", "verdict": "kill", "kill_reason": "in_sample_only",
         "statement": "s1", "source_title": "t1", "synthetic": False,
         "fidelity": {"faithful": True}},
        {"claim_id": "c2", "verdict": "cannot_replicate", "statement": "s2", "synthetic": False},
        {"claim_id": "c3", "verdict": "kill", "statement": "s3", "synthetic": True},
        {"claim_id": "c4", "verdict": "kill", "statement": "s4", "synthetic": False,
         "fidelity": {"faithful": False}},
        {"claim_id": "c5", "verdict": "watch", "statement": "s5", "synthetic": False,
         "fidelity": {"faithful": True}},
    ]
    decisions_rows = [
        {"decision_id": f"d-{r['claim_id']}", "claim_id": r["claim_id"], "verdict": r["verdict"]}
        for r in analysis_rows
    ]
    analysis_path = tmp_path / "analysis_index.jsonl"
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(analysis_path, analysis_rows)
    _write_jsonl(decisions_path, decisions_rows)

    old_ids = set(_old_eligible(analysis_rows))

    cards = evidence_cards.build_cards(decisions_path=decisions_path, analysis_path=analysis_path,
                                       ledger_path=tmp_path / "backtest_ledger.tsv",
                                       specs_dir=tmp_path / "_specs",
                                       concepts_path=tmp_path / "concepts.jsonl")
    monkeypatch.setattr("penrose.evidence_cards.build_cards", lambda *a, **k: cards)

    packet = dream.build_evidence_packet(limit=16)
    new_ids = {row["claim_id"] for row in packet["eligible_verdicts"]}

    assert new_ids == old_ids
    # c2 cannot_replicate, c3 synthetic, c4 unfaithful are excluded; c1 and c5 (watch) are eligible
    # (only cannot_replicate/pending_module verdicts are excluded, not "not kill").
    assert new_ids == {"c1", "c5"}


def test_dream_packet_excludes_superseded_identities_the_old_raw_index_dedup_missed(tmp_path, monkeypatch):
    """The defect the cards switch fixes: an analysis_index row can outlive its decision being
    superseded. The OLD raw-index dedup has no notion of supersession and would surface it; cards
    (built from `latest_live_decisions`) correctly drop it."""
    analysis_rows = [
        {"claim_id": "dead-claim", "verdict": "kill", "statement": "s", "synthetic": False},
    ]
    decisions_rows = [
        {"decision_id": "d1", "claim_id": "dead-claim", "verdict": "kill"},
        {"decision_id": "d1", "verdict": "superseded"},
    ]
    analysis_path = tmp_path / "analysis_index.jsonl"
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(analysis_path, analysis_rows)
    _write_jsonl(decisions_path, decisions_rows)

    old_ids = set(_old_eligible(analysis_rows))
    assert old_ids == {"dead-claim"}  # the old behavior this fixes

    cards = evidence_cards.build_cards(decisions_path=decisions_path, analysis_path=analysis_path,
                                       ledger_path=tmp_path / "backtest_ledger.tsv",
                                       specs_dir=tmp_path / "_specs",
                                       concepts_path=tmp_path / "concepts.jsonl")
    monkeypatch.setattr("penrose.evidence_cards.build_cards", lambda *a, **k: cards)
    packet = dream.build_evidence_packet(limit=16)
    new_ids = {row["claim_id"] for row in packet["eligible_verdicts"]}
    assert new_ids == set()  # superseded identity correctly excluded


# --------------------------------------------------------------------------------------------- #
# 2. corpus.py: dependence vector on family/specific nodes; cohort-aware confidence
# --------------------------------------------------------------------------------------------- #

def _concept(concept_id: str, claim_id: str, *, statement: str = "shared statement",
            family: str = "unit-family", domain: str = "unit-domain",
            direction: str = "negative", created_at: str = "2026-01-01") -> dict:
    return {
        "concept_id": concept_id, "source_claim_id": claim_id,
        "statement": statement, "reusable_principle": statement,
        "evidence_direction": direction, "created_at": created_at,
        "data_provenance": {"strategy_family": family, "data_domain": domain},
    }


def test_family_and_specific_nodes_carry_additive_dependence_fields():
    concepts = [_concept(f"c{i}", f"claim-{i}") for i in range(3)]
    graph = corpus.build(concepts, min_support=3, current_year=2026)
    families = [n for n in graph["nodes"] if n["level"] == "family_principle"]
    assert len(families) == 1
    fam = families[0]
    for key in ("n_claims", "n_cohorts_known", "unknown_cohort_claims", "n_sources",
               "independence_basis"):
        assert key in fam
    assert fam["support_count"] == 3          # unchanged: distinct-claim count, the floor
    assert fam["n_claims"] == 3               # additive mirror of support_count on the basis side


def test_specific_claim_recurring_node_carries_dependence_fields():
    concepts = [_concept(f"c{i}", f"claim-{i}") for i in range(2)]
    graph = corpus.build(concepts, min_support=100, current_year=2026)  # no family node here
    specifics = [n for n in graph["nodes"] if n["level"] == "specific_claim"]
    assert len(specifics) == 1
    assert specifics[0]["n_claims"] == 2
    # no cohort_index supplied -> both claims are fully unknown (cohort AND source): the
    # conservative "nothing to split on" bucket collapses them to ONE independent unit.
    assert specifics[0]["independence_basis"] == 1


def test_confidence_basis_is_independence_basis_not_distinct_claim_count_wq_shaped():
    """The B3 acceptance shape at the corpus level: 45 claims sharing one cohort must have their
    family confidence computed as ONE unit, not averaged/diluted across 45."""
    stale_shared_cohort = [
        _concept(f"wq{i}", f"wq-claim-{i}", family="wq-family", created_at="2020-01-01")
        for i in range(45)
    ]
    fresh_independent = [
        _concept("indep1", "indep-claim-1", family="wq-family", created_at="2026-01-01"),
        _concept("indep2", "indep-claim-2", family="wq-family", created_at="2026-01-01"),
    ]
    concepts = stale_shared_cohort + fresh_independent
    cohort_index = {f"wq-claim-{i}": {"cohort_id": "wq-cohort", "source_id": f"wq-claim-{i}"}
                    for i in range(45)}
    cohort_index["indep-claim-1"] = {"cohort_id": "cohort-1", "source_id": "source-1"}
    cohort_index["indep-claim-2"] = {"cohort_id": "cohort-2", "source_id": "source-2"}

    graph = corpus.build(concepts, min_support=3, current_year=2026, cohort_index=cohort_index)
    fam = next(n for n in graph["nodes"] if n["level"] == "family_principle")
    assert fam["support_count"] == 47          # floor: unchanged distinct-claim count
    assert fam["n_cohorts_known"] == 3         # wq-cohort, cohort-1, cohort-2
    assert fam["independence_basis"] == 3
    # confidence averages over 3 UNITS (1 stale wq-cohort unit + 2 fresh units), not 45-stale-vs-2-fresh
    # rows -- so it must sit near 2/3 fresh, not be swamped toward the 45-heavy stale end.
    assert fam["confidence"] > 0.6


def test_build_files_wires_a_real_cohort_index_fail_soft(tmp_path, monkeypatch):
    """`_safe_cohort_index` must never raise even if evidence_cards blows up."""
    monkeypatch.setattr(corpus.evidence_cards, "claim_cohort_index",
                       lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert corpus._safe_cohort_index() == {}


# --------------------------------------------------------------------------------------------- #
# 3. learning.py Records gain cohort_id/source_id; distilled principles gain independent_evidence
# --------------------------------------------------------------------------------------------- #

def test_record_from_decision_carries_cohort_and_source_additively():
    row = {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill",
          "kill_reason": "in_sample_only"}
    rec = learning._record_from_decision(row, None, {"cohort_id": "cohort-x", "source_id": "src-x"})
    assert rec.cohort_id == "cohort-x"
    assert rec.source_id == "src-x"


def test_record_from_decision_defaults_cohort_and_source_to_none():
    row = {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill"}
    rec = learning._record_from_decision(row)
    assert rec.cohort_id is None
    assert rec.source_id is None


def test_load_decision_records_wires_cohort_index_end_to_end(tmp_path, monkeypatch):
    decisions_path = tmp_path / "decisions.jsonl"
    analysis_path = tmp_path / "analysis_index.jsonl"
    _write_jsonl(decisions_path, [{"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill"}])
    monkeypatch.setattr(learning, "_safe_cohort_index",
                       lambda dpath, apath, **_kw: {"claim-a": {"cohort_id": "cohort-z", "source_id": "src-z"}})
    recs = learning.load_decision_records(decisions_path, analysis_path)
    assert len(recs) == 1
    assert recs[0].cohort_id == "cohort-z"
    assert recs[0].source_id == "src-z"


def _wq_shaped_records() -> list[Record]:
    base = dict(domain="crypto", verdict="kill", kill_reason="in_sample_only", statement="s",
               structural=True, power_sufficient=True, date="2026-01-01")
    records = [
        Record(id=f"wq-{i}", claim_id=f"wq-claim-{i}", cohort_id="wq-cohort",
              source_id=f"wq-claim-{i}", **base)
        for i in range(45)
    ]
    records.append(Record(id="indep-1", claim_id="indep-claim-1", cohort_id="cohort-1",
                          source_id="source-1", **base))
    records.append(Record(id="indep-2", claim_id="indep-claim-2", cohort_id="cohort-2",
                          source_id="source-2", **base))
    return records


def test_independent_evidence_collapses_shared_cohort_in_propose_principles():
    records = _wq_shaped_records()
    principles = brain_connect.propose_principles(records, current_year=2026, min_kills=3)
    p = next(p for p in principles if p["kill_reason"] == "in_sample_only")
    assert p["supporting_kill_count"] == 47      # unchanged semantics: distinct-claim/record count
    assert p["independent_evidence"] == 3        # wq-cohort (45) + cohort-1 + cohort-2


def test_independent_evidence_additive_existing_distill_fields_untouched():
    records = _wq_shaped_records()
    principles = brain_connect.propose_principles(records, current_year=2026, min_kills=3)
    p = next(p for p in principles if p["kill_reason"] == "in_sample_only")
    for key in ("principle_id", "statement", "domain", "kill_reason", "family_level",
               "n_observations", "supporting_kill_count", "example_claim_ids", "meaning",
               "supporting", "newest_evidence_year", "confidence", "caveat"):
        assert key in p
    assert p["n_observations"] == p["supporting_kill_count"] == 47


def test_distill_principles_via_learning_reports_independent_evidence(monkeypatch):
    records = _wq_shaped_records()
    proposals = learning.distill_principles(records=records, current_year=2026)
    p = next(pr for pr in proposals if pr["kill_reason"] == "in_sample_only")
    assert p["independent_evidence"] == 3
    assert p["supporting_kill_count"] == 47
