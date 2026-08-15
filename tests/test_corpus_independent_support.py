"""B4: corpus.py support_count counts DISTINCT source claims, not rows.

Regression for the exact defect this work order documented: 150 rows from ONE re-run test claim
minted a support-150 "family principle" before this fix (and a support-150 "specific_claim" node
too, since all 150 rows shared the same statement text).
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from penrose.corpus import build, _distinct_claim_ids, _representative_rows  # noqa: E402


def _concept(concept_id: str, claim_id: str, *, statement: str = "shared statement",
             family: str = "unit-family", domain: str = "unit-domain",
             direction: str = "negative", created_at: str = "2026-01-01") -> dict:
    return {
        "concept_id": concept_id, "source_claim_id": claim_id,
        "statement": statement, "reusable_principle": statement,
        "evidence_direction": direction, "created_at": created_at,
        "data_provenance": {"strategy_family": family, "data_domain": domain},
    }


def test_150_rows_from_one_claim_yield_support_1_and_no_family_principle():
    concepts = [_concept(f"c{i}", "single-claim") for i in range(150)]
    graph = build(concepts, min_support=3, current_year=2026)
    families = [n for n in graph["nodes"] if n["level"] == "family_principle"]
    assert families == []
    specifics = [n for n in graph["nodes"] if n["level"] == "specific_claim"]
    # a specific_claim needs >= 2 DISTINCT claims to recur; one claim repeated 150x is still one.
    assert specifics == []


def test_3_rows_from_3_distinct_claims_yield_support_3_and_a_family_principle():
    concepts = [_concept(f"c{i}", f"claim-{i}") for i in range(3)]
    graph = build(concepts, min_support=3, current_year=2026)
    families = [n for n in graph["nodes"] if n["level"] == "family_principle"]
    assert len(families) == 1
    assert families[0]["support_count"] == 3
    # provenance still lists every concept row (row-level, not deduplicated)
    assert set(families[0]["provenance"]) == {"c0", "c1", "c2"}


def test_mixed_duplicates_dedupe_by_distinct_claim_not_row_count():
    # claim "a" scored 5x, claim "b" scored 1x, claim "c" scored 1x -> 3 distinct claims, 7 rows.
    concepts = (
        [_concept(f"a{i}", "claim-a") for i in range(5)]
        + [_concept("b0", "claim-b")]
        + [_concept("c0", "claim-c")]
    )
    graph = build(concepts, min_support=3, current_year=2026)
    families = [n for n in graph["nodes"] if n["level"] == "family_principle"]
    assert len(families) == 1
    assert families[0]["support_count"] == 3          # 3 distinct claims, not 7 rows
    assert len(families[0]["provenance"]) == 7          # but every row is still an edge/provenance entry


def test_2_distinct_claims_stay_below_min_support_3():
    concepts = [_concept(f"a{i}", "claim-a") for i in range(20)] + [_concept("b0", "claim-b")]
    graph = build(concepts, min_support=3, current_year=2026)
    families = [n for n in graph["nodes"] if n["level"] == "family_principle"]
    assert families == []          # only 2 distinct claims (20 rows notwithstanding)


def test_distinct_claim_ids_ignores_missing_or_none_source_claim_id():
    rows = [
        {"concept_id": "c1", "source_claim_id": "claim-a"},
        {"concept_id": "c2", "source_claim_id": None},
        {"concept_id": "c3"},
    ]
    assert _distinct_claim_ids(rows) == {"claim-a"}


def test_representative_rows_picks_newest_then_lexicographic_concept_id():
    rows = [
        {"concept_id": "z1", "source_claim_id": "claim-a", "created_at": "2025-01-01"},
        {"concept_id": "a2", "source_claim_id": "claim-a", "created_at": "2026-01-01"},
        {"concept_id": "b2", "source_claim_id": "claim-a", "created_at": "2026-01-01"},
        {"concept_id": "only", "source_claim_id": "claim-b", "created_at": "2020-01-01"},
    ]
    rep = _representative_rows(rows)
    by_claim = {r["source_claim_id"]: r["concept_id"] for r in rep}
    assert by_claim == {"claim-a": "a2", "claim-b": "only"}  # newest year, tie -> smaller concept_id


def test_confidence_uses_deduplicated_basis_not_row_count():
    # 100 stale (2020) rows for claim-a plus 1 fresh (2026) row would drag confidence toward
    # the stale end if row-weighted; deduplicated-by-claim confidence must not be swamped by
    # repeated rows of a single claim.
    stale_many = [_concept(f"a{i}", "claim-a", created_at="2020-01-01") for i in range(100)]
    fresh_pair = [_concept("b0", "claim-b", created_at="2026-01-01"),
                  _concept("c0", "claim-c", created_at="2026-01-01")]
    graph = build(stale_many + fresh_pair, min_support=3, current_year=2026)
    families = [n for n in graph["nodes"] if n["level"] == "family_principle"]
    assert len(families) == 1
    # deduplicated basis: 1 stale (2020) + 2 fresh (2026) claims, not 100 stale + 2 fresh rows.
    # confidence should sit close to (roughly) the 2-of-3 fresh claims, not near-zero from 100:2 rows.
    assert families[0]["confidence"] > 0.6
