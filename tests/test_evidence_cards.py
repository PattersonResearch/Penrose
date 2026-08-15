"""Canonical evidence-card construction and invariants.

`build_cards` is a PURE on-demand builder -- no new persisted store -- so every test here passes
explicit tmp_path-rooted inputs (never the real repo corpus). `_autouse_output_isolation`
(tests/conftest.py) also redirects every mutable `penrose.config` path regardless.
"""
from __future__ import annotations

import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from penrose import evidence_cards as EC  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _paths(tmp_path: Path) -> dict:
    return dict(
        decisions_path=tmp_path / "decisions.jsonl",
        analysis_path=tmp_path / "analysis_index.jsonl",
        ledger_path=tmp_path / "backtest_ledger.tsv",
        specs_dir=tmp_path / "_specs",
        concepts_path=tmp_path / "concepts.jsonl",
    )


# --------------------------------------------------------------------------------------------- #
# build_cards: joins + explicit nulls
# --------------------------------------------------------------------------------------------- #

def test_build_cards_reads_latest_live_decisions_only(tmp_path):
    p = _paths(tmp_path)
    _write_jsonl(p["decisions_path"], [
        {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill"},
        {"decision_id": "d1", "verdict": "superseded"},  # dead identity
        {"decision_id": "d2", "claim_id": "claim-b", "verdict": "kill"},
    ])
    cards = EC.build_cards(**p)
    assert {c["claim_id"] for c in cards} == {"claim-b"}


def test_build_cards_full_join_all_fields_populated(tmp_path):
    p = _paths(tmp_path)
    _write_jsonl(p["decisions_path"], [
        {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill",
         "kill_reason": "in_sample_only", "logged_at": "2026-01-01T00:00:00Z"},
    ])
    _write_jsonl(p["analysis_path"], [
        {"claim_id": "claim-a", "source_id": "paper-x", "source_title": "A Paper",
         "statement": "the claim statement", "metrics": {"dsr": 0.5}, "synthetic": True,
         "fidelity": {"faithful": True}},
    ])
    p["ledger_path"].write_text(
        "strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\t"
        "per_trade_sharpe\tdsr\tn\n"
        "claim-a\tfam-x\tdream\tcohort-1\t45\t0.1\t0.2\t100\n"
    )
    p["specs_dir"].mkdir(parents=True)
    (p["specs_dir"] / "claim-a.yaml").write_text("inputs:\n  - series_b\n  - series_a\n")
    _write_jsonl(p["concepts_path"], [
        {"concept_id": "c1", "source_claim_id": "claim-a",
         "data_provenance": {"periods": [{"start": "2020-01-01", "end": "2021-01-01"}]}},
    ])

    cards = EC.build_cards(**p)
    assert len(cards) == 1
    card = cards[0]
    assert card["card_schema"] == 1
    assert card["claim_id"] == "claim-a"
    assert card["verdict"] == "kill"
    assert card["kill_reason"] == "in_sample_only"
    assert card["source_id"] == "paper-x"
    assert card["family"] == "fam-x"
    assert card["cohort_id"] == "cohort-1"
    assert card["search_denominator"] == 45
    assert card["metrics"] == {"dsr": 0.5}
    assert card["fidelity"] == {"faithful": True}
    assert card["synthetic"] is True
    assert card["spec_inputs"] == ["series_a", "series_b"]
    assert card["dataset_footprint"] == ["series_a", "series_b"]
    assert card["period"] == {"start": "2020-01-01", "end": "2021-01-01"}
    assert len(card["concepts"]) == 1


def test_build_cards_every_missing_join_is_an_explicit_null(tmp_path):
    p = _paths(tmp_path)
    _write_jsonl(p["decisions_path"], [
        {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill"},
    ])
    cards = EC.build_cards(**p)
    card = cards[0]
    assert card["source_title"] is None
    assert card["family"] is None
    assert card["cohort_id"] is None
    assert card["search_denominator"] is None
    assert card["metrics"] is None
    assert card["fidelity"] is None
    assert card["synthetic"] is None
    assert card["spec_path"] is None
    assert card["spec_inputs"] is None
    assert card["dataset_footprint"] is None
    assert card["period"] is None
    assert card["concepts"] == []


def test_run_id_fallback_cohort_when_ledger_has_no_cohort(tmp_path):
    """Mirrors the real corpus's WQ 101-alpha batch: zero ledger rows, but every decision row
    shares one `run_id` -- an exact recorded field, not a guess."""
    p = _paths(tmp_path)
    _write_jsonl(p["decisions_path"], [
        {"decision_id": "d1", "claim_id": "wq-a", "verdict": "kill",
         "run_id": "wq_alpha_referee-batch1", "strategy_class": "cross_sectional_alpha"},
        {"decision_id": "d2", "claim_id": "wq-b", "verdict": "kill",
         "run_id": "wq_alpha_referee-batch1", "strategy_class": "cross_sectional_alpha"},
    ])
    cards = EC.build_cards(**p)
    cohorts = {c["cohort_id"] for c in cards}
    assert cohorts == {"wq_alpha_referee-batch1"}
    assert all(c["family"] == "cross_sectional_alpha" for c in cards)


def test_ledger_search_cohort_id_takes_priority_over_run_id(tmp_path):
    p = _paths(tmp_path)
    _write_jsonl(p["decisions_path"], [
        {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill", "run_id": "run-x"},
    ])
    p["ledger_path"].write_text(
        "strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\t"
        "per_trade_sharpe\tdsr\tn\n"
        "claim-a\tfam-x\tdream\tcohort-real\t10\t0.1\t0.2\t100\n"
    )
    cards = EC.build_cards(**p)
    assert cards[0]["cohort_id"] == "cohort-real"


def test_search_denominator_falls_back_to_metrics_n_trials(tmp_path):
    p = _paths(tmp_path)
    _write_jsonl(p["decisions_path"], [
        {"decision_id": "d1", "claim_id": "claim-a", "verdict": "kill",
         "metrics": {"n_trials": 110}},
    ])
    cards = EC.build_cards(**p)
    assert cards[0]["search_denominator"] == 110


# --------------------------------------------------------------------------------------------- #
# dependence_vector / aggregate_support
# --------------------------------------------------------------------------------------------- #

def _card(claim_id, *, family="fam", cohort_id=None, source_id=None, dataset_footprint=None,
         period=None) -> dict:
    return {"claim_id": claim_id, "family": family, "cohort_id": cohort_id,
           "source_id": source_id, "search_denominator": None,
           "dataset_footprint": dataset_footprint, "period": period}


def test_wq_shaped_fixture_45_shared_cohort_plus_2_distinct():
    """The B3 acceptance shape: 45 kills sharing ONE cohort/source/window, plus 2 kills from 2
    distinct cohorts/sources."""
    cards = [_card(f"wq-{i}", cohort_id="cohort-shared", source_id="source-shared")
            for i in range(45)]
    cards.append(_card("indep-1", cohort_id="cohort-1", source_id="source-1"))
    cards.append(_card("indep-2", cohort_id="cohort-2", source_id="source-2"))

    support = EC.aggregate_support(cards, by="family")
    dep = support["fam"]
    assert dep["n_claims"] == 47
    assert dep["n_cohorts_known"] == 3
    assert dep["independence_basis"] == 3

    # Isolate the 45-member cohort alone -- this is the "1 study" assertion.
    only_45 = [c for c in cards if c["cohort_id"] == "cohort-shared"]
    dep45 = EC.dependence_vector(only_45)
    assert dep45["n_claims"] == 45
    assert dep45["n_cohorts_known"] == 1
    assert dep45["n_sources"] == 1
    assert dep45["independence_basis"] == 1

    only_2 = [c for c in cards if c["cohort_id"] in ("cohort-1", "cohort-2")]
    dep2 = EC.dependence_vector(only_2)
    assert dep2["n_claims"] == 2
    assert dep2["n_cohorts_known"] == 2
    assert dep2["n_sources"] == 2
    assert dep2["independence_basis"] == 2


def test_unknown_cohort_same_source_collapses_to_one_independent_unit():
    cards = [_card(f"c{i}", cohort_id=None, source_id="same-source") for i in range(10)]
    dep = EC.dependence_vector(cards)
    assert dep["n_claims"] == 10
    assert dep["n_cohorts_known"] == 0
    assert dep["unknown_cohort_claims"] == 10
    assert dep["independence_basis"] == 1  # one source, unknown cohort -> one bucket


def test_unknown_cohort_and_unknown_source_all_collapse_to_one_shared_bucket():
    cards = [_card(f"c{i}", cohort_id=None, source_id=None) for i in range(5)]
    dep = EC.dependence_vector(cards)
    assert dep["independence_basis"] == 1  # nothing to split on -> conservative single unit


def test_unknown_cohort_different_sources_do_not_collapse():
    cards = [_card(f"c{i}", cohort_id=None, source_id=f"source-{i}") for i in range(3)]
    dep = EC.dependence_vector(cards)
    assert dep["independence_basis"] == 3  # each has a genuinely distinct source


def test_mixed_known_and_unknown_cohorts_basis_sums_correctly():
    cards = [
        _card("a1", cohort_id="cohort-A", source_id="s1"),
        _card("a2", cohort_id="cohort-A", source_id="s1"),
        _card("b1", cohort_id=None, source_id="s2"),
        _card("b2", cohort_id=None, source_id="s2"),
        _card("c1", cohort_id=None, source_id="s3"),
    ]
    dep = EC.dependence_vector(cards)
    assert dep["n_claims"] == 5
    assert dep["n_cohorts_known"] == 1        # cohort-A
    assert dep["unknown_cohort_claims"] == 3  # b1, b2, c1
    assert dep["independence_basis"] == 1 + 2  # cohort-A, plus s2-bucket and s3-bucket


def test_n_sources_counts_all_distinct_known_source_ids():
    cards = [_card("a", source_id="s1"), _card("b", source_id="s2"), _card("c", source_id="s1")]
    dep = EC.dependence_vector(cards)
    assert dep["n_sources"] == 2


def test_n_independent_datasets_and_periods_null_when_absent():
    cards = [_card("a"), _card("b")]
    dep = EC.dependence_vector(cards)
    assert dep["n_independent_datasets"] is None
    assert dep["n_nonoverlapping_periods"] is None


def test_n_independent_datasets_counts_distinct_footprints():
    cards = [
        _card("a", dataset_footprint=["s1", "s2"]),
        _card("b", dataset_footprint=["s1", "s2"]),  # same footprint
        _card("c", dataset_footprint=["s3"]),
    ]
    dep = EC.dependence_vector(cards)
    assert dep["n_independent_datasets"] == 2


def test_n_nonoverlapping_periods_merges_overlapping_windows():
    cards = [
        _card("a", period={"start": "2020-01-01", "end": "2020-06-01"}),
        _card("b", period={"start": "2020-03-01", "end": "2020-09-01"}),  # overlaps a
        _card("c", period={"start": "2022-01-01", "end": "2022-06-01"}),  # disjoint
    ]
    dep = EC.dependence_vector(cards)
    assert dep["n_nonoverlapping_periods"] == 2


def test_n_trials_uses_cohort_denominator_max_plus_unknown_singles():
    cards = [
        {"claim_id": "a", "family": "f", "cohort_id": "cA", "source_id": "s1",
         "search_denominator": 45, "dataset_footprint": None, "period": None},
        {"claim_id": "b", "family": "f", "cohort_id": "cA", "source_id": "s1",
         "search_denominator": None, "dataset_footprint": None, "period": None},
        {"claim_id": "c", "family": "f", "cohort_id": None, "source_id": "s2",
         "search_denominator": None, "dataset_footprint": None, "period": None},
    ]
    dep = EC.dependence_vector(cards)
    assert dep["n_trials"] == 45 + 1  # cohort A's max declared denominator + 1 unknown-cohort claim


def test_aggregate_support_groups_by_family():
    cards = [_card("a", family="fam-1"), _card("b", family="fam-1"), _card("c", family="fam-2")]
    support = EC.aggregate_support(cards, by="family")
    assert set(support) == {"fam-1", "fam-2"}
    assert support["fam-1"]["n_claims"] == 2
    assert support["fam-2"]["n_claims"] == 1


def test_aggregate_support_groups_by_source():
    cards = [_card("a", source_id="src-1"), _card("b", source_id="src-1"),
            _card("c", source_id=None)]
    support = EC.aggregate_support(cards, by="source")
    assert set(support) == {"src-1"}  # the null-source card is excluded (nothing to attribute to)
    assert support["src-1"]["n_claims"] == 2


def test_non_adjudications_do_not_inflate_independence_tallies():
    cards = [
        _card("adjudicated", cohort_id="cohort-1", source_id="source-1", verdict="kill",
              analysis_backed=True),
        _card("duplicate", cohort_id="cohort-1", source_id="source-1", verdict="duplicate",
              analysis_backed=True),
        _card("routed", cohort_id="cohort-1", source_id="source-1", verdict="needs_data",
              analysis_backed=True),
    ]

    dep = EC.aggregate_support(cards, by="family")["fam"]
    assert dep["n_claims"] == 1
    assert dep["n_trials"] == 1
    assert dep["independence_basis"] == 1


def test_verdict_less_corpus_pseudo_cards_still_count():
    pseudo_cards = [
        {"claim_id": "a", "cohort_id": "cohort-1", "source_id": "source-1"},
        {"claim_id": "b", "cohort_id": "cohort-1", "source_id": "source-1"},
    ]

    dep = EC.dependence_vector(pseudo_cards)
    assert dep["n_claims"] == 2
    assert dep["n_trials"] == 2
    assert dep["independence_basis"] == 1


def test_claim_cohort_index_from_cards():
    cards = [_card("a", cohort_id="cA", source_id="s1"), _card("b", cohort_id=None, source_id="s2")]
    idx = EC.claim_cohort_index(cards)
    assert idx == {"a": {"cohort_id": "cA", "source_id": "s1"},
                  "b": {"cohort_id": None, "source_id": "s2"}}


def _card(claim_id, *, cohort_id=None, source_id=None, family="fam", **kw):
    base = {"card_schema": 1, "claim_id": claim_id, "cohort_id": cohort_id,
            "source_id": source_id, "family": family, "verdict": "kill",
            "dataset_footprint": None, "period": None}
    base.update(kw)
    return base


def test_resume_split_run_ids_collapse_to_one_cohort():
    """Audit U-1: a batch resumed across two invocations mints two run_ids for ONE study;
    the stable-run-key fallback must collapse them, never report basis 2."""
    from penrose import evidence_cards as ec

    row_a = {"run_id": "wq_alpha_referee-" + "a" * 32}
    row_b = {"run_id": "wq_alpha_referee-" + "b" * 32}
    assert ec._cohort_id(row_a, {}) == ec._cohort_id(row_b, {}) == "wq_alpha_referee"

    cards = [_card("c1", cohort_id=ec._cohort_id(row_a, {}), source_id="c1"),
             _card("c2", cohort_id=ec._cohort_id(row_b, {}), source_id="c2")]
    vec = ec.dependence_vector(cards)
    assert vec["n_cohorts_known"] == 1
    assert vec["independence_basis"] == 1


def test_distinct_sources_keep_distinct_stable_run_keys():
    """The stable-run-key collapse must not merge genuinely different sources: run.py mints
    run_id = f"{source_id}-{uuid}", so distinct papers keep distinct prefixes."""
    from penrose import evidence_cards as ec

    k1 = ec._cohort_id({"run_id": "paper_one-" + "1" * 32}, {})
    k2 = ec._cohort_id({"run_id": "paper_two-" + "2" * 32}, {})
    assert k1 != k2


def test_mixed_known_and_unknown_cohort_source_counts_once():
    """Audit U-2: a source already backing a known cohort must not re-mint itself as a second
    independent unit through its unregistered (null-cohort) claims."""
    from penrose import evidence_cards as ec

    cards = [_card("c1", cohort_id="C1", source_id="S"),
             _card("c2", cohort_id="C1", source_id="S"),
             _card("c3", cohort_id=None, source_id="S")]
    vec = ec.dependence_vector(cards)
    assert vec["n_cohorts_known"] == 1
    assert vec["unknown_cohort_claims"] == 1
    assert vec["independence_basis"] == 1


def test_decision_only_card_is_excluded_from_dream_packet(isolated_outputs):
    """Audit U-3: a card with no analysis_index join (synthetic/fidelity == None) must not
    bypass the packet's synthetic/faithfulness filters -- it is excluded outright."""
    import json
    from penrose import config, dream

    config.DECISIONS_LOG.write_text(json.dumps({
        "decision_id": "d1", "claim_id": "c1", "verdict": "kill",
        "statement": "decision-only claim"}) + "\n")
    config.ANALYSIS_INDEX.parent.mkdir(parents=True, exist_ok=True)
    config.ANALYSIS_INDEX.write_text("")
    packet = dream.build_evidence_packet()
    assert "eligible_verdicts" in packet  # guard against a vacuous pass if the key is renamed
    assert all(e["claim_id"] != "c1" for e in packet["eligible_verdicts"])
