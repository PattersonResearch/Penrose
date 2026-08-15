from __future__ import annotations

from penrose import config, corpus, synthesize


def _concept(index: int, *, family: str = "carry") -> dict:
    return {
        "concept_id": f"concept-{index}",
        "source_claim_id": f"claim-{index}",
        "evidence_direction": "negative",
        "statement": "The recorded carry effect fails after costs.",
        "reusable_principle": "The recorded carry effect fails after costs.",
        "data_provenance": {"strategy_family": family, "data_domain": "crypto"},
        "created_at": f"2026-01-0{index}T00:00:00+00:00",
    }


def test_generation_intake_includes_all_maturities_established_first(tmp_path):
    graph = corpus.build([_concept(1), _concept(2), _concept(3)], current_year=2026)

    intake = synthesize._inputs(graph, constraint_path=tmp_path / "missing-ledger.jsonl")
    nodes = intake["nodes"]

    assert {node["level"] for node in nodes} == {
        "observation", "specific_claim", "family_principle",
    }
    assert {node["level"]: node["maturity"] for node in nodes} == {
        "family_principle": "established",
        "specific_claim": "provisional",
        "observation": "seed",
    }
    assert [node["maturity"] for node in nodes] == [
        "established", "provisional", "seed", "seed", "seed",
    ]


def test_measured_constraint_screens_and_estimated_constraint_down_ranks(
        tmp_path, monkeypatch):
    graph = {"nodes": [
        {"node_id": "clear", "level": "family_principle", "family": "clear",
         "support_count": 3},
        {"node_id": "estimated", "level": "family_principle", "family": "estimated",
         "support_count": 3},
        {"node_id": "measured", "level": "family_principle", "family": "measured",
         "support_count": 3},
    ]}
    monkeypatch.setattr(synthesize.constraint_ledger, "read_effective", lambda path: [
        {"family": "measured", "basis": "measured"},
        {"family": "estimated", "basis": "estimated"},
    ])

    intake = synthesize._inputs(graph, constraint_path=tmp_path / "ledger.jsonl")

    assert [node["node_id"] for node in intake["nodes"]] == ["clear", "estimated"]
    assert intake["nodes"][1]["generation_feasibility"] == {
        "cost_infeasibility": "estimated",
        "disposition": "down_ranked",
        "families": ["estimated"],
    }
    assert intake["screened_nodes"] == [{
        "node_id": "measured",
        "reason": "measured_cost_infeasibility",
        "families": ["measured"],
    }]


def test_generated_candidate_carries_conservative_source_maturity_label():
    graph = {"nodes": [
        {"node_id": "established", "level": "family_principle", "support_count": 3},
        {"node_id": "seed", "level": "observation"},
    ]}
    candidate = {
        "statement": "A carry transform predicts next-period returns.",
        "mechanism": "tentative carry mechanism",
        "scope": "crypto",
        "horizon": "daily",
        "strategy_class": "carry",
        "candidate_class": "testable_now",
        "inspired_by": ["established", "seed"],
        "spec": {
            "signal": "zscore(carry_series, 20)",
            "trade_series": "trade_series",
            "position_map": "sign",
        },
    }

    claims, normalized = synthesize.normalize(
        "tiered", [candidate], graph, {"series": ["carry_series", "trade_series"]})

    assert normalized[0]["source_maturity"] == "seed"
    assert normalized[0]["source_maturities"] == {
        "established": "established", "seed": "seed",
    }
    assert claims[0].data_provenance["source_maturity"] == "seed"
    assert claims[0].data_provenance["corpus_node_maturities"] == {
        "established": "established", "seed": "seed",
    }


def test_default_family_principle_threshold_remains_three():
    graph = corpus.build([_concept(1), _concept(2)], current_year=2026)

    assert config.CORPUS_MIN_SUPPORT == 3
    assert [node for node in graph["nodes"] if node["level"] == "family_principle"] == []
    assert {node["maturity"] for node in graph["nodes"]} == {"seed", "provisional"}
