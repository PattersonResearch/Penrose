"""The generation corpus may ground on adjudicated kill clusters, never proposals."""
from __future__ import annotations

import json
from types import SimpleNamespace


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _kill(i: int) -> dict:
    return {
        "decision_id": f"donchian-decision-{i}",
        "claim_id": f"donchian-claim-{i}",
        "statement": "A futures Donchian breakout predicts next-day returns.",
        "verdict": "kill",
        "kill_reason": "walk_forward_drift",
        "metrics": {"power_sufficient": True},
        "logged_at": "2026-01-01T00:00:00Z",
        "strategy_family": {"components": ["trend"], "method": "single"},
    }


def _build_files(monkeypatch, **kwargs):
    from penrose import corpus

    # This test exercises the corpus bridge itself; reserve structure is covered
    # separately and no concept rows are being admitted here.
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    return corpus.build_files(**kwargs)


def test_clustered_adjudicated_kills_ground_generation_but_proposals_do_not(tmp_path, monkeypatch):
    from penrose import config
    from penrose.proposals import write_proposals
    from penrose.synthesize import normalize

    monkeypatch.setattr(config, "CORPUS_MIN_SUPPORT", 3)
    _write_jsonl(config.DECISIONS_LOG, [_kill(i) for i in range(3)])
    write_proposals([{
        "principle_id": "proposal-only",
        "domain": "proposal-only-family",
        "kill_reason": "in_sample_only",
        "supporting_kill_count": 99,
    }])

    graph = _build_files(monkeypatch)
    nodes = {node["node_id"]: node for node in graph["nodes"]}
    kill_node = next(node for node in nodes.values()
                     if node.get("kill_reason") == "walk_forward_drift")

    assert kill_node["level"] == "family_principle"
    assert kill_node["family"] == "trend|single"
    assert kill_node["direction"] == "negative"
    assert kill_node["support_count"] == 3
    assert kill_node["maturity"] == "established"
    assert kill_node["data_provenance"]["evidence_kind"] == "adjudicated_structural_kill_cluster"
    assert "proposal-only" not in nodes

    _claims, normalized = normalize("kill-grounding", [{
        "statement": "A narrower futures trend specification should be independently tested.",
        "mechanism": "Refine the recurrent walk-forward failure boundary.",
        "scope": "futures",
        "horizon": "1d",
        "strategy_class": "trend",
        "candidate_class": "testable_now",
        "inspired_by": [kill_node["node_id"]],
        "falsifier": "No stable out-of-sample behavior after the refinement.",
        "spec": {
            "signal": "price(futures_close)",
            "trade_series": "futures_close",
            "position_map": "sign",
        },
    }], graph, {"series": ["futures_close"], "catalog_available": True})

    assert normalized[0]["grounded"] is True
    assert normalized[0]["admitted"] is True
    assert normalized[0]["data_provenance"]["corpus_nodes"] == [kill_node["node_id"]]


def test_fewer_than_corpus_support_kills_mint_no_grounding_node(tmp_path, monkeypatch):
    from penrose import config

    monkeypatch.setattr(config, "CORPUS_MIN_SUPPORT", 3)
    _write_jsonl(config.DECISIONS_LOG, [_kill(i) for i in range(2)])

    graph = _build_files(monkeypatch)

    assert not [node for node in graph["nodes"]
                if node.get("kill_reason") == "walk_forward_drift"]


def test_kill_principle_confidence_replay_ignores_machine_date(tmp_path, monkeypatch):
    from penrose import config, corpus

    class Clock2026:
        @classmethod
        def now(cls, _timezone=None):
            return SimpleNamespace(year=2026)

    class Clock2036:
        @classmethod
        def now(cls, _timezone=None):
            return SimpleNamespace(year=2036)

    monkeypatch.setattr(config, "CORPUS_MIN_SUPPORT", 3)
    _write_jsonl(config.DECISIONS_LOG, [_kill(i) for i in range(3)])
    monkeypatch.setattr(corpus, "datetime", Clock2026, raising=False)
    first = _build_files(monkeypatch)
    monkeypatch.setattr(corpus, "datetime", Clock2036, raising=False)
    second = _build_files(monkeypatch)

    def kill_node(graph):
        return next(
            node for node in graph["nodes"]
            if node.get("kill_reason") == "walk_forward_drift"
        )

    assert kill_node(first)["confidence"] == kill_node(second)["confidence"] == 0.5
    assert kill_node(first)["evidence_through"] == kill_node(second)["evidence_through"] == "2026"

    declared = _build_files(monkeypatch, evidence_through="2030-12-31")
    assert kill_node(declared)["confidence"] == 0.25
    assert kill_node(declared)["evidence_through"] == "2030"
