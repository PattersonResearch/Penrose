from __future__ import annotations

import json
from types import SimpleNamespace

from penrose.brain_connect import Record, evidence_root, propose_contrastive_observations


def _record(
    rid: str,
    domain: str,
    verdict: str,
    kill_reason: str | None = None,
    statement: str = "fixture claim",
) -> Record:
    return Record(
        id=rid,
        domain=domain,
        verdict=verdict,
        kill_reason=kill_reason,
        statement=statement,
        structural=(verdict == "kill" and kill_reason is not None),
        power_sufficient=True,
        date="2026-01-01T00:00:00Z",
    )


def test_carver_shaped_corpus_yields_descriptive_contrastive_observation():
    records = [
        _record(f"trend-kill-{i}", "trend-following", "kill", "regime_fragile")
        for i in range(3)
    ] + [
        _record(f"carry-watch-{i}", "funding-carry", "watch")
        for i in range(2)
    ]

    out = propose_contrastive_observations(records)

    assert len(out) == 1
    observation = out[0]
    assert observation["kind"] == observation["type"] == "contrastive_observation"
    assert observation["observation_id"] == observation["principle_id"]
    assert observation["kill_domain"] == "trend-following"
    assert observation["kill_reason"] == "regime_fragile"
    assert observation["n_kill_domain_tested"] == 3
    assert observation["kill_rate"] == 1.0
    assert "funding-carry" in observation["comparison_domains"]
    assert observation["survivor_domains"]["funding-carry"] == [
        "carry-watch-0", "carry-watch-1"]
    assert "died via 'regime_fragile'" in observation["statement"]
    assert "observation, not a recommendation" in observation["statement"]
    assert "prefer" not in observation["statement"].lower()


def test_contrastive_observations_require_watch_or_supported_comparison():
    records = [
        _record(f"trend-kill-{i}", "trend-following", "kill", "regime_fragile")
        for i in range(3)
    ]

    assert propose_contrastive_observations(records) == []


def test_contrastive_observations_require_min_kills():
    records = [
        _record(f"trend-kill-{i}", "trend-following", "kill", "regime_fragile")
        for i in range(2)
    ] + [
        _record(f"carry-watch-{i}", "funding-carry", "watch")
        for i in range(2)
    ]

    assert propose_contrastive_observations(records) == []


def test_views_principles_composes_recurrence_then_contrastive(monkeypatch):
    from penrose import learning, views

    recurrence = {"principle_id": "principle-funding-carry-in_sample_only"}
    contrastive = {
        "principle_id": "contrastive-observation-trend-following-regime_fragile",
        "kind": "contrastive_observation",
    }
    # W6 passes explicit decisions_path/analysis_path (already-supported kwargs) so the
    # views layer no longer reads process-global config; the mocks accept **kwargs to match.
    monkeypatch.setattr(learning, "distill_principles", lambda **_kw: [recurrence])
    monkeypatch.setattr(
        learning, "distill_contrastive_observations", lambda **_kw: [contrastive])

    assert views.principles(limit=10) == [recurrence, contrastive]
    assert views.principles(limit=1) == [recurrence]


def test_dream_packet_excludes_contrastive_observations(tmp_path, monkeypatch):
    from penrose import dream, evidence_cards

    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    (dashboard / "connections.json").write_text(json.dumps({
        "corpus_evidence_root": evidence_root([]),
        "failure_clusters": [{"kill_reason": "regime_fragile"}],
        "cross_domain": [],
        "principles": [{"principle_id": "negative-principle"}],
        "contrastive": [{
            "observation_id": "contrastive-observation-trend-following-regime_fragile",
            "kind": "contrastive_observation",
        }],
    }))
    paths = SimpleNamespace(
        root=tmp_path,
        decisions_log=tmp_path / "decisions.jsonl",
        analysis_index=tmp_path / "analysis.jsonl",
        modules=tmp_path / "modules",
        concepts=tmp_path / "concepts.jsonl",
    )
    monkeypatch.setattr(evidence_cards, "build_cards", lambda **_kwargs: [])

    packet = dream.build_evidence_packet(context=SimpleNamespace(paths=paths))

    assert packet["connections"]["principles"] == [{"principle_id": "negative-principle"}]
    assert "contrastive" not in packet["connections"]
