"""Phase 3 deterministic, evidence-root-keyed generation grounding."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from penrose import brain_connect, corpus, dream, generation_grounding, synthesize
from penrose.learning import load_decision_records
from penrose.runtime import RuntimeContext


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _seed_corpus(context: RuntimeContext, *, statement_suffix: str = "") -> None:
    decisions = []
    analyses = []
    for index in range(3):
        claim_id = f"claim-{index}"
        statement = f"A trend breakout fails out of sample {statement_suffix}".strip()
        decisions.append({
            "decision_id": f"decision-{index}",
            "claim_id": claim_id,
            "statement": statement,
            "verdict": "kill",
            "kill_reason": "walk_forward_drift",
            "metrics": {"power_sufficient": True},
            "logged_at": "2026-01-01T00:00:00Z",
            "strategy_family": {"components": ["trend"], "method": "single"},
        })
        analyses.append({
            "claim_id": claim_id,
            "statement": statement,
            "verdict": "kill",
            "kill_reason": "walk_forward_drift",
            "run_at": "2026-01-01T00:00:00Z",
            "source_id": f"source-{index}",
            "metrics": {"power_sufficient": True},
            "data_provenance": {
                "strategy_family_structured": {
                    "components": ["trend"],
                    "method": "single",
                },
            },
        })
    _write_jsonl(context.paths.decisions_log, decisions)
    _write_jsonl(context.paths.analysis_index, analyses)


def _stale_view(context: RuntimeContext) -> bytes:
    payload = {
        "corpus_evidence_root": "0" * 64,
        "failure_clusters": [],
        "cross_domain": [],
        "principles": [{
            "principle_id": "stale-principle",
            "principle_version_id": "stale-version",
            "confidence": 1.0,
        }],
        "contrastive": [],
        "similarity_links": [],
        "stats": {},
    }
    encoded = (json.dumps(payload, sort_keys=True) + "\n").encode()
    context.paths.connections_json.parent.mkdir(parents=True, exist_ok=True)
    context.paths.connections_json.write_bytes(encoded)
    return encoded


def _current_root(context: RuntimeContext) -> str:
    records = load_decision_records(
        context.paths.decisions_log,
        context.paths.analysis_index,
        context=context,
    )
    return brain_connect.evidence_root(records)


def test_stale_view_refreshes_inline_and_generation_uses_fresh_principles(
    tmp_path, caplog,
):
    context = RuntimeContext.from_root(tmp_path)
    _seed_corpus(context)
    _stale_view(context)

    grounding = generation_grounding.load_generation_grounding(context=context)
    refreshed = json.loads(context.paths.connections_json.read_text())

    assert grounding["corpus_evidence_root"] == _current_root(context)
    assert refreshed["corpus_evidence_root"] == grounding["corpus_evidence_root"]
    assert grounding["principle_ids"]
    assert "stale-principle" not in grounding["principle_ids"]
    assert grounding["principle_version_ids"]
    assert grounding["connections_snapshot_id"] in {
        path.name for path in context.paths.connections_snapshots.glob("*.json")
    }
    assert "connections stale for evidence_root" in caplog.text
    assert "\u2192 refreshed" in caplog.text


def test_fresh_view_is_reused_without_discovery_or_rewrite(tmp_path, monkeypatch):
    context = RuntimeContext.from_root(tmp_path)
    _seed_corpus(context)
    generation_grounding.load_generation_grounding(context=context)
    before = context.paths.connections_json.read_bytes()
    snapshots = {
        path.name: path.read_bytes()
        for path in context.paths.connections_snapshots.glob("*.json")
    }

    def unexpected_discovery(*_args, **_kwargs):
        raise AssertionError("fresh grounding must not rebuild")

    monkeypatch.setattr(
        generation_grounding.brain_connect,
        "discover",
        unexpected_discovery,
    )
    grounding = generation_grounding.load_generation_grounding(context=context)

    assert grounding["corpus_evidence_root"] == _current_root(context)
    assert context.paths.connections_json.read_bytes() == before
    assert {
        path.name: path.read_bytes()
        for path in context.paths.connections_snapshots.glob("*.json")
    } == snapshots


def test_refresh_artifact_is_clock_independent_for_identical_corpus(
    tmp_path, monkeypatch,
):
    contexts = [
        RuntimeContext.from_root(tmp_path / "early"),
        RuntimeContext.from_root(tmp_path / "late"),
    ]
    for context in contexts:
        _seed_corpus(context)
        _stale_view(context)

    monkeypatch.setattr(time, "time", lambda: 1.0)
    early = generation_grounding.load_generation_grounding(context=contexts[0])
    monkeypatch.setattr(time, "time", lambda: 4_000_000_000.0)
    late = generation_grounding.load_generation_grounding(context=contexts[1])

    assert contexts[0].paths.connections_json.read_bytes() == (
        contexts[1].paths.connections_json.read_bytes()
    )
    assert early == late
    assert early["connections_snapshot_id"] == late["connections_snapshot_id"]


def test_dream_and_synthesis_share_one_evidence_root_keyed_distillation(
    tmp_path, monkeypatch,
):
    context = RuntimeContext.from_root(tmp_path)
    _seed_corpus(context)
    _stale_view(context)
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    monkeypatch.setattr(
        "penrose.evidence_cards.build_cards",
        lambda **_kwargs: [],
    )

    packet = dream.build_evidence_packet(context=context)
    graph = corpus.build_files(context=context)
    kill_nodes = [
        node for node in graph["nodes"]
        if (node.get("data_provenance") or {}).get("evidence_kind")
        == "adjudicated_structural_kill_cluster"
    ]

    dream_versions = packet["generation_grounding"][
        "grounding_principle_version_ids"
    ]
    synthesis_versions = [
        node["principle_version_id"] for node in kill_nodes
    ]
    assert synthesis_versions == dream_versions
    assert graph["generation_grounding"] == packet["generation_grounding"]
    assert {
        node["data_provenance"]["corpus_evidence_root"] for node in kill_nodes
    } == {packet["generation_grounding"]["corpus_evidence_root"]}


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_generation_run_record_freezes_grounding_identity(
    tmp_path, monkeypatch, kind,
):
    context = RuntimeContext.from_root(tmp_path / kind)
    _seed_corpus(context)
    _stale_view(context)
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    monkeypatch.setattr("penrose.config.GENERATIVE_LAYER_ENABLED", True)

    if kind == "dream":
        monkeypatch.setattr(
            dream,
            "capability_manifest",
            lambda **_kwargs: {
                "series": {},
                "catalog_available": False,
                "capability_snapshot_hash": "capabilities",
            },
        )
        monkeypatch.setattr(
            dream,
            "generate_candidates",
            lambda *_args, **_kwargs: (
                [],
                {
                    "model": "fixture",
                    "prompt_hash": "prompt",
                    "generation_attempts": 1,
                },
            ),
        )
        manifest = dream.run_dream(
            n=1,
            generate_only=True,
            run_id="phase3-dream",
            context=context,
        )
        frozen = json.loads(
            (context.paths.dream_archives / "phase3-dream" / "evidence.json").read_text()
        )
    else:
        monkeypatch.setattr(
            synthesize,
            "capability_manifest",
            lambda **_kwargs: {
                "series": {},
                "catalog_available": False,
                "capability_snapshot_hash": "capabilities",
            },
        )
        monkeypatch.setattr(
            synthesize,
            "generate",
            lambda _n, _corpus, _caps, *, seed: (
                [],
                {
                    "model": "fixture",
                    "prompt_hash": "prompt",
                    "generation_seed": seed,
                    "generation_attempts": 1,
                },
            ),
        )
        manifest = synthesize.run_synthesis(
            n=1,
            generate_only=True,
            run_id="phase3-synthesis",
            context=context,
        )
        frozen = json.loads(
            (
                context.paths.synthesis_archives
                / "phase3-synthesis"
                / "corpus.json"
            ).read_text()
        )

    receipt = frozen["generation_grounding"]
    assert manifest["corpus_evidence_root"] == receipt["corpus_evidence_root"]
    assert manifest["connections_snapshot_id"] == receipt["connections_snapshot_id"]
    assert manifest["grounding_principle_ids"] == receipt["grounding_principle_ids"]
    assert manifest["grounding_principle_version_ids"] == (
        receipt["grounding_principle_version_ids"]
    )
    assert manifest["grounding_principle_version_ids"]


def test_refresh_failure_falls_back_to_existing_view(tmp_path, monkeypatch, caplog):
    context = RuntimeContext.from_root(tmp_path)
    _seed_corpus(context)
    stale = _stale_view(context)
    monkeypatch.setattr(
        generation_grounding.brain_connect,
        "discover",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("fixture")),
    )

    grounding = generation_grounding.load_generation_grounding(context=context)

    assert context.paths.connections_json.read_bytes() == stale
    assert grounding["corpus_evidence_root"] == "0" * 64
    assert grounding["principle_ids"] == ["stale-principle"]
    assert "refresh failed (RuntimeError); using the existing connections view" in caplog.text
