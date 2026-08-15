from __future__ import annotations

import json
from pathlib import Path


def test_empty_capabilities_reject_and_archive_candidate(tmp_path, monkeypatch):
    from penrose import config, synthesize

    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(
        synthesize,
        "build_files",
        lambda: {"nodes": [{"node_id": "mechanism-1", "level": "cross_family_mechanism"}]},
    )
    monkeypatch.setattr(
        synthesize,
        "capability_manifest",
        lambda: {
            "series": [],
            "available_series": [],
            "capability_snapshot_hash": "empty-capability-snapshot",
            "catalog_available": False,
        },
    )
    candidate = {
        "statement": "A made-up series predicts future returns",
        "mechanism": "test",
        "scope": "synthetic",
        "horizon": "1d",
        "strategy_class": "test",
        "candidate_class": "testable_now",
        "inspired_by": ["mechanism-1"],
        "falsifier": "no effect",
        "spec": {
            "signal": "zscore(made_up_series, 20)",
            "trade_series": "made_up_series",
            "position_map": "sign",
        },
    }
    monkeypatch.setattr(
        synthesize,
        "generate",
        lambda n, corpus, capabilities, *, seed: (
            [candidate],
            {"model": "test", "prompt_hash": "prompt", "generation_seed": seed,
             "in_tokens": 0, "out_tokens": 0, "cost_usd": 0.0},
        ),
    )

    manifest = synthesize.run_synthesis(
        n=1, generate_only=False, run_id="empty-capability-synthesis")
    root = Path(manifest["artifact_dir"])
    normalized = [json.loads(line) for line in
                  (root / "candidates.normalized.jsonl").read_text().splitlines()]

    assert manifest["status"] == "no_admitted_candidates"
    assert manifest["capability_snapshot_hash"] == "empty-capability-snapshot"
    assert manifest["catalog_available"] is False
    assert (root / "candidates.raw.jsonl").exists()
    assert len(normalized) == 1
    assert normalized[0]["raw"] == candidate
    assert normalized[0]["reconstructable"] is False
    assert normalized[0]["reconstructable_reason"].startswith("capabilities_unavailable:")
    assert normalized[0]["admitted"] is False
