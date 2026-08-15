import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def test_run_id_rejects_paths():
    from penrose.dream import _validate_run_id

    for bad in ("../escape", "/tmp/escape", "a/b", "..", "a..b", 7, None):
        with pytest.raises(ValueError):
            _validate_run_id(bad)
    assert _validate_run_id("dream-20260621.safe_1") == "dream-20260621.safe_1"


def test_candidate_archive_is_immutable(tmp_path):
    from penrose import dream

    manifest = dream.create_manifest(
        run_id="immutable-test", generation_budget=1, model="test",
        corpus_snapshot_hash="abc", root=tmp_path / "immutable-test")
    dream.record_candidates(manifest, [{"statement": "first"}])
    dream.record_candidates(manifest, [{"statement": "first"}])
    with pytest.raises(RuntimeError):
        dream.record_candidates(manifest, [{"statement": "different"}])


def test_capability_manifest_is_runtime_catalog_intersection(tmp_path, monkeypatch):
    from penrose import dream
    from penrose.pipeline import impl_gen

    data = tmp_path / "known.parquet"
    data.write_bytes(b"fixture")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        "series:\n"
        "  known_series:\n"
        "    provenance: venue-a\n"
        "    frequency: daily\n"
        "    coverage: [2020-01-01, 2025-12-31]\n"
        "    status: raw\n"
        "    adapter: fixture\n"
        "    point_in_time: true\n"
        "    freshness: current\n"
        "    units: usd\n"
        "    field: close\n"
        "    contract: Series\n"
        "    loader: fixture-loader\n"
        f"    path: {data.name}\n"
        "  catalog_only:\n"
        "    provenance: venue-b\n"
    )
    monkeypatch.setattr(dream, "DEFAULT_CATALOG_PATH", catalog)
    monkeypatch.setattr(dream, "_trusted_classes", lambda: [])
    monkeypatch.setattr(
        impl_gen, "BUNDLE_KEYS", {"known_series": "adapter", "adapter_only": "adapter"})

    first = dream.capability_manifest()
    second = dream.capability_manifest()

    assert first["catalog_available"] is True
    assert first["available_series"] == ["known_series"]
    assert set(first["series"]) == {"known_series"}
    assert first["series"]["known_series"]["name"] == "known_series"
    assert first["series"]["known_series"]["venue"] == "venue-a"
    assert first["series"]["known_series"]["data_path"] == str(data.resolve())
    assert first["series"]["known_series"]["data_size"] == data.stat().st_size
    assert first["capability_snapshot_hash"]
    assert first["capability_snapshot_hash"] == second["capability_snapshot_hash"]


def test_capability_manifest_empty_or_unreadable_catalog_fails_closed(tmp_path, monkeypatch):
    from penrose import dream
    from penrose.pipeline import impl_gen

    monkeypatch.setattr(dream, "_trusted_classes", lambda: [])
    monkeypatch.setattr(impl_gen, "BUNDLE_KEYS", {"known_series": "adapter"})
    empty = tmp_path / "empty.yaml"
    empty.write_text("series: {}\n")
    monkeypatch.setattr(dream, "DEFAULT_CATALOG_PATH", empty)

    for path in (empty, tmp_path / "missing.yaml"):
        monkeypatch.setattr(dream, "DEFAULT_CATALOG_PATH", path)
        capabilities = dream.capability_manifest()
        assert capabilities["catalog_available"] is False
        assert capabilities["series"] == {}
        assert capabilities["available_series"] == []


def test_create_manifest_pins_capability_snapshot(tmp_path, monkeypatch):
    from penrose import dream

    monkeypatch.setattr(
        dream, "capability_manifest",
        lambda: {"capability_snapshot_hash": "cap-hash", "catalog_available": True},
    )
    manifest = dream.create_manifest(
        run_id="capability-manifest", generation_budget=1, model="test",
        corpus_snapshot_hash="corpus", root=tmp_path / "run")

    assert manifest["capability_snapshot_hash"] == "cap-hash"
    assert manifest["catalog_available"] is True
    saved = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert saved["capability_snapshot_hash"] == "cap-hash"
    assert saved["catalog_available"] is True


def test_interrupted_registered_run_resumes(tmp_path, monkeypatch):
    from penrose import config, dream
    from penrose.pipeline import p7_backtest as p7

    archive_root = tmp_path / "dreams"
    run_root = archive_root / "resume-test"
    monkeypatch.setattr(config, "DREAM_ARCHIVES", archive_root)
    monkeypatch.setattr(config, "DREAM_RUNS", tmp_path / "dream_runs.jsonl")
    # PEN-17: this test exercises the end-to-end dream entry point intentionally.
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(p7, "LEDGER", tmp_path / "ledger.tsv")

    dream.create_manifest(
        run_id="resume-test", generation_budget=2, model="test",
        corpus_snapshot_hash="abc", root=run_root)
    monkeypatch.setattr(
        dream, "build_evidence_packet", lambda: {"eligible_verdicts": [], "snapshot_hash": "abc"})
    monkeypatch.setattr(
        dream, "capability_manifest", lambda: {"series": [], "trusted_strategy_classes": []})
    monkeypatch.setattr(
        dream, "generate_candidates",
        lambda n, evidence, capabilities: (
            [
                {"statement": "candidate one", "strategy_class": "carry-a",
                 "candidate_class": "testable_now"},
                {"statement": "candidate two", "strategy_class": "carry-b",
                 "candidate_class": "conceptual_only"},
            ],
            {"model": "test", "in_tokens": 0, "out_tokens": 0, "cost_usd": 0,
             "cached": False, "prompt_hash": "prompt"},
        ),
    )

    result = dream.run_dream(n=2, generate_only=True, run_id="resume-test")
    assert result["status"] == "generated_only"
    assert result["candidates_generated"] == 2
    assert (run_root / "candidates.raw.jsonl").exists()
    assert dream._load_run_manifest(
        run_root, "resume-test", "generated_hypothesis"
    )["status"] == "generated_only"
