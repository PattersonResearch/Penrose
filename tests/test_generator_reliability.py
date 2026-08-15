from __future__ import annotations

import json
from pathlib import Path

import pytest


def _response():
    from penrose import llm

    return llm.LLMResponse(
        text="{}", model="test", in_tokens=0, out_tokens=0, cost_usd=0.0,
        elapsed_s=0.0,
    )


def _candidate(statement: str = "candidate") -> dict:
    return {
        "statement": statement, "mechanism": "test mechanism", "scope": "synthetic",
        "horizon": "1d", "strategy_class": "test", "candidate_class": "testable_now",
        "inspired_by": ["cross-1"], "falsifier": "no effect",
        "spec": {
            "signal": "zscore(signal_a, 20)", "trade_series": "trade_a",
            "position_map": "sign",
        },
    }


def _configure_synthesis(monkeypatch, tmp_path, *, nodes=None, capabilities=None) -> None:
    from penrose import config, synthesize

    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(
        synthesize, "build_files",
        lambda: {"nodes": nodes if nodes is not None else [
            {"node_id": "cross-1", "level": "cross_family_mechanism"}
        ]},
    )
    monkeypatch.setattr(
        synthesize, "capability_manifest",
        lambda: capabilities if capabilities is not None else {
            "series": ["signal_a", "trade_a"], "catalog_available": True,
        },
    )


def _configure_dream(monkeypatch, tmp_path) -> None:
    from penrose import config, dream

    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(config, "DREAM_ARCHIVES", tmp_path / "dreams")
    monkeypatch.setattr(config, "DREAM_RUNS", tmp_path / "dream_runs.jsonl")
    monkeypatch.setattr(
        dream, "build_evidence_packet",
        lambda: {"eligible_verdicts": [], "snapshot_hash": "evidence"},
    )
    monkeypatch.setattr(
        dream, "capability_manifest",
        lambda: {"series": [], "catalog_available": False},
    )


def _latest_manifest(root: Path, run_id: str, kind: str) -> dict:
    from penrose import dream

    source_type = (
        "generated_hypothesis" if kind == "dream" else "synthesized_hypothesis"
    )
    return dream._load_run_manifest(root, run_id, source_type)


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_transient_generation_exhaustion_fails_cleanly(tmp_path, monkeypatch, kind):
    from penrose import config, dream, synthesize

    calls = []

    def fail_transient(*_args, **_kwargs):
        calls.append(1)
        raise TimeoutError("upstream timed out")

    if kind == "dream":
        _configure_dream(monkeypatch, tmp_path)
        monkeypatch.setattr(dream.llm, "call_json", fail_transient)
        run_id = "retry-dream-fails"
        with pytest.raises(RuntimeError):
            dream.run_dream(n=2, generate_only=True, run_id=run_id)
        root = tmp_path / "dreams" / run_id
    else:
        _configure_synthesis(monkeypatch, tmp_path, nodes=[])
        monkeypatch.setattr(synthesize.llm, "call_json", fail_transient)
        run_id = "retry-synthesis-fails"
        with pytest.raises(RuntimeError):
            synthesize.run_synthesis(n=2, generate_only=True, run_id=run_id)
        root = tmp_path / "syntheses" / run_id

    manifest = _latest_manifest(root, run_id, kind)
    assert len(calls) == config.GENERATION_LLM_MAX_ATTEMPTS
    assert manifest["status"] == "failed"
    assert manifest["generation_attempts"] == config.GENERATION_LLM_MAX_ATTEMPTS
    assert manifest["degraded_reason"].startswith("transient_generation_error:")
    assert manifest["candidates_generated"] == 0
    assert not (root / "candidates.raw.jsonl").exists()
    assert not (root / "candidates.normalized.jsonl").exists()
    assert "pipeline_run" not in manifest


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_transient_generation_success_records_attempts(tmp_path, monkeypatch, kind):
    from penrose import dream, synthesize

    calls = []

    def retry_then_succeed(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("read timeout")
        return (
            {"candidates": [_candidate()]}, _response()
        )

    if kind == "dream":
        _configure_dream(monkeypatch, tmp_path)
        monkeypatch.setattr(dream.llm, "call_json", retry_then_succeed)
        manifest = dream.run_dream(n=1, generate_only=True, run_id="retry-dream-ok")
    else:
        _configure_synthesis(monkeypatch, tmp_path)
        monkeypatch.setattr(synthesize.llm, "call_json", retry_then_succeed)
        manifest = synthesize.run_synthesis(
            n=1, generate_only=True, run_id="retry-synthesis-ok")

    assert len(calls) == 2
    assert manifest["status"] == "generated_only"
    assert manifest["generation_attempts"] == 2
    assert manifest["candidates_generated"] == 1
    assert manifest["generation_provenance"]["generation_attempts"] == 2


def test_non_transient_generation_error_is_not_retried(tmp_path, monkeypatch):
    from penrose import synthesize

    calls = []

    class SchemaError(Exception):
        pass

    def fail_schema(*_args, **_kwargs):
        calls.append(1)
        raise SchemaError("deterministic schema failure")

    _configure_synthesis(monkeypatch, tmp_path)
    monkeypatch.setattr(synthesize.llm, "call_json", fail_schema)
    run_id = "schema-fails-once"
    with pytest.raises(RuntimeError):
        synthesize.run_synthesis(n=1, generate_only=True, run_id=run_id)

    manifest = _latest_manifest(tmp_path / "syntheses" / run_id, run_id, "synthesis")
    assert len(calls) == 1
    assert manifest["status"] == "failed"
    assert manifest["generation_attempts"] == 1
    assert manifest["degraded_reason"] == "non_transient_generation_error:SchemaError"
    assert not (tmp_path / "syntheses" / run_id / "candidates.raw.jsonl").exists()


def test_same_run_resumes_archived_generation_and_new_run_regenerates(tmp_path, monkeypatch):
    from penrose import synthesize

    calls = []

    def generate_once(*_args, **_kwargs):
        calls.append(1)
        return {"candidates": [_candidate("replayable candidate")]}, _response()

    _configure_synthesis(monkeypatch, tmp_path)
    monkeypatch.setattr(synthesize.llm, "call_json", generate_once)
    first = synthesize.run_synthesis(n=1, generate_only=True, run_id="replay-same")
    root = Path(first["artifact_dir"])
    manifest_bytes = (root / "manifest.json").read_bytes()
    raw_bytes = (root / "candidates.raw.jsonl").read_bytes()
    normalized_bytes = (root / "candidates.normalized.jsonl").read_bytes()

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("generator was invoked while resuming an archived run")

    monkeypatch.setattr(synthesize.llm, "call_json", fail_if_called)
    resumed = synthesize.run_synthesis(n=1, generate_only=True, run_id="replay-same")
    assert resumed == first
    assert len(calls) == 1
    assert (root / "manifest.json").read_bytes() == manifest_bytes
    assert (root / "candidates.raw.jsonl").read_bytes() == raw_bytes
    assert (root / "candidates.normalized.jsonl").read_bytes() == normalized_bytes

    monkeypatch.setattr(synthesize.llm, "call_json", generate_once)
    fresh = synthesize.run_synthesis(n=1, generate_only=True, run_id="replay-new")
    assert len(calls) == 2
    assert fresh["generation_seed"] != first["generation_seed"]


@pytest.mark.parametrize("emitted", [[], None, {"not": "a candidate list"}])
def test_empty_or_malformed_emission_is_a_clean_zero_yield(tmp_path, monkeypatch, emitted):
    from penrose import synthesize

    _configure_synthesis(monkeypatch, tmp_path, nodes=[])

    def empty_generation(*_args, **_kwargs):
        return {"candidates": emitted}, _response()

    monkeypatch.setattr(synthesize.llm, "call_json", empty_generation)
    manifest = synthesize.run_synthesis(
        n=1, generate_only=False, run_id=f"empty-emission-{len(str(emitted))}")

    assert manifest["status"] == "no_admitted_candidates"
    assert manifest["candidates_generated"] == 0
    assert manifest["candidates_admitted"] == 0
    assert manifest["generation_funnel"]["zero_yield_stage"] == "emitted"
    assert manifest["generation_funnel"]["reconciles"] is True
    assert "pipeline_run" not in manifest


def test_semantic_dedup_uses_executable_spec_not_prose():
    from penrose.synthesize import normalize

    first = _candidate("different prose A")
    same_spec = _candidate("different prose B")
    distinct_spec = _candidate("different prose C")
    distinct_spec["spec"]["signal"] = "zscore(signal_a, 40)"
    _claims, rows = normalize(
        "semantic-dedup", [first, same_spec, distinct_spec],
        {"nodes": [{"node_id": "cross-1", "level": "cross_family_mechanism"}]},
        {"series": ["signal_a", "trade_a"], "catalog_available": True},
    )

    assert rows[0]["admitted"] is True
    assert rows[1]["duplicate_in_run"] is True
    assert rows[1]["admitted"] is False
    assert rows[2]["duplicate_in_run"] is False
    assert rows[2]["admitted"] is True
