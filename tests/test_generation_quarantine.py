"""Slice D: reserve outcomes must never become candidate-generation inputs."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from penrose import corpus as corpus_module
from penrose import dream, generation_grounding, synthesize
from penrose.generation_quarantine import GenerationQuarantineError


LEGITIMATE_CORPUS = {
    "nodes": [
        {
            "node_id": "kill-principle-1",
            "level": "family_principle",
            "direction": "negative",
            "statement": "This family failed its discovery robustness checks.",
            "kill_reason": "in_sample_only",
            "support_count": 3,
            "data_provenance": {
                "evidence_kind": "adjudicated_structural_kill_cluster",
                "source_path": "/research/discovery/decisions.jsonl",
            },
        }
    ],
    "generation_grounding": {
        "principles": [
            {
                "principle_id": "principle-1",
                "statement": (
                    "Discovery-only KILL evidence; never use or request confirmation data."
                ),
                "confidence": 0.9,
            }
        ],
        "failure_clusters": [{"kill_reason": "in_sample_only", "count": 3}],
        "cross_domain": [],
    },
    "snapshot_hash": "discovery-only",
}
LEGITIMATE_CAPABILITIES = {
    "series": {
        "btc_daily": {
            "path": "/research/data/btc_daily.csv",
            "binding": {"confirmed": True},
        }
    },
    "catalog_available": True,
}


def test_generation_refuses_injected_reserve_outcome_before_model_call(monkeypatch):
    called = False

    def model_call(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("model must not receive quarantined inputs")

    monkeypatch.setattr(synthesize, "_call_generation_json", model_call)
    leaked = {
        **LEGITIMATE_CORPUS,
        "nodes": [
            {
                **LEGITIMATE_CORPUS["nodes"][0],
                "confirmation_status": "confirmed",
            }
        ],
    }

    with pytest.raises(
        GenerationQuarantineError,
        match=r"corpus\.nodes\[0\]\.confirmation_status.*confirmation_status",
    ):
        synthesize.generate(1, leaked, LEGITIMATE_CAPABILITIES, seed="fixed")
    assert called is False


@pytest.mark.parametrize(
    "source_path, marker",
    [
        ("/state/archives/syntheses/run-1/confirmation.json", "confirmation.json"),
        ("/state/archives/syntheses/run-1/graduation.json", "graduation.json"),
        ("/state/archives/syntheses/confirmation_attempts/e1/a.json", "confirmation_attempts"),
        ("/state/.holdout/reserve.csv", ".holdout"),
        ("/state/reserve/epoch-1.csv", "reserve"),
        ("/state/review_queue.jsonl", "review_queue.jsonl"),
    ],
)
def test_guard_refuses_confirmation_artifact_source_paths(source_path, marker):
    leaked = {
        **LEGITIMATE_CORPUS,
        "nodes": [
            {
                **LEGITIMATE_CORPUS["nodes"][0],
                "data_provenance": {"source_path": source_path},
            }
        ],
    }

    with pytest.raises(GenerationQuarantineError, match=marker):
        synthesize.generate(1, leaked, LEGITIMATE_CAPABILITIES, seed="fixed")


def test_input_assembly_refuses_leak_before_snapshot_or_generation(tmp_path, monkeypatch):
    from penrose import config

    archives = tmp_path / "syntheses"
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", archives)
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(
        synthesize,
        "build_files",
        lambda: {
            "nodes": [
                {
                    "node_id": "leaked",
                    "level": "family_principle",
                    "support_count": 3,
                    "graduation_disposition": "graduated",
                }
            ]
        },
    )
    monkeypatch.setattr(synthesize, "capability_manifest", lambda: LEGITIMATE_CAPABILITIES)
    called = False

    def fake_generate(*_args, **_kwargs):
        nonlocal called
        called = True
        return [], {}

    monkeypatch.setattr(synthesize, "generate", fake_generate)

    with pytest.raises(GenerationQuarantineError, match="graduation_disposition"):
        synthesize.run_synthesis(
            n=1,
            generate_only=True,
            run_id="quarantine-assembly-positive",
        )
    assert called is False
    assert not (archives / "quarantine-assembly-positive" / "corpus.json").exists()


def test_nested_graduation_disposition_is_an_outcome_marker():
    leaked = {
        **LEGITIMATE_CORPUS,
        "generation_grounding": {
            **LEGITIMATE_CORPUS["generation_grounding"],
            "graduation": {"disposition": "not_graduated"},
        },
    }

    with pytest.raises(GenerationQuarantineError, match="disposition"):
        synthesize.generate(1, leaked, LEGITIMATE_CAPABILITIES, seed="fixed")


def test_legitimate_discovery_corpus_and_grounding_still_generate(monkeypatch):
    calls = []

    def model_call(*args, **kwargs):
        calls.append((args, kwargs))
        response = SimpleNamespace(
            model="fixture",
            in_tokens=1,
            out_tokens=1,
            cost_usd=0.0,
        )
        return {
            "candidates": [
                {
                    "statement": "A discovery-grounded candidate.",
                    "inspired_by": ["kill-principle-1"],
                }
            ]
        }, response, 1

    monkeypatch.setattr(synthesize, "_call_generation_json", model_call)

    rows, provenance = synthesize.generate(
        1,
        LEGITIMATE_CORPUS,
        LEGITIMATE_CAPABILITIES,
        seed="fixed",
    )

    assert [row["statement"] for row in rows] == ["A discovery-grounded candidate."]
    assert provenance["generation_attempts"] == 1
    assert len(calls) == 1


_ASSEMBLY_SURFACES = (
    synthesize._inputs,
    corpus_module.build_files,
    dream.capability_manifest,
    generation_grounding.load_generation_grounding,
)
_FORBIDDEN_SYMBOLS = frozenset({
    "CONFIRMATION_RESERVE",
    "HOLDOUT_DIR",
    "REVIEW_QUEUE",
    "confirmation_attempt_summary",
    "confirm_run",
    "holdout_dir",
    "project_graduation",
    "review_queue",
})
_FORBIDDEN_LITERALS = frozenset({
    "confirmation.json",
    "confirmation_attempts",
    "graduation.json",
    "review_queue.jsonl",
})


def _names_and_attributes(tree: ast.AST) -> set[str]:
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names.update(node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute))
    return names


def test_generation_input_assembly_has_no_confirmation_state_reads():
    """A grep/AST tripwire against adding reserve-outcome dependencies to retrieval."""
    for function in _ASSEMBLY_SURFACES:
        source = inspect.getsource(function)
        tree = ast.parse(source)
        symbols = _names_and_attributes(tree)
        literals = {
            node.value.casefold()
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert not (_FORBIDDEN_SYMBOLS & symbols), function.__qualname__
        assert not (_FORBIDDEN_LITERALS & literals), function.__qualname__

    synthesis_source = inspect.getsource(synthesize._run_synthesis_locked)
    assembled = synthesis_source.index(
        "assert_generation_inputs_quarantined(",
        synthesis_source.index("capabilities = call_with_context(capability_manifest)"),
    )
    persisted = synthesis_source.index(
        '_write_immutable(root / "corpus.json"',
    )
    assert assembled < persisted
