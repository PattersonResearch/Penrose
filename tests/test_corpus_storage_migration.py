"""W5.5 exact-byte and failure coverage for corpus projections."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from penrose import corpus, storage
from penrose.failures import ArtifactWriteFailure


def _context(tmp_path: Path):
    paths = SimpleNamespace(
        concepts=tmp_path / "reports" / "concepts.jsonl",
        corpus_json=tmp_path / "dashboard" / "corpus.json",
        corpus_graph=tmp_path / "reports" / "corpus_graph.jsonl",
    )
    paths.concepts.parent.mkdir(parents=True)
    paths.concepts.write_text("", encoding="utf-8")
    return SimpleNamespace(paths=paths)


def _graph() -> dict:
    return {
        "nodes": [{"node_id": "n-µ", "score": 1.0}],
        "edges": [{"source": "n-µ", "target": "n-2", "weight": 0.5}],
    }


def test_corpus_json_atomic_migration_preserves_exact_legacy_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    context = _context(tmp_path)
    graph = _graph()
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs: graph)

    assert corpus.build_files(context=context) is graph

    expected = json.dumps(graph, indent=2, default=str).encode("utf-8")
    assert context.paths.corpus_json.read_bytes() == expected
    assert not expected.endswith(b"\n")
    assert context.paths.corpus_json.with_name("corpus.json.lock").exists()
    expected_graph = b"".join(
        (json.dumps(edge) + "\n").encode("utf-8") for edge in graph["edges"]
    )
    assert context.paths.corpus_graph.read_bytes() == expected_graph
    assert context.paths.corpus_graph.with_name("corpus_graph.jsonl.lock").exists()


def test_corpus_json_pre_replace_failure_preserves_prior_projection(
    tmp_path: Path, monkeypatch
) -> None:
    context = _context(tmp_path)
    prior = b'{"prior": true}'
    context.paths.corpus_json.parent.mkdir(parents=True)
    context.paths.corpus_json.write_bytes(prior)
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs: _graph())
    original_replace = storage.os.replace

    def fail_target_replace(source, target):
        if Path(target) == context.paths.corpus_json:
            raise OSError("injected corpus replace failure")
        return original_replace(source, target)

    monkeypatch.setattr(storage.os, "replace", fail_target_replace)
    with pytest.raises(ArtifactWriteFailure):
        corpus.build_files(context=context)

    assert context.paths.corpus_json.read_bytes() == prior
    assert not context.paths.corpus_graph.exists()


def test_corpus_graph_pre_replace_failure_preserves_prior_independently(
    tmp_path: Path, monkeypatch
) -> None:
    context = _context(tmp_path)
    prior_graph = b'{"prior": true}\n'
    context.paths.corpus_graph.write_bytes(prior_graph)
    graph = _graph()
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs: graph)
    original_replace = storage.os.replace

    def fail_target_replace(source, target):
        if Path(target) == context.paths.corpus_graph:
            raise OSError("injected graph replace failure")
        return original_replace(source, target)

    monkeypatch.setattr(storage.os, "replace", fail_target_replace)
    with pytest.raises(ArtifactWriteFailure):
        corpus.build_files(context=context)

    expected_corpus = json.dumps(graph, indent=2, default=str).encode("utf-8")
    assert context.paths.corpus_json.read_bytes() == expected_corpus
    assert context.paths.corpus_graph.read_bytes() == prior_graph


def test_empty_corpus_graph_remains_an_empty_file(tmp_path: Path, monkeypatch) -> None:
    context = _context(tmp_path)
    graph = {"nodes": [], "edges": []}
    monkeypatch.setattr(corpus, "configured_reserve_epochs", lambda: [{}])
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs: graph)

    corpus.build_files(context=context)

    assert context.paths.corpus_graph.read_bytes() == b""
