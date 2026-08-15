"""Fail-closed identity boundaries for loaded Dream and synthesis manifests."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from penrose import config, dream, synthesize
from penrose.confirmation import confirm_run


def _manifest(root: Path, run_id: str, source_type: str) -> dict:
    manifest = {
        "schema_version": 1,
        "dream_run_id": run_id,
        "source_type": source_type,
        "status": "complete",
        "generation_budget": 1,
        "candidates_generated": 1,
        "artifact_dir": str(root),
    }
    if source_type == "synthesized_hypothesis":
        manifest["synthesis_run_id"] = run_id
    return manifest


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*") if path.is_file() and not path.is_symlink()
    }


def _write_manifest(root: Path, manifest: dict) -> None:
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps(manifest))


def _assert_only_operation_lock_added(
    before: dict[str, bytes], after: dict[str, bytes], archive: Path, run_id: str
) -> None:
    lock = f"{archive.name}/.{run_id}.generation.operation.lock"
    assert after.pop(lock) == b""
    assert after == before


@pytest.mark.parametrize("kind,field,value", [
    ("dream", "artifact_dir", "outside"),
    ("dream", "artifact_dir", "alias"),
    ("dream", "artifact_dir", "dot-alias"),
    ("dream", "artifact_dir", "missing"),
    ("dream", "dream_run_id", "other-run"),
    ("dream", "dream_run_id", "../unsafe"),
    ("dream", "source_type", "missing"),
    ("dream", "source_type", "synthesized_hypothesis"),
    ("synthesis", "artifact_dir", "outside"),
    ("synthesis", "artifact_dir", "alias"),
    ("synthesis", "artifact_dir", "missing"),
    ("synthesis", "dream_run_id", "other-run"),
    ("synthesis", "synthesis_run_id", "other-run"),
    ("synthesis", "synthesis_run_id", r"unsafe\id"),
    ("synthesis", "source_type", "missing"),
    ("synthesis", "source_type", "generated_hypothesis"),
])
def test_loaded_manifest_tampering_is_rejected_before_runner_writes(
        tmp_path, monkeypatch, kind, field, value):
    run_id = f"identity-{kind}"
    archive = tmp_path / f"{kind}-archives"
    root = archive / run_id
    source_type = (
        "generated_hypothesis" if kind == "dream" else "synthesized_hypothesis"
    )
    manifest = _manifest(root, run_id, source_type)
    if value == "missing":
        manifest.pop(field)
    elif value == "outside":
        manifest[field] = str(tmp_path / "outside")
    elif value == "alias":
        manifest[field] = str(root) + "/"
    elif value == "dot-alias":
        manifest[field] = f"{root.parent}/./{run_id}"
    else:
        manifest[field] = value
    _write_manifest(root, manifest)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    if kind == "dream":
        monkeypatch.setattr(config, "DREAM_ARCHIVES", archive)
        monkeypatch.setattr(config, "DREAM_RUNS", tmp_path / "dream_runs.jsonl")
        invoke = lambda: dream.run_dream(n=1, run_id=run_id)
    else:
        monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", archive)
        monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
        invoke = lambda: synthesize.run_synthesis(n=1, run_id=run_id)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError):
        invoke()

    _assert_only_operation_lock_added(before, _snapshot(tmp_path), archive, run_id)
    assert not (tmp_path / "dream_runs.jsonl").exists()
    assert not (tmp_path / "synthesis_runs.jsonl").exists()
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_symlinked_run_root_is_rejected_zero_write(tmp_path, monkeypatch, kind):
    run_id = f"linked-{kind}"
    archive = tmp_path / f"{kind}-archives"
    outside = tmp_path / f"outside-{kind}"
    source_type = (
        "generated_hypothesis" if kind == "dream" else "synthesized_hypothesis"
    )
    _write_manifest(outside, _manifest(archive / run_id, run_id, source_type))
    archive.mkdir()
    (archive / run_id).symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    if kind == "dream":
        monkeypatch.setattr(config, "DREAM_ARCHIVES", archive)
        monkeypatch.setattr(config, "DREAM_RUNS", tmp_path / "dream_runs.jsonl")
        invoke = lambda: dream.run_dream(n=1, run_id=run_id)
    else:
        monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", archive)
        monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
        invoke = lambda: synthesize.run_synthesis(n=1, run_id=run_id)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match="symlink"):
        invoke()

    _assert_only_operation_lock_added(before, _snapshot(tmp_path), archive, run_id)


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_symlinked_manifest_file_is_rejected_zero_write(tmp_path, monkeypatch, kind):
    run_id = f"manifest-link-{kind}"
    archive = tmp_path / f"{kind}-archives"
    root = archive / run_id
    root.mkdir(parents=True)
    source_type = (
        "generated_hypothesis" if kind == "dream" else "synthesized_hypothesis"
    )
    external_manifest = tmp_path / f"{kind}-manifest.json"
    external_manifest.write_text(json.dumps(_manifest(root, run_id, source_type)))
    (root / "manifest.json").symlink_to(external_manifest)
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    if kind == "dream":
        monkeypatch.setattr(config, "DREAM_ARCHIVES", archive)
        invoke = lambda: dream.run_dream(n=1, run_id=run_id)
    else:
        monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", archive)
        invoke = lambda: synthesize.run_synthesis(n=1, run_id=run_id)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match="symlink"):
        invoke()

    _assert_only_operation_lock_added(before, _snapshot(tmp_path), archive, run_id)


def test_confirmation_rejects_unsafe_run_id_before_path_lookup(tmp_path, monkeypatch):
    archive = tmp_path / "syntheses"
    archive.mkdir()
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", archive)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError, match="run_id"):
        confirm_run("../outside")

    assert _snapshot(tmp_path) == before
    assert not (tmp_path / "outside").exists()


def test_confirmation_rejects_tampered_manifest_before_shortlist_write(tmp_path, monkeypatch):
    run_id = "confirm-tampered"
    archive = tmp_path / "syntheses"
    root = archive / run_id
    manifest = _manifest(root, run_id, "synthesized_hypothesis")
    manifest["artifact_dir"] = str(tmp_path / "outside")
    manifest["pipeline_run"] = {"decisions": []}
    _write_manifest(root, manifest)
    (root / "candidates.normalized.jsonl").write_text("")
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", archive)
    before = _snapshot(tmp_path)

    with pytest.raises(ValueError):
        confirm_run(run_id)

    after = _snapshot(tmp_path)
    advisory = "syntheses/.confirmation-operation.operation.lock"
    # The outer operation lock is intentionally acquired before the first
    # authoritative archive read. Its empty, protected-state-excluded sidecar
    # is the only permitted delta; no run artifact or shortlist may be written.
    assert after.pop(advisory) == b""
    assert after == before
    assert not (root / "confirmation_shortlist.json").exists()
    assert not (tmp_path / "outside").exists()


def test_valid_loaded_manifest_identity_is_returned_unchanged(tmp_path):
    root = tmp_path / "syntheses" / "valid-run"
    manifest = _manifest(root, "valid-run", "synthesized_hypothesis")
    _write_manifest(root, manifest)

    loaded = dream._load_run_manifest(root, "valid-run", "synthesized_hypothesis")

    assert loaded == manifest


def test_historical_legacy_manifest_is_refused_without_auto_upgrade(tmp_path):
    """Pre-authority manifests stay historical evidence; loaders never rewrite them."""
    root = tmp_path / "syntheses" / "legacy-run"
    root.mkdir(parents=True)
    legacy = {"schema_version": 0, "status": "complete", "generation_budget": 1}
    path = root / "manifest.json"
    path.write_text(json.dumps(legacy))
    before = path.read_bytes()

    with pytest.raises(ValueError):
        dream._load_run_manifest(root, "legacy-run", "synthesized_hypothesis")

    assert path.read_bytes() == before
    assert json.loads(path.read_text()) == legacy


def test_manifest_fifo_is_refused_without_blocking(tmp_path):
    root = tmp_path / "syntheses" / "fifo-run"
    root.mkdir(parents=True)
    os.mkfifo(root / "manifest.json")
    outcome = []

    def load():
        try:
            dream._load_run_manifest(root, "fifo-run", "synthesized_hypothesis")
        except Exception as exc:  # noqa: BLE001 -- the exception type is asserted below
            outcome.append(exc)

    worker = threading.Thread(target=load, daemon=True)
    started = time.monotonic()
    worker.start()
    worker.join(timeout=1.0)

    assert not worker.is_alive(), "manifest loader blocked on a FIFO"
    assert time.monotonic() - started < 1.0
    assert outcome and isinstance(outcome[0], ValueError)


def test_manifest_path_identity_swap_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "syntheses" / "swapped-run"
    manifest = _manifest(root, "swapped-run", "synthesized_hypothesis")
    _write_manifest(root, manifest)
    real_stat = dream.os.stat
    manifest_stats = 0

    def changed_stat(path, *args, **kwargs):
        nonlocal manifest_stats
        result = real_stat(path, *args, **kwargs)
        if path == "manifest.json" and kwargs.get("follow_symlinks") is False:
            manifest_stats += 1
            if manifest_stats >= 1:
                values = list(result)
                values[1] += 1  # st_ino
                return os.stat_result(values)
        return result

    monkeypatch.setattr(dream.os, "stat", changed_stat)

    with pytest.raises(ValueError, match="changed identity"):
        dream._load_run_manifest(root, "swapped-run", "synthesized_hypothesis")


def test_run_artifact_same_inode_in_place_mutation_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    path = root / "manifest.json"
    original = b'{"value":"aaaaaaaa"}'
    replacement = b'{"value":"bbbbbbbb"}'
    path.write_bytes(original)
    real_read = dream.os.read
    mutated = False

    def mutate_after_read(fd, size):
        nonlocal mutated
        content = real_read(fd, size)
        if content and not mutated:
            mutated = True
            path.write_bytes(replacement)
        return content

    monkeypatch.setattr(dream.os, "read", mutate_after_read)

    with pytest.raises(ValueError, match="changed identity or content"):
        dream._read_run_bytes(root, path)
