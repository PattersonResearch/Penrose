from __future__ import annotations

import json
import hashlib
import multiprocessing
import os
from pathlib import Path

import pytest

from penrose import config, confirmation, dream, generation_archive, storage, synthesize
from penrose.failures import ArtifactWriteFailure, EngineInvariantError


def _run_generator_process(kind: str, run_id: str, barrier, results) -> None:
    try:
        barrier.wait(timeout=10)
        if kind == "dream":
            manifest = dream.run_dream(n=1, generate_only=True, run_id=run_id)
        else:
            manifest = synthesize.run_synthesis(
                n=1, generate_only=True, run_id=run_id
            )
        results.put(("ok", manifest["status"]))
    except BaseException as exc:  # pragma: no cover - asserted in parent
        results.put(("error", type(exc).__name__, str(exc)))


def _configure_generator(kind, tmp_path, monkeypatch, *, counter=None):
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    if kind == "dream":
        monkeypatch.setattr(config, "DREAM_ARCHIVES", tmp_path / "dreams")
        monkeypatch.setattr(config, "DREAM_RUNS", tmp_path / "dream_runs.jsonl")
        monkeypatch.setattr(
            dream,
            "build_evidence_packet",
            lambda: {"eligible_verdicts": [], "snapshot_hash": "evidence"},
        )
        monkeypatch.setattr(
            dream,
            "capability_manifest",
            lambda: {"series": [], "catalog_available": False},
        )

        def generate(*_args, **_kwargs):
            if counter is not None:
                with counter.get_lock():
                    counter.value += 1
            return [], {
                "model": "test",
                "prompt_hash": "prompt",
                "generation_attempts": 1,
            }

        monkeypatch.setattr(dream, "generate_candidates", generate)
        return tmp_path / "dreams", "generated_hypothesis"

    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(synthesize, "build_files", lambda: {"nodes": []})
    monkeypatch.setattr(
        synthesize,
        "capability_manifest",
        lambda: {"series": [], "catalog_available": False},
    )

    def generate(_n, _corpus, _capabilities, *, seed):
        if counter is not None:
            with counter.get_lock():
                counter.value += 1
        return [], {
            "model": "test",
            "prompt_hash": "prompt",
            "generation_seed": seed,
            "generation_attempts": 1,
        }

    monkeypatch.setattr(synthesize, "generate", generate)
    return tmp_path / "syntheses", "synthesized_hypothesis"


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_generation_lifecycle_freezes_registered_base_and_appends_states(
    tmp_path, monkeypatch, kind
):
    archive, source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"immutable-lifecycle-{kind}"
    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis

    final = runner(n=1, generate_only=True, run_id=run_id)
    root = archive / run_id
    base_bytes = (root / "manifest.json").read_bytes()
    base = json.loads(base_bytes)

    assert base["status"] == "registered"
    assert base_bytes == json.dumps(base, indent=2, default=str).encode("utf-8")
    assert final["status"] == "generated_only"
    assert dream._load_run_manifest(root, run_id, source_type) == final
    assert list((root / "manifest_states").glob("????????-*.json"))

    retried = runner(n=1, generate_only=True, run_id=run_id)
    assert retried == final
    assert (root / "manifest.json").read_bytes() == base_bytes
    assert not hasattr(dream, "_atomic_json")
    assert "_atomic_json" not in Path(synthesize.__file__).read_text()


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_legacy_generated_run_persists_derived_compatibility_fields_once(
    tmp_path, monkeypatch, kind
):
    archive, source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"legacy-generated-{kind}"
    root = archive / run_id
    root.mkdir(parents=True)
    base = {
        "schema_version": 1,
        "dream_run_id": run_id,
        "source_type": source_type,
        "status": "generated",
        "registered_at": "legacy",
        "generated_at": "legacy-generated",
        "generation_budget": 1,
        "candidates_generated": 0,
        "candidates_admitted": 0,
        "model": "legacy-model",
        "corpus_snapshot_hash": "legacy-corpus",
        "artifact_dir": str(root),
    }
    if kind == "synthesis":
        base["synthesis_run_id"] = run_id
        (root / "corpus.json").write_text('{"nodes":[]}')
    else:
        (root / "evidence.json").write_text(
            '{"eligible_verdicts":[],"snapshot_hash":"legacy-corpus"}'
        )
    (root / "capabilities.json").write_text(
        '{"series":[],"catalog_available":false,'
        '"capability_snapshot_hash":"legacy-capabilities"}'
    )
    (root / "candidates.raw.jsonl").write_bytes(b"")
    (root / "manifest.json").write_text(json.dumps(base))

    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    final = runner(n=1, generate_only=True, run_id=run_id)
    state_paths = sorted((root / "manifest_states").glob("????????-*.json"))

    assert final["status"] == "generated_only"
    assert final["generation_budget"] == 1
    assert final["candidates_generated"] == 0
    assert final["capability_snapshot_hash"] == "legacy-capabilities"
    assert final["catalog_available"] is False
    if kind == "synthesis":
        assert final["generation_seed"] == synthesize._generation_seed(run_id)
    generated = next(
        json.loads(path.read_text())["manifest"]
        for path in state_paths
        if json.loads(path.read_text())["manifest"]["status"] == "generated"
    )
    assert generated["generation_budget"] == 1
    assert generated["candidates_generated"] == 0
    assert generated["capability_snapshot_hash"] == "legacy-capabilities"
    if kind == "synthesis":
        assert generated["generation_seed"] == synthesize._generation_seed(run_id)
    state_tree = {
        str(path.relative_to(root / "manifest_states")): path.read_bytes()
        for path in (root / "manifest_states").rglob("*")
        if path.is_file()
    }

    retried = runner(n=1, generate_only=True, run_id=run_id)
    assert retried == final
    assert sorted((root / "manifest_states").glob("????????-*.json")) == state_paths
    assert {
        str(path.relative_to(root / "manifest_states")): path.read_bytes()
        for path in (root / "manifest_states").rglob("*")
        if path.is_file()
    } == state_tree


@pytest.mark.parametrize(
    ("field", "conflicting"),
    [("generation_budget", 2), ("generation_seed", "conflicting-seed")],
)
def test_generated_compatibility_retry_refuses_denominator_or_seed_conflict(
    tmp_path, field, conflicting
):
    run_id = "legacy-conflict"
    root = tmp_path / run_id
    base = {
        "schema_version": 1,
        "dream_run_id": run_id,
        "synthesis_run_id": run_id,
        "source_type": "synthesized_hypothesis",
        "status": "generated",
        "generation_budget": 1,
        "candidates_generated": 0,
        "generation_seed": "frozen-seed",
        "artifact_dir": str(root),
    }
    generation_archive.create_base_manifest(
        root,
        base,
        run_id=run_id,
        source_type="synthesized_hypothesis",
        run_id_validator=dream._validate_run_id,
    )
    (root / "candidates.raw.jsonl").write_bytes(b"")
    requested = dict(base, **{field: conflicting})

    with pytest.raises(EngineInvariantError):
        dream.record_candidates(requested, [])
    assert generation_archive.validate_archive(
        root,
        run_id=run_id,
        source_type="synthesized_hypothesis",
        run_id_validator=dream._validate_run_id,
    ).sequence == 0


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_generation_operation_lock_precedes_authoritative_manifest_read(
    tmp_path, monkeypatch, kind
):
    _archive, _source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"read-under-operation-lock-{kind}"
    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    runner(n=1, generate_only=True, run_id=run_id)

    module = dream if kind == "dream" else synthesize
    real_load = module._load_run_manifest
    observed = False

    def load_under_lock(*args, **kwargs):
        nonlocal observed
        ownership = storage._current_operation_ownership()
        assert ownership is not None
        observed = True
        return real_load(*args, **kwargs)

    monkeypatch.setattr(module, "_load_run_manifest", load_under_lock)
    assert runner(n=1, generate_only=True, run_id=run_id)["status"] == "generated_only"
    assert observed


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_manifest_state_directory_fsync_uncertainty_reconciles_in_run(
    tmp_path, monkeypatch, kind
):
    archive, source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"manifest-fsync-{kind}"
    root = archive / run_id
    real_fsync = storage._fsync_directory_descriptor
    state_calls = 0

    def fail_first_state_fsync(parent_fd):
        nonlocal state_calls
        opened = os.fstat(parent_fd)
        states_dir = root / "manifest_states"
        named = states_dir.stat() if states_dir.exists() else None
        if (
            named is not None
            and list(states_dir.glob("????????-*.json"))
            and (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino)
        ):
            state_calls += 1
            if state_calls == 1:
                raise OSError(5, "planted generation state fsync uncertainty")
        return real_fsync(parent_fd)

    monkeypatch.setattr(storage, "_fsync_directory_descriptor", fail_first_state_fsync)
    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    final = runner(n=1, generate_only=True, run_id=run_id)

    assert final["status"] == "generated_only"
    assert state_calls >= 2
    assert dream._load_run_manifest(root, run_id, source_type) == final
    assert json.loads((root / "manifest.json").read_text())["status"] == "registered"


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_prepublication_base_failure_leaves_a_resumable_unregistered_root(
    tmp_path, monkeypatch, kind
):
    archive, _source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"base-recovery-{kind}"
    real_create = storage.immutable_create_at
    failures = 0

    def fail_base(parent_fd, name, payload, **kwargs):
        nonlocal failures
        if name == "manifest.json" and failures < 2:
            failures += 1
            raise ArtifactWriteFailure("planted prepublication base failure")
        return real_create(parent_fd, name, payload, **kwargs)

    monkeypatch.setattr(storage, "immutable_create_at", fail_base)
    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    with pytest.raises(ArtifactWriteFailure):
        runner(n=1, generate_only=True, run_id=run_id)
    root = archive / run_id
    assert root.is_dir() and not (root / "manifest.json").exists()

    monkeypatch.setattr(storage, "immutable_create_at", real_create)
    recovered = runner(n=1, generate_only=True, run_id=run_id)
    assert recovered["status"] == "generated_only"


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_dead_base_publication_orphan_is_recovered_and_removed(
    tmp_path, monkeypatch, kind
):
    archive, _source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"base-orphan-recovery-{kind}"
    root = archive / run_id
    root.mkdir(parents=True)
    dead_pid = 99_999_999
    try:
        os.kill(dead_pid, 0)
    except ProcessLookupError:
        pass
    else:  # pragma: no cover - implausible host PID collision
        pytest.skip("chosen dead PID is unexpectedly active")
    orphan = root / (
        f".manifest.json.{dead_pid}-{'b' * 32}.penrose-storage-tmp.lock"
    )
    orphan.write_bytes(b"prepublication partial bytes")

    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    result = runner(n=1, generate_only=True, run_id=run_id)

    assert result["status"] == "generated_only"
    assert not orphan.exists()
    assert (root / "manifest.json").is_file()


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_unregistered_root_with_unrelated_entry_still_refuses(
    tmp_path, monkeypatch, kind
):
    archive, _source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"base-unrelated-refusal-{kind}"
    root = archive / run_id
    root.mkdir(parents=True)
    (root / ".manifest.json.lookalike.penrose-storage-tmp.lock").write_bytes(b"x")

    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    with pytest.raises(RuntimeError, match="exists without a manifest"):
        runner(n=1, generate_only=True, run_id=run_id)


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_crash_after_raw_before_state_rebuilds_population_and_overemit_denominator(
    tmp_path, monkeypatch, kind
):
    archive, source_type = _configure_generator(kind, tmp_path, monkeypatch)
    candidates = [
        {
            "statement": f"candidate {index}",
            "mechanism": "test",
            "scope": "test",
            "horizon": "1d",
            "strategy_class": "test",
            "candidate_class": "conceptual_only",
            "inspired_by": [],
            "falsifier": "no effect",
        }
        for index in range(3)
    ]
    if kind == "dream":
        monkeypatch.setattr(
            dream,
            "generate_candidates",
            lambda *_args, **_kwargs: (
                candidates,
                {"model": "test", "prompt_hash": "prompt", "generation_attempts": 1},
            ),
        )
        runner = dream.run_dream
    else:
        monkeypatch.setattr(
            synthesize,
            "generate",
            lambda _n, _corpus, _capabilities, *, seed: (
                candidates,
                {
                    "model": "test",
                    "prompt_hash": "prompt",
                    "generation_seed": seed,
                    "generation_attempts": 1,
                },
            ),
        )
        runner = synthesize.run_synthesis

    real_append = dream._append_run_manifest
    crashed = False

    def crash_before_generated_state(manifest):
        nonlocal crashed
        if manifest.get("status") == "generated" and not crashed:
            crashed = True
            raise KeyboardInterrupt("planted hard crash after raw publication")
        return real_append(manifest)

    monkeypatch.setattr(dream, "_append_run_manifest", crash_before_generated_state)
    if kind == "synthesis":
        monkeypatch.setattr(
            synthesize, "_append_run_manifest", crash_before_generated_state
        )
    run_id = f"raw-crash-overemit-{kind}"
    with pytest.raises(KeyboardInterrupt):
        runner(n=1, generate_only=True, run_id=run_id)

    root = archive / run_id
    assert len(dream._read_jsonl(root / "candidates.raw.jsonl", root=root)) == 3
    assert dream._load_run_manifest(root, run_id, source_type)["status"] == "registered"

    monkeypatch.setattr(dream, "_append_run_manifest", real_append)
    if kind == "synthesis":
        monkeypatch.setattr(synthesize, "_append_run_manifest", real_append)
    recovered = runner(n=1, generate_only=True, run_id=run_id)

    assert recovered["status"] == "generated_only"
    assert recovered["candidates_generated"] == 3
    assert recovered["generation_budget"] == 1
    assert recovered["effective_search_denominator"] == 3
    assert set(recovered["family_denominators"].values()) == {3}
    statuses = [
        json.loads(path.read_bytes())["manifest"]["status"]
        for path in sorted((root / "manifest_states").glob("????????-*.json"))
    ]
    assert statuses[0] == "generated"


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
@pytest.mark.parametrize("target_status", ["generated", "search_registered", "generated_only"])
def test_runner_reconciles_pending_lifecycle_before_continuing(
    tmp_path, monkeypatch, kind, target_status
):
    archive_root, _source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"pending-runner-{kind}-{target_status}"
    run_root = archive_root / run_id
    crashed = False

    def crash_at_target_pending():
        nonlocal crashed
        pending = sorted(
            (run_root / "manifest_states" / "_pending").glob("*.json")
        )
        if pending:
            status = json.loads(pending[-1].read_bytes())["manifest"]["status"]
            if status == target_status and not crashed:
                crashed = True
                raise KeyboardInterrupt(f"planted {target_status} pending crash")

    monkeypatch.setattr(
        generation_archive, "_before_sequence_claim", crash_at_target_pending
    )
    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    with pytest.raises(KeyboardInterrupt):
        runner(n=1, generate_only=True, run_id=run_id)

    recovered = runner(n=1, generate_only=True, run_id=run_id)
    assert recovered["status"] == "generated_only"
    assert crashed
    assert generation_archive.validate_archive(
        run_root,
        run_id=run_id,
        source_type=(
            "generated_hypothesis" if kind == "dream" else "synthesized_hypothesis"
        ),
        run_id_validator=dream._validate_run_id,
    )._pending_state_bytes is None


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_runner_recovers_crash_after_generated_slot_before_state(
    tmp_path, monkeypatch, kind
):
    archive_root, _source_type = _configure_generator(kind, tmp_path, monkeypatch)
    run_id = f"slot-crash-runner-{kind}"
    run_root = archive_root / run_id
    real_publish = generation_archive._publish_at
    crashed = False

    def crash_generated_state(root_fd, root, components, name, payload):
        nonlocal crashed
        if components == ("manifest_states",) and name.endswith(".json") and not crashed:
            state = json.loads(payload)
            if state["manifest"]["status"] == "generated":
                crashed = True
                raise KeyboardInterrupt("planted generated slot/state gap")
        return real_publish(root_fd, root, components, name, payload)

    monkeypatch.setattr(generation_archive, "_publish_at", crash_generated_state)
    runner = dream.run_dream if kind == "dream" else synthesize.run_synthesis
    with pytest.raises(KeyboardInterrupt):
        runner(n=1, generate_only=True, run_id=run_id)
    assert list((run_root / "manifest_states" / "_slots").glob("*.sha256"))
    assert not list((run_root / "manifest_states").glob("????????-*.json"))

    recovered = runner(n=1, generate_only=True, run_id=run_id)
    assert recovered["status"] == "generated_only"
    assert crashed


@pytest.mark.parametrize("kind", ["dream", "synthesis"])
def test_process_concurrency_serializes_one_generation_per_run(
    tmp_path, monkeypatch, kind
):
    try:
        context = multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - non-POSIX
        pytest.skip("requires fork to inherit isolated runtime configuration")
    counter = context.Value("i", 0)
    _configure_generator(kind, tmp_path, monkeypatch, counter=counter)
    run_id = f"concurrent-operation-{kind}"
    barrier = context.Barrier(2)
    results = context.Queue()
    processes = [
        context.Process(
            target=_run_generator_process,
            args=(kind, run_id, barrier, results),
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)

    assert all(not process.is_alive() and process.exitcode == 0 for process in processes)
    assert [results.get(timeout=2)[0] for _ in processes] == ["ok", "ok"]
    assert counter.value == 1


def test_confirmation_artifacts_and_failure_attempts_are_create_once(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    final_path = root / "confirmation.json"
    payload = {"status": "complete", "candidate_results": []}
    expected = json.dumps(payload, indent=2, default=str).encode("utf-8")

    confirmation._write_immutable_json(root, final_path, payload)
    confirmation._write_immutable_json(root, final_path, payload)
    assert final_path.read_bytes() == expected
    with pytest.raises(EngineInvariantError):
        confirmation._write_immutable_json(
            root, final_path, {"status": "different"}
        )

    legacy = root / "confirmation_failures" / "epoch-1.json"
    legacy.parent.mkdir(exist_ok=True)
    legacy.write_bytes(b'{"legacy":true}')
    first = {"status": "refused", "epoch_id": "epoch-1", "error": "first"}
    second = {"status": "refused", "epoch_id": "epoch-1", "error": "second"}
    path1 = confirmation._write_failure_attempt(root, "epoch-1", first)
    assert confirmation._write_failure_attempt(root, "epoch-1", first) == path1
    path2 = confirmation._write_failure_attempt(root, "epoch-1", second)

    assert path1 != path2
    assert len(list(path1.parent.glob("*.json"))) == 2
    assert legacy.read_bytes() == b'{"legacy":true}'


def test_confirmation_failure_attempt_recovers_directory_fsync_uncertainty(
    tmp_path, monkeypatch
):
    root = tmp_path / "run"
    root.mkdir()
    failure = {"status": "refused", "epoch_id": "epoch-1", "error": "boom"}
    directory = root / "confirmation_failures" / "epoch-1"
    real_fsync = storage._fsync_directory_descriptor
    failed = False

    def uncertain(parent_fd):
        nonlocal failed
        opened = os.fstat(parent_fd)
        named = directory.stat() if directory.exists() else None
        if (
            named is not None
            and list(directory.glob("*.json"))
            and (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino)
            and not failed
        ):
            failed = True
            raise OSError(5, "planted failure-attempt fsync uncertainty")
        return real_fsync(parent_fd)

    monkeypatch.setattr(storage, "_fsync_directory_descriptor", uncertain)
    with pytest.raises(ArtifactWriteFailure):
        confirmation._write_failure_attempt(root, "epoch-1", failure)
    # Production retries reconcile the already-published attempt before they
    # inspect the semantic burn/checkpoint state.  That must reassert directory
    # durability without allocating another failure record.
    confirmation._reconcile_failure_attempts(root, "epoch-1")
    recovered = next(directory.glob("*.json"))

    assert recovered.exists()
    assert len(list(directory.glob("*.json"))) == 1


@pytest.mark.parametrize(
    "raw",
    [
        b"not-json",
        b'{"status":"refused","status":"complete","epoch_id":"epoch-1"}',
        b'{"status":"refused","epoch_id":"epoch-1","value":NaN}',
        b'{"status":"complete","epoch_id":"epoch-1"}',
        b'{"status":"refused","epoch_id":"other"}',
        b'{"epoch_id":"epoch-1"}',
    ],
)
def test_hash_consistent_confirmation_failure_attempt_still_requires_strict_schema(
    tmp_path, raw
):
    root = tmp_path / "run"
    directory = root / "confirmation_failures" / "epoch-1"
    directory.mkdir(parents=True)
    digest = hashlib.sha256(raw).hexdigest()
    (directory / f"00000001-{digest}.json").write_bytes(raw)

    with pytest.raises(ValueError):
        confirmation._failure_attempts(root, "epoch-1", create=False)


def test_confirmation_failure_attempt_depth_is_bounded(tmp_path):
    root = tmp_path / "run"
    directory = root / "confirmation_failures" / "epoch-1"
    directory.mkdir(parents=True)
    raw = (
        '{"status":"refused","epoch_id":"epoch-1","nested":'
        + "[" * 80
        + "0"
        + "]" * 80
        + "}"
    ).encode()
    digest = hashlib.sha256(raw).hexdigest()
    (directory / f"00000001-{digest}.json").write_bytes(raw)

    with pytest.raises(ValueError, match="depth limit"):
        confirmation._failure_attempts(root, "epoch-1", create=False)


@pytest.mark.parametrize("filename", ["candidates.raw.jsonl", "candidates.normalized.jsonl"])
@pytest.mark.parametrize(
    "malformed",
    [
        b'{"statement":"first","statement":"duplicate"}\n',
        b'{"statement":NaN}\n',
        b'{"statement":Infinity}\n',
        b'{"statement":-Infinity}\n',
        b'{"statement":"valid"}\n{"statement":',
    ],
)
def test_candidate_jsonl_corruption_remains_fail_closed(tmp_path, filename, malformed):
    root = tmp_path / "run"
    root.mkdir()
    path = root / filename
    path.write_bytes(malformed)

    with pytest.raises(ValueError, match="invalid row"):
        dream._read_jsonl(path, root=root)


@pytest.mark.parametrize("filename", ["candidates.raw.jsonl", "candidates.normalized.jsonl"])
def test_candidate_jsonl_deep_nesting_has_stable_failure(tmp_path, filename):
    root = tmp_path / "run"
    root.mkdir()
    path = root / filename
    path.write_text('{"nested":' + "[" * 2_000 + "0" + "]" * 2_000 + "}\n")

    with pytest.raises(ValueError, match="invalid row 1"):
        dream._read_jsonl(path, root=root)


def test_run_artifact_publication_stays_on_held_parent_descriptor(
    tmp_path, monkeypatch
):
    root = tmp_path / "run"
    parent = root / "nested"
    parent.mkdir(parents=True)
    displaced = root / "displaced"
    real_create = storage.immutable_create_at
    swapped = False

    def swap_named_parent(parent_fd, name, payload, **kwargs):
        nonlocal swapped
        if not swapped:
            swapped = True
            parent.rename(displaced)
            parent.mkdir()
        return real_create(parent_fd, name, payload, **kwargs)

    monkeypatch.setattr(storage, "immutable_create_at", swap_named_parent)
    dream._immutable_run_create(root, parent / "artifact.json", b"anchored")

    assert (displaced / "artifact.json").read_bytes() == b"anchored"
    assert not (parent / "artifact.json").exists()
