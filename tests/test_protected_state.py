"""W0 coverage for the protected-state manifest and its isolation tripwires."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

import conftest
from penrose import config, protected_state


REPO_ROOT = Path(__file__).resolve().parents[1]


def _use_isolated_module_shelf(monkeypatch, root: Path) -> None:
    # The shared fixture intentionally leaves the read-only module registry alone;
    # the protected-state test also models the generated shelf as a temp store.
    monkeypatch.setattr(config, "AUTO_MODULES", root / "modules" / "_auto")


def _result(results, store: str) -> dict:
    return next(result for result in results if result["store"] == store)


def _store(manifest: dict, store: str) -> dict:
    return next(row for row in manifest["stores"] if row["relative_path"] == store)


def _write_burn(path: Path, contents: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return path


def test_two_unchanged_snapshots_are_byte_identical(isolated_outputs, monkeypatch):
    root = isolated_outputs
    _use_isolated_module_shelf(monkeypatch, root)
    config.DECISIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    config.DECISIONS_LOG.write_text('{"decision_id":"fixture"}\n', encoding="utf-8")
    config.AUDIT.mkdir(parents=True, exist_ok=True)
    (config.AUDIT / "event.jsonl").write_text('{"event":"fixture"}\n', encoding="utf-8")

    output, first = protected_state.write_snapshot()
    first_bytes = output.read_bytes()
    output_again, second = protected_state.write_snapshot()

    assert output == output_again
    assert first_bytes == output_again.read_bytes()
    assert first == second


def test_every_enumerated_store_has_one_valid_classification(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    manifest = protected_state.snapshot_manifest()
    rows = manifest["stores"]
    paths = [row["relative_path"] for row in rows]

    assert paths == sorted(paths)
    assert len(paths) == len(set(paths))
    assert all(row["classification"] in protected_state.CLASSIFICATIONS for row in rows)
    assert sum(protected_state.classification_summary(manifest).values()) == len(rows)


def test_config_path_classification_completeness_tripwire(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    assert protected_state.unclassified_config_path_attrs() == []

    monkeypatch.setattr(
        config,
        "W0_NEW_PROTECTED_STORE",
        isolated_outputs / "new.jsonl",
        raising=False,
    )
    assert protected_state.unclassified_config_path_attrs() == ["W0_NEW_PROTECTED_STORE"]
    with pytest.raises(protected_state.ProtectedStateError, match="W0_NEW_PROTECTED_STORE"):
        protected_state.snapshot_manifest()


def test_test_writable_paths_are_under_a_temporary_root(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    production_decisions = REPO_ROOT / "decisions.jsonl"

    assert config.ROOT == isolated_outputs
    assert config.DECISIONS_LOG == isolated_outputs / "decisions.jsonl"
    assert config.DECISIONS_LOG != production_decisions
    assert config.DECISIONS_LOG.resolve().is_relative_to(isolated_outputs.resolve())


def test_production_append_tripwire_detects_a_simulated_change_without_writing():
    production_path = REPO_ROOT / "decisions.jsonl"
    before_bytes = production_path.read_bytes() if production_path.exists() else b""
    before_hash = hashlib.sha256(before_bytes).hexdigest()
    before = {"decisions.jsonl": (len(before_bytes), before_hash)}
    # Model the post-append snapshot only; deliberately do not write production_path.
    after = {"decisions.jsonl": (len(before_bytes) + 1, "synthetic-post-append-hash")}

    diff = conftest.diff_snapshots(before, after)

    assert any(line.startswith("CHANGED: decisions.jsonl") for line in diff)
    assert (production_path.read_bytes() if production_path.exists() else b"") == before_bytes


def test_compare_to_baseline_detects_changed_scientific_hash(isolated_outputs, monkeypatch, tmp_path):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    config.DECISIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    config.DECISIONS_LOG.write_text("before\n", encoding="utf-8")
    baseline = protected_state.snapshot_manifest()
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline, sort_keys=True) + "\n", encoding="utf-8")

    with config.DECISIONS_LOG.open("a", encoding="utf-8") as handle:
        handle.write("append\n")

    result = _result(protected_state.compare_to_baseline(baseline_path), "decisions.jsonl")
    assert result["invariant"] == protected_state.InvariantType.BYTE_INVARIANT.value
    assert result["status"] == "VIOLATION"


def test_legacy_baseline_does_not_fabricate_append_history(
    isolated_outputs, monkeypatch, tmp_path
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    config.RUNS_LOG.write_text('{"run":1}\n', encoding="utf-8")
    baseline = protected_state.snapshot_manifest()
    baseline["schema_version"] = 1
    for row in baseline["stores"]:
        row.pop("invariant", None)
        row.pop("entries", None)
    baseline_path = tmp_path / "legacy.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")

    unchanged = _result(protected_state.compare_to_baseline(baseline_path), "runs.jsonl")
    assert unchanged["status"] == "ok"

    with config.RUNS_LOG.open("a", encoding="utf-8") as handle:
        handle.write('{"run":2}\n')
    changed = _result(protected_state.compare_to_baseline(baseline_path), "runs.jsonl")
    assert changed["status"] == "UNVERIFIABLE"
    with pytest.raises(protected_state.ProtectedStateError, match="runs.jsonl"):
        protected_state.assert_scientific_unchanged(baseline_path)


def test_verify_cli_fails_on_unverifiable_legacy_interval(
    isolated_outputs, monkeypatch, tmp_path, capsys
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    config.RUNS_LOG.write_text('{"run":1}\n', encoding="utf-8")
    baseline = protected_state.snapshot_manifest()
    baseline["schema_version"] = 1
    for row in baseline["stores"]:
        row.pop("invariant", None)
        row.pop("entries", None)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with config.RUNS_LOG.open("a", encoding="utf-8") as handle:
        handle.write('{"run":2}\n')

    assert protected_state.main(["verify", "--baseline", str(path)]) == 1
    assert "UNVERIFIABLE: runs.jsonl" in capsys.readouterr().out


def test_verify_cli_allows_missing_baseline_on_fresh_clone(
    isolated_outputs, monkeypatch, capsys
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)

    assert protected_state.main(["verify"]) == 0
    output = capsys.readouterr().out
    assert "nothing to verify on a fresh clone" in output
    assert "[Errno" not in output
    assert "No such file" not in output
    assert str(isolated_outputs) not in output


def test_verify_cli_rejects_missing_baseline_when_protected_store_has_content(
    isolated_outputs, monkeypatch, capsys
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    config.DECISIONS_LOG.write_text('{"decision_id":"fixture"}\n', encoding="utf-8")
    baseline = isolated_outputs / "missing-baseline.json"

    assert protected_state.main(["verify", "--baseline", str(baseline)]) == 1
    output = capsys.readouterr().out
    assert "baseline manifest missing-baseline.json is missing but protected stores exist" in output
    assert "establish a baseline with `python -m penrose.protected_state snapshot`" in output
    assert "[Errno" not in output
    assert "No such file" not in output
    assert str(isolated_outputs) not in output


def test_missing_store_is_fail_soft(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    manifest = protected_state.snapshot_manifest()
    row = next(row for row in manifest["stores"] if row["relative_path"] == "decisions.jsonl")

    assert row["exists"] is False
    assert row["kind"] == "file"
    assert row["byte_length"] == 0
    assert row["sha256"] is None


def test_compare_ignores_changed_derived_projection(isolated_outputs, monkeypatch, tmp_path):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    baseline = protected_state.snapshot_manifest()
    current = copy.deepcopy(baseline)
    row = next(row for row in current["stores"] if row["relative_path"] == "reports/traces.jsonl")
    row["sha256"] = "synthetic-derived-change"

    result = _result(protected_state.compare_manifests(baseline, current), "reports/traces.jsonl")
    assert result["invariant"] == protected_state.InvariantType.DERIVED.value
    assert result["status"] == "ok"


def test_byte_invariant_changed_byte_is_a_violation(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    path = config.DECISIONS_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"before\n")
    baseline = protected_state.snapshot_manifest()
    path.write_bytes(b"after\n")
    result = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "decisions.jsonl",
    )
    assert result["status"] == "VIOLATION"


def test_append_only_chain_allows_append_but_not_rewrite_or_truncation(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    path = config.RUNS_LOG
    path.write_text('{"run":1}\n', encoding="utf-8")
    baseline = protected_state.snapshot_manifest()

    path.write_text('{"run":1}\n{"run":2}\n', encoding="utf-8")
    appended = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "runs.jsonl",
    )
    assert appended["invariant"] == protected_state.InvariantType.APPEND_ONLY_CHAIN.value
    assert appended["status"] == "ok"

    path.write_text('{"run":"rewritten"}\n{"run":2}\n', encoding="utf-8")
    rewritten = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "runs.jsonl",
    )
    assert rewritten["status"] == "VIOLATION"

    path.write_text("", encoding="utf-8")
    truncated = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "runs.jsonl",
    )
    assert truncated["status"] == "VIOLATION"


@pytest.mark.parametrize(
    ("config_attr", "store"),
    [("DREAM_RUNS", "dream_runs.jsonl"), ("SYNTHESIS_RUNS", "synthesis_runs.jsonl")],
)
def test_lifecycle_journal_prefix_rewrite_or_truncation_remains_a_violation(
    isolated_outputs, monkeypatch, config_attr, store,
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    path = getattr(config, config_attr)
    prefix = b'{"run_id":"first"}\n'
    path.write_bytes(prefix)
    baseline = protected_state.snapshot_manifest()

    path.write_bytes(prefix + b'{"run_id":"second"}\n')
    appended = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()), store)
    assert appended["status"] == "ok"

    path.write_bytes(b'{"run_id":"rewritten"}\n')
    rewritten = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()), store)
    assert rewritten["status"] == "VIOLATION"

    path.write_bytes(b"")
    truncated = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()), store)
    assert truncated["status"] == "VIOLATION"


def test_append_only_audit_rejects_deleted_preexisting_file(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    audit = config.AUDIT
    audit.mkdir(parents=True, exist_ok=True)
    event = audit / "run-1.jsonl"
    event.write_text('{"event":1}\n', encoding="utf-8")
    baseline = protected_state.snapshot_manifest()
    event.unlink()
    result = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "reports/audit/",
    )
    assert result["invariant"] == protected_state.InvariantType.APPEND_ONLY_CHAIN.value
    assert result["status"] == "VIOLATION"


def test_cas_superset_allows_addition_but_rejects_removal_or_alteration(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    archive = config.ARCHIVES
    archive.mkdir(parents=True, exist_ok=True)
    first = b"immutable source\n"
    first_path = archive / hashlib.sha256(first).hexdigest()
    first_path.write_bytes(first)
    baseline = protected_state.snapshot_manifest()

    second = b"new immutable source\n"
    (archive / hashlib.sha256(second).hexdigest()).write_bytes(second)
    added = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "archives/",
    )
    assert added["invariant"] == protected_state.InvariantType.CAS_SUPERSET.value
    assert added["status"] == "ok"

    first_path.unlink()
    removed = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "archives/",
    )
    assert removed["status"] == "VIOLATION"

    first_path.write_bytes(b"altered\n")
    altered = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "archives/",
    )
    assert altered["status"] == "VIOLATION"


def test_semantic_burn_store_tracks_only_approved_locks_without_leaking_contents(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    from penrose.pipeline import p7_backtest as p7

    legacy_claim = p7._legacy_claim_holdout_lock("legacy-claim").name
    expected = {
        ".holdout/locks/claim-a.lock": b"holdout-secret-payload",
        ".holdout_burned": b"legacy-global-secret-payload",
        legacy_claim: b"legacy-claim-secret-payload",
        "archives/syntheses/run-a/confirmation_locks/claim-b.lock": b"confirmation-secret-payload",
    }
    for relative, contents in expected.items():
        _write_burn(isolated_outputs / relative, contents)

    _write_burn(isolated_outputs / "decisions.jsonl.lock", b"advisory-root-lock")
    _write_burn(isolated_outputs / "archives" / "unrelated.lock", b"advisory-archive-lock")
    _write_burn(
        isolated_outputs / ".holdout_burned.advisory.lock",
        b"broad-pattern-advisory-lock",
    )
    _write_burn(
        isolated_outputs
        / "archives"
        / "syntheses"
        / "run-a"
        / "confirmation_locks"
        / "nested"
        / "ignored.lock",
        b"nested-lock",
    )

    manifest = protected_state.snapshot_manifest()
    semantic = _store(manifest, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    entries = {entry["relative_path"]: entry for entry in semantic["entries"]}

    assert semantic["invariant"] == protected_state.InvariantType.CAS_SUPERSET.value
    assert set(entries) == set(expected)
    for relative, contents in expected.items():
        assert entries[relative]["byte_length"] == len(contents)
        assert entries[relative]["sha256"] == hashlib.sha256(contents).hexdigest()
    serialized = json.dumps(manifest)
    assert not any(contents.decode("ascii") in serialized for contents in expected.values())
    assert "advisory-root-lock" not in serialized
    assert "advisory-archive-lock" not in serialized
    assert "broad-pattern-advisory-lock" not in serialized
    assert "nested-lock" not in serialized


def test_legacy_semantic_burn_matcher_is_exactly_the_runtime_filename_contract(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    from penrose.pipeline import p7_backtest as p7

    exact = p7._legacy_claim_holdout_lock("  claim/with unsafe characters  ")
    truncated_at_punctuation = p7._legacy_claim_holdout_lock("a" * 79 + ".tail")
    _write_burn(isolated_outputs / ".holdout_burned", b"global")
    _write_burn(exact, b"per-claim")
    _write_burn(truncated_at_punctuation, b"truncated-slug")
    advisory = {
        ".holdout_burned.backup.lock": b"backup",
        ".holdout_burned.claim.deadbeef.lock": b"short-digest",
        ".holdout_burned._claim.0123456789abcdef.lock": b"unsafe-leading-char",
        ".holdout_burned.claim_.0123456789abcdef.lock": b"unsafe-trailing-char",
        ".holdout_burned.claim.0123456789ABCDEF.lock": b"uppercase-digest",
        ".holdout_burned.claim.0123456789abcdef.lock.tmp": b"suffix",
    }
    for name, contents in advisory.items():
        _write_burn(isolated_outputs / name, contents)

    manifest = protected_state.snapshot_manifest()
    semantic = _store(manifest, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert [entry["relative_path"] for entry in semantic["entries"]] == sorted([
        ".holdout_burned",
        exact.name,
        truncated_at_punctuation.name,
    ])
    serialized = json.dumps(manifest)
    assert not any(contents.decode("ascii") in serialized for contents in advisory.values())


def test_advisory_lock_sidecars_remain_excluded_from_protected_stores(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    config.DECISIONS_LOG.write_text("decision\n", encoding="utf-8")
    config.ARCHIVES.mkdir(parents=True, exist_ok=True)
    (config.ARCHIVES / "source").write_text("source\n", encoding="utf-8")
    baseline = protected_state.snapshot_manifest()

    (config.DECISIONS_LOG.parent / f"{config.DECISIONS_LOG.name}.lock").write_text(
        "advisory\n", encoding="utf-8"
    )
    (config.ARCHIVES / "source.lock").write_text("advisory\n", encoding="utf-8")
    current = protected_state.snapshot_manifest()

    assert _store(baseline, "decisions.jsonl") == _store(current, "decisions.jsonl")
    assert _store(baseline, "archives/") == _store(current, "archives/")
    assert _store(baseline, protected_state.SEMANTIC_BURN_STORE_RELATIVE) == _store(
        current, protected_state.SEMANTIC_BURN_STORE_RELATIVE
    )


def test_semantic_burn_additions_are_valid_for_empty_and_pre_store_baselines(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    empty_baseline = protected_state.snapshot_manifest()
    legacy_baseline = copy.deepcopy(empty_baseline)
    legacy_baseline["stores"] = [
        row for row in legacy_baseline["stores"]
        if row["relative_path"] != protected_state.SEMANTIC_BURN_STORE_RELATIVE
    ]
    _write_burn(isolated_outputs / ".holdout" / "locks" / "new.lock", b"burned")
    current = protected_state.snapshot_manifest()

    assert _result(
        protected_state.compare_manifests(empty_baseline, current),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )["status"] == "ok"
    assert _result(
        protected_state.compare_manifests(legacy_baseline, current),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )["status"] == "ok"


def test_semantic_burn_alteration_and_deletion_violate_a_fresh_baseline(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    holdout = _write_burn(
        isolated_outputs / ".holdout" / "locks" / "claim-a.lock", b"holdout-burn"
    )
    synthesis = _write_burn(
        isolated_outputs
        / "archives"
        / "syntheses"
        / "run-a"
        / "confirmation_locks"
        / "claim-b.lock",
        b"confirmation-burn",
    )
    baseline = protected_state.snapshot_manifest()

    holdout.write_bytes(b"rewritten-burn")
    altered = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert altered["status"] == "VIOLATION"
    assert "altered in place" in altered["detail"]

    holdout.write_bytes(b"holdout-burn")
    synthesis.unlink()
    deleted = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert deleted["status"] == "VIOLATION"
    assert "removed" in deleted["detail"]


def test_semantic_burn_store_honors_runtime_root_override(
    isolated_outputs, monkeypatch, tmp_path
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    _write_burn(isolated_outputs / ".holdout" / "locks" / "configured.lock", b"configured")
    override = tmp_path / "runtime-root"
    _write_burn(override / ".holdout" / "locks" / "override.lock", b"override")

    manifest = protected_state.snapshot_manifest(root=override)
    semantic = _store(manifest, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert [entry["relative_path"] for entry in semantic["entries"]] == [
        ".holdout/locks/override.lock"
    ]
    assert semantic["entries"][0]["sha256"] == hashlib.sha256(b"override").hexdigest()


def test_unreadable_semantic_burn_types_are_recorded_and_rejected(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    baseline = protected_state.snapshot_manifest()
    lock = isolated_outputs / ".holdout" / "locks" / "linked.lock"
    target = _write_burn(isolated_outputs / "outside.txt", b"must-not-be-read")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.symlink_to(target)

    current = protected_state.snapshot_manifest()
    semantic = _store(current, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert semantic["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:symlink",
    }]
    result = _result(
        protected_state.compare_manifests(baseline, current),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert result["status"] == "VIOLATION"
    assert "unavailable" in result["detail"]
    assert "must-not-be-read" not in json.dumps(current)


def test_semantic_burn_traversal_limit_is_deterministic_and_fail_closed(
    isolated_outputs, monkeypatch, tmp_path
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    override = tmp_path / "bounded-root"
    baseline = protected_state.snapshot_manifest(root=override)
    lock_dir = override / ".holdout" / "locks"
    _write_burn(lock_dir / "a.lock", b"a")
    _write_burn(lock_dir / "b.lock", b"b")
    monkeypatch.setattr(protected_state, "MAX_SEMANTIC_BURN_DIRECTORY_ENTRIES", 1)

    first = protected_state.snapshot_manifest(root=override)
    second = protected_state.snapshot_manifest(root=override)
    row = _store(first, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert row == _store(second, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert row["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:directory-entry-limit",
    }]
    assert _result(
        protected_state.compare_manifests(baseline, first),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )["status"] == "VIOLATION"


def test_semantic_burn_global_visit_budget_spans_all_traversed_directories(
    isolated_outputs, monkeypatch, tmp_path
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    override = tmp_path / "budget-root"
    _write_burn(override / ".holdout" / "locks" / "a.lock", b"a")
    _write_burn(
        override / "archives" / "syntheses" / "run-a" / "confirmation_locks" / "b.lock",
        b"b",
    )
    monkeypatch.setattr(protected_state, "MAX_SEMANTIC_BURN_VISITS", 8)

    row = _store(
        protected_state.snapshot_manifest(root=override),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert row["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:visit-limit",
    }]


def test_semantic_burn_same_inode_mutation_during_read_fails_closed(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    lock = _write_burn(
        isolated_outputs / ".holdout" / "locks" / "racing.lock",
        b"original-burn-record",
    )
    real_read = protected_state.os.read
    mutated = False

    def mutate_after_read(descriptor, size):
        nonlocal mutated
        chunk = real_read(descriptor, size)
        if chunk and not mutated:
            mutated = True
            # Same inode and same byte length: only descriptor/name metadata
            # revalidation can reject this planted in-place rewrite.
            lock.write_bytes(b"modified-burn-record")
        return chunk

    monkeypatch.setattr(protected_state.os, "read", mutate_after_read)
    row = _store(
        protected_state.snapshot_manifest(),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert mutated is True
    assert row["entries"][0]["relative_path"] == "."
    assert row["entries"][0]["sha256"] == "unavailable:file-changed-during-read"


def test_semantic_burn_inode_replacement_during_read_fails_closed(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    lock = _write_burn(
        isolated_outputs / ".holdout" / "locks" / "replaced.lock",
        b"original-burn-record",
    )
    real_read = protected_state.os.read
    replaced = False

    def replace_file_after_read(descriptor, size):
        nonlocal replaced
        chunk = real_read(descriptor, size)
        if chunk and not replaced:
            replaced = True
            replacement = lock.with_name("replacement.tmp")
            replacement.write_bytes(b"original-burn-record")
            replacement.replace(lock)
        return chunk

    monkeypatch.setattr(protected_state.os, "read", replace_file_after_read)
    row = _store(
        protected_state.snapshot_manifest(),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert replaced is True
    assert row["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:file-changed-during-read",
    }]


def test_semantic_burn_file_is_revalidated_after_the_full_scan(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    first = _write_burn(
        isolated_outputs / ".holdout" / "locks" / "a.lock",
        b"first-burn-record",
    )
    _write_burn(
        isolated_outputs / ".holdout" / "locks" / "z.lock",
        b"second-burn-record",
    )
    real_read = protected_state.os.read
    nonempty_reads = 0

    def mutate_first_while_second_is_read(descriptor, size):
        nonlocal nonempty_reads
        chunk = real_read(descriptor, size)
        if chunk:
            nonempty_reads += 1
            if nonempty_reads == 2:
                # a.lock already passed its immediate read check. The final,
                # descriptor-relative file revalidation must still catch this.
                first.write_bytes(b"other-burn-record")
        return chunk

    monkeypatch.setattr(protected_state.os, "read", mutate_first_while_second_is_read)
    row = _store(
        protected_state.snapshot_manifest(),
        protected_state.SEMANTIC_BURN_STORE_RELATIVE,
    )
    assert nonempty_reads == 2
    assert row["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:file-changed-after-read",
    }]


def test_semantic_burn_ancestor_replacement_is_detected_without_hashing_replacement(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    holdout = isolated_outputs / ".holdout"
    lock = _write_burn(holdout / "locks" / "racing.lock", b"original-burn-record")
    real_read = protected_state.os.read
    replaced = False
    replacement_secret = b"replacement-must-not-be-hashed"

    def replace_ancestor_after_read(descriptor, size):
        nonlocal replaced
        chunk = real_read(descriptor, size)
        if chunk and not replaced:
            replaced = True
            holdout.rename(isolated_outputs / ".holdout-observed")
            _write_burn(
                isolated_outputs / ".holdout" / "locks" / lock.name,
                replacement_secret,
            )
        return chunk

    monkeypatch.setattr(protected_state.os, "read", replace_ancestor_after_read)
    manifest = protected_state.snapshot_manifest()
    row = _store(manifest, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert replaced is True
    assert row["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:directory-changed-during-scan",
    }]
    assert replacement_secret.decode("ascii") not in json.dumps(manifest)


def test_semantic_burn_symlinked_ancestor_never_reads_outside_runtime_root(
    isolated_outputs, monkeypatch, tmp_path
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    override = tmp_path / "runtime-root"
    outside = tmp_path / "outside"
    outside_secret = b"outside-root-secret"
    _write_burn(outside / "locks" / "outside.lock", outside_secret)
    override.mkdir()
    (override / ".holdout").symlink_to(outside, target_is_directory=True)

    manifest = protected_state.snapshot_manifest(root=override)
    row = _store(manifest, protected_state.SEMANTIC_BURN_STORE_RELATIVE)
    assert row["entries"] == [{
        "relative_path": ".",
        "byte_length": 0,
        "sha256": "unavailable:symlink",
    }]
    assert outside_secret.decode("ascii") not in json.dumps(manifest)


def test_changed_generated_specs_are_visible_but_non_blocking(isolated_outputs, monkeypatch):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    specs = isolated_outputs / "modules" / "_specs"
    specs.mkdir(parents=True, exist_ok=True)
    spec = specs / "claim.json"
    spec.write_text('{"version":1}\n', encoding="utf-8")
    baseline = protected_state.snapshot_manifest()
    spec.write_text('{"version":2}\n', encoding="utf-8")
    result = _result(
        protected_state.compare_manifests(baseline, protected_state.snapshot_manifest()),
        "modules/_specs/",
    )
    assert result["invariant"] == protected_state.InvariantType.DERIVED.value
    assert result["status"] == "ok"


def test_manifest_write_is_outside_audit_and_does_not_change_audit_hash(
    isolated_outputs, monkeypatch
):
    _use_isolated_module_shelf(monkeypatch, isolated_outputs)
    audit = config.AUDIT
    audit.mkdir(parents=True, exist_ok=True)
    (audit / "run-1.jsonl").write_text('{"event":1}\n', encoding="utf-8")
    before = next(
        row["sha256"]
        for row in protected_state.snapshot_manifest()["stores"]
        if row["relative_path"] == "reports/audit/"
    )
    output, _ = protected_state.write_snapshot()
    after = next(
        row["sha256"]
        for row in protected_state.snapshot_manifest()["stores"]
        if row["relative_path"] == "reports/audit/"
    )
    assert output == isolated_outputs / protected_state.DEFAULT_SNAPSHOT_RELATIVE
    assert not output.is_relative_to(audit)
    assert before == after
