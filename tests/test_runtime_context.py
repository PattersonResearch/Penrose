"""W6 explicit-runtime-context regression and architectural tests."""
from __future__ import annotations

import ast
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


def _decision(
    path: Path, claim_id: str, verdict: str, *, corpus_epoch_id: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "decision_id": claim_id,
        "claim_id": claim_id,
        "verdict": verdict,
        "statement": claim_id,
        "corpus_epoch_id": corpus_epoch_id,
    }) + "\n")


def test_compatibility_snapshot_copies_config_paths_and_policy(monkeypatch, tmp_path):
    from penrose import config
    from penrose.runtime import RefereePolicy, RuntimeContext, StorePaths

    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "DSR_DECISION", {"min_oos_bars": 31})
    context = RuntimeContext.from_config()

    assert context.paths.decisions_log == tmp_path / "decisions.jsonl"
    assert context.policy.DSR_DECISION["min_oos_bars"] == 31
    assert context.paths is not StorePaths.from_config()
    assert context.policy is not RefereePolicy.from_config()
    with pytest.raises(TypeError):
        context.policy.values["NEW"] = True


def test_holdout_authority_derivation_is_immutable_and_does_not_mutate_environment(
    monkeypatch, tmp_path,
):
    from penrose.runtime import RuntimeContext

    monkeypatch.setenv("PENROSE_HOLDOUT_LOCK", str(tmp_path / "legacy.lock"))
    monkeypatch.setenv("PENROSE_HOLDOUT_MODE", "readonly")
    legacy = RuntimeContext.from_root(tmp_path / "legacy")
    confirmation = legacy.with_holdout(
        mode="normal", lock_path=tmp_path / "confirmation.lock", preserve_lock=False)

    assert legacy.holdout.mode == "readonly"
    assert legacy.holdout.lock_path == tmp_path / "legacy.lock"
    assert confirmation.holdout.mode == "normal"
    assert confirmation.holdout.lock_path == tmp_path / "confirmation.lock"
    assert legacy.holdout.lock_path == tmp_path / "legacy.lock"
    assert __import__("os").environ["PENROSE_HOLDOUT_LOCK"] == str(tmp_path / "legacy.lock")
    assert __import__("os").environ["PENROSE_HOLDOUT_MODE"] == "readonly"


@pytest.mark.parametrize("mode", ["", "write", "read_only", "unknown", 1, None])
def test_holdout_access_rejects_unknown_modes(mode) -> None:
    from penrose.runtime import HoldoutAccess

    with pytest.raises(ValueError, match="normal, readonly"):
        HoldoutAccess(mode=mode)


def test_holdout_access_normalizes_public_construction(tmp_path, monkeypatch) -> None:
    from penrose.runtime import HoldoutAccess

    monkeypatch.chdir(tmp_path)
    access = HoldoutAccess(mode="  READONLY  ", lock_path="relative.lock")
    assert access.mode == "readonly"
    assert access.lock_path == tmp_path / "relative.lock"
    for invalid_path in ("", "bad\x00path", object()):
        with pytest.raises(ValueError, match="lock_path"):
            HoldoutAccess(mode="normal", lock_path=invalid_path)


def test_scientific_run_paths_never_mutate_holdout_environment() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "penrose"
    for relative in (
        "confirmation.py", "dream.py", "synthesize.py", "pipeline/run.py",
        "pipeline/p7_backtest.py",
    ):
        source = (root / relative).read_text()
        assert 'os.environ["PENROSE_HOLDOUT_' not in source
        assert "os.environ['PENROSE_HOLDOUT_" not in source
        assert 'os.environ.pop("PENROSE_HOLDOUT_' not in source
        assert "os.environ.pop('PENROSE_HOLDOUT_" not in source


def test_run_service_graph_routes_spec_persistence_to_context_modules(
    tmp_path, monkeypatch,
) -> None:
    from penrose.pipeline import run as runmod
    from penrose.runtime import RuntimeContext

    context = RuntimeContext.from_root(tmp_path / "selected")
    captured = {}

    def fake_generate(claim, source, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(runmod.spec_gen, "generate_spec", fake_generate)
    services = runmod._build_claim_run_services(context)
    services.reconstruction._deps.generate_spec(None, None)

    assert captured["specs_dir"] == context.paths.modules / "_specs"


def test_run_service_graph_shares_one_frozen_catalog_snapshot(
    tmp_path, monkeypatch,
) -> None:
    from penrose.pipeline import run as runmod
    from penrose.runtime import RuntimeContext

    snapshot = {"hash": "a" * 64, "entries": []}
    calls = []

    def capture_snapshot():
        calls.append("capture")
        return snapshot

    monkeypatch.setattr(runmod.spec_gen, "_catalog_snapshot", capture_snapshot)
    services = runmod._build_claim_run_services(
        RuntimeContext.from_root(tmp_path / "selected")
    )

    reconstruction_snapshot = (
        services.reconstruction._deps.catalog_snapshot()
    )
    backtest_snapshot = services.backtest._deps.catalog_snapshot()

    assert reconstruction_snapshot is snapshot
    assert backtest_snapshot is snapshot
    assert calls == ["capture"]


def test_run_service_graph_wires_the_shipped_default_spec_backend_chain(
    tmp_path, monkeypatch,
) -> None:
    """PENROSE_MODULE_SPEC_GENERATOR unset must still reach the reconstruction
    service with config's shipped default escalation chain (GLM -> Sonnet ->
    Fable), not an empty tuple. An empty chain silently disables the weak-model
    binding-quality rescue in reconstruction.py's escalation loop, which then
    floors every rescuable claim to needs_review after a single attempt."""
    from penrose import config
    from penrose.pipeline import run as runmod
    from penrose.runtime import RuntimeContext

    monkeypatch.delenv("PENROSE_MODULE_SPEC_GENERATOR", raising=False)
    services = runmod._build_claim_run_services(
        RuntimeContext.from_root(tmp_path / "selected")
    )

    spec_backends = services.reconstruction._deps.spec_backends
    assert spec_backends == tuple(config.MODULE_SPEC_GENERATOR_BACKENDS)
    assert len(spec_backends) > 1


def test_two_roots_are_isolated_concurrently(tmp_path):
    from penrose import views
    from penrose.runtime import RuntimeContext

    first = RuntimeContext.from_root(tmp_path / "one")
    second = RuntimeContext.from_root(tmp_path / "two")
    _decision(first.paths.decisions_log, "one-claim", "kill")
    _decision(second.paths.decisions_log, "two-claim", "watch")
    first.module_registry.modules["one-class"] = object()
    second.module_registry.modules["two-class"] = object()

    def read(context):
        return views.verdicts(context=context), set(context.registry.modules)

    with ThreadPoolExecutor(max_workers=2) as pool:
        result_one, result_two = pool.map(read, (first, second))

    assert [row["claim_id"] for row in result_one[0]] == ["one-claim"]
    assert [row["claim_id"] for row in result_two[0]] == ["two-claim"]
    assert result_one[1] == {"one-class"}
    assert result_two[1] == {"two-class"}
    assert not (first.paths.root / "two").exists()
    assert not (second.paths.root / "one").exists()


def test_nested_scope_and_failure_leave_no_global_residue(tmp_path):
    from penrose import config
    from penrose.pipeline import run as runmod
    from penrose.runtime import RuntimeContext

    global_identity = id(runmod.REGISTRY)
    global_contents = dict(runmod.REGISTRY)
    original_root = config.ROOT
    outer = RuntimeContext.from_root(tmp_path / "outer")
    inner = RuntimeContext.from_root(tmp_path / "inner")

    with outer.scope() as current:
        assert current is outer
        with inner as nested:
            assert nested is inner
            with pytest.raises(RuntimeError):
                with nested.scope():
                    raise RuntimeError("expected")
        assert current is outer

    assert id(runmod.REGISTRY) == global_identity
    assert dict(runmod.REGISTRY) == global_contents
    assert config.ROOT == original_root


def test_trusted_class_inspection_is_instance_based(tmp_path):
    from penrose import dream
    from penrose.pipeline import run as runmod
    from penrose.runtime import RuntimeContext

    module_dir = tmp_path / "modules" / "example"
    module_dir.mkdir(parents=True)
    (module_dir / "impl.py").write_text(
        "__strategy_class__ = 'example-class'\n"
        "__description__ = 'example'\n"
        "def run(bundle, claim, cost):\n"
        "    return bundle\n"
    )
    context = RuntimeContext.from_root(tmp_path)
    registry_identity = id(runmod.REGISTRY)
    before = (
        dict(runmod.REGISTRY),
        dict(runmod._REGISTRY_ALIAS_OWNERS),
        dict(runmod._REGISTRY_CANONICAL_OWNERS),
        dict(runmod._REGISTRY_CANONICAL_MODULES),
    )

    assert dream._trusted_classes(context=context) == ["example-class"]
    assert id(runmod.REGISTRY) == registry_identity
    assert (
        dict(runmod.REGISTRY),
        dict(runmod._REGISTRY_ALIAS_OWNERS),
        dict(runmod._REGISTRY_CANONICAL_OWNERS),
        dict(runmod._REGISTRY_CANONICAL_MODULES),
    ) == before


def test_protected_global_state_assignments_are_rejected():
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "scripts" / "corpus_epoch.py").is_file():
        pytest.skip("corpus epoch script is not included in the public distribution")
    root = repo / "src" / "penrose"
    protected = {
        "ROOT", "BRAIN_HOME", "BRAINSTORE_DB", "ARCHIVES", "DREAM_ARCHIVES", "INBOX",
        "REPORTS", "AUDIT", "RECEIPTS", "MODULES", "AUTO_MODULES", "DATA_CACHE",
        "HOLDOUT_DIR", "DECISIONS_LOG", "PRINCIPLES_LOG", "PRINCIPLES_PROPOSED",
        "REVIEW_QUEUE", "DATA_REQUESTS", "PROCESSED_PAPERS", "DREAM_RUNS", "RUNS_LOG",
        "CORPUS_EPOCH_MANIFEST", "FAILED_PAPERS", "PROGRESS_JSON", "ANALYSIS_INDEX",
        "TRACES", "FIDELITY_REJECTIONS", "CONCEPTS", "CORPUS_GRAPH", "CORPUS_JSON",
        "SOURCE_TITLE_OVERLAY", "CONNECTIONS_SNAPSHOTS", "GROUNDING_EXPOSURE_EVENTS",
        "GROUNDING_TELEMETRY", "SYNTHESIS_ARCHIVES",
        "SYNTHESIS_RUNS", "LIVE_JSON",
    }
    violations = []
    paths = list(root.rglob("*.py")) + [
        repo / "scripts" / name
        for name in (
            "corpus_epoch.py",
            "corpus_epoch_rebuild.py",
            "rescore_replay.py",
            "brain_connections.py",
        )
    ]
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if (isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "config"
                        and target.attr in protected):
                    violations.append(f"{path}:{node.lineno}")
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and (
                        (target.value.id in {"rescore_replay", "brain_connections"}
                         and target.attr == "ROOT")
                        or (target.value.id in {"p7_backtest", "P7"}
                            and target.attr == "LEDGER")
                        or (target.value.id == "runmod" and target.attr == "REGISTRY")
                    )
                ):
                    violations.append(f"{path}:{node.lineno}")
                if (
                    path.parent.name == "scripts"
                    and isinstance(target, ast.Name)
                    and target.id == "ROOT"
                ):
                    violations.append(f"{path}:{node.lineno}")
    assert violations == []
