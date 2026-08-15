"""Shared pytest fixtures: output-path isolation + a repo-state tripwire.

Before this file there was no shared
conftest.py: isolation was copy-pasted per test file (see the `_isolate_run_outputs`-style
helpers this migrates) and none of them redirected `config.CONCEPTS`. The result: every local
pytest run appended real rows to the tracked `reports/concepts.jsonl` corpus (309 of 336 rows at
the time this was diagnosed were unit-test residue from two claim ids, zero backed by
`decisions.jsonl`). This file is the one place every mutable output path is redirected, plus a
session-scoped tripwire that fails the WHOLE session loudly if the real repo's tracked/runtime
state changes anyway -- belt and suspenders.
"""
from __future__ import annotations

import os

# HERMETIC ENV: tests must never inherit the operator's local .env (that env-isolation loose end is
# why the fidelity/settings default-model tests failed on a machine whose .env pins deepseek/glm).
# Set BEFORE any `penrose` import so config._load_dotenv() skips the file; subprocess tests copy
# os.environ so they inherit the flag too. A test that genuinely needs a value sets it explicitly.
os.environ.setdefault("PENROSE_SKIP_DOTENV", "1")

import hashlib
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from penrose import config  # noqa: E402
from penrose.pipeline import p7_backtest  # noqa: E402


# These modules exercise OS-process and advisory-lock behavior. The default suite is serial. The
# opt-in xdist target uses loadgroup and keeps this set on one worker so process scheduling cannot
# make independent lock-protocol tests contend with one another.
XDIST_FILE_LOCK_MODULES = {
    "test_append_jsonl_process_safe.py",
    "test_concepts_storage_migration.py",
    "test_confirmation_integrity.py",
    "test_generation_archive.py",
    "test_generation_manifest_migration.py",
    "test_lifecycle_journals.py",
    "test_operational_storage_migration.py",
    "test_p7_storage_migration.py",
    "test_quarantine_concepts.py",
    "test_storage.py",
}


def pytest_collection_modifyitems(items) -> None:
    for item in items:
        if Path(str(item.fspath)).name in XDIST_FILE_LOCK_MODULES:
            item.add_marker(pytest.mark.xdist_group("file_locking"))

# --------------------------------------------------------------------------------------------- #
# B1 -- shared isolation fixture
# --------------------------------------------------------------------------------------------- #

# Every module-level `Path` attribute of `penrose.config` that is a MUTABLE OUTPUT (something a
# run can write to) and must therefore be redirected under tmp_path for every isolated test.
# Enumerated from config.py lines ~38-72. Kept as an explicit list (rather than "everything") so
# the coverage-guard test below can flag a new config path shipped with no fixture coverage.
REDIRECT_ATTRS = [
    "BRAIN_HOME", "BRAINSTORE_DB", "ARCHIVES", "DREAM_ARCHIVES", "CANDIDATE_POOL",
    "INBOX", "REPORTS", "AUDIT",
    "RECEIPTS", "REPRODUCTION_INPUTS", "DATA_CACHE", "DATA_DIR", "HOLDOUT_DIR", "DECISIONS_LOG", "PRINCIPLES_LOG",
    "PRINCIPLES_PROPOSED", "PROPOSALS_LOG", "REVIEW_QUEUE", "DATA_REQUESTS", "PROCESSED_PAPERS",
    "DREAM_RUNS", "RUNS_LOG", "CORPUS_EPOCH_MANIFEST", "FAILED_PAPERS", "PROGRESS_JSON", "ANALYSIS_INDEX", "TRACES", "FIDELITY_REJECTIONS", "CONSTRAINT_LEDGER", "CONCEPTS",
    "CORPUS_GRAPH", "CORPUS_JSON", "SOURCE_TITLE_OVERLAY", "CONNECTIONS_SNAPSHOTS",
    "GROUNDING_EXPOSURE_EVENTS", "GROUNDING_TELEMETRY", "SYNTHESIS_ARCHIVES",
    "ADAPTIVE_HOLDOUT_LEDGERS", "ADAPTIVE_HOLDOUT_SECRETS",
    "SYNTHESIS_RUNS", "LIVE_JSON",
]

# Static/read-only config.py path attributes that legitimately resolve inside config.ROOT but are
# deliberately NOT redirected by the shared fixture. Each needs a one-line reason. The
# coverage-guard test fails if a new in-ROOT Path attribute shows up in neither list.
ALLOWLISTED_STATIC_ATTRS = {
    "ROOT": "the root reference itself (redirected separately below), not a named output path",
    "MODULES": "reviewed/curated strategy modules -- a read registry whose committed contents "
               "ship in the clone; a test that exercises module registration/spec-writing "
               "layers its own MODULES monkeypatch on top of this fixture (as several already do)",
    "AUTO_MODULES": "machine-generated module shelf under MODULES/_auto; same read-registry "
                    "posture as MODULES and gitignored -- never cross-routed, never learned from",
    "LLM_CACHE_DIR": "tests legitimately read the committed LLM response cache; redirecting it "
                    "would break cache-hit tests for no corpus-contamination benefit",
    "PMA_VENV_PY": "external analysis venv python reference (defaults to a nonexistent path "
                  "under ROOT); penrose never writes to it",
}


def _redirect_targets(base: Path) -> dict:
    return {
        "BRAIN_HOME": base / ".brain",
        "BRAINSTORE_DB": base / ".brainstore" / "atoms.db",
        "ARCHIVES": base / "archives",
        "DREAM_ARCHIVES": base / "archives" / "dreams",
        "CANDIDATE_POOL": base / "archives" / "candidate_pool",
        "INBOX": base / "inbox",
        "REPORTS": base / "reports",
        "AUDIT": base / "reports" / "audit",
        "RECEIPTS": base / "reports" / "receipts",
        "REPRODUCTION_INPUTS": base / ".reproduction_inputs",
        "DATA_CACHE": base / ".data_cache",
        "DATA_DIR": base / "data",
        "HOLDOUT_DIR": base / ".holdout",
        "DECISIONS_LOG": base / "decisions.jsonl",
        "PRINCIPLES_LOG": base / "principles.jsonl",
        "PRINCIPLES_PROPOSED": base / "reports" / "principles_proposed.jsonl",
        "PROPOSALS_LOG": base / "reports" / "principles_proposed.jsonl",  # alias -- set BOTH
        "REVIEW_QUEUE": base / "review_queue.jsonl",
        "DATA_REQUESTS": base / "data_requests.jsonl",
        "PROCESSED_PAPERS": base / "processed_papers.json",
        "DREAM_RUNS": base / "dream_runs.jsonl",
        "RUNS_LOG": base / "runs.jsonl",
        "CORPUS_EPOCH_MANIFEST": base / "corpus_epoch.json",
        "FAILED_PAPERS": base / "failed_papers.jsonl",
        "PROGRESS_JSON": base / "dashboard" / "progress.json",
        "ANALYSIS_INDEX": base / "reports" / "analysis_index.jsonl",
        "TRACES": base / "reports" / "traces.jsonl",
        "FIDELITY_REJECTIONS": base / "reports" / "fidelity_rejections.jsonl",
        "CONSTRAINT_LEDGER": base / "reports" / "constraint_ledger.jsonl",
        "CONCEPTS": base / "reports" / "concepts.jsonl",
        "CORPUS_GRAPH": base / "reports" / "corpus_graph.jsonl",
        "CORPUS_JSON": base / "dashboard" / "corpus.json",
        "SOURCE_TITLE_OVERLAY": base / "dashboard" / "source_titles.json",
        "CONNECTIONS_SNAPSHOTS": base / "dashboard" / "connections_snapshots",
        "GROUNDING_EXPOSURE_EVENTS": base / "archives" / "grounding_exposures",
        "GROUNDING_TELEMETRY": base / "dashboard" / "grounding_telemetry.json",
        "SYNTHESIS_ARCHIVES": base / "archives" / "syntheses",
        "ADAPTIVE_HOLDOUT_LEDGERS": base / "archives" / "syntheses" / "adaptive_holdout",
        "ADAPTIVE_HOLDOUT_SECRETS": base / ".adaptive_holdout_secrets",
        "SYNTHESIS_RUNS": base / "synthesis_runs.jsonl",
        "LIVE_JSON": base / "dashboard" / "live.json",
    }


def apply_isolated_outputs(monkeypatch, tmp_path: Path) -> Path:
    """Redirect every mutable penrose output path under tmp_path, in one place.

    Redirects, in order:
      1. `config.ROOT` itself. Several call sites compute a mutable path inline as
         `config.ROOT / "literal.jsonl"` (e.g. `runs.jsonl`, `failed_papers.jsonl` in
         pipeline/run.py) rather than through a named config.py attribute -- redirecting ROOT is
         the only way to catch those too. It does NOT cascade to the named attributes below
         (each was computed once from the ORIGINAL ROOT at config.py import time), so every one
         of them still needs its own explicit redirect.
      2. Every attribute in REDIRECT_ATTRS, to the matching entry in `_redirect_targets`.
      3. `p7_backtest.LEDGER` -- the backtest trial ledger. It is a mutable ROOT-relative file
         but NOT a config.py attribute (frozen at p7_backtest import time from `config.ROOT`), so
         it needs the same kind of explicit redirect as #1 would have given it if it lived there.

    Plain function (not the fixture itself) so non-fixture helpers in migrated test files can call
    it directly with their own tmp_path/monkeypatch. Returns the tmp_path root.
    """
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for attr, target in _redirect_targets(tmp_path).items():
        monkeypatch.setattr(config, attr, target)
    monkeypatch.setattr(p7_backtest, "LEDGER", tmp_path / "backtest_ledger.tsv")
    return tmp_path


@pytest.fixture
def isolated_outputs(tmp_path, monkeypatch):
    """Fixture wrapper around `apply_isolated_outputs` -- request this directly in a test that
    doesn't need its own tmp_path-taking helper."""
    return apply_isolated_outputs(monkeypatch, tmp_path)


@pytest.fixture(autouse=True)
def _autouse_output_isolation(tmp_path, monkeypatch):
    """Default-on safety net, applied to every test whether or not it asks for it.

    Redirects the same named REDIRECT_ATTRS + p7_backtest.LEDGER as `isolated_outputs`, under the
    test's own tmp_path -- but deliberately does NOT redirect `config.ROOT`. A few tests read real
    ROOT-relative committed fixture content (e.g. test_reference_loader.py's
    `examples/reference_loader/`) or manage `config.ROOT` themselves (e.g. test_pipeline.py's
    `test_holdout_is_single_use`); redirecting ROOT unconditionally would break those. Everything
    that is an actual mutable OUTPUT still gets isolated automatically, closing the exact gap this
    work order was written for: a test that never thinks about isolation can no longer silently
    write into the real reports/audit, dashboard/*.json, `.brainstore/`, decisions.jsonl,
    concepts.jsonl, etc.

    A test that explicitly calls `isolated_outputs` / `apply_isolated_outputs` gets the identical
    tmp_path (pytest caches the `tmp_path` fixture per test item) plus the ROOT redirect that
    implies; the two compose without conflict, they simply re-set the same attributes.
    """
    for attr, target in _redirect_targets(tmp_path).items():
        monkeypatch.setattr(config, attr, target)
    monkeypatch.setattr(p7_backtest, "LEDGER", tmp_path / "backtest_ledger.tsv")


# --------------------------------------------------------------------------------------------- #
# B2 -- repo-state tripwire
# --------------------------------------------------------------------------------------------- #

# Real-repo paths (relative to ROOT) that must be BIT-IDENTICAL before and after the whole pytest
# session. Anything that legitimately mutates during a normal `pytest` invocation would need an
# exclusion here with a one-line reason -- none found; every one of these is expected to be
# touched only by `isolated_outputs`-redirected code, never by the real path, during tests.
TRIPWIRE_TARGETS = [
    ("reports/", True),
    ("decisions.jsonl", False),
    ("principles.jsonl", False),
    ("backtest_ledger.tsv", False),
    ("review_queue.jsonl", False),
    ("data_requests.jsonl", False),
    ("dream_runs.jsonl", False),
    ("runs.jsonl", False),
    ("corpus_epoch.json", False),
    ("failed_papers.jsonl", False),
    ("synthesis_runs.jsonl", False),
    ("processed_papers.json", False),
    (".brainstore/", True),
    (".holdout/", True),
]
# dashboard/*.json -- non-recursive glob, handled separately (dashboard/ holds non-json static
# assets too, e.g. index.html, which are source-controlled and not part of this tripwire).


def _iter_tripwire_files(root: Path):
    for rel, recursive in TRIPWIRE_TARGETS:
        p = root / rel
        if recursive:
            if p.is_dir():
                yield from (f for f in sorted(p.rglob("*")) if f.is_file())
        elif p.is_file():
            yield p
    dash = root / "dashboard"
    if dash.is_dir():
        yield from sorted(dash.glob("*.json"))


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_tree(root: Path) -> dict:
    """(path, size, sha256) for every tripwire-tracked file under `root`. Pure + side-effect-free
    (besides reading); safe to call on a real repo or a throwaway tmp tree alike."""
    root = Path(root)
    out = {}
    for f in _iter_tripwire_files(root):
        rel = str(f.relative_to(root))
        try:
            out[rel] = (f.stat().st_size, _hash_file(f))
        except OSError as e:  # file vanished/unreadable mid-snapshot -- record loudly, don't crash
            out[rel] = (-1, f"unreadable:{type(e).__name__}")
    return out


def diff_snapshots(before: dict, after: dict) -> list[str]:
    """Return one human-readable line per changed/created/deleted path. Empty == identical."""
    lines = []
    for rel in sorted(set(before) | set(after)):
        b, a = before.get(rel), after.get(rel)
        if b == a:
            continue
        if b is None:
            lines.append(f"CREATED: {rel}")
        elif a is None:
            lines.append(f"DELETED: {rel}")
        else:
            lines.append(f"CHANGED: {rel} (size {b[0]} -> {a[0]})")
    return lines


_SESSION_SNAPSHOT: dict | None = None


def pytest_sessionstart(session) -> None:  # noqa: ARG001
    global _SESSION_SNAPSHOT
    _SESSION_SNAPSHOT = snapshot_tree(ROOT)


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ARG001
    if _SESSION_SNAPSHOT is None:
        return
    after = snapshot_tree(ROOT)
    diff = diff_snapshots(_SESSION_SNAPSHOT, after)
    if not diff:
        return
    session.exitstatus = 1
    banner = "=" * 78
    lines = [
        banner,
        "REPO-STATE TRIPWIRE FAILED: the real repository's tracked/runtime state changed during "
        "this pytest session. A test wrote outside its isolation (missing `isolated_outputs` or "
        "an equivalent redirect). Every changed path:",
        *(f"  - {line}" for line in diff),
        "This is a hard failure (session exit status forced to 1) -- find the offending test and "
        "give it isolated_outputs (or a matching bespoke monkeypatch) rather than silencing this.",
        banner,
    ]
    report = "\n".join(lines)
    print(report, file=sys.stderr)
    print(report)
