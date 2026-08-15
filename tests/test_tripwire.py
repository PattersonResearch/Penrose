"""B2: unit tests for the repo-state tripwire's snapshot/compare logic (conftest.snapshot_tree /
conftest.diff_snapshots), exercised against a throwaway tmp tree -- never the real repo.

The live, whole-session behavior (pytest_sessionstart/pytest_sessionfinish forcing a nonzero exit
when the REAL repo changes) was proven manually once: a throwaway line was appended to the real
`reports/concepts.jsonl` outside any fixture, `pytest` was re-run in a subprocess, and the session
failed loudly with the tripwire banner naming that exact path; the line was then reverted and a
clean run confirmed. That one-off proof isn't kept as a permanent test because it would require
mutating the real repo mid-suite (fragile / order-dependent); this file's tmp-tree tests cover the
same snapshot/diff logic deterministically and safely.
"""
from __future__ import annotations

from pathlib import Path

import conftest


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_snapshot_is_stable_for_an_unchanged_tree(tmp_path):
    _write(tmp_path / "decisions.jsonl", "a\nb\n")
    _write(tmp_path / "reports" / "concepts.jsonl", "c\n")
    before = conftest.snapshot_tree(tmp_path)
    after = conftest.snapshot_tree(tmp_path)
    assert before == after
    assert conftest.diff_snapshots(before, after) == []


def test_diff_detects_a_planted_mutation_to_a_tracked_file(tmp_path):
    _write(tmp_path / "decisions.jsonl", "a\nb\n")
    before = conftest.snapshot_tree(tmp_path)
    _write(tmp_path / "decisions.jsonl", "a\nb\nc\n")  # planted mutation
    after = conftest.snapshot_tree(tmp_path)
    diff = conftest.diff_snapshots(before, after)
    assert any("CHANGED: decisions.jsonl" in line for line in diff)


def test_diff_detects_a_planted_new_file_under_a_recursive_target(tmp_path):
    _write(tmp_path / "reports" / "concepts.jsonl", "c\n")
    before = conftest.snapshot_tree(tmp_path)
    _write(tmp_path / "reports" / "concepts.jsonl.new", "leaked test residue\n")
    after = conftest.snapshot_tree(tmp_path)
    diff = conftest.diff_snapshots(before, after)
    assert any("CREATED: reports/concepts.jsonl.new" in line for line in diff)


def test_diff_detects_a_planted_deletion(tmp_path):
    _write(tmp_path / "principles.jsonl", "p\n")
    before = conftest.snapshot_tree(tmp_path)
    (tmp_path / "principles.jsonl").unlink()
    after = conftest.snapshot_tree(tmp_path)
    diff = conftest.diff_snapshots(before, after)
    assert any("DELETED: principles.jsonl" in line for line in diff)


def test_diff_detects_a_planted_mutation_under_dot_brainstore(tmp_path):
    _write(tmp_path / ".brainstore" / "atoms.db", "binary-ish\x00data")
    before = conftest.snapshot_tree(tmp_path)
    _write(tmp_path / ".brainstore" / "atoms.db", "binary-ish\x00data-mutated")
    after = conftest.snapshot_tree(tmp_path)
    diff = conftest.diff_snapshots(before, after)
    assert any("CHANGED: .brainstore/atoms.db" in line for line in diff)


def test_diff_detects_a_planted_mutation_under_dashboard_json_glob(tmp_path):
    _write(tmp_path / "dashboard" / "corpus.json", "{}")
    _write(tmp_path / "dashboard" / "index.html", "<html></html>")  # not json -- must be ignored
    before = conftest.snapshot_tree(tmp_path)
    _write(tmp_path / "dashboard" / "corpus.json", '{"changed": true}')
    _write(tmp_path / "dashboard" / "index.html", "<html>mutated</html>")
    after = conftest.snapshot_tree(tmp_path)
    diff = conftest.diff_snapshots(before, after)
    assert any("CHANGED: dashboard/corpus.json" in line for line in diff)
    assert not any("index.html" in line for line in diff)


def test_untouched_files_outside_the_tracked_set_are_never_flagged(tmp_path):
    _write(tmp_path / "decisions.jsonl", "a\n")
    before = conftest.snapshot_tree(tmp_path)
    _write(tmp_path / "some_scratch_file.txt", "irrelevant\n")  # outside TRIPWIRE_TARGETS
    after = conftest.snapshot_tree(tmp_path)
    assert conftest.diff_snapshots(before, after) == []
