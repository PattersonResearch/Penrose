"""The overview 'Inbox — awaiting kickoff' list: read-only, and it must hide items
that have already been adjudicated so it never nags you to re-run finished work."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _setup(tmp_path, monkeypatch):
    from dashboard import live_server

    (tmp_path / "inbox").mkdir()
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))
    monkeypatch.setattr(live_server, "REPORTS_DIR", str(tmp_path / "reports"))
    return live_server


def test_pending_excludes_adjudicated_and_keeps_fresh_papers(tmp_path, monkeypatch):
    live_server = _setup(tmp_path, monkeypatch)
    inbox = tmp_path / "inbox"
    (inbox / "fresh_paper.pdf").write_bytes(b"%PDF-x" * 10)
    (inbox / "already_run_note.md").write_text("done", encoding="utf-8")   # has a run
    (inbox / "already_reported.md").write_text("done", encoding="utf-8")   # has a report
    (inbox / ".hidden").write_text("x", encoding="utf-8")                  # skipped
    (inbox / "subdir").mkdir()                                             # not a file
    (tmp_path / "runs.jsonl").write_text(
        json.dumps({"source_id": "already_run_note"}) + "\n", encoding="utf-8")
    (tmp_path / "reports" / "already_reported.md").write_text("r", encoding="utf-8")

    names = {row["name"] for row in live_server._read_inbox_pending()}
    assert "fresh_paper.pdf" in names
    assert "already_run_note.md" not in names
    assert "already_reported.md" not in names
    assert ".hidden" not in names
    assert "subdir" not in names


def test_rows_are_basenames_only_and_newest_first(tmp_path, monkeypatch):
    live_server = _setup(tmp_path, monkeypatch)
    inbox = tmp_path / "inbox"
    old = inbox / "old.pdf"; old.write_bytes(b"x")
    new = inbox / "new.pdf"; new.write_bytes(b"x")
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))

    rows = live_server._read_inbox_pending()
    assert [r["name"] for r in rows] == ["new.pdf", "old.pdf"]  # newest first
    for r in rows:
        assert "/" not in r["name"] and "\\" not in r["name"]   # basenames only
        assert r["kind"] == "paper" and isinstance(r["size_bytes"], int)
        assert "mtime" not in r                                  # not leaked to the client


def test_missing_inbox_is_empty_not_an_error(tmp_path, monkeypatch):
    from dashboard import live_server
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))  # no inbox/ dir
    monkeypatch.setattr(live_server, "REPORTS_DIR", str(tmp_path / "reports"))
    assert live_server._read_inbox_pending() == []


def test_inbox_preview_path_resolves_only_inside_inbox(tmp_path, monkeypatch):
    from dashboard import live_server
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "paper.md").write_text("hello", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))

    # A legitimate basename resolves.
    assert live_server._inbox_file_path("paper.md") == os.path.realpath(tmp_path / "inbox" / "paper.md")
    # Traversal, absolute paths, dotfiles, and missing files do NOT.
    assert live_server._inbox_file_path("../secret.txt") is None
    assert live_server._inbox_file_path("../../etc/passwd") is None
    assert live_server._inbox_file_path("/etc/passwd") is None
    assert live_server._inbox_file_path(".hidden") is None
    assert live_server._inbox_file_path("nope.md") is None
    assert live_server._inbox_file_path("") is None
