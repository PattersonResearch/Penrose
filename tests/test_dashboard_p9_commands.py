"""The Action Required copy-command buttons must hand the human a CLI command and
NEVER become a browser write path. These guard the read-only firewall for the P9 gate:
the dashboard shows the command; only the human's terminal commits."""
from __future__ import annotations

import re
from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")


def test_proposal_modal_offers_copy_command_not_a_write_endpoint():
    # The command block exists and is wired into the proposal modal.
    assert "function p9CommandBlock(row)" in INDEX
    assert "kind==='proposal'" in INDEX and "p9CommandBlock(row)" in INDEX
    # It generates the real CLI command with a STABLE id and a required approver.
    assert "penrose.pipeline.p9_review approve --id " in INDEX
    assert "penrose.pipeline.p9_review reject --id " in INDEX
    assert "--approver" in INDEX


def test_copy_buttons_only_touch_the_clipboard_no_server_write():
    # copyCmd may only reach the clipboard — never fetch/XHR/POST to the server.
    m = re.search(r"window\.copyCmd\s*=.*?\n\};", INDEX, flags=re.S)
    assert m, "copyCmd not found"
    body = m.group(0)
    assert "clipboard" in body or "execCommand" in body
    for forbidden in ("fetch(", "XMLHttpRequest", "POST", "/approve", "/reject"):
        assert forbidden not in body, f"copyCmd must not {forbidden!r}"


def test_row_id_is_shell_quoted_against_injection():
    # _shQuote single-quotes the value and escapes embedded quotes, so a hostile
    # proposal_id cannot break out of the argument in the copied command.
    m = re.search(r"function _shQuote\(s\)\{[^\n]*\}", INDEX)
    assert m, "_shQuote not found"
    assert r"""replace(/'/g, "'\\''")""" in m.group(0)


def test_invariant_is_stated_at_the_point_of_action():
    # The reframed invariant (the model can't commit; the human does) is stated in the
    # proposal command block itself — not a dismissable banner. Full rationale lives in
    # docs/OPERATING.md.
    assert "run it, not Pennie" in INDEX
    assert "Pennie can read this queue but cannot run these commands" in INDEX
