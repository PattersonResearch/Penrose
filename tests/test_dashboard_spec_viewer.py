"""The proposal modal renders the implementation spec inline (syntax-coloured YAML)
with open-in-editor affordances, instead of just a raw-YAML link. The highlighter
must escape before colouring so a hostile spec can't inject markup."""
from __future__ import annotations

import re
from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")


def test_modal_loads_spec_inline_with_highlighting_and_raw_link():
    assert 'id="spec-view"' in INDEX and "highlightYaml(" in INDEX
    # fetches the spec from the read-only module-spec endpoint stashed in data-src
    assert 'data-src="' in INDEX
    # a plain raw-YAML link is the only spec action
    assert 'class="spec-raw"' in INDEX


def test_highlighter_escapes_before_colouring():
    # highlightYaml must esc() each line before wrapping tokens — never build spans
    # from raw file text.
    body = INDEX[INDEX.index("function highlightYaml"):INDEX.index("function _absSpecPath")]
    assert "esc(raw)" in body
    # It operates on the escaped `line`, not the raw input, when emitting spans.
    assert "line.match(" in body and "raw)" in body


def test_spec_source_comes_from_the_readonly_endpoint_only():
    # The only thing fetched is the module-spec href already validated server-side;
    # no user-typed path is turned into a fetch URL.
    assert re.search(r"const specPath=row\.spec_path, specLink=row\.spec_href", INDEX)


def test_modal_surfaces_structured_auto_impl_telemetry():
    # The proposal modal renders the auto-implementation telemetry (model / reasoning
    # effort / attempts / note) as a key-value table so failing models are aggregatable.
    assert "function autoImplBlock(row)" in INDEX
    assert "(row.metrics||{}).auto_impl" in INDEX
    assert "Auto-implementation model" in INDEX
    assert "Reasoning / thinking effort" in INDEX


def test_modals_link_to_the_raw_record_and_lineage_is_a_table():
    assert "function rawRecordLink(obj)" in INDEX and "raw record ↗" in INDEX
    # Lineage IDs render as a key-value table, not a div list.
    assert "idsTable" in INDEX and 'class="kv-table"' in INDEX
