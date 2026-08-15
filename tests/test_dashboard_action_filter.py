"""Action Required type-filter + search, and the overview tiles that deep-link into
a preset filter. The modal must index the FILTERED arrays it renders, not the raw
queue, or clicking a card in a filtered view opens the wrong item."""
from __future__ import annotations

from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "dashboard" / "index.html").read_text(encoding="utf-8")


def test_action_tab_has_type_chips_and_search():
    assert "renderActionList(" in INDEX
    for chip in ("_actionChip('all'", "_actionChip('proposal'", "_actionChip('data'"):
        assert chip in INDEX
    assert "window.setActionFilter=" in INDEX
    assert 'id="action-search"' in INDEX and "onActionSearch(this.value)" in INDEX


def test_modal_items_track_the_filtered_arrays():
    # ACTION_MODAL_ITEMS (used by openAction(kind,index)) must be set from the same
    # filtered/searched lists that get rendered — set inside renderActionList.
    body = INDEX[INDEX.index("function renderActionList()"):INDEX.index("function _actionChip")]
    assert "ACTION_MODAL_ITEMS={proposal:props,data:datas}" in body
    assert "_actionMatch(r,'proposal')" in body and "_actionMatch(r,'data')" in body


def test_overview_tiles_deep_link_into_the_matching_filter():
    # items-need-you -> all, blocked-on-data -> data, pending-proposals -> proposal
    assert "_statusTile(dataReqCount,'claims blocked on data','var(--cyan)','data')" in INDEX
    assert "_statusTile(pendingReview,'pending proposals','var(--blue)','proposal')" in INDEX
    assert "goAction('${filter}')" in INDEX
    # goAction navigates to the tab after setting the filter.
    g = INDEX[INDEX.index("window.goAction="):INDEX.index("window.goAction=") + 220]
    assert "location.hash='action-required'" in g


def test_cards_show_the_real_failure_reason_not_generic_copy():
    # Action cards render the record's actual rationale/error (CSS-clamped), not the
    # generic actionWhy() text — so each card shows why THAT item failed.
    assert "function actionRealReason(row)" in INDEX
    assert "esc(actionRealReason(row))" in INDEX
    assert "-webkit-line-clamp:3" in INDEX


def test_analysis_reports_are_clickable_searchable_no_banner():
    # Reports open a detail modal, are searchable, and the "Backtested outcomes"
    # banner is gone.
    assert "window.openReport=" in INDEX
    assert 'id="report-search"' in INDEX and "onReportSearch(this.value)" in INDEX
    assert 'onclick="openReport(' in INDEX
    assert "Backtested outcomes" not in INDEX
