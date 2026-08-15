"""Focused truthfulness guards for the shared dashboard evidence capsule."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "dashboard" / "index.html"


def _capsule_javascript(html: str) -> str:
    start = html.index("function _evidenceOwn(")
    end = html.index("/* ============================ end shared evidence capsule", start)
    esc_line = next(line for line in html.splitlines() if line.startswith("const esc ="))
    quote_line = next(line for line in html.splitlines() if line.startswith("function _shQuote("))
    return esc_line + "\n" + quote_line + "\n" + html[start:end]


def test_evidence_capsule_renderer_states_fallback_and_escaping():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required for the dashboard renderer string test")

    html = INDEX.read_text(encoding="utf-8")
    script = (
        "const DATA={calibration:{controls:[{status:'pass'}],"
        "generated_at:'2026-07-15'}};\n"
        + _capsule_javascript(html)
        + "\nconst recorded={decision_id:'decision-1',metrics:{n_oos:42,n_trials:7,"
          "n_trades:999,oos_sharpe:0.4,holdout:{refused:true,reason:'<script>no</script>'},"
          "bootstrap:{n_boot:2000},permutation:{p:0.04},walk_forward:null,capacity_usd:1200}};"
        + "\nconst recordedDetail=evidenceCapsuleDetail(recorded,'decision');"
        + "\nconst recordedCompact=evidenceCapsule(recorded,'decision',false);"
        # AE-1 guard: a runnable reproduce command is emitted ONLY for an authoritative 64-hex
        # receipt_id, never keyed on a decision_id (penrose reproduce takes a receipt_id).
        + "\nconst receipted={decision_id:'decision-2',receipt_id:'" + ("a" * 64) + "',"
          "metrics:{n_oos:10,oos_sharpe:0.2}};"
        + "\nconst receiptedDetail=evidenceCapsuleDetail(receipted,'decision');"
        # AE-2 guard: a holdout recorded but not scored (too small) is INCONCLUSIVE, not consulted.
        + "\nconst toosmall={decision_id:'decision-3',metrics:{n_oos:5,oos_sharpe:0.1,"
          "holdout:{refused:false,note:'holdout too small',nbars:8}}};"
        + "\nconst toosmallDetail=evidenceCapsuleDetail(toosmall,'decision');"
        + "\nDATA.calibration={};"
        + "\nconst gaps={metrics:{n_trades:999}};"
        + "\nconst gapsDetail=evidenceCapsuleDetail(gaps,'decision');"
        + "\nconst gapsCompact=evidenceCapsule(gaps,'decision',false);"
        + "\nconst reportDetail=evidenceCapsuleDetail({data_provenance:{datasets:['returns'],"
          "periods:[{dataset:'<script>prices</script>',start:'2020-01-01',end:'2026-07-10'},"
          "{dataset:'returns',start:'2021-01-01',end:'2026-07-09'}]}},'report');"
        + "\nprocess.stdout.write(JSON.stringify({recordedDetail,recordedCompact,gapsDetail,"
          "gapsCompact,reportDetail,receiptedDetail,toosmallDetail}));"
    )
    rendered = json.loads(subprocess.run(
        [node, "-e", script], check=True, capture_output=True, text=True,
    ).stdout)

    assert 'data-field="n_oos" data-state="recorded"' in rendered["recordedDetail"]
    assert 'data-field="n_trials" data-state="recorded"' in rendered["recordedDetail"]
    assert 'data-field="data-through" data-state="not_applicable"' in rendered["recordedDetail"]
    assert "N 42 OOS · effective tests 7" in rendered["recordedCompact"]
    assert "holdout refused" in rendered["recordedCompact"]
    assert "calib OK (global)" in rendered["recordedCompact"]
    # AE-1: a backtest-reached decision with NO recorded receipt_id must not emit a reproduce
    # command (penrose reproduce takes a receipt_id, not a decision_id) — it states the gap instead.
    assert "penrose reproduce" not in rendered["recordedDetail"]
    assert "receipt id not recorded" in rendered["recordedDetail"]
    # AE-1: with an authoritative 64-hex receipt_id, the runnable command IS emitted, keyed on it.
    assert ("penrose reproduce '" + "a" * 64 + "'") in rendered["receiptedDetail"]
    assert "decision-2" not in rendered["receiptedDetail"]
    # AE-2: a too-small (recorded-but-unscored) holdout reads as inconclusive, never "consulted".
    assert "holdout inconclusive" in rendered["toosmallDetail"]
    assert "holdout consulted" not in rendered["toosmallDetail"]
    assert "holdout too small" in rendered["toosmallDetail"]
    assert "<script>" not in rendered["recordedDetail"]
    assert "&lt;script&gt;no&lt;/script&gt;" in rendered["recordedDetail"]

    assert 'data-field="n_oos" data-state="not_recorded"' in rendered["gapsDetail"]
    assert 'data-field="n_trials" data-state="not_recorded"' in rendered["gapsDetail"]
    assert "999" not in rendered["gapsDetail"]  # n_trades is never an evidence substitute
    assert "EVIDENCE · metadata not recorded" in rendered["gapsCompact"]

    assert 'data-field="holdout" data-state="not_applicable"' in rendered["reportDetail"]
    assert 'data-field="data-through" data-state="recorded"' in rendered["reportDetail"]
    assert "data through 2026-07-09" in rendered["reportDetail"]
    assert "&lt;script&gt;prices&lt;/script&gt;" in rendered["reportDetail"]
    assert "<script>" not in rendered["reportDetail"]


def test_capsule_is_shared_and_wired_to_verdict_archive_and_reports():
    html = INDEX.read_text(encoding="utf-8")
    assert "function evidenceCapsule(record,surface,expanded)" in html
    assert "function evidenceCapsuleDetail(record,surface)" in html
    assert "evidenceCapsule(x,'decision',false)" in html
    assert "evidenceCapsule(x,'decision',true)" in html
    report_list = html[html.index("function renderReportList()") : html.index("function _reportFilterChip")]
    report_modal = html[html.index("window.openReport=(i)=>") : html.index("/* ============================ render: Connections")]
    assert "evidenceCapsule(r,'report',false)" in report_list
    assert "evidenceCapsule(r,'report',true)" in report_modal
    assert '(m.n_trades||0)+" trades"' in html
    assert "n_trades||0)+\" trials\"" not in html


def test_reconciliation_note_and_honesty_block_render_only_for_complete_sidecar():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required for the dashboard renderer string test")

    html = INDEX.read_text(encoding="utf-8")
    sidecar = {
        "retry_id": "a" * 64,
        "ordinal": 1,
        "max": 1,
        "trigger": "undeclared_ohlcv_sibling_read",
        "frozen_claim_sha256": "b" * 64,
        "catalog_snapshot_sha256": "c" * 64,
        "parent": {
            "spec_sha256": "d" * 64,
            "module_sha256": "e" * 64,
        },
        "evidence": {"undeclared_series": ["equity_spy_high"]},
        "evidence_sha256": "f" * 64,
        "feedback": {"sha256": "1" * 64},
        "child": {
            "spec_sha256": "2" * 64,
            "module_sha256": "3" * 64,
        },
        "outcome": "passed",
        "retry_p7_access": {"honesty_subset": True},
    }
    script = (
        "const DATA={calibration:{}};\n"
        + _capsule_javascript(html)
        + "\nconst common={metrics:{n_oos:12}};"
        + "\nconst retried={metrics:{n_oos:12,P7_spec_reconciliation:"
        + json.dumps(sidecar)
        + "}};"
        + "\nconst malformed={metrics:{n_oos:12,P7_spec_reconciliation:{outcome:'passed'}}};"
        + "\nprocess.stdout.write(JSON.stringify({"
          "common:evidenceCapsule(common,'decision',false),"
          "retried:evidenceCapsule(retried,'decision',false),"
          "block:specReconciliationBlock(retried),"
          "commonBlock:specReconciliationBlock(common),"
          "malformed:evidenceCapsule(malformed,'decision',false),"
          "malformedBlock:specReconciliationBlock(malformed)}));"
    )
    rendered = json.loads(subprocess.run(
        [node, "-e", script], check=True, capture_output=True, text=True,
    ).stdout)

    note = "retried once after an undeclared OHLCV sibling read"
    assert note in rendered["retried"]
    assert note not in rendered["common"]
    assert note not in rendered["malformed"]
    assert rendered["commonBlock"] == rendered["malformedBlock"] == ""
    assert "This claim's module read an undeclared OHLC/volume sibling" in rendered["block"]
    assert "P7 spec reconciliation" in rendered["block"]
    assert "passed" in rendered["block"]
    assert "d" * 64 in rendered["block"]
    assert "2" * 64 in rendered["block"]


def test_archive_projection_keeps_existing_capsule_evidence():
    from dashboard import live_server

    row = {
        "decision_id": "decision-1",
        "verdict": "kill",
        "metrics": {
            "n_oos": 42,
            "n_trials": 7,
            "oos_sharpe": 0.4,
            "bootstrap": {"n_boot": 2000},
            "permutation": {"p": 0.04},
            "walk_forward": None,
            "capacity_ci": {"capacity_lo": 1000},
            "P7_spec_reconciliation": {
                "retry_id": "a" * 64,
                "ordinal": 1,
                "max": 1,
                "trigger": "undeclared_ohlcv_sibling_read",
                "outcome": "passed",
            },
        },
    }
    compact = live_server._compact_decision(row, current=True, row_no=1)

    assert compact["metrics"]["n_oos"] == 42
    assert compact["metrics"]["n_trials"] == 7
    assert compact["metrics"]["bootstrap"] == {"n_boot": 2000}
    assert compact["metrics"]["permutation"] == {"p": 0.04}
    assert "walk_forward" in compact["metrics"]
    assert compact["metrics"]["capacity_ci"] == {"capacity_lo": 1000}
    assert compact["metrics"]["P7_spec_reconciliation"]["outcome"] == "passed"
    assert compact["has_reconstruction_receipt"] is True
