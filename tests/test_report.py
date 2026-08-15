import json

from penrose import config
from penrose.brain import Claim, Decision
from penrose.report import _reconciliation_lines, write_report


def _reconciliation_sidecar(outcome="passed"):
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
        "outcome": outcome,
        "retry_p7_access": {"honesty_subset": outcome == "passed"},
    }
    if outcome != "passed":
        sidecar["refusal_reason"] = "child still read equity_spy_high"
    return sidecar


def test_report_notes_inert_deflation_when_dsr_equals_psr_despite_partitions(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    claim = Claim("c1", "single claim with regime partitions", "", "", "", "unit", "span", "")
    decision = Decision(
        decision_id="d1",
        claim_id="c1",
        verdict="watch",
        kill_reason=None,
        rationale="unit test",
        metrics={"psr": 0.941234, "dsr": 0.941234, "n_trials": 4, "sr_var": 0.0},
    )

    path = write_report("unit-report", "Unit Report", [claim], [decision], {}, None)

    text = path.read_text()
    assert "**Deflation note:** scored by PSR" in text


def test_report_renders_reconciliation_honesty_first_and_omits_absent_or_malformed():
    passed = _reconciliation_lines({
        "P7_spec_reconciliation": _reconciliation_sidecar(),
    })
    failed = _reconciliation_lines({
        "P7_spec_reconciliation": _reconciliation_sidecar(
            "retry_access_failed"
        ),
    })

    assert _reconciliation_lines({}) == []
    assert _reconciliation_lines({
        "P7_spec_reconciliation": {"outcome": "passed"},
    }) == []
    assert "This claim's module read an undeclared OHLC/volume sibling" in "\n".join(
        passed
    )
    assert "`passed`" in "\n".join(passed)
    assert "d" * 64 in "\n".join(passed)
    assert "2" * 64 in "\n".join(passed)
    assert "Refusal reason" not in "\n".join(passed)
    assert "child still read equity_spy_high" in "\n".join(failed)


def test_report_scopes_provenance_and_uses_generic_footer(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "ANALYSIS_INDEX", tmp_path / "analysis_index.jsonl")
    claim = Claim("equity-c1", "SPY signal predicts returns", "equity", "US equities", "daily",
                  "equity-run", "SPY signal predicts returns", "")
    decision = Decision("equity-c1-d1", "equity-c1", "kill", "no_oos_edge", "unit test")
    provenance = {
        "equity_spy": {"provenance": "stooq", "from": "2020-01-01", "to": "2024-01-01", "n": 1000},
        "btc_price": {"provenance": "binance-live", "from": "2020-01-01", "to": "2024-01-01", "n": 1000},
        "Mkt-RF": {"provenance": "ken-french", "from": "2020-01-01", "to": "2024-01-01", "n": 1000},
    }
    config.ANALYSIS_INDEX.write_text(json.dumps({
        "claim_id": "equity-c1", "source_id": "equity-run",
        "data_provenance": {"datasets": ["equity_spy"], "bundle": provenance},
    }) + "\n")

    path = write_report("equity-run", "Equity run", [claim], [decision], provenance, None)
    text = path.read_text()
    assert "| equity_spy | stooq |" in text
    assert "btc_price" not in text
    assert "Mkt-RF" not in text
    assert "BTC-only run yields" not in text
    assert "principle extraction needs" not in text


def test_report_without_accessed_provenance_stays_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "ANALYSIS_INDEX", tmp_path / "missing-analysis-index.jsonl")
    claim = Claim("unscoped-c1", "claim without provenance", "", "", "daily",
                  "unscoped-run", "", "")
    decision = Decision("unscoped-c1-d1", "unscoped-c1", "kill", "unfalsifiable", "unit test")
    catalog = {
        "btc_price": {"provenance": "binance", "from": "2020-01-01", "to": "2024-01-01", "n": 1000},
        "eth_price": {"provenance": "binance", "from": "2020-01-01", "to": "2024-01-01", "n": 1000},
    }

    path = write_report("unscoped-run", "Unscoped run", [claim], [decision], catalog, None)
    text = path.read_text()

    assert "**provenance unavailable**" in text
    assert "btc_price" not in text
    assert "eth_price" not in text


def test_report_generation_time_is_injectable_for_golden_characterization(tmp_path, monkeypatch):
    from penrose import report

    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "ANALYSIS_INDEX", tmp_path / "missing.jsonl")
    monkeypatch.setattr(report, "_now", lambda: "2026-07-12T00:00:00+00:00")
    claim = Claim("c1", "claim", "", "", "daily", "source", "", "")
    decision = Decision("d1", "c1", "kill", "unfalsifiable", "unit")

    path = report.write_report("source", "Source", [claim], [decision], {}, None)

    assert "_Generated 2026-07-12T00:00:00+00:00 ·" in path.read_text()


def test_report_humanizes_claim_summary_and_metric_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "ANALYSIS_INDEX", tmp_path / "missing.jsonl")
    claim = Claim(
        "momentum-c1",
        "Momentum persists after earnings announcements across liquid equities.",
        "equity",
        "US equities",
        "daily",
        "humanized-report",
        "Momentum persists after earnings announcements",
        "OOS Sharpe above 1",
    )
    decision = Decision(
        "momentum-d1",
        "momentum-c1",
        "kill",
        "in_sample_only",
        "The out-of-sample folds reverse sign.",
        metrics={
            "psr": 0.12,
            "dsr": 0.08,
            "oos_sharpe": -0.61,
            "edge_t": -1.4,
            "three_fold": [-1.029, -0.86, -0.591],
            "capacity_usd": 250000,
            "n_trades": 42,
            "fidelity_provenance": "source-complete",
            "tail": {
                "skew": -0.4,
                "cvar_5": -0.08,
                "tail_ratio": 0.7,
                "worst_vs_typical": 4.2,
            },
            "resolution": {
                "current_mde_ic": 0.08,
                "current_oos_bars": 42,
                "needed_oos_bars": 120,
                "more_oos_bars_needed": 78,
                "needed_breadth_n": 80,
            },
            "cost_sensitivity": {
                "breakeven_cost_frac": 0.0012,
                "configured_cost_frac": 0.0004,
                "margin": 3.0,
            },
            "cpcv": {
                "ran": True,
                "median_oos_sharpe": -0.5,
                "prob_oos_loss": 0.8,
                "haircut": 0.6,
                "combos_used": 10,
                "combos_total": 12,
                "pbo": 0.75,
            },
        },
    )

    text = write_report(
        "humanized-report", "Humanized report", [claim], [decision], {}, None,
    ).read_text()

    assert "1 claim adjudicated · 1 killed" in text
    assert "| Claim | Statistical verdict | Execution evidence | What happened |" in text
    assert "| Kill | `modeled` |" in text
    assert "- **Statistical verdict:** `kill`" in text
    assert "- **Execution evidence:** `modeled`" in text
    assert "### Claim 1 of 1 — Kill: Momentum persists after earnings announcements across" in text
    assert ("**Why:** The effect exists in the training window but does not hold "
            "out-of-sample. `(in_sample_only)`") in text
    assert "**Out-of-sample performance**" in text
    assert "| [-1.029, -0.86, -0.591] |" in text
    assert "**Tail risk**" in text
    assert "| CVaR-5 | -0.08 |" in text
    assert "**What would change this verdict**" in text
    assert "| total OOS trades needed | 120 |" in text
    assert "**Costs**" in text
    assert "| breakeven bps | 12 |" in text
    assert "**Cross-validation (CPCV)**" in text
    assert "| PBO | 0.75 |" in text
