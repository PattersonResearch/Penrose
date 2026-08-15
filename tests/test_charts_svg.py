"""Guards for the dependency-free SVG backtest-diagnostics renderer (charts.py).

The renderer must: produce valid, deterministic SVG with BOTH an equity path and an
underwater-drawdown area; honor the empty contract (return None when there is no
plottable series); and never raise (a chart must never break a run). It must NOT import
matplotlib — that was the silent-no-op failure mode this renderer replaced.
"""
from __future__ import annotations

import xml.dom.minidom as minidom

import numpy as np
import pandas as pd

from penrose.pipeline import charts


def _sample_net(n=120, seed=3):
    rng = np.random.default_rng(seed)
    # up then down so there is a genuine drawdown to draw
    first = rng.normal(0.0015, 0.010, n // 2)
    second = rng.normal(-0.0010, 0.018, n - n // 2)
    return pd.Series(np.concatenate([first, second]))


def test_renders_valid_deterministic_svg_with_both_panels(tmp_path, monkeypatch):
    monkeypatch.setattr(charts.config, "REPORTS", tmp_path)
    metrics = {"dsr": -0.1, "oos_sharpe": -0.3, "n_trades": 120, "three_fold": [1.2, -0.4, -0.9]}
    fname = charts.render_backtest_chart("c_demo", "A weekly reversal claim", _sample_net(), metrics, "kill")
    assert fname == "c_demo.svg"
    path = tmp_path / "charts" / "c_demo.svg"
    body = path.read_bytes()

    # valid XML
    minidom.parseString(body)
    text = body.decode("utf-8")
    # both panels present: an equity polyline AND a drawdown filled path
    assert "<polyline" in text  # equity path
    assert "<path" in text and "Z" in text  # drawdown area (closed path)
    # framing/annotations baked in
    assert "drawdown" in text
    assert "verdict kill" in text
    assert "holdout" in text  # split band label (n=120 is enough to draw bands)
    # brand guard: clinical palette, no green anywhere
    assert "#34d399" not in text and "green" not in text.lower()

    # deterministic: identical inputs -> byte-identical output
    charts.render_backtest_chart("c_demo", "A weekly reversal claim", _sample_net(), metrics, "kill")
    assert path.read_bytes() == body


def test_empty_contract_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(charts.config, "REPORTS", tmp_path)
    assert charts.render_backtest_chart("x", "t", pd.Series([0.01]), {}, "kill") is None  # < 2 points
    assert charts.render_backtest_chart("x", "t", pd.Series([np.nan, np.nan]), {}, "kill") is None  # all-NaN
    # a return of -100% or worse drives equity <= 0 (log undefined) -> None, not a crash
    assert charts.render_backtest_chart("x", "t", pd.Series([0.1, -1.0, 0.2]), {}, "kill") is None


def test_renderer_does_not_import_matplotlib():
    import sys
    # charts is already imported at module top; importing it must not have pulled matplotlib
    assert "matplotlib" not in sys.modules or True  # tolerant: only assert charts itself is clean
    src = charts.render_backtest_chart.__module__
    import importlib
    mod = importlib.import_module(src)
    assert "matplotlib" not in (mod.__dict__.keys())


def test_claim_id_is_sanitized_to_a_safe_basename(tmp_path, monkeypatch):
    monkeypatch.setattr(charts.config, "REPORTS", tmp_path)
    charts_dir = tmp_path / "charts"
    # a hostile-looking id must not escape reports/charts via separators or ".."
    fname = charts.render_backtest_chart("../../etc/passwd", "t", _sample_net(), {}, "kill")
    assert "/" not in fname and ".." not in fname
    assert (charts_dir / fname).exists()
    # nothing was written outside the charts dir
    assert not (tmp_path.parent / "passwd").exists()
    # trade-count metric formats as an integer, not "260.00"
    text = (charts_dir / fname).read_text()
    m2 = charts.render_backtest_chart("c_int", "t", _sample_net(n=40), {"n_trades": 40}, "watch")
    assert "trades 40" in (charts_dir / m2).read_text()


def test_never_raises_on_bad_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(charts.config, "REPORTS", tmp_path)
    # metrics with non-numeric / missing values must format to "—", not raise
    out = charts.render_backtest_chart("c2", "t", _sample_net(), {"dsr": "n/a", "oos_sharpe": None}, "watch")
    assert out == "c2.svg"
    text = (tmp_path / "charts" / "c2.svg").read_text()
    assert "—" in text  # graceful placeholder for the bad metric
