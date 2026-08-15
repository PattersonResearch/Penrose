"""Render dependency-free SVG backtest diagnostics for the Analysis Reports page.

When a claim actually backtests (a module returned a net-return series), we draw its
log-scaled cumulative-return path and underwater drawdown. Best-effort: any failure
returns None and the pipeline carries on — a missing chart never blocks a run.
"""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from .. import config
from .p7_backtest import IS_FRAC, OOS_FRAC


_BG = "#0a0e14"
_PANEL = "#0f1620"
_BORDER = "#1e2a38"
_EQUITY = "#94a3b8"
_RUST = "#a3562b"
_RUST_STROKE = "#8f4524"
_TX = "#c9d4e0"
_MUTED = "#6b7a8d"


def _svg_text(value: object) -> str:
    """Escape dynamic text and discard characters XML 1.0 cannot represent."""
    cleaned = "".join(ch if (
        ch in "\t\n\r"
        or 0x20 <= ord(ch) <= 0xD7FF
        or 0xE000 <= ord(ch) <= 0xFFFD
        or 0x10000 <= ord(ch) <= 0x10FFFF
    ) else "�" for ch in str(value))
    return html.escape(cleaned, quote=True)


def _metric(value: object) -> str:
    try:
        number = float(value)
        return f"{number:.2f}" if math.isfinite(number) else "—"
    except (TypeError, ValueError, OverflowError):
        return "—"


def _count(value: object) -> str:
    """Format an integer-valued metric (e.g. trade count) without decimals."""
    try:
        number = float(value)
        return str(int(round(number))) if math.isfinite(number) else "—"
    except (TypeError, ValueError, OverflowError):
        return "—"


def render_backtest_chart(claim_id: str, title: str, net, metrics: dict,
                          verdict: str) -> str | None:
    """Draw backtest diagnostics and return the SVG filename, or None on failure."""
    try:
        raw = pd.Series(net)
        if len(raw) < 2 or raw.isna().all():
            return None
        returns = pd.to_numeric(raw, errors="coerce").dropna()
        if len(returns) < 2:
            return None

        equity = (1.0 + returns.astype(float)).cumprod()
        values = equity.to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            return None
        drawdown = values / np.maximum.accumulate(values) - 1.0
        n = len(values)

        left, right = 82.0, 698.0
        eq_top, eq_bottom = 78.0, 235.0
        dd_top, dd_bottom = 254.0, 386.0
        plot_width = right - left

        def x_at(index: int) -> float:
            return left + plot_width * index / (n - 1)

        logs = np.log(values)
        log_low = min(float(logs.min()), 0.0)
        log_high = max(float(logs.max()), 0.0)
        if math.isclose(log_low, log_high):
            log_low, log_high = log_low - 0.05, log_high + 0.05
        else:
            pad = (log_high - log_low) * 0.06
            log_low, log_high = log_low - pad, log_high + pad

        def equity_y(log_value: float) -> float:
            fraction = (log_value - log_low) / (log_high - log_low)
            return eq_bottom - fraction * (eq_bottom - eq_top)

        dd_low = min(float(drawdown.min()) * 1.08, -0.01)

        def drawdown_y(value: float) -> float:
            fraction = (value - dd_low) / (0.0 - dd_low)
            return dd_bottom - fraction * (dd_bottom - dd_top)

        def point(x: float, y: float) -> str:
            return f"{x:.2f},{y:.2f}"

        equity_points = " ".join(
            point(x_at(i), equity_y(float(logs[i]))) for i in range(n)
        )
        zero_y = drawdown_y(0.0)
        dd_points = [point(x_at(i), drawdown_y(float(drawdown[i]))) for i in range(n)]
        dd_area = " ".join(
            [f"M {point(x_at(0), zero_y)}", f"L {dd_points[0]}"]
            + [f"L {p}" for p in dd_points[1:]]
            + [f"L {point(x_at(n - 1), zero_y)}", "Z"]
        )

        max_index = int(np.argmin(drawdown))
        peak_indices = np.flatnonzero(drawdown[:max_index + 1] == 0.0)
        last_peak = int(peak_indices[-1]) if len(peak_indices) else 0
        max_duration = max_index - last_peak
        max_x = x_at(max_index)
        max_y = drawdown_y(float(drawdown[max_index]))
        annotation = f"max {drawdown[max_index]:.1%} · {max_duration} periods"
        annotation_x = min(max(max_x + 8.0, left + 4.0), right - 142.0)
        annotation_y = min(max(max_y - 8.0, dd_top + 14.0), dd_bottom - 5.0)

        title_text = _svg_text((title or claim_id)[:70])
        three_fold = metrics.get("three_fold")
        if isinstance(three_fold, (list, tuple)) and three_fold:
            three_fold_text = "[" + ", ".join(_metric(value) for value in three_fold) + "]"
        else:
            three_fold_text = "—"
        metrics_text = _svg_text(
            f"verdict {verdict} · DSR {_metric(metrics.get('dsr'))} · "
            f"OOS Sharpe {_metric(metrics.get('oos_sharpe'))} · "
            f"trades {_count(metrics.get('n_trades'))} · 3-fold {three_fold_text}"
        )

        svg = [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 420" role="img" '
            f'aria-labelledby="chart-title chart-desc" style="background:{_BG}">',
            f'<title id="chart-title">{title_text}</title>',
            '<desc id="chart-desc">Replicated equity path and underwater drawdown, net of fees; '
            'the holdout region is shaded.</desc>',
            f'<rect x="0" y="0" width="720" height="420" fill="{_BG}"/>',
            f'<text x="18" y="20" fill="{_TX}" font-family="system-ui,sans-serif" '
            f'font-size="12" font-weight="600">{title_text}</text>',
            f'<text x="18" y="39" fill="{_MUTED}" font-family="ui-monospace,monospace" '
            f'font-size="9">{metrics_text}</text>',
            f'<text x="18" y="57" fill="{_MUTED}" font-family="system-ui,sans-serif" '
            'font-size="9">Replicated equity path — net of fees, holdout shaded</text>',
            f'<rect x="{left:.2f}" y="{eq_top:.2f}" width="{plot_width:.2f}" '
            f'height="{eq_bottom - eq_top:.2f}" rx="3" fill="{_PANEL}" stroke="{_BORDER}"/>',
            f'<rect x="{left:.2f}" y="{dd_top:.2f}" width="{plot_width:.2f}" '
            f'height="{dd_bottom - dd_top:.2f}" rx="3" fill="{_PANEL}" stroke="{_BORDER}"/>',
        ]

        split_is = int(n * IS_FRAC)
        split_oos = int(n * (IS_FRAC + OOS_FRAC))
        if n >= 5 and split_is > 0 and split_oos > split_is and n > split_oos:
            bands = (
                (0.0, IS_FRAC, "IS", "#15202c", "0.20"),
                (IS_FRAC, IS_FRAC + OOS_FRAC, "OOS", "#1a2230", "0.28"),
                (IS_FRAC + OOS_FRAC, 1.0, "holdout", "#334155", "0.42"),
            )
            for start, end, label, color, opacity in bands:
                band_x = left + plot_width * start
                band_width = plot_width * (end - start)
                for top, bottom in ((eq_top, eq_bottom), (dd_top, dd_bottom)):
                    svg.append(
                        f'<rect x="{band_x:.2f}" y="{top:.2f}" width="{band_width:.2f}" '
                        f'height="{bottom - top:.2f}" fill="{color}" opacity="{opacity}"/>'
                    )
                svg.append(
                    f'<text x="{band_x + 5.0:.2f}" y="{eq_top + 13.0:.2f}" fill="{_MUTED}" '
                    f'font-family="ui-monospace,monospace" font-size="8">{label}</text>'
                )

        for log_tick in np.linspace(log_low, log_high, 4):
            y = equity_y(float(log_tick))
            svg.extend([
                f'<line x1="{left:.2f}" y1="{y:.2f}" x2="{right:.2f}" y2="{y:.2f}" '
                f'stroke="{_BORDER}" stroke-width="0.60"/>',
                f'<text x="{left - 8.0:.2f}" y="{y + 3.0:.2f}" fill="{_MUTED}" '
                f'font-family="ui-monospace,monospace" font-size="8" text-anchor="end">'
                f'{math.exp(float(log_tick)):.2f}×</text>',
            ])
        reference_y = equity_y(0.0)
        svg.append(
            f'<line x1="{left:.2f}" y1="{reference_y:.2f}" x2="{right:.2f}" '
            f'y2="{reference_y:.2f}" stroke="{_MUTED}" stroke-width="0.80" '
            'stroke-dasharray="4 4" opacity="0.75"/>'
        )

        for dd_tick in (0.0, dd_low / 2.0, dd_low):
            y = drawdown_y(dd_tick)
            svg.extend([
                f'<line x1="{left:.2f}" y1="{y:.2f}" x2="{right:.2f}" y2="{y:.2f}" '
                f'stroke="{_BORDER}" stroke-width="0.60"/>',
                f'<text x="{left - 8.0:.2f}" y="{y + 3.0:.2f}" fill="{_MUTED}" '
                f'font-family="ui-monospace,monospace" font-size="8" text-anchor="end">'
                f'{dd_tick:.1%}</text>',
            ])

        tick_indices = sorted(set(int(round(value)) for value in np.linspace(0, n - 1, 5)))
        for index in tick_indices:
            x = x_at(index)
            if isinstance(equity.index, pd.DatetimeIndex):
                label = equity.index[index].strftime("%Y-%m-%d")
            else:
                label = str(index + 1)
            svg.extend([
                f'<line x1="{x:.2f}" y1="{dd_bottom:.2f}" x2="{x:.2f}" '
                f'y2="{dd_bottom + 4.0:.2f}" stroke="{_MUTED}" stroke-width="0.70"/>',
                f'<text x="{x:.2f}" y="{dd_bottom + 14.0:.2f}" fill="{_MUTED}" '
                f'font-family="ui-monospace,monospace" font-size="8" text-anchor="middle">'
                f'{_svg_text(label)}</text>',
            ])

        svg.extend([
            f'<polyline points="{equity_points}" fill="none" stroke="{_EQUITY}" '
            'stroke-width="1.35" stroke-linejoin="round" stroke-linecap="round"/>',
            f'<path d="{dd_area}" fill="{_RUST}" fill-opacity="0.50" '
            f'stroke="{_RUST_STROKE}" stroke-width="1.10" stroke-linejoin="round"/>',
            f'<circle cx="{max_x:.2f}" cy="{max_y:.2f}" r="2.80" fill="{_RUST_STROKE}" '
            f'stroke="{_TX}" stroke-width="0.60"/>',
            f'<text x="{annotation_x:.2f}" y="{annotation_y:.2f}" fill="{_TX}" '
            f'font-family="ui-monospace,monospace" font-size="8">{_svg_text(annotation)}</text>',
            f'<text x="18" y="{(eq_top + eq_bottom) / 2.0:.2f}" fill="{_MUTED}" '
            'font-family="system-ui,sans-serif" font-size="9" text-anchor="middle" '
            f'transform="rotate(-90 18 {(eq_top + eq_bottom) / 2.0:.2f})">'
            'cumulative return (log)</text>',
            f'<text x="42" y="{(dd_top + dd_bottom) / 2.0:.2f}" fill="{_MUTED}" '
            'font-family="system-ui,sans-serif" font-size="9" text-anchor="middle" '
            f'transform="rotate(-90 42 {(dd_top + dd_bottom) / 2.0:.2f})">drawdown</text>',
            f'<text x="{(left + right) / 2.0:.2f}" y="414.00" fill="{_MUTED}" '
            'font-family="system-ui,sans-serif" font-size="8" text-anchor="middle">period</text>',
            '</svg>',
        ])

        out_dir = config.REPORTS / "charts"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Sanitize claim_id to a safe basename: it is internally generated, but this write
        # path must never allow a separator/".." to escape reports/charts (defense-in-depth).
        safe_id = "".join(c for c in str(claim_id) if c.isalnum() or c in "._-").lstrip(".") or "chart"
        fname = f"{safe_id}.svg"
        (out_dir / fname).write_text("\n".join(svg) + "\n", encoding="utf-8")
        return fname
    except Exception:  # noqa: BLE001 — a chart is never worth breaking a run
        return None
