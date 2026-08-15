"""P8 report one-pager. Stat-block philosophy (HUB_DESIGN_SPEC §4.2): pair every
flattering metric with its deflating one — DSR next to trial count, OOS Sharpe
next to capacity, edge next to vol-trade cost."""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path

from . import config, storage
from .runtime import RuntimeContext
from .vocabulary import load_schema


def _now() -> str:
    """Wall-clock seam for deterministic report characterization."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt_num(value) -> str:
    """Format report values deterministically with four significant digits."""
    if value is None:
        return "—"
    if isinstance(value, (list, tuple)):
        return f"[{', '.join(fmt_num(item) for item in value)}]"
    if isinstance(value, (set, frozenset)):
        return f"[{', '.join(sorted(fmt_num(item) for item in value))}]"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            return "—"
        rendered = format(number, ".4g")
        return "0" if rendered == "-0" else rendered
    return str(value)


def _cell(value) -> str:
    """Neutralise a value for a Markdown table cell: a literal '|' would inject a
    spurious column and misalign the row (audit W-2). Newlines collapse to spaces."""
    return str("—" if value is None else value).replace("|", "∣").replace("\n", " ").strip() or "—"


def _handle(statement: str, fallback: str) -> str:
    words = str(statement or fallback).split()
    return _cell(" ".join(words[:6]).rstrip(".,;:!?—–-")) or str(fallback)


def _human_maps(schema: dict) -> tuple[dict, dict]:
    verdicts = {
        row["id"]: row
        for row in schema["verdicts"] + schema["routing_states"]
    }
    kill_reasons = {row["id"]: row["sentence"] for row in schema["kill_reasons"]}
    return verdicts, kill_reasons


def _kill_reason_sentence(reason: str, sentences: dict) -> str:
    return sentences.get(reason, f"The claim was assigned the `{reason}` kill reason.")


def _lower_initial(sentence: str) -> str:
    return sentence[:1].lower() + sentence[1:]


def _one_liner(decision, verdict: dict, kill_sentences: dict) -> str:
    if decision.verdict == "kill":
        if decision.kill_reason == "in_sample_only":
            return ("Didn't survive — the effect looked real in-sample but the rationale "
                    "below shows why it fails out-of-sample.")
        if decision.kill_reason:
            sentence = _kill_reason_sentence(decision.kill_reason, kill_sentences)
            return f"Didn't survive — {_lower_initial(sentence)}"
        return "Didn't survive — the rationale below identifies the failed falsification gate."
    explanation = verdict.get("short_explanation", "See the rationale below.")
    if decision.verdict == "underpowered":
        return f"Not resolved — {_lower_initial(explanation)}"
    if decision.verdict == "watch":
        return f"Remains on watch — {_lower_initial(explanation)}"
    if decision.verdict == "research-supported":
        return f"Supported by this run — {_lower_initial(explanation)}"
    return f"{verdict['display']} — {_lower_initial(explanation)}"


def _summary(decisions, verdicts: dict) -> str:
    counts = Counter(str(d.verdict) for d in decisions)
    ordered = list(verdicts) + sorted(set(counts) - set(verdicts))
    buckets = []
    for verdict_id in ordered:
        count = counts.get(verdict_id, 0)
        if count:
            row = verdicts.get(verdict_id, {})
            buckets.append(f"{fmt_num(count)} {row.get('verb', verdict_id)}")
    noun = "claim" if len(decisions) == 1 else "claims"
    base = f"{fmt_num(len(decisions))} {noun} adjudicated"
    return f"{base} · {', '.join(buckets)}" if buckets else base


def _metric_table(rows) -> list[str]:
    return [
        "| Metric | Value |",
        "|---|---|",
        *(f"| {label} | {fmt_num(value)} |" for label, value in rows),
        "",
    ]


def _reconciliation_lines(metrics: dict) -> list[str]:
    """Render only a complete machine record; malformed advisory data disappears."""
    sidecar = metrics.get("P7_spec_reconciliation")
    if not isinstance(sidecar, dict):
        return []
    parent = sidecar.get("parent")
    feedback = sidecar.get("feedback")
    if (
        sidecar.get("ordinal") != 1
        or sidecar.get("max") != 1
        or sidecar.get("trigger") != "undeclared_ohlcv_sibling_read"
        or sidecar.get("outcome")
        not in {"passed", "spec_refused", "build_failed", "retry_access_failed"}
        or not isinstance(parent, dict)
        or not isinstance(sidecar.get("evidence"), dict)
        or not isinstance(feedback, dict)
    ):
        return []
    hashes = (
        sidecar.get("retry_id"),
        sidecar.get("frozen_claim_sha256"),
        sidecar.get("catalog_snapshot_sha256"),
        sidecar.get("evidence_sha256"),
        parent.get("spec_sha256"),
        parent.get("module_sha256"),
        feedback.get("sha256"),
    )
    if any(re.fullmatch(r"[0-9a-f]{64}", str(value or "")) is None for value in hashes):
        return []
    child = sidecar.get("child")
    child = child if isinstance(child, dict) else {}
    outcome = str(sidecar["outcome"])
    lines = [
        "\n**P7 spec reconciliation**",
        "",
        "This claim's module read an undeclared OHLC/volume sibling of a "
        "declared series; the spec was reconstructed once and re-checked.",
        "",
        f"- **Outcome:** `{outcome}`",
        f"- **Spec:** `{parent['spec_sha256']}` → "
        f"`{child.get('spec_sha256') or 'no child artifact'}`",
        f"- **Module:** `{parent['module_sha256']}` → "
        f"`{child.get('module_sha256') or 'no child artifact'}`",
    ]
    if outcome != "passed":
        reason = str(sidecar.get("refusal_reason") or "").strip()
        if reason:
            lines.append(f"- **Refusal reason:** {_cell(reason)}")
    lines.append("")
    return lines


def _read_derived_jsonl(path: Path) -> list:
    """Read a report projection without repairing or rewriting its source."""
    try:
        rows, _reports = storage.read_jsonl(path, policy=storage.DERIVED_FAIL_OPEN)
    except Exception:  # noqa: BLE001 - report provenance is advisory and fail-open
        return []
    return rows


def _scoped_provenance(source_id, claims, decisions, bundle_provenance,
                       *, context: RuntimeContext | None = None) -> dict:
    """Return only datasets recorded as accessed by this run's claims."""
    claim_ids = {str(getattr(d, "claim_id", "")) for d in decisions or []}
    scoped: dict = {}

    def add_record(record: dict, fallback: dict | None = None) -> None:
        data = record.get("data_provenance") if isinstance(record, dict) else None
        if not isinstance(data, dict):
            return
        datasets = data.get("datasets")
        if not isinstance(datasets, (list, tuple, set)):
            return
        bundle = data.get("bundle") if isinstance(data.get("bundle"), dict) else {}
        fallback = fallback if isinstance(fallback, dict) else {}
        for name in datasets:
            key = str(name)
            value = bundle.get(key, fallback.get(key))
            if isinstance(value, dict):
                scoped[key] = value

    # Backtested claims carry the authoritative accessed dataset list in analysis_index.
    try:
        index_path = Path((context or RuntimeContext.from_config()).paths.analysis_index)
        if index_path.exists():
            for row in _read_derived_jsonl(index_path):
                if (isinstance(row, dict)
                        and row.get("source_id") == source_id
                        and str(row.get("claim_id")) in claim_ids):
                    add_record(row, bundle_provenance)
    except (OSError, UnicodeError):
        pass

    # Keep direct/source-adapter and test fixtures useful when their provenance is attached
    # to the claim or decision, while still refusing to fall back to the whole catalog.
    for claim in claims or []:
        add_record({"data_provenance": getattr(claim, "data_provenance", {})}, bundle_provenance)
    for decision in decisions or []:
        metrics = getattr(decision, "metrics", {}) or {}
        add_record({"data_provenance": metrics.get("data_provenance")}, bundle_provenance)
    return scoped


def write_report(source_id, title, claims, decisions, provenance, principle,
                 *, context: RuntimeContext | None = None) -> Path:
    by_id = {c.claim_id: c for c in claims}
    context = context or RuntimeContext.from_config()
    provenance = _scoped_provenance(source_id, claims, decisions, provenance, context=context)
    verdicts, kill_sentences = _human_maps(load_schema())
    lines = [
        f"# Penrose report: {source_id}",
        f"\n**{title}**",
        f"\n_Generated {_now()} · "
        f"`● RESEARCH ENGINE — NO LIVE TRADING`_\n",
        _summary(decisions, verdicts),
        "\n## Run summary\n",
        "| Claim | Statistical verdict | Execution evidence | What happened |",
        "|---|---|---|---|",
    ]
    for d in decisions:
        c = by_id.get(d.claim_id)
        verdict = verdicts.get(d.verdict, {
            "display": str(d.verdict).replace("_", " ").replace("-", " ").title(),
        })
        summary = _one_liner(d, verdict, kill_sentences)
        lines.append(f"| {_handle(c.statement if c else '', d.claim_id)} | "
                     f"{verdict['display']} | `{d.execution_evidence}` | {summary} |")

    lines.append("\n## Claim detail\n")
    for index, d in enumerate(decisions, start=1):
        c = by_id.get(d.claim_id)
        m = d.metrics or {}
        verdict = verdicts.get(d.verdict, {
            "display": str(d.verdict).replace("_", " ").replace("-", " ").title(),
        })
        summary = _one_liner(d, verdict, kill_sentences)
        lines += [
            f"### Claim {fmt_num(index)} of {fmt_num(len(decisions))} — "
            f"{verdict['display']}: {_handle(c.statement if c else '', d.claim_id)}",
            f"\n`id: {d.claim_id}`",
            f"\n- **Statistical verdict:** `{d.verdict}`",
            f"- **Execution evidence:** `{d.execution_evidence}`",
            f"\n_{summary}_",
            (f"\n**Why:** {_kill_reason_sentence(d.kill_reason, kill_sentences)} "
             f"`({d.kill_reason})`" if d.kill_reason else ""),
            f"\n> {c.statement if c else ''}\n",
            f"- **Source span:** _{c.source_span}_" if c else "",
            f"- **Claimed:** {c.claimed_metric_quote}" if c else "",
            f"- **Evidence provenance:** `{m.get('fidelity_provenance', 'unknown')}`",
            f"- **Rationale:** {d.rationale}",
            "",
            "**Out-of-sample performance**",
            "",
            "| OOS PSR | DSR | OOS Sharpe | edge_t | 3-fold | capacity $ | trades |",
            "|---|---|---|---|---|---|---|",
            f"| {fmt_num(m.get('psr'))} | {fmt_num(m.get('dsr'))} | "
            f"{fmt_num(m.get('oos_sharpe'))} | {fmt_num(m.get('edge_t'))} | "
            f"{fmt_num(m.get('three_fold'))} | {fmt_num(m.get('capacity_usd'))} | "
            f"{fmt_num(m.get('n_trades'))} |",
            "",
        ]
        ho = (m.get("holdout") or {})
        lines += _reconciliation_lines(m)
        if ho:
            lines.append("\n- **Single-use holdout:** "
                         f"Sharpe {fmt_num(ho.get('holdout_sharpe'))}, "
                         f"PSR {fmt_num(ho.get('holdout_psr'))}, "
                         f"nbars {fmt_num(ho.get('nbars'))}")
        tail = m.get("tail") or {}
        if tail:
            lines += ["\n**Tail risk**", ""]
            lines += _metric_table([
                ("skew", tail.get("skew")),
                ("CVaR-5", tail.get("cvar_5")),
                ("tail_ratio", tail.get("tail_ratio")),
                ("worst-vs-typical", tail.get("worst_vs_typical")),
            ])
        regime = m.get("regime") or {}
        declared = regime.get("declared_regime") or m.get("declared_regime")
        if declared:
            adherence = regime.get("adherence") or m.get("regime_adherence") or {}
            lines.append("- **Declared regime:** "
                         f"`{declared.get('scheme')}={declared.get('label')}`; "
                         f"trade_share={fmt_num(adherence.get('trade_share'))}, "
                         f"edge_share={fmt_num(adherence.get('edge_share'))}, "
                         f"adheres={fmt_num(regime.get('adheres'))}; "
                         f"declared-scheme exemption="
                         f"{fmt_num(regime.get('declared_exempted', False) and regime.get('adheres') is True)}")
            if d.verdict != "kill" and regime.get("adheres") is True:
                lines.append("- **Scope:** valid within declared regime; not a claim about other regimes.")
        try:
            psr = float(m.get("psr"))
            dsr = float(m.get("dsr"))
        except (TypeError, ValueError):
            psr = dsr = None
        if psr is not None and dsr is not None and psr > 0 and abs(dsr - psr) < 1e-9:
            lines.append("- **Deflation note:** scored by PSR; deflation engages once the "
                         "search family has multiple trials.")
        res = m.get("resolution")
        if res:
            edge = res.get("current_mde_ic")
            current = res.get("current_oos_bars")
            bars = res.get("needed_oos_bars")
            more = res.get("more_oos_bars_needed")
            breadth = res.get("needed_breadth_n")
            target = context.policy.POWER["realistic_ic_floor"]
            breadth_txt = (f"or breadth >= {fmt_num(breadth)} names" if breadth is not None
                           else "or add native cross-sectional breadth")
            lines += [
                "\n**What would change this verdict**",
                "",
                f"Resolving a {fmt_num(target)} IC effect would require "
                f"{fmt_num(bars)} total OOS trades, {breadth_txt}.",
                "",
            ]
            lines += _metric_table([
                ("current MDE IC", edge),
                ("current OOS trades", current),
                ("total OOS trades needed", bars),
                ("more needed", more),
                ("breadth (names)", breadth),
            ])
        cs = m.get("cost_sensitivity") or {}
        if cs:
            cfg_bps = 1e4 * (cs.get("configured_cost_frac") or 0.0)
            be = cs.get("breakeven_cost_frac")
            lines += ["\n**Costs**", ""]
            if be is None:
                lines.append("Survives the tested cost grid against a configured "
                             f"{fmt_num(cfg_bps)} bps round-trip cost.")
            else:
                margin = cs.get("margin")
                margin_text = (f" — margin {fmt_num(margin)}x." if margin is not None else ".")
                lines.append(f"Survives to ~{fmt_num(1e4 * be)} bps round-trip against a "
                             f"configured {fmt_num(cfg_bps)} bps{margin_text}")
            lines.append("")
            lines += _metric_table([
                ("breakeven bps", None if be is None else 1e4 * be),
                ("configured bps", cfg_bps),
                ("margin", cs.get("margin")),
            ])
        cv = m.get("cpcv") or {}
        if cv.get("ran"):
            lines += ["\n**Cross-validation (CPCV)**", ""]
            lines += _metric_table([
                ("median OOS Sharpe", cv.get("median_oos_sharpe")),
                ("prob_oos_loss", cv.get("prob_oos_loss")),
                ("haircut", cv.get("haircut")),
                ("combos", f"{fmt_num(cv.get('combos_used'))}/{fmt_num(cv.get('combos_total'))}"),
                ("PBO", cv.get("pbo")),
            ])
        ci = m.get("corpus_isolation") or {}
        if ci:
            lines.append(f"- **Corpus isolation:** {ci.get('advisory')} "
                         f"(neighbors={fmt_num(ci.get('neighbor_count'))}, "
                         f"score={fmt_num(ci.get('isolation_score'))})")
        lines.append("")

    lines.append("## Principle proposal (P8 → P9)\n")
    if principle:
        lines.append(f"- **{principle.statement}** (N={fmt_num(principle.n_observations)}, "
                     f"conf={fmt_num(principle.confidence)}) — *pending human approval*")
    else:
        lines.append("- None. This run did not produce a principle proposal; the observed "
                     "claims did not meet the consistent cross-claim threshold.")

    lines += [
        "\n## Data provenance\n",
        "| series | provenance | window | n |",
        "|---|---|---|---|",
    ]
    if not provenance:
        lines.append("| — | **provenance unavailable** | — | — |")
    for key in sorted(provenance):
        value = provenance[key]
        if not isinstance(value, dict) or value.get("provenance") == "unavailable":
            reason = value.get("reason", "") if isinstance(value, dict) else ""
            lines.append(f"| {_cell(key)} | **unavailable** | — | {_cell(reason)} |")
        else:
            lines.append(f"| {_cell(key)} | {_cell(value.get('provenance', 'unknown'))} | "
                         f"{_cell(value.get('from'))}→{_cell(value.get('to'))} | "
                         f"{fmt_num(value.get('n'))} |")
    if any(isinstance(value, dict) and value.get("provenance") == "synthetic"
           for value in provenance.values()):
        lines.append("\n> ⚠️ Some inputs are **synthetic** — verdicts above are provisional, "
                     "pending live Kalshi macro-signal collection.\n")

    lines.append("\n## Commit status\n")
    lines.append("All verdicts above are **proposals** queued in Action Required. "
                 "Nothing is committed to the brain until approved at P9 (the firewall).")

    context.paths.reports.mkdir(parents=True, exist_ok=True)
    path = context.paths.reports / f"{source_id}.md"
    path.write_text("\n".join(x for x in lines if x is not None))
    return path
