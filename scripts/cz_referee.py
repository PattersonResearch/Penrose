"""penrose as REFEREE for the PUBLISHED factor literature (Chen-Zimmermann Open Source Cross-Section).

The "referee a generator" experiment (rdagent_referee) tests a machine. This is the companion
"referee the literature" experiment: 212 PUBLISHED cross-sectional equity anomalies, each a
replicated long-short monthly return series with a known published claim ("this earns a positive
risk-adjusted return"). We run every one through penrose's deflated, power-aware verdict — deflating
across the FULL set of 212 (the factor-zoo multiple-testing correction the literature is famous for
lacking) — and report how many survive.

This is the established factor-zoo replication framing (Harvey-Liu-Zhu; Hou-Xue-Zhang found most
anomalies die under proper testing). CZ's set is the *replicable* subset (each reproduces its
paper's original result), so a meaningful fraction survives in-sample; deflation + locked holdout +
power-aware labels are what separate the durable from the data-mined.

Data: penrose-data/literature/chen_zimmermann/ls_panel.parquet (1188 months x 212 anomalies, signed
to the published direction). Fetched via the openassetpricing package — run `make cz-data` (or
`python scripts/fetch_cz_data.py`) once to download+build it, then `make cz-referee`.

This script reports BOTH endpoints of the scope-dependence result in one run, so the whole "the
denominator you assume dominates the conclusion" finding is reproducible:
  * per-anomaly-alone  — each anomaly is its own family (denominator 1, no cross-deflation)
  * deflated-by-212    — all anomalies share one family (the full-search multiple-testing correction)

Run:  python scripts/cz_referee.py [N_top]   (N_top: limit to the N longest-history anomalies)
"""
from __future__ import annotations

import sys
import uuid
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import os as _os, tempfile as _tf
# PENROSE_HOLDOUT_LOCK is set in main(), NOT at import — importing this module (e.g. from a test) must not
# clobber the global holdout-lock path (that leaked into unrelated holdout tests).
from penrose import config                            # noqa: E402
config.COST_PROVENANCE = "measured"                  # E2 off: let a genuinely durable anomaly certify
from penrose import corpus_record                     # noqa: E402
from penrose.pipeline import p7_backtest as P7, stages  # noqa: E402
from penrose.brain import Claim, Decision             # noqa: E402

PANEL = Path.home() / "Development/penrose-data/literature/chen_zimmermann/ls_panel.parquet"
PANEL_ID = "chen_zimmermann/ls_panel.parquet"
BARS_PER_YEAR = 12.0                                 # monthly returns
FAMILY = "cz_literature::equity_xs"
COHORT_ID = FAMILY                         # one study across full and incremental invocations
SEARCH_DENOMINATOR = 212                   # declared family size, not rows run this invocation
DECLARED_FAMILY_SIZE = SEARCH_DENOMINATOR  # descriptive alias for reports/tests
SURVIVING = ("research-supported", "watch")


def _run_pass(names, panel, family_of, *, populate: bool,
              search_denominator: int | None = None, cohort_id: str | None = None):
    """Evaluate every anomaly under a family assignment. When `populate`, all trials are logged into
    their families first so DSR deflates by the realized family size; otherwise each singleton family
    has denominator 1 (no cross-deflation). Uses an isolated temp ledger, restored on exit."""
    search_denominator = int(search_denominator or (SEARCH_DENOMINATOR if populate else 1))
    cohort_id = str(cohort_id or COHORT_ID)
    tmp = Path(_tf.gettempdir()) / f"_cz_ledger_{'deflated' if populate else 'alone'}.tsv"
    old = P7.LEDGER; P7.LEDGER = tmp
    if tmp.exists(): tmp.unlink()
    try:
        if populate:
            for nm in names:
                net = panel[nm].dropna()
                if len(net) < 30:
                    continue
                P7.run_backtest(nm, net, pd.Series(1.0, index=net.index), BARS_PER_YEAR,
                                cost_frac=0.0, family=family_of(nm), log=True,
                                search_cohort_id=cohort_id,
                                search_denominator=search_denominator)
        rows = []
        for nm in names:
            claim = _claim(nm)
            net = panel[nm].dropna()
            if len(net) < 30:
                dec = Decision(
                    decision_id=f"{claim.claim_id}-d1",
                    claim_id=claim.claim_id,
                    verdict="insufficient_data",
                    kill_reason="data_unavailable",
                    rationale=f"only {len(net)} monthly observations (<30 minimum)",
                    metrics={"n_oos": len(net), "batch_family": family_of(nm)},
                    revisit_at="2026-07-01",
                )
                rows.append((nm, "insufficient_data", None, None, None, len(net), claim, dec, {})); continue
            bt = P7.run_backtest(nm, net, pd.Series(1.0, index=net.index), BARS_PER_YEAR,
                                 cost_frac=0.0, family=family_of(nm), log=False,
                                 search_cohort_id=cohort_id,
                                 search_denominator=search_denominator)
            dec = stages.p8_verdict(claim, bt, {}, synthetic=False)
            if dec.verdict == "watch" and (bt.get("dsr") or 0) >= config.DSR_DECISION["watch_band"][1]:
                ho = P7.final_holdout_eval(nm, net, BARS_PER_YEAR, force=True)
                dec = stages.p8_verdict(claim, bt, ho, synthetic=False)
            rows.append((nm, dec.verdict, bt.get("dsr"), bt.get("oos_sharpe"),
                         dec.metrics.get("mde_ic"), len(net), claim, dec, bt))
    finally:
        P7.LEDGER = old; tmp.unlink(missing_ok=True)
    return rows


def _report(label, rows, *, declared_denominator: int | None = None):
    tally = Counter(r[1] for r in rows)
    surv = [r for r in rows if r[1] in SURVIVING]
    denominator = len(rows) if declared_denominator is None else int(declared_denominator)
    print(f"=== VERDICT TALLY — {label} ===")
    if not rows:
        print("  skipped: already adjudicated")
        print(f"SURVIVORS (watch / research-supported): 0/{denominator} = 0%\n")
        return 0, denominator
    for v, c in tally.most_common():
        print(f"  {v:18s} {c:4d}  ({100 * c / len(rows):.0f}%)")
    pct = 0 if denominator == 0 else 100 * len(surv) / denominator
    print(f"SURVIVORS (watch / research-supported): {len(surv)}/{denominator} = {pct:.0f}% "
          f"(evaluated this invocation: {len(rows)})\n")
    return len(surv), denominator


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Referee Chen-Zimmermann anomaly returns.")
    parser.add_argument("n_top", nargs="?", type=int, help="limit to the N longest-history anomalies")
    parser.add_argument("--skip-adjudicated", action="store_true",
                        help="skip anomalies with a live decisions.jsonl record")
    return parser.parse_args(argv)


def _filter_adjudicated_names(names: list[str]) -> list[str]:
    kept = []
    for nm in names:
        claim_id = _claim_id(nm)
        if corpus_record.has_live_decision(claim_id):
            print(f"{nm}: skipped: already adjudicated")
        else:
            kept.append(nm)
    return kept


def _persist_deflated(rows, *, run_id: str) -> None:
    for nm, _verdict, _dsr, _osh, _mde, _n, claim, dec, bt in rows:
        corpus_record.record_batch_decision(
            claim,
            dec,
            bt,
            source_id=claim.claim_id,
            run_id=run_id,
            family=FAMILY,
            search_cohort_id=COHORT_ID,
            search_denominator=SEARCH_DENOMINATOR,
        )


def main() -> None:
    _os.environ["PENROSE_HOLDOUT_LOCK"] = _os.path.join(_tf.gettempdir(), "penrose_calib_holdout.lock")
    _os.path.exists(_os.environ["PENROSE_HOLDOUT_LOCK"]) and _os.unlink(_os.environ["PENROSE_HOLDOUT_LOCK"])
    args = _parse_args()
    if not PANEL.exists():
        print(f"missing {PANEL}\nrun `make cz-data` (or python scripts/fetch_cz_data.py) to download+build it first")
        sys.exit(1)
    panel = pd.read_parquet(PANEL) / 100.0           # % -> fraction
    n_top = args.n_top if args.n_top is not None else panel.shape[1]
    counts = panel.notna().sum().sort_values(ascending=False)   # best-powered first
    names = list(counts.index[:n_top])
    if args.skip_adjudicated:
        names = _filter_adjudicated_names(names)
    print(f"[cz-referee] {len(names)} published anomalies; declared family={SEARCH_DENOMINATOR}; "
          "monthly; reporting both scope endpoints.\n")

    alone = _run_pass(names, panel, lambda nm: f"cz_alone::{nm}", populate=False,
                      search_denominator=1, cohort_id=COHORT_ID)
    deflated = _run_pass(names, panel, lambda nm: FAMILY, populate=True,
                         search_denominator=SEARCH_DENOMINATOR, cohort_id=COHORT_ID)
    run_id = f"cz_referee-{uuid.uuid4().hex}"
    _persist_deflated(deflated, run_id=run_id)

    a_surv, a_tot = _report("per-anomaly-alone (no cross-deflation)", alone)
    d_surv, d_tot = _report("deflated by the full 212-anomaly search", deflated,
                            declared_denominator=SEARCH_DENOMINATOR)

    a_pct = 0 if a_tot == 0 else 100 * a_surv / a_tot
    d_pct = 0 if d_tot == 0 else 100 * d_surv / d_tot
    print(f"SCOPE DEPENDENCE: survival ranges from {a_surv}/{a_tot} ({a_pct:.0f}%) judged alone "
          f"to {d_surv}/{d_tot} ({d_pct:.0f}%) deflated by the full search.")
    print("Same identical return series; only the assumed research family changes. The denominator you")
    print("assume dominates the conclusion — which is the point. Top survivors (deflated) by OOS Sharpe:")
    for nm, v, dsr, osh, _mde, n, _claim, _dec, _bt in sorted((r for r in deflated if r[1] in SURVIVING),
                                                              key=lambda r: -(r[3] or -9))[:12]:
        print(f"  {nm:26s} {v:16s} dsr={dsr} oos_sharpe={osh} n_months={n}")


def _claim_id(nm: str) -> str:
    return corpus_record.stable_claim_id("cz", {"anomaly": nm, "panel_id": PANEL_ID})


def _claim(nm: str) -> Claim:
    claim_id = _claim_id(nm)
    return Claim(claim_id=claim_id, statement=f"published anomaly {nm} earns a positive long-short return",
                 mechanism="", scope="US equities cross-section", horizon="monthly",
                 source_id=claim_id, source_span="", claimed_metric_quote="",
                 applicable_strategy_class="cz-anomaly")


if __name__ == "__main__":
    main()
