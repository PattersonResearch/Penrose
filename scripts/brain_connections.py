"""Test/run the brain connection-discovery on penrose's real verdict corpus.

Loads the latest-live decisions corpus (supplemented by analysis_index.jsonl) -> normalized
Records -> advisory connections (clusters / cross-domain links / power-aware principles /
similarity edges). Writes
dashboard/connections.json for the UI and prints a summary. INFORM-NEVER-GATE: pure read-only.

Run:  python scripts/brain_connections.py [--cz]
  --cz : also run the SAME discovery on the richer 212-anomaly Chen-Zimmermann corpus (diverse
         verdicts + categories) to show what the engine finds when the corpus has real variety.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from penrose import brain_connect as BC      # noqa: E402
from penrose import connections_snapshot     # noqa: E402
from penrose.brain_connect import Record     # noqa: E402
from penrose.runtime import RuntimeContext   # noqa: E402

def load_live_corpus(
    analysis_path: Path | None = None,
    *,
    corpus_epoch_id: str | None = None,
    context: RuntimeContext | None = None,
) -> list[Record]:
    """Load the effective latest-live advisory corpus, optionally narrowed to one epoch.

    Decisions are the identity/supersession authority; analysis rows only supplement them.
    This is the same reader generation freshness checks use, so an operator dashboard rebuild
    cannot immediately create a view that generation considers stale.
    """
    from penrose.learning import load_decision_records

    context = context or RuntimeContext.from_config()
    return load_decision_records(
        context.paths.decisions_log,
        analysis_path or context.paths.analysis_index,
        corpus_epoch_id=corpus_epoch_id,
        context=context,
    )


def load_cz_corpus() -> list[Record]:
    """Richer test: run the 212 CZ anomalies through penrose, group by published category."""
    import os, tempfile
    os.environ["PENROSE_HOLDOUT_LOCK"] = os.path.join(tempfile.gettempdir(), "penrose_calib_holdout.lock")
    import pandas as pd
    from penrose import config
    config.COST_PROVENANCE = "measured"
    from penrose.pipeline import p7_backtest as P7, stages
    from penrose.brain import Claim
    lit = Path.home() / "Development/penrose-data/literature/chen_zimmermann"
    if not (lit / "ls_panel.parquet").exists():
        print(f"[connections --cz] Chen-Zimmermann data not found at {lit}")
        print("  The --cz corpus needs the published-anomaly panel, a separate data download.")
        print("  See notebooks/penrose_demo.ipynb. Skipping the --cz corpus.")
        return []
    panel = pd.read_parquet(lit / "ls_panel.parquet") / 100.0
    doc = pd.read_parquet(lit / "signal_doc.parquet").set_index("Acronym")
    catcol = "Cat.Economic" if "Cat.Economic" in doc.columns else None
    names = [c for c in panel.columns if panel[c].notna().sum() >= 30]
    tmp_root = Path(tempfile.mkdtemp(prefix="penrose-bc-cz-"))
    cz_context = RuntimeContext.from_root(tmp_root)
    recs = []
    try:
        for nm in names:
            net = panel[nm].dropna()
            P7.run_backtest(nm, net, pd.Series(1.0, index=net.index), 12.0, cost_frac=0.0,
                            family="cz::x", log=True, context=cz_context)
        for nm in names:
            net = panel[nm].dropna()
            bt = P7.run_backtest(nm, net, pd.Series(1.0, index=net.index), 12.0, cost_frac=0.0,
                                 family="cz::x", log=False, context=cz_context)
            c = Claim(claim_id=nm, statement="", mechanism="", scope="", horizon="",
                      source_id="cz", source_span="", claimed_metric_quote="", applicable_strategy_class="cz")
            d = stages.p8_verdict(c, bt, {}, False)
            dom = str(doc.loc[nm, catcol]) if (catcol and nm in doc.index) else "factor"
            recs.append(Record(id=nm, domain=f"cz:{dom}", verdict=d.verdict, kill_reason=d.kill_reason,
                               statement=nm, structural=(d.verdict == "kill" and d.kill_reason in BC.STRUCTURAL_KILLS),
                               power_sufficient=d.metrics.get("power_sufficient"), date="2024-12-31"))
    finally:
        import shutil
        shutil.rmtree(tmp_root, ignore_errors=True)
    return recs


def _report(label: str, recs: list[Record], *, prior_principles: list[dict] | None = None):
    c = BC.discover(recs, prior_principles=prior_principles)
    print(f"\n===== CONNECTIONS: {label} =====")
    print(f"corpus: {c.stats['n_records']} records | {c.stats['n_structural_kills']} structural kills | "
          f"{c.stats['n_underpowered']} underpowered | verdicts={c.stats['verdicts']}")
    print(f"domains: {c.stats['domains']}")
    print(f"\nFAILURE-MODE CLUSTERS ({len(c.failure_clusters)}):")
    for cl in c.failure_clusters[:8]:
        print(f"  [{cl['kill_reason']} × {cl['domain']}] n={cl['n']}  e.g. {cl['members'][:2]}")
    print(f"\nCROSS-DOMAIN LINKS ({len(c.cross_domain)}):")
    for cd in c.cross_domain[:6]:
        print(f"  '{cd['kill_reason']}' spans {cd['n_domains']} domains {cd['domains']} (total {cd['total']})")
    print(f"\nPRINCIPLES ({len(c.principles)}):")
    for p in c.principles[:6]:
        print(f"  [{p['n_observations']} obs, conf {p['confidence']}] {p['principle_id']}")
    print(f"\nSIMILARITY LINKS ({len(c.similarity_links)}): top {min(4,len(c.similarity_links))}")
    for s in c.similarity_links[:4]:
        print(f"  {s['similarity']}: {s['a'][:22]} ({s['a_verdict']}) ~ {s['b'][:22]} ({s['b_verdict']})")
    return c


def main(argv: list[str] | None = None, *, context: RuntimeContext | None = None):
    context = context or RuntimeContext.from_config()
    argv = sys.argv[1:] if argv is None else argv
    live = load_live_corpus(context=context)
    previous = connections_snapshot.read_connections(context.paths.connections_json)
    c = _report(
        "LIVE penrose corpus (analysis_index)",
        live,
        prior_principles=connections_snapshot.principles(previous),
    )
    snapshot = connections_snapshot.write_connections({
        "failure_clusters": c.failure_clusters, "cross_domain": c.cross_domain,
        "principles": c.principles, "contrastive": c.contrastive,
        "similarity_links": c.similarity_links, "stats": c.stats,
    }, records=live, connections_path=context.paths.connections_json,
        snapshots_dir=context.paths.connections_snapshots)
    print(f"\nwrote dashboard/connections.json (live corpus); snapshot={snapshot['snapshot_path']}")
    if "--cz" in argv:
        _report("Chen-Zimmermann 212-anomaly corpus (richer)", load_cz_corpus())
    print("\nINFORM-NEVER-GATE check: this is advisory output; no verdict was created or changed.")


if __name__ == "__main__":
    main()
