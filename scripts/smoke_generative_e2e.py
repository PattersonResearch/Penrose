"""Isolated, deterministic end-to-end smoke for the generative research loop.

This is a harness, not an unfreeze switch.  It enables the existing generative
layer only while a temporary store is active, supplies a fixed synthesizer
population through the normal generation JSON seam, and restores every flag,
environment variable, and config path before returning.

The fixture deliberately contains one runnable survivor, one duplicate, one
schema-invalid slot, and one ungrounded slot.  That makes the funnel useful as
an accounting test while keeping the discovery and confirmation path small.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from penrose import config, confirmation, learning, llm, proposals, synthesize  # noqa: E402
from penrose.brain import BrainReader, slug  # noqa: E402
from penrose.data import client as data_client  # noqa: E402
from penrose.data.contract import DataBundle, Series  # noqa: E402
from penrose.pipeline import p7_backtest, p9_review, run as pipeline_run  # noqa: E402


RUN_ID = "smoke-generative-e2e"
GENERATION_SEED = "smoke-generation-seed-20260711"
DISCOVERY_WINDOW = ("2015-01-01", "2022-12-31")
RESERVE_WINDOW = ("2023-01-01", "2055-11-08")
DISCOVERY_DATASET = "fixture-discovery-epoch"
DISCOVERY_DOMAIN = "smoke-discovery"
RESERVE_DOMAIN = "smoke-confirmation"


class SmokeFailure(RuntimeError):
    """An invariant failed; the CLI converts this to ``SMOKE FAIL`` and exit 1."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL {message}")
        raise SmokeFailure(message)
    print(f"OK {message}")


def _fixture_graph() -> dict:
    """A fixed, new discovery epoch with a cross-family synthesis anchor."""
    return {
        "schema_version": 1,
        "corpus_epoch_id": "smoke-discovery-epoch-20260711",
        "generated_at": "2026-07-11T00:00:00+00:00",
        "levels": {"observation": 0, "specific_claim": 0,
                   "family_principle": 1, "cross_family_mechanism": 1},
        "nodes": [
            {
                "node_id": "smoke-family-principle-001",
                "level": "family_principle",
                "family": "fixture-signal-family",
                "direction": "positive",
                "data_provenance": {
                    "data_domains": [DISCOVERY_DOMAIN],
                    "datasets": [DISCOVERY_DATASET],
                    "periods": [{"start": DISCOVERY_WINDOW[0],
                                 "end": DISCOVERY_WINDOW[1]}],
                },
            },
            {
                "node_id": "smoke-cross-family-mechanism-001",
                "level": "cross_family_mechanism",
                "direction": "positive",
                "data_provenance": {
                    "data_domains": [DISCOVERY_DOMAIN],
                    "datasets": [DISCOVERY_DATASET],
                    "periods": [{"start": DISCOVERY_WINDOW[0],
                                 "end": DISCOVERY_WINDOW[1]}],
                },
            },
        ],
        "edges": [],
    }


def _fixture_capabilities() -> dict:
    return {
        "series": {
            "signal_a": {"frequency": "daily", "provenance": "fixture"},
            "trade_a": {"frequency": "daily", "provenance": "fixture"},
        },
        "available_series": ["signal_a", "trade_a"],
        "catalog_available": True,
        "capability_snapshot_hash": "smoke-capabilities-001",
        "trusted_strategy_classes": [],
        "cost_provenance": "modeled",
        "minimum_oos_trades": 30,
    }


def _candidate(statement: str, signal: str, *, inspired: bool = True,
               candidate_class: str = "testable_now") -> dict:
    return {
        "statement": statement,
        "mechanism": "fixed fixture mechanism; the referee must adjudicate it",
        "scope": "isolated fixture market",
        "horizon": "one daily bar",
        "strategy_class": "fixture-signal-family",
        "candidate_class": candidate_class,
        "required_series": ["signal_a", "trade_a"],
        "inspired_by": (["smoke-cross-family-mechanism-001"] if inspired else []),
        "boundaries": ["fixture discovery epoch only"],
        "falsifier": "the out-of-sample return and robustness gates do not hold",
        "spec": {
            "signal": signal,
            "trade_series": "trade_a",
            "position_map": "sign",
        },
    }


def _fixed_population() -> list[dict]:
    valid_signal = "sign(signal_a)"
    return [
        _candidate(
            "A fixed signal has a measurable next-day return relationship.",
            valid_signal,
        ),
        # Same executable behavior, different prose: the real normalizer must charge this
        # search slot but drop it at semantic uniqueness.
        _candidate(
            "The same fixed signal is restated with different prose.",
            valid_signal,
        ),
        _candidate(
            "A malformed fixture formula should not execute.",
            "rank(signal_a)",
        ),
        _candidate(
            "An ungrounded fixture candidate should not execute.",
            "zscore(signal_a, 20)",
            inspired=False,
        ),
    ]


def _fixed_generation_call(role: str, _messages: list[dict], **_kwargs):
    """The normal synthesize JSON-call seam, with no provider or cache access."""
    if role != "synthesizer":
        raise SmokeFailure(f"unexpected live-generation role: {role}")
    response = llm.LLMResponse(
        text=json.dumps({"candidates": _fixed_population()}),
        model="smoke-fixed-generator",
        in_tokens=0,
        out_tokens=0,
        cost_usd=0.0,
        elapsed_s=0.0,
        cached=False,
    )
    return {"candidates": _fixed_population()}, response, 1


def _fixture_bundle(start: str, end: str, *, seed: int, provenance: str) -> DataBundle:
    """Build a deterministic causal signal/price bundle for one isolated epoch."""
    index = pd.date_range(start, end, freq="D", tz="UTC")
    rng = np.random.default_rng(seed)
    raw = np.zeros(len(index), dtype=float)
    for i in range(1, len(raw)):
        raw[i] = 0.82 * raw[i - 1] + rng.normal(0.0, 1.0)
    signal = (raw - raw.mean()) / (raw.std(ddof=1) or 1.0)

    # At t+1, the return contains only the already-observed signal at t plus fixed noise.
    # The formulaic executor applies its own one-bar lag, so this is causal by construction.
    log_returns = np.zeros(len(index), dtype=float)
    log_returns[1:] = 0.0024 * signal[:-1] + rng.normal(0.0, 0.006, len(index) - 1)
    price = 100.0 * np.exp(np.cumsum(log_returns))
    return DataBundle(
        requested_window=(start, end),
        series={
            "signal_a": Series("signal_a", pd.Series(signal, index=index), provenance, "z"),
            "trade_a": Series("trade_a", pd.Series(price, index=index), provenance, "price"),
        },
    )


def _reserve(*, adequate: bool) -> dict:
    return {
        "reserve_id": "smoke-reserve-20260711",
        "epochs": [{
            "epoch_id": "smoke-reserve-epoch-a",
            "start": RESERVE_WINDOW[0],
            "end": RESERVE_WINDOW[1],
            "data_domains": [RESERVE_DOMAIN],
            # confirmation._restrict_bundle uses this as a strict series allowlist.
            "datasets": ["signal_a", "trade_a"],
            # The full-window confirmation power contract now uses daily cadence and HAC n_eff.
            "min_effective_obs": 12_000 if adequate else 29,
        }],
    }


def _path_map(root: Path) -> dict[str, Path]:
    reports = root / "reports"
    archives = root / "archives"
    return {
        "ROOT": root,
        "BRAIN_HOME": root / ".brain",
        "BRAINSTORE_DB": root / ".brainstore" / "atoms.db",
        "ARCHIVES": archives,
        "DREAM_ARCHIVES": archives / "dreams",
        "SYNTHESIS_ARCHIVES": archives / "syntheses",
        "INBOX": root / "inbox",
        "REPORTS": reports,
        "AUDIT": reports / "audit",
        "RECEIPTS": reports / "receipts",
        "DATA_CACHE": root / ".data_cache",
        "HOLDOUT_DIR": root / ".holdout",
        "LLM_CACHE_DIR": root / ".llm_cache",
        "DECISIONS_LOG": root / "decisions.jsonl",
        "PRINCIPLES_LOG": root / "principles.jsonl",
        "PRINCIPLES_PROPOSED": reports / "principles_proposed.jsonl",
        "PROPOSALS_LOG": reports / "principles_proposed.jsonl",
        "REVIEW_QUEUE": root / "review_queue.jsonl",
        "DATA_REQUESTS": root / "data_requests.jsonl",
        "PROCESSED_PAPERS": root / "processed_papers.json",
        "DREAM_RUNS": root / "dream_runs.jsonl",
        "RUNS_LOG": root / "runs.jsonl",
        "CORPUS_EPOCH_MANIFEST": root / "corpus_epoch.json",
        "FAILED_PAPERS": root / "failed_papers.jsonl",
        "PROGRESS_JSON": root / "dashboard" / "progress.json",
        "ANALYSIS_INDEX": reports / "analysis_index.jsonl",
        "TRACES": reports / "traces.jsonl",
        "FIDELITY_REJECTIONS": reports / "fidelity_rejections.jsonl",
        "CONCEPTS": reports / "concepts.jsonl",
        "CORPUS_GRAPH": reports / "corpus_graph.jsonl",
        "CORPUS_JSON": root / "dashboard" / "corpus.json",
        "SYNTHESIS_RUNS": root / "synthesis_runs.jsonl",
        "LIVE_JSON": root / "dashboard" / "live.json",
        "MODULES": root / "modules",
        "AUTO_MODULES": root / "modules" / "_auto",
        "DATA_DIR": root / "data",
        "PMA_VENV_PY": root / ".nonexistent",
    }


@contextmanager
def _isolated_store(root: Path, reserve: dict) -> Iterator[None]:
    """Redirect every mutable Penrose path used by the composed subsystems."""
    path_map = _path_map(root)
    old_paths = {name: getattr(config, name) for name in path_map}
    old_reserve = config.CONFIRMATION_RESERVE
    old_controls = {
        "BOOTSTRAP": copy.deepcopy(config.BOOTSTRAP),
        "PERMUTATION": copy.deepcopy(config.PERMUTATION),
        "REGIME_FRAGILITY": copy.deepcopy(config.REGIME_FRAGILITY),
        "CPCV": copy.deepcopy(config.CPCV),
    }
    old_ledger = p7_backtest.LEDGER
    old_holdout_lock = p7_backtest.HOLDOUT_LOCK
    try:
        for name, path in path_map.items():
            setattr(config, name, path)
        config.CONFIRMATION_RESERVE = reserve
        # Keep the smoke quick while retaining the real seeded robustness gates.
        config.BOOTSTRAP = {"n_boot": 250, "ci": 0.90, "block": None, "seed": 7}
        config.PERMUTATION = {"n_perm": 250, "seed": 7}
        config.REGIME_FRAGILITY = {"n_perm": 100, "p_kill": 0.05, "seed": 7}
        config.CPCV = {**config.CPCV, "n_groups": 6, "max_combos": 50, "seed": 7}
        p7_backtest.LEDGER = root / "backtest_ledger.tsv"
        p7_backtest.HOLDOUT_LOCK = config.HOLDOUT_DIR / "burned"
        root.mkdir(parents=True, exist_ok=True)
        yield
    finally:
        for name, value in old_paths.items():
            setattr(config, name, value)
        config.CONFIRMATION_RESERVE = old_reserve
        for name, value in old_controls.items():
            setattr(config, name, value)
        p7_backtest.LEDGER = old_ledger
        p7_backtest.HOLDOUT_LOCK = old_holdout_lock


@contextmanager
def _generative_layer_enabled() -> Iterator[None]:
    """Enable generation for this smoke only, restoring env and flag in ``finally``."""
    old_env = os.environ.get("PENROSE_GENERATIVE_LAYER")
    old_flag = config.GENERATIVE_LAYER_ENABLED
    os.environ["PENROSE_GENERATIVE_LAYER"] = "1"
    config.GENERATIVE_LAYER_ENABLED = True
    try:
        yield
    finally:
        config.GENERATIVE_LAYER_ENABLED = old_flag
        if old_env is None:
            os.environ.pop("PENROSE_GENERATIVE_LAYER", None)
        else:
            os.environ["PENROSE_GENERATIVE_LAYER"] = old_env


def _write_fixture_decisions() -> None:
    """Seed three isolated structural observations so real distillation has evidence to propose."""
    rows = []
    for i in range(1, 4):
        rows.append({
            "decision_id": f"smoke-fixture-kill-{i}",
            "claim_id": f"smoke-fixture-claim-{i}",
            "source_id": f"smoke-fixture-source-{i}",
            "statement": "A fixture structural signal failed alignment.",
            "domain": "smoke-fixture",
            "verdict": "kill",
            "kill_reason": "no_signal_alignment",
            "rationale": "fixed historical fixture evidence",
            "metrics": {"power_sufficient": True, "n_oos": 120},
            "logged_at": "2026-01-01T00:00:00+00:00",
            "run_id": f"smoke-fixture-run-{i}",
        })
    config.DECISIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    config.DECISIONS_LOG.write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                                                for row in rows))
    # A non-empty approved ledger makes the byte-identity assertion meaningful.
    config.PRINCIPLES_LOG.write_bytes(
        b'{"principle_id":"smoke-approved-sentinel","status":"approved"}\n'
    )


def _tree_digest(path: Path) -> tuple:
    if not path.exists():
        return ()
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    return tuple(
        (str(item.relative_to(path if path.is_dir() else path.parent)),
         hashlib.sha256(item.read_bytes()).hexdigest())
        for item in files
    )


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _p9_args(proposal_id: str):
    return type("SmokeP9Args", (), {
        "id": proposal_id,
        "idx": None,
        "approver": "smoke-human",
        "reason": "deterministic isolated P9 smoke approval",
    })()


def _run_in_root(root: Path, *, reserve_adequate: bool) -> dict:
    reserve = _reserve(adequate=reserve_adequate)
    discovery_bundle = _fixture_bundle(
        *DISCOVERY_WINDOW, seed=20260711, provenance="fixture-discovery")
    reserve_bundle = _fixture_bundle(
        *RESERVE_WINDOW, seed=20260712, provenance="fixture-reserve")
    generation_modes: list[str | None] = []
    confirmation_fetches: list[tuple[str, str]] = []

    with _isolated_store(root, reserve), _generative_layer_enabled():
        _write_fixture_decisions()
        config.CORPUS_EPOCH_MANIFEST.write_text(json.dumps({
            "active_epoch_id": "smoke-discovery-epoch-20260711",
            "kind": "fixture",
            "confirmation_reserve_id": reserve["reserve_id"],
        }, sort_keys=True) + "\n")

        old_generation_call = synthesize._call_generation_json
        old_seed = synthesize._generation_seed
        old_build_files = synthesize.build_files
        old_capabilities = synthesize.capability_manifest
        old_run_source = pipeline_run.run_source
        old_sanitize = pipeline_run.p1_ingest.sanitize
        old_fetch_bundle = data_client.fetch_bundle

        def isolated_run_source(paper_path, *args, **kwargs):
            source_type = kwargs.get("source_type", "external_source")
            # The confirmation subsystem intentionally reuses the frozen source.md. Give each
            # real run a distinct source identity so the normal idempotency ledger cannot mistake
            # confirmation for a duplicate discovery run.
            prior_sanitize = pipeline_run.p1_ingest.sanitize

            def smoke_sanitize(path, source_id=None):
                return prior_sanitize(path, source_id=source_id or f"smoke-{source_type}")

            pipeline_run.p1_ingest.sanitize = smoke_sanitize
            try:
                if source_type == "synthesized_hypothesis":
                    runtime_context = kwargs.get("context")
                    generation_modes.append(
                        runtime_context.holdout.mode if runtime_context is not None else None)
                    kwargs["bundle_override"] = discovery_bundle
                # Both discovery and confirmation use the real pipeline, but its LLM seam is
                # explicitly disabled here. The synthesizer itself is patched only at generation.
                kwargs["use_llm"] = False
                return old_run_source(paper_path, *args, **kwargs)
            finally:
                pipeline_run.p1_ingest.sanitize = prior_sanitize

        def smoke_fetch_bundle(*, start, end, access):
            confirmation_fetches.append((str(start), str(end)))
            return reserve_bundle

        try:
            synthesize._call_generation_json = _fixed_generation_call
            synthesize._generation_seed = lambda _run_id: GENERATION_SEED
            synthesize.build_files = lambda: _fixture_graph()
            synthesize.capability_manifest = lambda: _fixture_capabilities()
            pipeline_run.run_source = isolated_run_source
            data_client.fetch_bundle = smoke_fetch_bundle

            manifest = synthesize.run_synthesis(n=4, generate_only=False, run_id=RUN_ID)
            normalized = _read_jsonl(Path(manifest["artifact_dir"]) / "candidates.normalized.jsonl")
            discovery_decisions = list((manifest.get("pipeline_run") or {}).get("decisions") or [])
            shortlist = json.loads(
                (Path(manifest["artifact_dir"]) / "confirmation_shortlist.json").read_text()
            )
            shortlist_ids = {
                row["claim_id"] for row in shortlist["candidates"] if row.get("shortlisted")
            }

            funnel = manifest["generation_funnel"]
            _check(funnel.get("reconciles") is True
                   and funnel.get("final_survivors", 0) + funnel.get("cumulative_drops", 0)
                   == funnel.get("emitted", -1),
                   "generation funnel reconciles emitted slots")
            _check(funnel.get("over_budget") is False, "generation funnel is not over budget")
            _check(generation_modes and all(mode == "readonly" for mode in generation_modes),
                   "discovery execution ran with explicit read-only holdout authority")
            _check(not list((config.HOLDOUT_DIR / "locks").glob("*")),
                   "discovery execution did not burn a holdout lock")

            by_claim = {row.get("claim_id"): row for row in discovery_decisions}
            admitted_ids = {row["claim_id"] for row in normalized if row.get("admitted")}
            discovery_survivors = [by_claim[cid] for cid in sorted(admitted_ids) if cid in by_claim
                                   and by_claim[cid].get("verdict") in {"watch", "research-supported"}]
            _check(bool(shortlist_ids), "discovery produced at least one shortlisted survivor")
            _check(all(row.get("verdict") == "watch" for row in discovery_survivors),
                   "every generated discovery survivor is capped at watch before confirmation")
            _check(shortlist_ids == {row["claim_id"] for row in shortlist["candidates"]
                                    if row.get("discovery_verdict") == "watch"},
                   "shortlist is frozen by the real watch-only rule")

            confirmation_result = confirmation.confirm_run(RUN_ID)
            _check(os.environ.get("PENROSE_HOLDOUT_MODE") is None,
                   "composed discovery left no process-global holdout mode")
            if reserve_adequate:
                _check(confirmation_result.get("status") == "complete",
                       "adequate reserve completes confirmation")
                candidate_results = confirmation_result.get("candidate_results") or []
                confirmed_claims = {
                    str(item["claim_id"]).split("-confirm-", 1)[0] for item in candidate_results
                }
                epoch_ids = [item.get("epoch_id") for item in candidate_results]
                _check(confirmed_claims == shortlist_ids,
                       "confirmation touches shortlisted claims only")
                _check(len(epoch_ids) == len(set(epoch_ids)) == len(candidate_results)
                       and all(item.get("epoch_id") == reserve["epochs"][0]["epoch_id"]
                               for item in candidate_results),
                       "each confirmed claim uses a distinct reserve epoch")
                _check(all(item.get("epoch_id") in {
                    epoch["epoch_id"] for epoch in reserve["epochs"]
                } for item in candidate_results), "confirmed epochs are reserved epochs")
                _check(len(confirmation_fetches) == len(shortlist_ids)
                       and set(confirmation_fetches) == {
                           RESERVE_WINDOW,
                       }, "confirmation loads only the shortlisted reserve window")
            else:
                _check(confirmation_result.get("status") == "cannot_confirm",
                       "inadequate reserve yields cannot_confirm")
                _check(not confirmation_result.get("candidate_results"),
                       "inadequate reserve runs no confirmation claim")
                _check(not confirmation_fetches, "inadequate reserve does not load reserve data")
                _check(all(row.get("verdict") != "research-supported"
                           for row in discovery_decisions),
                       "inadequate reserve graduates nothing past watch")

            final_funnel = synthesize.build_generation_funnel(
                manifest,
                normalized,
                discovery_decisions=discovery_decisions,
                shortlist=shortlist,
                confirmation_results=confirmation_result,
            )
            _check(final_funnel.get("reconciles") is True
                   and final_funnel.get("final_survivors", 0) + final_funnel.get("cumulative_drops", 0)
                   == final_funnel.get("emitted", -1),
                   "full funnel reconciles through confirmation")
            manifest["generation_funnel"] = final_funnel
            manifest = synthesize._append_run_manifest(manifest)

            approved_principles_before = config.PRINCIPLES_LOG.read_bytes()
            approved_brain_before = (_tree_digest(config.BRAIN_HOME),
                                     _tree_digest(config.BRAINSTORE_DB))
            distilled = learning.persist_distilled_proposals(
                decisions_path=config.DECISIONS_LOG,
                analysis_path=config.ANALYSIS_INDEX,
            )
            proposal_rows = proposals.read_proposals()
            _check(distilled.get("status") == "proposed" and proposal_rows
                   and all(row.get("status") == "proposed" for row in proposal_rows),
                   "distillation writes proposed-only evidence")
            _check(config.PRINCIPLES_LOG.read_bytes() == approved_principles_before
                   and (_tree_digest(config.BRAIN_HOME), _tree_digest(config.BRAINSTORE_DB))
                   == approved_brain_before,
                   "distillation leaves approved brain and principles ledger byte-unchanged")

            pending = [row for row in _read_jsonl(config.REVIEW_QUEUE)
                       if row.get("type") == "decision" and row.get("status") == "pending"]
            _check(bool(pending), "P9 has a pending decision proposal")
            p9_row = pending[0]
            proposal_id = str(p9_row.get("proposal_id") or p9_row.get("decision_id"))
            _check(proposal_id and not any(
                row.get("proposal_id") == proposal_id and row.get("status") == "approved"
                for row in _read_jsonl(config.REVIEW_QUEUE)
            ), "nothing is auto-approved before P9")
            args = _p9_args(proposal_id)
            with redirect_stdout(io.StringIO()) as listed:
                p9_review.cmd_list(None)
            with redirect_stdout(io.StringIO()) as shown:
                p9_review.cmd_show(args)
            shown_row = json.loads(shown.getvalue())
            _check(proposal_id in listed.getvalue() and shown_row.get("proposal_id") == proposal_id,
                   "P9 lists and shows the proposal by stable ID")
            with redirect_stdout(io.StringIO()):
                p9_review.cmd_approve(args)
            queue_after = _read_jsonl(config.REVIEW_QUEUE)
            approved_count = sum(
                row.get("proposal_id") == proposal_id and row.get("status") == "approved"
                for row in queue_after
            )
            _check(approved_count == 1, "P9 approves exactly one proposal by stable ID")
            _check(BrainReader().get(slug("decision", str(p9_row["decision_id"]))) is not None,
                   "P9 writes only after explicit human approval")
            _check(config.PRINCIPLES_LOG.read_bytes() == approved_principles_before,
                   "explicit decision P9 does not silently alter the principles ledger")

            stage_counts = {
                stage["stage"]: stage["count"] for stage in final_funnel.get("stages", [])
            }
            summary = {
                "stage_counts": stage_counts,
                "watch_capped_count": sum(
                    row.get("verdict") == "watch" for row in discovery_survivors
                ),
                "confirmation_status": confirmation_result.get("status"),
                "proposals_proposed": sum(
                    row.get("status") == "proposed" for row in proposal_rows
                ),
                "approved_by_p9_count": approved_count,
            }
            # Keep the summary independent of the temporary directory name and wall-clock fields.
            print(json.dumps(summary, sort_keys=True))
            return summary
        finally:
            synthesize._call_generation_json = old_generation_call
            synthesize._generation_seed = old_seed
            synthesize.build_files = old_build_files
            synthesize.capability_manifest = old_capabilities
            pipeline_run.run_source = old_run_source
            pipeline_run.p1_ingest.sanitize = old_sanitize
            data_client.fetch_bundle = old_fetch_bundle
            # Make the restoration invariant visible even if a composed subsystem raised.
            _check(os.environ.get("PENROSE_GENERATIVE_LAYER") == "1"
                   and config.GENERATIVE_LAYER_ENABLED is True,
                   "generative layer remains enabled only inside isolated scope")


def run_smoke(*, reserve_adequate: bool = True, inadequate_reserve: bool | None = None,
              root: str | Path | None = None) -> dict:
    """Run the smoke in a temporary root and return its deterministic summary.

    ``root`` is an optional test hook; production/default invocation always owns a fresh
    ``TemporaryDirectory``.  ``inadequate_reserve`` is a readable alias for tests and the CLI.
    """
    if inadequate_reserve is not None:
        reserve_adequate = not inadequate_reserve
    prior_env = os.environ.get("PENROSE_GENERATIVE_LAYER")
    prior_flag = config.GENERATIVE_LAYER_ENABLED
    try:
        if root is not None:
            return _run_in_root(Path(root), reserve_adequate=reserve_adequate)
        with tempfile.TemporaryDirectory(prefix="penrose-generative-smoke-") as td:
            return _run_in_root(Path(td), reserve_adequate=reserve_adequate)
    finally:
        _check(
            os.environ.get("PENROSE_GENERATIVE_LAYER") == prior_env
            and config.GENERATIVE_LAYER_ENABLED is prior_flag,
            "generative layer env and config flag are restored after the smoke",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inadequate-reserve",
        action="store_true",
        help="exercise the honest cannot_confirm path instead of the adequate reserve path",
    )
    args = parser.parse_args(argv)
    try:
        run_smoke(reserve_adequate=not args.inadequate_reserve)
    except Exception as exc:  # noqa: BLE001 - CLI must fail cleanly with one smoke status line
        print(f"SMOKE FAIL: {type(exc).__name__}: {exc}")
        return 1
    print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
