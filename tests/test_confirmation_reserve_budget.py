"""Reusable confirmation-reserve ledger and monotone deflation regressions."""
from __future__ import annotations

import json

import pandas as pd

from penrose import __version__, config
from penrose.data.contract import DataBundle, Series
from penrose.synthesize import SHORTLIST_RULE


def _epoch(*, max_tests=2):
    return {"epoch_id": "e1", "start": "2024-01-01", "end": "2024-12-31",
            "min_effective_obs": config.DSR_DECISION["min_oos_bars"], "max_tests": max_tests}


def _row(run_id, number, family, *, parent=None, spec=True):
    provenance = {"periods": [{"start": "2020-01-01", "end": "2021-01-01"}]}
    if parent:
        provenance["parent_claim_id"] = parent
    row = {"claim_id": f"{run_id}-c{number:03d}", "raw_hypothesis_id": f"raw-{number}",
           "raw": {"statement": f"candidate {number}", "strategy_class": family},
           "admitted": True, "data_provenance": provenance}
    if spec:
        row["pipeline_spec"] = {"claim_type": "formulaic_signal", "signal": f"price(sig{number})",
                                "trade_series": "trade", "position_map": "sign"}
    return row


def _archive(tmp_path, run_id, rows):
    root = tmp_path / "syntheses" / run_id
    root.mkdir(parents=True)
    # Migration: ledger fixtures use a frozen positive discovery effect instead of a reserve-derived floor.
    (root / "manifest.json").write_text(json.dumps({
        "status": "complete", "generation_budget": len(rows), "candidates_generated": len(rows),
        "dream_run_id": run_id, "synthesis_run_id": run_id, "source_type": "synthesized_hypothesis",
        "artifact_dir": str(root), "pipeline_run": {"decisions": [
            {"claim_id": row["claim_id"], "verdict": "watch", "holdout_sharpe": 2.0} for row in rows]},
    }))
    (root / "candidates.normalized.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    (root / "confirmation_shortlist.json").write_text(json.dumps({
        "schema_version": 1, "rule": SHORTLIST_RULE, "engine_version": __version__, "run_id": run_id,
        "candidates": [{"claim_id": row["claim_id"], "discovery_verdict": "watch",
                        "decision_id": None, "shortlisted": True} for row in rows],
        "decision_ids_consulted": [], "derived_post_hoc": False,
        "generated_at": "2026-07-21T00:00:00+00:00",
    }))
    (root / "source.md").write_text("# frozen synthesis")


def _configure(tmp_path, monkeypatch, *, max_tests=2):
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "reserve", "epochs": [_epoch(max_tests=max_tests)]})


def _bundle(start, end):
    n = 1600  # Ledger fixtures must clear the real pre-burn raw-N power gate.
    index = pd.date_range(start, periods=n, freq="D")
    return DataBundle({"reserve": Series("reserve", pd.Series(range(n), index=index), "test", "x")},
                      requested_window=(start, end))


def _successful_runner(monkeypatch, seen):
    from penrose.data import client
    from penrose.pipeline import confirmation_eval

    monkeypatch.setattr(client, "fetch_bundle", lambda start, end, **_kwargs: _bundle(start, end))

    # Migration: run_source stubbed the removed development pipeline; record evaluator denominators instead.
    def evaluate(claim, _bundle, _epoch, *, denominator, discovery_decision, context):
        seen.append(denominator)
        return {"status": "confirmed", "executed_spec": claim.data_provenance["formulaic_signal_spec"],
                "dsr": .99, "search_denominator": denominator}
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", evaluate)


def test_shared_epoch_charges_distinct_families_and_monotone_denominator(tmp_path, monkeypatch):
    from penrose.confirmation import confirmation_attempt_summary, confirm_run

    _configure(tmp_path, monkeypatch, max_tests=2)
    _archive(tmp_path, "shared", [_row("shared", 1, "family-a"), _row("shared", 2, "family-b")])
    seen = []
    _successful_runner(monkeypatch, seen)

    result = confirm_run("shared")
    summary = confirmation_attempt_summary(config.SYNTHESIS_ARCHIVES, _epoch(max_tests=2))

    assert result["status"] == "complete"
    assert len(result["candidate_results"]) == 2
    assert summary["attempts_used"] == summary["distinct_families_charged"] == 2
    assert summary["open"] is False
    assert seen == sorted(seen) and seen[1] >= seen[0] == 2
    assert [item["search_denominator"] for item in result["candidate_results"]] == seen
    # At a fixed observed return path, a larger trial count cannot raise DSR (equivalently,
    # it cannot lower the raw-Sharpe bar for survival).
    from penrose.stats import deflated_sharpe
    net = pd.Series([0.01, -0.004, 0.012, 0.003] * 10).to_numpy()
    assert deflated_sharpe(net, seen[1], 0.1) <= deflated_sharpe(net, seen[0], 0.1)


def test_same_mechanism_across_assets_each_charges_a_probe_not_one_family_slot(tmp_path, monkeypatch):
    """Anti-lottery-ticket (Fable+Sol): one mechanism run across many assets is many distinct
    lineages, each an independent shot at the blind window.  Capacity must charge per PROBE, not
    per mechanism-family label -- otherwise N cross-asset probes share one slot and the window
    never closes, letting a mechanism buy N tries at the same low bar for the price of one.
    """
    from penrose.confirmation import confirmation_attempt_summary, confirm_run

    _configure(tmp_path, monkeypatch, max_tests=2)
    # Three DISTINCT strategies (distinct lineages), same mechanism family "family-a" -- e.g.
    # momentum on three different assets. No parent -> each is its own lineage root.
    for name in ("asset1", "asset2", "asset3"):
        _archive(tmp_path, name, [_row(name, 1, "family-a")])
    seen = []
    _successful_runner(monkeypatch, seen)

    assert confirm_run("asset1")["status"] == "complete"
    assert confirm_run("asset2")["status"] == "complete"
    # The window's pre-declared breadth budget B=2 is now spent on TWO probes of the one mechanism;
    # a third same-family probe is refused. Under per-family-label counting it would pass (families
    # stays 1 < 2 forever) -- the exact undercharging hole this closes.
    assert confirm_run("asset3")["status"] == "reserve_epoch_exhausted"

    summary = confirmation_attempt_summary(config.SYNTHESIS_ARCHIVES, _epoch(max_tests=2))
    assert summary["distinct_lineages_charged"] == 2
    assert summary["distinct_families_charged"] == 1  # one mechanism, charged as two probes
    assert summary["open"] is False


def test_exact_retry_is_idempotent_and_post_slot_crash_is_charged(tmp_path, monkeypatch):
    from penrose.confirmation import confirmation_attempt_summary, confirm_run
    from penrose.data import client
    from penrose.pipeline import confirmation_eval

    _configure(tmp_path, monkeypatch, max_tests=2)
    _archive(tmp_path, "crash", [_row("crash", 1, "family-a")])
    monkeypatch.setattr(client, "fetch_bundle", lambda start, end, **_kwargs: _bundle(start, end))
    # Migration: evaluator failure, rather than pipeline failure, is the post-slot crash that must remain charged.
    monkeypatch.setattr(confirmation_eval, "confirmation_evaluate", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))

    first = confirm_run("crash")
    after_first = confirmation_attempt_summary(config.SYNTHESIS_ARCHIVES, _epoch(max_tests=2))
    second = confirm_run("crash")
    after_retry = confirmation_attempt_summary(config.SYNTHESIS_ARCHIVES, _epoch(max_tests=2))

    assert first["status"] == "refused"
    assert second["status"] == "error"
    assert after_first["attempts_used"] == after_retry["attempts_used"] == 1


def test_pre_mint_refusal_consumes_nothing_and_lineage_is_one_test_per_epoch(tmp_path, monkeypatch):
    from penrose.confirmation import confirmation_attempt_summary, confirm_run

    _configure(tmp_path, monkeypatch, max_tests=3)
    _archive(tmp_path, "bad", [_row("bad", 1, "family-a", spec=False)])
    before = confirm_run("bad")
    assert before["status"] == "refused"
    assert confirmation_attempt_summary(config.SYNTHESIS_ARCHIVES, _epoch(max_tests=3))["attempts_used"] == 0

    _archive(tmp_path, "parent", [_row("parent", 1, "family-a", parent="lineage-1")])
    _archive(tmp_path, "child", [_row("child", 1, "family-b", parent="lineage-1")])
    seen = []
    _successful_runner(monkeypatch, seen)
    assert confirm_run("parent")["status"] == "complete"
    refused = confirm_run("child")
    assert refused["status"] == "lineage_already_tested_on_epoch"


def test_root_and_descendant_referencing_root_claim_id_cannot_split_lineage(tmp_path, monkeypatch):
    """§4 burn: an honest parent->child chain must NOT earn a second blind test on the same epoch.

    The root declares no parent (its lineage is its own claim_id); the descendant references the
    root by the root's real claim_id.  Before canonical lineage resolution these produced two
    different lineage strings and the child got a fresh test on the reserve data its lineage had
    already observed -- a proven split.  Both must now resolve to the root and the child refuse.
    """
    from penrose.confirmation import confirm_run

    _configure(tmp_path, monkeypatch, max_tests=5)
    # root: no parent field at all -> it is its own lineage root.
    _archive(tmp_path, "rootrun", [_row("rootrun", 1, "family-a")])
    # descendant in a LATER run, tuned after seeing the root's reserve result, pointing at the
    # root's frozen claim_id (the natural provenance chain -- no lying required).
    _archive(tmp_path, "childrun",
             [_row("childrun", 1, "family-a", parent="rootrun-c001")])
    seen = []
    _successful_runner(monkeypatch, seen)
    assert confirm_run("rootrun")["status"] == "complete"
    refused = confirm_run("childrun")
    assert refused["status"] == "lineage_already_tested_on_epoch"


def test_unrelated_strategies_in_one_family_stay_distinct_lineages(tmp_path, monkeypatch):
    """Canonical lineage keys a root on its claim_id, not its family: two independent strategies
    in the same family are distinct lineages and may each test the epoch (the family denominator,
    not the lineage rule, is what penalises them)."""
    from penrose.confirmation import confirm_run

    _configure(tmp_path, monkeypatch, max_tests=5)
    _archive(tmp_path, "alpha", [_row("alpha", 1, "family-a")])
    _archive(tmp_path, "beta", [_row("beta", 1, "family-a")])
    seen = []
    _successful_runner(monkeypatch, seen)
    assert confirm_run("alpha")["status"] == "complete"
    assert confirm_run("beta")["status"] == "complete"


def test_budget_exhaustion_refuses_new_family(tmp_path, monkeypatch):
    from penrose.confirmation import confirm_run

    _configure(tmp_path, monkeypatch, max_tests=2)
    for name, family in (("one", "family-a"), ("two", "family-b"), ("three", "family-c")):
        _archive(tmp_path, name, [_row(name, 1, family)])
    seen = []
    _successful_runner(monkeypatch, seen)

    assert confirm_run("one")["status"] == "complete"
    assert confirm_run("two")["status"] == "complete"
    assert confirm_run("three")["status"] == "reserve_epoch_exhausted"


def test_partial_run_confirms_others_when_a_later_lineage_exhausts_the_budget(tmp_path, monkeypatch):
    """A single lineage that exhausts the reserve budget must not block a run's OTHER
    confirmable candidates. The run returns 'partial' (not a whole-run terminal), the
    confirmed candidates are durably checkpointed, no immutable confirmation.json is frozen,
    and a re-run resumes the confirmed candidates from cache without re-burning."""
    from penrose.confirmation import confirm_run

    _configure(tmp_path, monkeypatch, max_tests=2)
    # One run, three distinct-family (distinct-lineage) candidates; pre-declared breadth B=2.
    _archive(tmp_path, "mixed", [
        _row("mixed", 1, "family-a"),
        _row("mixed", 2, "family-b"),
        _row("mixed", 3, "family-c"),
    ])
    seen = []
    _successful_runner(monkeypatch, seen)

    result = confirm_run("mixed")

    assert result["status"] == "partial"
    confirmed = [r for r in result["candidate_results"] if not r.get("unattempted")]
    unattempted = [r for r in result["candidate_results"] if r.get("unattempted")]
    assert len(confirmed) == 2 and len(unattempted) == 1
    assert result["unattempted"] == [unattempted[0]["claim_id"]]
    assert unattempted[0]["status"] == "reserve_epoch_exhausted"
    # No immutable run-level confirmation.json is frozen while a candidate remains unattempted.
    assert not (config.SYNTHESIS_ARCHIVES / "mixed" / "confirmation.json").exists()

    # A re-run resumes the two confirmed candidates from their checkpoints (no re-evaluation /
    # no new burn) and still cannot attempt the exhausted lineage -> still 'partial'.
    seen_again = []
    _successful_runner(monkeypatch, seen_again)
    again = confirm_run("mixed")
    assert again["status"] == "partial"
    assert seen_again == []
    assert len([r for r in again["candidate_results"] if not r.get("unattempted")]) == 2
