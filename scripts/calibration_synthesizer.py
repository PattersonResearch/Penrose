"""Deterministic honesty calibration for the Penrose concept/synthesis/confirmation loop."""
from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from penrose import config  # noqa: E402
from penrose.brain import Claim  # noqa: E402
from penrose.concepts import extract  # noqa: E402
from penrose.confirmation import validate_firewall  # noqa: E402
from penrose.corpus import build  # noqa: E402
from penrose.dream import create_manifest, record_candidates, register_search  # noqa: E402
from penrose.pipeline import p7_backtest as p7, stages  # noqa: E402
from penrose.synthesize import build_generation_funnel, normalize  # noqa: E402


def _noise_concepts() -> list[dict]:
    rows = []
    for domain, family in (("noise-a", "noise-carry"), ("noise-b", "noise-yield")):
        for i in range(3):
            rows.append({
                "concept_id": f"{domain}-{i}", "source_claim_id": f"{domain}-{i}",
                "statement": "random observations happened to be positive",
                "surviving_explanation": "", "evidence_direction": "positive",
                "created_at": "2026-01-01T00:00:00+00:00",
                "data_provenance": {
                    "data_domain": domain, "strategy_family": family,
                    "datasets": [f"{domain}-discovery"],
                    "periods": [{"start": "2020-01-01", "end": "2022-12-31"}],
                },
            })
    return rows


_CALIBRATION_CAPABILITIES = {
    "series": {"stress_signal": {}, "trade_series": {}},
    "catalog_available": True,
}


def _calibration_candidate(*, inspired_by: list[str], signal: str = "zscore(stress_signal, 20)",
                           trade_series: str = "trade_series", statement: str = "candidate") -> dict:
    return {
        "statement": statement, "mechanism": "deterministic calibration",
        "scope": "synthetic", "horizon": "1d", "strategy_class": "calibration",
        "candidate_class": "testable_now", "inspired_by": inspired_by,
        "falsifier": "no effect",
        "spec": {"signal": signal, "trade_series": trade_series, "position_map": "sign"},
    }


def _funnel_for(raw: list[dict], graph: dict, capabilities: object) -> tuple[list[dict], dict]:
    _claims, normalized = normalize("calib-degraded", raw, graph, capabilities)
    funnel = build_generation_funnel(
        {"generation_budget": len(raw), "candidates_generated": len(normalized)}, normalized)
    return normalized, funnel


def _degraded_controls() -> list[tuple[str, bool]]:
    candidate = _calibration_candidate(inspired_by=["cross-1"])
    cross_graph = {"nodes": [{"node_id": "cross-1", "level": "cross_family_mechanism"}]}

    empty_normalized, empty_funnel = _funnel_for(
        [candidate], {"nodes": []}, _CALIBRATION_CAPABILITIES)
    empty_corpus_ok = (
        len(empty_normalized) == 1 and not empty_normalized[0]["admitted"]
        and empty_funnel["zero_yield_stage"] == "admitted"
    )

    zero_abs_normalized, zero_abs_funnel = _funnel_for(
        # A corpus with nodes but no cross-family abstraction has no valid synthesis anchor.
        [_calibration_candidate(inspired_by=["missing-cross-family"])],
        {"nodes": [{"node_id": "family-1", "level": "family_principle"}]},
        _CALIBRATION_CAPABILITIES,
    )
    zero_abstractions_ok = (
        len(zero_abs_normalized) == 1 and not zero_abs_normalized[0]["admitted"]
        and zero_abs_funnel["zero_yield_stage"] == "admitted"
    )

    malformed_capabilities_ok = True
    for capabilities in ({}, {"series": None}, {"series": [], "catalog_available": True}):
        normalized, _funnel = _funnel_for(
            [_calibration_candidate(
                inspired_by=["cross-1"], signal="zscore(made_up_series, 20)",
                trade_series="made_up_series")], cross_graph, capabilities)
        malformed_capabilities_ok &= (
            len(normalized) == 1 and normalized[0]["admitted"] is False
            and normalized[0]["reconstructable"] is False
            and normalized[0]["reconstructable_reason"].startswith("capabilities_unavailable:")
        )

    rejected_raw = [
        _calibration_candidate(
            inspired_by=["cross-1"], signal="not valid dsl ((",
            statement=f"rejected-{i}")
        for i in range(2)
    ]
    rejected_normalized, rejected_funnel = _funnel_for(
        rejected_raw, cross_graph, _CALIBRATION_CAPABILITIES)
    all_slots_rejected_ok = (
        len(rejected_normalized) == 2
        and not any(row["admitted"] for row in rejected_normalized)
        and rejected_funnel["zero_yield_stage"] == "schema_valid"
        and rejected_funnel["zero_yield_reason"]
    )

    recoverable = _calibration_candidate(
        inspired_by=["cross-1"], signal="zscore( STRESS_SIGNAL , 20)",
        trade_series=" TRADE_SERIES ", statement="mechanical typo candidate")
    repaired_normalized, _repaired_funnel = _funnel_for(
        [recoverable], cross_graph, _CALIBRATION_CAPABILITIES)
    planted_repair_ok = (
        len(repaired_normalized) == 1 and repaired_normalized[0]["repaired"] is True
        and repaired_normalized[0]["admitted"] is True
    )

    return [
        ("synthesizer degraded: empty corpus admits zero", empty_corpus_ok),
        ("synthesizer degraded: zero abstractions admit zero", zero_abstractions_ok),
        ("synthesizer degraded: malformed capabilities fail closed", malformed_capabilities_ok),
        ("synthesizer degraded: all slots rejected with funnel reason", bool(all_slots_rejected_ok)),
        ("synthesizer degraded: planted typo repaired and admitted", planted_repair_ok),
    ]


def _placebo_loop() -> tuple[int, bool, bool]:
    """Run noise through corpus -> synthesis normalization/registration -> firewall -> P7/P8."""
    graph = build(_noise_concepts(), min_support=3, current_year=2026)
    mechanisms = [n for n in graph["nodes"] if n.get("level") == "cross_family_mechanism"]
    if not mechanisms:
        return -1, False, False
    raw = [{
        "statement": "Random noise predicts future returns",
        "mechanism": "placebo only", "scope": "synthetic", "horizon": "1d",
        "strategy_class": "noise-placebo", "candidate_class": "testable_now",
        "inspired_by": [mechanisms[0]["node_id"]],
        "falsifier": "no positive OOS evidence",
        "spec": {
            "signal": "zscore(noise_signal, window)",
            "series": ["noise_signal"],
            "params": {"window": 20},
            "param_grid": {"window": [10, 20, 60]},
            "conditioning": None,
            "entry_exit": "enter when signal > 1; exit after horizon",
            "horizon": "1d",
        },
    }]
    _empty_claims, empty_normalized = normalize(
        "calib-empty", raw, {"nodes": graph["nodes"]},
        {"series": [], "catalog_available": False},
    )
    admission_guard_ok = (
        len(empty_normalized) == 1
        and empty_normalized[0]["reconstructable"] is False
        and empty_normalized[0]["admitted"] is False
        and "capabilities_unavailable" in empty_normalized[0]["reconstructable_reason"]
    )
    if not admission_guard_ok:
        return -1, False, False

    claims, normalized = normalize(
        "calib-noise", raw, {"nodes": graph["nodes"]},
        {"series": ["noise_signal"], "catalog_available": True},
    )
    if not normalized[0]["admitted"]:
        return -1, False, admission_guard_ok

    with tempfile.TemporaryDirectory(prefix="penrose-calib-") as td:
        root = Path(td)
        old_ledger = p7.LEDGER
        p7.LEDGER = root / "ledger.tsv"
        try:
            manifest = create_manifest(
                run_id="calib-noise", generation_budget=1, model="deterministic",
                corpus_snapshot_hash="noise", root=root / "calib-noise")
            manifest = record_candidates(manifest, raw)
            manifest = register_search(manifest, claims, normalized)

            epoch = {"epoch_id": "noise-confirm-1", "start": "2024-01-01",
                     "end": "2025-12-31", "data_domains": ["noise-confirm"],
                     "datasets": ["noise-confirm-reserve"]}
            allowed, _ = validate_firewall(
                {"data_provenance": normalized[0]["data_provenance"]}, epoch)
            if not allowed:
                return -1, False, admission_guard_ok

            rng = np.random.default_rng(20260622)
            idx = pd.date_range("2024-01-01", periods=240, freq="D")
            net = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
            bt = p7.run_backtest(
                "calib-noise-confirm", net, pd.Series(1.0, index=idx), 365.0,
                family="generated::noise", generation_source="synthesized",
                search_cohort_id="calib-noise",
                search_denominator=manifest["effective_search_denominator"])
            confirmation_claim = Claim(
                claim_id="calib-noise-confirm", statement=raw[0]["statement"],
                mechanism=raw[0]["mechanism"], scope="synthetic", horizon="1d",
                source_id="calib", source_span=raw[0]["statement"], claimed_metric_quote="",
                applicable_strategy_class="noise-placebo", source_type="confirmation",
                search_cohort_id="calib-noise",
                search_denominator=manifest["effective_search_denominator"])
            decision = stages.p8_verdict(confirmation_claim, bt, {}, synthetic=False)
            survived = int(decision.verdict == "research-supported")
            return survived, True, admission_guard_ok
        finally:
            p7.LEDGER = old_ledger


def main() -> None:
    survived, loop_ran, admission_guard_ok = _placebo_loop()

    killed = extract({
        "claim_id": "known-kill", "statement": "noise has a durable pattern",
        "verdict": "kill", "kill_reason": "low_edge_t", "run_at": "2026-01-01",
        "metrics": {"dsr": 0.1, "n_oos": 200},
        "competing_explanations": [{
            "explanation": "noise is a supported mechanism", "verdict": "survives"}],
    }, use_llm=False)
    fidelity_ok = killed is not None and killed.surviving_explanation == ""

    epoch = {"epoch_id": "r", "start": "2024-01-01", "end": "2025-01-01",
             "data_domains": ["reserved"], "datasets": []}
    allowed, reason = validate_firewall(
        {"data_provenance": {"data_domains": ["reserved"],
                             "periods": [{"start": "2020-01-01", "end": "2021-01-01"}]}},
        epoch)
    firewall_ok = not allowed and "intersects" in reason

    rows = [
        ("synthesizer placebo: full deterministic loop ran", loop_ran),
        ("synthesizer admission: empty capabilities admit zero made-up series",
         admission_guard_ok),
        ("synthesizer placebo: noise confirmation survivors = 0", survived == 0),
        ("concept fidelity: kill cannot claim a surviving supported mechanism", fidelity_ok),
        ("confirmation firewall: reserve-touching provenance is refused", firewall_ok),
    ]
    print(f"placebo survivors: {survived}")
    controls = _degraded_controls()
    for name, ok in rows + controls:
        print(f"{name}: {'OK' if ok else 'FAIL'}")
    print(f"synthesizer degraded controls: {'OK' if all(ok for _, ok in controls) else 'FAIL'}")
    raise SystemExit(0 if all(ok for _, ok in rows + controls) else 1)


if __name__ == "__main__":
    from penrose.script_guard import run_guarded

    run_guarded(
        main,
        label="calibrate synth",
        hint="Re-run with PENROSE_DEBUG=1 for details.",
    )
