"""Slice 5: Thresholdout observes confirmation but never adjudicates it."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from penrose import __version__, config
from penrose.confirmation import confirm_run
from penrose.data.contract import DataBundle, Series
from penrose.pipeline import adaptive_holdout, confirmation_eval
from penrose.synthesize import SHORTLIST_RULE


_RUN_ID = "adaptive-shadow"
_CLAIM_ID = f"{_RUN_ID}-c001"
_EPOCH_ID = "shadow-e1"


def _discovery_returns() -> list[float]:
    return [
        0.008 * math.sin(position * 0.71)
        + 0.003 * math.cos(position * 0.19)
        for position in range(500)
    ]


def _archive(base: Path, *, independence_contract: dict | None = None) -> Path:
    root = base / "syntheses" / _RUN_ID
    root.mkdir(parents=True)
    adaptive = {
        "declared_horizon_bars": 1,
        "discovery_net_returns": _discovery_returns(),
        "theta_star": 0.1,
    }
    if independence_contract is not None:
        adaptive["independence_contract"] = independence_contract
    spec = {
        "claim_type": "formulaic_signal",
        "signal": "price(sig)",
        "trade_series": "trade",
        "position_map": "sign",
        "confirmation_expected_direction": "positive",
        "adaptive_holdout": adaptive,
    }
    row = {
        "claim_id": _CLAIM_ID,
        "raw_hypothesis_id": "raw-adaptive-shadow",
        "raw": {
            "statement": "frozen adaptive shadow fixture",
            "strategy_class": "time_series",
        },
        "admitted": True,
        "pipeline_spec": spec,
        "data_provenance": {
            "periods": [{"start": "2020-01-01", "end": "2021-01-01"}],
        },
    }
    decision = {
        "claim_id": _CLAIM_ID,
        "verdict": "watch",
        "holdout_sharpe": 2.0,
    }
    manifest = {
        "status": "complete",
        "generation_budget": 2,
        "candidates_generated": 1,
        "dream_run_id": _RUN_ID,
        "synthesis_run_id": _RUN_ID,
        "source_type": "synthesized_hypothesis",
        "artifact_dir": str(root),
        "pipeline_run": {"decisions": [decision]},
    }
    shortlist = {
        "schema_version": 1,
        "rule": SHORTLIST_RULE,
        "engine_version": __version__,
        "run_id": _RUN_ID,
        "candidates": [{
            "claim_id": _CLAIM_ID,
            "discovery_verdict": "watch",
            "decision_id": None,
            "shortlisted": True,
        }],
        "decision_ids_consulted": [],
        "derived_post_hoc": False,
        "generated_at": "2026-07-28T00:00:00+00:00",
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "candidates.normalized.jsonl").write_text(json.dumps(row) + "\n")
    (root / "confirmation_shortlist.json").write_text(json.dumps(shortlist))
    (root / "source.md").write_text("# frozen adaptive shadow fixture")
    return root


def _epoch(*, shadow: bool | None, verdict_bearing: bool = False) -> dict:
    epoch = {
        "epoch_id": _EPOCH_ID,
        "start": "2024-01-01",
        "end": "2028-12-31",
        "min_effective_obs": config.DSR_DECISION["min_oos_bars"],
    }
    if shadow is not None:
        epoch.update({
            "adaptive_holdout_shadow": shadow,
            "adaptive_max_queries": 8,
            "adaptive_max_disagreements": 3,
            "adaptive_noise_sigma": 0.001,
            "bars_per_year": 252,
            "reserve_observations": 1600,
            "beta_v": 0.005,
            "delta_v": 0.000001,
            "T": 0.2,
            "margin": 0.05,
            "dependence_envelope": {
                "max_lag_bars": 1,
                "geometric_rate": 0.1,
            },
        })
    if verdict_bearing:
        epoch["adaptive_holdout_verdict_bearing"] = True
    return epoch


def _install_execution(
    monkeypatch,
    *,
    reserve_net: pd.Series | None = None,
    cluster_ids: list[str] | None = None,
) -> None:
    index = pd.date_range("2024-01-01", periods=1600, freq="D")
    if reserve_net is None:
        reserve_net = pd.Series(np.tile([0.012, -0.004], 800), index=index)

    class Module:
        def run(self, *_args):
            result = {
                "ok": True,
                "net": reserve_net.copy(),
                "bars_per_year": 252.0,
            }
            if cluster_ids is not None:
                result["adaptive_cluster_ids"] = list(cluster_ids)
            return result

    monkeypatch.setattr(
        confirmation_eval.formulaic_signal,
        "build_module",
        lambda *_args: Module(),
    )


def _run_confirmation(
    base: Path,
    monkeypatch,
    *,
    shadow: bool | None,
    verdict_bearing: bool = False,
    independence_contract: dict | None = None,
    periods: int = 1600,
) -> tuple[Path, dict]:
    from penrose.data import client as dataclient

    root = _archive(base, independence_contract=independence_contract)
    index = pd.date_range("2024-01-01", periods=periods, freq="D")
    bundle = DataBundle(
        series={
            "reserve": Series(
                "reserve",
                pd.Series(np.arange(periods), index=index),
                "fixture",
                "x",
            )
        },
        requested_window=("2024-01-01", "2028-12-31"),
    )
    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", base / "syntheses")
    monkeypatch.setattr(config, "ADAPTIVE_HOLDOUT_LEDGERS", base / "adaptive-ledgers")
    monkeypatch.setattr(config, "ADAPTIVE_HOLDOUT_SECRETS", base / "adaptive-secrets")
    monkeypatch.setattr(config, "CONFIRMATION_RESERVE", {
        "reserve_id": "adaptive-shadow-fixture",
        "epochs": [
            _epoch(
                shadow=shadow,
                verdict_bearing=verdict_bearing,
            )
        ],
    })
    monkeypatch.setattr(
        dataclient,
        "fetch_bundle",
        lambda **_kwargs: bundle,
    )
    return root, confirm_run(_RUN_ID)


def _files(root: Path, relative: str) -> dict[str, bytes]:
    directory = root / relative
    if not directory.exists():
        return {}
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_configured_shadow_is_logged_and_preserves_every_confirmation_byte(
    tmp_path,
    monkeypatch,
):
    _install_execution(monkeypatch)
    baseline_root, baseline = _run_confirmation(
        tmp_path / "baseline",
        monkeypatch,
        shadow=False,
    )
    shadow_root, shadowed = _run_confirmation(
        tmp_path / "shadowed",
        monkeypatch,
        shadow=True,
    )

    assert baseline["status"] == shadowed["status"] == "complete"
    baseline_record = baseline["candidate_results"][0]["confirmation_record"]
    shadow_record = shadowed["candidate_results"][0]["confirmation_record"]
    for field in ("status", "dsr", "psr"):
        assert baseline_record[field] == shadow_record[field]
    assert (baseline_root / "confirmation.json").read_bytes() == (
        shadow_root / "confirmation.json"
    ).read_bytes()
    assert _files(baseline_root, "confirmation_results") == _files(
        shadow_root, "confirmation_results"
    )
    assert _files(
        tmp_path / "baseline" / "syntheses",
        f"confirmation_attempts/{_EPOCH_ID}",
    ) == _files(
        tmp_path / "shadowed" / "syntheses",
        f"confirmation_attempts/{_EPOCH_ID}",
    )
    assert _files(baseline_root, "confirmation_locks") == _files(
        shadow_root, "confirmation_locks"
    )

    logs = _files(shadow_root, "adaptive_holdout_shadow")
    assert len(logs) == 1
    payload = json.loads(next(iter(logs.values())))
    transcript = payload["adaptive_holdout_shadow"]
    # The shadow observes and logs a valid transcript; its exact status
    # (consistent vs a one-sided reveal) is a property of this fixture's reserve
    # vs the frozen discovery reference, and either way the slice-5 invariants must
    # hold: observe-only (asserted byte-for-byte above), no raw reserve number leaks,
    # the released receipt shape matches the status, and the durable ledger reflects
    # exactly the one shadow query with a reveal_count consistent with the status.
    assert transcript["mode"] == "shadow"
    status = transcript["status"]
    assert status in {
        "consistent_with_reserve",
        "material_disagreement",
        "underpowered",
    }
    assert isinstance(transcript["would_have_agreed_with_one_shot_verdict"], bool)

    released = transcript["released_receipt"]
    if status == "consistent_with_reserve":
        # Consistent -> only the dev-side reference is released, never a reserve number.
        assert set(released) == {"T", "q_ref", "status", "test_id"}
        assert "noisy_q_h_diagnostic" not in released
    elif status == "material_disagreement":
        # A reveal releases ONLY the noised, coarse diagnostic (plus status/test_id) --
        # never the raw q_H, and not even the dev-side q_ref/T of the consistent path.
        assert set(released) == {"status", "test_id", "noisy_q_h_diagnostic"}
        assert released["noisy_q_h_diagnostic"] is not None

    # The RAW reserve statistic never leaves the mechanism: the internal field name
    # `q_H` must never be serialized. The lowercase `noisy_q_h_diagnostic` above is the
    # design-sanctioned NOISED value, not the raw one.
    serialized = json.dumps(payload, sort_keys=True)
    assert "q_H" not in serialized
    assert "raw_reserve" not in serialized

    ledger = adaptive_holdout.load_budget_ledger(_EPOCH_ID)
    assert ledger.query_count == 1
    assert ledger.reveal_count == (1 if status == "material_disagreement" else 0)


def test_shadow_failure_logs_unavailable_without_changing_confirmation(
    tmp_path,
    monkeypatch,
):
    _install_execution(monkeypatch)
    baseline_root, baseline = _run_confirmation(
        tmp_path / "baseline-failure",
        monkeypatch,
        shadow=False,
    )

    def fail_shadow(*_args, **_kwargs):
        raise RuntimeError("forced shadow failure")

    monkeypatch.setattr(adaptive_holdout, "thresholdout_query", fail_shadow)
    failed_root, failed = _run_confirmation(
        tmp_path / "failed-shadow",
        monkeypatch,
        shadow=True,
    )

    assert baseline["candidate_results"][0]["confirmation_record"] == (
        failed["candidate_results"][0]["confirmation_record"]
    )
    assert (baseline_root / "confirmation.json").read_bytes() == (
        failed_root / "confirmation.json"
    ).read_bytes()
    logs = _files(failed_root, "adaptive_holdout_shadow")
    payload = json.loads(next(iter(logs.values())))
    assert payload == {
        "adaptive_holdout_shadow": {
            "mode": "shadow",
            "status": "shadow_unavailable",
            "reason": "RuntimeError",
            "would_have_agreed_with_one_shot_verdict": None,
        }
    }


def test_unconfigured_epoch_is_a_clean_shadow_noop(tmp_path, monkeypatch):
    _install_execution(monkeypatch)
    root, result = _run_confirmation(
        tmp_path / "unconfigured",
        monkeypatch,
        shadow=None,
    )

    assert result["status"] == "complete"
    assert not (root / "adaptive_holdout_shadow").exists()
    assert not (tmp_path / "unconfigured" / "adaptive-ledgers").exists()
    assert not (tmp_path / "unconfigured" / "adaptive-secrets").exists()


def _iid_contract(count: int = 1600) -> dict:
    return {
        "class": "synthetic_iid",
        "validated": True,
        "unit": "synthetic_draw",
        "independent_unit_count": count,
        "validation_basis": "seeded fixture emits mutually independent draws",
    }


def _cluster_contract(count: int = 800) -> dict:
    return {
        "class": "independent_clusters",
        "validated": True,
        "cluster_unit": "entity_id",
        "independent_cluster_count": count,
        "validation_basis": "fixture has distinct independently generated entities",
    }


def test_slice6_synthetic_iid_is_verdict_bearing_via_released_transcript(
    tmp_path,
    monkeypatch,
):
    index = pd.date_range("2024-01-01", periods=1600, freq="D")
    _install_execution(
        monkeypatch,
        reserve_net=pd.Series(np.tile([0.012, 0.004], 800), index=index),
    )
    root, result = _run_confirmation(
        tmp_path / "iid",
        monkeypatch,
        shadow=True,
        verdict_bearing=True,
        independence_contract=_iid_contract(),
    )

    record = result["candidate_results"][0]["confirmation_record"]
    adaptive = record["adaptive_holdout"]
    assert record["status"] == "confirmed"
    assert adaptive["mode"] == "verdict_bearing"
    assert adaptive["independence_class"] == "synthetic_iid"
    assert adaptive["independent_N"] == 1600
    assert adaptive["released_receipt"]["status"] == "consistent_with_reserve"
    assert adaptive["released_interval"]["lower"] > adaptive["decision_threshold"]
    assert not (root / "adaptive_holdout_shadow").exists()
    serialized = json.dumps(record, sort_keys=True)
    assert "q_H" not in serialized
    assert "raw_reserve" not in serialized


def test_slice6_independent_clusters_uses_cluster_N_not_raw_bars(
    tmp_path,
    monkeypatch,
):
    # 2400 reserve bars grouped into 1200 two-bar entity clusters -- the independent-cluster N
    # (1200) must exceed the discovery power requirement so the candidate is verdict-bearing, and
    # must be counted in CLUSTERS, not the 2400 raw bars.
    periods = 2400
    n_clusters = 1200
    index = pd.date_range("2024-01-01", periods=periods, freq="D")
    cluster_ids = [
        f"entity-{position // 2}"
        for position in range(periods)
    ]
    _install_execution(
        monkeypatch,
        reserve_net=pd.Series(np.tile([0.012, 0.004], n_clusters), index=index),
        cluster_ids=cluster_ids,
    )
    _, result = _run_confirmation(
        tmp_path / "clusters",
        monkeypatch,
        shadow=True,
        verdict_bearing=True,
        independence_contract=_cluster_contract(count=n_clusters),
        periods=periods,
    )

    record = result["candidate_results"][0]["confirmation_record"]
    adaptive = record["adaptive_holdout"]
    assert record["evaluated_observations"] == periods
    assert adaptive["independence_class"] == "independent_clusters"
    assert adaptive["independent_unit"] == "entity_id"
    assert adaptive["independent_N"] == n_clusters
    assert adaptive["independent_N"] != record["evaluated_observations"]
    assert record["status"] == "confirmed"


def test_slice6_wrong_sign_reveal_is_verdict_bearing_and_cannot_weaken_gate(
    tmp_path,
    monkeypatch,
):
    index = pd.date_range("2024-01-01", periods=1600, freq="D")
    _install_execution(
        monkeypatch,
        reserve_net=pd.Series(np.tile([-0.012, -0.004], 800), index=index),
    )
    _, result = _run_confirmation(
        tmp_path / "wrong-sign",
        monkeypatch,
        shadow=True,
        verdict_bearing=True,
        independence_contract=_iid_contract(),
    )

    record = result["candidate_results"][0]["confirmation_record"]
    adaptive = record["adaptive_holdout"]
    assert record["status"] == "refuted_on_reserve"
    assert adaptive["existing_gate_status"] == "refuted_on_reserve"
    assert adaptive["status"] == "refuted_on_reserve"
    assert adaptive["released_receipt"]["status"] == "material_disagreement"


def test_slice6_daily_undeclared_and_malformed_contracts_stay_shadow_only(
    tmp_path,
    monkeypatch,
):
    _install_execution(monkeypatch)
    baseline_root, baseline = _run_confirmation(
        tmp_path / "baseline-verdict",
        monkeypatch,
        shadow=False,
    )
    undeclared_root, undeclared = _run_confirmation(
        tmp_path / "undeclared-verdict",
        monkeypatch,
        shadow=True,
        verdict_bearing=True,
    )
    malformed_root, malformed = _run_confirmation(
        tmp_path / "malformed-verdict",
        monkeypatch,
        shadow=True,
        verdict_bearing=True,
        independence_contract={
            "class": "independent_clusters",
            "validated": True,
            "cluster_unit": "bars",
            "independent_cluster_count": 1600,
            "validation_basis": "raw bars are not independent clusters",
        },
    )

    # Compare the VERDICT, excluding executed_spec: the malformed fixture declares an
    # independence_contract inside the frozen spec, so its executed_spec echo legitimately
    # differs -- but the verdict itself (status/dsr/psr/sharpe/threshold/denominator/...) must be
    # byte-identical to baseline, proving the undeclared + malformed cases stayed shadow-only and
    # the mechanism never promoted them to verdict-bearing.
    def _verdict(result):
        record = dict(result["candidate_results"][0]["confirmation_record"])
        record.pop("executed_spec", None)
        return record

    baseline_verdict = _verdict(baseline)
    assert _verdict(undeclared) == baseline_verdict
    assert _verdict(malformed) == baseline_verdict
    assert _files(undeclared_root, "adaptive_holdout_shadow")
    assert _files(malformed_root, "adaptive_holdout_shadow")
    assert not (baseline_root / "adaptive_holdout_shadow").exists()
