"""Falsification-first tests for adaptive-holdout slices 1-4.

All reserve values here are synthetic.  Nothing imports or exercises
``confirmation.confirm_run`` or a reserve/spend path.
"""
from dataclasses import FrozenInstanceError
import inspect
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess

import pandas as pd
import pytest

from penrose.pipeline.adaptive_holdout import (
    AdaptiveHoldoutRefusal,
    BlockPlan,
    BudgetLedger,
    HmacLaplaceNoise,
    IndependenceContract,
    QueryContract,
    Receipt,
    SeededLaplaceNoise,
    build_block_plan,
    compile_query_contract,
    compile_independent_query_contract,
    independent_unit_values,
    load_budget_ledger,
    load_or_mint_vintage_secret,
    load_vintage_secret,
    simulate_reconstruction_attack,
    postprocess_released_transcript,
    thresholdout_query,
    verdict_bearing_eligibility,
)
from penrose import config, protected_state


def _contract(test_id: str = "test-1", **overrides) -> QueryContract:
    values = {
        "test_id": test_id,
        "statistic_kind": "return_sharpe_equiv",
        "q_ref": 1.0,
        "direction": 1,
        "theta_star": 0.1,
        "T": 0.2,
        "margin": 0.05,
        "s_ref": 0.02,
        "block_length": 2,
        "gap": 1,
    }
    values.update(overrides)
    return QueryContract(**values)


def _ledger(*, M: int = 20, B: int = 3) -> BudgetLedger:
    return BudgetLedger(M=M, B=B, beta_v=0.005, delta_v=0.000001)


def _configure_durable_ledger(
    monkeypatch,
    *,
    epoch_id: str = "durable-vintage",
    M: int = 4,
    B: int = 2,
) -> None:
    monkeypatch.setattr(
        config,
        "CONFIRMATION_RESERVE",
        {
            "reserve_id": "adaptive-test-reserve",
            "epochs": [
                {
                    "epoch_id": epoch_id,
                    "adaptive_max_queries": M,
                    "adaptive_max_disagreements": B,
                    "beta_v": 0.005,
                    "delta_v": 0.000001,
                }
            ],
        },
    )


def _discovery_returns(n: int = 240) -> list[float]:
    # Deterministic, heteroskedastic discovery-only values with a finite robust scale.
    return [
        0.008 * math.sin(position * 0.71)
        + 0.003 * math.cos(position * 0.19)
        for position in range(n)
    ]


def _epoch_policy(**overrides) -> dict:
    values = {
        "epoch_id": "vintage-1",
        "bars_per_year": 252,
        "reserve_observations": 300,
        "beta_v": 0.005,
        "dependence_envelope": {
            "max_lag_bars": 2,
            "geometric_rate": 0.1,
        },
    }
    values.update(overrides)
    return values


def _compiled_contract(**overrides) -> QueryContract:
    values = {
        "statistic_kind": "return_sharpe_equiv",
        "discovery_decision": {
            "claim_id": "claim-1",
            "decision_id": "decision-1",
            "holdout_sharpe": 1.5,
        },
        "discovery_net_returns": _discovery_returns(),
        "declared_horizon_bars": 3,
        "direction": 1,
        "theta_star": 0.1,
        "epoch_policy": _epoch_policy(),
    }
    values.update(overrides)
    return compile_query_contract(**values)


class _ForbiddenReserveRead:
    def __call__(self):
        raise AssertionError("q_H was read before a metadata-only decision")


class _ForbiddenNoise:
    @property
    def sigma(self):
        raise AssertionError("noise was read before a metadata-only decision")

    def laplace(self, scale, *, test_id, purpose):
        raise AssertionError("noise was drawn before a metadata-only decision")


def test_schemas_are_frozen_and_canonical_serializable():
    contract = _contract()
    plan = BlockPlan.over_index(range(12), block_length=3, gap=2)
    ledger = _ledger()
    receipt = Receipt(
        test_id="receipt-1",
        status="consistent_with_reserve",
        q_ref=1.0,
        T=0.2,
    )

    for schema in (contract, plan, ledger, receipt):
        with pytest.raises(FrozenInstanceError):
            schema.unregistered_field = "mutation"
        assert json.loads(schema.canonical_bytes())

    assert contract.canonical_bytes() == _contract().canonical_bytes()
    assert receipt.canonical_bytes() == Receipt(
        test_id="receipt-1",
        status="consistent_with_reserve",
        q_ref=1.0,
        T=0.2,
    ).canonical_bytes()


def test_return_and_ic_bounded_maps_clip_heavy_tails():
    returns = _contract(block_length=2, s_ref=0.02, clip=4.0)
    x_return, phi_return = returns.bounded_block([10_000.0, 10_000.0])
    assert x_return == 4.0
    assert phi_return == 1.0

    inverse = _contract(
        statistic_kind="ic",
        direction=-1,
        block_length=3,
        s_ref=1.0,
    )
    x_ic, phi_ic = inverse.bounded_block([0.8, 0.9, 0.7])
    assert x_ic == pytest.approx(-0.8)
    assert phi_ic == pytest.approx(0.1)

    with pytest.raises(AdaptiveHoldoutRefusal, match="exactly 2"):
        returns.bounded_block([0.01])
    with pytest.raises(AdaptiveHoldoutRefusal, match="finite number"):
        returns.bounded_block([0.01, float("nan")])


@pytest.mark.parametrize(
    ("override", "code"),
    [
        ({"statistic_kind": "sharpe"}, "invalid_statistic_kind"),
        ({"direction": 0}, "invalid_direction"),
        ({"s_ref": 0}, "invalid_reference_scale"),
        ({"clip": 0}, "invalid_clip"),
        ({"block_length": 0}, "invalid_parameter"),
        ({"gap": -1}, "invalid_parameter"),
        ({"T": -0.1}, "invalid_tolerance"),
        ({"margin": -0.1}, "invalid_margin"),
        ({"q_ref": float("nan")}, "invalid_parameter"),
        ({"test_id": ""}, "invalid_test_id"),
    ],
)
def test_query_contract_refuses_malformed_parameters(override, code):
    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        _contract(**override)
    assert caught.value.code == code


def test_block_plan_counts_retained_blocks_not_raw_bars_and_enforces_gap():
    plan = BlockPlan.over_index(
        list("abcdefghijkl"),
        block_length=3,
        gap=2,
    )

    assert plan.retained_blocks == ((0, 1, 2), (5, 6, 7))
    assert plan.select(list("abcdefghijkl")) == (
        ("a", "b", "c"),
        ("f", "g", "h"),
    )
    assert plan.N == 2
    assert plan.N != 12

    with pytest.raises(AdaptiveHoldoutRefusal, match="fewer than gap"):
        BlockPlan(
            block_length=2,
            gap=2,
            retained_blocks=((0, 1), (3, 4)),
        )


def test_compiler_is_fully_discovery_determined_and_has_no_reserve_input():
    first = _compiled_contract()
    second = _compiled_contract()

    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.test_id == second.test_id
    assert first.q_ref == 1.5
    assert first.haircut_q_ref == pytest.approx(1.125)
    assert first.clip == 4.0
    assert first.has_confirmation_margin
    assert set(inspect.signature(compile_query_contract).parameters) == {
        "statistic_kind",
        "discovery_decision",
        "discovery_net_returns",
        "declared_horizon_bars",
        "direction",
        "theta_star",
        "epoch_policy",
    }
    assert not any(
        "reserve" in name or "holdout" in name
        for name in inspect.signature(compile_query_contract).parameters
    )


def test_compiler_derives_positive_finite_s_ref_and_refuses_if_inderivable():
    contract = _compiled_contract()

    assert contract.s_ref > 0
    assert math.isfinite(contract.s_ref)

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        _compiled_contract(discovery_net_returns=[0.0] * 240)
    assert caught.value.code == "inderivable_reference_scale"


def test_compiler_freezes_declared_block_envelope_and_plan_enforces_gap():
    contract = _compiled_contract(
        declared_horizon_bars=3,
        epoch_policy=_epoch_policy(
            reserve_observations=300,
            dependence_envelope={
                "max_lag_bars": 2,
                "geometric_rate": 0.1,
            },
        ),
    )
    # rho ** (G + 1) = .1 ** 3 <= beta_v / 2 = .0025.
    assert contract.block_length == 3
    assert contract.gap == 2

    index = pd.date_range("2020-01-01", periods=150, freq="D")
    plan = build_block_plan(index, contract.block_length, contract.gap)
    assert plan.N == 30
    assert plan.N != len(index)
    for left, right in zip(plan.retained_blocks, plan.retained_blocks[1:]):
        assert right[0] - left[-1] - 1 == contract.gap

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        build_block_plan(
            pd.date_range("2020-01-01", periods=40, freq="D"),
            contract.block_length,
            contract.gap,
        )
    assert caught.value.code == "insufficient_retained_blocks"


def test_compiled_failing_margin_refuses_before_reserve_read_or_slot():
    contract = _compiled_contract(
        discovery_decision={
            "claim_id": "weak",
            "decision_id": "weak-decision",
            "holdout_sharpe": 0.4,
        }
    )
    ledger = _ledger()

    assert not contract.has_confirmation_margin
    receipt = thresholdout_query(
        contract,
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )

    assert receipt.status == "underpowered"
    assert ledger.query_count == 0
    assert ledger.reveal_count == 0


def test_compiled_contract_round_trips_bounded_consistent_and_reveal_paths():
    contract = _compiled_contract(epoch_policy=_epoch_policy(T=0.2, margin=0.05))
    consistent_block = [1.4 * contract.s_ref] * contract.block_length
    disagreeing_block = [-1.0 * contract.s_ref] * contract.block_length
    consistent_q_h, consistent_phi = contract.bounded_block(consistent_block)
    disagreeing_q_h, disagreeing_phi = contract.bounded_block(disagreeing_block)

    assert 0 <= consistent_phi <= 1
    assert 0 <= disagreeing_phi <= 1
    consistent = thresholdout_query(
        contract,
        consistent_q_h,
        _ledger(),
        noise=SeededLaplaceNoise(seed="compiled-consistent", sigma=0.001),
    )
    reveal = thresholdout_query(
        contract,
        disagreeing_q_h,
        _ledger(),
        noise=SeededLaplaceNoise(seed="compiled-reveal", sigma=0.001),
    )

    assert consistent.status == "consistent_with_reserve"
    assert consistent.q_ref == contract.q_ref
    assert consistent.T == contract.T
    assert reveal.status == "material_disagreement"
    assert reveal.q_ref is None
    assert reveal.T is None


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"statistic_kind": "sharpe"}, "invalid_statistic_kind"),
        ({"direction": 0}, "invalid_direction"),
        (
            {"discovery_decision": {"claim_id": "missing"}},
            "missing_discovery_statistic",
        ),
        ({"declared_horizon_bars": 0}, "invalid_parameter"),
        (
            {"epoch_policy": _epoch_policy(reserve_observations=20)},
            "insufficient_retained_blocks",
        ),
    ],
)
def test_compiler_refuses_invalid_or_under_capacity_inputs(overrides, code):
    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        _compiled_contract(**overrides)
    assert caught.value.code == code


def test_margin_underpowered_is_decided_before_q_h_or_noise_and_costs_no_slot():
    contract = _contract(
        q_ref=0.4,
        theta_star=0.2,
        T=0.1,
        margin=0.01,
    )
    # 0.75 * 0.4 = 0.30 < 0.2 + 0.1 + 0.01.
    ledger = _ledger()

    receipt = thresholdout_query(
        contract,
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )
    retry = thresholdout_query(
        contract,
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )

    assert receipt.status == "underpowered"
    assert receipt.canonical_bytes() == retry.canonical_bytes()
    assert ledger.query_count == 0
    assert ledger.reveal_count == 0


@pytest.mark.parametrize(
    "ledger",
    [
        BudgetLedger(M=0, B=2, beta_v=0.005, delta_v=0.000001),
        BudgetLedger(M=2, B=0, beta_v=0.005, delta_v=0.000001),
    ],
)
def test_exhausted_budget_fails_closed_before_q_h_or_noise(ledger):
    receipt = thresholdout_query(
        _contract("already-locked"),
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )

    assert receipt.to_dict() == {
        "status": "budget_exhausted",
        "test_id": "already-locked",
    }
    assert ledger.query_count == 0
    assert ledger.reveal_count == 0


def test_consistent_receipt_contains_only_dev_reference_and_is_idempotent():
    contract = _contract("idempotent")
    ledger = _ledger()
    noise = SeededLaplaceNoise(seed=1234, sigma=0.01)
    reserve_reads = 0

    def reserve_statistic():
        nonlocal reserve_reads
        reserve_reads += 1
        return 0.95

    first = thresholdout_query(
        contract,
        reserve_statistic,
        ledger,
        noise=noise,
    )
    draws_after_first = noise.draw_count
    retry = thresholdout_query(
        contract,
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )

    assert first.status == "consistent_with_reserve"
    assert first.to_dict() == {
        "T": 0.2,
        "q_ref": 1.0,
        "status": "consistent_with_reserve",
        "test_id": "idempotent",
    }
    assert first.canonical_bytes() == retry.canonical_bytes()
    assert first is retry
    assert reserve_reads == 1
    assert ledger.query_count == 1
    assert ledger.reveal_count == 0
    assert noise.draw_count == draws_after_first


def test_test_id_collision_refuses_without_reading_reserve_or_noise():
    ledger = _ledger()
    noise = SeededLaplaceNoise(seed=11, sigma=0.01)
    thresholdout_query(_contract("collision"), 0.95, ledger, noise=noise)

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        thresholdout_query(
            _contract("collision", q_ref=0.9),
            _ForbiddenReserveRead(),
            ledger,
            noise=_ForbiddenNoise(),
        )
    assert caught.value.code == "test_id_collision"
    assert ledger.query_count == 1


def test_disagreement_releases_only_noised_coarse_diagnostic_never_raw_q_h():
    contract = _contract("reveal", q_ref=1.0, T=0.05)
    ledger = _ledger()
    noise = SeededLaplaceNoise(seed="deterministic-reveal", sigma=0.005)
    raw_q_h = -0.123456789

    receipt = thresholdout_query(contract, raw_q_h, ledger, noise=noise)
    released = receipt.to_dict()

    assert receipt.status == "material_disagreement"
    assert set(released) == {
        "noisy_q_h_diagnostic",
        "status",
        "test_id",
    }
    assert released["noisy_q_h_diagnostic"] != raw_q_h
    assert released["noisy_q_h_diagnostic"] / contract.T == pytest.approx(
        round(released["noisy_q_h_diagnostic"] / contract.T)
    )
    assert "raw" not in receipt.canonical_bytes().decode()
    assert ledger.query_count == 1
    assert ledger.reveal_count == 1


def test_verdict_postprocess_never_upgrades_and_only_downgrades_from_confirmed():
    # Fable slice-6 verification, pinned: the Thresholdout layer treats the existing gate
    # status as a NECESSARY condition. A non-confirmed one-shot is never upgraded, and a
    # confirmed one-shot can only be kept or DOWNGRADED (underpowered / budget-exhausted /
    # a wrong-sign reveal), never made more permissive.
    contract = _contract("verdict", q_ref=1.0, T=0.05)
    consistent = Receipt(
        test_id="verdict", status="consistent_with_reserve", q_ref=1.0, T=0.05,
    )
    underpowered = Receipt(test_id="verdict", status="underpowered")
    exhausted = Receipt(test_id="verdict", status="budget_exhausted")

    def _adjudicate(one_shot_status, receipt):
        return postprocess_released_transcript(
            {"status": one_shot_status},
            contract,
            receipt,
            noise_sigma=0.005,
            beta_v=0.01,
        )

    # A killed / refuted / underpowered one-shot is NEVER upgraded, even by a fully
    # consistent reserve transcript.
    for dead in ("kill", "refuted_on_reserve", "underpowered", "cannot_confirm"):
        adjudicated = _adjudicate(dead, consistent)
        assert adjudicated["status"] == dead
        assert adjudicated["adaptive_holdout"]["reason"] == (
            "existing_confirmation_gate_not_cleared"
        )

    # A confirmed one-shot is DOWNGRADED by an underpowered or budget-exhausted transcript.
    assert _adjudicate("confirmed", underpowered)["status"] == "underpowered"
    assert _adjudicate("confirmed", exhausted)["status"] == "refused"


def test_degenerate_privacy_contract_refuses_before_reading_q_h():
    # Fable adversarial finding (slice 5): a frozen T=0 with a vanishing noise scale
    # collapses the reveal coarsening step to ~0, which would release the raw reserve
    # statistic near-verbatim. The mechanism must refuse such a degenerate declaration
    # BEFORE reading q_H (fail closed, no leak, no budget spent).
    reads = []

    def q_H():
        reads.append(1)
        return 0.123456789012345

    contract = _contract("degenerate", q_ref=0.9, T=0.0)
    ledger = _ledger()
    noise = SeededLaplaceNoise(seed="degenerate", sigma=1e-300)

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        thresholdout_query(contract, q_H, ledger, noise=noise)

    assert caught.value.code == "degenerate_privacy_contract"
    assert reads == []
    assert ledger.query_count == 0


def test_reveal_diagnostic_is_capped_to_few_significant_figures():
    # Even a well-formed reveal never exposes the raw q_H at full precision: the released
    # noised diagnostic is coarse-rounded and capped to a few significant figures.
    contract = _contract("cap", q_ref=1.0, T=0.05)
    ledger = _ledger()
    noise = SeededLaplaceNoise(seed="cap-check", sigma=0.005)
    raw_q_h = -0.123456789012345

    receipt = thresholdout_query(contract, raw_q_h, ledger, noise=noise)
    released = receipt.to_dict()

    assert receipt.status == "material_disagreement"
    diagnostic = released["noisy_q_h_diagnostic"]
    assert diagnostic != raw_q_h
    # At most 4 significant figures survive in the released string form.
    assert len(f"{abs(diagnostic):.12g}".replace(".", "").lstrip("0")) <= 4


def test_only_reveals_spend_B_and_ledger_locks_after_B_reveals():
    ledger = _ledger(M=20, B=2)
    noise = SeededLaplaceNoise(seed=8080, sigma=0.001)

    agreeing = thresholdout_query(
        _contract("agree-1", T=0.05),
        1.0,
        ledger,
        noise=noise,
    )
    reveal_1 = thresholdout_query(
        _contract("reveal-1", T=0.05),
        -1.0,
        ledger,
        noise=noise,
    )
    agreeing_2 = thresholdout_query(
        _contract("agree-2", T=0.05),
        1.0,
        ledger,
        noise=noise,
    )
    reveal_2 = thresholdout_query(
        _contract("reveal-2", T=0.05),
        -1.0,
        ledger,
        noise=noise,
    )
    draws_at_lock = noise.draw_count
    locked = thresholdout_query(
        _contract("locked", T=0.05),
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )

    assert agreeing.status == agreeing_2.status == "consistent_with_reserve"
    assert reveal_1.status == reveal_2.status == "material_disagreement"
    assert locked.status == "budget_exhausted"
    assert ledger.query_count == 4
    assert ledger.reveal_count == 2
    assert ledger.remaining_queries == 16
    assert ledger.remaining_reveals == 0
    assert noise.draw_count == draws_at_lock


def test_total_query_cap_also_fails_closed():
    ledger = _ledger(M=2, B=10)
    noise = SeededLaplaceNoise(seed=77, sigma=0.001)

    for position in range(2):
        receipt = thresholdout_query(
            _contract(f"agree-{position}", T=0.05),
            1.0,
            ledger,
            noise=noise,
        )
        assert receipt.status == "consistent_with_reserve"
    receipt = thresholdout_query(
        _contract("over-M", T=0.05),
        _ForbiddenReserveRead(),
        ledger,
        noise=_ForbiddenNoise(),
    )

    assert receipt.status == "budget_exhausted"
    assert ledger.query_count == 2
    assert ledger.reveal_count == 0


def test_durable_budget_ledger_reloads_counters_policy_and_cache(monkeypatch):
    _configure_durable_ledger(monkeypatch)
    ledger = load_budget_ledger("durable-vintage")
    noise = SeededLaplaceNoise(seed="durable-sequence", sigma=0.001)

    agreeing_contract = _contract("durable-agree", T=0.05)
    reveal_contract = _contract("durable-reveal", T=0.05)
    agreeing = thresholdout_query(
        agreeing_contract,
        1.0,
        ledger,
        noise=noise,
    )
    reveal = thresholdout_query(
        reveal_contract,
        -1.0,
        ledger,
        noise=noise,
    )

    reloaded = load_budget_ledger("durable-vintage")

    assert reloaded.query_count == 2
    assert reloaded.reveal_count == 1
    assert reloaded.M == 4
    assert reloaded.B == 2
    assert reloaded.beta_v == 0.005
    assert reloaded.delta_v == 0.000001
    assert (
        reloaded.response_cache[agreeing_contract.test_id].canonical_bytes()
        == agreeing.canonical_bytes()
    )
    assert (
        reloaded.response_cache[reveal_contract.test_id].canonical_bytes()
        == reveal.canonical_bytes()
    )


def test_durable_retry_after_reload_is_byte_identical_and_spends_nothing(
    monkeypatch,
):
    _configure_durable_ledger(monkeypatch)
    contract = _contract("cross-process-retry")
    ledger = load_budget_ledger("durable-vintage")
    noise = SeededLaplaceNoise(seed="first-process", sigma=0.01)
    first = thresholdout_query(contract, 0.95, ledger, noise=noise)
    ledger_bytes = ledger.store_path.read_bytes()

    reloaded = load_budget_ledger("durable-vintage")
    before = (reloaded.query_count, reloaded.reveal_count)
    retry = thresholdout_query(
        contract,
        _ForbiddenReserveRead(),
        reloaded,
        noise=_ForbiddenNoise(),
    )

    assert retry.canonical_bytes() == first.canonical_bytes()
    assert (reloaded.query_count, reloaded.reveal_count) == before
    assert reloaded.store_path.read_bytes() == ledger_bytes


def test_durable_budget_counters_are_monotone_across_appends(monkeypatch):
    _configure_durable_ledger(monkeypatch)
    first = load_budget_ledger("durable-vintage")
    thresholdout_query(
        _contract("monotone-agree", T=0.05),
        1.0,
        first,
        noise=SeededLaplaceNoise(seed="monotone-a", sigma=0.001),
    )
    after_first = load_budget_ledger("durable-vintage")
    first_state = (after_first.query_count, after_first.reveal_count)
    thresholdout_query(
        _contract("monotone-reveal", T=0.05),
        -1.0,
        after_first,
        noise=SeededLaplaceNoise(seed="monotone-b", sigma=0.001),
    )
    after_second = load_budget_ledger("durable-vintage")

    states = [
        (0, 0),
        first_state,
        (after_second.query_count, after_second.reveal_count),
    ]
    assert states == [(0, 0), (1, 0), (2, 1)]
    assert all(
        right[0] >= left[0] and right[1] >= left[1]
        for left, right in zip(states, states[1:])
    )


@pytest.mark.parametrize(
    ("epoch_id", "M", "B", "first_q_h", "revealed"),
    [
        ("exhaust-M", 1, 1, 1.0, False),
        ("exhaust-B", 2, 1, -1.0, True),
    ],
)
def test_durable_exhaustion_refuses_with_typed_error_after_reload(
    monkeypatch,
    epoch_id,
    M,
    B,
    first_q_h,
    revealed,
):
    _configure_durable_ledger(monkeypatch, epoch_id=epoch_id, M=M, B=B)
    thresholdout_query(
        _contract(f"{epoch_id}-first", T=0.05),
        first_q_h,
        load_budget_ledger(epoch_id),
        noise=SeededLaplaceNoise(seed=epoch_id, sigma=0.001),
    )
    reloaded = load_budget_ledger(epoch_id)
    next_contract = _contract(f"{epoch_id}-next", T=0.05)
    next_receipt = Receipt(
        test_id=next_contract.test_id,
        status=(
            "material_disagreement" if revealed else "consistent_with_reserve"
        ),
        noisy_q_h_diagnostic=(-1.0 if revealed else None),
        q_ref=(None if revealed else next_contract.q_ref),
        T=(None if revealed else next_contract.T),
    )

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        reloaded.record_query(
            next_contract,
            next_receipt,
            revealed=revealed,
        )
    assert caught.value.code == "budget_exhausted"


def test_durable_ledger_refuses_torn_malformed_and_missing_vintage(
    monkeypatch,
):
    _configure_durable_ledger(monkeypatch)
    ledger = load_budget_ledger("durable-vintage")
    thresholdout_query(
        _contract("before-torn-row"),
        0.95,
        ledger,
        noise=SeededLaplaceNoise(seed="before-torn", sigma=0.01),
    )
    with ledger.store_path.open("ab") as artifact:
        artifact.write(b'{"event":"cache_response"')

    with pytest.raises(AdaptiveHoldoutRefusal) as malformed:
        load_budget_ledger("durable-vintage")
    assert malformed.value.code == "malformed_budget_ledger"

    with pytest.raises(AdaptiveHoldoutRefusal) as missing:
        load_budget_ledger("not-configured")
    assert missing.value.code == "missing_vintage_config"


def test_durable_ledger_bytes_are_deterministic_for_identical_sequences(
    tmp_path,
    monkeypatch,
):
    _configure_durable_ledger(monkeypatch)

    def run_sequence(root):
        monkeypatch.setattr(config, "ADAPTIVE_HOLDOUT_LEDGERS", root)
        ledger = load_budget_ledger("durable-vintage")
        noise = SeededLaplaceNoise(seed="identical-sequence", sigma=0.001)
        thresholdout_query(
            _contract("deterministic-agree", T=0.05),
            1.0,
            ledger,
            noise=noise,
        )
        thresholdout_query(
            _contract("deterministic-reveal", T=0.05),
            -1.0,
            ledger,
            noise=noise,
        )
        return ledger.store_path.read_bytes()

    first = run_sequence(tmp_path / "ledger-a")
    second = run_sequence(tmp_path / "ledger-b")

    assert first == second


def test_durable_ledger_is_reserve_inert_and_never_persists_raw_q_h(
    monkeypatch,
):
    _configure_durable_ledger(monkeypatch)
    raw_q_h = -0.123456789
    ledger = load_budget_ledger("durable-vintage")
    thresholdout_query(
        _contract("reserve-inert", T=0.05),
        raw_q_h,
        ledger,
        noise=SeededLaplaceNoise(seed="reserve-inert", sigma=0.005),
    )

    ledger_bytes = ledger.store_path.read_bytes()
    rows = [json.loads(line) for line in ledger_bytes.splitlines()]
    serialized = ledger_bytes.decode("utf-8")

    assert str(raw_q_h) not in serialized
    assert "q_H" not in serialized
    assert "raw_q_h" not in serialized
    assert {row["event"] for row in rows} == {
        "initialize",
        "record_query",
        "record_reveal",
        "cache_response",
    }
    cache_row = next(row for row in rows if row["event"] == "cache_response")
    assert set(cache_row["receipt"]) == {
        "noisy_q_h_diagnostic",
        "status",
        "test_id",
    }


def test_invalid_reserve_statistic_is_a_typed_refusal_not_raw_exception():
    contract = _contract("bad-reserve")
    ledger = _ledger()
    noise = SeededLaplaceNoise(seed=99, sigma=0.01)

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        thresholdout_query(
            contract,
            lambda: (_ for _ in ()).throw(RuntimeError("synthetic evaluator failed")),
            ledger,
            noise=noise,
        )
    assert caught.value.code == "reserve_evaluation_failed"
    assert ledger.query_count == 0
    assert ledger.reveal_count == 0


def test_hmac_noise_is_byte_deterministic_and_keyed_by_every_input():
    noise = HmacLaplaceNoise(
        secret=bytes(range(32)),
        epoch_id="hmac-vintage",
        sigma=0.25,
    )

    first = noise.laplace(
        0.5,
        purpose="query_eta",
        test_id="test-a",
        draw_index=7,
    )
    repeated = noise.laplace(
        0.5,
        purpose="query_eta",
        test_id="test-a",
        draw_index=7,
    )
    variants = {
        noise.laplace(
            0.5,
            purpose="query_eta",
            test_id="test-b",
            draw_index=7,
        ),
        noise.laplace(
            0.5,
            purpose="threshold_hat",
            test_id="test-a",
            draw_index=7,
        ),
        noise.laplace(
            0.5,
            purpose="query_eta",
            test_id="test-a",
            draw_index=8,
        ),
        HmacLaplaceNoise(
            secret=bytes(range(32)),
            epoch_id="other-vintage",
            sigma=0.25,
        ).laplace(
            0.5,
            purpose="query_eta",
            test_id="test-a",
            draw_index=7,
        ),
        HmacLaplaceNoise(
            secret=b"x" * 32,
            epoch_id="hmac-vintage",
            sigma=0.25,
        ).laplace(
            0.5,
            purpose="query_eta",
            test_id="test-a",
            draw_index=7,
        ),
    }

    assert struct.pack("!d", first) == struct.pack("!d", repeated)
    assert first not in variants
    assert len(variants) == 5


def test_hmac_threshold_eta_and_reveal_domains_are_distinct():
    noise = HmacLaplaceNoise(
        secret=b"d" * 32,
        epoch_id="domain-vintage",
        sigma=0.1,
    )
    draws = {
        purpose: noise.laplace(
            noise.sigma,
            purpose=purpose,
            test_id="same-test",
        )
        for purpose in (
            "threshold_hat",
            "query_eta",
            "reveal_diagnostic",
        )
    }

    assert len(set(draws.values())) == 3


def test_hmac_durable_retry_is_byte_identical_without_new_access(monkeypatch):
    _configure_durable_ledger(monkeypatch)
    contract = _contract("hmac-cross-process-retry", T=0.05)
    noise = HmacLaplaceNoise.bootstrap_vintage(
        "durable-vintage", sigma=0.001
    )
    ledger = load_budget_ledger("durable-vintage")
    first = thresholdout_query(contract, -1.0, ledger, noise=noise)
    ledger_bytes = ledger.store_path.read_bytes()

    reloaded = load_budget_ledger("durable-vintage")
    retry = thresholdout_query(
        contract,
        _ForbiddenReserveRead(),
        reloaded,
        noise=_ForbiddenNoise(),
    )

    assert first.status == "material_disagreement"
    assert retry.canonical_bytes() == first.canonical_bytes()
    assert reloaded.store_path.read_bytes() == ledger_bytes
    assert (reloaded.query_count, reloaded.reveal_count) == (1, 1)


def test_slice6_eligibility_is_opt_in_validated_and_fail_closed():
    epoch = {"adaptive_holdout_verdict_bearing": True}
    eligible_spec = {
        "adaptive_holdout": {
            "independence_contract": {
                "class": "synthetic_iid",
                "validated": True,
                "unit": "synthetic_draw",
                "independent_unit_count": 800,
                "validation_basis": "seeded generator emits independent draws",
            }
        }
    }
    eligible = verdict_bearing_eligibility(
        eligible_spec, epoch, minimum_independent_N=700
    )
    assert eligible.verdict_bearing
    assert eligible.contract.independent_unit_count == 800

    daily = verdict_bearing_eligibility(
        {
            "adaptive_holdout": {
                "independence_contract": {
                    "class": "daily_time_series",
                    "validated": True,
                }
            }
        },
        epoch,
    )
    undeclared = verdict_bearing_eligibility({}, epoch)
    not_opted_in = verdict_bearing_eligibility(eligible_spec, {})
    malformed = verdict_bearing_eligibility(
        {
            "adaptive_holdout": {
                "independence_contract": {
                    "class": "independent_clusters",
                    "validated": True,
                    "cluster_unit": "bars",
                    "independent_cluster_count": 800,
                    "validation_basis": "ambiguous raw bars",
                }
            }
        },
        epoch,
    )
    underpowered = verdict_bearing_eligibility(
        {
            "adaptive_holdout": {
                "independence_contract": {
                    "class": "independent_clusters",
                    "validated": True,
                    "cluster_unit": "entity_id",
                    "independent_cluster_count": 40,
                    "validation_basis": "distinct panel entities",
                }
            }
        },
        epoch,
        minimum_independent_N=100,
    )

    assert not daily.verdict_bearing
    assert not undeclared.verdict_bearing
    assert not not_opted_in.verdict_bearing
    assert not malformed.verdict_bearing
    assert not underpowered.verdict_bearing


def test_slice6_independent_clusters_count_clusters_never_bars():
    independence = IndependenceContract(
        independence_class="independent_clusters",
        independent_unit="entity_id",
        independent_unit_count=20,
        validation_basis="twenty distinct panel entity identifiers",
    )
    values = [0.02, 0.04] * 20
    cluster_ids = [
        f"entity-{position // 2}"
        for position in range(len(values))
    ]

    units = independent_unit_values(
        values, independence, cluster_ids=cluster_ids
    )
    contract = compile_independent_query_contract(
        statistic_kind="return_sharpe_equiv",
        discovery_decision={"claim_id": "clustered", "holdout_sharpe": 1.5},
        discovery_net_returns=_discovery_returns(),
        direction=1,
        theta_star=0.1,
        epoch_policy=_epoch_policy(
            reserve_observations=40,
            min_retained_blocks=20,
        ),
        independence_contract=independence,
    )

    assert len(values) == 40
    assert len(units) == contract.independent_unit_count == 20
    assert contract.block_length == 1
    assert contract.gap == 0
    assert units == pytest.approx((0.03,) * 20)


def test_slice6_released_transcript_adjudicates_without_weakening_existing_gates():
    independence = IndependenceContract(
        independence_class="synthetic_iid",
        independent_unit="synthetic_draw",
        independent_unit_count=800,
        validation_basis="seeded iid simulation",
    )
    contract = compile_independent_query_contract(
        statistic_kind="return_sharpe_equiv",
        discovery_decision={"claim_id": "iid", "holdout_sharpe": 1.5},
        discovery_net_returns=_discovery_returns(),
        direction=1,
        theta_star=0.1,
        epoch_policy=_epoch_policy(
            reserve_observations=800,
            T=0.2,
            margin=0.05,
        ),
        independence_contract=independence,
    )
    consistent = Receipt(
        test_id=contract.test_id,
        status="consistent_with_reserve",
        q_ref=contract.q_ref,
        T=contract.T,
    )
    supported = postprocess_released_transcript(
        {"status": "confirmed", "dsr": 0.99, "search_denominator": 20},
        contract,
        consistent,
        noise_sigma=1e-6,
        beta_v=0.005,
    )
    existing_failure = postprocess_released_transcript(
        {"status": "failed_on_reserve", "dsr": 0.1, "search_denominator": 20},
        contract,
        consistent,
        noise_sigma=1e-6,
        beta_v=0.005,
    )
    wrong_sign = postprocess_released_transcript(
        {"status": "confirmed", "dsr": 0.99, "search_denominator": 20},
        contract,
        Receipt(
            test_id=contract.test_id,
            status="material_disagreement",
            noisy_q_h_diagnostic=-1.0,
        ),
        noise_sigma=1e-6,
        beta_v=0.005,
    )

    assert supported["status"] == "confirmed"
    assert (
        supported["adaptive_holdout"]["released_interval"]["lower"]
        > contract.theta_star
    )
    assert existing_failure["status"] == "failed_on_reserve"
    assert wrong_sign["status"] == "refuted_on_reserve"
    serialized = json.dumps(
        [supported, existing_failure, wrong_sign], sort_keys=True
    )
    assert "q_H" not in serialized
    assert "raw_reserve" not in serialized


def test_slice6_attempt_and_reveal_budgets_are_separate_from_monotone_denominator():
    # D is the shipped max-composition. B is reveal capacity only: increasing
    # attempts/lineage probes can hold or raise D, never lower it, regardless
    # of whether an adaptive query spent reveal capacity.
    discovery_floor = 37
    states = [
        (1, 20, 1),
        (2, 20, 1),
        (2, 20, 2),
        (3, 20, 2),
    ]
    denominators = [
        max(discovery_floor, 20, distinct_probes, family_attempts, lineage_tests)
        for distinct_probes, family_attempts, lineage_tests in states
    ]
    assert denominators == sorted(denominators)
    assert denominators == [37, 37, 37, 37]
    assert _ledger(M=1000, B=2).B == 2


def test_secret_never_enters_receipt_ledger_repr_log_or_manifest(
    monkeypatch,
    caplog,
):
    marker = b"SECRET-ADAPTIVE-HOLDOUT-KEY!!!!!"
    assert len(marker) == 32
    monkeypatch.setattr(os, "urandom", lambda length: marker)
    _configure_durable_ledger(monkeypatch)
    caplog.set_level("DEBUG")

    noise = HmacLaplaceNoise.bootstrap_vintage(
        "durable-vintage", sigma=0.001
    )
    ledger = load_budget_ledger("durable-vintage")
    receipt = thresholdout_query(
        _contract("secret-separation", T=0.05),
        -1.0,
        ledger,
        noise=noise,
    )
    manifest = protected_state.snapshot_manifest()
    public_bytes = b"\n".join(
        (
            receipt.canonical_bytes(),
            ledger.store_path.read_bytes(),
            json.dumps(manifest, sort_keys=True).encode(),
            repr(noise).encode(),
            caplog.text.encode(),
        )
    )

    assert marker not in public_bytes
    assert marker.hex().encode() not in public_bytes
    assert "ADAPTIVE_HOLDOUT_SECRETS" not in json.dumps(manifest)
    assert ".adaptive_holdout_secrets" not in json.dumps(manifest)


def test_missing_and_malformed_vintage_secrets_fail_closed(monkeypatch):
    entropy_calls = 0

    def forbidden_entropy(length):
        nonlocal entropy_calls
        entropy_calls += 1
        raise AssertionError("malformed keys must never be silently replaced")

    with pytest.raises(AdaptiveHoldoutRefusal) as missing:
        load_vintage_secret("missing-vintage")
    assert missing.value.code == "missing_vintage_secret"

    secret_dir = (
        Path(config.ADAPTIVE_HOLDOUT_SECRETS) / "broken-vintage"
    )
    secret_dir.mkdir(mode=0o700, parents=True)
    os.chmod(secret_dir.parents[0], 0o700)
    os.chmod(secret_dir.parents[1], 0o700)
    secret_file = secret_dir / "hmac_laplace.key"
    secret_file.write_bytes(b"too short")
    os.chmod(secret_file, 0o600)
    monkeypatch.setattr(os, "urandom", forbidden_entropy)

    with pytest.raises(AdaptiveHoldoutRefusal) as malformed:
        load_or_mint_vintage_secret("broken-vintage")
    assert malformed.value.code == "malformed_vintage_secret"
    assert entropy_calls == 0

    permission_dir = (
        Path(config.ADAPTIVE_HOLDOUT_SECRETS) / "unsafe-permissions"
    )
    permission_dir.mkdir(mode=0o700)
    permission_file = permission_dir / "hmac_laplace.key"
    permission_file.write_bytes(b"k" * 32)
    os.chmod(permission_file, 0o644)
    with pytest.raises(AdaptiveHoldoutRefusal) as permissions:
        load_or_mint_vintage_secret("unsafe-permissions")
    assert permissions.value.code == "malformed_vintage_secret"
    assert entropy_calls == 0

    with pytest.raises(AdaptiveHoldoutRefusal) as in_memory:
        HmacLaplaceNoise(
            secret=b"short",
            epoch_id="broken-vintage",
            sigma=0.1,
        )
    assert in_memory.value.code == "malformed_vintage_secret"


def test_vintage_secret_mints_once_is_private_stable_and_gitignored(
    monkeypatch,
):
    minted = b"m" * 32
    entropy_calls = []

    def deterministic_entropy(length):
        entropy_calls.append(length)
        return minted

    monkeypatch.setattr(os, "urandom", deterministic_entropy)
    first = load_or_mint_vintage_secret("mint-vintage")
    second = load_or_mint_vintage_secret("mint-vintage")
    secret_file = (
        Path(config.ADAPTIVE_HOLDOUT_SECRETS)
        / "mint-vintage"
        / "hmac_laplace.key"
    )

    assert first == second == minted
    assert entropy_calls == [32]
    assert secret_file.read_bytes() == minted
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(secret_file.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(secret_file.parents[1].stat().st_mode) == 0o700
    ignored = subprocess.run(
        [
            "git",
            "check-ignore",
            "-q",
            ".adaptive_holdout_secrets/mint-vintage/hmac_laplace.key",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert ignored.returncode == 0


def test_secret_store_must_not_overlap_reserve_or_budget_store(monkeypatch):
    monkeypatch.setattr(
        config,
        "ADAPTIVE_HOLDOUT_SECRETS",
        config.ADAPTIVE_HOLDOUT_LEDGERS,
    )

    with pytest.raises(AdaptiveHoldoutRefusal) as caught:
        load_or_mint_vintage_secret("not-separated")
    assert caught.value.code == "secret_store_not_separate"


def test_hmac_noise_empirically_matches_declared_laplace_scale():
    sigma = 0.75
    noise = HmacLaplaceNoise(
        secret=b"c" * 32,
        epoch_id="calibration-vintage",
        sigma=sigma,
    )
    draws = [
        noise.laplace(
            sigma,
            purpose="calibration",
            test_id="distribution-test",
            draw_index=index,
        )
        for index in range(20_000)
    ]
    mean = sum(draws) / len(draws)
    mean_absolute = sum(abs(value) for value in draws) / len(draws)
    variance = sum((value - mean) ** 2 for value in draws) / len(draws)
    positive_fraction = sum(value > 0 for value in draws) / len(draws)

    assert abs(mean) < 0.04 * sigma
    assert mean_absolute == pytest.approx(sigma, rel=0.04)
    assert variance == pytest.approx(2.0 * sigma**2, rel=0.08)
    assert positive_fraction == pytest.approx(0.5, abs=0.015)


def test_naive_exact_release_reconstructs_holdout_in_linear_queries():
    result = simulate_reconstruction_attack()

    assert result.m == result.n == 64
    assert result.naive_numeric_releases == result.m
    assert result.naive_reconstruction_rmse < 1e-12
    assert result.thresholdout_reconstruction_rmse > 0.75


@pytest.mark.parametrize("n", [32, 64])
def test_thresholdout_transcript_is_bounded_by_B_not_m(n):
    result = simulate_reconstruction_attack(n=n, m=n, B=4, seed=20260728)

    assert result.naive_numeric_releases == n
    assert result.thresholdout_numeric_releases == 4
    assert result.thresholdout_reveals == 4
    assert result.thresholdout_budget_exhausted
    assert result.thresholdout_numeric_releases <= result.B
    assert result.thresholdout_reconstruction_rmse > 0.65
