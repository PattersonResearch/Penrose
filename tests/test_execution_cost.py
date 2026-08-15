"""Venue-aware execution-cost resolver (Fable+Sol design). Falsification-first invariants:
taker default, maker requires forward evidence (not a fee cut), undeclared/unknown -> conservative
fallback, entries are ALL-IN (floor is a minimum, never additive). Pure/deterministic for replay."""
from types import SimpleNamespace
from penrose.pipeline.execution_cost import (
    ResolvedCost,
    maker_cost_frac,
    resolve_execution_cost_frac,
)


def _c(execution=None):
    return SimpleNamespace(execution=execution)


def test_undeclared_execution_uses_conservative_fallback():
    cf, prov = resolve_execution_cost_frac(_c(None))
    assert abs(cf - 0.0008) < 1e-9          # 8 bps all-in, byte-identical to legacy default
    assert prov["basis"] == "undeclared_fallback"
    assert prov["order_mode_applied"] == "taker"


def test_cme_futures_declared_equals_legacy_flat():
    # declaring a CME futures claim must NOT be penalised vs the flat fallback
    cf, prov = resolve_execution_cost_frac(_c({"venue": "cme", "instrument": "futures_continuous"}))
    assert abs(cf - 0.0008) < 1e-9          # 8 bps, same as undeclared
    assert prov["basis"] == "scheduled"


def test_hyperliquid_perp_taker_is_cheaper_than_cme():
    cf, prov = resolve_execution_cost_frac(_c({"venue": "hyperliquid", "instrument": "perp"}))
    assert abs(cf - 0.0007) < 1e-9          # 7 bps taker all-in (< CME's 8)
    assert prov["order_mode_applied"] == "taker"


def test_maker_request_resolves_at_taker_with_availability_hazard():
    # a maker ASSERTION is not evidence: charge taker, flag the fill-availability hazard
    cf, prov = resolve_execution_cost_frac(
        _c({"venue": "hyperliquid", "instrument": "perp", "order_mode": "maker"}))
    assert abs(cf - 0.0007) < 1e-9          # taker 7, NOT maker 3
    assert prov["availability_hazard"] is True
    assert prov["order_mode_applied"] == "taker"


def test_maker_cost_exposes_only_a_declared_lower_schedule_rate():
    assert maker_cost_frac(_c({"venue": "hyperliquid", "instrument": "perp"})) == 0.0003
    assert maker_cost_frac(_c({"venue": "cme", "instrument": "futures_continuous"})) is None
    assert maker_cost_frac(_c({"venue": "kraken", "instrument": "spot"})) is None
    assert maker_cost_frac(_c()) is None


def test_maker_cost_applies_the_same_friction_floor_and_is_deterministic():
    schedule = {
        "friction_floor_bps": 2.0,
        "venues": {"venue": {"instrument": {"maker": 1.0, "taker": 4.0}}},
    }
    claim = _c({"venue": " VENUE ", "instrument": "Instrument"})
    assert maker_cost_frac(claim, schedule=schedule) == 0.0002
    assert maker_cost_frac(claim, schedule=schedule) == maker_cost_frac(claim, schedule=schedule)


def test_hyperliquid_hip3_perp_is_dearer_than_main_venue():
    cf, _ = resolve_execution_cost_frac(_c({"venue": "hyperliquid", "instrument": "hip3_perp"}))
    assert abs(cf - 0.0012) < 1e-9          # 12 bps taker (builder DEX ~2x + thin)


def test_hyperliquid_spot_taker():
    cf, _ = resolve_execution_cost_frac(_c({"venue": "hyperliquid", "instrument": "spot"}))
    assert abs(cf - 0.0014) < 1e-9          # 14 bps


def test_declared_unknown_venue_never_cheaper_than_fallback():
    cf, prov = resolve_execution_cost_frac(_c({"venue": "kraken", "instrument": "spot"}))
    assert abs(cf - 0.0008) < 1e-9          # falls back to 8, never cheaper
    assert prov["basis"] == "declared_unknown_fallback"


def test_normalization_case_and_whitespace():
    a, _ = resolve_execution_cost_frac(_c({"venue": " HYPERLIQUID ", "instrument": "Perp"}))
    b, _ = resolve_execution_cost_frac(_c({"venue": "hyperliquid", "instrument": "perp"}))
    assert a == b == 0.0007


def test_deterministic_for_replay():
    c = _c({"venue": "hyperliquid", "instrument": "perp"})
    assert resolve_execution_cost_frac(c) == resolve_execution_cost_frac(c)


def test_resolved_cost_factory_wraps_existing_numeric_result_and_provenance():
    claim = _c({"venue": "hyperliquid", "instrument": "perp"})
    expected_cost, expected_provenance = resolve_execution_cost_frac(claim)

    resolved = ResolvedCost.from_claim(claim)

    assert resolved.cost_frac == expected_cost
    assert resolved.provenance == expected_provenance
    assert resolved.schedule_version == expected_provenance["schedule_version"]
