"""Deterministic requirement-to-catalog identity binding regressions."""
from __future__ import annotations

import copy
import types

import pytest
import yaml

from penrose.brain import Claim
from penrose.data.contract import DataBundle
from penrose.failures import SpecInvalid
from penrose.pipeline import fidelity, run, spec_gen
from penrose.pipeline.p1_ingest import IngestedSource
from penrose.pipeline.run_data_requests import (
    _missing_spec_inputs_from_bundle,
    _structured_request_new_requirements,
)
from penrose.receipt import spec_input_names


def _claim() -> Claim:
    return Claim(
        claim_id="binding-c1", statement="Test the declared daily series.",
        mechanism="test", scope="US", horizon="daily", source_id="binding-source",
        source_span="Test the declared daily series.", claimed_metric_quote="",
        applicable_strategy_class="unit",
    )


def _source() -> IngestedSource:
    return IngestedSource("binding-source", "source", "text", 1, 1, "sha", [])


def _spy_requirement(role: str = "input_0", **updates) -> dict:
    requirement = {
        "role": role,
        "domain": "equity",
        "entity": "SPDR S&P 500 ETF Trust",
        "instrument": "etf",
        "field": "close",
        "frequency": "1d",
        "adjustment_roll": "total_return_adjusted",
    }
    requirement.update(updates)
    return requirement


def _identity_entry(key: str, **identity) -> dict:
    return {"key": key, "identity": identity}


def _spy_entry(**descriptor) -> dict:
    return {
        "key": "equity_spy",
        "identity": {
            "entity": "sp500", "instrument": "etf", "field": "close",
            "frequency": "daily", "adjustment": "split_div_adj",
            "venue": "tiingo", "currency": "usd", "point_in_time": "revised",
        },
        **descriptor,
    }


def _qqq_requirement(role: str, field: str) -> dict:
    return {
        "role": role,
        "domain": "equity",
        "entity": "Nasdaq 100",
        "instrument": "etf",
        "field": field,
        "frequency": "1d",
        "adjustment_roll": "total_return_adjusted",
    }


def _qqq_entry(field: str) -> dict:
    return {
        "key": f"equity_qqq_{field}",
        "identity": {
            "entity": "nasdaq100", "instrument": "etf", "field": field,
            "frequency": "daily", "adjustment": "split_div_adj",
            "venue": "tiingo", "currency": "usd", "point_in_time": "revised",
        },
    }


def _es_entries() -> list[dict]:
    common = {
        "entity": "sp500", "instrument": "futures_continuous", "field": "close",
        "frequency": "daily", "venue": "cme", "currency": "index_points",
        "point_in_time": "settlement",
    }
    return [
        _identity_entry("es_close_daily", **common, adjustment="unadjusted"),
        _identity_entry("es_close_badj_daily", **common, adjustment="back_adjusted"),
    ]


def _crypto_entry(key: str, entity: str, instrument: str, **updates) -> dict:
    identity = {
        "entity": entity, "instrument": instrument, "field": "close",
        "frequency": "daily", "adjustment": "none", "venue": "okx",
        "currency": "usd", "point_in_time": "static",
    }
    identity.update(updates)
    return _identity_entry(key, **identity)


def _crypto_requirement(role: str = "input_0", **updates) -> dict:
    requirement = {
        "role": role, "domain": "crypto", "entity": "Solana",
        "instrument": "perp", "field": "close", "frequency": "daily",
        "adjustment_roll": "none",
    }
    requirement.update(updates)
    return requirement


def _claim_with_text(text: str) -> Claim:
    return Claim(
        claim_id="binding-crypto", statement=text, mechanism="test", scope="crypto",
        horizon="daily", source_id="binding-source", source_span=text,
        claimed_metric_quote="", applicable_strategy_class="unit",
    )


def _binding(role="input_0", requirement=None, declared_identifier="model-advisory") -> dict:
    return {
        "role": role,
        "declared_identifier": declared_identifier,
        "requirement": requirement or _spy_requirement(role),
    }


def _response(binding=None, identifier="model_input") -> dict:
    return {
        "module_id": "binding_unit",
        "strategy_class": "unit",
        "strategy_family": {"components": ["unit"], "method": "single"},
        "claim_translation": "test",
        "inputs": [identifier],
        "signal_logic": "test",
        "kill_criterion": "test",
        "unknowns": [],
        "data_bindings": [binding or _binding()],
    }


def _freeze_snapshot(monkeypatch, entries) -> None:
    monkeypatch.setattr(
        spec_gen,
        "_catalog_snapshot",
        lambda: {"entries": copy.deepcopy(entries), "hash": "snapshot-hash"},
    )


def test_snapshot_carries_structured_identity_and_coverage_but_missing_identity_is_empty(
        monkeypatch):
    class Catalog:
        def available(self):
            return ["missing", "spy"]

        def describe(self, name):
            if name == "missing":
                return {"quality": "gold", "provenance": "secret"}
            return {
                "identity": _spy_entry()["identity"],
                "coverage": ["2000-01-01", "2025-12-31"],
                "quality": "gold", "provenance": "secret", "values": [1, 2, 3],
            }

    monkeypatch.setattr(spec_gen, "load_catalog_loader", lambda _path: Catalog())
    snapshot = spec_gen._catalog_snapshot()

    assert snapshot["entries"][0] == {"key": "missing", "identity": {}}
    assert snapshot["entries"][1]["identity"]["entity"] == "sp500"
    assert snapshot["entries"][1]["coverage"] == ["2000-01-01", "2025-12-31"]
    assert "quality" not in snapshot["entries"][1]
    assert "provenance" not in snapshot["entries"][1]
    assert "values" not in snapshot["entries"][1]


def test_spy_requirement_resolves_without_llm_catalog_key():
    resolved = spec_gen._resolve_identity(
        _spy_requirement(), {"entries": [_spy_entry()]}
    )
    assert resolved == {"outcome": "exact_catalog", "catalog_key": "equity_spy"}


def test_futures_without_adjustment_is_ambiguous_and_names_adjustment():
    requirement = {
        "entity": "E-mini S&P 500", "instrument": "futures", "field": "close",
        "frequency": "daily",
    }
    resolved = spec_gen._resolve_identity(requirement, {"entries": _es_entries()})

    assert resolved["outcome"] == "needs_review"
    assert resolved["candidates"] == ["es_close_badj_daily", "es_close_daily"]
    assert resolved["distinguishing_dims"] == ["adjustment"]


def test_futures_adjustment_disambiguates_exactly():
    requirement = {
        "entity": "E-mini S&P 500", "instrument": "future", "field": "closing price",
        "frequency": "1d", "adjustment_roll": "backwards adjusted",
    }
    assert spec_gen._resolve_identity(requirement, {"entries": _es_entries()}) == {
        "outcome": "exact_catalog", "catalog_key": "es_close_badj_daily",
    }


def test_novel_entity_spelling_fails_closed_without_fuzzy_matching():
    requirement = _spy_requirement(entity="S and P five hundred ETF")
    assert spec_gen._resolve_identity(requirement, {"entries": [_spy_entry()]}) == {
        "outcome": "request_new", "reason": "no_exact_identity_match",
    }


def test_unknown_primary_dimension_needs_review_not_a_default():
    requirement = _spy_requirement(entity="unknown")
    resolved = spec_gen._resolve_identity(requirement, {"entries": [_spy_entry()]})
    assert resolved["outcome"] == "needs_review"
    assert resolved["reason"] == "underspecified_primary_identity"
    assert resolved["distinguishing_dims"] == ["entity"]


def test_coverage_is_checked_only_after_unique_identity_and_never_shops():
    required = _spy_requirement(
        required_coverage={"start": "1990-01-01", "end": "2025-12-31"}
    )
    short = _spy_entry(coverage=["2000-01-01", "2025-12-31"])
    tempting_proxy = _identity_entry(
        "es_long_history", entity="sp500", instrument="futures_continuous",
        field="close", frequency="daily", adjustment="back_adjusted",
    )
    tempting_proxy["coverage"] = ["1980-01-01", "2026-01-01"]

    resolved = spec_gen._resolve_identity(
        required, {"entries": [tempting_proxy, short]}
    )
    assert resolved["outcome"] == "request_new"
    assert resolved["reason"] == "required_coverage_unavailable"
    assert resolved["identity_match"] == "equity_spy"


def test_spy_and_es_do_not_collapse_and_crypto_venue_only_disambiguates_ties():
    spy_vs_es = spec_gen._resolve_identity(
        _spy_requirement(), {"entries": [_spy_entry(), *_es_entries()]}
    )
    assert spy_vs_es["catalog_key"] == "equity_spy"

    funding_identity = {
        "entity": "btc", "instrument": "swap_funding", "field": "funding_rate",
        "frequency": "daily", "adjustment": "none", "currency": "percent",
        "point_in_time": "static",
    }
    funding = [
        _identity_entry("funding_btc", **funding_identity, venue="binance"),
        _identity_entry("btc_okx_funding", **funding_identity, venue="okx"),
    ]
    base = {
        "entity": "bitcoin", "instrument": "funding", "field": "funding rate",
        "frequency": "1d",
    }
    assert spec_gen._resolve_identity(base, {"entries": funding})["outcome"] == "needs_review"
    assert spec_gen._resolve_identity(
        {**base, "venue": "OKX"}, {"entries": funding}
    ) == {"outcome": "exact_catalog", "catalog_key": "btc_okx_funding"}


@pytest.mark.parametrize(
    ("requirement_field", "catalog_field"),
    [
        ("open interest", "open_interest"),
        ("OI", "open_interest"),
        ("long liquidations", "long_liquidation_notional"),
        ("short liquidation", "short_liquidation_notional"),
    ],
)
def test_structural_derivatives_fields_bind_by_semantic_identity(
        requirement_field, catalog_field):
    """New structural fields stay discoverable without exposing a catalog key."""
    key = f"coinalyze_binance_btc_perp_{catalog_field}_daily"
    entry = _crypto_entry(
        key, "btc", "perp", field=catalog_field, venue="binance",
        point_in_time="vendor_historical",
    )
    requirement = {
        "entity": "Bitcoin", "instrument": "perpetual", "field": requirement_field,
        "frequency": "1d", "adjustment_roll": "none", "venue": "Binance",
    }

    assert spec_gen._resolve_identity(requirement, {"entries": [entry]}) == {
        "outcome": "exact_catalog", "catalog_key": key,
    }


def test_binding_contract_advertises_structural_derivatives_fields():
    contract = spec_gen._binding_contract()
    for field in (
        "open_interest",
        "long_liquidation_notional",
        "short_liquidation_notional",
    ):
        assert field in contract


@pytest.mark.parametrize(
    ("requirement_key", "conflicting_value", "matching_value"),
    [
        ("venue", "binance", "okx"),
        ("unit_currency", "percent", "usd"),
        ("point_in_time", "revised", "static"),
    ],
)
def test_unique_semantic_match_rejects_explicit_secondary_dimension_conflict(
        requirement_key, conflicting_value, matching_value):
    entry = _crypto_entry("sol_perp_close_daily_5y", "sol", "perp")

    conflict = spec_gen._resolve_identity(
        _crypto_requirement(**{requirement_key: conflicting_value}),
        {"entries": [entry]},
    )
    assert conflict == {
        "outcome": "request_new",
        "reason": "explicit_secondary_dimension_unavailable",
        "identity_match": "sol_perp_close_daily_5y",
        "dimension": {
            "unit_currency": "currency",
        }.get(requirement_key, requirement_key),
    }
    assert spec_gen._resolve_identity(
        _crypto_requirement(**{requirement_key: matching_value}),
        {"entries": [entry]},
    ) == {"outcome": "exact_catalog", "catalog_key": "sol_perp_close_daily_5y"}


@pytest.mark.parametrize("truthy", ["True", "true", "yes", "point_in_time"])
def test_truthy_point_in_time_binds_static_series(truthy):
    # An LLM boolean point_in_time stamp is a PIT-correctness requirement, which a
    # never-restated (static) catalog series satisfies -> exact_catalog, not blocked.
    entry = _crypto_entry("sol_perp_close_daily_5y", "sol", "perp")
    assert spec_gen._resolve_identity(
        _crypto_requirement(point_in_time=truthy), {"entries": [entry]},
    ) == {"outcome": "exact_catalog", "catalog_key": "sol_perp_close_daily_5y"}


def test_truthy_point_in_time_binds_settlement_series():
    entry = _crypto_entry(
        "sol_perp_close_daily_5y", "sol", "perp", point_in_time="settlement")
    assert spec_gen._resolve_identity(
        _crypto_requirement(point_in_time="True"), {"entries": [entry]},
    ) == {"outcome": "exact_catalog", "catalog_key": "sol_perp_close_daily_5y"}


def test_truthy_point_in_time_still_conflicts_with_revised_series():
    # A truthy PIT stamp must NOT bind a revised series -- that would smuggle
    # look-ahead/restatement exposure into a falsification engine.
    entry = _crypto_entry(
        "sol_perp_close_daily_5y", "sol", "perp", point_in_time="revised")
    result = spec_gen._resolve_identity(
        _crypto_requirement(point_in_time="True"), {"entries": [entry]})
    assert result["outcome"] == "request_new"
    assert result["dimension"] == "point_in_time"


@pytest.mark.parametrize("oov", ["first_release", "vintage", "as_reported"])
def test_out_of_vocab_point_in_time_stays_strict_against_revised(oov):
    # Unrecognized (non-boolean) PIT text is a real revision-semantics request and
    # must keep exact-match: it can never be silently relaxed onto a revised series.
    entry = _crypto_entry(
        "sol_perp_close_daily_5y", "sol", "perp", point_in_time="revised")
    result = spec_gen._resolve_identity(
        _crypto_requirement(point_in_time=oov), {"entries": [entry]})
    assert result["outcome"] == "request_new"
    assert result["dimension"] == "point_in_time"


def test_out_of_vocab_venue_still_blocks_after_pit_relaxation():
    # The PIT relaxation is dimension-scoped: an out-of-vocab venue is a REAL
    # alternative object and must still fail closed (the audit's Coinbase case).
    entry = _crypto_entry("sol_perp_close_daily_5y", "sol", "perp")
    result = spec_gen._resolve_identity(
        _crypto_requirement(venue="coinbase"), {"entries": [entry]})
    assert result["outcome"] == "request_new"
    assert result["dimension"] == "venue"


def test_truthy_point_in_time_does_not_choose_between_static_and_settlement():
    # If both a static and a settlement primary match survive, a truthy stamp is
    # compatible with both and must NOT pick one -> stays ambiguous (needs_review).
    entries = [
        _crypto_entry("sol_perp_close_static", "sol", "perp", point_in_time="static"),
        _crypto_entry(
            "sol_perp_close_settle", "sol", "perp", point_in_time="settlement"),
    ]
    result = spec_gen._resolve_identity(
        _crypto_requirement(point_in_time="True"), {"entries": entries})
    assert result["outcome"] == "needs_review"
    assert result["reason"] == "ambiguous_exact_identity"


def test_mcp_claim_drops_declared_series_quote_outside_its_frozen_text():
    from penrose import mcp_server

    claim = mcp_server._claim_obj({
        "statement": "Test the Solana perpetual-close relationship.",
        "data_provenance": {"declared_series": [{
            "identifier": "sol_perp_close_daily_5y",
            "quote": "## Data\nsol_perp_close_daily_5y",
        }]},
    }, 1)

    assert "declared_series" not in claim.data_provenance
    assert claim.data_provenance["declared_series_rejections"] == [{
        "identifier": "sol_perp_close_daily_5y",
        "reason": "declared_series_quote_not_claim_local",
    }]


def test_missing_identity_never_matches_and_catalog_order_is_irrelevant():
    entries = [_spy_entry(), {"key": "advisory_only", "identity": {}}]
    first = spec_gen._resolve_identity(_spy_requirement(), {"entries": entries})
    second = spec_gen._resolve_identity(
        _spy_requirement(), {"entries": list(reversed(entries))}
    )
    assert first == second == {"outcome": "exact_catalog", "catalog_key": "equity_spy"}


def test_llm_requirement_is_projected_and_new_resolution_record_is_frozen(
        monkeypatch, tmp_path):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    monkeypatch.setattr(
        spec_gen.llm,
        "call_json",
        lambda *args, **kwargs: (_response(), types.SimpleNamespace(model="unit-model")),
    )

    spec = spec_gen._llm_spec(_claim(), _source())
    assert spec["inputs"] == ["equity_spy"]
    assert spec["version"] == 10
    resolution = spec["data_binding_resolution"]
    assert resolution["schema"] == "deterministic_identity_named_key_v6"
    assert resolution["resolver_method"] == "deterministic_identity_named_key_v6"
    assert resolution["schema_version"] == 10
    assert resolution["prompt_version"] == "catalog-requirement-v3"
    assert resolution["catalog_snapshot_hash"] == "snapshot-hash"
    assert resolution["alias_map_hash"] == spec_gen._IDENTITY_ALIAS_MAP_HASH
    assert resolution["bindings"][0]["requirement"] == _spy_requirement()
    assert resolution["bindings"][0]["catalog_key"] == "equity_spy"
    assert "reconciled_input_roles" not in resolution

    persisted = spec_gen.generate_spec(
        _claim(), _source(), use_llm=True, specs_dir=tmp_path
    )
    body = yaml.safe_load((tmp_path / "binding-c1.yaml").read_text())
    assert body["data_binding_resolution"] == persisted["data_binding_resolution"]


def test_binding_contract_explains_raw_leaves_for_ratio_and_breadth():
    contract = spec_gen._binding_contract()

    assert "BIND RAW LEAF SERIES, NEVER COMPUTED QUANTITIES" in contract
    assert "ETH/BTC ratio trend" in contract
    assert "breadth over N assets" in contract
    assert "even when N is 20+" in contract


@pytest.mark.parametrize(
    ("inputs", "requirements", "entries"),
    [
        (
            ["eth_close", "btc_close"],
            [
                _crypto_requirement("input_0", entity="Ethereum"),
                _crypto_requirement("input_1", entity="Bitcoin"),
            ],
            [
                _crypto_entry("eth_perp_close", "ethereum", "perp"),
                _crypto_entry("btc_perp_close", "bitcoin", "perp"),
            ],
        ),
        (
            ["btc_high", "btc_low", "btc_close"],
            [
                _crypto_requirement("input_0", entity="Bitcoin", field="high"),
                _crypto_requirement("input_1", entity="Bitcoin", field="low"),
                _crypto_requirement("input_2", entity="Bitcoin", field="close"),
            ],
            [
                _crypto_entry("btc_perp_high", "bitcoin", "perp", field="high"),
                _crypto_entry("btc_perp_low", "bitcoin", "perp", field="low"),
                _crypto_entry("btc_perp_close", "bitcoin", "perp"),
            ],
        ),
    ],
    ids=["ratio-two-leaves", "adx-three-ohlc-leaves"],
)
def test_derived_quantities_bind_only_their_raw_leaf_inputs(
        inputs, requirements, entries):
    parsed = _response(identifier=inputs[0])
    parsed["inputs"] = inputs
    parsed["signal_logic"] = "compute the derived quantity from the raw leaves"
    parsed["data_bindings"] = [
        _binding(f"input_{index}", requirement, inputs[index])
        for index, requirement in enumerate(requirements)
    ]

    projected = spec_gen._validate_and_project_bindings(
        parsed, {"entries": entries, "hash": "snapshot-hash"}, None
    )

    bindings = projected["data_binding_resolution"]["bindings"]
    assert [binding["role"] for binding in bindings] == [
        f"input_{index}" for index in range(len(inputs))
    ]
    assert all("ratio" not in binding["role"] for binding in bindings)
    assert all("adx" not in binding["role"] for binding in bindings)


def test_breadth_with_twenty_two_raw_leaves_requires_twenty_two_bindings():
    inputs = [f"asset_{index}_close" for index in range(22)]
    parsed = _response(identifier=inputs[0])
    parsed["inputs"] = inputs
    parsed["signal_logic"] = "breadth is the fraction above each own moving average"
    parsed["data_bindings"] = [
        _binding(
            f"input_{index}",
            _crypto_requirement(f"input_{index}", entity=f"Asset {index}"),
            identifier,
        )
        for index, identifier in enumerate(inputs)
    ]
    entries = [
        _crypto_entry(f"asset_{index}_perp_close", f"asset{index}", "perp")
        for index in range(22)
    ]

    projected = spec_gen._validate_and_project_bindings(
        parsed, {"entries": entries, "hash": "snapshot-hash"}, None
    )

    bindings = projected["data_binding_resolution"]["bindings"]
    assert len(projected["inputs"]) == len(bindings) == 22
    assert [binding["role"] for binding in bindings] == [
        f"input_{index}" for index in range(22)
    ]
    assert all("breadth" not in binding["role"] for binding in bindings)


def test_absent_or_missing_binding_roles_are_typed_pure_omissions():
    parsed = _response(identifier="eth_close")
    parsed["inputs"] = ["eth_close", "btc_close"]
    parsed.pop("data_bindings")

    with pytest.raises(spec_gen.DataBindingsIncomplete) as absent:
        spec_gen._validate_and_project_bindings(
            parsed, {"entries": [], "hash": "snapshot-hash"}, None
        )

    assert absent.value.failure_code == "data_bindings_incomplete"
    assert absent.value.binding_repair_contract == {
        "inputs": ["eth_close", "btc_close"],
        "executable_roles": [],
        "missing_roles": ["input_0", "input_1"],
    }

    missing_named_role = _response(identifier="eth_close")
    missing_named_role["predictor"] = "eth_close"
    with pytest.raises(spec_gen.DataBindingsIncomplete) as incomplete:
        spec_gen._validate_and_project_bindings(
            missing_named_role, {"entries": [], "hash": "snapshot-hash"}, None
        )
    assert incomplete.value.missing_roles == ["predictor"]


def test_omission_feedback_is_catalog_blind_and_repeats_only_input_labels():
    feedback = spec_gen.data_bindings_incomplete_feedback({
        "inputs": ["eth_close", "btc_close"],
        "executable_roles": [],
        "missing_roles": ["input_0", "input_1"],
    })

    assert "inputs [eth_close, btc_close]" in feedback
    assert "input_0, input_1" in feedback
    assert "catalog_key" not in feedback
    assert "declared_series" not in feedback


def test_redundant_scalar_binding_for_same_input_identity_is_collapsed(monkeypatch):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    declared_identifier = "strategy.underlying_price.spy_close"
    response = _response(identifier=declared_identifier)
    response["data_bindings"] = [
        _binding(
            "input_0", _spy_requirement("input_0"), declared_identifier
        ),
        _binding(
            "strategy_series",
            _spy_requirement("strategy_series"),
            declared_identifier,
        ),
    ]
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *a, **k: (response, None))

    spec = spec_gen._llm_spec(_claim(), _source())

    resolution = spec["data_binding_resolution"]
    assert spec["inputs"] == ["equity_spy"]
    assert [binding["role"] for binding in resolution["bindings"]] == ["input_0"]
    assert resolution["bindings"][0]["catalog_key"] == "equity_spy"
    assert resolution["collapsed_redundant_bindings"] == ["strategy_series"]


def test_duplicate_input_labels_reconcile_ohlc_by_declared_identifier(monkeypatch):
    _freeze_snapshot(
        monkeypatch,
        [_qqq_entry("close"), _qqq_entry("high"), _qqq_entry("low")],
    )
    response = _response(identifier="qqq_close")
    response["inputs"] = ["qqq_close", "qqq_high", "qqq_low"]
    response["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        _binding("input_0", _qqq_requirement("input_0", "high"), "qqq_high"),
        _binding("input_0", _qqq_requirement("input_0", "low"), "qqq_low"),
        _binding("input_9", _qqq_requirement("input_9", "open"), "qqq_open"),
    ]
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *a, **k: (response, None))

    spec = spec_gen._llm_spec(_claim(), _source())

    assert spec["inputs"] == [
        "equity_qqq_close", "equity_qqq_high", "equity_qqq_low",
    ]
    resolution = spec["data_binding_resolution"]
    assert [binding["role"] for binding in resolution["bindings"]] == [
        "input_0", "input_1", "input_2",
    ]
    assert [binding["catalog_key"] for binding in resolution["bindings"]] == [
        "equity_qqq_close", "equity_qqq_high", "equity_qqq_low",
    ]
    assert resolution["reconciled_input_roles"] == [
        "input_0", "input_1", "input_2",
    ]
    assert resolution["ignored_input_bindings"] == [{
        "role": "input_9",
        "declared_identifier": "qqq_open",
    }]


@pytest.mark.parametrize(
    ("inputs", "bindings"),
    [
        pytest.param(
            ["qqq_close", "qqq_high"],
            [
                _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
                _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_high"),
            ],
            id="duplicate-requirement-identity",
        ),
        pytest.param(
            ["qqq_close", "qqq_close"],
            [
                _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
                _binding("input_0", _qqq_requirement("input_0", "high"), "qqq_high"),
            ],
            id="duplicate-input-identifiers",
        ),
    ],
)
def test_input_role_recovery_structural_ambiguity_still_fails_closed(
        inputs, bindings):
    parsed = _response(identifier=inputs[0])
    parsed["inputs"] = inputs
    parsed["data_bindings"] = bindings
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    with pytest.raises(SpecInvalid) as caught:
        spec_gen._validate_and_project_bindings(
            copy.deepcopy(parsed), snapshot, None
        )

    assert spec_gen._request_projection_after_binding_failure(
        copy.deepcopy(parsed), snapshot, None, caught.value
    ) is None


def test_unbound_input_slot_freezes_unknown_and_blocks_whole_claim_for_review():
    parsed = _response(identifier="qqq_close")
    parsed["inputs"] = ["qqq_close", "qqq_high"]
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        _binding("input_0", _qqq_requirement("input_0", "open"), "qqq_open"),
    ]
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    bindings = projected["data_binding_resolution"]["bindings"]

    assert bindings[0]["outcome"] == "exact_catalog"
    assert bindings[1]["outcome"] == "needs_review"
    assert bindings[1]["resolution_reason"] == "underspecified_primary_identity"
    assert all(
        value == "unknown"
        for key, value in bindings[1]["requirement"].items()
        if key != "role"
    )
    assert _structured_request_new_requirements(projected) == []
    assert projected["binding_validation_failure"]["routing"] == "needs_review"
    assert "input slot 'input_1'" in projected["binding_validation_failure"]["reason"]
    assert run._p6_binding_review(_claim(), projected, DataBundle()) is not None


def test_duplicate_input_full_requirement_must_include_required_coverage():
    parsed = _response(identifier="qqq_close")
    parsed["inputs"] = ["qqq_close", "qqq_high"]
    close = _qqq_requirement("input_0", "close")
    close["required_coverage"] = {
        "start": "2010-01-01", "end": "2020-01-01",
    }
    conflicting_close = copy.deepcopy(close)
    conflicting_close["required_coverage"]["start"] = "2011-01-01"
    parsed["data_bindings"] = [
        _binding("input_0", close, "qqq_close"),
        _binding("input_0", conflicting_close, "qqq_close"),
        _binding("input_0", _qqq_requirement("input_0", "high"), "qqq_high"),
    ]
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    assert resolution["bindings"][0]["outcome"] == "needs_review"
    assert resolution["bindings"][1]["outcome"] == "exact_catalog"
    assert resolution["refused_input_slots"][0]["role"] == "input_0"
    assert "conflicting duplicate" in resolution["refused_input_slots"][0]["reason"]
    assert _structured_request_new_requirements(projected) == []


def test_identical_duplicate_input_requirements_collapse_deterministically():
    parsed = _response(identifier="qqq_close")
    parsed["inputs"] = ["qqq_close", "qqq_high"]
    parsed["data_bindings"] = [
        _binding("input_7", _qqq_requirement("input_7", "close"), "qqq_close"),
        _binding("input_0", _qqq_requirement("input_0", "high"), "qqq_high"),
        _binding("input_3", _qqq_requirement("input_3", "close"), "qqq_close"),
    ]
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    assert projected["inputs"] == ["equity_qqq_close", "equity_qqq_high"]
    assert resolution["collapsed_input_bindings"] == [{
        "role": "input_0",
        "declared_identifier": "qqq_close",
        "collapsed_count": 1,
    }]
    assert resolution["collapsed_redundant_bindings"] == ["input_7"]


def test_trusted_input_labels_remain_authoritative_and_skip_fallback():
    parsed = _response(identifier="qqq_close")
    parsed["inputs"] = ["qqq_close", "qqq_high"]
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_high"),
        _binding("input_1", _qqq_requirement("input_1", "high"), "qqq_close"),
    ]
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    assert projected["inputs"] == ["equity_qqq_close", "equity_qqq_high"]
    assert "input_role_recovery_fallback" not in resolution
    assert "reconciled_input_roles" not in resolution
    assert "ignored_input_bindings" not in resolution


def test_relationship_signal_fallback_requires_alias_coherence():
    parsed = _response(identifier="qqq_close")
    parsed.update({
        "claim_type": "relationship_signal",
        "inputs": ["qqq_close", "qqq_high"],
        "predictor": "qqq_high",
        "target": "qqq_close",
    })
    parsed["data_bindings"] = [
        _binding("input_7", _qqq_requirement("input_7", "close"), "qqq_close"),
        _binding("input_7", _qqq_requirement("input_7", "high"), "qqq_high"),
        _binding("predictor", _qqq_requirement("predictor", "high"), "qqq_high"),
        _binding("target", _qqq_requirement("target", "close"), "qqq_close"),
    ]
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed),
        snapshot,
        None,
        claim_type="relationship_signal",
    )

    failure = projected["binding_validation_failure"]
    assert failure["routing"] == "needs_review"
    assert "alias coherence failed" in failure["reason"]
    assert [
        binding["outcome"]
        for binding in projected["data_binding_resolution"]["bindings"][:2]
    ] == ["needs_review", "needs_review"]
    assert _structured_request_new_requirements(projected) == []


def test_distinct_input_slots_resolving_to_same_catalog_key_fail_closed():
    parsed = _response(identifier="spy_primary")
    parsed["inputs"] = ["spy_primary", "spy_secondary"]
    parsed["data_bindings"] = [
        _binding(
            "input_0", _spy_requirement("input_0"), "spy_primary"
        ),
        _binding(
            "input_1",
            _spy_requirement("input_1", venue="tiingo"),
            "spy_secondary",
        ),
    ]
    snapshot = {"entries": [_spy_entry()], "hash": "snapshot-hash"}

    with pytest.raises(
            SpecInvalid, match="same exact catalog key") as caught:
        spec_gen._validate_and_project_bindings(
            copy.deepcopy(parsed), snapshot, None
        )

    assert spec_gen._request_projection_after_binding_failure(
        copy.deepcopy(parsed), snapshot, None, caught.value
    ) is None


def test_extra_unmatched_input_binding_is_ignored_by_slot_driven_fallback():
    requirement = _spy_requirement()
    ignored = []
    surplus = []
    fallback = []
    by_role = spec_gen._recover_binding_roles(
        [("input_0", "first", ("inputs", 0))],
        [
            _binding("input_0", requirement, "first"),
            _binding("input_0", requirement, "second"),
        ],
        ignored_input_bindings=ignored,
        surplus_input_bindings=surplus,
        fallback_input_recovery=fallback,
    )

    assert set(by_role) == {"input_0"}
    assert by_role["input_0"]["declared_identifier"] == "first"
    assert ignored == [{"role": "input_0", "declared_identifier": "second"}]
    assert surplus == [_binding("input_0", requirement, "second")]
    assert fallback == [True]


def test_trading_strategy_promotes_exact_surplus_ibs_inputs():
    parsed = _response(identifier="qqq_close")
    parsed["claim_type"] = "trading_strategy"
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        _binding("input_2", _qqq_requirement("input_2", "low"), "qqq_low"),
        _binding("input_1", _qqq_requirement("input_1", "high"), "qqq_high"),
    ]
    snapshot = {
        "entries": [
            _qqq_entry("close"), _qqq_entry("high"), _qqq_entry("low"),
        ],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    assert projected["inputs"] == [
        "equity_qqq_close", "equity_qqq_high", "equity_qqq_low",
    ]
    assert resolution["promoted_input_bindings"] == [
        {
            "role": "input_1",
            "declared_identifier": "qqq_high",
            "catalog_key": "equity_qqq_high",
            "requirement": _qqq_requirement("input_1", "high"),
        },
        {
            "role": "input_2",
            "declared_identifier": "qqq_low",
            "catalog_key": "equity_qqq_low",
            "requirement": _qqq_requirement("input_2", "low"),
        },
    ]
    assert "ignored_input_bindings" not in resolution
    assert spec_input_names(projected) == [
        "equity_qqq_close", "equity_qqq_high", "equity_qqq_low",
    ]


def test_trading_strategy_malformed_surplus_requirement_stays_ignored():
    # Invariant 5 (fail-soft): a surplus input-family binding whose requirement is
    # malformed must never crash promotion and must never be promoted; it stays a
    # plain ignored binding. Guards spec_gen.py:2234-2237 against silent breakage.
    parsed = _response(identifier="qqq_close")
    parsed["claim_type"] = "trading_strategy"
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        {
            "role": "input_1",
            "declared_identifier": "qqq_high",
            "requirement": "not-a-structured-requirement",
        },
    ]
    snapshot = {
        "entries": [_qqq_entry("close"), _qqq_entry("high")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    # close resolved as the only input; the malformed surplus was not promoted.
    assert projected["inputs"] == ["equity_qqq_close"]
    assert "promoted_input_bindings" not in resolution
    assert spec_input_names(projected) == ["equity_qqq_close"]
    # it remains a plain ignored binding (fail-soft), not dropped into promotion.
    assert {"role": "input_1", "declared_identifier": "qqq_high"} in (
        resolution.get("ignored_input_bindings") or []
    )


def test_trading_strategy_does_not_promote_request_new_surplus():
    parsed = _response(identifier="qqq_close")
    parsed["claim_type"] = "trading_strategy"
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        _binding("input_9", _qqq_requirement("input_9", "volume"), "qqq_volume"),
    ]
    snapshot = {
        "entries": [_qqq_entry("close")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    assert projected["inputs"] == ["equity_qqq_close"]
    assert "promoted_input_bindings" not in resolution
    assert resolution["ignored_input_bindings"] == [{
        "role": "input_9",
        "declared_identifier": "qqq_volume",
    }]
    assert all(
        not name.startswith("request_new_")
        for name in spec_input_names(projected)
    )


def test_relationship_signal_does_not_promote_exact_surplus_inputs():
    parsed = _response(identifier="qqq_close")
    parsed.update({
        "claim_type": "relationship_signal",
        "inputs": ["qqq_close", "qqq_high"],
        "predictor": "qqq_close",
        "target": "qqq_high",
    })
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        _binding("input_1", _qqq_requirement("input_1", "high"), "qqq_high"),
        _binding("input_9", _qqq_requirement("input_9", "low"), "qqq_low"),
        _binding("predictor", _qqq_requirement("predictor", "close"), "qqq_close"),
        _binding("target", _qqq_requirement("target", "high"), "qqq_high"),
    ]
    snapshot = {
        "entries": [
            _qqq_entry("close"), _qqq_entry("high"), _qqq_entry("low"),
        ],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed),
        snapshot,
        None,
        claim_type="relationship_signal",
    )
    resolution = projected["data_binding_resolution"]

    assert projected["inputs"] == ["equity_qqq_close", "equity_qqq_high"]
    assert "promoted_input_bindings" not in resolution
    assert resolution["ignored_input_bindings"] == [{
        "role": "input_9",
        "declared_identifier": "qqq_low",
    }]


def test_surplus_input_promotion_order_is_deterministic():
    snapshot = {
        "entries": [
            _qqq_entry("low"), _qqq_entry("close"), _qqq_entry("high"),
        ],
        "hash": "snapshot-hash",
    }

    def project(surplus):
        parsed = _response(identifier="qqq_close")
        parsed["claim_type"] = "trading_strategy"
        parsed["data_bindings"] = [
            _binding(
                "input_0",
                _qqq_requirement("input_0", "close"),
                "qqq_close",
            ),
            *surplus,
        ]
        return spec_gen._validate_and_project_bindings(
            copy.deepcopy(parsed), snapshot, None
        )

    high = _binding(
        "input_7", _qqq_requirement("input_7", "high"), "qqq_high"
    )
    low = _binding(
        "input_3", _qqq_requirement("input_3", "low"), "qqq_low"
    )
    first = project([low, high])
    second = project([high, low])

    assert first["inputs"] == second["inputs"] == [
        "equity_qqq_close", "equity_qqq_high", "equity_qqq_low",
    ]
    assert (
        first["data_binding_resolution"]["promoted_input_bindings"]
        == second["data_binding_resolution"]["promoted_input_bindings"]
    )


def test_surplus_input_duplicate_exact_key_stays_ignored_without_slot_error():
    parsed = _response(identifier="qqq_close")
    parsed["claim_type"] = "trading_strategy"
    parsed["data_bindings"] = [
        _binding("input_0", _qqq_requirement("input_0", "close"), "qqq_close"),
        _binding(
            "input_8",
            _qqq_requirement("input_8", "close"),
            "qqq_close_duplicate",
        ),
    ]
    snapshot = {
        "entries": [_qqq_entry("close")],
        "hash": "snapshot-hash",
    }

    projected = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None
    )
    resolution = projected["data_binding_resolution"]

    assert projected["inputs"] == ["equity_qqq_close"]
    assert "promoted_input_bindings" not in resolution
    assert resolution["ignored_input_bindings"] == [{
        "role": "input_8",
        "declared_identifier": "qqq_close_duplicate",
    }]


def test_redundant_scalar_with_different_requirement_identity_still_rejects():
    with pytest.raises(SpecInvalid, match="unexpected or duplicate data binding role"):
        spec_gen._recover_binding_roles(
            [("input_0", "same", ("inputs", 0))],
            [
                _binding("input_0", _spy_requirement("input_0"), "same"),
                _binding(
                    "strategy_series",
                    _spy_requirement("strategy_series", field="open"),
                    "same",
                ),
            ],
        )


def test_duplicate_named_role_with_same_identity_collapses():
    # A signal formula that references `close` more than once makes the LLM emit
    # signal_identifier_close twice with the SAME requirement identity. That is a
    # redundant restatement, not a conflict, and must collapse rather than block.
    collapsed = []
    by_role = spec_gen._recover_binding_roles(
        [("signal_identifier_close", "close", ("signal_identifier", "close"))],
        [
            _binding("signal_identifier_close", _spy_requirement("signal_identifier_close"), "close"),
            _binding("signal_identifier_close", _spy_requirement("signal_identifier_close"), "close"),
        ],
        collapsed_redundant_bindings=collapsed,
    )
    assert set(by_role) == {"signal_identifier_close"}
    assert collapsed == ["signal_identifier_close"]


def test_duplicate_named_role_with_conflicting_identity_still_rejects():
    with pytest.raises(SpecInvalid, match="unexpected or duplicate data binding role"):
        spec_gen._recover_binding_roles(
            [("signal_identifier_close", "close", ("signal_identifier", "close"))],
            [
                _binding("signal_identifier_close", _spy_requirement("signal_identifier_close", field="close"), "close"),
                _binding("signal_identifier_close", _spy_requirement("signal_identifier_close", field="open"), "close"),
            ],
        )


def test_genuinely_unmapped_binding_identifier_still_rejects():
    with pytest.raises(SpecInvalid, match="unexpected or duplicate data binding role"):
        spec_gen._recover_binding_roles(
            [("input_0", "mapped", ("inputs", 0))],
            [
                _binding("input_0", _spy_requirement("input_0"), "mapped"),
                _binding(
                    "strategy_series",
                    _spy_requirement("strategy_series"),
                    "novel",
                ),
            ],
        )


def test_llm_catalog_key_outcome_and_declared_identifier_are_advisory_only(monkeypatch):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    binding = _binding(declared_identifier="invented_series")
    binding.update({
        "outcome": "proxy_candidate", "catalog_key": "smuggled_key",
        "same_underlying": True, "proxy_reason": "please use it",
    })
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *a, **k: (_response(binding), None))

    spec = spec_gen._llm_spec(_claim(), _source())
    frozen = spec["data_binding_resolution"]["bindings"][0]
    assert spec["inputs"] == ["equity_spy"]
    assert frozen["catalog_key"] == "equity_spy"
    assert frozen["outcome"] == "exact_catalog"
    assert frozen["declared_identifier"] == "invented_series"
    assert spec["data_binding_resolution"]["proxy_bound"] is False


def test_claim_text_named_perp_key_never_overrides_explicit_spot_requirement(monkeypatch):
    perp = _crypto_entry("sol_perp_close_daily_5y", "sol", "perp")
    spot = _crypto_entry("sol_okx_spot_daily", "sol", "spot")
    _freeze_snapshot(monkeypatch, [perp, spot])
    requirement = _crypto_requirement(instrument="spot")
    monkeypatch.setattr(
        spec_gen.llm,
        "call_json",
        lambda *a, **k: (_response(_binding(requirement=requirement)), None),
    )

    spec = spec_gen._llm_spec(
        _claim_with_text("Test `sol_perp_close_daily_5y` momentum."), _source()
    )
    binding = spec["data_binding_resolution"]["bindings"][0]

    assert binding["outcome"] == "needs_review"
    assert binding["resolution_reason"] == "named_key_entity_conflict"


def test_named_key_negation_in_claim_text_is_inert(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
    ])
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement(instrument="perp"))),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="CLOSE only — no volume/high/low: sol_perp_close_daily_5y.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "exact_catalog"


def test_weekly_prose_is_inert_when_requirement_is_daily(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
    ])
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement())),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="Use weekly Solana prices: sol_perp_close_daily_5y.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "exact_catalog"


def test_options_prose_is_inert_when_requirement_is_perp(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
    ])
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement())),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="Use Solana options: sol_perp_close_daily_5y.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "exact_catalog"


def test_snapshot_identity_words_in_prose_are_inert(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry(
            "sol_perp_midpoint_daily_5y", "sol", "perp", field="midpoint"
        ),
        _crypto_entry("sol_perp_mark_daily_5y", "sol", "perp", field="mark"),
    ])
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement(field="midpoint"))),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="Use the mark field: sol_perp_midpoint_daily_5y.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "exact_catalog"


@pytest.mark.parametrize("contradiction", ["spot", "spot market"])
def test_named_key_text_grounded_instrument_contradiction_needs_review(
        monkeypatch, contradiction):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
    ])
    parsed = _response(_binding(requirement=_crypto_requirement(instrument="spot")))
    projected = spec_gen._validate_and_project_bindings(
        parsed,
        spec_gen._catalog_snapshot(),
        None,
        claim_text=(
            f"Use {contradiction} prices, not another venue: "
            "sol_perp_close_daily_5y."
        ),
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "needs_review"
    assert binding["resolution_reason"] == "named_key_entity_conflict"


def test_named_key_for_unbound_entity_requires_review(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
    ])
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement())),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="Momentum in eth_perp_close_daily_5y.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "needs_review"
    assert binding["resolution_reason"] == "named_key_unbound_entity"
    assert binding["candidates"] == ["eth_perp_close_daily_5y"]


def test_spaced_series_description_is_not_literal_named_key_provenance(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
    ])
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement())),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="SOL perp close daily 5y has momentum.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "exact_catalog"
    assert binding["binding_basis"] == "semantic_identity"
    assert "named_key_evidence" not in binding


def test_declared_key_cannot_override_clean_semantic_resolution(monkeypatch):
    perp = _crypto_entry("sol_perp_close_daily_5y", "sol", "perp")
    spot = _crypto_entry("sol_okx_spot_daily", "sol", "spot")
    _freeze_snapshot(monkeypatch, [perp, spot])
    parsed = _response(_binding(requirement=_crypto_requirement(instrument="spot")))

    projected = spec_gen._validate_and_project_bindings(
        parsed,
        spec_gen._catalog_snapshot(),
        None,
        claim_text="The claim tests spot prices.",
        claim_data_provenance={"declared_series": [{
            "identifier": "sol_perp_close_daily_5y",
            "quote": "## Data\nsol_perp_close_daily_5y",
        }]},
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "needs_review"
    assert binding["resolution_reason"] == "named_key_vs_semantic_conflict"


def test_same_entity_named_keys_are_ambiguous_without_semantic_disambiguation(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("sol_okx_spot_daily", "sol", "spot"),
    ])
    requirement = _crypto_requirement(field="open")
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=requirement)),
        spec_gen._catalog_snapshot(),
        None,
        claim_text="Compare sol_perp_close_daily_5y with sol_okx_spot_daily.",
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "needs_review"
    assert binding["resolution_reason"] == "named_key_entity_conflict"


@pytest.mark.parametrize(
    ("claim_text", "instrument", "expected"),
    [
        ("Test Solana.", "perp", "needs_review"),
        ("Test Solana perp.", "perp", "exact_catalog"),
        ("Test Solana spot.", "spot", "exact_catalog"),
    ],
)
def test_spot_perp_choice_requires_claim_text_grounding(
        claim_text, instrument, expected):
    snapshot = {"entries": [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("sol_okx_spot_daily", "sol", "spot"),
    ], "hash": "snapshot-hash"}
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement(instrument=instrument))),
        snapshot,
        None,
        claim_text=claim_text,
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == expected
    if expected == "needs_review":
        assert binding["resolution_reason"] == "instrument_ungrounded_among_variants"


def test_statarb_named_keys_associate_to_roles_by_entity(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("sol_okx_spot_daily", "sol", "spot"),
    ])
    parsed = _response(identifier="sol_alias")
    parsed["inputs"] = ["sol_alias", "eth_alias"]
    parsed["data_bindings"] = [
        _binding("input_0", _crypto_requirement(
            "input_0", instrument="perp", field="close"
        ), "sol_alias"),
        _binding("input_1", _crypto_requirement(
            "input_1", entity="Ethereum", instrument="perp", field="close"
        ), "eth_alias"),
    ]
    spec = spec_gen._validate_and_project_bindings(
        parsed,
        spec_gen._catalog_snapshot(),
        None,
        claim_text="Pair sol_perp_close_daily_5y with eth_perp_close_daily_5y.",
    )
    assert spec["inputs"] == ["sol_perp_close_daily_5y", "eth_perp_close_daily_5y"]
    assert [item["binding_basis"] for item in spec["data_binding_resolution"]["bindings"]] == [
        "declared_key", "declared_key",
    ]


def test_claim_local_declared_series_binds_each_statarb_role(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("sol_okx_spot_daily", "sol", "spot"),
    ])
    parsed = _response(identifier="sol_alias")
    parsed["inputs"] = ["sol_alias", "eth_alias"]
    parsed["data_bindings"] = [
        _binding("input_0", _crypto_requirement("input_0"), "sol_alias"),
        _binding("input_1", _crypto_requirement(
            "input_1", entity="Ethereum"
        ), "eth_alias"),
    ]
    quote = "## Data\neth_perp_close_daily_5y\nsol_perp_close_daily_5y"
    spec = spec_gen._validate_and_project_bindings(
        parsed, spec_gen._catalog_snapshot(), None,
        claim_text="The paired perpetual-close relationship is tested.",
        claim_data_provenance={"declared_series": [
            {"identifier": "eth_perp_close_daily_5y", "quote": quote},
            {"identifier": "sol_perp_close_daily_5y", "quote": quote},
        ]},
        source_text_sha256="source-sha",
    )
    bindings = spec["data_binding_resolution"]["bindings"]
    assert spec["inputs"] == ["sol_perp_close_daily_5y", "eth_perp_close_daily_5y"]
    assert [binding["binding_basis"] for binding in bindings] == [
        "declared_key", "declared_key",
    ]
    assert bindings[0]["named_key_evidence"] == {
        "identifier": "sol_perp_close_daily_5y",
        "quote": quote,
        "source_text_sha256": "source-sha",
        "snapshot_hash": "snapshot-hash",
        "compared_dimensions": [
            {"dimension": "entity", "derived": "sol", "key_value": "sol"},
            {"dimension": "instrument", "derived": "perp", "key_value": "perp"},
            {"dimension": "field", "derived": "close", "key_value": "close"},
            {"dimension": "frequency", "derived": "daily", "key_value": "daily"},
            {"dimension": "adjustment", "derived": "none", "key_value": "none"},
        ],
    }


def test_declared_series_coverage_rejects_synthetic_ratio_input(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("btc_perp_close_daily_5y", "btc", "perp"),
    ])
    parsed = _response(identifier="eth_btc_ratio")
    parsed["data_bindings"] = [_binding(
        "input_0",
        _crypto_requirement("input_0", entity="ETH/BTC"),
        "eth_btc_ratio",
    )]
    provenance = {"declared_series": [
        {"identifier": "eth_perp_close_daily_5y", "quote": "ETH", "required": True},
        {"identifier": "btc_perp_close_daily_5y", "quote": "BTC", "required": True},
    ]}

    with pytest.raises(
        spec_gen.DeclaredSeriesCoverageMismatch,
        match="declared_series_coverage_mismatch",
    ) as caught:
        spec_gen._validate_and_project_bindings(
            parsed, spec_gen._catalog_snapshot(), None,
            claim_data_provenance=provenance,
        )

    assert caught.value.declared_keys == [
        "btc_perp_close_daily_5y", "eth_perp_close_daily_5y",
    ]
    assert caught.value.missing_keys == caught.value.declared_keys


def test_declared_series_coverage_presumes_unmarked_uncovered_input_required(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("btc_perp_close_daily_5y", "btc", "perp"),
    ])
    parsed = _response(identifier="eth_alias")
    parsed["inputs"] = ["eth_alias"]
    parsed["data_bindings"] = [_binding(
        "input_0", _crypto_requirement("input_0", entity="Ethereum"), "eth_alias",
    )]
    provenance = {"declared_series": [
        {"identifier": "eth_perp_close_daily_5y", "quote": "ETH"},
        {"identifier": "btc_perp_close_daily_5y", "quote": "BTC"},
    ]}

    with pytest.raises(
        spec_gen.DeclaredSeriesCoverageMismatch,
        match="declared_series_coverage_mismatch",
    ) as caught:
        spec_gen._validate_and_project_bindings(
            parsed, spec_gen._catalog_snapshot(), None,
            claim_data_provenance=provenance,
        )

    assert caught.value.declared_keys == [
        "btc_perp_close_daily_5y", "eth_perp_close_daily_5y",
    ]
    assert "btc_perp_close_daily_5y" in caught.value.missing_keys


def test_declared_series_coverage_rejects_eth_padding_for_btc_floor(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("btc_perp_close_daily_5y", "btc", "perp"),
    ])
    plan = [
        ("input_0", "eth_alias", ("inputs", 0)),
        ("input_1", "eth_alias_2", ("inputs", 1)),
    ]
    by_role = {
        "input_0": {
            "role": "input_0", "catalog_key": "eth_perp_close_daily_5y",
            "requirement": _crypto_requirement("input_0", entity="Ethereum"),
        },
        "input_1": {
            "role": "input_1", "catalog_key": "eth_perp_close_daily_5y",
            "requirement": _crypto_requirement("input_1", entity="Ethereum"),
        },
    }
    provenance = {"declared_series": [
        {"identifier": "eth_perp_close_daily_5y", "quote": "ETH", "required": True},
        {"identifier": "btc_perp_close_daily_5y", "quote": "BTC", "required": True},
    ]}

    with pytest.raises(
        spec_gen.DeclaredSeriesCoverageMismatch,
        match="declared_series_coverage_mismatch",
    ) as caught:
        snapshot = spec_gen._catalog_snapshot()
        spec_gen._validate_declared_series_coverage(
            plan, by_role,
            {entry["key"]: entry for entry in snapshot["entries"]},
            provenance,
        )

    assert caught.value.resolved_identities == ["catalog:eth_perp_close_daily_5y"]
    assert caught.value.missing_keys == ["btc_perp_close_daily_5y"]


def test_declared_series_coverage_freezes_two_exact_scalar_inputs(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("btc_perp_close_daily_5y", "btc", "perp"),
    ])
    parsed = _response(identifier="eth_alias")
    parsed["inputs"] = ["eth_alias", "btc_alias"]
    parsed["signal_logic"] = "Compute ETH/BTC only in signal logic from the two inputs."
    parsed["data_bindings"] = [
        _binding("input_0", _crypto_requirement("input_0", entity="Ethereum"), "eth_alias"),
        _binding("input_1", _crypto_requirement("input_1", entity="Bitcoin"), "btc_alias"),
    ]
    spec = spec_gen._validate_and_project_bindings(
        parsed, spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "eth_perp_close_daily_5y", "quote": "ETH", "required": True},
            {"identifier": "btc_perp_close_daily_5y", "quote": "BTC", "required": True},
        ]},
    )

    assert spec["inputs"] == ["eth_perp_close_daily_5y", "btc_perp_close_daily_5y"]
    assert [binding["outcome"] for binding in spec["data_binding_resolution"]["bindings"]] == [
        "exact_catalog", "exact_catalog",
    ]
    coverage = spec["data_binding_resolution"]["declared_series_coverage"]
    assert coverage["status"] == "covered"
    assert coverage["required_declared_keys"] == [
        "btc_perp_close_daily_5y", "eth_perp_close_daily_5y",
    ]
    assert coverage["resolved_input_keys"] == [
        "btc_perp_close_daily_5y", "eth_perp_close_daily_5y",
    ]


def test_adx_declared_ohlc_keys_bind_to_their_matching_fields(monkeypatch):
    """Same-entity OHLC declarations bind independently through their fields."""
    inputs = [
        "btc_perp_close_daily_5y",
        "btc_perp_high_daily_5y",
        "btc_perp_low_daily_5y",
    ]
    _freeze_snapshot(monkeypatch, [
        _crypto_entry(inputs[0], "btc", "perp"),
        _crypto_entry(inputs[1], "btc", "perp", field="high"),
        _crypto_entry(inputs[2], "btc", "perp", field="low"),
        _crypto_entry("btc_okx_spot_daily", "btc", "spot"),
    ])
    parsed = _response(identifier="btc_close")
    parsed["inputs"] = ["btc_close", "btc_high", "btc_low"]
    parsed["data_bindings"] = [
        _binding("input_0", _crypto_requirement("input_0", entity="Bitcoin"),
                 "btc_close"),
        _binding("input_1", _crypto_requirement(
            "input_1", entity="Bitcoin", field="high"
        ), "btc_high"),
        _binding("input_2", _crypto_requirement(
            "input_2", entity="Bitcoin", field="low"
        ), "btc_low"),
    ]

    quote = "## Data\n" + "\n".join(inputs)
    spec = spec_gen._validate_and_project_bindings(
        parsed, spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": key, "quote": quote, "required": True} for key in inputs
        ]},
    )

    bindings = spec["data_binding_resolution"]["bindings"]
    assert spec["inputs"] == inputs
    assert [binding["catalog_key"] for binding in bindings] == inputs
    assert [binding["binding_basis"] for binding in bindings] == [
        "declared_key", "declared_key", "declared_key",
    ]
    coverage = spec["data_binding_resolution"]["declared_series_coverage"]
    assert coverage == {
        "status": "covered",
        "required_declared_keys": inputs,
        "resolved_input_keys": inputs,
        "distinct_input_identities": [
            "catalog:btc_perp_close_daily_5y",
            "catalog:btc_perp_high_daily_5y",
            "catalog:btc_perp_low_daily_5y",
        ],
    }


def test_declared_series_coverage_rejects_repaired_requirement_dimension_drift(monkeypatch):
    """The frozen labels cannot make BTC/open satisfy declared BTC/close."""
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
        _crypto_entry("btc_perp_close_daily_5y", "btc", "perp"),
        _crypto_entry("btc_perp_open_daily_5y", "btc", "perp", field="open"),
    ])
    plan = [
        ("input_0", "eth_close", ("inputs", 0)),
        ("input_1", "btc_close", ("inputs", 1)),
    ]
    by_role = {
        "input_0": {
            "role": "input_0", "catalog_key": "btc_perp_open_daily_5y",
            "requirement": _crypto_requirement(
                "input_0", entity="Bitcoin", field="open"
            ),
        },
        "input_1": {
            "role": "input_1", "catalog_key": "eth_perp_close_daily_5y",
            "requirement": _crypto_requirement("input_1", entity="Ethereum"),
        },
    }
    provenance = {"declared_series": [
        {"identifier": "eth_perp_close_daily_5y", "quote": "ETH", "required": True},
        {"identifier": "btc_perp_close_daily_5y", "quote": "BTC", "required": True},
    ]}

    with pytest.raises(
        spec_gen.DeclaredSeriesCoverageMismatch,
        match="declared_series_coverage_mismatch",
    ) as caught:
        snapshot = spec_gen._catalog_snapshot()
        spec_gen._validate_declared_series_coverage(
            plan, by_role,
            {entry["key"]: entry for entry in snapshot["entries"]},
            provenance,
        )

    assert caught.value.missing_keys == ["btc_perp_close_daily_5y"]


def test_declared_series_coverage_exempts_non_scalar_input_contract():
    result = spec_gen._validate_declared_series_coverage(
        [], {}, {"panel_returns": _identity_entry("panel_returns")},
        {"declared_series": [{"identifier": "panel_returns", "quote": "panel"}]},
    )
    assert result == {
        "status": "exempt_no_scalar_input_roles",
        "required_declared_keys": ["panel_returns"],
        "resolved_input_keys": [],
    }


def test_declared_key_out_of_vocabulary_field_conflict_needs_review(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
    ])
    quote = "## Data\nsol_perp_close_daily_5y"
    projected = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement(field="turnover"))),
        spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "sol_perp_close_daily_5y", "quote": quote},
        ]},
    )
    binding = projected["data_binding_resolution"]["bindings"][0]
    assert binding["outcome"] == "needs_review"
    assert binding["resolution_reason"] == "named_key_entity_conflict"


def test_declared_key_explicit_venue_conflict_and_silent_venue(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("sol_okx_spot_daily", "sol", "spot"),
    ])
    quote = "## Data\nsol_perp_close_daily_5y"
    conflicting = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement(venue="coinbase"))),
        spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "sol_perp_close_daily_5y", "quote": quote},
        ]},
    )
    conflict_binding = conflicting["data_binding_resolution"]["bindings"][0]
    assert conflict_binding["resolution_reason"] == "declared_key_requirement_conflict"
    assert conflict_binding["conflict_dimension"] == "venue"

    silent = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement())),
        spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "sol_perp_close_daily_5y", "quote": quote},
        ]},
    )
    silent_binding = silent["data_binding_resolution"]["bindings"][0]
    assert silent_binding["outcome"] == "exact_catalog"
    assert silent_binding["binding_basis"] == "declared_key"
    assert "named_key_overrides" not in silent_binding


def test_declared_key_ambiguity_unbound_and_coverage_are_fail_closed(monkeypatch):
    quote = "## Data\nsol_perp_close_daily_5y\nsol_perp_close_alt_daily_5y"
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("sol_perp_close_alt_daily_5y", "sol", "perp"),
        _crypto_entry("eth_perp_close_daily_5y", "eth", "perp"),
    ])
    ambiguous = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement())),
        spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "sol_perp_close_daily_5y", "quote": quote},
            {"identifier": "sol_perp_close_alt_daily_5y", "quote": quote},
        ]},
    )
    assert ambiguous["data_binding_resolution"]["bindings"][0]["resolution_reason"] == "named_key_ambiguous"
    assert ambiguous["data_binding_resolution"]["bindings"][0]["declared_candidates"] == [
        "sol_perp_close_alt_daily_5y", "sol_perp_close_daily_5y",
    ]

    unbound = spec_gen._validate_and_project_bindings(
        _response(), spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "eth_perp_close_daily_5y", "quote": "eth_perp_close_daily_5y"},
        ]},
    )
    assert unbound["data_binding_resolution"]["bindings"][0]["resolution_reason"] == "named_key_unbound_entity"

    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp", coverage=["2022-01-01", "2024-01-01"]),
    ])
    insufficient = spec_gen._validate_and_project_bindings(
        _response(_binding(requirement=_crypto_requirement(
            required_coverage={"start": "2020-01-01", "end": "2024-01-01"}
        ))), spec_gen._catalog_snapshot(), None,
        claim_data_provenance={"declared_series": [
            {"identifier": "sol_perp_close_daily_5y", "quote": "sol_perp_close_daily_5y"},
        ]},
    )
    assert insufficient["data_binding_resolution"]["bindings"][0]["outcome"] == "request_new"


def test_named_key_resolution_is_deterministic(monkeypatch):
    _freeze_snapshot(monkeypatch, [
        _crypto_entry("sol_perp_close_daily_5y", "sol", "perp"),
        _crypto_entry("sol_okx_spot_daily", "sol", "spot"),
    ])
    parsed = _response(_binding(requirement=_crypto_requirement(instrument="spot")))
    snapshot = spec_gen._catalog_snapshot()
    text = "Test sol_perp_close_daily_5y momentum."
    first = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None, claim_text=text
    )
    second = spec_gen._validate_and_project_bindings(
        copy.deepcopy(parsed), snapshot, None, claim_text=text
    )
    assert first["data_binding_resolution"] == second["data_binding_resolution"]


def test_declared_identifier_may_be_omitted(monkeypatch):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    binding = _binding()
    binding.pop("declared_identifier")
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *a, **k: (_response(binding), None))
    spec = spec_gen._llm_spec(_claim(), _source())
    assert spec["data_binding_resolution"]["bindings"][0]["declared_identifier"] is None


def test_catalog_blind_prompt_contains_no_snapshot_vocabulary():
    snapshot = {
        "entries": [_spy_entry(coverage=["1980-01-01", "2026-01-01"])],
        "hash": "secret-hash",
    }
    prompt = spec_gen._base_prompt(
        _claim(), _source(), "trading_strategy", catalog_snapshot=snapshot
    )
    assert "DATA BINDING CONTRACT" in prompt
    assert "Do NOT emit `outcome`, `catalog_key`" in prompt
    for forbidden in ("equity_spy", "tiingo", "1980-01-01", "secret-hash"):
        assert forbidden not in prompt


def test_request_new_precedes_bundle_alias_resolution(monkeypatch):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    requirement = _spy_requirement(entity="novel exact entity")
    monkeypatch.setattr(
        spec_gen.llm,
        "call_json",
        lambda *a, **k: (_response(_binding(requirement=requirement)), None),
    )
    spec = spec_gen._llm_spec(_claim(), _source())
    requests = _structured_request_new_requirements(spec)
    assert len(requests) == 1

    bundle = DataBundle(series={"model_input": object()})
    assert _missing_spec_inputs_from_bundle(spec, bundle) == [requests[0]["request_key"]]
    assert bundle.access_records() == []


def test_ambiguous_new_spec_routes_needs_review_before_bundle_lookup(monkeypatch):
    _freeze_snapshot(monkeypatch, _es_entries())
    requirement = {
        "role": "input_0", "entity": "E-mini S&P 500", "instrument": "futures",
        "field": "close", "frequency": "daily",
    }
    monkeypatch.setattr(
        spec_gen.llm,
        "call_json",
        lambda *a, **k: (_response(_binding(requirement=requirement)), None),
    )
    spec = spec_gen._llm_spec(_claim(), _source())
    review = run._p6_binding_review(_claim(), spec, DataBundle())

    assert review["kind"] == "deterministic_identity_ambiguous"
    assert review["detail"]["bindings"][0]["candidates"] == [
        "es_close_badj_daily", "es_close_daily",
    ]
    assert review["detail"]["bindings"][0]["distinguishing_dims"] == ["adjustment"]


def test_projection_rewrites_all_structural_surfaces_from_requirements(monkeypatch):
    entries = [
        _spy_entry(),
        _identity_entry(
            "btc_close", entity="btc", instrument="spot", field="close",
            frequency="daily", adjustment="none", venue="okx", currency="usd",
            point_in_time="static",
        ),
    ]
    _freeze_snapshot(monkeypatch, entries)
    response = _response()
    response.update({"inputs": ["spy_alias", "btc_alias"], "trade_series": "btc_alias"})
    response["data_bindings"] = [
        _binding("input_0", _spy_requirement("input_0"), "spy_alias"),
        _binding("input_1", {
            "role": "input_1", "entity": "bitcoin", "instrument": "spot",
            "field": "close", "frequency": "daily", "adjustment_roll": "none",
        }, "btc_alias"),
        _binding("trade_series", {
            "role": "trade_series", "entity": "btc", "instrument": "spot",
            "field": "price", "frequency": "1d", "adjustment_roll": "none",
        }, "btc_alias"),
    ]
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *a, **k: (response, None))
    spec = spec_gen._llm_spec(_claim(), _source())
    assert spec["inputs"] == ["equity_spy", "btc_close"]
    assert spec["trade_series"] == "btc_close"


def test_old_schema_and_offline_paths_never_call_model_or_resolver(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy replay/offline paths must not rebind")

    monkeypatch.setattr(spec_gen.llm, "call_json", forbidden)
    monkeypatch.setattr(spec_gen, "_resolve_identity", forbidden)
    offline = spec_gen.generate_spec(
        _claim(), _source(), use_llm=False, specs_dir=tmp_path
    )
    assert "data_binding_resolution" not in offline

    legacy = {
        "claim_type": "formulaic_signal",
        "trade_series": "trade",
        "signal": "price(sig)",
        "position_map": "sign",
        "inputs": ["sig", "trade"],
        "data_binding_resolution": {
            "schema_version": 3,
            "resolver_method": "llm_catalog_constrained_single_shot",
            "bindings": [{"outcome": "exact_catalog", "catalog_key": "sig"}],
        },
    }
    replay_claim = Claim(
        claim_id="legacy", statement="signal: price(sig); trade_series: trade",
        mechanism="formulaic signal", scope="", horizon="", source_id="unit",
        source_span="", claimed_metric_quote="",
        applicable_strategy_class="formulaic_signal",
    )
    before = copy.deepcopy(legacy)
    assert fidelity.assess_deterministic(replay_claim, legacy)["faithful"] is True
    assert legacy == before
    for schema_version in (1, 2, 3, 7):
        frozen = copy.deepcopy(legacy)
        frozen["data_binding_resolution"]["schema_version"] = schema_version
        before_frozen = copy.deepcopy(frozen)
        assert fidelity.assess_deterministic(replay_claim, frozen)["faithful"] is True
        assert frozen == before_frozen

    alias_legacy = {"inputs": ["price.spy_close_daily"]}
    bundle = DataBundle(series={"spy_close_daily": object()})
    assert _missing_spec_inputs_from_bundle(alias_legacy, bundle) == []
    assert bundle.access_records() == [{
        "requested_name": "price.spy_close_daily", "resolved_key": "spy_close_daily",
    }]


def test_resolver_is_deterministic_across_runs(monkeypatch):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    response = _response()
    monkeypatch.setattr(
        spec_gen.llm,
        "call_json",
        lambda *a, **k: (copy.deepcopy(response), types.SimpleNamespace(model="unit-model")),
    )
    assert spec_gen._llm_spec(_claim(), _source()) == spec_gen._llm_spec(_claim(), _source())


def test_llm_cannot_override_deterministic_claim_type(monkeypatch):
    _freeze_snapshot(monkeypatch, [_spy_entry()])
    response = _response()
    response["claim_type"] = "provided_series_statistic"
    monkeypatch.setattr(spec_gen.llm, "call_json", lambda *a, **k: (response, None))
    assert spec_gen._llm_spec(
        _claim(), _source(), claim_type="trading_strategy"
    )["claim_type"] == "trading_strategy"


def test_coverage_windowless_binds_but_malformed_window_holds():
    """A windowless/vague required_coverage binds (the backtest power gates remain the
    survival boundary); a MALFORMED concrete window surfaces for review rather than silently
    binding (graceful-failure). Guards the coverage-routing calibration."""
    cases = [
        ("full available history", "not_required"),        # windowless string -> bind
        ("last 5 years", "not_required"),                  # vague-with-digit -> bind
        ("unknown", "not_required"),
        ({"start": "inception", "end": "present"}, "not_required"),   # vague-word dict -> bind
        ({"start": "2020-13-99", "end": "present"}, "unverifiable"),  # date-like-malformed -> review
        ({"start": "2020-01-01", "end": "2019-01-01"}, "unverifiable"),  # inverted window -> review
    ]
    for required_coverage, expected_status in cases:
        status, _detail = spec_gen._coverage_resolution(
            {"required_coverage": required_coverage}, {"coverage": None})
        assert status == expected_status, (required_coverage, status)
