from __future__ import annotations

from copy import deepcopy


GRAPH = {"nodes": [{"node_id": "mechanism-1", "level": "cross_family_mechanism"}]}
CAPABILITIES = {
    "catalog_available": True,
    "series": {
        "funding_btc": {"name": "funding_btc"},
        "spot_btc": {"name": "spot_btc"},
    },
}


def _candidate(*, signal="zscore(funding_btc, 20)", trade_series="spot_btc",
               position_map="sign", inspired_by=None, **extra_spec):
    spec = {"signal": signal, "trade_series": trade_series}
    if position_map is not None:
        spec["position_map"] = position_map
    spec.update(extra_spec)
    return {
        "statement": "funding pressure predicts next-period spot returns",
        "mechanism": "crowded positioning may mean-revert",
        "scope": "BTC",
        "horizon": "1d",
        "strategy_class": "funding",
        "candidate_class": "testable_now",
        "inspired_by": ["mechanism-1"] if inspired_by is None else list(inspired_by),
        "spec": spec,
    }


def _normalize(candidate, capabilities=CAPABILITIES):
    from penrose.synthesize import normalize

    _claims, rows = normalize("repair-test", [candidate], GRAPH, capabilities)
    return rows[0]


def test_name_normalization_repairs_in_place_without_replacing_the_slot():
    raw = _candidate(
        signal="zscore( FUNDING_BTC , 20)", trade_series=" SPOT_BTC ")
    before = deepcopy(raw)

    row = _normalize(raw)

    assert row["repaired"] is True
    assert any(h["kind"] == "series_name_normalize" for h in row["repair_history"])
    assert row["reconstructable"] is True
    assert row["admitted"] is True
    assert row["raw"] == before
    assert row["pipeline_spec"]["trade_series"] == "spot_btc"
    assert row["claim_id"] == "repair-test-c001"


def test_declared_alias_resolves_only_to_an_existing_catalog_series():
    capabilities = {
        "catalog_available": True,
        "series": {
            "funding_btc": {},
            "spot_btc": {"aliases": ["spot alias"]},
        },
    }
    row = _normalize(_candidate(trade_series="SPOT ALIAS"), capabilities)

    assert row["repaired"] is True
    assert row["repair_history"][0]["kind"] == "series_alias_resolve"
    assert row["pipeline_spec"]["trade_series"] == "spot_btc"
    assert row["admitted"] is True


def test_ambiguous_name_is_not_repaired():
    capabilities = {
        "catalog_available": True,
        "series": {"Funding_BTC": {}, "FUNDING_BTC": {}, "spot_btc": {}},
    }
    row = _normalize(_candidate(
        signal="zscore(funding_btc, 20)", trade_series="spot_btc"), capabilities)

    assert row["repaired"] is False
    assert row["repair_history"] == []
    assert row["reconstructable"] is False
    assert "unknown series" in row["reconstructable_reason"]
    assert row["admitted"] is False


def test_made_up_series_is_never_invented():
    raw = _candidate(signal="zscore(made_up_series, 20)", trade_series="made_up_series")
    row = _normalize(raw)

    assert row["repaired"] is False
    assert row["repair_history"] == []
    assert row["reconstructable"] is False
    assert "unknown series: made_up_series" == row["reconstructable_reason"]
    assert row["admitted"] is False


def test_unavailable_catalog_disables_all_repairs():
    raw = _candidate(signal="zscore(MADE_UP_SERIES, 20)", trade_series="MADE_UP_SERIES",
                     position_map="sign")
    row = _normalize(raw, {"series": [], "catalog_available": False})

    assert row["repaired"] is False
    assert row["repair_history"] == []
    assert row["reconstructable"] is False
    assert row["reconstructable_reason"].startswith("capabilities_unavailable:")
    assert row["admitted"] is False


def test_missing_position_map_uses_default_but_never_invents_params():
    row = _normalize(_candidate(position_map=None))

    assert row["repaired"] is True
    assert row["repair_history"][0]["kind"] == "schema_default_fill"
    assert row["pipeline_spec"]["position_map"] == "sign"
    assert row["admitted"] is True

    needs_params = _normalize(_candidate(position_map=None, params={"lookback": 20}))
    assert needs_params["reconstructable"] is False
    assert needs_params["repaired"] is False
    assert needs_params["repair_history"] == []
    assert needs_params["admitted"] is False
    assert needs_params["raw"]["spec"].get("param_grid") is None


def test_economic_rejections_do_not_enter_mechanical_repair():
    ungrounded = _normalize(_candidate(
        signal="zscore(MADE_UP_SERIES, 20)", trade_series="MADE_UP_SERIES",
        inspired_by=[]))
    assert ungrounded["repair_history"] == []
    assert ungrounded["repaired"] is False
    assert ungrounded["admitted"] is False

    from penrose.synthesize import _reconstructability
    vacuous = _candidate(signal="funding_btc")
    assert _reconstructability(vacuous, CAPABILITIES)[0] is False
    row = _normalize(vacuous)
    assert row["repair_history"] == []
    assert row["repaired"] is False
    assert row["admitted"] is False


def test_repair_exhaustion_is_a_clean_rejected_slot():
    raw = _candidate(
        signal=["zscore(funding_btc, 20)"], trade_series=["spot_btc"], position_map=None)
    before = deepcopy(raw)

    row = _normalize(raw)

    assert row["repaired"] is True
    assert len(row["repair_history"]) == 2
    assert [h["attempt"] for h in row["repair_history"]] == [1, 2]
    assert row["reconstructable"] is False
    assert "missing spec.position_map" in row["reconstructable_reason"]
    assert row["admitted"] is False
    assert row["pipeline_spec"] is None
    assert row["raw"] == before
    assert row["claim_id"] == "repair-test-c001"


def test_repairing_an_already_valid_spec_is_a_noop():
    from penrose.synthesize import repair_spec

    spec = _candidate()["spec"]
    repaired, history = repair_spec(spec, CAPABILITIES)

    assert repaired is None
    assert history == []


def test_known_legacy_series_scalar_is_coerced_to_its_list_shape():
    from penrose.synthesize import repair_spec

    spec = {
        "signal": "zscore(funding_btc, window)",
        "series": "funding_btc",
        "params": {"window": 20},
        "param_grid": {"window": [10, 20]},
        "entry_exit": "one bar",
        "horizon": "1d",
    }
    repaired, history = repair_spec(spec, CAPABILITIES)

    assert repaired["series"] == ["funding_btc"]
    assert history[0]["kind"] == "schema_shape_coerce"
