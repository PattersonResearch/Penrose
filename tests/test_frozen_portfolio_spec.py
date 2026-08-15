import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from penrose.brain import Claim
from penrose import confirmation, config
from penrose.pipeline import (
    binding_reviews, fidelity_memory, frozen_portfolio, spec_builders, spec_gen,
)


def _spec() -> dict:
    return {
        "schema_version": 1,
        "strategy_class": "frozen_portfolio",
        "strategy_family": "carver_strategy_nine",
        "legs": [
            {"leg_id": "es", "catalog_key": "fut_es_badj_daily", "reviewed_rule_class": "ewmac_set", "weight": 0.5},
            {"leg_id": "ty", "catalog_key": "fut_ty_badj_daily", "reviewed_rule_class": "ewmac_set", "weight": 0.5},
        ],
        "combination": {"method": "declared_weights", "normalization": "sum_abs_to_one"},
        "missing_instrument": "require_all_legs",
        "rebalance": {"clock": "daily", "phase": None, "execution_lag_bars": 1},
        "risk_scaling": {"method": "per_leg_volatility_target", "vol_target": 0.15, "vol_window": 32, "max_leverage": 4.0},
        "data_convention": {
            "roll_convention": "pinnacle_continuous_back_adjusted",
            "price_adjustment": "back_adjusted",
            "bad_print_guard": {"ret_clip": 0.5},
        },
        "costs": {"execution": {"venue": "cme", "instrument": "futures", "order_mode": "taker"}},
        "calendar": {"common_date_policy": "intersection_all_legs", "timezone": "UTC"},
        "data_cutoff": {"start": "2010-01-01", "end": "2020-12-31"},
        "benchmark_metric": {"metric": "sharpe_ann", "claimed": 0.5, "comparison": "at_least", "tolerance": 0.1},
        "selection_lineage": {
            "status": "not_declared", "universe_rule": "book declaration",
            "weights_provenance": "book declaration", "design_window": "not_declared",
        },
        "search": {"cohort_id": "carver-nine", "denominator": 1, "source": "operator declaration"},
    }


def _claim(spec: dict) -> Claim:
    return Claim(
        claim_id="frozen-spec", statement="declared frozen portfolio", mechanism="", scope="", horizon="daily",
        source_id="unit", source_span="", claimed_metric_quote="", applicable_strategy_class="frozen_portfolio",
        data_provenance={
            "claim_type": "frozen_portfolio",
            "frozen_portfolio_spec": spec,
            "execution": copy.deepcopy(spec["costs"]["execution"]),
        },
    )


def _v2_spec(*, status="unknown", universe=None, weights=None) -> dict:
    spec = _spec()
    spec["schema_version"] = 2
    lineage = {
        "status": status,
        "universe_rule": universe or {"kind": "ex_ante_rule", "rule": "published_rule"},
        "weights_provenance": weights or {"kind": "rule_derived", "rule": "equal_weight"},
        "design_window": {"start": "2010-01-01", "end": "2020-12-31"},
    }
    if status == "preregistered":
        lineage["registry_receipt"] = "registry-123"
    elif status == "public_source":
        lineage["freeze_ref"] = "source-2020-12-31"
    elif status == "research_ledger":
        lineage["ledger_hash"] = "a" * 64
    spec["selection_lineage"] = lineage
    spec["search"]["source"] = "claimant"
    return spec


def test_embedded_carver_spec_has_stable_golden_hash_and_is_consumed_without_classifier(tmp_path):
    spec = _spec()
    embedded = spec_builders._embedded_frozen_portfolio_spec(_claim(spec))
    assert embedded is not None
    assert embedded["frozen_spec_hash"] == "9274042ee286b70de597e28031bad233887f4748b28006c802c4e53c28a8e091"
    assert embedded["inputs"] == ["fut_es_badj_daily", "fut_ty_badj_daily"]
    prose_only = _claim(spec)
    prose_only.data_provenance = {}
    assert fidelity_memory.classify_claim_type(prose_only) != "frozen_portfolio"
    source = type("Source", (), {"source_id": "unit", "text": ""})()
    generated = spec_gen.generate_spec(_claim(spec), source, use_llm=False, specs_dir=tmp_path)
    assert generated["claim_type"] == "frozen_portfolio"
    assert generated["frozen_spec_hash"] == embedded["frozen_spec_hash"]


def _min_active_spec(*, policy="min_active_renormalize", min_active=2) -> dict:
    spec = _spec()
    spec["missing_instrument"] = {"policy": policy, "min_active": min_active}
    spec["calendar"]["common_date_policy"] = "union_active_legs"
    return spec


@pytest.mark.parametrize("policy", ["min_active_renormalize", "min_active_hold_weight"])
def test_min_active_policy_round_trips_through_the_hash_bound_canonical_spec(policy):
    spec = _min_active_spec(policy=policy)
    canonical = frozen_portfolio.canonical_spec(spec)
    assert canonical["missing_instrument"] == {
        "policy": policy, "min_active": 2,
    }
    assert canonical["calendar"] == {"common_date_policy": "union_active_legs", "timezone": "UTC"}
    assert frozen_portfolio.frozen_spec_hash(spec) == frozen_portfolio.frozen_spec_hash(copy.deepcopy(spec))
    embedded = spec_builders._embedded_frozen_portfolio_spec(_claim(spec))
    assert embedded is not None
    assert embedded["missing_instrument"] == canonical["missing_instrument"]
    assert embedded["frozen_spec_hash"] == frozen_portfolio.frozen_spec_hash(spec)
    changed_policy = copy.deepcopy(spec)
    changed_policy["missing_instrument"]["policy"] = (
        "min_active_hold_weight" if policy == "min_active_renormalize"
        else "min_active_renormalize"
    )
    assert frozen_portfolio.frozen_spec_hash(changed_policy) != frozen_portfolio.frozen_spec_hash(spec)


def test_slice_one_acceptance_hash_reproduces_verbatim():
    path = Path(__file__).parents[1] / "modules" / "_specs" / "carver-afts-18_strategy-nine-multiple-trend_ACCEPTANCE.yaml"
    if not path.is_file():
        pytest.skip("reviewed frozen-portfolio acceptance fixture is not included in the public distribution")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert frozen_portfolio.frozen_spec_hash(spec) == "2b0803f0bf4e59be7028ad91125dd79b2e971d1980774e1801e2459d1c4ab483"


def test_hash_excludes_narrative_and_derived_inputs_but_changes_for_semantic_edits():
    base = _spec()
    base_hash = frozen_portfolio.frozen_spec_hash(base)
    narrative = copy.deepcopy(base)
    narrative.update({"notes": "publisher note", "provenance": {"page": 42}, "source_span": "text", "inputs": ["wrong"]})
    assert frozen_portfolio.frozen_spec_hash(narrative) == base_hash
    for mutate in (
        lambda s: (s["legs"][0].update(weight=0.4), s["legs"][1].update(weight=0.6)),
        lambda s: s["legs"][0].update(catalog_key="fut_gc_badj_daily"),
        lambda s: s["calendar"].update(timezone="US/Eastern"),
        lambda s: s["risk_scaling"].update(vol_target=0.2),
        lambda s: s["data_convention"]["bad_print_guard"].update(ret_clip=0.4),
    ):
        changed = copy.deepcopy(base)
        mutate(changed)
        if changed["calendar"]["timezone"] != "UTC":
            with pytest.raises(frozen_portfolio.FrozenPortfolioError):
                frozen_portfolio.frozen_spec_hash(changed)
        else:
            assert frozen_portfolio.frozen_spec_hash(changed) != base_hash


def test_hash_payload_is_exactly_the_gate_zero_execution_and_semantics_field_set():
    canonical = frozen_portfolio.canonical_spec(_spec())
    # Schema-v1 payloads remain byte-stable even though schema-v2 adds the
    # freeze commitment to the canonical field registry.
    assert set(canonical) == set(frozen_portfolio.HASH_FIELDS) - {"freeze"}
    assert canonical["reviewed_primitive_set_version"] == frozen_portfolio.REVIEWED_PRIMITIVE_SET_VERSION


@pytest.mark.parametrize("status", ["preregistered", "public_source", "research_ledger", "unknown"])
def test_v2_lineage_statuses_require_exact_backing(status):
    spec = _v2_spec(status=status)
    assert frozen_portfolio.canonical_spec(spec)["selection_lineage"]["status"] == status
    if status != "unknown":
        field = {"preregistered": "registry_receipt", "public_source": "freeze_ref", "research_ledger": "ledger_hash"}[status]
        spec["selection_lineage"].pop(field)
        with pytest.raises(frozen_portfolio.FrozenPortfolioError, match=field):
            frozen_portfolio.canonical_spec(spec)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda spec: spec["selection_lineage"].update(status="invented"),
        lambda spec: spec["selection_lineage"]["universe_rule"].update(kind="after_the_fact"),
        lambda spec: spec["selection_lineage"]["weights_provenance"].update(kind="inferred"),
        lambda spec: spec["selection_lineage"]["design_window"].update(end="2021-01-01"),
        lambda spec: spec["search"].update(source="operator declaration"),
    ],
)
def test_v2_lineage_and_search_enums_fail_closed(mutate):
    spec = _v2_spec()
    mutate(spec)
    with pytest.raises(frozen_portfolio.FrozenPortfolioError):
        frozen_portfolio.canonical_spec(spec)


def test_v2_disclosure_tags_and_equal_weight_reconstructibility_check():
    enumerated = _v2_spec(
        universe={"kind": "enumerated"}, weights={"kind": "asserted"},
    )
    assert frozen_portfolio.lineage_tags(enumerated) == [
        "enumerated_universe", "weights_asserted_not_derived",
    ]
    unknown_rule = _v2_spec(weights={"kind": "rule_derived", "rule": "publisher_formula"})
    assert frozen_portfolio.lineage_tags(unknown_rule) == ["weights_asserted_not_derived"]
    contradictory = _v2_spec()
    contradictory["legs"][1]["weight"] = 0.4
    contradictory["legs"][0]["weight"] = 0.6
    with pytest.raises(frozen_portfolio.FrozenPortfolioError, match="equal_weight contradicts"):
        frozen_portfolio.canonical_spec(contradictory)


def test_v2_freeze_is_hash_bound_and_gate_zero_checks_the_committed_window():
    spec = _v2_spec(status="preregistered")
    spec["freeze"] = {
        "evidence_tier": "preregistered", "freeze_ref": "registry-pending",
        "freeze_date": "2020-12-31",
        "holdout": {"start": "2021-01-01", "end": "2021-12-31"},
    }
    canonical = frozen_portfolio.canonical_spec(spec)
    assert canonical["freeze"] == spec["freeze"]
    baseline = frozen_portfolio.frozen_spec_hash(spec)
    changed = copy.deepcopy(spec)
    changed["freeze"]["holdout"]["end"] = "2022-01-01"
    assert frozen_portfolio.frozen_spec_hash(changed) != baseline
    invalid = copy.deepcopy(spec)
    invalid["freeze"]["holdout"]["start"] = "2020-01-01"
    with pytest.raises(frozen_portfolio.FrozenPortfolioError, match="data_cutoff.end"):
        frozen_portfolio.canonical_spec(invalid)


def test_freeze_registry_is_append_only_and_lineage_ignores_cosmetics(tmp_path):
    spec = _v2_spec(status="preregistered")
    spec["freeze"] = {
        "evidence_tier": "preregistered", "freeze_ref": "registry-pending",
        "freeze_date": "2020-12-31",
        "holdout": {"start": "2021-01-01", "end": "2021-12-31"},
    }
    spec["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(spec)
    receipt = confirmation.register_frozen_portfolio_freeze(spec, archives=tmp_path)
    assert len(receipt["receipt_id"]) == 64
    assert len(confirmation._read_hash_chain(
        confirmation.frozen_portfolio_freeze_registry_path(tmp_path), label="test",
    )) == 1
    cosmetic = copy.deepcopy(spec)
    cosmetic["legs"] = list(reversed(cosmetic["legs"]))
    cosmetic["legs"][0]["leg_id"] = "renamed"
    cosmetic["legs"][0]["weight"] = 0.5000000000001
    cosmetic["legs"][1]["weight"] = 0.4999999999999
    cosmetic["missing_instrument"] = {"policy": "min_active_renormalize", "min_active": 2}
    cosmetic["calendar"]["common_date_policy"] = "union_active_legs"
    assert (frozen_portfolio.frozen_portfolio_lineage_key(cosmetic)
            == frozen_portfolio.frozen_portfolio_lineage_key(spec))


def test_reviewed_primitive_set_version_is_hash_bound(monkeypatch):
    spec = _spec()
    baseline = frozen_portfolio.frozen_spec_hash(spec)
    monkeypatch.setattr(
        frozen_portfolio,
        "REVIEWED_PRIMITIVE_SET_VERSION",
        frozen_portfolio.REVIEWED_PRIMITIVE_SET_VERSION + 1,
    )
    assert frozen_portfolio.frozen_spec_hash(spec) != baseline


def test_gate_zero_preserves_submitted_hash_and_stamps_only_an_absent_hash():
    mismatched = _spec()
    mismatched["frozen_spec_hash"] = "not-the-canonical-hash"
    review = binding_reviews._frozen_portfolio_binding_review(
        _claim(mismatched), spec_builders._embedded_frozen_portfolio_spec(_claim(mismatched)),
    )
    assert review is not None
    assert review["reason"] == review["detail"]["reason"] == "spec_hash_mismatch"

    correct = _spec()
    correct["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(correct)
    embedded = spec_builders._embedded_frozen_portfolio_spec(_claim(correct))
    assert embedded["frozen_spec_hash"] == correct["frozen_spec_hash"]
    assert binding_reviews._frozen_portfolio_binding_review(_claim(correct), embedded) is None

    unstamped = _spec()
    embedded = spec_builders._embedded_frozen_portfolio_spec(_claim(unstamped))
    assert embedded["frozen_spec_hash"] == frozen_portfolio.frozen_spec_hash(unstamped)
    assert binding_reviews._frozen_portfolio_binding_review(_claim(unstamped), embedded) is None


def test_gate_zero_requires_exact_hashed_execution_contract_and_bounded_tolerance():
    spec = _spec()
    embedded = spec_builders._embedded_frozen_portfolio_spec(_claim(spec))

    absent = _claim(spec)
    absent.data_provenance.pop("execution")
    review = binding_reviews._frozen_portfolio_binding_review(absent, embedded)
    assert review is not None
    assert review["reason"] == "execution_contract_absent"

    mismatched = _claim(spec)
    mismatched.data_provenance["execution"]["order_mode"] = "maker"
    review = binding_reviews._frozen_portfolio_binding_review(mismatched, embedded)
    assert review is not None
    assert review["reason"] == "execution_contract_mismatch"

    out_of_range = _spec()
    out_of_range["benchmark_metric"]["tolerance"] = 0.500001
    review = binding_reviews._frozen_portfolio_binding_review(
        _claim(out_of_range), spec_builders._embedded_frozen_portfolio_spec(_claim(out_of_range)),
    )
    assert review is not None
    assert review["reason"] == "benchmark_tolerance_out_of_range"

    negative = _spec()
    negative["benchmark_metric"]["tolerance"] = -0.01
    review = binding_reviews._frozen_portfolio_binding_review(
        _claim(negative), spec_builders._embedded_frozen_portfolio_spec(_claim(negative)),
    )
    assert review is not None
    assert review["reason"] == "benchmark_tolerance_out_of_range"

    bounded = _spec()
    bounded["benchmark_metric"]["tolerance"] = 0.5
    assert binding_reviews._frozen_portfolio_binding_review(
        _claim(bounded), spec_builders._embedded_frozen_portfolio_spec(_claim(bounded)),
    ) is None


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda s: s.pop("missing_instrument"), "missing_instrument"),
        (lambda s: s["calendar"].update(common_date_policy="intersection_all_legs"), "contradicts"),
        (lambda s: s["missing_instrument"].update(min_active=3), "between 2 and n_legs"),
        (lambda s: s["missing_instrument"].update(min_active=True), "non-bool integer"),
        (lambda s: s["legs"][0].update(weight=0.0), "non-zero finite weights"),
    ],
)
def test_gate_zero_rejects_each_min_active_policy_defect(mutate, error):
    bad = _min_active_spec()
    mutate(bad)
    with pytest.raises(frozen_portfolio.FrozenPortfolioError, match=error):
        frozen_portfolio.canonical_spec(bad)
    review = binding_reviews._frozen_portfolio_binding_review(
        _claim(bad), spec_builders._embedded_frozen_portfolio_spec(_claim(bad)),
    )
    assert review is not None
    assert review["reason"] == "frozen_portfolio_semantic_completeness_needs_review"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("strategy_family"),
        lambda s: s.update(unexpected=True),
        lambda s: s["legs"].__setitem__(1, dict(s["legs"][0])),
        lambda s: s["legs"][0].update(weight=float("nan")),
        lambda s: s["legs"][0].update(reviewed_rule_class="unknown"),
        lambda s: s["combination"].update(method="equal_weight"),
        lambda s: s.update(missing_instrument="renormalize_active"),
        lambda s: s["rebalance"].update(execution_lag_bars=0),
        lambda s: s["risk_scaling"].update(vol_window=20),
        lambda s: s["data_convention"]["bad_print_guard"].update(ret_clip=True),
        lambda s: s["costs"]["execution"].pop("venue"),
        lambda s: s["calendar"].update(common_date_policy="active_legs"),
        lambda s: s["data_cutoff"].update(end="not-a-date"),
        lambda s: s["search"].update(denominator=0),
    ],
)
def test_every_malformed_schema_field_is_detectable(mutate):
    bad = _spec()
    mutate(bad)
    with pytest.raises(frozen_portfolio.FrozenPortfolioError):
        frozen_portfolio.canonical_spec(bad)
    embedded = spec_builders._embedded_frozen_portfolio_spec(_claim(bad))
    assert embedded is not None
    review = binding_reviews._frozen_portfolio_binding_review(_claim(bad), embedded)
    assert review is not None
    assert review["kind"] == "frozen_portfolio_semantic_incomplete"


def _admission_spec(tier: str) -> dict:
    spec = _v2_spec(status=tier)
    spec["claim_type"] = "frozen_portfolio"
    spec["freeze"] = {
        "evidence_tier": tier,
        "freeze_ref": f"{tier}-evidence",
        "freeze_date": "2020-12-31",
        "holdout": {"start": "2021-01-01", "end": "2021-12-31"},
    }
    spec["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(spec)
    return spec


def _survivor() -> dict:
    return {"metrics": {"frozen_portfolio_cap": {"would_be_verdict": "watch"}}}


def _isolate_fp_scan_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "TRACES", tmp_path / "traces.jsonl")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")


def test_fp_admission_refuses_epoch_before_holdout_and_records_intersection(monkeypatch, tmp_path):
    _isolate_fp_scan_paths(monkeypatch, tmp_path)
    spec = _admission_spec("public_source")
    admission, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": spec}, _survivor(),
        {"epoch_id": "e1", "start": "2020-01-01", "end": "2021-06-30"},
    )
    assert admission is None
    assert refusal == {
        "status": "needs_review", "reason": "reserve epoch precedes the committed holdout",
        "holdout_consumed": False,
    }
    admission, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": spec}, _survivor(),
        {"epoch_id": "e1", "start": "2021-06-01", "end": "2022-06-30"},
    )
    assert refusal is None
    assert admission["observed_window"] == {"start": "2021-06-01", "end": "2021-12-31"}


def test_fp_contamination_scan_finds_carver_execution_in_decisions_and_fails_closed(monkeypatch, tmp_path):
    _isolate_fp_scan_paths(monkeypatch, tmp_path)
    spec = _admission_spec("public_source")
    # Production decisions.jsonl stores the resolved final spec as claim_spec
    # (pipeline.run._attach_reproduction_metadata), not as executed_spec.
    production_record = {
        "run_id": "carver-development", "claim_spec": spec,
        "observed_window": {"start": "2020-01-01", "end": "2026-01-01"},
    }
    old_fabricated_keys = {"pipeline_spec", "frozen_portfolio_spec", "executed_spec",
                           "decision_spec", "spec"}
    assert not any(isinstance(production_record.get(key), dict) for key in old_fabricated_keys)
    assert confirmation._fp_candidate_specs(production_record) == [
        (spec, production_record["observed_window"]),
    ]
    config.DECISIONS_LOG.write_text(json.dumps(production_record) + "\n", encoding="utf-8")
    admission, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": spec}, _survivor(),
        {"epoch_id": "e1", "start": "2021-01-01", "end": "2021-12-31"},
    )
    assert admission is None
    assert refusal["status"] == refusal["reason"] == "holdout_contaminated_by_prior_runs"
    assert refusal["holdout_consumed"] is False

    config.DECISIONS_LOG.unlink()
    (tmp_path / "stale.json").write_text("{not json", encoding="utf-8")
    _, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": spec}, _survivor(),
        {"epoch_id": "e1", "start": "2021-01-01", "end": "2021-12-31"},
    )
    assert refusal["status"] == "needs_review"
    assert refusal["reason"].startswith("contamination scan unavailable:")
    assert refusal["holdout_consumed"] is False


def test_fp_scan_is_read_only_and_considers_a_bare_shelf_declaration(monkeypatch, tmp_path):
    _isolate_fp_scan_paths(monkeypatch, tmp_path)
    spec = _admission_spec("public_source")
    shelf = config.MODULES / "_specs"
    shelf.mkdir(parents=True)
    (shelf / "carver.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    assert confirmation._fp_candidate_specs(spec) == [(spec, None)]

    found = confirmation._frozen_portfolio_contamination_scan(
        tmp_path, spec, {"start": "2021-01-01", "end": "2021-12-31"},
    )

    assert found == []  # A bare declaration is not itself evidence of observation.
    assert not (tmp_path / "frozen_portfolio_lineages.jsonl").exists()


def test_fp_research_ledger_is_hash_verified_and_floors_denominator(monkeypatch, tmp_path):
    _isolate_fp_scan_paths(monkeypatch, tmp_path)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps([{"candidate": n} for n in range(17)]), encoding="utf-8")
    spec = _admission_spec("research_ledger")
    spec["selection_lineage"]["ledger_hash"] = hashlib.sha256(ledger.read_bytes()).hexdigest()
    spec["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(spec)
    admission, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": spec}, _survivor(),
        {"epoch_id": "e1", "start": "2021-01-01", "end": "2021-12-31"},
    )
    assert refusal is None
    assert admission["tier3_ledger_count"] == 17

    bad = copy.deepcopy(spec)
    bad["selection_lineage"]["ledger_hash"] = "b" * 64
    bad["frozen_spec_hash"] = frozen_portfolio.frozen_spec_hash(bad)
    _, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": bad}, _survivor(),
        {"epoch_id": "e1", "start": "2021-01-01", "end": "2021-12-31"},
    )
    assert refusal["status"] == "needs_review"
    assert refusal["holdout_consumed"] is False


def test_fp_freeze_timestamp_is_engine_owned_and_cannot_be_backdated(tmp_path):
    spec = _admission_spec("preregistered")
    receipt = confirmation.register_frozen_portfolio_freeze(spec, archives=tmp_path)
    assert receipt["registered_at"].endswith("Z")
    with pytest.raises(TypeError):
        confirmation.register_frozen_portfolio_freeze(
            spec, archives=tmp_path, registered_at="2000-01-01T00:00:00Z",
        )


def test_fp_tier_1_registry_matches_its_raw_lineage_not_a_resolved_sibling(tmp_path, monkeypatch):
    _isolate_fp_scan_paths(monkeypatch, tmp_path)
    spec = _admission_spec("preregistered")
    raw_lineage = frozen_portfolio.frozen_portfolio_lineage_key(spec)
    # A prior compatible sibling is already the semantic root.  Admission must
    # still find fp-freeze's receipt, which was committed under this spec's raw
    # lineage key before resolution.
    confirmation._append_hash_chain(tmp_path, "frozen_portfolio_lineages.jsonl", {
        "lineage_key": "older-semantic-root",
        "canonical_lineage_key": "older-semantic-root",
        "catalog_keys": [leg["catalog_key"] for leg in spec["legs"]],
    })
    confirmation._append_hash_chain(tmp_path, "frozen_portfolio_freezes.jsonl", {
        "lineage_key": raw_lineage,
        "frozen_spec_hash": spec["frozen_spec_hash"],
        "registered_at": "2020-12-31T00:00:00Z",
        "evidence_tier": "preregistered",
        "holdout": spec["freeze"]["holdout"],
    })

    admission, refusal = confirmation._frozen_portfolio_confirmation_admission(
        tmp_path, {"pipeline_spec": spec}, _survivor(),
        {"epoch_id": "e1", "start": "2021-01-01", "end": "2021-12-31"},
    )

    assert refusal is None
    assert admission["lineage_key"] == "older-semantic-root"


def test_fp_retired_epoch_attempts_still_raise_the_lineage_denominator(tmp_path):
    prior = {
        "confirmation_test_id": "a" * 64, "family_key": "fp", "lineage_id": "carver-root",
        "epoch_id": "retired", "result_status": "scheduled",
        "frozen": {"frozen_portfolio": {"verification": {
            "observed_window": {"start": "2021-01-01", "end": "2021-06-30"},
        }}},
    }
    confirmation._append_attempt(tmp_path, "retired", prior)
    identity = {"confirmation_test_id": "b" * 64, "lineage_id": "carver-root"}
    active = {"epoch_id": "active", "start": "2021-07-01", "end": "2021-12-31", "max_tests": 1}
    assert confirmation._prospective_confirmation_denominator(
        tmp_path, active, identity, 1, known_epochs=[active],
    ) == 2
    retired_entries = confirmation._all_attempt_entries(tmp_path, [active])
    assert confirmation._frozen_portfolio_observed_window_is_burned(
        retired_entries, "carver-root", {"start": "2021-06-15", "end": "2021-12-31"},
    ) is True


def test_fp_tier_1_observed_window_burn_survives_retired_epoch_rotation(monkeypatch, tmp_path):
    active = {"epoch_id": "active", "start": "2021-07-01", "end": "2021-12-31", "max_tests": 1}
    confirmation._append_attempt(tmp_path, "retired", {
        "confirmation_test_id": "a" * 64, "family_key": "fp", "lineage_id": "carver-root",
        "epoch_id": "retired", "result_status": "scheduled",
        "frozen": {"frozen_portfolio": {"verification": {
            "observed_window": {"start": "2021-01-01", "end": "2021-09-30"},
        }}},
    })
    admission = {
        "tier": "preregistered", "observed_window": {"start": "2021-07-01", "end": "2021-12-31"},
        "tier3_ledger_count": 0,
    }
    monkeypatch.setattr(confirmation, "_frozen_portfolio_confirmation_admission",
                        lambda *_args: (admission, None))
    monkeypatch.setattr(confirmation, "_confirmation_test_identity", lambda *_args, **_kwargs: {
        "confirmation_test_id": "b" * 64, "family_key": "fp", "lineage_id": "carver-root",
        "frozen": {"frozen_portfolio": {}}, "lineage_error": None,
    })
    monkeypatch.setattr(
        confirmation, "_prospective_confirmation_denominator",
        lambda *_args, **_kwargs: pytest.fail("a retired overlapping tier-1 burn must not be re-scored"),
    )

    _, result = confirmation._confirm_one_candidate(
        archives=tmp_path, root=tmp_path, run_id="rotation", manifest={"pipeline_run": {"decisions": []}},
        row={"claim_id": "carver"}, epoch=active,
        path_set={"checkpoint": tmp_path / "checkpoint", "legacy_checkpoint": tmp_path / "legacy",
                  "lock": tmp_path / "lock", "legacy_lock": tmp_path / "legacy-lock"},
        reserve={}, whole_search=2, epochs=[active], pre_registered_by_claim={},
        pre_registration_status="canonical", pre_registration_sha256="p" * 64,
        context=None,
    )

    assert result["status"] == "lineage_already_tested_on_epoch"
    assert result["holdout_consumed"] is False
