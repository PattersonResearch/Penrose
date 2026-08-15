from __future__ import annotations

# The synthesis contract is narrowed to exactly what
# the executor executes -- signal/trade_series/position_map, always one-bar-lagged. A candidate
# that also declares params/param_grid/conditioning is claiming behavior the referee cannot
# faithfully execute and must not be admitted; admitted specs carry no silent grid/param
# passthrough; duplicate detection fingerprints the executable spec, not just statement text; the
# generation seed makes replay deterministic per run_id and prevents cache reuse across run ids.

GRAPH = {"nodes": [{"node_id": "cross-1", "level": "cross_family_mechanism", "data_provenance": {}}]}
CAPS = {"series": ["funding_btc", "trade_series_a"]}


def _candidate(signal: str = "zscore(funding_btc, 20)", *, statement: str = "candidate hypothesis",
              trade_series: str = "trade_series_a", position_map: str = "sign", **extra_spec) -> dict:
    spec = {"signal": signal, "trade_series": trade_series, "position_map": position_map}
    spec.update(extra_spec)
    return {
        "statement": statement, "mechanism": "m", "scope": "s", "horizon": "1d",
        "strategy_class": "x", "candidate_class": "testable_now", "inspired_by": ["cross-1"],
        "spec": spec,
    }


# --------------------------------------------------------------------------------------------- #
# unsupported_semantics admission gate
# --------------------------------------------------------------------------------------------- #

def test_non_empty_params_is_unsupported_semantics_not_admitted():
    from penrose.synthesize import _reconstructability

    ok, reason = _reconstructability(_candidate(params={"lookback": 20}), CAPS)
    assert ok is False
    assert reason == "unsupported_semantics: params"


def test_non_empty_param_grid_is_unsupported_semantics_not_admitted():
    from penrose.synthesize import _reconstructability

    ok, reason = _reconstructability(_candidate(param_grid={"lookback": [10, 20]}), CAPS)
    assert ok is False
    assert reason == "unsupported_semantics: param_grid"


def test_non_null_conditioning_is_unsupported_semantics_not_admitted():
    from penrose.synthesize import _reconstructability

    ok, reason = _reconstructability(
        _candidate(conditioning="lag(regime, 1) > 0"), CAPS)
    assert ok is False
    assert reason == "unsupported_semantics: conditioning"


def test_all_three_unsupported_fields_named_together():
    from penrose.synthesize import _reconstructability

    ok, reason = _reconstructability(_candidate(
        params={"lookback": 20}, param_grid={"lookback": [10, 20]},
        conditioning="regime == 1"), CAPS)
    assert ok is False
    assert reason == "unsupported_semantics: params, param_grid, conditioning"


def test_null_conditioning_and_absent_params_grid_is_fine():
    """conditioning: null (the documented default) is not "non-empty" -- must not disqualify."""
    from penrose.synthesize import _reconstructability

    ok, reason = _reconstructability(_candidate(conditioning=None), CAPS)
    assert ok is True
    assert reason == ""


def test_unsupported_candidate_is_archived_in_normalized_record_but_never_admitted():
    from penrose.synthesize import normalize

    _claims, normalized = normalize(
        "unit-w4", [_candidate(params={"lookback": 20})], GRAPH, CAPS)
    row = normalized[0]
    assert row["admitted"] is False
    assert row["reconstructable"] is False
    assert row["reconstructable_reason"] == "unsupported_semantics: params"
    # still archived in the normalized record (charged to the generation budget), just unadmitted
    assert row["raw"]["statement"] == "candidate hypothesis"
    assert row["claim_id"] == "unit-w4-c001"


def test_entry_exit_and_horizon_alone_no_longer_required_and_do_not_disqualify():
    """The new prompt no longer requests conditioning/entry_exit/horizon/params/param_grid at
    all (item 1); a well-formed candidate that omits them entirely must still be admitted."""
    from penrose.synthesize import _reconstructability

    ok, reason = _reconstructability(_candidate(), CAPS)
    assert ok is True
    assert reason == ""


# --------------------------------------------------------------------------------------------- #
# admitted spec carries no params/param_grid passthrough
# --------------------------------------------------------------------------------------------- #

def test_admitted_spec_has_empty_grid_params_and_param_grid():
    from penrose.synthesize import normalize

    _claims, normalized = normalize("unit-w4b", [_candidate()], GRAPH, CAPS)
    row = normalized[0]
    assert row["admitted"] is True
    spec = row["pipeline_spec"]
    assert spec["grid"] == {}
    assert spec["param_grid"] == {}
    assert spec["params"] == {}


# --------------------------------------------------------------------------------------------- #
# semantic (AST-level) duplicate detection
# --------------------------------------------------------------------------------------------- #

def test_ast_level_duplicate_caught_where_statement_text_dedup_would_miss_it():
    from penrose.synthesize import normalize

    raw = [
        _candidate(statement="A funding-pressure signal predicts next-day returns."),
        _candidate(statement="A completely different-sounding claim about the same trade."),
    ]
    _claims, normalized = normalize("unit-w4c", raw, GRAPH, CAPS)
    assert normalized[0]["admitted"] is True
    assert normalized[0]["duplicate_in_run"] is False
    # cosmetically different statement, but byte-identical signal/trade_series/position_map ->
    # the OLD lowercased-statement-only dedup would have missed this; the AST-level fingerprint
    # must not.
    assert normalized[1]["duplicate_in_run"] is True
    assert normalized[1]["admitted"] is False


def test_distinct_signals_are_not_flagged_as_duplicates():
    from penrose.synthesize import normalize

    raw = [
        _candidate(signal="zscore(funding_btc, 20)", statement="claim A"),
        _candidate(signal="zscore(funding_btc, 40)", statement="claim B"),
    ]
    _claims, normalized = normalize("unit-w4d", raw, GRAPH, CAPS)
    assert normalized[0]["duplicate_in_run"] is False
    assert normalized[1]["duplicate_in_run"] is False


def test_statement_text_duplicate_is_still_caught_when_unreconstructable():
    """An unreconstructable candidate has no executable fingerprint (signal doesn't parse); the
    original statement-text dedup must still catch an exact-text repeat -- additive, never
    narrower than before."""
    from penrose.synthesize import normalize

    raw = [
        {"statement": "Same broken claim text.", "candidate_class": "testable_now",
         "inspired_by": ["cross-1"], "spec": {"signal": "not valid dsl (((", "trade_series": "x",
                                              "position_map": "sign"}},
        {"statement": "Same broken claim text.", "candidate_class": "testable_now",
         "inspired_by": ["cross-1"], "spec": {"signal": "not valid dsl (((", "trade_series": "x",
                                              "position_map": "sign"}},
    ]
    _claims, normalized = normalize("unit-w4e", raw, GRAPH, CAPS)
    assert normalized[1]["duplicate_in_run"] is True


# --------------------------------------------------------------------------------------------- #
# generation seed: replay determinism + no cross-run-id cache reuse
# --------------------------------------------------------------------------------------------- #

def test_generation_seed_is_deterministic_per_run_id_and_distinct_across_run_ids():
    from penrose.synthesize import _generation_seed

    assert _generation_seed("run-a") == _generation_seed("run-a")
    assert _generation_seed("run-a") != _generation_seed("run-b")


def test_generation_seed_has_no_wallclock_dependence():
    """Same run_id -> same seed regardless of when it's called (no Date.now()-style input)."""
    import time
    from penrose.synthesize import _generation_seed

    first = _generation_seed("stable-run-id")
    time.sleep(0.01)
    second = _generation_seed("stable-run-id")
    assert first == second


def test_same_run_id_produces_identical_prompt_and_cache_key_twice():
    from penrose import llm
    from penrose.synthesize import _USER, _generation_seed

    seed = _generation_seed("run-x")
    user1 = _USER.format(n=1, corpus="{}", capabilities="{}", capability_series="[]", seed=seed)
    user2 = _USER.format(n=1, corpus="{}", capabilities="{}", capability_series="[]", seed=seed)
    assert user1 == user2
    key1 = llm._cache_key("synthesizer-model", [{"role": "user", "content": user1}], temperature=0.5)
    key2 = llm._cache_key("synthesizer-model", [{"role": "user", "content": user2}], temperature=0.5)
    assert key1 == key2


def test_different_run_ids_produce_different_prompts_and_cache_keys():
    """The bypass this closes: an unchanged (corpus, capabilities, n) triple must NOT yield the
    identical cached batch under a fresh run id."""
    from penrose import llm
    from penrose.synthesize import _USER, _generation_seed

    seed_a = _generation_seed("run-a")
    seed_b = _generation_seed("run-b")
    user_a = _USER.format(n=1, corpus="{}", capabilities="{}", capability_series="[]", seed=seed_a)
    user_b = _USER.format(n=1, corpus="{}", capabilities="{}", capability_series="[]", seed=seed_b)
    assert user_a != user_b
    key_a = llm._cache_key("synthesizer-model", [{"role": "user", "content": user_a}], temperature=0.5)
    key_b = llm._cache_key("synthesizer-model", [{"role": "user", "content": user_b}], temperature=0.5)
    assert key_a != key_b


def test_run_synthesis_persists_generation_seed_in_the_manifest_and_reuses_it_on_retry(
        tmp_path, monkeypatch):
    from penrose import config, synthesize
    from penrose.pipeline import run as runmod

    monkeypatch.setattr(config, "SYNTHESIS_ARCHIVES", tmp_path / "syntheses")
    monkeypatch.setattr(config, "SYNTHESIS_RUNS", tmp_path / "synthesis_runs.jsonl")
    monkeypatch.setattr(config, "GENERATIVE_LAYER_ENABLED", True)
    monkeypatch.setattr(synthesize, "build_files",
                        lambda: {"nodes": [{"node_id": "m1", "level": "cross_family_mechanism",
                                            "data_provenance": {}}]})

    seeds_seen = []

    def fake_generate(n, corpus, caps, *, seed):
        seeds_seen.append(seed)
        return [], {"model": "x", "prompt_hash": "h", "generation_seed": seed,
                    "in_tokens": 0, "out_tokens": 0, "cost_usd": 0.0}
    monkeypatch.setattr(synthesize, "generate", fake_generate)

    manifest = synthesize.run_synthesis(n=1, generate_only=True, run_id="seed-persist-run")
    assert manifest["generation_seed"] == synthesize._generation_seed("seed-persist-run")
    assert seeds_seen == [manifest["generation_seed"]]

    # A genuine legacy archive with no state directory and no generation_seed
    # derives and persists the seed without mutating its frozen base bytes.
    import json
    legacy_run_id = "seed-legacy-run"
    first_root = tmp_path / "syntheses" / "seed-persist-run"
    legacy_root = tmp_path / "syntheses" / legacy_run_id
    legacy_root.mkdir()
    on_disk = json.loads((first_root / "manifest.json").read_text())
    on_disk.pop("generation_seed", None)
    on_disk.update({
        "dream_run_id": legacy_run_id,
        "synthesis_run_id": legacy_run_id,
        "status": "registered",
        "artifact_dir": str(legacy_root),
    })
    manifest_path = legacy_root / "manifest.json"
    manifest_path.write_text(json.dumps(on_disk))
    (legacy_root / "corpus.json").write_bytes((first_root / "corpus.json").read_bytes())
    (legacy_root / "capabilities.json").write_bytes(
        (first_root / "capabilities.json").read_bytes()
    )
    base_bytes = manifest_path.read_bytes()

    seeds_seen.clear()
    manifest2 = synthesize.run_synthesis(n=1, generate_only=True, run_id=legacy_run_id)
    assert manifest2["generation_seed"] == synthesize._generation_seed(legacy_run_id)
    assert seeds_seen == [synthesize._generation_seed(legacy_run_id)]
    assert manifest_path.read_bytes() == base_bytes
    assert (legacy_root / "manifest_states").is_dir()
