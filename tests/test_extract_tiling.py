"""Regression coverage for P2 full-source, tile-local claim extraction."""
from __future__ import annotations

import json
import re

from penrose.llm import LLMResponse
from penrose.pipeline import extract
from penrose.pipeline.p1_ingest import IngestedSource


def _source(text: str) -> IngestedSource:
    return IngestedSource(
        source_id="tiled-source", title="Tiled source", text=text, n_pages=1,
        n_chars=len(text), text_sha256="test", injection_flags=[],
    )


def _claim(span: str, *, value: str = "value one") -> dict:
    return {
        "claim_kind": "relationship",
        "statement": "The stated quantity predicts the target.",
        "kind_rationale": "predicts",
        "mechanism": "documented relationship",
        "scope": "test fixture",
        "horizon": "one day",
        "source_span": span,
        "decision_relevance": "Re-estimate the stated relationship.",
        "claimed_metric_quote": "metric",
        "sample_period": None,
        "applicable_strategy_class": None,
        "expected_edge": None,
        "target_statistic": "fixture statistic",
        "claimed_value_quote": value,
        "falsification_condition": "the statistic is absent",
    }


def _tile_number(messages) -> int:
    match = re.search(r"tile (\d+) of \d+, source chars", messages[1]["content"])
    assert match
    return int(match.group(1)) - 1


def _response(parsed: dict) -> tuple[dict, LLMResponse]:
    return parsed, LLMResponse(
        text=json.dumps(parsed), model="test-model", in_tokens=11, out_tokens=7,
        cost_usd=0.01, elapsed_s=0.01,
    )


def _disable_second_pass(monkeypatch):
    monkeypatch.setattr(extract, "_kind_second_pass_available", lambda: False)


def test_tiles_are_boundary_snapped_and_have_contiguous_ownership():
    paragraph = "a" * 15_500 + "\n\n"
    text = paragraph + ("b" * 16_000) + "\n\n" + ("c" * 16_000)

    tiles = extract.build_extraction_tiles(text)

    assert len(tiles) >= 3
    assert tiles[0].own_end == len(paragraph)
    assert tiles[0].end == tiles[0].own_end + extract.TILE_FORWARD_OVERLAP_CHARS
    assert tiles[0].own_start == 0
    for previous, tile in zip(tiles, tiles[1:]):
        assert tile.start == max(0, tile.own_start - extract.TILE_BACKWARD_OVERLAP_CHARS)
        assert tile.own_start == previous.own_end
        assert tile.end == min(len(text), tile.own_end + extract.TILE_FORWARD_OVERLAP_CHARS)
    assert tiles[-1].end == len(text)


def test_tile_local_span_guard_rejects_a_quote_only_present_elsewhere(monkeypatch):
    _disable_second_pass(monkeypatch)
    span = "EARLY CLAIM predicts the target statistic."
    text = span + ("x" * (extract.TILE_NEW_CHARS * 2))
    source = _source(text)

    def fake_call_json(_role, messages, **_kwargs):
        # A later tile quotes text from the full source that was not in its prompt.
        parsed = {"claims": [] if _tile_number(messages) == 0 else [_claim(span)]}
        return _response(parsed)

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert claims == []
    assert prov["n_rejected_no_span"] == 2


def test_repeated_distant_exact_grounding_dedups_once(monkeypatch):
    _disable_second_pass(monkeypatch)
    span = "REPEATED CLAIM predicts the target statistic."
    text = span + ("x" * 17_000) + span + ("y" * 17_000)
    source = _source(text)

    def fake_call_json(_role, messages, **_kwargs):
        body = messages[1]["content"].split("Source text:\n---\n", 1)[1].rsplit("\n---", 1)[0]
        return _response({"claims": [_claim(span)] if span in body else []})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert len(claims) == 1
    assert claims[0].claim_id == "tiled-source-t00-c1"
    assert prov["dedup_drops"] == [{"dropped_id": "tiled-source-t01-c1",
                                     "deduped_against": "tiled-source-t00-c1"}]
    assert claims[0].data_provenance["deduped_against"] == ["tiled-source-t01-c1"]


def test_same_span_with_different_frozen_value_is_not_deduped(monkeypatch):
    _disable_second_pass(monkeypatch)
    span = "ONE CLAIM predicts a target statistic."

    def fake_call_json(_role, _messages, **_kwargs):
        return _response({"claims": [_claim(span, value="one"), _claim(span, value="two")]})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(_source(span), retry_on_zero=False)

    assert [claim.claimed_value_quote for claim in claims] == ["one", "two"]
    assert prov["dedup_drops"] == []


def test_verbatim_grounding_preserves_operators(monkeypatch):
    _disable_second_pass(monkeypatch)
    operator_text = "A*B_C`D^E/F 123!?"
    assert extract._canonical_span_text(operator_text) == operator_text
    source = _source("A*B predicts returns.")

    def fake_call_json(_role, _messages, **_kwargs):
        return _response({"claims": [_claim("AB predicts returns.")]})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert claims == []
    assert prov["n_rejected_no_span"] == 1


def test_line_wrapped_em_dash_span_is_located_and_owned(monkeypatch):
    _disable_second_pass(monkeypatch)
    source_span = (
        "When the market is\nin an efficient regime, the efficiency-ratio gate — earns "
        "a positive conditional return."
    )
    model_span = (
        "When the market is in an efficient regime, the efficiency-ratio gate - earns "
        "a positive conditional return."
    )
    source = _source(source_span)

    monkeypatch.setattr(
        extract.llm,
        "call_json",
        lambda *_args, **_kwargs: _response({"claims": [_claim(model_span)]}),
    )
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert extract.span_in_text(model_span, source_span)
    offset = extract._span_start_in_tile(model_span, source_span)
    assert offset == 0
    assert len(claims) == 1
    assert prov["n_extracted"] >= 1
    assert prov["dropped_unlocatable_span"] == 0
    assert prov["tiles"][0]["own_start"] <= offset < prov["tiles"][0]["own_end"]


def test_rejected_span_has_no_offset_and_is_attributed(monkeypatch):
    _disable_second_pass(monkeypatch)
    source = _source("An actual sentence supports the claim.")
    fabricated = "A fabricated sentence supports the claim."
    monkeypatch.setattr(
        extract.llm,
        "call_json",
        lambda *_args, **_kwargs: _response({"claims": [_claim(fabricated)]}),
    )
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert not extract.span_in_text(fabricated, source.text)
    assert extract._span_start_in_tile(fabricated, source.text) is None
    assert claims == []
    assert prov["dropped_nonverbatim_span"] == 1


def test_assembled_non_contiguous_span_is_not_extracted(monkeypatch):
    _disable_second_pass(monkeypatch)
    first = "Entry day buys the breakout above the prior twenty day high."
    intervening = "Position sizing is capped at one unit and fees are deducted daily."
    last = "Exit closes the position at the close of day two."
    source = _source(" ".join([first, intervening, last]))
    assembled = " ".join([first, last])
    monkeypatch.setattr(
        extract.llm,
        "call_json",
        lambda *_args, **_kwargs: _response({"claims": [_claim(assembled)]}),
    )

    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert not extract.span_in_text(assembled, source.text)
    assert extract._span_start_in_tile(assembled, source.text) is None
    assert claims == []
    assert prov["dropped_nonverbatim_span"] == 1


def test_accepted_span_always_has_a_deterministic_offset():
    cases = [
        ("hello   world", "say hello world now"),
        ("A — B", "A\n— B"),
        ("**emphasized claim**", "emphasized claim"),
    ]
    for span, body in cases:
        assert extract.span_in_text(span, body)
        assert isinstance(extract._span_start_in_tile(span, body), int)


def test_declared_series_is_claim_local_verbatim_and_token_bounded(monkeypatch):
    _disable_second_pass(monkeypatch)
    first_span = "FIRST CLAIM predicts the target statistic."
    second_span = "SECOND CLAIM predicts the target statistic."
    first_data = "## Data\neth_perp_close_daily_5y"
    second_data = "## Data\nsol_perp_close_daily_5y"
    source = _source("\n".join([first_span, first_data, second_span, second_data]))
    first = _claim(first_span)
    first["declared_series"] = [
        {"identifier": "eth_perp_close_daily_5y", "quote": first_data},
        {"identifier": "sol_perp_close_daily_5y", "quote": second_data},
        {"identifier": "eth_perp_close_daily_5", "quote": first_data},
    ]

    claims, _ = extract._claims_from_parsed(
        source, {"claims": [first]}, grounding_text="\n".join([first_span, first_data])
    )

    assert claims[0].data_provenance["declared_series"] == [{
        "identifier": "eth_perp_close_daily_5y", "quote": first_data,
    }]
    assert claims[0].data_provenance["declared_series_rejections"] == [
        {"identifier": "sol_perp_close_daily_5y", "reason": "declared_series_quote_not_claim_local"},
        {"identifier": "eth_perp_close_daily_5", "reason": "declared_series_identifier_not_token_bounded"},
    ]


def test_fabricated_declared_series_is_dropped_but_claim_is_retained(monkeypatch):
    _disable_second_pass(monkeypatch)
    span = "A CLAIM predicts the target statistic."
    parsed = _claim(span)
    parsed["declared_series"] = [{
        "identifier": "fabricated_series", "quote": "## Data\nfabricated_series",
    }]
    claims, _ = extract._claims_from_parsed(
        _source(span), {"claims": [parsed]}, grounding_text=span
    )
    assert "declared_series" not in claims[0].data_provenance
    assert claims[0].data_provenance["declared_series_rejections"] == [{
        "identifier": "fabricated_series", "reason": "declared_series_quote_not_claim_local",
    }]


def test_dedup_key_preserves_operators_in_frozen_claim_fields(monkeypatch):
    _disable_second_pass(monkeypatch)
    span = "A shared source span supports both frozen claims."
    source = _source(span)
    first = _claim(span, value="A*B")
    first["statement"] = "A*B predicts the target."
    first["target_statistic"] = "A*B coefficient"
    second = _claim(span, value="AB")
    second["statement"] = "AB predicts the target."
    second["target_statistic"] = "AB coefficient"

    def fake_call_json(_role, _messages, **_kwargs):
        return _response({"claims": [first, second]})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert [claim.statement for claim in claims] == [
        "A*B predicts the target.", "AB predicts the target.",
    ]
    assert prov["dedup_drops"] == []


def test_overlap_span_is_owned_by_exactly_one_tile(monkeypatch):
    _disable_second_pass(monkeypatch)
    text = "x" * (extract.TILE_NEW_CHARS * 3)
    preliminary_tiles = extract.build_extraction_tiles(text)
    span = "OVERLAP CLAIM predicts the target statistic."
    start = preliminary_tiles[1].start + 100
    text = text[:start] + span + text[start + len(span):]
    source = _source(text)

    def fake_call_json(_role, messages, **_kwargs):
        body = messages[1]["content"].split("Source text:\n---\n", 1)[1].rsplit("\n---", 1)[0]
        return _response({"claims": [_claim(span)] if span in body else []})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, _prov = extract.extract_claims(source, retry_on_zero=False)

    assert [claim.claim_id for claim in claims] == ["tiled-source-t00-c1"]


def test_forward_overlap_keeps_boundary_straddling_span_with_owning_tile(monkeypatch):
    _disable_second_pass(monkeypatch)
    text = "x" * (extract.TILE_NEW_CHARS * 2 + 100)
    first_boundary = extract.build_extraction_tiles(text)[0].own_end
    span = "BOUNDARY CLAIM predicts the target statistic."
    start = first_boundary - 10
    text = text[:start] + span + text[start + len(span):]
    source = _source(text)

    def fake_call_json(_role, messages, **_kwargs):
        body = messages[1]["content"].split("Source text:\n---\n", 1)[1].rsplit("\n---", 1)[0]
        return _response({"claims": [_claim(span)] if span in body else []})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert [claim.claim_id for claim in claims] == ["tiled-source-t00-c1"]
    assert prov["source_char_coverage"] == 1.0
    assert prov["extraction_incomplete"] is False


def test_source_over_max_tiles_fails_closed_without_any_model_call(monkeypatch):
    monkeypatch.setattr(extract.config, "MAX_TILES", 1)
    called = False

    def fake_call_json(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("over-cap source must not call the model")

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    source = _source("x" * (extract.TILE_NEW_CHARS + 1))
    claims, prov = extract.extract_claims(source)

    assert claims == []
    assert called is False
    assert prov["extraction_incomplete"] is True
    assert "exceeds MAX_TILES=1" in prov["reason"]


def test_failing_tile_marks_source_extraction_incomplete(monkeypatch):
    _disable_second_pass(monkeypatch)
    text = "x" * (extract.TILE_NEW_CHARS * 2 + 100)
    source = _source(text)

    def fake_call_json(_role, messages, **_kwargs):
        if _tile_number(messages) == 1:
            raise RuntimeError("provider failed")
        return _response({"claims": []})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert claims == []
    assert prov["extraction_incomplete"] is True
    assert "tile 2/" in prov["reason"]
    assert prov["source_char_coverage"] < 1.0


def test_parseable_malformed_tile_response_marks_source_incomplete(monkeypatch):
    _disable_second_pass(monkeypatch)
    source = _source("x" * (extract.TILE_NEW_CHARS * 2 + 100))

    def fake_call_json(_role, messages, **_kwargs):
        parsed = [] if _tile_number(messages) == 0 else {"claims": []}
        return _response(parsed)

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(source, retry_on_zero=False)

    assert claims == []
    assert prov["extraction_incomplete"] is True
    assert "schema-error" in prov["reason"]
    assert prov["tiles"][0]["error"].startswith("schema-error")
    assert prov["tiles"][1]["error"] is None
    assert prov["tiles"][1]["n_raw"] == 0


def test_valid_empty_claims_response_is_a_clean_zero(monkeypatch):
    _disable_second_pass(monkeypatch)

    def fake_call_json(_role, _messages, **_kwargs):
        return _response({"claims": []})

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    claims, prov = extract.extract_claims(_source("claimless source"), retry_on_zero=False)

    assert claims == []
    assert prov["extraction_incomplete"] is False
    assert prov["source_char_coverage"] == 1.0


def test_tiled_merge_is_deterministic_with_cached_responses(monkeypatch):
    _disable_second_pass(monkeypatch)
    first = "FIRST CLAIM predicts the target statistic."
    second = "SECOND CLAIM predicts the target statistic."
    text = first + ("x" * 17_000) + second + ("y" * 17_000)
    source = _source(text)

    def fake_call_json(_role, messages, **_kwargs):
        body = messages[1]["content"].split("Source text:\n---\n", 1)[1].rsplit("\n---", 1)[0]
        claims = []
        if first in body:
            claims.append(_claim(first, value="first"))
        if second in body:
            claims.append(_claim(second, value="second"))
        parsed, response = _response({"claims": claims})
        response.cached = True
        return parsed, response

    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    first_run = extract.extract_claims(source, retry_on_zero=False)
    second_run = extract.extract_claims(source, retry_on_zero=False)

    assert [(claim.claim_id, claim.source_span) for claim in first_run[0]] == [
        (claim.claim_id, claim.source_span) for claim in second_run[0]
    ]
    assert first_run[1]["tiles"] == second_run[1]["tiles"]
