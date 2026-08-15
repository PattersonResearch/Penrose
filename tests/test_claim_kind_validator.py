from types import SimpleNamespace

import pytest

from penrose.brain import Claim
from penrose.pipeline import extract, fidelity_memory


def _claim(*, claim_kind="strategy", statement="A signal produces positive returns."):
    return Claim(
        claim_id="kind-c1",
        statement=statement,
        mechanism="Go long when the signal is positive.",
        scope="liquid futures",
        horizon="daily",
        source_id="kind-source",
        source_span=statement,
        claimed_metric_quote="positive returns",
        claim_kind=claim_kind,
    )


@pytest.mark.parametrize(
    ("claim_type", "expected"),
    [
        ("trading_strategy", "strategy"),
        ("event_market_strategy", "strategy"),
        ("formulaic_signal", "strategy"),
        ("cross_sectional_sort", "strategy"),
        ("relative_sharpe", "strategy"),
        ("cross_sectional_alpha", "strategy"),
        ("predictive_regression", "relationship"),
        ("structural_proposition", "relationship"),
        ("event_study", "relationship"),
        ("forecast_skill", "relationship"),
        ("factor_spanning", "relationship"),
        ("provided_series_statistic", "relationship"),
        ("descriptive_statistical", "relationship"),
        ("unrecognized_type", "needs_kind_review"),
    ],
)
def test_expected_kind_for_claim_type(claim_type, expected):
    assert fidelity_memory.expected_kind_for_claim_type(claim_type) == expected


def test_validate_and_reconcile_agreement():
    validation = fidelity_memory.validate_claim_kind(_claim())

    assert validation == {
        "extractor_kind": "strategy",
        "claim_type": "trading_strategy",
        "classifier_kind": "strategy",
        "agrees": True,
    }
    assert fidelity_memory.reconcile_kind(validation) == "strategy"


def test_strategy_relationship_disagreement_fails_closed(monkeypatch):
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "predictive_regression"
    )

    validation = fidelity_memory.validate_claim_kind(_claim())

    assert validation["extractor_kind"] == "strategy"
    assert validation["classifier_kind"] == "relationship"
    assert validation["agrees"] is False
    assert fidelity_memory.reconcile_kind(validation) == "needs_kind_review"


def test_relationship_survives_classifier_fail_open_default_for_spec_resolution():
    claim = _claim(
        claim_kind="relationship",
        statement="The ensemble forecast has a persistent non-zero mean error versus NOAA actuals.",
    )
    claim.mechanism = "unit"
    claim.claimed_metric_quote = ""

    validation = fidelity_memory.validate_claim_kind(claim)

    assert fidelity_memory.classify_claim_type(claim) == "trading_strategy"
    assert fidelity_memory.confident_strategy_signature(claim) is False
    assert validation == {
        "extractor_kind": "relationship",
        "claim_type": "trading_strategy",
        "classifier_kind": "relationship",
        "agrees": True,
    }
    assert fidelity_memory.reconcile_kind(validation) == "relationship"


def test_unknown_classifier_type_fails_closed(monkeypatch):
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "future_claim_type"
    )

    validation = fidelity_memory.validate_claim_kind(_claim())

    assert validation["classifier_kind"] == "needs_kind_review"
    assert validation["agrees"] is False
    assert fidelity_memory.reconcile_kind(validation) == "needs_kind_review"


def test_extractor_review_is_deferral_and_stays_review(monkeypatch):
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "trading_strategy"
    )

    validation = fidelity_memory.validate_claim_kind(_claim(claim_kind="needs_kind_review"))

    assert validation["classifier_kind"] == "strategy"
    assert validation["agrees"] is True
    assert fidelity_memory.reconcile_kind(validation) == "needs_kind_review"


def test_extraction_reconciles_mismatch_and_stashes_audit(monkeypatch):
    monkeypatch.delenv("PENROSE_LLM_API_KEY", raising=False)
    statement = "The declared relationship is testable."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    parsed = {
        "claims": [{
            "claim_kind": "strategy",
            "statement": statement,
            "mechanism": "A measured relationship.",
            "scope": "liquid futures",
            "horizon": "daily",
            "source_span": statement,
            "claimed_metric_quote": None,
        }]
    }
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "predictive_regression"
    )

    claims, raw_count = extract._claims_from_parsed(source, parsed)

    assert raw_count == 1
    assert claims[0].claim_kind == "needs_kind_review"
    assert claims[0].data_provenance["kind_validation"] == {
        "extractor_kind": "strategy",
        "claim_type": "predictive_regression",
        "classifier_kind": "relationship",
        "agrees": False,
    }


def _ambiguous_parsed(statement, *, claim_kind="needs_kind_review"):
    return {
        "claims": [{
            "claim_kind": claim_kind,
            "statement": statement,
            "mechanism": "Use the measured effect to form a daily position.",
            "scope": "liquid futures",
            "horizon": "daily",
            "source_span": statement,
            "claimed_metric_quote": None,
            "applicable_strategy_class": "measured-effect-strategy",
            "expected_edge": 0.01,
            "target_statistic": "predictive coefficient",
            "claimed_value_quote": "positive coefficient",
            "falsification_condition": "The re-estimated coefficient is non-positive.",
        }]
    }


def _mock_second_pass_llm(monkeypatch, decision):
    calls = []

    def fake_call_json(role, messages, **kwargs):
        calls.append((role, messages, kwargs))
        return (
            {"decision": decision, "rationale": f"The evidence supports {decision}."},
            SimpleNamespace(model="strong-kind-model"),
        )

    monkeypatch.setenv("PENROSE_LLM_API_KEY", "test-key")
    monkeypatch.setattr(extract.llm, "call_json", fake_call_json)
    return calls


def test_second_pass_strategy_scrubs_relationship_fields(monkeypatch):
    statement = "The measured effect supports a daily rule with positive returns."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "trading_strategy"
    )
    calls = _mock_second_pass_llm(monkeypatch, "strategy")

    claims, _ = extract._claims_from_parsed(source, _ambiguous_parsed(statement))

    claim = claims[0]
    assert claim.claim_kind == "strategy"
    assert claim.applicable_strategy_class == "measured-effect-strategy"
    assert claim.expected_edge == 0.01
    assert claim.target_statistic is None
    assert claim.claimed_value_quote is None
    assert claim.falsification_condition is None
    assert claim.data_provenance["kind_second_pass"] == {
        "model": "strong-kind-model",
        "decision": "strategy",
        "rationale": "The evidence supports strategy.",
    }
    assert len(calls) == 1
    assert calls[0][0] == extract.KIND_SECOND_PASS_ROLE
    assert '"extractor_kind": "needs_kind_review"' in calls[0][1][1]["content"]
    assert '"classifier_kind": "strategy"' in calls[0][1][1]["content"]


def test_second_pass_relationship_scrubs_strategy_fields(monkeypatch):
    statement = "The measured effect has a positive predictive coefficient."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "predictive_regression"
    )
    _mock_second_pass_llm(monkeypatch, "relationship")

    claims, _ = extract._claims_from_parsed(source, _ambiguous_parsed(statement))

    claim = claims[0]
    assert claim.claim_kind == "relationship"
    assert claim.applicable_strategy_class == "unspecified"
    assert claim.expected_edge is None
    assert claim.target_statistic == "predictive coefficient"
    assert claim.claimed_value_quote == "positive coefficient"
    assert claim.falsification_condition == "The re-estimated coefficient is non-positive."


def test_second_pass_can_leave_kind_unresolved(monkeypatch):
    statement = "The measured effect may describe or implement a daily rule."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "trading_strategy"
    )
    _mock_second_pass_llm(monkeypatch, "needs_kind_review")

    claims, _ = extract._claims_from_parsed(source, _ambiguous_parsed(statement))

    claim = claims[0]
    assert claim.claim_kind == "needs_kind_review"
    assert claim.data_provenance["kind_second_pass"]["decision"] == "needs_kind_review"


def test_second_pass_llm_error_fails_open(monkeypatch):
    statement = "The measured effect may describe or implement a daily rule."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "trading_strategy"
    )
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        extract.llm, "call_json", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    claims, _ = extract._claims_from_parsed(source, _ambiguous_parsed(statement))

    claim = claims[0]
    assert claim.claim_kind == "needs_kind_review"
    assert claim.data_provenance["kind_second_pass"] == {
        "model": extract._kind_second_pass_model(),
        "decision": "needs_kind_review",
        "rationale": "Second-pass classification was unavailable.",
    }


def test_offline_ambiguous_claim_does_not_call_second_pass(monkeypatch):
    statement = "The measured effect may describe or implement a daily rule."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: "trading_strategy"
    )
    monkeypatch.delenv("PENROSE_LLM_API_KEY", raising=False)
    monkeypatch.setattr(
        extract,
        "second_pass_kind",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("second pass called offline")),
    )

    claims, _ = extract._claims_from_parsed(source, _ambiguous_parsed(statement))

    assert claims[0].claim_kind == "needs_kind_review"
    assert "kind_second_pass" not in claims[0].data_provenance


@pytest.mark.parametrize(
    ("claim_kind", "claim_type"),
    [("strategy", "trading_strategy"), ("relationship", "predictive_regression")],
)
def test_reconciled_kind_does_not_call_second_pass(monkeypatch, claim_kind, claim_type):
    statement = f"The measured effect is an agreed {claim_kind} claim."
    source = SimpleNamespace(source_id="kind-source", text=statement)
    monkeypatch.setattr(
        fidelity_memory, "classify_claim_type", lambda claim, source=None: claim_type
    )
    monkeypatch.setenv("PENROSE_LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        extract,
        "second_pass_kind",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("second pass called")),
    )

    claims, _ = extract._claims_from_parsed(
        source, _ambiguous_parsed(statement, claim_kind=claim_kind)
    )

    assert claims[0].claim_kind == claim_kind
    assert "kind_second_pass" not in claims[0].data_provenance
