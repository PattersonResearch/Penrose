from penrose.evidence_cards import NON_ADJUDICABLE_VERDICTS, corpus_eligibility


def _card(**overrides) -> dict:
    card = {
        "analysis_backed": True,
        "verdict": "kill",
        "synthetic": False,
        "fidelity": {"faithful": True},
    }
    card.update(overrides)
    return card


def test_corpus_eligibility_requires_faithful_analysis_backed_non_synthetic_card():
    assert corpus_eligibility(_card()) == (True, "")
    # Routing/failure verdicts are never corpus evidence, even with a faithful
    # analysis row joined by claim_id (needs_review is a human-review routing
    # state, not an adjudication — GLM wave audit finding).
    assert NON_ADJUDICABLE_VERDICTS == frozenset({
        "engine_error", "needs_data", "needs_review", "needs_kind_review", "needs_implementer",
        "proxy_provisional",
        "cannot_replicate",
        "pending_module", "duplicate", "rejected_unfalsifiable", "rejected_infeasible",
    })
    for verdict in NON_ADJUDICABLE_VERDICTS:
        assert corpus_eligibility(_card(verdict=verdict)) == (False, "not_adjudicable")
    assert corpus_eligibility(_card(fidelity=None)) == (False, "unverified_fidelity")
    assert corpus_eligibility(_card(synthetic=True)) == (False, "synthetic")
    assert corpus_eligibility(_card(synthetic=None)) == (False, "synthetic_unknown")
    assert corpus_eligibility(_card(fidelity={"faithful": False})) == (
        False, "unverified_fidelity")
    assert corpus_eligibility(_card(analysis_backed=False)) == (False, "no_analysis")
