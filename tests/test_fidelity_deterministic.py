from penrose.brain import Claim
from penrose.pipeline import fidelity


def _claim() -> Claim:
    return Claim(
        claim_id="deterministic-fidelity",
        statement="signal: price(sig); trade_series: trade",
        mechanism="formulaic signal",
        scope="",
        horizon="",
        source_id="unit",
        source_span="",
        claimed_metric_quote="",
        applicable_strategy_class="formulaic_signal",
    )


def _spec(inputs: list[str]) -> dict:
    return {
        "claim_type": "formulaic_signal",
        "trade_series": "trade",
        "signal": "price(sig)",
        "position_map": "sign",
        "inputs": inputs,
    }


def test_assess_deterministic_uses_structural_formula_backstop_without_llm(monkeypatch):
    calls = 0

    def fail_llm(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("deterministic fidelity recheck must not call the LLM")

    monkeypatch.setattr(fidelity.llm, "call_json", fail_llm)

    faithful = fidelity.assess_deterministic(_claim(), _spec(["sig", "trade"]))
    assert faithful["faithful"] is True
    assert faithful["verified"] is True
    assert faithful["confidence"] == 1.0
    assert faithful["fidelity_provenance"] == "replay-deterministic-structural"
    assert faithful["independence_required_unmet"] is False

    unverified = fidelity.assess_deterministic(_claim(), _spec(["sig"]))
    assert unverified["faithful"] is False
    assert unverified["verified"] is False
    assert unverified["fidelity_provenance"] == "replay-deterministic-unverified"
    assert unverified["independence_required_unmet"] is False
    assert calls == 0
