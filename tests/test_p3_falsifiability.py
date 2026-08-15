"""P3 fail-soft coverage for internally inconsistent unfalsifiable classifications."""

import json
from pathlib import Path

import pytest


FUNDING_CARRY_STATEMENT = "Elevated BTC perpetual funding predicts lower next-day BTC perp returns."
FUNDING_CARRY_PARAPHRASE = (
    "When BTC perpetual funding is high, the following day's BTC perpetual return is lower."
)
CONTRADICTORY_NOTE = (
    "The claimed inverse relationship can be unambiguously confirmed or rejected via a "
    "historical backtest; the regression itself is the falsifiable claim."
)


def _claim(statement: str):
    from penrose.brain import Claim

    return Claim(
        claim_id="p3-c1",
        statement=statement,
        mechanism="funding carry predicts next-day returns",
        scope="BTC perpetual futures",
        horizon="next day",
        source_id="p3-paper",
        source_span=statement,
        claimed_metric_quote="",
        applicable_strategy_class="p3_unit_strategy",
    )


class _Bundle:
    series = {}
    requested_window = None

    def provenance_summary(self):
        return {}

    def any_synthetic(self):
        return False

    def reset_access(self):
        pass

    def accessed_synthetic(self):
        return False


def _p3_result(note: str, *, reason: str = "unfalsifiable") -> dict:
    return {
        "stage": "P3",
        "route": "unfalsifiable",
        "killed": True,
        "reason": reason,
        "note": note,
        "_llm": {"model": "mock", "cost_usd": 0.0, "cached": False},
    }


def test_p3_is_internally_inconsistent_detects_testable_rationale():
    from penrose.pipeline.extract import p3_is_internally_inconsistent

    result = _p3_result(
        "The regression itself is the falsifiable claim and can be unambiguously "
        "confirmed or rejected via a historical backtest."
    )

    assert p3_is_internally_inconsistent(result) is True


@pytest.mark.parametrize("statement", [FUNDING_CARRY_STATEMENT, FUNDING_CARRY_PARAPHRASE])
def test_p3_funding_carry_statements_are_not_silently_killed(statement):
    from penrose.pipeline.extract import p3_is_internally_inconsistent

    result = _p3_result(
        f"Although the claim says {statement} The regression is testable with historical "
        "data and a hypothesis test."
    )

    assert p3_is_internally_inconsistent(result) is True


def test_p3_is_internally_inconsistent_keeps_consistent_kill():
    from penrose.pipeline.extract import p3_is_internally_inconsistent

    result = _p3_result("Purely qualitative narrative with no measurable outcome.")

    assert p3_is_internally_inconsistent(result) is False


def _run_p3_only(tmp_path, monkeypatch, statement: str, p3: dict):
    from penrose.pipeline import run as runmod

    paper = tmp_path / "p3-paper.md"
    paper.write_text(statement)
    claim = _claim(statement)

    monkeypatch.setattr(runmod, "_register_known_modules", lambda: None)
    monkeypatch.setattr(runmod.extract, "classify_claim", lambda _claim: dict(p3))
    monkeypatch.setattr(runmod.stages, "propose_principle", lambda _decisions: None)
    monkeypatch.setattr(runmod, "write_report", lambda *_args, **_kwargs: tmp_path / "report.md")

    return runmod.run_source(
        paper,
        use_llm=True,
        claims_override=[claim],
        bundle_override=_Bundle(),
        force=True,
        max_claim_workers=1,
    )


@pytest.mark.parametrize("statement", [FUNDING_CARRY_STATEMENT, FUNDING_CARRY_PARAPHRASE])
def test_p3_inconsistent_funding_carry_routes_to_needs_review(tmp_path, monkeypatch, statement):
    from penrose import config

    out = _run_p3_only(tmp_path, monkeypatch, statement, _p3_result(CONTRADICTORY_NOTE))

    assert out["decisions"] == [{"claim_id": "p3-c1", "verdict": "needs_review",
                                 "execution_evidence": "modeled", "kill_reason": None}]
    rows = [json.loads(line) for line in config.DECISIONS_LOG.read_text().splitlines() if line.strip()]
    assert rows[-1]["verdict"] == "needs_review"
    assert rows[-1]["kill_reason"] is None
    assert "P3 returned unfalsifiable" in rows[-1]["rationale"]
    assert "historical backtest" in rows[-1]["rationale"]
    queued = [json.loads(line) for line in config.REVIEW_QUEUE.read_text().splitlines() if line.strip()]
    assert queued[-1]["type"] == "needs_review"
    assert queued[-1]["status"] == "pending"
    audit_path = Path(out["audit_path"])
    assert audit_path.exists()
    audit_stages = [json.loads(line).get("stage") for line in audit_path.read_text().splitlines()]
    assert "P3" in audit_stages
    assert "P8" in audit_stages


def test_p3_consistent_unfalsifiable_claim_is_rejected_without_kill(tmp_path, monkeypatch):
    from penrose import config

    out = _run_p3_only(
        tmp_path,
        monkeypatch,
        "A purely qualitative management narrative predicts stronger companies.",
        _p3_result("Purely qualitative narrative with no measurable outcome."),
    )

    assert out["decisions"] == [{
        "claim_id": "p3-c1",
        "verdict": "rejected_unfalsifiable",
        "execution_evidence": "modeled",
        "kill_reason": "unfalsifiable",
    }]
    rows = [json.loads(line) for line in config.DECISIONS_LOG.read_text().splitlines() if line.strip()]
    assert rows[-1]["verdict"] == "rejected_unfalsifiable"
    assert rows[-1]["kill_reason"] == "unfalsifiable"
    assert "needs_review" not in rows[-1]["rationale"]
