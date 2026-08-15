from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from penrose import config
from penrose.brain import Claim
from penrose.pipeline import decisions, stages


def _claim(claim_id: str = "same-c1") -> Claim:
    return Claim(
        claim_id=claim_id,
        statement="A declared signal predicts future returns.",
        mechanism="declared mechanism",
        scope="daily returns",
        horizon="one day",
        source_id="source-1",
        source_span="A declared signal predicts future returns.",
        claimed_metric_quote="positive return",
        expected_edge=0.01,
    )


class _ExactReader:
    atom = (
        "---\nkind: claim\ndecision_id: prior-d1\nverdict: watch\n"
        "logged_at: 2026-07-01T12:00:00+00:00\n---\n"
    )

    def get(self, slug):
        return self.atom if slug == "atoms/penrose/claim/same-c1" else None

    def graph(self, slug, depth=1):
        return ""


def test_exact_duplicate_builds_terminal_inform_and_preserves_adjudication_counts(
    tmp_path, monkeypatch
):
    claim = _claim()
    p5 = stages.p5_dedup(claim, _ExactReader())
    assert p5["duplicate"] is True
    assert p5["killed"] is False
    assert p5["prior"] == {
        "decision_id": "prior-d1",
        "verdict": "watch",
        "logged_at": "2026-07-01T12:00:00+00:00",
        "atom": "atoms/penrose/claim/same-c1",
    }

    log = tmp_path / "decisions.jsonl"
    log.write_text(json.dumps({
        "decision_id": "prior-d1", "claim_id": claim.claim_id,
        "verdict": "watch", "source_id": claim.source_id,
    }) + "\n")
    monkeypatch.setattr(config, "DECISIONS_LOG", log)
    monkeypatch.setattr(decisions, "_emit_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(decisions, "_now", lambda: "2026-07-14T00:00:00+00:00")
    run_log = {"claims": [], "source_id": claim.source_id, "idempotency": {"run_id": "run-1"}}
    rec = {"stages": {"P5": p5}}

    duplicate = decisions._duplicate(
        claim, p5["prior"], p5["mode"], p5, rec, run_log
    )
    rows = [json.loads(line) for line in log.read_text().splitlines()]

    assert duplicate.verdict == "duplicate"
    assert duplicate.kill_reason is None
    assert "already adjudicated -> watch (decision prior-d1, 2026-07-01)" in duplicate.rationale
    assert "use --force to re-run" in duplicate.rationale
    assert "Matched dedup mode: exact-claim-id" in duplicate.rationale
    assert (
        "Same claim with different data would be a distinct, linked re-adjudication "
        "(planned, not yet implemented)."
    ) in duplicate.rationale
    assert duplicate.metrics["prior_decision_id"] == "prior-d1"
    assert duplicate.metrics["prior_verdict"] == "watch"
    assert duplicate.metrics["dedup_mode"] == "exact-claim-id"
    assert sum(row["verdict"] == "kill" for row in rows) == 0
    assert sum(row["verdict"] in {
        "kill", "underpowered", "watch", "research-supported"
    } for row in rows) == 1


def test_cosine_duplicate_carries_best_prior_and_similarity(monkeypatch):
    from penrose import llm

    class Reader:
        def get(self, slug):
            if slug == "atoms/penrose/claim/new-c1":
                return None
            if slug == "atoms/penrose/decision/prior-cos-d1":
                return (
                    "---\ndecision_id: prior-cos-d1\nverdict: research-supported\n"
                    "logged_at: 2026-06-30T00:00:00+00:00\n---\n"
                )
            return None

        def search(self, query, limit=5):
            return "atoms/penrose/decision/prior-cos-d1 :: matching claim :: 0.95\n"

        def graph(self, slug, depth=1):
            return ""

    monkeypatch.setattr(llm, "embed_available", lambda: True)
    monkeypatch.setattr(llm, "embed", lambda text: [1.0, 0.0])
    monkeypatch.setattr(llm, "cosine", lambda left, right: 0.95)

    p5 = stages.p5_dedup(_claim("new-c1"), Reader())

    assert p5["duplicate"] is True
    assert p5["killed"] is False
    assert p5["mode"] == "embedding-cosine"
    assert p5["similarity"] == 0.95
    assert p5["best_hit"].startswith("atoms/penrose/decision/prior-cos-d1")
    assert p5["prior"]["decision_id"] == "prior-cos-d1"
    assert p5["prior"]["verdict"] == "research-supported"


def test_cosine_review_band_remains_review_not_duplicate(monkeypatch):
    from penrose import llm

    reader = SimpleNamespace(
        get=lambda slug: None,
        search=lambda query, limit=5: (
            "atoms/penrose/decision/review-d1 :: related claim :: 0.80\n"
        ),
    )
    monkeypatch.setattr(llm, "embed_available", lambda: True)
    monkeypatch.setattr(llm, "embed", lambda text: [1.0, 0.0])
    monkeypatch.setattr(llm, "cosine", lambda left, right: 0.80)

    p5 = stages.p5_dedup(_claim("review-c1"), reader)

    assert p5["duplicate"] is False
    assert p5["killed"] is False
    assert p5["review_threshold_hit"] is True
    assert p5["note"].startswith("review: 0.75 ≤ cosine < 0.92")


def test_decision_rejects_unknown_state_but_accepts_duplicate():
    from penrose.brain import Decision

    assert Decision("dup", "c1", "duplicate", None, "inform").verdict == "duplicate"
    with pytest.raises(ValueError, match="unsupported decision state"):
        Decision("bad", "c1", "commercial-success", None, "invalid")
