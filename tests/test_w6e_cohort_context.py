"""Regression for W6E-1: the learning-side cohort join must thread RuntimeContext so a
rebuild against a non-default root reads that root's ledger/specs/concepts, not the
process-global ones. The W6E two-root test exercised the corpus-side join but not this
proposal-distillation path."""
from __future__ import annotations

from penrose import learning
from penrose.runtime import RuntimeContext


def test_load_decision_records_threads_context_into_cohort_join(tmp_path, monkeypatch):
    captured = {}

    def fake_claim_cohort_index(*, decisions_path=None, analysis_path=None, context=None, **_):
        captured["context"] = context
        return {}

    # decisions file with one live row so the cohort join is actually invoked.
    dpath = tmp_path / "decisions.jsonl"
    dpath.write_text('{"claim_id": "c1", "decision_id": "d1", "verdict": "cannot_replicate"}\n',
                     encoding="utf-8")
    apath = tmp_path / "analysis_index.jsonl"
    apath.write_text("", encoding="utf-8")

    monkeypatch.setattr("penrose.evidence_cards.claim_cohort_index", fake_claim_cohort_index)

    ctx = RuntimeContext.from_root(tmp_path / "epoch-one")
    learning.load_decision_records(dpath, apath, context=ctx)
    assert captured["context"] is ctx  # threaded, not silently global/None


def test_load_decision_records_without_context_is_unchanged(tmp_path, monkeypatch):
    captured = {}

    def fake_claim_cohort_index(*, decisions_path=None, analysis_path=None, context=None, **_):
        captured["context"] = context
        return {}

    dpath = tmp_path / "decisions.jsonl"
    dpath.write_text('{"claim_id": "c1", "decision_id": "d1", "verdict": "cannot_replicate"}\n',
                     encoding="utf-8")
    monkeypatch.setattr("penrose.evidence_cards.claim_cohort_index", fake_claim_cohort_index)
    learning.load_decision_records(dpath, None)
    assert captured["context"] is None  # legacy callers unaffected
