from __future__ import annotations

import json

from penrose import config


def _append_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_active_review_queue_collapses_latest_pending_by_identity():
    from penrose import views

    _append_jsonl(config.REVIEW_QUEUE, [
        {"type": "decision", "proposal_id": "p1", "decision_id": "d1", "claim_id": "c1", "status": "pending"},
        {"type": "decision", "proposal_id": "p1", "decision_id": "d1", "claim_id": "c1", "status": "pending"},
        {"type": "decision", "proposal_id": "p1", "decision_id": "d1", "claim_id": "c1", "status": "approved"},
        {"type": "decision", "decision_id": "d2", "claim_id": "c2", "status": "pending"},
        {"type": "needs_review", "claim_id": "c3"},
    ])

    active = views.active_review_queue()
    assert active[0]["identity"] == "d2"
    assert active[1]["identity"].startswith("c3:needs_review:")
    assert views.active_review_count() == 2

    raw_pending = sum(1 for row in _read_jsonl(config.REVIEW_QUEUE) if row.get("status", "pending") == "pending")
    assert raw_pending > views.active_review_count()


def test_views_status_and_dashboard_review_queue_use_same_canonical_count():
    from penrose import views
    from dashboard import live_server

    _append_jsonl(config.REVIEW_QUEUE, [
        {"type": "decision", "proposal_id": "p1", "decision_id": "d1", "claim_id": "c1", "status": "pending"},
        {"type": "decision", "proposal_id": "p1", "decision_id": "d1", "claim_id": "c1", "status": "pending"},
        {"type": "decision", "decision_id": "d2", "claim_id": "c2", "status": "pending"},
    ])

    status = views.status()
    assert status["active_review_count"] == views.active_review_count()
    assert status["active_review_count"] == len(live_server._read_review_queue())


def test_active_data_requests_close_when_claim_reverdicted():
    from penrose import views

    _append_jsonl(config.DATA_REQUESTS, [
        {
            "request_id": "r1",
            "claim_id": "X",
            "status": "open",
            "missing_series": ["vendor.series"],
            "auto_fetch_attempted": False,
        }
    ])
    _append_jsonl(config.DECISIONS_LOG, [
        {"decision_id": "X-d1", "claim_id": "X", "verdict": "needs_data"},
    ])

    assert views.active_data_requests() == [
        {"claim_id": "X", "missing_series": ["vendor.series"], "auto_fetch_attempted": False}
    ]

    _append_jsonl(config.DECISIONS_LOG, [
        {"decision_id": "X-d2", "claim_id": "X", "verdict": "kill"},
    ])

    assert views.active_data_requests() == []
    assert len(_read_jsonl(config.DATA_REQUESTS)) == 1


def test_p9_approve_by_id_marks_all_rows_for_that_identity_only(monkeypatch):
    from penrose.pipeline import p9_review

    _append_jsonl(config.REVIEW_QUEUE, [
        {
            "type": "decision",
            "decision_id": "A",
            "claim_id": "claim-a",
            "verdict": "kill",
            "status": "pending",
            "kill_reason": "test",
        },
        {
            "type": "decision",
            "decision_id": "B",
            "claim_id": "claim-b",
            "verdict": "watch",
            "status": "pending",
        },
        {
            "type": "decision",
            "decision_id": "A",
            "claim_id": "claim-a",
            "verdict": "kill",
            "status": "pending",
            "kill_reason": "test",
        },
    ])

    class FakePromotionClient:
        def __init__(self, approved_by):
            self.approved_by = approved_by

        def put_atom(self, *_args, **_kwargs):
            return {"slug": "decision/A", "ok": True}

        def link(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(p9_review, "PromotionClient", FakePromotionClient)

    class Args:
        id = "A"
        idx = None
        approver = "unit"

    p9_review.cmd_approve(Args())

    rows = _read_jsonl(config.REVIEW_QUEUE)
    rows_by_decision = {}
    for row in rows:
        rows_by_decision.setdefault(row["decision_id"], []).append(row)
    assert {row["status"] for row in rows_by_decision["A"]} == {"approved"}
    assert [row["status"] for row in rows_by_decision["B"]] == ["pending"]


def test_p9_approve_preserves_corrupt_review_queue_lines(monkeypatch):
    from penrose.pipeline import p9_review

    valid = {
        "type": "decision",
        "decision_id": "valid-decision",
        "claim_id": "claim-a",
        "verdict": "kill",
        "status": "pending",
        "kill_reason": "test",
    }
    config.REVIEW_QUEUE.parent.mkdir(parents=True, exist_ok=True)
    corrupt = "{this is not json"
    config.REVIEW_QUEUE.write_text(json.dumps(valid, sort_keys=True) + "\n" + corrupt + "\n")

    class FakePromotionClient:
        def __init__(self, approved_by):
            self.approved_by = approved_by

        def put_atom(self, *_args, **_kwargs):
            return {"slug": "decision/valid-decision", "ok": True}

        def link(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(p9_review, "PromotionClient", FakePromotionClient)

    class Args:
        id = "valid-decision"
        idx = None
        approver = "unit"

    p9_review.cmd_approve(Args())

    lines = config.REVIEW_QUEUE.read_text().splitlines()
    assert lines[1] == corrupt
    parsed = [json.loads(line) for line in lines if line.startswith("{\"")]
    assert parsed[0]["status"] == "approved"


def test_claim_only_review_identity_distinguishes_distinct_legacy_rows():
    from penrose import views

    _append_jsonl(config.REVIEW_QUEUE, [
        {"type": "decision", "claim_id": "same-claim", "status": "pending", "verdict": "watch"},
        {"type": "needs_review", "claim_id": "same-claim", "status": "pending", "reason": "manual"},
    ])

    active = views.active_review_queue()

    assert len(active) == 2
    assert [row["type"] for row in active] == ["decision", "needs_review"]
    assert len({row["identity"] for row in active}) == 2
    assert all(row["identity"].startswith("same-claim:") for row in active)


def test_modern_review_identity_is_unchanged():
    from penrose import views

    assert views.review_identity({"proposal_id": "p1", "decision_id": "d1", "claim_id": "c1"}) == "p1"
    assert views.review_identity({"decision_id": "d1", "claim_id": "c1"}) == "d1"
