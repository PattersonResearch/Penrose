from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


def _snapshot(path: Path):
    if not path.exists():
        return None
    if path.is_file():
        files = [path]
    else:
        files = sorted(item for item in path.rglob("*") if item.is_file())
    out = []
    for item in files:
        digest = hashlib.sha256(item.read_bytes()).hexdigest()
        out.append((str(item.relative_to(path if path.is_dir() else path.parent)), item.stat().st_size, digest))
    return tuple(out)


def _args(ident: str, approver: str = "human-unit", reason: str = ""):
    return type("Args", (), {"id": ident, "idx": None, "approver": approver, "reason": reason})()


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_fresh_isolated_store_p9_list_show_approve_link_and_read(tmp_path, capsys):
    from penrose import config
    from penrose.brain import BrainReader, slug
    from penrose.pipeline import p9_review

    production_brainstore = config.ROOT / ".brainstore"
    production_brain = config.ROOT / ".brain"
    before = {
        ".brainstore": _snapshot(production_brainstore),
        ".brain": _snapshot(production_brain),
    }

    # The shared fixture makes these paths fresh and isolated before this test starts.
    assert config.BRAINSTORE_DB == tmp_path / ".brainstore" / "atoms.db"
    assert config.BRAIN_HOME == tmp_path / ".brain"
    reader = BrainReader()
    assert reader.list() == ""

    proposal_id = "fresh-proposal-001"
    decision_id = "fresh-decision-001"
    claim_id = "fresh-claim-001"
    _append(config.REVIEW_QUEUE, {
        "type": "decision",
        "proposal_id": proposal_id,
        "decision_id": decision_id,
        "claim_id": claim_id,
        "verdict": "kill",
        "kill_reason": "no_oos_edge",
        "rationale": "isolated P9 smoke proposal",
        "claim_statement": "the isolated claim is tested",
        "metrics": {"search_denominator": 1},
        "status": "pending",
    })

    p9_review.cmd_list(None)
    assert proposal_id in capsys.readouterr().out

    p9_review.cmd_show(_args(proposal_id))
    shown = json.loads(capsys.readouterr().out)
    assert shown["proposal_id"] == proposal_id
    assert shown["claim_id"] == claim_id

    p9_review.cmd_approve(_args(proposal_id))
    assert _rows(config.REVIEW_QUEUE)[0]["status"] == "approved"

    decision_slug = slug("decision", decision_id)
    claim_slug = slug("claim", claim_id)
    content = reader.get(decision_slug)
    assert content is not None
    assert "isolated P9 smoke proposal" in content
    assert decision_slug in reader.list()
    assert f"{decision_slug} -[evaluated_in/out]- {claim_slug}" in reader.graph(decision_slug, depth=1)
    with sqlite3.connect(config.BRAINSTORE_DB) as conn:
        edge = conn.execute(
            "SELECT from_slug, to_slug, link_type FROM edges WHERE from_slug = ?",
            (decision_slug,),
        ).fetchone()
    assert edge == (decision_slug, claim_slug, "evaluated_in")

    reject_proposal = "reject-proposal-001"
    reject_decision = "reject-decision-001"
    _append(config.REVIEW_QUEUE, {
        "type": "decision",
        "proposal_id": reject_proposal,
        "decision_id": reject_decision,
        "claim_id": "reject-claim-001",
        "verdict": "watch",
        "rationale": "must not be committed",
        "status": "pending",
    })
    p9_review.cmd_reject(_args(reject_proposal, reason="not accepted"))
    assert reader.get(slug("decision", reject_decision)) is None
    assert _rows(config.REVIEW_QUEUE)[-1]["status"] == "rejected"

    engine_proposal = "engine-error-proposal-001"
    engine_decision = "engine-error-decision-001"
    _append(config.REVIEW_QUEUE, {
        "type": "engine_error",
        "proposal_id": engine_proposal,
        "decision_id": engine_decision,
        "claim_id": "engine-error-claim-001",
        "rationale": "engine failed before adjudication",
        "status": "pending",
    })
    try:
        p9_review.cmd_approve(_args(engine_proposal))
    except SystemExit as exc:
        assert "engine errors are fixed in code" in str(exc)
    else:
        raise AssertionError("engine_error approval must be refused")
    assert reader.get(slug("decision", engine_decision)) is None
    assert _rows(config.REVIEW_QUEUE)[-1]["status"] == "pending"

    assert before == {
        ".brainstore": _snapshot(production_brainstore),
        ".brain": _snapshot(production_brain),
    }
