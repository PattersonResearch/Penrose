from __future__ import annotations

import ast
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from penrose import (
    brainstore,
    commons,
    concepts,
    config,
    corpus_catalog,
    digest,
    dream,
    evidence_cards,
    learning,
)
from penrose.brain import Claim, Decision
from penrose.pipeline import decisions as decision_builders
from penrose.pipeline import run as runmod


ROOT = Path(__file__).resolve().parents[1]
LEAK_ROW = {
    "verdict": "kill",
    "adjudication_status": "non_adjudicable",
    "convergence_gap": {
        "dimensions": [{"axis": "coverage", "status": "non_nil"}],
        "severity": "material",
    },
}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _card(**updates) -> dict:
    card = {
        "analysis_backed": True,
        "verdict": "kill",
        "synthetic": False,
        "fidelity": {"faithful": True},
    }
    card.update(updates)
    return card


def _proxy_row(**updates) -> dict:
    row = {
        "decision_id": "proxy-d1",
        "claim_id": "proxy-c1",
        "claim_statement": "A frozen claim exercised against proxy data.",
        "verdict": "proxy_provisional",
        "kill_reason": None,
        "adjudication_status": "non_adjudicable",
        "proxy_test_outcome": {
            "would_be_verdict": "kill",
            "kill_reason": "no_oos_edge",
            "metrics": {"dsr": -0.2},
        },
        "convergence_gap": {
            "dimensions": [{"axis": "coverage", "status": "non_nil"}],
            "severity": "material",
        },
    }
    row.update(updates)
    return row


def _leak_row(**updates) -> dict:
    row = {
        "decision_id": "leak-d1",
        "claim_id": "leak-c1",
        "claim_statement": "A non-adjudicable new-schema row with an adjudicable verdict.",
        **LEAK_ROW,
    }
    row.update(updates)
    return row


def test_proxy_state_is_canonical_and_excluded_from_corpus_and_tallies():
    card = _card(**_proxy_row())

    assert "proxy_provisional" in evidence_cards.NON_ADJUDICABLE_VERDICTS
    assert evidence_cards.corpus_eligibility(card) == (False, "not_adjudicable")
    assert evidence_cards.scientific_eligibility(card) == (False, "not_adjudicable")
    assert evidence_cards._adjudicable_for_tally(card) is False


@pytest.mark.parametrize("verdict", ["kill", "watch", "research-supported"])
def test_new_schema_guard_is_noop_for_legacy_adjudicable_verdicts(verdict):
    assert evidence_cards.new_schema_nonadjudicable({"verdict": verdict}) is False


def test_new_schema_guard_and_tally_reject_literal_verdict_leak_row():
    row = dict(LEAK_ROW)

    assert evidence_cards.new_schema_nonadjudicable(row) is True
    assert evidence_cards.scientific_eligibility(_card(**row)) == (
        False,
        "non_adjudicable_status",
    )
    assert evidence_cards._adjudicable_for_tally(row) is False


@pytest.mark.parametrize("status", [None, "unknown", ""])
def test_scientific_eligibility_fails_closed_on_new_schema_unknown_status(status):
    card = _card(convergence_gap={"dimensions": [], "severity": "nil"})
    if status is not None:
        card["adjudication_status"] = status

    assert evidence_cards.scientific_eligibility(card) == (
        False,
        "adjudication_status_unknown",
    )
    assert evidence_cards.corpus_eligibility(card) == (
        False,
        "adjudication_status_unknown",
    )


def test_scientific_eligibility_fails_closed_on_unknown_convergence_status():
    card = _card(
        adjudication_status="adjudicable",
        convergence_gap={
            "dimensions": [{"axis": "coverage", "status": "unknown"}],
            "severity": "nil",
        },
    )

    assert evidence_cards.scientific_eligibility(card) == (
        False,
        "convergence_status_unknown",
    )


def test_scientific_eligibility_is_a_strict_superset_of_legacy_exclusions():
    assert evidence_cards.scientific_eligibility(_card(synthetic=True)) == (
        False,
        "synthetic",
    )
    assert evidence_cards.scientific_eligibility(
        _card(fidelity={"faithful": False})
    ) == (False, "unverified_fidelity")


def test_proxy_constructor_persists_only_new_rows_and_queues_outcome_blind_gap(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "REVIEW_QUEUE", tmp_path / "review_queue.jsonl")
    claim = Claim(
        claim_id="proxy-c1",
        statement="A frozen proxy test claim.",
        mechanism="declared mechanism",
        scope="unit",
        horizon="1d",
        source_id="proxy-source",
        source_span="A frozen proxy test claim.",
        claimed_metric_quote="declared metric",
    )
    outcome = {
        "would_be_verdict": "kill",
        "kill_reason": "no_oos_edge",
        "metrics": {"dsr": -0.2},
    }
    gap = {
        "dimensions": [{"axis": "coverage", "status": "non_nil"}],
        "severity": "material",
    }

    decision = decision_builders._proxy_provisional(
        claim,
        outcome,
        gap,
        {"claim_id": claim.claim_id, "stages": {}},
        {"claims": [], "source_id": claim.source_id, "idempotency": {"run_id": "unit"}},
    )
    outcome["metrics"]["dsr"] = 99
    gap["severity"] = "minor"

    row = json.loads(config.DECISIONS_LOG.read_text().splitlines()[-1])
    queued = json.loads(config.REVIEW_QUEUE.read_text().splitlines()[-1])
    assert row["verdict"] == "proxy_provisional"
    assert row["adjudication_status"] == "non_adjudicable"
    assert row["proxy_test_outcome"]["metrics"]["dsr"] == -0.2
    assert row["convergence_gap"]["severity"] == "material"
    assert queued["type"] == "proxy_convergence"
    assert queued["convergence_gap"]["severity"] == "material"
    assert "proxy_test_outcome" not in queued
    assert decision.adjudication_status == "non_adjudicable"
    assert not {
        "adjudication_status", "proxy_test_outcome", "convergence_gap"
    }.intersection(asdict(Decision("legacy", "legacy", "kill", "gate", "legacy")))


def test_learning_does_not_seed_proxy_principles(tmp_path):
    decisions_path = tmp_path / "decisions.jsonl"
    analysis_path = tmp_path / "analysis_index.jsonl"
    _write_jsonl(decisions_path, [_proxy_row()])

    records = learning.load_decision_records(decisions_path, analysis_path)

    assert records == []
    assert learning.distill_principles(records=records) == []


def test_learning_rejects_literal_verdict_leak_row(tmp_path):
    decisions_path = tmp_path / "decisions.jsonl"
    analysis_path = tmp_path / "analysis_index.jsonl"
    _write_jsonl(decisions_path, [_leak_row()])

    records = learning.load_decision_records(decisions_path, analysis_path)

    assert records == []
    assert learning.distill_principles(records=records) == []


def test_dream_reflection_packet_excludes_proxy(monkeypatch):
    card = _card(**_proxy_row(), statement="Proxy diagnostic")
    monkeypatch.setattr(evidence_cards, "build_cards", lambda *args, **kwargs: [card])

    packet = dream.build_evidence_packet()

    assert packet["eligible_verdicts"] == []


def test_dream_reflection_packet_rejects_literal_verdict_leak_row(monkeypatch):
    card = _card(**_leak_row(), statement="Leaked kill")
    monkeypatch.setattr(evidence_cards, "build_cards", lambda *args, **kwargs: [card])

    packet = dream.build_evidence_packet()

    assert packet["eligible_verdicts"] == []


def test_commons_does_not_export_proxy(tmp_path, monkeypatch):
    analysis_path = tmp_path / "analysis_index.jsonl"
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(analysis_path, [_proxy_row()])
    _write_jsonl(decisions_path, [_proxy_row()])
    monkeypatch.setattr(config, "ANALYSIS_INDEX", analysis_path)
    monkeypatch.setattr(config, "DECISIONS_LOG", decisions_path)

    result = commons.export_kill_records(tmp_path / "out")

    assert result["exported"] == 0
    assert list((tmp_path / "out").glob("*.killrecord.json")) == []
    with pytest.raises(ValueError, match="not adjudicable"):
        commons.kill_record_from_row(_proxy_row())


def test_commons_rejects_literal_verdict_leak_row(tmp_path, monkeypatch):
    analysis_path = tmp_path / "analysis_index.jsonl"
    decisions_path = tmp_path / "decisions.jsonl"
    row = _leak_row()
    _write_jsonl(analysis_path, [row])
    _write_jsonl(decisions_path, [row])
    monkeypatch.setattr(config, "ANALYSIS_INDEX", analysis_path)
    monkeypatch.setattr(config, "DECISIONS_LOG", decisions_path)

    result = commons.export_kill_records(tmp_path / "out")

    assert result["exported"] == 0
    assert list((tmp_path / "out").glob("*.killrecord.json")) == []
    with pytest.raises(ValueError, match="not adjudicable"):
        commons.kill_record_from_row(row)


def test_catalog_does_not_map_proxy_to_a_terminal_outcome(tmp_path, monkeypatch):
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, [_proxy_row()])
    monkeypatch.setattr(corpus_catalog, "public_key_from_private", lambda _key: "public")
    monkeypatch.setattr(
        commons,
        "sign_receipt",
        lambda receipt, _key: {**receipt, "signature_alg": "ed25519", "signature": "unit"},
    )

    result = corpus_catalog.generate_catalog(
        decisions_path=decisions_path,
        output_dir=tmp_path / "catalog",
        private_key_pem="private",
        trusted_public_key_path=None,
    )
    catalog = json.loads(Path(result["catalog"]).read_text())["catalog"]

    assert catalog["attempts"] == []
    assert catalog["attempt_count"] == 0


def test_catalog_does_not_map_literal_verdict_leak_row_to_terminal_kill(
    tmp_path, monkeypatch
):
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, [_leak_row()])
    monkeypatch.setattr(corpus_catalog, "public_key_from_private", lambda _key: "public")
    monkeypatch.setattr(
        commons,
        "sign_receipt",
        lambda receipt, _key: {**receipt, "signature_alg": "ed25519", "signature": "unit"},
    )

    result = corpus_catalog.generate_catalog(
        decisions_path=decisions_path,
        output_dir=tmp_path / "catalog",
        private_key_pem="private",
        trusted_public_key_path=None,
    )
    catalog = json.loads(Path(result["catalog"]).read_text())["catalog"]

    assert catalog["attempts"] == []
    assert catalog["attempt_count"] == 0


def test_digest_refuses_to_sign_proxy(tmp_path):
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, [_proxy_row()])

    with pytest.raises(digest.DigestError, match="non-adjudicable"):
        digest.write_digest(
            ["proxy-d1"],
            out_dir=tmp_path / "digest",
            decisions_path=decisions_path,
            bundles_root=tmp_path / "bundles",
        )
    assert not (tmp_path / "digest").exists()


def test_digest_rejects_literal_verdict_leak_row_at_both_admission_paths(tmp_path):
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, [_leak_row()])

    with pytest.raises(digest.DigestError, match="non-adjudicable"):
        digest._compose_digest(
            ["leak-d1"],
            title=None,
            audience=None,
            decisions_path=decisions_path,
            bundles_root=tmp_path / "bundles",
            catalog_dir=tmp_path / "catalog",
        )
    with pytest.raises(digest.DigestError, match="non-adjudicable"):
        digest.write_digest(
            ["leak-d1"],
            out_dir=tmp_path / "digest",
            decisions_path=decisions_path,
            bundles_root=tmp_path / "bundles",
        )
    assert not (tmp_path / "digest").exists()


def test_brainstore_rebuild_excludes_proxy(tmp_path, monkeypatch):
    from penrose import llm

    decisions_path = tmp_path / "decisions.jsonl"
    concepts_path = tmp_path / "concepts.jsonl"
    principles_path = tmp_path / "principles.jsonl"
    _write_jsonl(decisions_path, [_proxy_row()])
    monkeypatch.setattr(llm, "embed_local_available", lambda: False)
    monkeypatch.setattr(config, "DECISIONS_LOG", decisions_path)
    monkeypatch.setattr(config, "CONCEPTS", concepts_path)
    monkeypatch.setattr(config, "PRINCIPLES_LOG", principles_path)

    counts = brainstore.rebuild_from_flat_files(
        db_path=tmp_path / "brain.db",
        decisions_path=decisions_path,
        concepts_path=concepts_path,
        principles_path=principles_path,
    )
    store = brainstore.BrainStore(tmp_path / "brain.db", auto_rebuild=False)

    assert counts["decisions"] == 0
    assert store.get("atoms/penrose/decision/proxy-d1") is None


def test_brainstore_rebuild_rejects_literal_verdict_leak_row(tmp_path, monkeypatch):
    from penrose import llm

    decisions_path = tmp_path / "decisions.jsonl"
    concepts_path = tmp_path / "concepts.jsonl"
    principles_path = tmp_path / "principles.jsonl"
    _write_jsonl(decisions_path, [_leak_row()])
    monkeypatch.setattr(llm, "embed_local_available", lambda: False)

    counts = brainstore.rebuild_from_flat_files(
        db_path=tmp_path / "brain.db",
        decisions_path=decisions_path,
        concepts_path=concepts_path,
        principles_path=principles_path,
    )
    store = brainstore.BrainStore(tmp_path / "brain.db", auto_rebuild=False)

    assert counts["decisions"] == 0
    assert store.get("atoms/penrose/decision/leak-d1") is None


def test_concept_extraction_creates_no_proxy_evidence():
    assert concepts.extract(_proxy_row(statement="Proxy diagnostic"), use_llm=False) is None


def test_concept_extraction_rejects_literal_verdict_leak_row():
    assert concepts.extract(_leak_row(statement="Leaked kill"), use_llm=False) is None


def test_live_stats_count_proxy_separately_from_kills_and_survivals(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LIVE_JSON", tmp_path / "dashboard" / "live.json")
    monkeypatch.setattr(runmod, "_pending_count", lambda: 0)
    monkeypatch.setattr(runmod, "_open_data_requests", lambda: [])
    decision = Decision(
        decision_id="proxy-d1",
        claim_id="proxy-c1",
        verdict="proxy_provisional",
        kill_reason=None,
        rationale="diagnostic only",
    )

    runmod._write_live("source", "source", [decision], {}, None, False, 0, "unit", False)
    stats = json.loads(config.LIVE_JSON.read_text())["stats"]

    assert stats["proxy_provisional"] == 1
    assert stats["kills"] == 0
    assert stats["watch"] == 0
    assert stats["supported"] == 0


def test_proxy_constructor_is_wired_only_through_the_verdict_service():
    callers: list[str] = []
    for path in sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name == "_proxy_provisional":
                callers.append(str(path.relative_to(ROOT)))

    assert callers == []
    assert (
        "proxy_provisional=decisions._proxy_provisional"
        in (ROOT / "src/penrose/pipeline/run.py").read_text()
    )
    assert (
        "decision = deps.proxy_provisional("
        in (ROOT / "src/penrose/pipeline/run_services/verdict.py").read_text()
    )
