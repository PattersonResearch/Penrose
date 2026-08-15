from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from penrose import corpus, evidence_cards
from penrose.brain import Claim, Decision


def _set_manifest_path(monkeypatch, tmp_path: Path) -> Path:
    from penrose import config

    path = tmp_path / "corpus_epoch.json"
    monkeypatch.setattr(config, "CORPUS_EPOCH_MANIFEST", path)
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_active_corpus_epoch_id_fail_open_and_reads_manifest(tmp_path, monkeypatch):
    from penrose.corpus_epoch_meta import active_corpus_epoch_id

    path = _set_manifest_path(monkeypatch, tmp_path)
    assert active_corpus_epoch_id() is None

    path.write_text("")
    assert active_corpus_epoch_id() is None

    path.write_text("{not-json")
    assert active_corpus_epoch_id() is None

    path.write_text(json.dumps({"active_corpus_epoch_id": "E1", "created_at": "2026-01-01T00:00:00+00:00"}))
    assert active_corpus_epoch_id() == "E1"


def test_set_active_corpus_epoch_writes_atomically_and_round_trips(tmp_path, monkeypatch):
    from penrose.corpus_epoch_meta import active_corpus_epoch_id, set_active_corpus_epoch

    path = _set_manifest_path(monkeypatch, tmp_path)
    set_active_corpus_epoch("E2")

    doc = json.loads(path.read_text())
    assert doc["active_corpus_epoch_id"] == "E2"
    assert doc["created_at"]
    assert active_corpus_epoch_id() == "E2"
    assert list(tmp_path.glob("corpus_epoch.json.*.tmp")) == []


def test_set_active_corpus_epoch_uses_storage_protocol_with_exact_legacy_bytes(
    tmp_path, monkeypatch
):
    from penrose import corpus_epoch_meta

    path = _set_manifest_path(monkeypatch, tmp_path)
    monkeypatch.setattr(
        corpus_epoch_meta,
        "datetime",
        type(
            "FixedDatetime",
            (),
            {"now": staticmethod(lambda _tz: datetime.fromisoformat("2026-07-13T12:34:56+00:00"))},
        ),
    )
    observed: list[tuple[Path, str]] = []

    def record_atomic_replace(candidate, payload):
        observed.append((Path(candidate), payload))

    monkeypatch.setattr(corpus_epoch_meta.storage, "atomic_replace", record_atomic_replace)
    corpus_epoch_meta.set_active_corpus_epoch(" E2 ")

    assert observed == [
        (
            path,
            '{"active_corpus_epoch_id": "E2", "created_at": "2026-07-13T12:34:56+00:00"}\n',
        )
    ]


def test_stamp_epoch_adds_active_preserves_existing_and_sets_none(tmp_path, monkeypatch):
    from penrose.corpus_epoch_meta import set_active_corpus_epoch, stamp_epoch

    _set_manifest_path(monkeypatch, tmp_path)
    assert stamp_epoch({}) == {"corpus_epoch_id": None}

    set_active_corpus_epoch("E1")
    assert stamp_epoch({}) == {"corpus_epoch_id": "E1"}
    assert stamp_epoch({"corpus_epoch_id": "carried"}) == {"corpus_epoch_id": "carried"}
    assert stamp_epoch({"corpus_epoch_id": None}) == {"corpus_epoch_id": "E1"}


def _decision_rows() -> list[dict]:
    return [
        {"decision_id": "d-e1", "claim_id": "claim-e1", "verdict": "kill", "corpus_epoch_id": "E1"},
        {"decision_id": "d-legacy", "claim_id": "claim-legacy", "verdict": "kill"},
        {"decision_id": "d-e2", "claim_id": "claim-e2", "verdict": "kill", "corpus_epoch_id": "E2"},
    ]


def _concept_rows() -> list[dict]:
    base = {
        "reusable_principle": "same recurring observation",
        "evidence_direction": "negative",
        "created_at": "2026-01-01T00:00:00+00:00",
        "source_type": "external_source",
        "data_provenance": {"strategy_family": "fam", "data_domain": "rates"},
    }
    return [
        {**base, "concept_id": "c-e1", "source_claim_id": "claim-e1", "corpus_epoch_id": "E1"},
        {**base, "concept_id": "c-legacy", "source_claim_id": "claim-legacy"},
        {**base, "concept_id": "c-e2", "source_claim_id": "claim-e2", "corpus_epoch_id": "E2"},
    ]


def test_legacy_rows_still_load_and_specific_epoch_excludes_legacy(tmp_path):
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, _decision_rows())

    all_cards = evidence_cards.build_cards(decisions_path=decisions_path)
    assert {card["claim_id"] for card in all_cards} == {"claim-e1", "claim-legacy", "claim-e2"}
    assert [card for card in all_cards if card["claim_id"] == "claim-legacy"][0]["corpus_epoch_id"] is None

    e1_cards = evidence_cards.build_cards(decisions_path=decisions_path, corpus_epoch_id="E1")
    assert [card["claim_id"] for card in e1_cards] == ["claim-e1"]

    all_graph = corpus.build(_concept_rows(), min_support=1, current_year=2026)
    assert all_graph["levels"]["observation"] == 3
    e1_graph = corpus.build(_concept_rows(), min_support=1, current_year=2026, corpus_epoch_id="E1")
    assert e1_graph["levels"]["observation"] == 1
    assert [node["node_id"] for node in e1_graph["nodes"] if node.get("level") == "observation"] == ["c-e1"]


def test_epoch_selection_filter_mixed_rows(tmp_path):
    decisions_path = tmp_path / "decisions.jsonl"
    _write_jsonl(decisions_path, _decision_rows())

    assert [card["claim_id"] for card in evidence_cards.build_cards(decisions_path=decisions_path)] == [
        "claim-e1", "claim-legacy", "claim-e2",
    ]
    assert [card["claim_id"] for card in evidence_cards.build_cards(
        decisions_path=decisions_path, corpus_epoch_id="E1")] == ["claim-e1"]

    graph_all = corpus.build(_concept_rows(), min_support=1, current_year=2026)
    graph_e1 = corpus.build(_concept_rows(), min_support=1, current_year=2026, corpus_epoch_id="E1")
    assert [node["node_id"] for node in graph_all["nodes"] if node.get("level") == "observation"] == [
        "c-e1", "c-e2", "c-legacy",
    ]
    assert [node["node_id"] for node in graph_e1["nodes"] if node.get("level") == "observation"] == ["c-e1"]


def test_epoch_metadata_does_not_change_decision_semantics(tmp_path, monkeypatch):
    from penrose.corpus_epoch_meta import set_active_corpus_epoch
    from penrose.pipeline import run as runmod

    _set_manifest_path(monkeypatch, tmp_path)
    monkeypatch.setattr(runmod, "_now", lambda: "2026-01-01T00:00:00+00:00")

    claim = Claim(
        claim_id="claim-a",
        statement="X predicts Y.",
        mechanism="predictive relation",
        scope="test",
        horizon="1d",
        source_id="source-a",
        source_span="source text",
        claimed_metric_quote="t=2",
    )
    decision = Decision(
        decision_id="claim-a-d1",
        claim_id="claim-a",
        verdict="kill",
        kill_reason="low_edge_t",
        rationale="statistic fails",
        metrics={"edge_t": 0.1},
    )
    run_log = {"source_id": "source-a", "idempotency": {"run_id": "run-a"}}

    before_decision = asdict(decision)
    no_manifest_row = asdict(decision) | runmod._decision_log_metadata(claim, run_log)

    set_active_corpus_epoch("E1")
    active_row = asdict(decision) | runmod._decision_log_metadata(claim, run_log)

    assert asdict(decision) == before_decision
    assert no_manifest_row["corpus_epoch_id"] is None
    assert active_row["corpus_epoch_id"] == "E1"
    assert {k: v for k, v in no_manifest_row.items() if k != "corpus_epoch_id"} == {
        k: v for k, v in active_row.items() if k != "corpus_epoch_id"
    }
