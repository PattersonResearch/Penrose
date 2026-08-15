from __future__ import annotations

import json

from penrose import cli, corpus


def _card(claim_id: str, family: str, **overrides) -> dict:
    card = {
        "claim_id": claim_id,
        "family": family,
        "analysis_backed": True,
        "verdict": "kill",
        "synthetic": False,
        "fidelity": {"faithful": True},
    }
    card.update(overrides)
    return card


def test_near_triad_priorities_rank_exclude_and_deprioritize_measured_costs():
    cards = [
        _card("clear-2", "clear"),
        _card("clear-1", "clear"),
        _card("measured-2", "measured"),
        _card("measured-1", "measured"),
        _card("single-1", "single"),
        _card("complete-1", "complete"),
        _card("complete-2", "complete"),
        _card("complete-3", "complete"),
        _card("synthetic-1", "synthetic-only", synthetic=True),
        _card("unbacked-1", "unbacked-only", analysis_backed=False),
    ]

    priorities = corpus.near_triad_families(
        cards,
        constraint_entries=[{
            "family": "measured",
            "direction": "positive",
            "basis": "measured",
        }],
    )

    assert [row["family"] for row in priorities] == ["clear", "measured", "single"]
    assert [row["support_count"] for row in priorities] == [2, 2, 1]
    assert priorities[0]["needed"] == 1
    assert priorities[0]["example_claim_ids"] == ["clear-1", "clear-2"]
    assert priorities[1]["measured_cost_infeasible"] is True
    assert priorities[1]["deprioritized"] is True
    assert priorities[0]["deprioritized"] is False
    assert {row["direction"] for row in priorities} == {"negative"}


def test_near_triad_support_deduplicates_distinct_claim_ids():
    priorities = corpus.near_triad_families(
        [_card("same", "carry"), _card("same", "carry")],
        constraint_entries=[],
    )

    assert priorities[0]["support_count"] == 1
    assert priorities[0]["needed"] == 2
    assert priorities[0]["example_claim_ids"] == ["same"]


def test_sourcing_priorities_cli_prints_advisory_list(monkeypatch, capsys):
    expected = [{"family": "carry", "support_count": 2}]
    monkeypatch.setattr(corpus, "near_triad_families", lambda: expected)

    assert cli.main(["sourcing-priorities"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
