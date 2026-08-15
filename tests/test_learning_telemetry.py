from __future__ import annotations

import inspect
import json

from penrose import cli, generation_grounding
from penrose.learning_telemetry import (
    build_telemetry_projection,
    create_arm_registration,
    derive_archived_exposure_events,
    derive_exposure_events,
    learning_calibration,
    rebuild_telemetry_projection,
    register_arm_population,
    register_manifest_arm_population,
    validate_arm_registration,
    write_exposure_events,
)
from penrose.generation_archive import create_base_manifest
from penrose.runtime import RuntimeContext


def _manifest(*, principle_ids=("principle-a", "principle-b")) -> dict:
    return {
        "dream_run_id": "run-1",
        "source_type": "synthesized_hypothesis",
        "corpus_evidence_root": "corpus-root",
        "connections_snapshot_id": "snapshot.json",
        "grounding_principle_ids": list(principle_ids),
        "grounding_principle_version_ids": [
            f"{principle_id}-version" for principle_id in principle_ids
        ],
    }


def _row(
    index: int,
    *,
    citations: list[str],
    grounded: list[str],
    admitted: bool = True,
) -> dict:
    return {
        "raw_hypothesis_id": f"run-1-raw-{index:03d}",
        "claim_id": f"run-1-c{index:03d}",
        "raw": {"inspired_by": citations},
        "source_maturities": {principle_id: "established" for principle_id in grounded},
        "admitted": admitted,
    }


def _principles() -> list[dict]:
    return [
        {
            "principle_id": "principle-a",
            "principle_version_id": "principle-a-version",
            "kill_reason": "in_sample_only",
        },
        {
            "principle_id": "principle-b",
            "principle_version_id": "principle-b-version",
            "kill_reason": "costs",
        },
    ]


def test_exposure_funnel_is_derived_and_content_idempotent(tmp_path):
    rows = [
        _row(1, citations=["principle-a"], grounded=["principle-a"]),
        _row(2, citations=["principle-b"], grounded=[]),
    ]
    decisions = [
        {
            "decision_id": "decision-1",
            "claim_id": "run-1-c001",
            "verdict": "kill",
            "kill_reason": "in_sample_only",
        },
        {
            "decision_id": "decision-2",
            "claim_id": "run-1-c002",
            "verdict": "watch",
            "kill_reason": None,
        },
    ]

    first = derive_exposure_events(
        manifest=_manifest(),
        normalized_rows=rows,
        decisions=decisions,
        principle_rows=_principles(),
    )
    repeated = derive_exposure_events(
        manifest=_manifest(),
        normalized_rows=list(reversed(rows)),
        decisions=list(reversed(decisions)),
        principle_rows=list(reversed(_principles())),
    )

    assert repeated == first
    by_candidate_principle = {}
    for event in first:
        key = (event["claim_id"], event["principle_id"])
        by_candidate_principle.setdefault(key, []).append(event["stage"])
    assert sorted(by_candidate_principle[("run-1-c001", "principle-a")]) == [
        "cited",
        "grounded",
        "retrieved",
        "tested",
    ]
    assert by_candidate_principle[("run-1-c001", "principle-b")] == ["retrieved"]
    assert sorted(by_candidate_principle[("run-1-c002", "principle-b")]) == [
        "cited",
        "retrieved",
    ]
    events_dir = tmp_path / "events"
    assert write_exposure_events(first, events_dir=events_dir) == {
        "created": len(first),
        "reused": 0,
    }
    assert write_exposure_events(repeated, events_dir=events_dir) == {
        "created": 0,
        "reused": len(first),
    }


def test_telemetry_projection_counts_and_regenerates(tmp_path):
    context = RuntimeContext.from_root(tmp_path)
    events = derive_exposure_events(
        manifest=_manifest(),
        normalized_rows=[
            _row(1, citations=["principle-a"], grounded=["principle-a"]),
            _row(2, citations=[], grounded=[]),
        ],
        decisions=[
            {
                "decision_id": "decision-1",
                "claim_id": "run-1-c001",
                "verdict": "kill",
                "kill_reason": "in_sample_only",
            }
        ],
        principle_rows=_principles(),
    )
    write_exposure_events(events, events_dir=context.paths.grounding_exposure_events)
    context.paths.connections_json.parent.mkdir(parents=True, exist_ok=True)
    context.paths.connections_json.write_text(
        json.dumps(
            {
                "principles": _principles()
                + [
                    {
                        "principle_id": "principle-never",
                        "principle_version_id": "principle-never-version",
                        "kill_reason": "fragile",
                    }
                ]
            }
        )
    )

    expected = rebuild_telemetry_projection(context=context)
    rows = {row["principle_id"]: row for row in expected["principles"]}
    assert (
        rows["principle-a"]["retrieved"],
        rows["principle-a"]["cited"],
        rows["principle-a"]["grounded"],
        rows["principle-a"]["tested"],
    ) == (2, 1, 1, 1)
    assert rows["principle-b"]["retrieved_but_never_grounded"] is True
    assert rows["principle-never"]["never_retrieved"] is True

    context.paths.grounding_telemetry.write_text('{"tampered_projection":true}\n')
    regenerated = rebuild_telemetry_projection(context=context)
    assert regenerated == expected
    assert json.loads(context.paths.grounding_telemetry.read_text()) == expected


def test_events_backfill_from_existing_archived_artifacts(tmp_path):
    context = RuntimeContext.from_root(tmp_path)
    run_root = context.paths.dream_archives / "archived-run"
    run_root.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "dream_run_id": "archived-run",
        "source_type": "generated_hypothesis",
        "artifact_dir": str(run_root),
        "grounding_principle_ids": ["principle-a"],
        "grounding_principle_version_ids": ["principle-a-version"],
        "corpus_evidence_root": "root",
        "connections_snapshot_id": "snapshot.json",
    }
    create_base_manifest(
        run_root,
        manifest,
        run_id="archived-run",
        source_type="generated_hypothesis",
    )
    (run_root / "candidates.normalized.jsonl").write_text(
        json.dumps(
            {
                "raw_hypothesis_id": "archived-run-raw-001",
                "claim_id": "archived-run-c001",
                "raw": {"inspired_by": ["principle-a"]},
                "grounded_principle_ids": ["principle-a"],
                "admitted": True,
            }
        )
        + "\n"
    )
    (run_root / "evidence.json").write_text(
        json.dumps({"connections": {"principles": [_principles()[0]]}})
    )
    context.paths.decisions_log.write_text(
        json.dumps(
            {
                "decision_id": "archived-decision",
                "claim_id": "archived-run-c001",
                "verdict": "kill",
                "kill_reason": "in_sample_only",
            }
        )
        + "\n"
    )

    first = derive_archived_exposure_events(context=context)
    repeated = derive_archived_exposure_events(context=context)

    assert first == {
        "runs_scanned": 1,
        "runs_skipped": 0,
        "events_derived": 4,
        "created": 4,
        "reused": 0,
    }
    assert repeated == {
        "runs_scanned": 1,
        "runs_skipped": 0,
        "events_derived": 4,
        "created": 0,
        "reused": 4,
    }
    projection = json.loads(context.paths.grounding_telemetry.read_text())
    assert projection["principles"][0]["tested"] == 1


def test_calibration_query_reports_rates_denominators_and_power_floor():
    normalized = []
    decisions = []
    for index in range(1, 7):
        cited = index <= 3
        normalized.append(
            _row(
                index,
                citations=["principle-a"] if cited else [],
                grounded=["principle-a"] if cited else [],
            )
        )
        recurrence = index in {1, 4, 5}
        decisions.append(
            {
                "decision_id": f"decision-{index}",
                "claim_id": f"run-1-c{index:03d}",
                "verdict": "kill" if recurrence else "watch",
                "kill_reason": "in_sample_only" if recurrence else None,
            }
        )
    events = derive_exposure_events(
        manifest=_manifest(principle_ids=("principle-a",)),
        normalized_rows=normalized,
        decisions=decisions,
        principle_rows=_principles(),
    )

    report = learning_calibration(events=events, decisions=decisions, min_group_n=3)
    row = report["principles"][0]
    assert row["status"] == "ok"
    assert row["result"] == "lower_recurrence"
    assert row["comparable_population"]["denominator"] == 6
    assert row["cited"]["denominator"] == 3
    assert row["cited"]["kill_reason_recurrences"] == 1
    assert row["cited"]["kill_reason_recurrence_rate"] == 1 / 3
    assert row["not_cited"]["denominator"] == 3
    assert row["not_cited"]["kill_reason_recurrences"] == 2
    assert row["not_cited"]["kill_reason_recurrence_rate"] == 2 / 3
    assert "not an optimization target" in (
        row["cited"]["survival_safety_diagnostic"]["label"]
    )

    underpowered = learning_calibration(
        events=events,
        decisions=decisions,
        min_group_n=4,
    )["principles"][0]
    assert underpowered["status"] == "insufficient_data"
    assert underpowered["result"] is None
    assert underpowered["cited"]["denominator"] == 3
    assert underpowered["not_cited"]["denominator"] == 3


def test_arm_registration_schema_round_trips_and_freezes_population():
    registered = create_arm_registration(
        experiment_id="paired-1",
        arm_id="grounded-a",
        arm_type="grounded",
        paired_run_id="control-run",
    )
    assert validate_arm_registration(json.loads(json.dumps(registered))) == registered

    populated = register_arm_population(
        registered,
        candidate_ids=["claim-2", "claim-1", "claim-3"],
        denominator=5,
    )
    assert populated["candidate_population"] == ["claim-1", "claim-2", "claim-3"]
    assert populated["candidate_denominator"] == 5
    assert populated["population_sha256"]
    assert validate_arm_registration(json.loads(json.dumps(populated))) == populated

    manifest = register_manifest_arm_population(
        {"calibration_arm": registered},
        [{"claim_id": "claim-2"}, {"claim_id": "claim-1"}],
        denominator=4,
    )
    assert manifest["calibration_arm"]["candidate_population"] == ["claim-1", "claim-2"]
    assert manifest["calibration_arm"]["candidate_denominator"] == 4
    assert manifest["calibration_arm"]["execution_mode"] == "registration_only"
    assert manifest["calibration_arm"]["measurement_status"] == "not_run"


def test_telemetry_has_no_generation_ranking_dependency():
    payload = {
        "principles": [
            {
                "principle_id": "low-use",
                "principle_version_id": "low-use-v1",
                "confidence": 0.9,
                "supporting_kill_count": 3,
            },
            {
                "principle_id": "high-use",
                "principle_version_id": "high-use-v1",
                "confidence": 0.1,
                "supporting_kill_count": 100,
            },
        ]
    }
    telemetry = build_telemetry_projection(
        [],
        principles=[
            {
                "principle_id": "low-use",
                "principle_version_id": "low-use-v1",
            },
            {
                "principle_id": "high-use",
                "principle_version_id": "high-use-v1",
            },
        ],
    )
    assert telemetry["principles"][0]["retrieved"] == 0
    assert generation_grounding.select_principles(payload, limit=1)[0]["principle_id"] == "low-use"
    assert "learning_telemetry" not in inspect.getsource(generation_grounding)


def test_learning_calibration_cli_is_read_only_and_machine_readable(capsys):
    assert cli.main(["learning-calibration", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "empty"
    assert payload["minimum_group_n"] == 100
    assert payload["measurement_status"] == "schema_and_read_only_query_only"
