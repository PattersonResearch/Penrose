import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def _canonical_hash(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _write_synthesis_artifacts(
    run_id,
    *,
    survivors=1,
    whole_search=1,
    verdict=None,
):
    from penrose import config
    from penrose.generation_archive import create_base_manifest

    root = config.SYNTHESIS_ARCHIVES / run_id
    decisions = [
        {
            "claim_id": f"{run_id}-c{i:03d}",
            "verdict": verdict or "watch",
        }
        for i in range(survivors)
    ]
    create_base_manifest(
        root,
        {
            "schema_version": 1,
            "dream_run_id": run_id,
            "synthesis_run_id": run_id,
            "source_type": "synthesized_hypothesis",
            "status": "complete",
            "generation_budget": whole_search,
            "candidates_generated": max(0, whole_search - 1),
            "artifact_dir": str(root),
            "engine_version": "engine-v1",
            "policy_version": "policy-v1",
            "data_vintage": "data-v1",
            "cost_schedule": "cost-v1",
            "pipeline_run": {"decisions": decisions},
        },
        run_id=run_id,
        source_type="synthesized_hypothesis",
    )
    (root / "confirmation_shortlist.json").write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": run_id,
            "engine_version": "engine-v1",
            "candidates": [
                {
                    "claim_id": decision["claim_id"],
                    "shortlisted": True,
                    **({"verdict": verdict} if verdict is not None else {}),
                }
                for decision in decisions
            ],
        }),
        encoding="utf-8",
    )
    (root / "pre_registration.json").write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": run_id,
            "engine_version": "engine-v1",
            "confirmation_policy": {"version": "policy-v1"},
            "candidates": [
                {
                    "claim_id": decision["claim_id"],
                    "declared_family": {
                        "components": ["returns"],
                        "method": "time_series",
                    },
                    "ancestry_inputs": {},
                    "discovery_decision_sha256": _canonical_hash(decision),
                }
                for decision in decisions
            ],
        }),
        encoding="utf-8",
    )


def _install_synthesis(
    monkeypatch,
    *,
    shortlisted=1,
    whole_search=1,
    verdict=None,
    calls=None,
):
    from penrose import config, synthesize

    calls = calls if calls is not None else []

    def fake_synthesis(**kwargs):
        index = len(calls)
        calls.append(dict(kwargs))
        run_id = kwargs["run_id"]
        survivor_count = (
            shortlisted[index] if isinstance(shortlisted, list) else shortlisted
        )
        run_whole_search = (
            whole_search[index] if isinstance(whole_search, list) else whole_search
        )
        _write_synthesis_artifacts(
            run_id,
            survivors=survivor_count,
            whole_search=run_whole_search,
            verdict=verdict,
        )
        return {"status": "complete", "synthesis_run_id": run_id}

    monkeypatch.setattr(synthesize, "run_synthesis", fake_synthesis)
    return calls


def _complete_worker(run_id):
    return {
        "returncode": 0,
        "payload": {
            "status": "complete",
            "candidate_results": [{"claim_id": f"{run_id}-confirm-e1"}],
        },
    }


def test_driver_chains_subprocess_confirmation_by_run_id_then_graduates(
    monkeypatch,
):
    from penrose import candidate_pool, confirmation_loop

    order = []
    synthesis_calls = _install_synthesis(monkeypatch)

    def worker(run_id):
        order.append(("confirm", run_id))
        return _complete_worker(run_id)

    def graduate(run_id):
        order.append(("graduate", run_id))
        return {"status": "complete", "eligible": 1, "enqueued": 1}

    monkeypatch.setattr(confirmation_loop, "_run_confirm_worker", worker)
    monkeypatch.setattr(confirmation_loop, "_project_graduation", graduate)

    result = confirmation_loop.run_confirmation_loop(
        loop_id="happy-loop",
        confirm=True,
        max_confirm_slots=1,
    )

    assert result["status"] == "complete"
    assert synthesis_calls == [{
        "n": 1,
        "generate_only": False,
        "run_id": "happy-loop-i001",
    }]
    assert order == [
        ("confirm", "happy-loop-i001"),
        ("graduate", "happy-loop-i001"),
    ]
    assert candidate_pool.cross_run_search_floor() == 1
    assert candidate_pool.pool_view()["runs"]["happy-loop-i001"]["scorable"] is True
    events = [
        json.loads(line)
        for line in Path(result["manifest"]).read_text(encoding="utf-8").splitlines()
    ]
    assert [
        (event["phase"], event["status"])
        for event in events
        if event["phase"] in {"synthesis", "confirmation", "graduation"}
    ] == [
        ("synthesis", "started"),
        ("synthesis", "complete"),
        ("confirmation", "started"),
        ("confirmation", "complete"),
        ("graduation", "started"),
        ("graduation", "complete"),
    ]


def test_production_confirm_worker_uses_fresh_interpreter_and_only_run_id(
    monkeypatch,
):
    from penrose import confirmation_loop

    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout='{"status":"complete"}', stderr="")

    monkeypatch.setattr(confirmation_loop.subprocess, "run", fake_run)

    result = confirmation_loop._run_confirm_worker("only-this-run")

    assert result["payload"]["status"] == "complete"
    assert seen["command"] == [
        confirmation_loop.sys.executable,
        "-m",
        "penrose.cli",
        "confirm",
        "only-this-run",
    ]
    assert seen["kwargs"] == {
        "capture_output": True,
        "text": True,
        "check": False,
    }


def test_loop_cli_defaults_to_discovery_only_and_confirmation_is_explicit(
    monkeypatch, capsys,
):
    from penrose import cli, confirmation_loop

    calls = []

    def fake_loop(**kwargs):
        calls.append(kwargs)
        return {"status": "complete", "loop_id": "cli-loop"}

    monkeypatch.setattr(confirmation_loop, "run_confirmation_loop", fake_loop)

    assert cli.main(["loop", "--loop-id", "cli-loop"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert calls == [{
        "n": None,
        "iterations": None,
        "max_confirm_slots": 0,
        "confirm": False,
        "loop_id": "cli-loop",
        "resume": False,
    }]

    assert cli.main([
        "loop",
        "--confirm",
        "--max-confirm-slots",
        "1",
        "--loop-id",
        "cli-confirm",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert calls[-1] == {
        "n": None,
        "iterations": None,
        "max_confirm_slots": 1,
        "confirm": True,
        "loop_id": "cli-confirm",
        "resume": False,
    }


def test_default_discovery_runs_every_iteration_and_is_reserve_inert(monkeypatch):
    from penrose import candidate_pool, config, confirmation, confirmation_loop

    synthesis_calls = _install_synthesis(
        monkeypatch,
        shortlisted=[0, 1, 0],
        whole_search=[3, 5, 7],
    )

    def forbidden(name):
        def fail(*_args, **_kwargs):
            pytest.fail(f"discovery-only loop must not call {name}")

        return fail

    monkeypatch.setattr(
        confirmation_loop,
        "reserve_manifest_hash",
        forbidden("reserve_manifest_hash"),
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_confirmation_slots",
        forbidden("_confirmation_slots"),
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        forbidden("_run_confirm_worker"),
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_project_graduation",
        forbidden("_project_graduation"),
    )
    monkeypatch.setattr(
        confirmation,
        "_mint_confirmation_access",
        forbidden("_mint_confirmation_access"),
    )

    result = confirmation_loop.run_confirmation_loop(
        loop_id="discovery-loop",
        iterations=3,
    )

    assert result["status"] == "complete"
    assert result["message"] == "discovery-only loop complete"
    assert result["iterations_completed"] == 3
    assert [call["run_id"] for call in synthesis_calls] == [
        "discovery-loop-i001",
        "discovery-loop-i002",
        "discovery-loop-i003",
    ]
    view = candidate_pool.pool_view()
    assert view["cross_run_search_floor"] == 3 + 5 + 7
    assert view["registration_count"] == 3
    assert view["admission_count"] == 1
    assert [
        run_id
        for run_id, run in view["runs"].items()
        if run["scorable"]
    ] == ["discovery-loop-i002"]
    assert all(
        (
            config.SYNTHESIS_ARCHIVES
            / run_id
            / "confirmation_shortlist.json"
        ).is_file()
        for run_id in result["run_ids"]
    )
    events = [
        json.loads(line)
        for line in Path(result["manifest"]).read_text(encoding="utf-8").splitlines()
    ]
    skipped = [
        event
        for event in events
        if event["phase"] == "confirmation"
        and event["status"] == "skipped_by_policy"
    ]
    assert [event["iteration"] for event in skipped] == [1, 2, 3]
    assert all(
        event["detail"]["message"]
        == "confirmation skipped by policy (discovery-only)"
        for event in skipped
    )
    assert not (config.SYNTHESIS_ARCHIVES / "confirmation_attempts").exists()
    assert not config.HOLDOUT_DIR.exists()


def test_default_watch_survivor_is_not_confirmed(monkeypatch):
    from penrose import confirmation_loop

    _install_synthesis(monkeypatch, verdict="watch")
    confirmations = []
    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        lambda run_id: confirmations.append(run_id) or _complete_worker(run_id),
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_project_graduation",
        lambda _run_id: pytest.fail("discovery-only loop must not graduate"),
    )

    result = confirmation_loop.run_confirmation_loop(loop_id="watch-loop")

    assert result["status"] == "complete"
    assert confirmations == []


def test_zero_slots_keeps_explicit_confirm_request_discovery_only(monkeypatch):
    from penrose import confirmation_loop

    synthesis_calls = _install_synthesis(monkeypatch)
    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        lambda _run_id: pytest.fail("zero slots must disable confirmation"),
    )

    result = confirmation_loop.run_confirmation_loop(
        loop_id="zero-slot-loop",
        confirm=True,
        max_confirm_slots=0,
    )

    assert result["status"] == "complete"
    assert len(synthesis_calls) == 1


def test_discovery_only_no_survivors_completes_cleanly(monkeypatch):
    from penrose import confirmation_loop

    synthesis_calls = _install_synthesis(monkeypatch, shortlisted=0)
    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        lambda _run_id: pytest.fail("no-survivor discovery must not confirm"),
    )

    result = confirmation_loop.run_confirmation_loop(
        loop_id="no-survivor-loop",
        iterations=2,
    )

    assert result["status"] == "complete"
    assert result["iterations_completed"] == 2
    assert len(synthesis_calls) == 2
    assert "terminal" not in result


def test_explicit_one_slot_stops_after_one_confirmation(monkeypatch):
    from penrose import confirmation_loop

    synthesis_calls = _install_synthesis(monkeypatch)
    confirmations = []
    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        lambda run_id: confirmations.append(run_id) or _complete_worker(run_id),
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_project_graduation",
        lambda _run_id: {"status": "complete"},
    )

    result = confirmation_loop.run_confirmation_loop(
        loop_id="stingy-loop",
        iterations=2,
        confirm=True,
        max_confirm_slots=1,
    )

    assert result["status"] == "max_confirm_slots_reached"
    assert confirmations == ["stingy-loop-i001"]
    assert [call["run_id"] for call in synthesis_calls] == ["stingy-loop-i001"]


def test_reserve_epoch_exhausted_halts_cleanly_and_verbatim(monkeypatch):
    from penrose import confirmation_loop

    _install_synthesis(monkeypatch)
    refusal = {
        "status": "reserve_epoch_exhausted",
        "reason": "reserve_epoch_exhausted: epoch e1 has no open slots",
        "epoch_id": "e1",
    }
    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        lambda _run_id: {"returncode": 2, "payload": refusal},
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_project_graduation",
        lambda _run_id: pytest.fail("graduation must not run after exhaustion"),
    )

    result = confirmation_loop.run_confirmation_loop(
        loop_id="exhausted-loop",
        confirm=True,
        max_confirm_slots=1,
    )

    assert result["status"] == "reserve_epoch_exhausted"
    assert result["message"] == refusal["reason"]
    assert result["terminal"] == refusal


def test_resume_reenters_same_run_id_without_generating_fresh(monkeypatch):
    from penrose import confirmation_loop

    synthesis_calls = _install_synthesis(monkeypatch)
    worker_calls = []

    def interrupted_worker(run_id):
        worker_calls.append(run_id)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        confirmation_loop, "_run_confirm_worker", interrupted_worker
    )
    monkeypatch.setattr(
        confirmation_loop,
        "_project_graduation",
        lambda _run_id: {"status": "complete"},
    )

    with pytest.raises(KeyboardInterrupt):
        confirmation_loop.run_confirmation_loop(
            loop_id="resume-loop",
            confirm=True,
            max_confirm_slots=1,
        )

    monkeypatch.setattr(
        confirmation_loop,
        "_run_confirm_worker",
        lambda run_id: worker_calls.append(run_id) or _complete_worker(run_id),
    )
    result = confirmation_loop.run_confirmation_loop(
        loop_id="resume-loop",
        confirm=True,
        max_confirm_slots=1,
    )

    assert result["status"] == "complete"
    assert [call["run_id"] for call in synthesis_calls] == ["resume-loop-i001"]
    assert worker_calls == ["resume-loop-i001", "resume-loop-i001"]
    assert result["run_ids"] == ["resume-loop-i001"]


def test_confirmation_is_quarantined_and_p9_remains_propose_only(monkeypatch):
    from penrose import brain, confirmation_loop, synthesize

    synthesis_inputs = []
    confirmation_outputs = []
    from penrose import config

    def fake_synthesis(**kwargs):
        assert "confirmation" not in kwargs
        assert "candidate_results" not in kwargs
        assert "poison" not in kwargs
        synthesis_inputs.append(dict(kwargs))
        run_id = kwargs["run_id"]
        _write_synthesis_artifacts(run_id)
        return {"status": "complete", "synthesis_run_id": run_id}

    def worker(run_id):
        payload = {
            "status": "complete",
            "poison": f"must-never-feed-generation:{run_id}",
            "candidate_results": [{"claim_id": run_id + "-confirm-e1"}],
        }
        confirmation_outputs.append(payload)
        return {"returncode": 0, "payload": payload}

    monkeypatch.setattr(synthesize, "run_synthesis", fake_synthesis)
    monkeypatch.setattr(confirmation_loop, "_run_confirm_worker", worker)
    monkeypatch.setattr(
        confirmation_loop,
        "_project_graduation",
        lambda _run_id: {"status": "complete", "enqueued": 1},
    )
    monkeypatch.setattr(
        brain,
        "PromotionClient",
        lambda *_args, **_kwargs: pytest.fail("driver must never construct PromotionClient"),
    )

    result = confirmation_loop.run_confirmation_loop(
        loop_id="quarantine-loop",
        iterations=2,
        max_confirm_slots=2,
        confirm=True,
    )

    assert result["status"] == "complete"
    assert len(synthesis_inputs) == len(confirmation_outputs) == 2
    assert all(
        set(call) == {"n", "generate_only", "run_id"}
        for call in synthesis_inputs
    )
