from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from penrose.pipeline.run_services.finalization import RunFinalizer, RunFinalizerDeps


@dataclass
class _Principle:
    principle_id: str
    statement: str


def _decision(claim_id, verdict="watch", metrics=None, kill_reason=None):
    return SimpleNamespace(
        claim_id=claim_id,
        verdict=verdict,
        metrics=metrics or {},
        kill_reason=kill_reason,
    )


def _fixture(*, principle=None, fail_at=None, offdomain_result=None):
    events = []
    review_queue = Path("review.jsonl")
    runs_log = Path("runs.jsonl")

    def record(name, result=None):
        def call(*args, **kwargs):
            events.append((name, args, kwargs))
            if fail_at == name:
                raise RuntimeError(name)
            return result
        return call

    deps = RunFinalizerDeps(
        progress=record("progress"),
        propose_principle=record("principle", principle),
        append_operational_jsonl=record("append"),
        now=record("now", "2026-01-02T03:04:05+00:00"),
        write_report=record("report", Path("reports/result.md")),
        write_live=record("live"),
        supersede_decisions=record("supersede", 7),
        finalize_audit_run=record("audit"),
        emit_receipts_safe=record("receipts"),
        record_processed_source=record("processed"),
        archive_normalized_claims_safe=record("archive"),
        finish_offdomain=record("offdomain", offdomain_result),
        review_queue=review_queue,
        runs_log=runs_log,
    )
    return RunFinalizer(deps), events, review_queue, runs_log


def _invoke(finalizer, *, decisions=None, run_log=None, supersede_claim_ids=None):
    claims = [SimpleNamespace(claim_id="a"), SimpleNamespace(claim_id="b")]
    source = SimpleNamespace(title="Source title", text_sha256="source-sha")
    decisions = decisions or [_decision("b"), _decision("extra"), _decision("a")]
    run_log = run_log or {
        "idempotency": {},
        "source_archive": {"archive_id": "archive-1"},
    }
    result = finalizer.finalize(
        claims=claims,
        decisions=decisions,
        run_log=run_log,
        specs_generated=[{"_claim_id": "a"}, {"_claim_id": "b"}],
        source=source,
        source_id="source-id",
        paper_title="Progress title",
        run_id="run-id",
        paper_path=Path("inbox/paper.pdf"),
        provenance={"series": {"provenance": "real"}},
        bundle="bundle",
        audit_log="audit-log",
        audit_path=Path("audit.jsonl"),
        cost_frac=0.001,
        synthetic=True,
        p2_mode="llm",
        use_llm=True,
        supersede_claim_ids=supersede_claim_ids,
    )
    return result, claims, source, decisions, run_log


def test_normal_finalizer_passes_explicit_partial_supersession_scope():
    finalizer, events, _review_queue, _runs_log = _fixture()

    _invoke(finalizer, supersede_claim_ids=frozenset({"a"}))

    supersede = next(event for event in events if event[0] == "supersede")
    assert supersede == (
        "supersede",
        ("source-id", "run-id", frozenset({"a"})),
        {},
    )


def test_duplicate_is_not_principle_evidence_and_never_supersedes_prior_decision():
    finalizer, events, _review_queue, _runs_log = _fixture()
    duplicate = _decision("a", verdict="duplicate")
    duplicate.rationale = "already adjudicated -> watch; use --force to re-run"

    result, _claims, _source, _decisions, _run_log = _invoke(
        finalizer, decisions=[duplicate]
    )

    principle = next(event for event in events if event[0] == "principle")
    supersede = next(event for event in events if event[0] == "supersede")
    assert principle[1] == ([],)
    assert supersede == (
        "supersede", ("source-id", "run-id", frozenset()), {}
    )
    assert result["decisions"] == [{
        "claim_id": "a",
        "verdict": "duplicate",
        "execution_evidence": "modeled",
        "kill_reason": None,
        "inform": duplicate.rationale,
    }]


def test_normal_finalizer_preserves_order_arguments_and_payload_shapes():
    principle = _Principle("p-1", "Repeated failure")
    finalizer, events, review_queue, runs_log = _fixture(principle=principle)

    result, claims, source, decisions, run_log = _invoke(finalizer)

    assert result is run_log
    assert [decision.claim_id for decision in decisions] == ["a", "b", "extra"]
    assert [name for name, _args, _kwargs in events] == [
        "progress", "principle", "now", "append", "report", "live",
        "supersede", "audit", "receipts", "append", "processed", "progress",
    ]
    assert events[0] == ("progress", ("finalize",), {"paper": "Progress title"})
    assert events[3] == (
        "append",
        (
            review_queue,
            {
                "type": "principle",
                "queued_at": "2026-01-02T03:04:05+00:00",
                "principle_id": "p-1",
                "statement": "Repeated failure",
            },
        ),
        {},
    )
    assert events[4] == (
        "report",
        (
            "source-id", source.title, claims, decisions,
            {"series": {"provenance": "real"}}, principle,
        ),
        {},
    )
    assert events[5] == (
        "live",
        (
            source.title, "source-id", decisions,
            {"series": {"provenance": "real"}}, principle, True,
            [{"_claim_id": "a"}, {"_claim_id": "b"}], "llm", True,
        ),
        {"source_archive": {"archive_id": "archive-1"}},
    )
    assert events[6] == ("supersede", ("source-id", "run-id"), {})
    assert events[7] == (
        "audit", ("audit-log", Path("audit.jsonl"), run_log, decisions), {}
    )
    assert events[8] == (
        "receipts",
        (),
        {
            "claims": claims,
            "decisions": decisions,
            "run_log": run_log,
            "specs_generated": [{"_claim_id": "a"}, {"_claim_id": "b"}],
            "source": source,
            "provenance": {"series": {"provenance": "real"}},
            "bundle": "bundle",
            "audit_log": "audit-log",
            "cost_frac": 0.001,
        },
    )
    assert events[9] == ("append", (runs_log, run_log), {})
    assert events[10] == (
        "processed", ("source-id", Path("inbox/paper.pdf"), "source-sha"), {}
    )
    assert events[11] == ("progress", (None,), {})
    assert run_log["principle_proposed"] == {
        "principle_id": "p-1", "statement": "Repeated failure"
    }
    assert run_log["specs_generated"] == 2
    assert run_log["claims_extracted"] == 2
    assert run_log["decisions"] == [
        {"claim_id": "a", "verdict": "watch", "execution_evidence": "modeled", "kill_reason": None},
        {"claim_id": "b", "verdict": "watch", "execution_evidence": "modeled", "kill_reason": None},
        {"claim_id": "extra", "verdict": "watch", "execution_evidence": "modeled", "kill_reason": None},
    ]
    assert run_log["decision_metrics"] == {
        "a": {"resolution": None},
        "b": {"resolution": None},
        "extra": {"resolution": None},
    }
    assert run_log["report"] == "reports/result.md"
    assert run_log["provenance"] == {"series": {"provenance": "real"}}
    assert run_log["idempotency"]["superseded_decisions"] == 7


def test_principle_filter_excludes_only_existing_untrustworthy_classes():
    finalizer, events, _review_queue, _runs_log = _fixture()
    decisions = [
        _decision("eligible"),
        _decision("suspect", metrics={"fidelity_suspect": True}),
        _decision("unverified", metrics={"fidelity_unverified": True}),
        _decision("degraded", metrics={"verifier_degraded": True}),
        _decision("independence-unmet", metrics={"independence_required_unmet": True}),
        _decision("unreplicated-kill", "kill", {"replicated_in_sample": False}),
        _decision("unreplicated-watch", "watch", {"replicated_in_sample": False}),
        _decision("replicated-kill", "kill", {"replicated_in_sample": True}),
    ]

    _invoke(finalizer, decisions=decisions)

    principle_call = next(event for event in events if event[0] == "principle")
    assert [decision.claim_id for decision in principle_call[1][0]] == [
        "eligible", "unreplicated-watch", "replicated-kill"
    ]


@pytest.mark.parametrize(
    ("fail_at", "expected_names"),
    [
        ("report", ["progress", "principle", "report"]),
        ("live", ["progress", "principle", "report", "live"]),
        ("supersede", ["progress", "principle", "report", "live", "supersede"]),
        (
            "append",
            [
                "progress", "principle", "report", "live", "supersede", "audit",
                "receipts", "append",
            ],
        ),
        (
            "processed",
            [
                "progress", "principle", "report", "live", "supersede", "audit",
                "receipts", "append", "processed",
            ],
        ),
    ],
)
def test_hard_failure_stops_without_reordering_or_final_progress(fail_at, expected_names):
    finalizer, events, _review_queue, _runs_log = _fixture(fail_at=fail_at)

    with pytest.raises(RuntimeError, match=fail_at):
        _invoke(finalizer)

    assert [name for name, _args, _kwargs in events] == expected_names


def test_principle_review_append_is_hard_and_precedes_report_metadata():
    finalizer, events, _review_queue, _runs_log = _fixture(
        principle=_Principle("p-1", "Repeated failure"), fail_at="append"
    )
    run_log = {"idempotency": {}}

    with pytest.raises(RuntimeError, match="append"):
        _invoke(finalizer, run_log=run_log)

    assert [name for name, _args, _kwargs in events] == [
        "progress", "principle", "now", "append"
    ]
    assert "specs_generated" not in run_log
    assert "report" not in run_log


def test_idempotent_finalizer_preserves_exact_order_args_and_identity():
    finalizer, events, _review_queue, runs_log = _fixture()
    run_log = {"idempotency": {"skipped": True}}
    claims = [SimpleNamespace(claim_id="operator-claim")]

    result = finalizer.finalize_idempotent(
        source_archive_info={"archive_id": "archive-1"},
        normalized_claims=claims,
        audit_log="audit-log",
        audit_path=Path("audit.jsonl"),
        run_log=run_log,
        source_id="source-id",
        paper_path=Path("paper.pdf"),
        text_sha256="source-sha",
    )

    assert result is run_log
    assert events == [
        ("archive", ({"archive_id": "archive-1"}, claims), {}),
        ("audit", ("audit-log", Path("audit.jsonl"), run_log, []), {}),
        ("append", (runs_log, run_log), {}),
        ("processed", ("source-id", Path("paper.pdf"), "source-sha"), {}),
        ("progress", (None,), {}),
    ]


def test_offdomain_finalizer_preserves_unique_progress_order_and_return_identity():
    out = {"status": "off_domain"}
    finalizer, events, _review_queue, runs_log = _fixture(offdomain_result=out)
    source = SimpleNamespace(title="Source", text_sha256="source-sha")
    run_log = {"relevance": {"relevant": False}}
    relevance = {"relevant": False, "reason": "outside scope"}

    result = finalizer.finalize_offdomain(
        source_archive_info={"archive_id": "archive-2"},
        source=source,
        source_id="source-id",
        relevance=relevance,
        run_log=run_log,
        audit_log="audit-log",
        audit_path=Path("audit.jsonl"),
        paper_path=Path("paper.pdf"),
    )

    assert result is out
    assert events == [
        ("archive", ({"archive_id": "archive-2"}, []), {}),
        ("progress", (None,), {}),
        ("offdomain", (source, "source-id", relevance, run_log), {}),
        ("audit", ("audit-log", Path("audit.jsonl"), run_log, []), {}),
        ("append", (runs_log, run_log), {}),
        ("processed", ("source-id", Path("paper.pdf"), "source-sha"), {}),
    ]
    assert not any(name == "supersede" for name, _args, _kwargs in events)


def test_zero_claim_finalizer_preserves_exact_order_args_and_identity():
    finalizer, events, _review_queue, runs_log = _fixture()
    run_log = {"note": "no claims extracted", "engine_error": True}

    result = finalizer.finalize_zero_claim(
        source_archive_info={"archive_id": "archive-3"},
        audit_log="audit-log",
        audit_path=Path("audit.jsonl"),
        run_log=run_log,
        source_id="source-id",
        paper_path=Path("paper.pdf"),
        text_sha256="source-sha",
    )

    assert result is run_log
    assert events == [
        ("archive", ({"archive_id": "archive-3"}, []), {}),
        ("audit", ("audit-log", Path("audit.jsonl"), run_log, []), {}),
        ("append", (runs_log, run_log), {}),
        ("processed", ("source-id", Path("paper.pdf"), "source-sha"), {}),
        ("progress", (None,), {}),
    ]


@pytest.mark.parametrize(
    ("method", "fail_at", "expected_names"),
    [
        ("idempotent", "archive", ["archive"]),
        ("idempotent", "audit", ["archive", "audit"]),
        ("idempotent", "append", ["archive", "audit", "append"]),
        ("idempotent", "processed", ["archive", "audit", "append", "processed"]),
        ("offdomain", "offdomain", ["archive", "progress", "offdomain"]),
        ("offdomain", "audit", ["archive", "progress", "offdomain", "audit"]),
        ("zero", "archive", ["archive"]),
        ("zero", "append", ["archive", "audit", "append"]),
        ("zero", "processed", ["archive", "audit", "append", "processed"]),
    ],
)
def test_early_finalizer_hard_failures_stop_at_existing_boundary(
    method, fail_at, expected_names
):
    finalizer, events, _review_queue, _runs_log = _fixture(
        fail_at=fail_at, offdomain_result={"status": "off_domain"}
    )
    common = {
        "source_archive_info": {"archive_id": "archive"},
        "audit_log": "audit-log",
        "audit_path": Path("audit.jsonl"),
        "run_log": {},
        "source_id": "source-id",
        "paper_path": Path("paper.pdf"),
    }

    with pytest.raises(RuntimeError, match=fail_at):
        if method == "idempotent":
            finalizer.finalize_idempotent(
                **common, normalized_claims=[], text_sha256="source-sha"
            )
        elif method == "offdomain":
            finalizer.finalize_offdomain(
                **common,
                source=SimpleNamespace(text_sha256="source-sha"),
                relevance={"relevant": False},
            )
        else:
            finalizer.finalize_zero_claim(**common, text_sha256="source-sha")

    assert [name for name, _args, _kwargs in events] == expected_names
