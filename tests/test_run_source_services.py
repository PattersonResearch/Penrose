from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from penrose.pipeline.run_services import (
    ClaimExtraction,
    ClaimExtractionDeps,
    ClaimScreening,
    ClaimScreeningDeps,
    DeterministicExecutor,
    ReconstructionService,
    SourceSession,
    SourceSessionDeps,
)


def test_source_session_preserves_setup_order_and_state(tmp_path):
    calls: list[tuple] = []
    claim = SimpleNamespace(source_type="old")
    source = SimpleNamespace(
        source_id="paper",
        title="A paper",
        n_pages=2,
        n_chars=41,
        text_sha256="abc",
        injection_flags=["flag"],
    )
    reader = object()
    governor = object()
    audit = object()
    archive = {"archive_dir": "archive/paper"}

    def record(name, result=None):
        def inner(*args, **kwargs):
            calls.append((name, args, kwargs))
            return result
        return inner

    def stamp_epoch(run_log):
        calls.append(("stamp_epoch", (run_log,), {}))
        run_log["corpus_epoch_id"] = "epoch-1"

    def archive_submission(**kwargs):
        calls.append(("archive_submission", (), kwargs))
        kwargs["run_log"]["source_archive"] = archive
        return archive

    def emit_envelope(audit_log, run_log, source_type):
        calls.append(("emit_envelope", (audit_log, run_log, source_type), {}))

    deps = SourceSessionDeps(
        ensure_output_dirs=record("ensure_output_dirs"),
        validate_source_type=record("validate_source_type", "external_source"),
        reader_factory=record("reader_factory", reader),
        resolve_workers=record("resolve_workers", SimpleNamespace(count=3)),
        log_worker_resolution=record("log_worker_resolution"),
        configure_governor=record("configure_governor", governor),
        set_pipeline_status=record("set_pipeline_status"),
        progress=record("progress"),
        sanitize=record("sanitize", source),
        now=record("now", "2026-07-12T00:00:00+00:00"),
        new_run_suffix=record("new_run_suffix", "fixed-id"),
        audit_factory=record("audit_factory", audit),
        stamp_epoch=stamp_epoch,
        archive_submission=archive_submission,
        emit_audit_envelope=emit_envelope,
        audit_root=record("audit_root", tmp_path / "audit"),
    )

    session = SourceSession.start(
        tmp_path / "paper.md",
        source_type="external_source",
        claims_override=[claim],
        force=True,
        max_claim_workers="3",
        principal="cli",
        original_submission={"kind": "claims"},
        deps=deps,
    )

    assert [call[0] for call in calls] == [
        "ensure_output_dirs",
        "validate_source_type",
        "reader_factory",
        "now",
        "resolve_workers",
        "log_worker_resolution",
        "configure_governor",
        "set_pipeline_status",
        "progress",
        "sanitize",
        "new_run_suffix",
        "audit_root",
        "audit_factory",
        "stamp_epoch",
        "archive_submission",
        "emit_envelope",
    ]
    assert claim.source_type == "external_source"
    assert session.run_id == "paper-fixed-id"
    assert session.audit_path == tmp_path / "audit" / "paper-fixed-id.jsonl"
    assert session.claim_workers == 3
    assert session.claim_governor is governor
    assert session.reader is reader
    assert session.source_archive_info == archive
    assert session.run_log == {
        "run_at": "2026-07-12T00:00:00+00:00",
        "paper_path": str(tmp_path / "paper.md"),
        "claims": [],
        "source_type": "external_source",
        "claim_workers": 3,
        "source_id": "paper",
        "source_title": "A paper",
        "p1": {
            "n_pages": 2,
            "n_chars": 41,
            "sha": "abc",
            "injection_flags": ["flag"],
        },
        "idempotency": {
            "source_id": "paper",
            "run_id": "paper-fixed-id",
            "content_sha256": "abc",
            "force": True,
            "superseded_decisions": 0,
        },
        "corpus_epoch_id": "epoch-1",
        "source_archive": archive,
    }


def test_source_session_uses_source_id_when_title_is_empty(tmp_path):
    source = SimpleNamespace(
        source_id="untitled",
        title="",
        n_pages=0,
        n_chars=0,
        text_sha256="sha",
        injection_flags=[],
    )
    deps = SourceSessionDeps(
        ensure_output_dirs=lambda: None,
        validate_source_type=lambda value: value,
        reader_factory=object,
        resolve_workers=lambda value: SimpleNamespace(count=1),
        log_worker_resolution=lambda value: None,
        configure_governor=lambda value: None,
        set_pipeline_status=lambda value: None,
        progress=lambda *args, **kwargs: None,
        sanitize=lambda value: source,
        now=lambda: "now",
        new_run_suffix=lambda: "id",
        audit_factory=lambda *args: object(),
        stamp_epoch=lambda run_log: None,
        archive_submission=lambda **kwargs: None,
        emit_audit_envelope=lambda *args: None,
        audit_root=lambda: tmp_path,
    )

    session = SourceSession.start(
        tmp_path / "paper.md",
        source_type="external_source",
        claims_override=None,
        force=False,
        max_claim_workers=None,
        principal="cli",
        original_submission=None,
        deps=deps,
    )

    assert session.title == "untitled"


def _extraction_deps(calls, *, extracted=None, fallback=None):
    return ClaimExtractionDeps(
        progress=lambda *args, **kwargs: calls.append(("progress", args, kwargs)),
        perf_counter=lambda: 12.5,
        record_duration=lambda *args: calls.append(("duration", args, {})),
        extract_claims=extracted or (lambda *args, **kwargs: ([], {})),
        fallback_claims=fallback or (lambda source: ([], {})),
    )


def test_claim_extraction_override_is_copied_and_skips_extractors():
    calls = []
    claims = [object()]
    result = ClaimExtraction(_extraction_deps(
        calls,
        extracted=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()),
        fallback=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()),
    )).extract(
        source=object(),
        title="Paper",
        source_type="external_source",
        run_log={},
        claims_override=claims,
        use_llm=True,
        known_classes=["known"],
    )

    assert result.claims == claims and result.claims is not claims
    assert result.provenance == {
        "mode": "source-adapter",
        "source_type": "external_source",
        "n_extracted": 1,
        "note": "canonical claims supplied by source adapter; paper-specific P2 skipped",
    }
    assert [call[0] for call in calls] == ["progress", "duration"]


def test_claim_extraction_llm_and_manual_modes():
    calls = []
    seen = []
    llm_result = ClaimExtraction(_extraction_deps(
        calls,
        extracted=lambda source, known_classes: (
            seen.append((source, known_classes)) or ["claim"],
            {"n_extracted": 1},
        ),
    )).extract(
        source="source",
        title="Paper",
        source_type="external_source",
        run_log={},
        claims_override=None,
        use_llm=True,
        known_classes=["known"],
    )
    assert llm_result.provenance == {"n_extracted": 1, "mode": "llm"}
    assert seen == [("source", ["known"])]

    manual_result = ClaimExtraction(_extraction_deps(
        [], fallback=lambda source: (["manual"], {"n_extracted": 1})
    )).extract(
        source="source",
        title="Paper",
        source_type="external_source",
        run_log={},
        claims_override=None,
        use_llm=False,
        known_classes=[],
    )
    assert manual_result.claims == ["manual"]
    assert manual_result.provenance == {"n_extracted": 1, "mode": "manual"}


def test_claim_extraction_llm_failure_preserves_fallback_and_duration(capsys):
    calls = []

    def fail(*args, **kwargs):
        raise RuntimeError("provider down")

    result = ClaimExtraction(_extraction_deps(
        calls,
        extracted=fail,
        fallback=lambda source: (["fallback"], {"error": "manual"}),
    )).extract(
        source="source",
        title="Paper",
        source_type="external_source",
        run_log={"claims": []},
        claims_override=None,
        use_llm=True,
        known_classes=[],
    )

    assert result.claims == ["fallback"]
    assert result.provenance == {
        "error": "manual",
        "mode": "fallback-after-error",
        "extraction_error": "provider down",
    }
    assert [call[0] for call in calls] == ["progress", "duration"]
    assert "P2 LLM call failed (provider down); falling back to manual" in capsys.readouterr().err


def _screening_deps(calls, *, p3=None, p4=None, p5=None, classify_error=None):
    def classify(claim):
        calls.append("P3")
        if classify_error:
            raise classify_error
        return p3 or {"killed": False}

    return ClaimScreeningDeps(
        classify_claim=classify,
        classify_claim_stub=classify,
        p3_engine_error=lambda claim, exc, rec, run_log: (
            calls.append("P3_error") or "engine-error"
        ),
        p3_terminal_outcome=lambda claim, result, synthetic, rec, run_log: (
            calls.append("P3_terminal") or ("p3-terminal" if result.get("killed") else None)
        ),
        claim_kind_routing=lambda claim, **kwargs: None,
        needs_kind_review=lambda claim, routing, rec, run_log: "needs-kind-review",
        authoritative_claim_type=lambda claim, **kwargs: calls.append("claim_type") or "type",
        fee_curve=lambda claim, **kwargs: calls.append("P4") or (p4 or {"killed": False}),
        dedup=lambda claim, reader: calls.append("P5") or (p5 or {"killed": False}),
        duplicate=lambda claim, prior, mode, note, rec, run_log: (
            calls.append(("duplicate", mode)) or f"duplicate:{mode}"
        ),
        reject=lambda claim, verdict, reason, note, synthetic, rec, run_log: (
            calls.append(("reject", verdict, reason)) or f"reject:{verdict}:{reason}"
        ),
    )


def _screen(deps):
    record = {"stages": {}}
    outcome = ClaimScreening(deps).screen(
        claim=SimpleNamespace(expected_edge=0.01),
        source=object(),
        reader=object(),
        use_llm=True,
        synthetic=False,
        record=record,
        run_log={},
    )
    return outcome, record


def test_claim_screening_preserves_p3_p4_p5_order():
    calls = []
    outcome, record = _screen(_screening_deps(calls))
    assert outcome is None
    assert calls == ["P3", "P3_terminal", "claim_type", "P4", "P5"]
    assert list(record["stages"]) == ["P3", "P4", "P5"]


def test_claim_screening_stops_at_each_terminal_boundary():
    calls = []
    outcome, record = _screen(_screening_deps(calls, p3={"killed": True}))
    assert outcome == "p3-terminal"
    assert calls == ["P3", "P3_terminal"]
    assert list(record["stages"]) == ["P3"]

    calls = []
    outcome, record = _screen(_screening_deps(
        calls, p4={"killed": True, "reason": "fee", "note": "n"}
    ))
    assert outcome == "reject:rejected_infeasible:fee"
    assert calls == [
        "P3", "P3_terminal", "claim_type", "P4",
        ("reject", "rejected_infeasible", "fee"),
    ]
    assert list(record["stages"]) == ["P3", "P4"]

    calls = []
    outcome, record = _screen(_screening_deps(
        calls, p5={
            "duplicate": True, "killed": False, "reason": None,
            "mode": "exact-claim-id", "prior": {"decision_id": "prior-d1"},
            "note": "n",
        }
    ))
    assert outcome == "duplicate:exact-claim-id"
    assert calls[-2:] == ["P5", ("duplicate", "exact-claim-id")]
    assert list(record["stages"]) == ["P3", "P4", "P5"]


def test_claim_screening_classification_error_stops_before_stage_write():
    calls = []
    outcome, record = _screen(_screening_deps(
        calls, classify_error=RuntimeError("bad classifier")
    ))
    assert outcome == "engine-error"
    assert calls == ["P3", "P3_error"]
    assert record["stages"] == {}


def test_claim_screening_holds_needs_kind_review_before_p3():
    calls = []
    deps = _screening_deps(calls)
    deps = ClaimScreeningDeps(
        **{
            **deps.__dict__,
            "claim_kind_routing": lambda claim, **kwargs: {
                "reason": "ambiguous coarse kind",
            },
            "needs_kind_review": lambda claim, routing, rec, run_log: (
                calls.append(("needs_kind_review", routing["reason"])) or "held"
            ),
        }
    )
    record = {"stages": {}}
    outcome = ClaimScreening(deps).screen(
        claim=SimpleNamespace(claim_kind="needs_kind_review", expected_edge=0.01),
        source=object(),
        reader=object(),
        use_llm=True,
        synthetic=False,
        record=record,
        run_log={},
    )

    assert outcome == "held"
    assert calls == [("needs_kind_review", "ambiguous coarse kind")]


def test_claim_screening_reconciles_confident_trading_strategy_before_p3():
    calls = []
    deps = _screening_deps(calls)
    deps = ClaimScreeningDeps(
        **{
            **deps.__dict__,
            "claim_kind_routing": lambda claim, **kwargs: {
                "action": "reconcile_confident_trading_strategy",
                "reason": "claim_kind='relationship' conflicts with confident strategy signature claim_type='trading_strategy'",
                "claim_type": "trading_strategy",
                "confidence_signal": "confident_strategy_signature",
            },
        }
    )
    claim = SimpleNamespace(
        claim_kind="relationship",
        resolved_claim_type="",
        expected_edge=0.01,
    )
    record = {"stages": {}}

    outcome = ClaimScreening(deps).screen(
        claim=claim,
        source=object(),
        reader=object(),
        use_llm=True,
        synthetic=False,
        record=record,
        run_log={},
    )

    assert outcome is None
    assert claim.claim_kind == "strategy"
    assert claim.resolved_claim_type == "trading_strategy"
    assert calls == ["P3", "P3_terminal", "claim_type", "P4", "P5"]
    assert record["stages"]["P3_kind_reconciliation"] == {
        "from": {"claim_kind": "relationship", "claim_type": None},
        "to": {"claim_kind": "strategy", "claim_type": "trading_strategy"},
        "confidence_signal": "confident_strategy_signature",
        "reason": "claim_kind='relationship' conflicts with confident strategy signature claim_type='trading_strategy'",
    }


def test_reconstruction_service_builds_declared_deterministic_executor():
    calls = []
    service = ReconstructionService({
        "type_a": DeterministicExecutor(
            lambda spec, claim: calls.append((spec, claim))
            or SimpleNamespace(__module_id__="module-a"),
            "deterministic_a",
        ),
    })
    claim = object()
    spec = {"claim_type": "type_a"}

    module, impl = service.build_deterministic("type_a", spec, claim)

    assert calls == [(spec, claim)]
    assert impl == {
        "ok": True,
        "module": module,
        "module_id": "module-a",
        "validation": {"deterministic": "type_a"},
        "deterministic_a": True,
    }
    assert service.build_deterministic("trading_strategy", spec, claim) is None


def test_run_timing_seams_are_injectable_without_patching_global_time(monkeypatch):
    from penrose.pipeline import run as runmod

    record = {}
    monkeypatch.setattr(runmod, "_perf_counter", lambda: 12.25)
    monkeypatch.setattr(runmod, "_monotonic", lambda: 30.0)

    runmod._record_stage_duration(record, "P2", 12.0)

    assert record["_stage_durations_ms"] == {"P2": 250.0}
    monkeypatch.setattr(runmod.config, "CLAIM_TIME_BUDGET_SECONDS", 1.0)
    assert runmod._claim_budget_exceeded(28.5) is True
    assert runmod._claim_budget_exceeded(29.5) is False
