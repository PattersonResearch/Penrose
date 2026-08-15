"""Serial W7 goldens. Parallel scheduling has a separate semantic contract."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from penrose.pipeline import decisions as decisions_module, run_cohorts
from w7_golden_support import capture_call, install_frozen_runtime, reset_golden_root


GOLDEN_HASHES = {
    # Slice 3 only: frozen k=2.0/C_U config plus additive availability/liquidity records; 142 verdicts unchanged.
    "quiet-zero": "84e2a677e1c52bbf669cba341f4ef2241f1343ccf4ea2a9844ae979a69a0ba8e",
    "off-domain": "a8e8123ad1abc365ed6ba70a97c3dfc863d7092f0d8d5e4efcde1a4950b78c4d",
    # Additive-only: verdict artifacts now record execution_evidence; statistical verdicts are unchanged.
    "loud-zero": "091aababa4ac423f95a6ac85a7c6edf4dcc3598afedf219ce5d867e3a661d2b8",
    # em-dash removal in vocabulary reason text (docs cleanup); screening verdict/logic unchanged.
    "p3-kill": "07256b79c5148b460beafff9433c0901509a4b77131e50c2a8d31230750ddf0c",
    "p3-inconsistent": "d0a6ee7205bd3bae99d9a6e5125efecf4b5f098feca4098df5de5b86c5788706",
    # D2 adds the deterministic estimated feasibility row; the screening verdict is unchanged.
    "p4-kill": "3d0409730b6adfb85ff3da1e845a226a056e412425b556ba4d6fff1e6cbde456",
    "p5-duplicate": "bc6a8b3c0577eaa4ec4f2971f9a1ee0468369217340de50cdd9bf8e2a7489532",
    "successful-p7-p8": "e65dbf9f0729a22e717f5d52d689330331b7d6b70bce1a259675e318e3288649",
    # Receipt versions are pinned by install_frozen_runtime, keeping these byte-level
    # schema goldens independent of the installed Penrose release.
    # 2026-08-10: run.py:452 wired ReconstructionDeps.spec_backends to an empty tuple
    # unless PENROSE_MODULE_SPEC_GENERATOR was explicitly set, silently discarding
    # config.py's shipped default 3-backend escalation chain (GLM -> Sonnet -> Fable)
    # and leaving every claim exactly one spec-generation attempt before flooring to
    # needs_review, even for failure classes reconstruction.py explicitly marks as
    # rescuable by a stronger backend. Fixed to use config.MODULE_SPEC_GENERATOR_BACKENDS
    # unconditionally. Every golden below that reaches P6 spec generation embeds
    # backend/attempt metadata in its byte payload, so this re-baselines all of them;
    # captures[0] == captures[1] (in-run determinism) still holds for each.
    "claim-type-matrix": "8b05e71fd18a81d807d296f4f088e3250890d24879a92a099d071f5c5115de83",
    # Additive-only: the no_oos_edge outcome now renders its canonical human sentence
    # instead of the generic unknown-kill-reason fallback.
    "outcome-matrix": "70add2ed04cc2ac12a10259af45b20cc9f401a8cd7efddc77a9605023c789e5c",
    # Slice 6 (confirmation reserve): additive-only. Watch-survivor decision rows now persist the
    # frozen discovery Sharpe (holdout_sharpe/oos_sharpe/full_sharpe from decision.metrics) so the
    # confirmation firewall can read the effect it must power against. Verdicts/values are unchanged;
    # runs remain byte-reproducible (captures[0]==captures[1] holds) — only the persisted field is new.
    "synthetic-fidelity-matrix": "c0f2fb303c23ffd3bbc31106ebb9e96752b0ed26efcc516567d56aca853d342b",
    "exception-p3": "8e6561f388de610f8aaf09f42576b0b2e09e82cc3ec89ac46e3a629dde3eaca6",
    "exception-p6": "c41ddd4315d9004dddc4de7c12e6896d35db5ae04427b78f1fa1c59ddeb95a73",
    "exception-module": "49c90f7ed839210db8c0b42b2422fb272ae7ad62c4f3758b1d67e8b0f1a820f8",
    "exception-p7": "29a39c4d9cc7ebc564593e55d6354d3eecc7d747fcd3e6417ec395d9f2ebe593",
    "exception-p8": "2b9632ce173a0a86ea102532e4606631d1069a72edc3e369cab2831600e48cc1",
    "exception-fidelity-serial": "802ef2c1b272a70f6130414e83c7af9238577d40f8df76517fcc53149dfe2575",
    # Additive-only: the successful parallel sibling carries the same false field.
    "exception-fidelity-parallel": "9b17aaeee4d632c0362d5d244c37435bc236e94d17fd7acc1740459d82efe808",
    "artifact-decisions": "db4bfbe69dfde0ecb310f5e39d25887c92104171deb5258abc9a14f944652c91",
    "artifact-review": "83ac682f7413730401449f5042712101ef676765f3f48e07998097c0878b0bad",
    "artifact-chart": "644282041569bb1f700ea3ddfab78aa10b27bad5f2631312c96e05ba4304cd77",
    "artifact-analysis": "dd2cd0c4418754f80b8cb23dc315b420def6467d89f2831079f7d14a9c839d9e",
    "artifact-report": "01da6b712844a15b3c96f93d77d4715f90884abb8121f9f9952701107b1950a4",
    "artifact-live": "ca26b6d29d99edcf0b87c23e7639231bb4a06d973713d81167bd4dcc8c9aed26",
    "artifact-runs": "23184067b5dfd0e660b5b033862449c43850fc8bfeb908085b5f32bc545e8689",
    "artifact-processed": "fd4ecfafa1a20547a2cdeb987af83df357c0b0e1e912361c27bb60c7efb7072d",
    "idempotent-skip": "d5878ab8523b8da101ef1bd76bc4007c36353b59c0ef98a803852683e98c4fd9",
}


SUPPORTED_CLAIM_TYPES = (
    "descriptive_statistical",
    "event_market_strategy",
    "trading_strategy",
    "structural_proposition",
    "provided_series_statistic",
    "predictive_regression",
    "factor_spanning",
    "relative_sharpe",
    "cross_sectional_sort",
    "event_study",
    "forecast_skill",
    "formulaic_signal",
    "cross_sectional_alpha",
    "relationship_signal",
)

DETERMINISTIC_FLAGS = {
    "event_market_strategy": "deterministic_event_market",
    "provided_series_statistic": "deterministic_provided_series",
    "predictive_regression": "deterministic_regression",
    "factor_spanning": "deterministic_factor_spanning",
    "relative_sharpe": "deterministic_relative_sharpe",
    "cross_sectional_sort": "deterministic_cross_sectional_sort",
    "event_study": "deterministic_event_study",
    "forecast_skill": "deterministic_forecast_skill",
    "formulaic_signal": "deterministic_formulaic_signal",
    "cross_sectional_alpha": "deterministic_cross_sectional_alpha",
}

PENDING_CLAIM_TYPES = {
    "descriptive_statistical",
    "trading_strategy",
    "structural_proposition",
    # relationship_signal has no no-LLM deterministic executor either (the
    # predictor is LLM-generated, adjudicated by the trusted relationship
    # harness) -- with auto-implementation disabled in this golden harness it
    # falls back to the same operator-pending path as the other three.
    "relationship_signal",
}

# The classifier stamps the authoritative type before P6.  This deliberately
# contradictory raw spec proves P6 does not silently replace that authority.
RAW_SPEC_TYPE_OVERRIDE = {"predictive_regression": "formulaic_signal"}


class _Bundle:
    series = {}
    requested_window = None

    def provenance_summary(self):
        return {}

    def any_synthetic(self):
        return False

    def reset_access(self):
        return None

    def accessed_synthetic(self):
        return False


def _claim():
    from penrose.brain import Claim

    return Claim(
        claim_id="claim-c1",
        statement="A declared signal predicts future returns.",
        mechanism="unit",
        scope="unit",
        horizon="daily",
        source_id="claim",
        source_span="A declared signal predicts future returns.",
        claimed_metric_quote="",
        applicable_strategy_class="unit_strategy",
        expected_edge=0.01,
    )


def _repeat_capture(monkeypatch, name, prepare_and_call):
    captures = []
    for _ in range(2):
        root = reset_golden_root(name)
        install_frozen_runtime(monkeypatch, root)
        call = prepare_and_call(root)
        captures.append(capture_call(root, call))
    assert captures[0].payload() == captures[1].payload()
    assert captures[0].sha256() == GOLDEN_HASHES[name]
    return captures[0]


def _prepare_exception_call(
    monkeypatch,
    root: Path,
    failure: str,
    *,
    parallel: bool,
    cleanup_events: list,
    real_cleanup,
):
    """Install one deterministic exception boundary without real external work."""
    from penrose import concepts, explanations
    from penrose.brain import Claim, Decision
    from penrose.pipeline import run as runmod

    claim_ids = (
        ["exception-parallel-fail", "exception-parallel-sibling"]
        if parallel
        else [f"exception-{failure}-claim"]
    )
    claims = [
        Claim(
            claim_id=claim_id,
            statement=f"A declared {claim_id} fixture is falsifiable.",
            mechanism="exception-boundary golden fixture",
            scope="unit",
            horizon="daily",
            source_id=f"exception-{failure}",
            source_span=f"Declared exception boundary: {failure}",
            claimed_metric_quote="",
            applicable_strategy_class=f"exception_{claim_id}",
            expected_edge=0.01,
        )
        for claim_id in claim_ids
    ]

    class ExceptionModule:
        __auto_generated__ = False

        def __init__(self, claim):
            self.__module_id__ = f"module-{claim.claim_id}"
            self.__strategy_class__ = claim.applicable_strategy_class
            self._claim_id = claim.claim_id

        def run(self, bundle, claim, cost_frac):
            if failure == "module":
                raise RuntimeError("fixture module failure")
            return dict(module_result)

    class NoopLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
        "cost_provenance": {"kind": "measured"},
    }
    backtest = {
        "dsr": 0.8,
        "psr": 0.9,
        "oos_sharpe": 0.7,
        "n_trades": 12,
        "n_oos": 4,
        "three_fold": {"stable": True},
        "regime": {"fragile": False},
        "capacity_usd": 1000,
        "edge_t": 2.0,
    }
    paper = root / f"exception-{failure}.md"
    paper.write_text(f"Declared exception fixture for {failure}.", encoding="utf-8")
    monkeypatch.setattr(runmod.config, "FIDELITY_CHECK", True)
    monkeypatch.setattr(runmod.config, "AUTO_IMPLEMENT_MODULES", False)
    monkeypatch.setattr(
        runmod.fidelity_memory,
        "classify_claim_type",
        lambda claim, source=None: "formulaic_signal",
    )

    def classify(claim):
        if failure == "p3":
            raise ValueError("fixture p3 failure")
        return {"killed": False, "reason": None, "note": "pass"}

    monkeypatch.setattr(runmod.extract, "classify_claim", classify)
    monkeypatch.setattr(
        runmod.stages,
        "p4_fee_curve",
        lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
    )
    monkeypatch.setattr(
        runmod.stages,
        "p5_dedup",
        lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
    )

    def generate_spec(claim, source, **kwargs):
        if failure == "p6":
            raise RuntimeError("fixture p6 failure")
        return {
            "_claim_id": claim.claim_id,
            "_path": str(root / "specs" / f"{claim.claim_id}.yaml"),
            "claim_type": "formulaic_signal",
            "module_id": f"module-{claim.claim_id}",
            "strategy_class": claim.applicable_strategy_class,
            "inputs": [],
        }

    monkeypatch.setattr(runmod.spec_gen, "generate_spec", generate_spec)
    for name in (
        "_predictive_regression_binding_review",
        "_factor_spanning_binding_review",
        "_cross_sectional_sort_binding_review",
        "_event_study_binding_review",
        "_forecast_skill_binding_review",
        "_cross_sectional_alpha_binding_review",
        "_formulaic_signal_binding_review",
        "_venue_binding_review",
    ):
        monkeypatch.setattr(runmod, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runmod, "_missing_spec_inputs_from_bundle", lambda *args, **kwargs: []
    )
    verified = {
        "checked": True,
        "verified": True,
        "faithful": True,
        "confidence": 0.99,
        "divergences": [],
        "note": "fixture verified",
        "independent_verifier": True,
        "independence_required_unmet": False,
    }
    monkeypatch.setattr(
        runmod, "_assess_spec_fidelity_safe", lambda claim, spec: dict(verified)
    )

    def assess_fidelity(claim, module_code, spec=None):
        if failure == "fidelity" and (
            not parallel or claim.claim_id == "exception-parallel-fail"
        ):
            raise RuntimeError("fixture fidelity failure")
        return dict(verified)

    monkeypatch.setattr(runmod, "_assess_fidelity_safe", assess_fidelity)
    monkeypatch.setattr(
        runmod.formulaic_signal,
        "build_module",
        lambda spec, claim: ExceptionModule(claim),
    )
    monkeypatch.setattr(
        runmod.fidelity,
        "variable_coverage_check",
        lambda *args, **kwargs: {"needs_review": False},
    )
    monkeypatch.setattr(
        runmod,
        "_family",
        lambda claim, module, source, spec: "exception::formulaic_signal",
    )
    monkeypatch.setattr(
        run_cohorts,
        "_structured_strategy_family",
        lambda claim, source, spec: {
            "components": ["formulaic_signal"],
            "method": "exception-golden",
        },
    )

    def run_backtest(*args, **kwargs):
        if failure == "p7":
            raise RuntimeError("fixture p7 failure")
        return dict(backtest)

    monkeypatch.setattr(runmod.p7_backtest, "run_backtest", run_backtest)

    def p8_verdict(claim, bt, holdout, synthetic, *, module=None, trace=None):
        if failure == "p8":
            raise RuntimeError("fixture p8 failure")
        return Decision(
            decision_id=f"{claim.claim_id}-d1",
            claim_id=claim.claim_id,
            verdict="watch",
            kill_reason=None,
            rationale="fixture watch",
            metrics={
                "fidelity_provenance": "golden",
                "dsr": bt["dsr"],
                "oos_sharpe": bt["oos_sharpe"],
            },
        )

    monkeypatch.setattr(runmod.stages, "p8_verdict", p8_verdict)
    monkeypatch.setattr(runmod, "_maybe_attach_parameter_fragility", lambda *args: False)
    monkeypatch.setattr(runmod, "_HOLDOUT_LOCK", NoopLock())
    monkeypatch.setattr(
        runmod, "_maybe_consult_holdout", lambda claim, bt, mres, dec, syn, **kwargs: (dec, {})
    )
    monkeypatch.setattr(runmod.stages, "corpus_isolation", lambda *args: {})
    monkeypatch.setattr(runmod.charts, "render_backtest_chart", lambda *args, **kwargs: None)
    monkeypatch.setattr(explanations, "visible_inputs", lambda *args, **kwargs: {})
    monkeypatch.setattr(explanations, "analyze", lambda *args, **kwargs: [])
    monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)

    def cleanup(ready):
        cleanup_events.append([item["claim"].claim_id for item in ready])
        return real_cleanup(ready)

    monkeypatch.setattr(runmod, "_cleanup_run_cohorts", cleanup)
    if parallel:
        # Progress JSON is observability-only and otherwise has concurrent last-writer
        # behavior unrelated to the serial-vs-parallel exception contract.
        monkeypatch.setattr(runmod, "_progress", lambda *args, **kwargs: None)
    return lambda: runmod.run_source(
        paper,
        use_llm=True,
        claims_override=claims,
        bundle_override=_Bundle(),
        force=True,
        max_claim_workers=2 if parallel else 1,
    )


@pytest.mark.parametrize(
    ("golden_name", "failure", "expected_stage"),
    [
        ("exception-p3", "p3", "P3 LLM failure"),
        ("exception-p6", "p6", "P3 LLM failure"),
        ("exception-module", "module", "module run"),
        ("exception-p7", "p7", "P7 backtest"),
        ("exception-p8", "p8", "P8 verdict"),
        ("exception-fidelity-serial", "fidelity", None),
    ],
)
def test_golden_serial_exception_boundaries_are_byte_reproducible(
    monkeypatch, golden_name, failure, expected_stage
):
    from penrose.pipeline import run as runmod

    cleanup_events = []
    real_cleanup = runmod._cleanup_run_cohorts

    def prepare(root):
        cleanup_events.clear()
        return _prepare_exception_call(
            monkeypatch,
            root,
            failure,
            parallel=False,
            cleanup_events=cleanup_events,
            real_cleanup=real_cleanup,
        )

    capture = _repeat_capture(monkeypatch, golden_name, prepare)
    claim_id = f"exception-{failure}-claim"
    expected_cleanup = [] if failure in {"p3", "p6"} else [claim_id]
    assert cleanup_events == [expected_cleanup]

    if failure == "fidelity":
        assert capture.returned is None
        assert capture.exception == {
            "type": "RuntimeError",
            "message": "fixture fidelity failure",
        }
        for path in (
            "decisions.jsonl",
            "reports/traces.jsonl",
            "review_queue.jsonl",
            "reports/analysis_index.jsonl",
            "runs.jsonl",
            "processed_papers.json",
        ):
            assert path not in capture.tree
        assert "reports/exception-fidelity.md" not in capture.tree
        return

    assert capture.exception is None
    assert capture.returned["decisions"] == [
        {"claim_id": claim_id, "verdict": "engine_error",
         "execution_evidence": "modeled", "kill_reason": None}
    ]
    decision_rows = [
        json.loads(line)
        for line in capture.tree["decisions.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    trace_rows = [
        json.loads(line)
        for line in capture.tree["reports/traces.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    review_rows = [
        json.loads(line)
        for line in capture.tree["review_queue.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    assert len(decision_rows) == len(trace_rows) == len(review_rows) == 1
    decision = decision_rows[0]
    assert decision["claim_id"] == claim_id
    assert decision["verdict"] == "engine_error"
    assert decision["metrics"]["stage"] == expected_stage
    assert f"fixture {failure} failure" in decision["metrics"]["error"]
    assert trace_rows[0]["verdict"] == "engine_error"
    assert review_rows[0]["type"] == "engine_error"
    assert "reports/analysis_index.jsonl" not in capture.tree
    assert capture.tree["runs.jsonl"]["text"].count("\n") == 1
    assert capture.tree["processed_papers.json"]["kind"] == "text"
    assert f"reports/exception-{failure}.md" in capture.tree


def test_golden_parallel_fidelity_escape_is_isolated_and_byte_reproducible(monkeypatch):
    from penrose.pipeline import run as runmod

    cleanup_events = []
    real_cleanup = runmod._cleanup_run_cohorts

    def prepare(root):
        cleanup_events.clear()
        return _prepare_exception_call(
            monkeypatch,
            root,
            "fidelity",
            parallel=True,
            cleanup_events=cleanup_events,
            real_cleanup=real_cleanup,
        )

    capture = _repeat_capture(
        monkeypatch, "exception-fidelity-parallel", prepare
    )

    assert capture.exception is None
    assert cleanup_events == [
        ["exception-parallel-fail", "exception-parallel-sibling"],
        [],
    ]
    assert capture.returned["decisions"] == [
        {
            "claim_id": "exception-parallel-fail",
            "verdict": "engine_error",
            "execution_evidence": "modeled",
            "kill_reason": None,
        },
        {
            "claim_id": "exception-parallel-sibling",
            "verdict": "watch",
            "execution_evidence": "modeled",
            "kill_reason": None,
            # Slice 6: a watch survivor now persists its frozen discovery Sharpe for the
            # confirmation firewall's power contract (fixture metrics.oos_sharpe=0.7).
            "oos_sharpe": 0.7,
        },
    ]
    decision_rows = [
        json.loads(line)
        for line in capture.tree["decisions.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    trace_rows = [
        json.loads(line)
        for line in capture.tree["reports/traces.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    review_rows = [
        json.loads(line)
        for line in capture.tree["review_queue.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    analysis_rows = [
        json.loads(line)
        for line in capture.tree["reports/analysis_index.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    assert [row["claim_id"] for row in decision_rows] == [
        "exception-parallel-fail",
        "exception-parallel-sibling",
    ]
    assert [row["claim_id"] for row in trace_rows] == [
        "exception-parallel-fail",
        "exception-parallel-sibling",
    ]
    assert len(review_rows) == 2
    assert [row["claim_id"] for row in analysis_rows] == [
        "exception-parallel-sibling"
    ]
    failed = decision_rows[0]
    assert failed["metrics"]["stage"] == "parallel worker (phase2)"
    assert failed["metrics"]["error"] == "RuntimeError: fixture fidelity failure"
    assert trace_rows[0]["exit_stage"] == "parallel worker (phase2)"
    assert trace_rows[1]["exit_stage"] == "P8"
    assert capture.tree["runs.jsonl"]["text"].count("\n") == 1
    assert capture.tree["processed_papers.json"]["kind"] == "text"
    assert "reports/exception-fidelity.md" in capture.tree


def _install_artifact_fixture(
    monkeypatch,
    root: Path,
    scenario: str,
    failure: str | None,
    *,
    real_scientific,
    real_operational,
    real_processed,
):
    """Install one successful claim with one exact artifact boundary injectable."""
    from penrose import concepts, explanations
    from penrose.brain import Claim, Decision
    from penrose.pipeline import run as runmod

    claim = Claim(
        claim_id=f"{scenario}-claim",
        statement="A declared artifact-boundary claim is falsifiable.",
        mechanism="artifact-boundary golden fixture",
        scope="unit",
        horizon="daily",
        source_id=scenario,
        source_span="Declared artifact boundary fixture.",
        claimed_metric_quote="",
        applicable_strategy_class=f"{scenario}_strategy",
        expected_edge=0.01,
    )
    claims = [claim]
    paper = root / f"{scenario}.md"
    paper.write_text(f"Declared artifact fixture for {scenario}.", encoding="utf-8")

    class GoldenModule:
        __module_id__ = f"module-{scenario}"
        __strategy_class__ = f"{scenario}_strategy"
        __auto_generated__ = False

        @staticmethod
        def run(bundle, claim, cost_frac):
            return dict(module_result)

    class NoopLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
        "cost_provenance": {"kind": "measured"},
    }
    backtest = {
        "dsr": 0.8,
        "psr": 0.9,
        "oos_sharpe": 0.7,
        "n_trades": 12,
        "n_oos": 4,
        "three_fold": {"stable": True},
        "regime": {"fragile": False},
        "capacity_usd": 1000,
        "edge_t": 2.0,
    }
    monkeypatch.setattr(runmod.config, "FIDELITY_CHECK", False)
    monkeypatch.setattr(runmod.config, "AUTO_IMPLEMENT_MODULES", False)
    monkeypatch.setattr(
        runmod.fidelity_memory,
        "classify_claim_type",
        lambda claim, source=None: "formulaic_signal",
    )
    monkeypatch.setattr(
        runmod.extract,
        "classify_claim_stub",
        lambda claim: {"killed": False, "reason": None, "note": "pass"},
    )
    monkeypatch.setattr(
        runmod.stages,
        "p4_fee_curve",
        lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
    )
    monkeypatch.setattr(
        runmod.stages,
        "p5_dedup",
        lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
    )

    def generate_spec(claim, source, **kwargs):
        spec_path = root / "specs" / f"{claim.claim_id}.yaml"
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec = {
            "_claim_id": claim.claim_id,
            "_path": str(spec_path),
            "claim_type": "formulaic_signal",
            "module_id": f"module-{scenario}",
            "strategy_class": claim.applicable_strategy_class,
            "inputs": [],
        }
        spec_path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
        return spec

    monkeypatch.setattr(runmod.spec_gen, "generate_spec", generate_spec)
    for name in (
        "_predictive_regression_binding_review",
        "_factor_spanning_binding_review",
        "_cross_sectional_sort_binding_review",
        "_event_study_binding_review",
        "_forecast_skill_binding_review",
        "_cross_sectional_alpha_binding_review",
        "_formulaic_signal_binding_review",
        "_venue_binding_review",
    ):
        monkeypatch.setattr(runmod, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runmod, "_missing_spec_inputs_from_bundle", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        runmod.formulaic_signal, "build_module", lambda spec, claim: GoldenModule()
    )
    monkeypatch.setattr(
        runmod.fidelity,
        "variable_coverage_check",
        lambda *args, **kwargs: {"needs_review": False},
    )
    monkeypatch.setattr(
        runmod, "_family", lambda *args, **kwargs: "artifact::formulaic_signal"
    )
    monkeypatch.setattr(
        run_cohorts,
        "_structured_strategy_family",
        lambda claim, source, spec: {
            "components": ["formulaic_signal"],
            "method": "artifact-golden",
        },
    )
    monkeypatch.setattr(
        runmod.p7_backtest, "run_backtest", lambda *args, **kwargs: dict(backtest)
    )
    monkeypatch.setattr(
        runmod.stages,
        "p8_verdict",
        lambda claim, bt, holdout, synthetic, *, module=None, trace=None: Decision(
            decision_id=f"{claim.claim_id}-d1",
            claim_id=claim.claim_id,
            verdict="watch",
            kill_reason=None,
            rationale="fixture watch",
            metrics={
                "fidelity_provenance": "golden",
                "dsr": bt["dsr"],
                "oos_sharpe": bt["oos_sharpe"],
            },
        ),
    )
    monkeypatch.setattr(runmod, "_maybe_attach_parameter_fragility", lambda *args: False)
    monkeypatch.setattr(runmod, "_HOLDOUT_LOCK", NoopLock())
    monkeypatch.setattr(
        runmod, "_maybe_consult_holdout", lambda claim, bt, mres, dec, syn, **kwargs: (dec, {})
    )
    monkeypatch.setattr(runmod.stages, "corpus_isolation", lambda *args: {})
    monkeypatch.setattr(explanations, "visible_inputs", lambda *args, **kwargs: {})
    monkeypatch.setattr(explanations, "analyze", lambda *args, **kwargs: [])
    monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)

    def scientific(path, row):
        if failure == "decisions" and Path(path) == Path(runmod.config.DECISIONS_LOG):
            raise RuntimeError("fixture decisions failure")
        if failure == "analysis" and Path(path) == Path(runmod.config.ANALYSIS_INDEX):
            raise RuntimeError("fixture analysis failure")
        return real_scientific(path, row)

    def operational(path, row):
        if (
            failure == "review"
            and Path(path) == Path(runmod.config.REVIEW_QUEUE)
            and row.get("type") == "decision"
        ):
            raise RuntimeError("fixture review failure")
        if failure == "runs" and Path(path) == Path(runmod.config.RUNS_LOG):
            raise RuntimeError("fixture runs failure")
        return real_operational(path, row)

    chart_path = root / "reports" / "charts" / f"{claim.claim_id}.svg"

    def render_chart(*args, **kwargs):
        if failure == "chart":
            raise RuntimeError("fixture chart failure")
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        chart_path.write_text("<svg>fixture chart</svg>\n", encoding="utf-8")
        return str(chart_path)

    report_path = root / "reports" / f"{scenario}.md"

    def write_fixture_report(*args, **kwargs):
        if failure == "report":
            raise RuntimeError("fixture report failure")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("fixture final report\n", encoding="utf-8")
        return report_path

    def write_fixture_live(*args, **kwargs):
        if failure == "live":
            raise RuntimeError("fixture live failure")
        runmod.config.LIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
        runmod.config.LIVE_JSON.write_text(
            json.dumps({"fixture_final_live": True, "scenario": scenario}, sort_keys=True),
            encoding="utf-8",
        )

    def record_processed(*args, **kwargs):
        if failure == "processed":
            raise RuntimeError("fixture processed failure")
        return real_processed(*args, **kwargs)

    monkeypatch.setattr(decisions_module, "_append_scientific_jsonl", scientific)
    monkeypatch.setattr(runmod, "_append_operational_jsonl", operational)
    monkeypatch.setattr(runmod.charts, "render_backtest_chart", render_chart)
    monkeypatch.setattr(runmod, "write_report", write_fixture_report)
    monkeypatch.setattr(runmod, "_write_live", write_fixture_live)
    monkeypatch.setattr(runmod, "_record_processed_source", record_processed)

    def invoke(*, force):
        return runmod.run_source(
            paper,
            use_llm=False,
            claims_override=claims,
            bundle_override=_Bundle(),
            force=force,
            max_claim_workers=1,
        )

    return invoke


@pytest.mark.parametrize(
    "failure",
    ["decisions", "review", "chart", "analysis", "report", "live", "runs", "processed"],
)
def test_golden_hard_artifact_boundaries_preserve_durable_prefix(monkeypatch, failure):
    from penrose.pipeline import run as runmod

    real_scientific = decisions_module._append_scientific_jsonl
    real_operational = runmod._append_operational_jsonl
    real_processed = runmod._record_processed_source
    scenario = f"artifact-{failure}"

    def prepare(root):
        invoke = _install_artifact_fixture(
            monkeypatch,
            root,
            scenario,
            failure,
            real_scientific=real_scientific,
            real_operational=real_operational,
            real_processed=real_processed,
        )
        return lambda: invoke(force=True)

    capture = _repeat_capture(monkeypatch, scenario, prepare)

    assert capture.returned is None
    assert capture.exception == {
        "type": "RuntimeError",
        "message": f"fixture {failure} failure",
    }
    decision_exists = "decisions.jsonl" in capture.tree
    trace_exists = "reports/traces.jsonl" in capture.tree
    review_exists = "review_queue.jsonl" in capture.tree
    chart_path = f"reports/charts/{scenario}-claim.svg"
    analysis_exists = "reports/analysis_index.jsonl" in capture.tree
    report_path = f"reports/{scenario}.md"
    live = json.loads(capture.tree["dashboard/live.json"]["text"])
    final_live_exists = live.get("fixture_final_live") is True
    runs_exists = "runs.jsonl" in capture.tree
    processed_exists = "processed_papers.json" in capture.tree

    expected = {
        "decisions": (False, False, False, False, False, False, False, False),
        "review": (True, True, False, False, False, False, False, False),
        "chart": (True, True, True, False, False, False, False, False),
        "analysis": (True, True, True, True, False, False, False, False),
        "report": (True, True, True, True, True, False, False, False),
        "live": (True, True, True, True, True, True, False, False),
        "runs": (True, True, True, True, True, True, False, False),
        "processed": (True, True, True, True, True, True, True, False),
    }[failure]
    assert (
        decision_exists,
        trace_exists,
        review_exists,
        chart_path in capture.tree,
        analysis_exists,
        report_path in capture.tree,
        runs_exists,
        processed_exists,
    ) == expected
    assert final_live_exists is (failure in {"runs", "processed"})

    if decision_exists:
        assert capture.tree["decisions.jsonl"]["text"].count("\n") == 1
    if trace_exists:
        assert capture.tree["reports/traces.jsonl"]["text"].count("\n") == 1
    if review_exists:
        assert capture.tree["review_queue.jsonl"]["text"].count("\n") == 1
    if analysis_exists:
        assert capture.tree["reports/analysis_index.jsonl"]["text"].count("\n") == 1
    if runs_exists:
        assert capture.tree["runs.jsonl"]["text"].count("\n") == 1


def test_golden_idempotent_unchanged_source_is_byte_reproducible(monkeypatch):
    from penrose.pipeline import run as runmod

    real_scientific = decisions_module._append_scientific_jsonl
    real_operational = runmod._append_operational_jsonl
    real_processed = runmod._record_processed_source
    real_archive = runmod._archive_normalized_claims_safe
    real_audit = runmod._finalize_audit_run
    real_progress = runmod._progress
    real_supersede = decisions_module._supersede_decision_rows
    events = []

    def prepare(root):
        events.clear()
        invoke = _install_artifact_fixture(
            monkeypatch,
            root,
            "idempotent-skip",
            None,
            real_scientific=real_scientific,
            real_operational=real_operational,
            real_processed=real_processed,
        )
        suffixes = iter(["0" * 32, "1" * 32])

        class RunUuidNamespace:
            @staticmethod
            def uuid4():
                return type("RunUuid", (), {"hex": next(suffixes)})()

        # Replace run.py's module attribute, not uuid.uuid4 on the shared Python
        # module: other persistence components legitimately mint their own UUIDs.
        monkeypatch.setattr(runmod, "uuid", RunUuidNamespace())
        current_operational = runmod._append_operational_jsonl
        current_processed = runmod._record_processed_source

        def archive(*args, **kwargs):
            events.append("archive")
            return real_archive(*args, **kwargs)

        def audit(*args, **kwargs):
            events.append("audit")
            return real_audit(*args, **kwargs)

        def operational(path, row):
            if Path(path) == Path(runmod.config.RUNS_LOG):
                events.append("runs")
            return current_operational(path, row)

        def processed(*args, **kwargs):
            events.append("processed")
            return current_processed(*args, **kwargs)

        def progress(*args, **kwargs):
            events.append("progress")
            return real_progress(*args, **kwargs)

        def supersede(*args, **kwargs):
            events.append("supersede")
            return real_supersede(*args, **kwargs)

        monkeypatch.setattr(runmod, "_archive_normalized_claims_safe", archive)
        monkeypatch.setattr(runmod, "_finalize_audit_run", audit)
        monkeypatch.setattr(runmod, "_append_operational_jsonl", operational)
        monkeypatch.setattr(runmod, "_record_processed_source", processed)
        monkeypatch.setattr(runmod, "_progress", progress)
        monkeypatch.setattr(decisions_module, "_supersede_decision_rows", supersede)

        def call():
            first = invoke(force=True)
            events.append("SECOND")
            second = invoke(force=False)
            return {"first": first, "second": second}

        return call

    capture = _repeat_capture(monkeypatch, "idempotent-skip", prepare)

    assert capture.exception is None
    first = capture.returned["first"]
    second = capture.returned["second"]
    first_run_id = first["idempotency"]["run_id"]
    second_run_id = second["idempotency"]["run_id"]
    assert first_run_id == f"idempotent-skip-{'0' * 32}"
    assert second_run_id == f"idempotent-skip-{'1' * 32}"
    assert first_run_id != second_run_id
    assert second["note"] == "already processed (unchanged); use --force to re-run"
    assert second["idempotency"]["skipped"] is True
    assert "decisions" not in second
    second_events = events[events.index("SECOND") + 1 :]
    assert second_events[-5:] == ["archive", "audit", "runs", "processed", "progress"]
    assert "supersede" not in second_events
    assert capture.tree["runs.jsonl"]["text"].count("\n") == 2
    run_rows = [
        json.loads(line)
        for line in capture.tree["runs.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    assert [row["idempotency"]["run_id"] for row in run_rows] == [
        first_run_id,
        second_run_id,
    ]
    assert run_rows[1]["idempotency"]["skipped"] is True
    assert run_rows[1]["idempotency"]["superseded_decisions"] == 0
    assert capture.tree["decisions.jsonl"]["text"].count("\n") == 1
    assert capture.tree["review_queue.jsonl"]["text"].count("\n") == 1
    assert capture.tree["reports/analysis_index.jsonl"]["text"].count("\n") == 1
    assert capture.tree["reports/idempotent-skip.md"]["text"] == "fixture final report\n"
    assert capture.tree["processed_papers.json"]["kind"] == "text"
    audit_files = [
        path
        for path in capture.tree
        if path.startswith("reports/audit/") and path.endswith(".jsonl")
    ]
    assert len(audit_files) == 2
    assert audit_files == [
        f"reports/audit/{first_run_id}.jsonl",
        f"reports/audit/{second_run_id}.jsonl",
    ]
    audit_rows_by_run = {
        run_id: [
            json.loads(line)
            for line in capture.tree[f"reports/audit/{run_id}.jsonl"]["text"].splitlines()
            if line.strip()
        ]
        for run_id in (first_run_id, second_run_id)
    }
    for run_id, rows in audit_rows_by_run.items():
        envelopes = [row for row in rows if row.get("event") == "reproduction_envelope"]
        assert len(envelopes) == 1
        assert envelopes[0]["run_id"] == run_id
        assert all(row["run_id"] == run_id for row in rows)
    assert len(audit_rows_by_run[first_run_id]) > len(audit_rows_by_run[second_run_id])


def test_golden_quiet_zero_extraction_is_byte_reproducible(monkeypatch):
    from penrose.pipeline import run as runmod

    def prepare(root: Path):
        paper = root / "paper.md"
        paper.write_text("x", encoding="utf-8")
        return lambda: runmod.run_source(
            paper,
            use_llm=False,
            claims_override=[],
            force=True,
            max_claim_workers=1,
        )

    capture = _repeat_capture(monkeypatch, "quiet-zero", prepare)

    assert capture.exception is None
    assert capture.returned["note"] == "no claims extracted; pipeline ends here"
    assert capture.returned["p2"]["mode"] == "source-adapter"
    assert capture.returned["idempotency"]["run_id"] == f"paper-{'0' * 32}"
    assert not capture.returned.get("engine_error")
    assert "decisions.jsonl" not in capture.tree
    assert capture.tree["runs.jsonl"]["text"].count("\n") == 1
    assert capture.tree["processed_papers.json"]["kind"] == "text"


def test_golden_off_domain_early_return_is_byte_reproducible(monkeypatch):
    from penrose.pipeline import run as runmod

    def prepare(root: Path):
        paper = root / "physics.md"
        paper.write_text("A long note about particle detector calibration." * 4, encoding="utf-8")
        monkeypatch.setattr(
            runmod.relevance,
            "screen",
            lambda *args, **kwargs: {"relevant": False, "reason": "off-domain fixture"},
        )
        return lambda: runmod.run_source(
            paper, use_llm=True, force=True, max_claim_workers=1
        )

    capture = _repeat_capture(monkeypatch, "off-domain", prepare)

    assert capture.exception is None
    assert capture.returned["off_domain"] is True
    assert capture.returned["relevance"] == {
        "relevant": False,
        "reason": "off-domain fixture",
    }
    assert "decisions.jsonl" not in capture.tree
    assert "off-domain, skipping P2+" in capture.stderr
    assert capture.tree["runs.jsonl"]["text"].count("\n") == 1


def test_golden_failed_llm_zero_is_loud_and_byte_reproducible(monkeypatch):
    from penrose.pipeline import run as runmod

    def prepare(root: Path):
        paper = root / "claim.md"
        paper.write_text(
            "This research claim states that a declared funding signal predicts future returns. "
            * 4,
            encoding="utf-8",
        )
        monkeypatch.setattr(
            runmod.relevance, "screen", lambda *args, **kwargs: {"relevant": True}
        )
        monkeypatch.setattr(
            runmod.extract,
            "extract_claims",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("provider down")),
        )
        monkeypatch.setattr(
            runmod.extract,
            "fallback_claims",
            lambda source: ([], {"n_extracted": 0, "error": "no manual fixture"}),
        )
        return lambda: runmod.run_source(
            paper, use_llm=True, force=True, max_claim_workers=1
        )

    capture = _repeat_capture(monkeypatch, "loud-zero", prepare)

    assert capture.exception is None
    assert capture.returned["engine_error"] is True
    assert capture.returned["p2"]["mode"] == "fallback-after-error"
    assert capture.tree["decisions.jsonl"]["text"].count("\n") == 1
    assert '"verdict": "engine_error"' in capture.tree["decisions.jsonl"]["text"]
    assert capture.tree["review_queue.jsonl"]["text"].count("\n") == 1
    assert "P2 LLM call failed (provider down); falling back to manual" in capture.stderr


@pytest.mark.parametrize(
    ("name", "configure", "expected_verdict", "expected_reason"),
    [
        (
            "p3-kill",
            lambda monkeypatch, runmod: monkeypatch.setattr(
                runmod.extract,
                "classify_claim_stub",
                lambda claim: {"killed": True, "reason": "unfalsifiable", "note": "unit"},
            ),
            "rejected_unfalsifiable",
            "unfalsifiable",
        ),
        (
            "p3-inconsistent",
            lambda monkeypatch, runmod: monkeypatch.setattr(
                runmod.extract,
                "classify_claim_stub",
                lambda claim: {
                    "route": "unfalsifiable",
                    "killed": True,
                    "reason": "unfalsifiable",
                    "note": (
                        "The claim is testable and can be confirmed or rejected via a "
                        "historical backtest."
                    ),
                },
            ),
            "needs_review",
            None,
        ),
        (
            "p4-kill",
            lambda monkeypatch, runmod: (
                monkeypatch.setattr(
                    runmod.extract,
                    "classify_claim_stub",
                    lambda claim: {"killed": False, "reason": None, "note": "pass"},
                ),
                monkeypatch.setattr(
                    runmod.stages,
                    "p4_fee_curve",
                    lambda *args, **kwargs: {"killed": True, "reason": "fee_curve", "note": "unit"},
                ),
            ),
            "rejected_infeasible",
            "fee_curve",
        ),
        (
            "p5-duplicate",
            lambda monkeypatch, runmod: (
                monkeypatch.setattr(
                    runmod.extract,
                    "classify_claim_stub",
                    lambda claim: {"killed": False, "reason": None, "note": "pass"},
                ),
                monkeypatch.setattr(
                    runmod.stages,
                    "p4_fee_curve",
                    lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
                ),
                monkeypatch.setattr(
                    runmod.stages,
                    "p5_dedup",
                    lambda *args, **kwargs: {
                        "duplicate": True,
                        "killed": False,
                        "reason": None,
                        "mode": "exact-claim-id",
                        "prior": {
                            "decision_id": "prior-decision-d1",
                            "verdict": "watch",
                            "logged_at": "2026-07-01T00:00:00+00:00",
                        },
                        "note": "unit",
                    },
                ),
            ),
            "duplicate",
            None,
        ),
    ],
)
def test_golden_terminal_screening_routes_are_byte_reproducible(
    monkeypatch, name, configure, expected_verdict, expected_reason
):
    from penrose.pipeline import run as runmod

    def prepare(root: Path):
        paper = root / "claim.md"
        paper.write_text("A declared signal predicts future returns.", encoding="utf-8")
        configure(monkeypatch, runmod)
        return lambda: runmod.run_source(
            paper,
            use_llm=False,
            claims_override=[_claim()],
            bundle_override=_Bundle(),
            force=True,
            max_claim_workers=1,
        )

    capture = _repeat_capture(monkeypatch, name, prepare)

    assert capture.exception is None
    assert capture.returned["decisions"][0]["verdict"] == expected_verdict
    assert capture.returned["decisions"][0]["kill_reason"] == expected_reason
    assert capture.tree["decisions.jsonl"]["text"].count("\n") == 1
    trace = capture.tree["reports/traces.jsonl"]["text"]
    assert trace.index('"P3"') < trace.index('"P8"')


def test_golden_successful_p7_p8_and_completion_artifacts_are_byte_reproducible(monkeypatch):
    from penrose.brain import Decision
    from penrose.pipeline import run as runmod
    from penrose import concepts

    class Module:
        __module_id__ = "golden-module"
        __strategy_class__ = "unit_strategy"

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
        "cost_provenance": {"kind": "measured"},
    }
    backtest = {
        "dsr": 0.8,
        "psr": 0.9,
        "oos_sharpe": 0.7,
        "n_trades": 12,
        "n_oos": 4,
        "three_fold": {"stable": True},
        "regime": {"fragile": False},
        "capacity_usd": 1000,
        "edge_t": 2.0,
    }

    def prepare(root: Path):
        paper = root / "claim.md"
        paper.write_text("A declared signal predicts future returns.", encoding="utf-8")
        monkeypatch.setattr(runmod, "REGISTRY", {"unit_strategy": Module()})
        monkeypatch.setattr(
            runmod.extract,
            "classify_claim_stub",
            lambda claim: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p4_fee_curve",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p5_dedup",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(runmod, "_run_module_once", lambda *args: dict(module_result))
        monkeypatch.setattr(
            runmod.fidelity,
            "variable_coverage_check",
            lambda *args, **kwargs: {"needs_review": False},
        )
        monkeypatch.setattr(runmod, "_family", lambda *args: "unit-family")
        monkeypatch.setattr(
            run_cohorts, "_structured_strategy_family", lambda *args: "unit-family"
        )
        monkeypatch.setattr(
            runmod.p7_backtest, "run_backtest", lambda *args, **kwargs: dict(backtest)
        )
        monkeypatch.setattr(
            runmod.stages,
            "p8_verdict",
            lambda claim, bt, holdout, synthetic, *, module=None, trace=None: Decision(
                decision_id=f"{claim.claim_id}-d1",
                claim_id=claim.claim_id,
                verdict="watch",
                kill_reason=None,
                rationale="golden survivor",
                metrics={"fidelity_provenance": "golden"},
            ),
        )
        monkeypatch.setattr(
            runmod, "_maybe_attach_parameter_fragility", lambda *args: False
        )
        monkeypatch.setattr(
            runmod, "_maybe_consult_holdout", lambda claim, bt, mres, dec, syn, **kwargs: (dec, {})
        )
        monkeypatch.setattr(runmod.stages, "corpus_isolation", lambda *args: {})
        monkeypatch.setattr(
            runmod.charts, "render_backtest_chart", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)
        return lambda: runmod.run_source(
            paper,
            use_llm=False,
            claims_override=[_claim()],
            bundle_override=_Bundle(),
            force=True,
            max_claim_workers=1,
        )

    capture = _repeat_capture(monkeypatch, "successful-p7-p8", prepare)

    assert capture.exception is None
    assert capture.returned["decisions"] == [
        {"claim_id": "claim-c1", "verdict": "watch",
         "execution_evidence": "modeled", "kill_reason": None}
    ]
    assert capture.tree["decisions.jsonl"]["text"].count("\n") == 1
    assert capture.tree["reports/traces.jsonl"]["text"].count("\n") == 1
    assert capture.tree["reports/analysis_index.jsonl"]["text"].count("\n") == 1
    assert capture.tree["reports/claim.md"]["kind"] == "text"
    receipt_files = [
        path for path in capture.tree
        if path.startswith("reports/receipts/") and path.endswith(".json")
    ]
    assert len(receipt_files) == 1
    assert capture.tree["dashboard/live.json"]["kind"] == "text"
    assert capture.tree["runs.jsonl"]["text"].count("\n") == 1
    assert capture.tree["processed_papers.json"]["kind"] == "text"
    audit_path = f"reports/audit/claim-{'0' * 32}.jsonl"
    assert capture.tree[audit_path]["text"].count("\n") > 5


def test_golden_all_supported_claim_types_dispatch_exactly(monkeypatch):
    """Freeze the facade's 12-way P6 dispatch without touching real data or holdout.

    Nine claim types have reviewed deterministic executors.  The three legacy prose
    shapes deliberately remain operator proposals when auto-implementation is disabled;
    treating them as successful deterministic executions here would fabricate support.
    """
    from penrose import concepts, explanations
    from penrose.brain import Claim, Decision
    from penrose.pipeline import fidelity_memory, run as runmod

    # Slice-1 frozen portfolios are accepted only through their structured
    # declaration seam.  Their executor is deliberately dark until the later
    # dispatch/verdict slice, so this legacy active-dispatch golden remains
    # byte-for-byte focused on the existing corpus claim types.
    assert set(SUPPORTED_CLAIM_TYPES) == set(fidelity_memory.CLAIM_TYPES) - {"frozen_portfolio"}
    assert set(DETERMINISTIC_FLAGS) | PENDING_CLAIM_TYPES == set(SUPPORTED_CLAIM_TYPES)

    def make_claims():
        return [
            Claim(
                claim_id=f"claim-type-matrix-{claim_type}",
                statement=f"A declared {claim_type} claim is falsifiable.",
                mechanism="golden dispatch fixture",
                scope="unit",
                horizon="daily",
                source_id="claim-type-matrix",
                source_span=f"Declared claim type: {claim_type}",
                claimed_metric_quote="",
                applicable_strategy_class=f"golden_{claim_type}",
                expected_edge=0.01,
            )
            for claim_type in SUPPORTED_CLAIM_TYPES
        ]

    claim_type_by_id = {
        f"claim-type-matrix-{claim_type}": claim_type
        for claim_type in SUPPORTED_CLAIM_TYPES
    }
    latest_claims = []
    latest_builder_calls = []
    latest_success_records = {}
    real_queue_and_log = decisions_module._queue_and_log

    class GoldenModule:
        __auto_generated__ = False

        def __init__(self, claim_type):
            self.__module_id__ = f"golden-{claim_type}"
            self.__strategy_class__ = f"golden_{claim_type}"

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
        "cost_provenance": {"kind": "measured"},
    }
    backtest = {
        "dsr": 0.8,
        "psr": 0.9,
        "oos_sharpe": 0.7,
        "n_trades": 12,
        "n_oos": 4,
        "three_fold": {"stable": True},
        "regime": {"fragile": False},
        "capacity_usd": 1000,
        "edge_t": 2.0,
    }

    def prepare(root: Path):
        claims = make_claims()
        latest_claims[:] = claims
        latest_builder_calls.clear()
        latest_success_records.clear()
        paper = root / "claim-type-matrix.md"
        paper.write_text("Twelve declared falsifiable claim shapes.", encoding="utf-8")
        monkeypatch.setattr(runmod.config, "AUTO_IMPLEMENT_MODULES", False)
        monkeypatch.setattr(runmod.config, "FIDELITY_CHECK", False)
        monkeypatch.setattr(
            runmod.fidelity_memory,
            "classify_claim_type",
            lambda claim, source=None: claim_type_by_id[claim.claim_id],
        )
        monkeypatch.setattr(
            runmod.extract,
            "classify_claim_stub",
            lambda claim: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p4_fee_curve",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p5_dedup",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )

        def generate_spec(claim, source, **kwargs):
            claim_type = claim_type_by_id[claim.claim_id]
            raw_spec_type = RAW_SPEC_TYPE_OVERRIDE.get(claim_type, claim_type)
            spec_name = (
                claim_type
                if raw_spec_type == claim_type
                else f"{claim_type}-raw-{raw_spec_type}"
            )
            return {
                "_claim_id": claim.claim_id,
                "_path": str(root / "specs" / f"{spec_name}.yaml"),
                "claim_type": raw_spec_type,
                "module_id": f"golden-{raw_spec_type}",
                "strategy_class": f"golden_{raw_spec_type}",
                "inputs": [],
            }

        monkeypatch.setattr(runmod.spec_gen, "generate_spec", generate_spec)
        for name in (
            "_predictive_regression_binding_review",
            "_factor_spanning_binding_review",
            "_relative_sharpe_binding_review",
            "_cross_sectional_sort_binding_review",
            "_event_study_binding_review",
            "_forecast_skill_binding_review",
            "_cross_sectional_alpha_binding_review",
            "_formulaic_signal_binding_review",
            "_venue_binding_review",
        ):
            monkeypatch.setattr(runmod, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(
            runmod, "_missing_spec_inputs_from_bundle", lambda *args, **kwargs: []
        )

        builders = {
            "provided_series_statistic": runmod.provided_series,
            "event_market_strategy": runmod.event_market,
            "predictive_regression": runmod.predictive_regression,
            "factor_spanning": runmod.factor_spanning,
            "relative_sharpe": runmod.relative_sharpe,
            "cross_sectional_sort": runmod.cross_sectional_sort,
            "event_study": runmod.event_study,
            "forecast_skill": runmod.forecast_skill,
            "cross_sectional_alpha": runmod.cross_sectional_alpha,
            "formulaic_signal": runmod.formulaic_signal,
        }
        for claim_type, module_namespace in builders.items():
            def build_golden(spec, claim, claim_type=claim_type):
                latest_builder_calls.append(
                    (claim_type, spec["claim_type"], claim.resolved_claim_type)
                )
                return GoldenModule(claim_type)

            monkeypatch.setattr(
                module_namespace,
                "build_module",
                build_golden,
            )

        monkeypatch.setattr(runmod, "_run_module_once", lambda *args: dict(module_result))
        monkeypatch.setattr(
            runmod.fidelity,
            "variable_coverage_check",
            lambda *args, **kwargs: {"needs_review": False},
        )
        monkeypatch.setattr(
            runmod,
            "_family",
            lambda claim, module, source, spec: (
                f"golden::{claim.resolved_claim_type}"
            ),
        )
        monkeypatch.setattr(
            run_cohorts,
            "_structured_strategy_family",
            lambda claim, source, spec: {
                "components": [claim.resolved_claim_type],
                "method": "golden",
            },
        )
        monkeypatch.setattr(
            runmod.p7_backtest, "run_backtest", lambda *args, **kwargs: dict(backtest)
        )
        monkeypatch.setattr(
            runmod.stages,
            "p8_verdict",
            lambda claim, bt, holdout, synthetic, *, module=None, trace=None: Decision(
                decision_id=f"{claim.claim_id}-d1",
                claim_id=claim.claim_id,
                verdict="watch",
                kill_reason=None,
                rationale="claim-type dispatch survivor",
                metrics={"fidelity_provenance": "golden"},
            ),
        )
        monkeypatch.setattr(runmod, "_maybe_attach_parameter_fragility", lambda *args: False)
        monkeypatch.setattr(
            runmod, "_maybe_consult_holdout", lambda claim, bt, mres, dec, syn, **kwargs: (dec, {})
        )
        monkeypatch.setattr(runmod.stages, "corpus_isolation", lambda *args: {})

        def capture_queue_and_log(claim, decision, run_log, record=None):
            latest_success_records[claim.claim_id] = copy.deepcopy(record)
            return real_queue_and_log(claim, decision, run_log, record)

        monkeypatch.setattr(decisions_module, "_queue_and_log", capture_queue_and_log)
        monkeypatch.setattr(runmod.charts, "render_backtest_chart", lambda *args, **kwargs: None)
        monkeypatch.setattr(explanations, "visible_inputs", lambda *args, **kwargs: {})
        monkeypatch.setattr(explanations, "analyze", lambda *args, **kwargs: [])
        monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)
        return lambda: runmod.run_source(
            paper,
            use_llm=False,
            claims_override=claims,
            bundle_override=_Bundle(),
            force=True,
            max_claim_workers=1,
        )

    capture = _repeat_capture(monkeypatch, "claim-type-matrix", prepare)

    assert capture.exception is None
    decisions = {row["claim_id"]: row for row in capture.returned["decisions"]}
    assert len(decisions) == len(SUPPORTED_CLAIM_TYPES)
    for claim_type in SUPPORTED_CLAIM_TYPES:
        claim_id = f"claim-type-matrix-{claim_type}"
        assert decisions[claim_id]["verdict"] == (
            "pending_module" if claim_type in PENDING_CLAIM_TYPES else "watch"
        )

    decision_rows = [
        json.loads(line)
        for line in capture.tree["decisions.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    trace_rows = [
        json.loads(line)
        for line in capture.tree["reports/traces.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    analysis_rows = [
        json.loads(line)
        for line in capture.tree["reports/analysis_index.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    review_rows = [
        json.loads(line)
        for line in capture.tree["review_queue.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    assert len(decision_rows) == 14
    assert len(trace_rows) == 14
    assert len(analysis_rows) == 10
    assert len(review_rows) == 14
    assert not [
        path
        for path, item in capture.tree.items()
        if path.startswith(".holdout/") and item["kind"] != "directory"
    ]

    traces_by_claim = {row["claim_id"]: row for row in trace_rows}
    analysis_by_claim = {row["claim_id"]: row for row in analysis_rows}
    records_by_claim = {
        row["claim_id"]: row for row in capture.returned["claims"]
    }
    for claim, claim_type in zip(latest_claims, SUPPORTED_CLAIM_TYPES, strict=True):
        assert claim.resolved_claim_type == claim_type
        trace = traces_by_claim[claim.claim_id]
        assert trace["claim_type"] == claim_type
        assert "P6" in trace["stages_reached"]
        if claim_type in PENDING_CLAIM_TYPES:
            p6 = records_by_claim[claim.claim_id]["stages"]["P6"]
            assert p6["auto_implemented"] is False
            assert p6["auto_impl_reason"] == "auto-impl disabled"
            assert p6["note"] == "ModuleSpec generated; auto-impl declined -> pending operator"
        else:
            p6 = latest_success_records[claim.claim_id]["stages"]["P6"]
            expected_flag = DETERMINISTIC_FLAGS[claim_type]
            assert p6[expected_flag] is True
            assert p6["auto_implemented"] is False
            assert p6["validation"] == {"deterministic": claim_type}
            assert "P7" in trace["stages_reached"]
            assert trace["exit_stage"] == "P8"
            analysis = analysis_by_claim[claim.claim_id]
            assert analysis["data_provenance"]["strategy_family_structured"] == {
                "components": [claim_type],
                "method": "golden",
            }

    assert latest_builder_calls == [
        (
            claim_type,
            RAW_SPEC_TYPE_OVERRIDE.get(claim_type, claim_type),
            claim_type,
        )
        for claim_type in SUPPORTED_CLAIM_TYPES
        if claim_type in DETERMINISTIC_FLAGS
    ]
    assert (
        "predictive_regression",
        "formulaic_signal",
        "predictive_regression",
    ) in latest_builder_calls

    module_spec_rows = [row for row in review_rows if row.get("type") == "module_spec"]
    decision_review_rows = [row for row in review_rows if row.get("type") == "decision"]
    assert {row["claim_id"] for row in module_spec_rows} == {
        f"claim-type-matrix-{claim_type}" for claim_type in PENDING_CLAIM_TYPES
    }
    assert len(decision_review_rows) == 10


def test_golden_mixed_outcome_matrix_is_byte_reproducible(monkeypatch):
    """Freeze distinct facade routes without real data, providers, or holdout."""
    from penrose import concepts, explanations
    from penrose.brain import Claim, Decision
    from penrose.pipeline import run as runmod

    outcomes = (
        ("pending", "trading_strategy", "pending_module"),
        ("needs-data", "formulaic_signal", "needs_data"),
        ("needs-review", "predictive_regression", "needs_review"),
        ("cannot-replicate", "factor_spanning", "cannot_replicate"),
        ("engine-error", "event_study", "engine_error"),
        ("insufficient", "forecast_skill", "insufficient_data"),
        ("underpowered", "cross_sectional_sort", "underpowered"),
        ("watch", "formulaic_signal", "watch"),
        ("supported", "event_market_strategy", "research-supported"),
        ("p8-kill", "cross_sectional_alpha", "kill"),
    )
    outcome_by_id = {
        f"outcome-matrix-{name}": (claim_type, verdict)
        for name, claim_type, verdict in outcomes
    }
    latest_claims = []
    latest_events = []

    def make_claims():
        return [
            Claim(
                claim_id=f"outcome-matrix-{name}",
                statement=f"A declared {name} outcome fixture is falsifiable.",
                mechanism="golden outcome fixture",
                scope="unit",
                horizon="daily",
                source_id="outcome-matrix",
                source_span=f"Declared route: {name}",
                claimed_metric_quote="",
                applicable_strategy_class=f"golden_{name}",
                expected_edge=0.01,
            )
            for name, _claim_type, _verdict in outcomes
        ]

    class GoldenModule:
        __auto_generated__ = False

        def __init__(self, claim_type):
            self.__module_id__ = f"outcome-{claim_type}"
            self.__strategy_class__ = f"outcome_{claim_type}"

    class RecordingLock:
        def __enter__(self):
            latest_events.append("lock-enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            latest_events.append("lock-exit")

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
        "cost_provenance": {"kind": "measured"},
    }
    backtest = {
        "dsr": 0.8,
        "psr": 0.9,
        "oos_sharpe": 0.7,
        "n_trades": 12,
        "n_oos": 4,
        "three_fold": {"stable": True},
        "regime": {"fragile": False},
        "capacity_usd": 1000,
        "edge_t": 2.0,
    }

    def prepare(root: Path):
        claims = make_claims()
        latest_claims[:] = claims
        latest_events.clear()
        paper = root / "outcome-matrix.md"
        paper.write_text("Ten declared falsifiable outcome routes.", encoding="utf-8")
        monkeypatch.setattr(runmod.config, "AUTO_IMPLEMENT_MODULES", False)
        monkeypatch.setattr(runmod.config, "FIDELITY_CHECK", True)
        monkeypatch.setattr(
            runmod.fidelity_memory,
            "classify_claim_type",
            lambda claim, source=None: outcome_by_id[claim.claim_id][0],
        )

        def classify(claim):
            if claim.claim_id == "outcome-matrix-engine-error":
                raise ValueError("fixture P3 classification failure")
            return {"killed": False, "reason": None, "note": "pass"}

        monkeypatch.setattr(runmod.extract, "classify_claim", classify)
        monkeypatch.setattr(
            runmod.extract,
            "classify_claim_stub",
            lambda claim: (_ for _ in ()).throw(
                AssertionError("LLM-enabled outcome fixture must use classify_claim")
            ),
        )
        monkeypatch.setattr(
            runmod.stages,
            "p4_fee_curve",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p5_dedup",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )

        def generate_spec(claim, source, **kwargs):
            claim_type = outcome_by_id[claim.claim_id][0]
            return {
                "_claim_id": claim.claim_id,
                "_path": str(root / "specs" / f"{claim.claim_id}.yaml"),
                "claim_type": claim_type,
                "module_id": f"outcome-{claim_type}",
                "strategy_class": f"outcome_{claim_type}",
                "inputs": [],
            }

        monkeypatch.setattr(runmod.spec_gen, "generate_spec", generate_spec)
        review = {
            "kind": "predictive_regression_binding_uncertain",
            "reason": "outcome_fixture_binding_review",
            "detail": {"fixture": True},
            "explanation": {
                "what": "Fixture binding is intentionally unresolved.",
                "why": "The outcome matrix exercises the P6 review route.",
                "action": "Inspect the declared binding before re-running.",
            },
        }
        monkeypatch.setattr(
            runmod,
            "_predictive_regression_binding_review",
            lambda claim, spec: (
                review if claim.claim_id == "outcome-matrix-needs-review" else None
            ),
        )
        for name in (
            "_factor_spanning_binding_review",
            "_cross_sectional_sort_binding_review",
            "_event_study_binding_review",
            "_forecast_skill_binding_review",
            "_cross_sectional_alpha_binding_review",
            "_formulaic_signal_binding_review",
            "_venue_binding_review",
        ):
            monkeypatch.setattr(runmod, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(
            runmod,
            "_missing_spec_inputs_from_bundle",
            lambda spec, bundle: (
                ["fixture_missing_series"]
                if spec.get("_claim_id") == "outcome-matrix-needs-data"
                else []
            ),
        )

        def assess_spec_fidelity(claim, spec):
            if claim.claim_id == "outcome-matrix-cannot-replicate":
                return {
                    "checked": True,
                    "verified": False,
                    "faithful": False,
                    "confidence": 0.99,
                    "divergences": ["fixture pre-fidelity contradiction"],
                    "note": "fixture pre-fidelity contradiction",
                    "independent_verifier": True,
                    "independence_required_unmet": False,
                }
            return {
                "checked": True,
                "verified": True,
                "faithful": True,
                "confidence": 0.99,
                "divergences": [],
                "note": "fixture spec faithful",
                "independent_verifier": True,
                "independence_required_unmet": False,
            }

        monkeypatch.setattr(runmod, "_assess_spec_fidelity_safe", assess_spec_fidelity)
        monkeypatch.setattr(
            runmod,
            "_assess_fidelity_safe",
            lambda *args, **kwargs: {
                "checked": True,
                "verified": True,
                "faithful": True,
                "confidence": 0.99,
                "divergences": [],
                "note": "fixture module faithful",
                "independent_verifier": True,
                "independence_required_unmet": False,
            },
        )

        builders = {
            "event_market_strategy": runmod.event_market,
            "predictive_regression": runmod.predictive_regression,
            "factor_spanning": runmod.factor_spanning,
            "relative_sharpe": runmod.relative_sharpe,
            "cross_sectional_sort": runmod.cross_sectional_sort,
            "event_study": runmod.event_study,
            "forecast_skill": runmod.forecast_skill,
            "cross_sectional_alpha": runmod.cross_sectional_alpha,
            "formulaic_signal": runmod.formulaic_signal,
        }
        for claim_type, module_namespace in builders.items():
            monkeypatch.setattr(
                module_namespace,
                "build_module",
                lambda spec, claim, claim_type=claim_type: GoldenModule(claim_type),
            )

        monkeypatch.setattr(runmod, "_run_module_once", lambda *args: dict(module_result))
        monkeypatch.setattr(
            runmod.fidelity,
            "variable_coverage_check",
            lambda *args, **kwargs: {"needs_review": False},
        )
        monkeypatch.setattr(
            runmod,
            "_family",
            lambda claim, module, source, spec: f"outcome::{claim.resolved_claim_type}",
        )
        monkeypatch.setattr(
            run_cohorts,
            "_structured_strategy_family",
            lambda claim, source, spec: {
                "components": [claim.resolved_claim_type],
                "method": "outcome-golden",
            },
        )
        monkeypatch.setattr(
            runmod.p7_backtest, "run_backtest", lambda *args, **kwargs: dict(backtest)
        )
        p8_verdicts = {
            "outcome-matrix-insufficient": ("insufficient_data", "data_unavailable"),
            "outcome-matrix-underpowered": ("underpowered", "below_detection_floor"),
            "outcome-matrix-watch": ("watch", None),
            "outcome-matrix-supported": ("watch", None),
            "outcome-matrix-p8-kill": ("kill", "no_oos_edge"),
        }

        def p8_verdict(claim, bt, holdout, synthetic, *, module=None, trace=None):
            latest_events.append(f"p8:{claim.claim_id}:{bool(holdout)}")
            verdict, kill_reason = p8_verdicts[claim.claim_id]
            return Decision(
                decision_id=f"{claim.claim_id}-d1",
                claim_id=claim.claim_id,
                verdict=verdict,
                kill_reason=kill_reason,
                rationale=f"fixture P8 {verdict}",
                metrics={"fidelity_provenance": "golden"},
            )

        def consult_holdout(claim, bt, mres, decision, synthetic, **kwargs):
            latest_events.append(f"holdout:{claim.claim_id}")
            if claim.claim_id != "outcome-matrix-supported":
                return decision, {}
            holdout = {"status": "fixture-confirmed", "claim_id": claim.claim_id}
            return (
                Decision(
                    decision_id=f"{claim.claim_id}-d1",
                    claim_id=claim.claim_id,
                    verdict="research-supported",
                    kill_reason=None,
                    rationale="fixture holdout upgraded survivor",
                    metrics={"fidelity_provenance": "golden", "holdout": holdout},
                ),
                holdout,
            )

        monkeypatch.setattr(runmod.stages, "p8_verdict", p8_verdict)
        monkeypatch.setattr(runmod, "_maybe_attach_parameter_fragility", lambda *args: False)
        monkeypatch.setattr(runmod, "_HOLDOUT_LOCK", RecordingLock())
        monkeypatch.setattr(runmod, "_maybe_consult_holdout", consult_holdout)
        monkeypatch.setattr(
            runmod.stages,
            "corpus_isolation",
            lambda claim, reader: latest_events.append(f"corpus:{claim.claim_id}")
            or {},
        )
        monkeypatch.setattr(runmod.charts, "render_backtest_chart", lambda *args, **kwargs: None)
        monkeypatch.setattr(explanations, "visible_inputs", lambda *args, **kwargs: {})
        monkeypatch.setattr(explanations, "analyze", lambda *args, **kwargs: [])
        monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)
        return lambda: runmod.run_source(
            paper,
            use_llm=True,
            claims_override=claims,
            bundle_override=_Bundle(),
            force=True,
            max_claim_workers=1,
        )

    capture = _repeat_capture(monkeypatch, "outcome-matrix", prepare)

    assert capture.exception is None
    returned = {row["claim_id"]: row for row in capture.returned["decisions"]}
    assert {claim_id: row["verdict"] for claim_id, row in returned.items()} == {
        f"outcome-matrix-{name}": verdict
        for name, _claim_type, verdict in outcomes
    }
    decision_rows = [
        json.loads(line)
        for line in capture.tree["decisions.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    trace_rows = [
        json.loads(line)
        for line in capture.tree["reports/traces.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    analysis_rows = [
        json.loads(line)
        for line in capture.tree["reports/analysis_index.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    review_rows = [
        json.loads(line)
        for line in capture.tree["review_queue.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    request_rows = [
        json.loads(line)
        for line in capture.tree["data_requests.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    assert len(decision_rows) == 10
    assert len(trace_rows) == 10
    assert len(analysis_rows) == 5
    assert len(review_rows) == 8
    assert len(request_rows) == 1
    assert request_rows[0]["claim_id"] == "outcome-matrix-needs-data"
    assert request_rows[0]["missing_series"] == ["fixture_missing_series"]
    assert not [
        path
        for path, item in capture.tree.items()
        if path.startswith(".holdout/") and item["kind"] != "directory"
    ]

    traces = {row["claim_id"]: row for row in trace_rows}
    expected_exits = {
        "pending": "P6",
        "needs-data": "P6_data_availability",
        "needs-review": "P6",
        "cannot-replicate": "P6_pre_fidelity",
        "engine-error": "P3",
        "insufficient": "P8",
        "underpowered": "P8",
        "watch": "P8",
        "supported": "P8",
        "p8-kill": "P8",
    }
    # 2026-08-10: spec_backends is now wired to the shipped default escalation chain
    # (see the GOLDEN_HASHES comment above claim-type-matrix), so every claim that
    # reaches P6 spec generation now also passes through P6_spec_generation_attempts
    # and P6_spec_generation before the pre-fidelity/dispatch stages that used to be
    # the first P6-adjacent stage recorded.
    expected_reached = {
        "pending": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6", "P8",
        ],
        "needs-data": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_data_availability", "P8",
        ],
        "needs-review": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6", "P8",
        ],
        "cannot-replicate": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6_pre_fidelity", "P8",
        ],
        "engine-error": ["P1", "P8"],
        "insufficient": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6", "P7_series_access", "P7", "P8"
        ],
        "underpowered": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6", "P7_series_access", "P7", "P8"
        ],
        "watch": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6", "P7_series_access", "P7", "P8"
        ],
        "supported": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6", "P7_series_access", "P7", "P8"
        ],
        "p8-kill": [
            "P1", "P3", "P4", "P5", "P6_spec_generation_attempts", "P6_spec_generation",
            "P6_pre_fidelity_attempts", "P6", "P7_series_access", "P7", "P8"
        ],
    }
    for name, claim_type, verdict in outcomes:
        claim_id = f"outcome-matrix-{name}"
        trace = traces[claim_id]
        assert trace["claim_type"] == ("" if name == "engine-error" else claim_type)
        assert trace["verdict"] == verdict
        assert trace["exit_stage"] == expected_exits[name]
        assert trace["stages_reached"] == expected_reached[name]
        if expected_exits[name] == "P8":
            assert "P7" in trace["stages_reached"]

    p8_claim_ids = [
        f"outcome-matrix-{name}"
        for name in ("insufficient", "underpowered", "watch", "supported", "p8-kill")
    ]
    expected_events = []
    for claim_id in p8_claim_ids:
        expected_events.extend(
            [
                f"p8:{claim_id}:False",
                "lock-enter",
                f"holdout:{claim_id}",
                "lock-exit",
                f"corpus:{claim_id}",
            ]
        )
    assert latest_events == expected_events
    supported = next(
        row for row in decision_rows if row["claim_id"] == "outcome-matrix-supported"
    )
    assert supported["verdict"] == "research-supported"
    assert supported["metrics"]["holdout"] == {
        "status": "fixture-confirmed",
        "claim_id": "outcome-matrix-supported",
    }
    for claim, (name, claim_type, _verdict) in zip(
        latest_claims, outcomes, strict=True
    ):
        assert getattr(claim, "resolved_claim_type", "") == (
            "" if name == "engine-error" else claim_type
        )


def test_golden_synthetic_fidelity_matrix_is_byte_reproducible(monkeypatch):
    """Freeze bundle-access taint and post-P8 fidelity behavior at the facade."""
    from penrose import concepts, explanations
    from penrose.brain import Claim, Decision
    from penrose.pipeline import run as runmod

    cases = (
        ("ordinary-clean", False, "verified", "watch", False),
        ("ordinary-access", False, "verified", "watch", True),
        ("auto-clean", True, "verified", "watch", True),
        ("unverified-cap", False, "unverified", "watch", False),
        ("unfaithful", False, "unfaithful", "cannot_replicate", False),
    )
    case_by_id = {
        f"synthetic-fidelity-{name}": {
            "auto": auto,
            "fidelity": fidelity_case,
            "verdict": verdict,
            "synthetic": synthetic,
        }
        for name, auto, fidelity_case, verdict, synthetic in cases
    }
    latest_claims = []
    latest_order = []
    real_append_rejection = runmod.fidelity_memory.append_rejection
    real_queue_and_log = decisions_module._queue_and_log

    def make_claims():
        return [
            Claim(
                claim_id=f"synthetic-fidelity-{name}",
                statement=f"A declared {name} fidelity fixture is falsifiable.",
                mechanism="synthetic and fidelity golden fixture",
                scope="unit",
                horizon="daily",
                source_id="synthetic-fidelity-matrix",
                source_span=f"Declared case: {name}",
                claimed_metric_quote="",
                applicable_strategy_class=f"synthetic_fidelity_{name}",
                expected_edge=0.01,
            )
            for name, _auto, _fidelity, _verdict, _synthetic in cases
        ]

    class SyntheticBundle:
        requested_window = None
        fallback_substitutions = []

        def __init__(self):
            self.series = {"synthetic_fixture": object()}
            self._accessed = set()

        def provenance_summary(self):
            return {
                "synthetic_fixture": {
                    "provenance": "synthetic",
                    "available": True,
                }
            }

        def any_synthetic(self):
            return True

        def reset_access(self):
            self._accessed.clear()

        def accessed_synthetic(self):
            return "synthetic_fixture" in self._accessed

    class GoldenModule:
        def __init__(self, claim):
            case = case_by_id[claim.claim_id]
            self.__module_id__ = f"module-{claim.claim_id}"
            self.__strategy_class__ = claim.applicable_strategy_class
            self.__auto_generated__ = case["auto"]

    class NoopLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
        "cost_provenance": {"kind": "measured"},
    }
    backtest = {
        "dsr": 0.8,
        "psr": 0.9,
        "oos_sharpe": 0.7,
        "n_trades": 12,
        "n_oos": 4,
        "three_fold": {"stable": True},
        "regime": {"fragile": False},
        "capacity_usd": 1000,
        "edge_t": 2.0,
    }

    verified_fidelity = {
        "checked": True,
        "verified": True,
        "faithful": True,
        "confidence": 0.99,
        "divergences": [],
        "note": "fixture module verified",
        "independent_verifier": True,
        "independence_required_unmet": False,
    }
    unverified_fidelity = {
        "checked": False,
        "verified": False,
        "faithful": True,
        "confidence": 0.5,
        "divergences": [],
        "note": "fixture verifier inconclusive",
        "independent_verifier": False,
        "independence_required_unmet": False,
    }
    unfaithful_fidelity = {
        "checked": True,
        "verified": False,
        "faithful": False,
        "confidence": 0.99,
        "divergences": ["fixture module changes the declared horizon"],
        "note": "fixture module changes the declared horizon",
        "independent_verifier": True,
        "independence_required_unmet": False,
    }

    def prepare(root: Path):
        claims = make_claims()
        latest_claims[:] = claims
        latest_order.clear()
        paper = root / "synthetic-fidelity-matrix.md"
        paper.write_text("Five declared synthetic and fidelity cases.", encoding="utf-8")
        monkeypatch.setattr(runmod.config, "FIDELITY_CHECK", True)
        monkeypatch.setattr(runmod.config, "AUTO_IMPLEMENT_MODULES", False)
        monkeypatch.setattr(
            runmod.fidelity_memory,
            "classify_claim_type",
            lambda claim, source=None: "formulaic_signal",
        )
        monkeypatch.setattr(
            runmod.extract,
            "classify_claim",
            lambda claim: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p4_fee_curve",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.stages,
            "p5_dedup",
            lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
        )
        monkeypatch.setattr(
            runmod.spec_gen,
            "generate_spec",
            lambda claim, source, **kwargs: {
                "_claim_id": claim.claim_id,
                "_path": str(root / "specs" / f"{claim.claim_id}.yaml"),
                "claim_type": "formulaic_signal",
                "module_id": f"module-{claim.claim_id}",
                "strategy_class": claim.applicable_strategy_class,
                "inputs": [],
            },
        )
        for name in (
            "_predictive_regression_binding_review",
            "_factor_spanning_binding_review",
            "_relative_sharpe_binding_review",
            "_cross_sectional_sort_binding_review",
            "_event_study_binding_review",
            "_forecast_skill_binding_review",
            "_cross_sectional_alpha_binding_review",
            "_formulaic_signal_binding_review",
            "_venue_binding_review",
        ):
            monkeypatch.setattr(runmod, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(
            runmod, "_missing_spec_inputs_from_bundle", lambda *args, **kwargs: []
        )
        monkeypatch.setattr(
            runmod,
            "_assess_spec_fidelity_safe",
            lambda claim, spec: dict(verified_fidelity),
        )

        def assess_fidelity(claim, module_code, spec=None):
            fidelity_case = case_by_id[claim.claim_id]["fidelity"]
            return dict(
                verified_fidelity
                if fidelity_case == "verified"
                else unverified_fidelity
                if fidelity_case == "unverified"
                else unfaithful_fidelity
            )

        monkeypatch.setattr(runmod, "_assess_fidelity_safe", assess_fidelity)
        monkeypatch.setattr(
            runmod.formulaic_signal,
            "build_module",
            lambda spec, claim: GoldenModule(claim),
        )

        def run_module(module, bundle, claim, cost_frac, is_auto):
            assert is_auto is case_by_id[claim.claim_id]["auto"]
            if claim.claim_id == "synthetic-fidelity-ordinary-access":
                bundle._accessed.add("synthetic_fixture")
            return dict(module_result)

        monkeypatch.setattr(runmod, "_run_module_once", run_module)
        monkeypatch.setattr(
            runmod.fidelity,
            "variable_coverage_check",
            lambda *args, **kwargs: {"needs_review": False},
        )
        monkeypatch.setattr(
            runmod,
            "_family",
            lambda claim, module, source, spec: "synthetic-fidelity::formulaic_signal",
        )
        monkeypatch.setattr(
            run_cohorts,
            "_structured_strategy_family",
            lambda claim, source, spec: {
                "components": ["formulaic_signal"],
                "method": "synthetic-fidelity-golden",
            },
        )
        monkeypatch.setattr(
            runmod.p7_backtest, "run_backtest", lambda *args, **kwargs: dict(backtest)
        )

        def p8_verdict(claim, bt, holdout, synthetic, *, module=None, trace=None):
            latest_order.append(f"p8:{claim.claim_id}:{synthetic}")
            provisional = (
                "research-supported"
                if claim.claim_id == "synthetic-fidelity-unverified-cap"
                else "watch"
            )
            return Decision(
                decision_id=f"{claim.claim_id}-d1",
                claim_id=claim.claim_id,
                verdict=provisional,
                kill_reason=None,
                rationale=f"fixture provisional {provisional}",
                metrics={
                    "fidelity_provenance": "golden",
                    "synthetic_signal": synthetic,
                    "dsr": bt["dsr"],
                    "oos_sharpe": bt["oos_sharpe"],
                },
            )

        def append_rejection(**kwargs):
            latest_order.append("persist:synthetic-fidelity-unfaithful")
            return real_append_rejection(**kwargs)

        def queue_and_log(claim, decision, run_log, record=None):
            latest_order.append(f"decision:{claim.claim_id}")
            return real_queue_and_log(claim, decision, run_log, record)

        monkeypatch.setattr(runmod.stages, "p8_verdict", p8_verdict)
        monkeypatch.setattr(runmod, "_maybe_attach_parameter_fragility", lambda *args: False)
        monkeypatch.setattr(runmod, "_HOLDOUT_LOCK", NoopLock())
        monkeypatch.setattr(
            runmod, "_maybe_consult_holdout", lambda claim, bt, mres, dec, syn, **kwargs: (dec, {})
        )
        monkeypatch.setattr(runmod.stages, "corpus_isolation", lambda *args: {})
        monkeypatch.setattr(runmod.fidelity_memory, "append_rejection", append_rejection)
        monkeypatch.setattr(decisions_module, "_queue_and_log", queue_and_log)
        monkeypatch.setattr(runmod.charts, "render_backtest_chart", lambda *args, **kwargs: None)
        monkeypatch.setattr(explanations, "visible_inputs", lambda *args, **kwargs: {})
        monkeypatch.setattr(explanations, "analyze", lambda *args, **kwargs: [])
        monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)
        return lambda: runmod.run_source(
            paper,
            use_llm=True,
            claims_override=claims,
            bundle_override=SyntheticBundle(),
            force=True,
            max_claim_workers=1,
        )

    capture = _repeat_capture(monkeypatch, "synthetic-fidelity-matrix", prepare)

    assert capture.exception is None
    returned = {row["claim_id"]: row for row in capture.returned["decisions"]}
    assert {claim_id: row["verdict"] for claim_id, row in returned.items()} == {
        claim_id: case["verdict"] for claim_id, case in case_by_id.items()
    }
    decision_rows = [
        json.loads(line)
        for line in capture.tree["decisions.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    trace_rows = [
        json.loads(line)
        for line in capture.tree["reports/traces.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    analysis_rows = [
        json.loads(line)
        for line in capture.tree["reports/analysis_index.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    review_rows = [
        json.loads(line)
        for line in capture.tree["review_queue.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    rejection_rows = [
        json.loads(line)
        for line in capture.tree["reports/fidelity_rejections.jsonl"]["text"].splitlines()
        if line.strip()
    ]
    assert len(decision_rows) == 5
    assert len(trace_rows) == 5
    assert len(analysis_rows) == 5
    assert len(review_rows) == 5
    assert len(rejection_rows) == 1
    assert rejection_rows[0]["claim_type"] == "formulaic_signal"
    assert rejection_rows[0]["divergences"] == [
        "fixture module changes the declared horizon"
    ]
    assert latest_order.index("persist:synthetic-fidelity-unfaithful") < latest_order.index(
        "decision:synthetic-fidelity-unfaithful"
    )

    decisions = {row["claim_id"]: row for row in decision_rows}
    analyses = {row["claim_id"]: row for row in analysis_rows}
    traces = {row["claim_id"]: row for row in trace_rows}
    for name, _auto, fidelity_case, verdict, synthetic in cases:
        claim_id = f"synthetic-fidelity-{name}"
        decision = decisions[claim_id]
        analysis = analyses[claim_id]
        assert decision["verdict"] == verdict
        assert decision["metrics"]["synthetic_signal"] is synthetic
        assert analysis["synthetic"] is synthetic
        assert analysis["fidelity"] == decision["metrics"]["fidelity"]
        assert decision["metrics"]["independence_required_unmet"] is False
        assert decision["metrics"]["fidelity"]["independence_required_unmet"] is False
        assert analysis["fidelity_provenance"] == decision["metrics"][
            "fidelity_provenance"
        ]
        assert traces[claim_id]["verdict"] == verdict
        assert traces[claim_id]["exit_stage"] == "P8"
        assert "P7" in traces[claim_id]["stages_reached"]
        if fidelity_case == "verified":
            assert decision["metrics"]["independent_verifier"] is True
            assert decision["metrics"]["fidelity_provenance"] == (
                "golden; independent_verifier=true"
            )

    unverified = decisions["synthetic-fidelity-unverified-cap"]
    assert unverified["verdict"] == "watch"
    assert unverified["metrics"]["fidelity_unverified"] is True
    assert unverified["metrics"]["fidelity_provenance"] == "unknown"
    assert "Strongest verdict withheld" in unverified["rationale"]
    unfaithful = decisions["synthetic-fidelity-unfaithful"]
    assert unfaithful["verdict"] == "cannot_replicate"
    assert unfaithful["kill_reason"] == "unfaithful_module"
    assert unfaithful["metrics"]["fidelity_suspect"] is True
    assert unfaithful["metrics"]["original_verdict"] == "watch"
    assert "fixture module changes the declared horizon" in unfaithful["rationale"]

    live = json.loads(capture.tree["dashboard/live.json"]["text"])
    assert live["synthetic_warning"] is True
    assert capture.returned["provenance"] == {
        "synthetic_fixture": {"provenance": "synthetic", "available": True}
    }
    assert not [
        path
        for path, item in capture.tree.items()
        if path.startswith(".holdout/") and item["kind"] != "directory"
    ]
    assert all(claim.resolved_claim_type == "formulaic_signal" for claim in latest_claims)


def test_verdict_holdout_call_order_and_lock_scope_are_characterized(monkeypatch):
    from penrose import concepts
    from penrose.brain import Decision
    from penrose.pipeline import run as runmod

    calls = []

    class Module:
        __module_id__ = "verdict-order-module"
        __strategy_class__ = "unit_strategy"

    class RecordingLock:
        def __enter__(self):
            calls.append("lock-enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append("lock-exit")

    index = pd.date_range("2020-01-01", periods=12, freq="D")
    module_result = {
        "ok": True,
        "net": pd.Series([0.001] * 12, index=index),
        "positions": pd.Series([1.0] * 12, index=index),
        "bars_per_year": 365,
    }

    root = reset_golden_root("verdict-order-contract")
    install_frozen_runtime(monkeypatch, root)
    paper = root / "claim.md"
    paper.write_text("A declared signal predicts future returns.", encoding="utf-8")
    monkeypatch.setattr(runmod, "REGISTRY", {"unit_strategy": Module()})
    monkeypatch.setattr(
        runmod.extract,
        "classify_claim_stub",
        lambda claim: {"killed": False, "reason": None, "note": "pass"},
    )
    monkeypatch.setattr(
        runmod.stages,
        "p4_fee_curve",
        lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
    )
    monkeypatch.setattr(
        runmod.stages,
        "p5_dedup",
        lambda *args, **kwargs: {"killed": False, "reason": None, "note": "pass"},
    )
    monkeypatch.setattr(runmod, "_run_module_once", lambda *args: dict(module_result))
    monkeypatch.setattr(
        runmod.fidelity,
        "variable_coverage_check",
        lambda *args, **kwargs: {"needs_review": False},
    )
    monkeypatch.setattr(runmod, "_family", lambda *args: "unit-family")
    monkeypatch.setattr(run_cohorts, "_structured_strategy_family", lambda *args: {"components": ["unit"], "method": "single"})
    monkeypatch.setattr(runmod.p7_backtest, "run_backtest", lambda *args, **kwargs: {})

    def verdict(claim, bt, holdout, synthetic, *, module=None, trace=None):
        calls.append(("p8", dict(holdout)))
        return Decision(
            decision_id=f"{claim.claim_id}-d1",
            claim_id=claim.claim_id,
            verdict="watch",
            kill_reason=None,
            rationale="order contract",
            metrics={},
        )

    monkeypatch.setattr(runmod.stages, "p8_verdict", verdict)
    monkeypatch.setattr(
        runmod,
        "_maybe_attach_parameter_fragility",
        lambda *args: calls.append("fragility") or True,
    )
    monkeypatch.setattr(runmod, "_HOLDOUT_LOCK", RecordingLock())
    monkeypatch.setattr(
        runmod,
        "_maybe_consult_holdout",
        lambda claim, bt, mres, dec, syn, **kwargs: calls.append("holdout")
        or (dec, {"status": "not_consulted"}),
    )
    monkeypatch.setattr(
        runmod.stages,
        "corpus_isolation",
        lambda *args: calls.append("corpus-isolation") or {},
    )
    monkeypatch.setattr(runmod.charts, "render_backtest_chart", lambda *args: None)
    monkeypatch.setattr(concepts, "extract_and_append", lambda *args, **kwargs: None)

    out = runmod.run_source(
        paper,
        use_llm=False,
        claims_override=[_claim()],
        bundle_override=_Bundle(),
        force=True,
        max_claim_workers=1,
    )

    assert out["decisions"] == [
        {"claim_id": "claim-c1", "verdict": "watch",
         "execution_evidence": "modeled", "kill_reason": None}
    ]
    assert calls == [
        ("p8", {}),
        "fragility",
        ("p8", {}),
        "lock-enter",
        "holdout",
        "lock-exit",
        "corpus-isolation",
    ]
