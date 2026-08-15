from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from penrose.brain import Claim


def _claim() -> Claim:
    statement = "A declared novel signal predicts next-day returns."
    return Claim(
        claim_id="implementer-c1",
        statement=statement,
        mechanism="declared novel signal",
        scope="unit",
        horizon="1d",
        source_id="implementer",
        source_span=statement,
        claimed_metric_quote="positive DSR",
        applicable_strategy_class="generalizable_implementer_unit",
    )


def _spec() -> dict:
    return {
        "module_id": "generalizable-unit",
        "strategy_class": "generalizable_implementer_unit",
        "claim_type": "trading_strategy",
        "claim_translation": "Test the declared novel signal.",
        "inputs": [],
        "signal_logic": "Use the declared signal without look-ahead.",
        "kill_criterion": "fails the declared robustness criterion",
    }


_VALID_CODE = """
__strategy_class__ = 'generalizable_implementer_unit'

def run(bundle, claim, cost_frac):
    return {'ok': False, 'reason': 'data_unavailable: unit fixture'}
"""


def _config_from_clean_subprocess(**updates) -> dict:
    env = dict(os.environ)
    for name in (
        "PENROSE_MODULE_IMPLEMENTER",
        "PENROSE_MODULE_IMPLEMENTER_PROVIDER",
        "PENROSE_MODULE_IMPLEMENTER_MODEL",
        "PENROSE_MODULE_IMPLEMENTER_REASONING_EFFORT",
        "PENROSE_MODULE_SPEC_GENERATOR",
    ):
        env.pop(name, None)
    env.update(updates)
    script = """
import json
from penrose import config
print(json.dumps({
    'backends': config.MODULE_IMPLEMENTER_BACKENDS,
    'provider': config.MODULE_IMPLEMENTER_PROVIDER,
    'model': config.MODULE_IMPLEMENTER_MODEL,
    'effort': config.MODULE_IMPLEMENTER_REASONING_EFFORT,
    'spec_backends': config.MODULE_SPEC_GENERATOR_BACKENDS,
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(completed.stdout)


def test_shipped_module_generation_default_chains():
    from penrose import config

    result = _config_from_clean_subprocess()
    assert result["backends"] == [
        {
            "provider": "openai_compat",
            "model": config.DEFAULT_LLM_MODEL,
            "reasoning_effort": "",
            "max_attempts": 3,
        },
        {
            "provider": "codex",
            "model": "gpt-5.6-sol",
            "reasoning_effort": "high",
            "max_attempts": 3,
        },
        {
            "provider": "claude_cli",
            "model": "fable",
            "reasoning_effort": "",
            "max_attempts": 3,
        },
    ]
    assert result["spec_backends"] == [
        {
            "provider": "openai_compat",
            "model": config.DEFAULT_LLM_MODEL,
            "reasoning_effort": "",
            "max_attempts": 3,
        },
        {
            "provider": "claude_cli",
            "model": "sonnet",
            "reasoning_effort": "",
            "max_attempts": 3,
        },
        {
            "provider": "claude_cli",
            "model": "fable",
            "reasoning_effort": "",
            "max_attempts": 3,
        },
    ]


def test_module_implementer_env_chain_caps_three_valid_backends():
    result = _config_from_clean_subprocess(
        PENROSE_MODULE_IMPLEMENTER=(
            "first-model,,codex:second-model:high,"
            ":third-model:,openai_compat:ignored-model:low"
        )
    )

    assert result["backends"] == [
        {
            "provider": "openai_compat",
            "model": "first-model",
            "reasoning_effort": "",
            "max_attempts": 3,
        },
        {
            "provider": "codex",
            "model": "second-model",
            "reasoning_effort": "high",
            "max_attempts": 3,
        },
        {
            "provider": "openai_compat",
            "model": "third-model",
            "reasoning_effort": "",
            "max_attempts": 3,
        },
    ]
    assert (result["provider"], result["model"], result["effort"]) == (
        "openai_compat",
        "first-model",
        "",
    )


def test_module_spec_generator_env_chain_replaces_shipped_default():
    result = _config_from_clean_subprocess(
        PENROSE_MODULE_SPEC_GENERATOR="openai_compat:override-model:high"
    )

    assert result["spec_backends"] == [
        {
            "provider": "openai_compat",
            "model": "override-model",
            "reasoning_effort": "high",
            "max_attempts": 3,
        }
    ]


def test_codex_empty_effort_records_high_not_disabled_for_honest_lineage():
    """C2 guard: codex has no disabled-reasoning mode (it runs at 'high' when unset), so an
    empty codex effort MUST be frozen as 'high' — otherwise the attempt lineage claims
    'disabled' while the call ran at 'high', a replay/determinism lie. openai_compat keeps
    empty (it genuinely disables reasoning)."""
    from penrose import config

    for parsed in (
        config.parse_module_implementer("codex:gpt-5.6-terra:"),
        config.parse_module_implementer("codex:gpt-5.6-terra"),
    ):
        assert parsed[0]["reasoning_effort"] == "high"
    # normalization of the role/dict form agrees
    assert config.normalize_module_implementer_backends(
        [{"provider": "codex", "model": "m"}]
    )[0]["reasoning_effort"] == "high"
    # the HTTP adapter still honours empty as disabled reasoning
    assert config.parse_module_implementer("openai_compat:m:")[0]["reasoning_effort"] == ""
    assert config.normalize_module_implementer_backends(
        [{"provider": "openai_compat", "model": "m"}]
    )[0]["reasoning_effort"] == ""


def test_module_implementer_legacy_env_and_single_dict_role_are_compatible():
    from penrose import config

    result = _config_from_clean_subprocess(
        PENROSE_MODULE_IMPLEMENTER_PROVIDER="codex",
        PENROSE_MODULE_IMPLEMENTER_MODEL="legacy-model",
        PENROSE_MODULE_IMPLEMENTER_REASONING_EFFORT="high",
    )
    assert result["backends"] == [
        {
            "provider": "codex",
            "model": "legacy-model",
            "reasoning_effort": "high",
            "max_attempts": 3,
        }
    ]
    assert config.normalize_module_implementer_backends(
        {
            "provider": "codex",
            "model": "single-role-model",
            "reasoning_effort": "medium",
            "max_attempts": "2",
        }
    ) == [
        {
            "provider": "codex",
            "model": "single-role-model",
            "reasoning_effort": "medium",
            "max_attempts": 2,
        }
    ]


@pytest.mark.parametrize(
    ("failure_mode", "failure_class"),
    [
        ("empty", "empty_output"),
        ("crash", "generation_error"),
        ("gate", "gate_rejection"),
    ],
)
def test_fallback_advances_after_backend_exhaustion_and_stops_on_first_pass(
    tmp_path, monkeypatch, failure_mode, failure_class
):
    from penrose import config
    from penrose.pipeline import impl_gen, sandbox

    backends = [
        {"provider": "openai_compat", "model": "first", "max_attempts": 2},
        {"provider": "codex", "model": "second", "max_attempts": 2},
        {"provider": "openai_compat", "model": "must-not-run", "max_attempts": 2},
    ]
    monkeypatch.setitem(config.LLM_ROLES, "module_implementer", backends)
    monkeypatch.setattr(config, "AUTO_MODULES", tmp_path / "modules" / "_auto")
    monkeypatch.setattr(config, "FIDELITY_CHECK", False)
    monkeypatch.setattr(config, "IMPL_NO_PROGRESS_LIMIT", 0)
    calls = []
    active_model = {"value": ""}

    def generate(spec, available, feedback=None, *, backend=None):
        model = backend["model"]
        calls.append(model)
        active_model["value"] = model
        if model == "first" and failure_mode == "crash":
            raise RuntimeError("backend crashed")
        if model == "first" and failure_mode == "empty":
            return ""
        return _VALID_CODE

    def validate(*args, validation_meta=None, **kwargs):
        if active_model["value"] == "first" and failure_mode == "gate":
            return False, "contract gate rejected the candidate"
        return True, SimpleNamespace(__file__=str(args[0]))

    monkeypatch.setattr(impl_gen, "_generate_code", generate)
    monkeypatch.setattr(impl_gen, "_validate_module", validate)
    monkeypatch.setattr(sandbox, "run_in_container", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sandbox, "image_capability_receipt", lambda: {"image": "unit"})

    result = impl_gen.try_implement(
        _spec(), _claim(), bundle=object(), cost_frac=0.001, use_llm=True
    )

    assert result["ok"] is True
    assert calls == ["first", "first", "second"]
    attempts = result["implementation"]["attempts"]
    assert [row["backend_index"] for row in attempts] == [1, 1, 2]
    assert [row["failure_class"] for row in attempts[:2]] == [failure_class, failure_class]
    assert [row["outcome"] for row in attempts] == ["rejected", "rejected", "passed"]
    assert result["implementation"]["selected_backend"]["backend_index"] == 2


def test_all_configured_backends_hard_fail_with_complete_attempt_record(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import impl_gen

    monkeypatch.setitem(
        config.LLM_ROLES,
        "module_implementer",
        [
            {"provider": "openai_compat", "model": "first", "max_attempts": 1},
            {"provider": "codex", "model": "second", "max_attempts": 1},
        ],
    )
    monkeypatch.setattr(config, "AUTO_MODULES", tmp_path / "modules" / "_auto")
    monkeypatch.setattr(config, "FIDELITY_CHECK", False)
    monkeypatch.setattr(impl_gen, "_generate_code", lambda *a, **k: "")

    result = impl_gen.try_implement(
        _spec(), _claim(), bundle=object(), cost_frac=0.001, use_llm=True
    )

    assert result["ok"] is False
    assert result["needs_implementer"] is True
    assert result["reason"].startswith("all configured module implementers failed")
    assert result["implementation"]["backend_count"] == 2
    assert result["implementation"]["attempt_count"] == 2
    assert [row["configured_model"] for row in result["implementation"]["attempts"]] == [
        "first",
        "second",
    ]


class _Bundle:
    series = {}
    requested_window = None

    def provenance_summary(self):
        return {}

    def any_synthetic(self):
        return False

    def reset_access(self):
        pass

    def accessed_synthetic(self):
        return False


def _isolate_run(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import extract, run as runmod

    monkeypatch.setattr(config, "DECISIONS_LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(config, "REVIEW_QUEUE", tmp_path / "review_queue.jsonl")
    monkeypatch.setattr(config, "DATA_REQUESTS", tmp_path / "data_requests.jsonl")
    monkeypatch.setattr(config, "PROCESSED_PAPERS", tmp_path / "processed_papers.json")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "LIVE_JSON", tmp_path / "dashboard" / "live.json")
    monkeypatch.setattr(config, "PROGRESS_JSON", tmp_path / "dashboard" / "progress.json")
    monkeypatch.setattr(config, "ARCHIVES", tmp_path / "archives")
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / ".llm_cache")
    monkeypatch.setattr(config, "MODULES", tmp_path / "modules")
    monkeypatch.setattr(config, "AUTO_MODULES", tmp_path / "modules" / "_auto")
    monkeypatch.setattr(config, "AUTO_IMPLEMENT_MODULES", True)
    monkeypatch.setattr(config, "FIDELITY_CHECK", False)
    (tmp_path / "modules").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        extract,
        "classify_claim",
        lambda claim: {
            "stage": "P3",
            "route": "generated-module-testable",
            "killed": False,
            "reason": None,
            "note": "",
        },
    )
    monkeypatch.setattr(
        runmod.stages,
        "p5_dedup",
        lambda claim, reader: {"stage": "P5", "killed": False},
    )
    monkeypatch.setattr(runmod.spec_gen, "generate_spec", lambda *a, **k: dict(_spec()))
    monkeypatch.setattr(runmod.sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(runmod.sandbox, "ensure_image", lambda: True)


@pytest.mark.parametrize("failure_mode", ["unconfigured", "all_failed"])
def test_generated_claim_routes_needs_implementer_with_actionable_review(
    tmp_path, monkeypatch, failure_mode
):
    from penrose import config, evidence_cards
    from penrose.pipeline import run as runmod

    _isolate_run(tmp_path, monkeypatch)
    if failure_mode == "unconfigured":
        monkeypatch.setitem(config.LLM_ROLES, "module_implementer", [])
    else:
        monkeypatch.setitem(
            config.LLM_ROLES,
            "module_implementer",
            [{"provider": "openai_compat", "model": "failed", "max_attempts": 1}],
        )
        monkeypatch.setattr(runmod.impl_gen, "_generate_code", lambda *a, **k: "")

    paper = tmp_path / "paper.md"
    paper.write_text("paper")
    result = runmod.run_source(
        paper,
        use_llm=True,
        claims_override=[_claim()],
        bundle_override=_Bundle(),
        force=True,
    )

    assert result["decisions"] == [
        {"claim_id": "implementer-c1", "verdict": "needs_implementer",
         "execution_evidence": "modeled", "kill_reason": None}
    ]
    live = json.loads(config.LIVE_JSON.read_text())
    assert live["stats"]["needs_implementer"] == 1
    assert live["stats"]["kills"] == 0
    review = json.loads(config.REVIEW_QUEUE.read_text().splitlines()[-1])
    assert review["type"] == "needs_implementer"
    assert "PENROSE_MODULE_IMPLEMENTER=" in review["human_review"]["action"]
    assert evidence_cards.corpus_eligibility(
        {
            "analysis_backed": True,
            "verdict": "needs_implementer",
            "synthetic": False,
            "fidelity": {"faithful": True},
        }
    ) == (False, "not_adjudicable")


def test_missing_data_returns_before_implementer_routing(tmp_path, monkeypatch):
    from penrose import config
    from penrose.pipeline import run as runmod

    _isolate_run(tmp_path, monkeypatch)
    monkeypatch.setitem(config.LLM_ROLES, "module_implementer", [])
    monkeypatch.setattr(
        runmod, "_missing_spec_inputs_from_bundle", lambda spec, bundle: ["missing_series"]
    )
    monkeypatch.setattr(
        runmod.impl_gen,
        "try_implement",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("implementer must not run for a data blocker")
        ),
    )
    paper = tmp_path / "paper.md"
    paper.write_text("paper")

    result = runmod.run_source(
        paper,
        use_llm=True,
        claims_override=[_claim()],
        bundle_override=_Bundle(),
        force=True,
    )

    assert result["decisions"] == [
        {"claim_id": "implementer-c1", "verdict": "needs_data",
         "execution_evidence": "modeled", "kill_reason": None}
    ]
    assert result["claims"][0]["stages"]["P6_data_availability"]["missing_series"] == [
        "missing_series"
    ]
    assert "needs_implementer" not in config.DECISIONS_LOG.read_text()
