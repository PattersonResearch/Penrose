"""Prove the additive schema mirrors, rather than replaces, config.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from penrose import settings


EXPECTED_CONFIG_ENV = {
    "models.primary.model": "PENROSE_LLM_DEFAULT_MODEL",
    "models.verifier.base_url": "PENROSE_LLM_VERIFIER_BASE_URL",
    "models.verifier.model": "PENROSE_LLM_VERIFIER_MODEL",
    "budgets.daily_llm_spend_usd": "PENROSE_LLM_MAX_USD_DAY",
    "budgets.claim_time_seconds": "PENROSE_CLAIM_TIME_BUDGET_SECONDS",
    "timeouts.default_seconds": "PENROSE_LLM_TIMEOUT_DEFAULT",
    "timeouts.claim_extractor_seconds": "PENROSE_LLM_TIMEOUT_CLAIM_EXTRACTOR",
    "timeouts.verifier_seconds": "PENROSE_LLM_TIMEOUT_FIDELITY_REFUTER",
    "data.catalog_dir": "PENROSE_DATA_DIR",
    "data.auto_source": "PENROSE_AUTO_SOURCE",
    "data.allow_synthetic_dev": "PENROSE_ALLOW_SYNTHETIC",
    "features.generative_layer": "PENROSE_GENERATIVE_LAYER",
}


def _render_default(spec: settings.SettingSpec) -> object:
    if spec.id == "data.catalog_dir":
        return str(Path(__file__).resolve().parents[1] / "data")
    return spec.default


def _env_value(value: object) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value or "")


def test_every_config_bound_setting_has_the_exact_existing_env_mapping_and_default():
    bound = {spec.id: spec for spec in settings.SETTINGS if spec.config_binding}
    assert {key: spec.env_var for key, spec in bound.items()} == EXPECTED_CONFIG_ENV

    env = dict(os.environ)
    for spec in settings.SETTINGS:
        if spec.env_var:
            env.pop(spec.env_var, None)
    expected = {}
    for setting_id, spec in bound.items():
        value = _render_default(spec)
        env[spec.env_var] = _env_value(value)
        expected[setting_id] = str(value) if isinstance(value, Path) else value

    code = (
        "import json; from penrose import settings; "
        f"ids={list(bound)!r}; "
        "print(json.dumps({i: settings.runtime_config_value(i) for i in ids}, default=str, sort_keys=True))"
    )
    actual = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))
    assert actual == expected


def test_verifier_schema_default_tracks_primary_model_exactly_like_config():
    env = dict(os.environ)
    env["PENROSE_LLM_DEFAULT_MODEL"] = "operator-primary-model"
    env.pop("PENROSE_LLM_VERIFIER_MODEL", None)
    code = (
        "import json; from penrose import config, settings; "
        "effective=settings.effective_configuration(environ=dict(__import__('os').environ)); "
        "print(json.dumps([config.VERIFIER_LLM_MODEL, effective['models.verifier.model']['value']]))"
    )
    assert json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True)) == [
        "operator-primary-model", "operator-primary-model"
    ]


def test_settings_module_documents_config_as_the_unchanged_runtime_resolver():
    doc = settings.__doc__ or ""
    assert "config.py" in doc
    assert "sole runtime resolver" in doc
    assert "never" in doc
