import json
import os
import subprocess
import sys


def _role_models(env):
    code = (
        "import json;"
        "from penrose import config;"
        "print(json.dumps({"
        "'default': config.DEFAULT_LLM_MODEL,"
        "'implementer': config.MODULE_IMPLEMENTER_MODEL,"
        "'refuter': config.LLM_ROLES['fidelity_refuter']['model']"
        "}))"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        env=env,
        text=True,
    )
    return json.loads(out)


def test_fidelity_refuter_model_is_independently_configurable():
    env = dict(os.environ)
    env["PENROSE_LLM_DEFAULT_MODEL"] = "bulk-model"
    env["PENROSE_LLM_VERIFIER_MODEL"] = "verifier-model"

    models = _role_models(env)

    assert models["default"] == "bulk-model"
    # The implementer now ships with a built-in GLM -> Sol -> Fable escalation chain, so its
    # first rung is the bulk default model. This does NOT silently trust the bulk model: its
    # output is only accepted if it passes every implementation gate, otherwise the chain
    # escalates to a stronger model, and an all-fail chain still terminates at needs_implementer.
    assert models["implementer"] == "bulk-model"
    assert models["refuter"] == "verifier-model"


def test_fidelity_refuter_model_defaults_unchanged_when_unset():
    env = dict(os.environ)
    env["PENROSE_LLM_DEFAULT_MODEL"] = "bulk-model"
    env.pop("PENROSE_LLM_VERIFIER_MODEL", None)

    models = _role_models(env)

    assert models["default"] == "bulk-model"
    # Implementer ships with the GLM -> Sol -> Fable escalation chain (see above); its first
    # rung is the bulk default model, accepted only behind the implementation gates.
    assert models["implementer"] == "bulk-model"
    assert models["refuter"] == "bulk-model"
