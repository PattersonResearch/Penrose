"""Regression tests for local/CI gates that must not false-green or write state."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_required_wheel_smoke_cannot_skip_successfully():
    env = dict(os.environ)
    env["PYTHON"] = str(ROOT / ".definitely-missing-python")
    result = subprocess.run(
        [str(ROOT / "scripts" / "wheel_smoke.sh"), "--require"],
        cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False,
    )
    assert result.returncode != 0
    assert "SKIP:" in result.stdout


def test_optional_wheel_smoke_may_skip_for_offline_development():
    env = dict(os.environ)
    env["PYTHON"] = str(ROOT / ".definitely-missing-python")
    result = subprocess.run(
        [str(ROOT / "scripts" / "wheel_smoke.sh")],
        cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False,
    )
    assert result.returncode == 0
    assert "SKIP:" in result.stdout
