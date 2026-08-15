"""Release metadata must have one externally consistent version."""

from __future__ import annotations

import re
from pathlib import Path

import penrose


ROOT = Path(__file__).resolve().parents[1]


def test_release_version_is_consistent() -> None:
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(
        r'^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"\s*$',
        project,
        flags=re.MULTILINE,
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    badge = re.search(r"shields\.io/badge/version-([0-9]+\.[0-9]+\.[0-9]+)-", readme)

    assert declared is not None
    assert badge is not None
    normative = declared.group(1)
    assert penrose.__version__ == normative
    assert badge.group(1) == normative
