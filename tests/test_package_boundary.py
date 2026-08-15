from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _scripts_imports(path: Path) -> list[ast.AST]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == "scripts" or alias.name.startswith("scripts.") for alias in node.names):
                found.append(node)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            module = node.module or ""
            if module == "scripts" or module.startswith("scripts."):
                found.append(node)
    return found


def test_product_package_does_not_import_scripts():
    violations = {
        str(path.relative_to(ROOT)): [type(node).__name__ for node in _scripts_imports(path)]
        for path in sorted((SRC / "penrose").rglob("*.py"))
        if _scripts_imports(path)
    }
    assert violations == {}


def test_generation_modules_import_without_repository_scripts_on_sys_path(tmp_path):
    code = f"""
import sys
from pathlib import Path

root = Path({str(ROOT)!r}).resolve()
scripts = root / "scripts"
sys.path.insert(0, {str(SRC)!r})
assert root not in {{Path(item).resolve() for item in sys.path if item}}
assert scripts not in {{Path(item).resolve() for item in sys.path if item}}
import penrose.dream
import penrose.synthesize
assert "scripts" not in sys.modules
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
