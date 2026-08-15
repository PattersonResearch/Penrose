"""Ratchet: reviewed frozen-portfolio primitives may not acquire an optimizer.

This is intentionally a lexical guard, not a proof that a module has no
optimization behavior.  It makes the reviewed surface small and auditable.
"""
from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path


SCOPED_MODULES = ("pipeline/frozen_portfolio.py",)
FORBIDDEN_TOKENS = frozenset({
    "argmax", "argmin", "idxmax", "idxmin", "nlargest", "nsmallest", "rank",
    "sort_values", "optimize", "minimize", "fmin", "curve_fit", "tune", "fit",
    "train", "select_best", "choose_best", "sweep", "grid_search",
})
# The HHI disclosure is an operator-facing ordering only; it has no influence
# on the portfolio return, weights, or verdict.
EXEMPTIONS = {"pipeline/frozen_portfolio.py": {"sort_values": 1}}


def _code_names(path: Path) -> list[tuple[str, int]]:
    """Return NAME tokens after stripping comments and string literals."""
    names = []
    for token in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline):
        if token.type == tokenize.NAME:
            names.append((token.string, token.start[0]))
    return names


def _forbidden_names(path: Path) -> list[tuple[str, int]]:
    return [(name, line) for name, line in _code_names(path) if name in FORBIDDEN_TOKENS]


def _assert_exemptions(path: Path, relative: str) -> None:
    allowed = EXEMPTIONS.get(relative, {})
    found = _forbidden_names(path)
    counts = {name: sum(candidate == name for candidate, _line in found) for name in allowed}
    assert counts == allowed, f"optimizer exemption drift in {relative}: {counts} != {allowed}"
    unexpected = [(name, line) for name, line in found if name not in allowed]
    assert not unexpected, f"forbidden optimizer token(s) in {relative}: {unexpected}"
    lines = path.read_text(encoding="utf-8").splitlines()
    for name, expected in allowed.items():
        matching = [line for candidate, line in found if candidate == name]
        assert len(matching) == expected
        if name == "sort_values":
            assert all("# referee-disclosure-ordering" in lines[line - 1] for line in matching)


def _assert_executor_shape(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    executor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FrozenPortfolioModule")
    methods = [node.name for node in executor.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    attributes = {node.attr for node in ast.walk(executor) if isinstance(node, ast.Attribute)}
    attributes |= {
        target.id
        for node in executor.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    assert "__supports_param_override__" not in attributes
    assert not [name for name in methods if name in {"fit", "optimize"} or name.startswith("search")]


def test_reviewed_primitives_contain_no_optimizer_surface() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "penrose"
    for relative in SCOPED_MODULES:
        path = root / relative
        _assert_exemptions(path, relative)
        _assert_executor_shape(path)


def test_detector_strips_comments_and_strings_and_catches_every_forbidden_shape(tmp_path: Path) -> None:
    probe = tmp_path / "optimizer_probe.py"
    source = ["# " + " ".join(sorted(FORBIDDEN_TOKENS)), "note = '" + " ".join(sorted(FORBIDDEN_TOKENS)) + "'"]
    source.extend(f"{token} = 0" for token in sorted(FORBIDDEN_TOKENS))
    probe.write_text("\n".join(source) + "\n", encoding="utf-8")
    found = {name for name, _line in _forbidden_names(probe)}
    assert found == FORBIDDEN_TOKENS
