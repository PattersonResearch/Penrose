"""B1 coverage guard: every mutable path in penrose.config must be redirected by the shared
`isolated_outputs` fixture, or explicitly allowlisted as static/read-only with a reason.

This is the structural guarantee behind test/runtime isolation: a
future config path added without fixture coverage must fail THIS test, not silently leak into the
real corpus the way `config.CONCEPTS` did.
"""
from __future__ import annotations

from pathlib import Path

import conftest
from penrose import config


def _in_root_path_attrs() -> dict:
    """Every module-level Path attribute of penrose.config that resolves inside config.ROOT."""
    root = config.ROOT.resolve()
    out = {}
    for name, value in vars(config).items():
        if name.startswith("_") or not isinstance(value, Path):
            continue
        try:
            resolved = value.resolve()
            resolved.relative_to(root)
        except (ValueError, OSError):
            continue  # outside ROOT (e.g. DATA_DIR's default) -- not this guard's concern
        out[name] = value
    return out


def test_every_in_root_config_path_is_redirected_or_allowlisted():
    attrs = _in_root_path_attrs()
    assert attrs, "sanity: expected at least one in-ROOT config path attribute to exist"
    covered = set(conftest.REDIRECT_ATTRS) | set(conftest.ALLOWLISTED_STATIC_ATTRS)
    missing = sorted(set(attrs) - covered)
    assert not missing, (
        f"config.py has new in-ROOT path attribute(s) with no isolation coverage: {missing}. "
        "Add each to tests/conftest.py's REDIRECT_ATTRS (+ _redirect_targets) if it is a mutable "
        "output, or to ALLOWLISTED_STATIC_ATTRS with a one-line reason if it is static/read-only."
    )


def test_redirect_attrs_and_allowlist_do_not_overlap():
    overlap = set(conftest.REDIRECT_ATTRS) & set(conftest.ALLOWLISTED_STATIC_ATTRS)
    assert not overlap, f"attribute(s) listed as both redirected and allowlisted: {overlap}"


def test_every_redirect_attr_has_a_target():
    targets = conftest._redirect_targets(Path("/tmp/unit-placeholder"))
    missing = sorted(set(conftest.REDIRECT_ATTRS) - set(targets))
    assert not missing, f"REDIRECT_ATTRS entries with no _redirect_targets mapping: {missing}"


def test_isolated_outputs_fixture_redirects_every_attribute(isolated_outputs, monkeypatch):
    for attr in conftest.REDIRECT_ATTRS:
        value = getattr(config, attr)
        assert isolated_outputs in value.parents or value == isolated_outputs, (
            f"config.{attr} was not redirected under tmp_path by isolated_outputs: {value}"
        )
    assert config.ROOT == isolated_outputs


def test_no_inline_root_relative_append_sites():
    """Audit R-2: runs.jsonl / failed_papers.jsonl were written via inline
    `config.ROOT / "<file>"` expressions, invisible to both the shared isolation
    fixture (which redirects named config attributes) and the tripwire. Named
    attributes (config.RUNS_LOG, config.FAILED_PAPERS) are the fix; this guard
    keeps new inline ROOT-relative append targets from reappearing."""
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "penrose"
    offenders = []
    for py in src.rglob("*.py"):
        for i, line in enumerate(py.read_text().splitlines(), 1):
            if re.search(r"_append_jsonl\(\s*config\.ROOT\s*/", line):
                offenders.append(f"{py.name}:{i}: {line.strip()}")
    assert not offenders, (
        "inline config.ROOT-relative append sites (add a named config.py attribute, "
        "REDIRECT_ATTRS entry, and tripwire target instead):\n" + "\n".join(offenders))
