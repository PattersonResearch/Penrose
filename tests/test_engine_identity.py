"""Deterministic identity for reviewed engine source."""
from __future__ import annotations

import shutil
from pathlib import Path

from penrose import engine_identity


def _package_copy(tmp_path: Path) -> Path:
    source = Path(engine_identity.__file__).resolve().parent
    return Path(shutil.copytree(
        source,
        tmp_path / "penrose",
        ignore=shutil.ignore_patterns("*.pyc"),
    ))


def test_engine_source_hash_ignores_generated_claims_create_modify_remove(
    tmp_path: Path,
):
    package_root = _package_copy(tmp_path)
    claims_path = package_root / "pipeline" / "claims.py"
    claims_path.unlink(missing_ok=True)

    without_claims = engine_identity.engine_source_sha256(package_root)
    claims_path.write_text("CLAIMS = ['first paper']\n", encoding="utf-8")
    with_first_claims = engine_identity.engine_source_sha256(package_root)
    claims_path.write_text("CLAIMS = ['different paper']\n", encoding="utf-8")
    with_different_claims = engine_identity.engine_source_sha256(package_root)
    claims_path.unlink()
    after_removal = engine_identity.engine_source_sha256(package_root)

    assert {
        without_claims,
        with_first_claims,
        with_different_claims,
        after_removal,
    } == {without_claims}


def test_engine_source_hash_changes_when_reviewed_source_changes(tmp_path: Path):
    package_root = _package_copy(tmp_path)
    source_path = package_root / "stats.py"
    before = engine_identity.engine_source_sha256(package_root)

    source_path.write_bytes(source_path.read_bytes() + b"\n# reviewed source changed\n")

    assert engine_identity.engine_source_sha256(package_root) != before


def test_engine_source_hash_is_deterministic_and_ignores_python_cache(tmp_path: Path):
    package_root = _package_copy(tmp_path)
    first = engine_identity.engine_source_sha256(package_root)
    assert engine_identity.engine_source_sha256(package_root) == first

    cache_source = package_root / "pipeline" / "__pycache__" / "runtime_probe.py"
    cache_source.parent.mkdir(exist_ok=True)
    cache_source.write_text("TRANSIENT = True\n", encoding="utf-8")

    assert engine_identity.engine_source_sha256(package_root) == first
