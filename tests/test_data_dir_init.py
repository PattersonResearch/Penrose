from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from penrose.capabilities import _load_catalog_series


ROOT = Path(__file__).resolve().parents[1]
MAKEFILES = (
    pytest.param(ROOT / "Makefile", id="internal"),
    pytest.param(
        ROOT / "Makefile.public",
        id="public",
        marks=pytest.mark.skipif(
            not (ROOT / "Makefile.public").is_file(),
            reason="Makefile.public is not included in the public distribution",
        ),
    ),
)


def _make_init(project: Path, makefile: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", "-f", str(makefile), "init"],
        cwd=project,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


@pytest.mark.parametrize("makefile", MAKEFILES)
def test_make_init_is_idempotent_and_never_overwrites_catalog(tmp_path, makefile):
    first = _make_init(tmp_path, makefile)
    catalog = tmp_path / "data" / "catalog.yaml"

    assert first.returncode == 0, first.stderr
    assert yaml.safe_load(catalog.read_text(encoding="utf-8")) == {"series": {}}
    series, error = _load_catalog_series(catalog)
    assert dict(series) == {}
    assert error is None
    assert "Add series files" in first.stdout
    assert "PENROSE_DATA_DIR" in first.stdout

    custom = "series:\n  keep_me:\n    provenance: fixture\n"
    catalog.write_text(custom, encoding="utf-8")
    second = _make_init(tmp_path, makefile)

    assert second.returncode == 0, second.stderr
    assert catalog.read_text(encoding="utf-8") == custom
    assert "left unchanged" in second.stdout


@pytest.mark.parametrize("makefile", MAKEFILES)
@pytest.mark.parametrize("kind", ("file", "symlink"))
def test_make_init_rejects_non_directory_or_symlink_data_target(tmp_path, makefile, kind):
    data = tmp_path / "data"
    if kind == "file":
        data.write_text("do not replace", encoding="utf-8")
    else:
        target = tmp_path / "target"
        target.mkdir()
        data.symlink_to(target, target_is_directory=True)

    result = _make_init(tmp_path, makefile)

    assert result.returncode != 0
    assert "make init: ERROR" in result.stderr
    assert not (tmp_path / "target" / "catalog.yaml").exists()
    if kind == "file":
        assert data.read_text(encoding="utf-8") == "do not replace"


def test_repo_data_gitignore_is_root_anchored_with_readme_allowlisted():
    ignored = subprocess.run(
        ["git", "check-ignore", "data/catalog.yaml", "data/files/example.parquet"],
        cwd=ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    readme = subprocess.run(
        ["git", "check-ignore", "data/README.md"],
        cwd=ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    nested = subprocess.run(
        ["git", "check-ignore", "nested/data/example.parquet"],
        cwd=ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    assert ignored.returncode == 0
    assert ignored.stdout.splitlines() == ["data/catalog.yaml", "data/files/example.parquet"]
    assert readme.returncode == 1
    assert nested.returncode == 1
