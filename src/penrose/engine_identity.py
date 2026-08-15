"""Deterministic identity for the reviewed engine shipped into W10."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path


_HEX_SHA = re.compile(r"^[0-9a-fA-F]{40}$")

# P2 extraction produces this per-paper, gitignored module for the optional
# manual fallback. It is run output, not reviewed source, and is absent from a
# fresh clone and from the shipped engine.
_NON_ENGINE_SOURCE_PATHS = frozenset({"pipeline/claims.py"})

# Python creates cache directories while importing the package. They normally
# contain only bytecode, but excluding the directory as a unit ensures that no
# transient source-shaped file beneath one can alter the reviewed-source hash.
_NON_ENGINE_SOURCE_DIRECTORY_NAMES = frozenset({"__pycache__"})


def _is_reviewed_engine_source(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return (
        relative.as_posix() not in _NON_ENGINE_SOURCE_PATHS
        and not _NON_ENGINE_SOURCE_DIRECTORY_NAMES.intersection(relative.parts[:-1])
    )


def engine_source_sha256(package_root: Path | None = None) -> str:
    """Hash reviewed Python engine source by relative path and exact bytes.

    Runtime-generated Python paths are explicitly excluded so engine identity
    is stable between a working installation and a fresh clone.
    """
    root = Path(package_root or Path(__file__).resolve().parent)
    digest = hashlib.sha256()
    sources = (
        (path.relative_to(root).as_posix(), path)
        for path in root.rglob("*.py")
        if _is_reviewed_engine_source(path, root)
    )
    for relative_path, path in sorted(sources, key=lambda item: item[0]):
        relative = relative_path.encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def engine_commit_sha(project_root: Path | None = None) -> str:
    """Read a frozen commit identity without spawning git.

    Installed wheels may not carry repository metadata, so ``unknown`` remains an
    explicit value while the source hash above still pins the executable engine.
    """
    supplied = os.environ.get("PENROSE_ENGINE_COMMIT", "").strip()
    if _HEX_SHA.fullmatch(supplied):
        return supplied.lower()
    root = Path(project_root or Path(__file__).resolve().parents[2])
    git_dir = root / ".git"
    try:
        head = (git_dir / "HEAD").read_text(encoding="ascii").strip()
        if _HEX_SHA.fullmatch(head):
            return head.lower()
        if head.startswith("ref: "):
            ref = head[5:].strip()
            loose = git_dir / ref
            if loose.is_file():
                value = loose.read_text(encoding="ascii").strip()
                if _HEX_SHA.fullmatch(value):
                    return value.lower()
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="ascii").splitlines():
                    if line.startswith(("#", "^")):
                        continue
                    value, _, name = line.partition(" ")
                    if name == ref and _HEX_SHA.fullmatch(value):
                        return value.lower()
    except OSError:
        pass
    return "unknown"
