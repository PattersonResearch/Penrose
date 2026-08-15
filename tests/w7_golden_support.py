"""Deterministic byte-capture helpers for W7 ``run_source`` characterization."""
from __future__ import annotations

import base64
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import Any, Callable

from conftest import apply_isolated_outputs


FROZEN_NOW_SECONDS = "2026-07-12T00:00:00+00:00"
FROZEN_NOW_MILLISECONDS = "2026-07-12T00:00:00.000+00:00"
FROZEN_RUN_SUFFIX = "0" * 32
FROZEN_PENROSE_VERSION = "0.0.0-golden"
GOLDEN_ROOT = Path("/private/tmp/penrose-w7-golden")


@dataclass(frozen=True)
class GoldenCapture:
    returned: Any
    exception: dict[str, str] | None
    stdout: str
    stderr: str
    tree: dict[str, dict[str, Any]]

    def payload(self) -> dict[str, Any]:
        return {
            "returned": self.returned,
            "exception": self.exception,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "tree": self.tree,
        }

    def sha256(self) -> str:
        raw = json.dumps(
            self.payload(), sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class _UUID:
    hex = FROZEN_RUN_SUFFIX


def install_frozen_runtime(monkeypatch, root: Path) -> None:
    """Redirect stores and freeze every clock/ID used by serial golden cases."""
    from penrose import audit, commons, config, receipt, report, source_archive
    from penrose.pipeline import fidelity_memory, run as runmod, spec_gen

    apply_isolated_outputs(monkeypatch, root)
    # Receipt and reproduction-envelope versions are part of the captured bytes.
    # Pin the imported module globals so package releases do not require
    # re-freezing these schema goldens.
    monkeypatch.setattr(receipt, "__version__", FROZEN_PENROSE_VERSION)
    monkeypatch.setattr(commons, "__version__", FROZEN_PENROSE_VERSION)
    monkeypatch.setattr(runmod, "__version__", FROZEN_PENROSE_VERSION)
    monkeypatch.setattr(config, "MODULES", root / "modules")
    monkeypatch.setattr(config, "AUTO_MODULES", root / "modules" / "_auto")
    monkeypatch.setattr(config, "LLM_CACHE_DIR", root / ".llm_cache")
    monkeypatch.setattr(config, "COST_PROVENANCE", "modeled")
    # Module-registration tests intentionally mutate these process globals. A
    # golden must not depend on which test happened to run before it.
    monkeypatch.setattr(runmod, "REGISTRY", {})
    monkeypatch.setattr(runmod, "_REGISTRY_ALIAS_OWNERS", {})
    monkeypatch.setattr(runmod, "_REGISTRY_CANONICAL_OWNERS", {})
    monkeypatch.setattr(runmod, "_REGISTRY_CANONICAL_MODULES", {})
    monkeypatch.setattr(runmod, "_now", lambda: FROZEN_NOW_SECONDS)
    monkeypatch.setattr(runmod, "_perf_counter", lambda: 100.0)
    monkeypatch.setattr(runmod, "_monotonic", lambda: 100.0)
    monkeypatch.setattr(runmod.uuid, "uuid4", lambda: _UUID())
    frozen_platform_tuple = lambda: {
        "os": "golden-os",
        "machine": "golden-machine",
        "python": "golden-python",
        "numpy": "golden-numpy",
        "pandas": "golden-pandas",
    }
    # `run.py` and `receipt.py` each bind their own `platform_tuple` name via
    # `from ..audit import platform_tuple`, so freezing one does not freeze
    # the other - every importer must be patched independently.
    monkeypatch.setattr(runmod, "platform_tuple", frozen_platform_tuple)
    monkeypatch.setattr(receipt, "platform_tuple", frozen_platform_tuple)
    monkeypatch.setattr(audit, "_now", lambda: FROZEN_NOW_MILLISECONDS)
    monkeypatch.setattr(source_archive, "_now", lambda: FROZEN_NOW_MILLISECONDS)
    monkeypatch.setattr(report, "_now", lambda: FROZEN_NOW_SECONDS)
    monkeypatch.setattr(spec_gen, "_now", lambda: FROZEN_NOW_SECONDS)
    monkeypatch.setattr(fidelity_memory, "_now", lambda: FROZEN_NOW_SECONDS)
    (root / "modules").mkdir(parents=True, exist_ok=True)


def reset_golden_root(name: str) -> Path:
    if not name or any(part in {"", ".", ".."} for part in Path(name).parts):
        raise ValueError("golden scenario name must be a safe relative path")
    root = GOLDEN_ROOT / name
    resolved_parent = root.resolve().parent
    if resolved_parent != GOLDEN_ROOT.resolve():
        raise ValueError("golden scenario escaped the owned root")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    return root


def snapshot_tree(root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            out[relative + "/"] = {"kind": "directory"}
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            out[relative] = {
                "kind": "binary",
                "base64": base64.b64encode(raw).decode("ascii"),
            }
        else:
            out[relative] = {"kind": "text", "text": text}
    return out


def capture_call(root: Path, call: Callable[[], Any]) -> GoldenCapture:
    stdout = io.StringIO()
    stderr = io.StringIO()
    returned = None
    exception = None
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            returned = call()
        except Exception as exc:  # noqa: BLE001 - failures are part of the golden contract
            exception = {"type": type(exc).__name__, "message": str(exc)}
    return GoldenCapture(
        returned=returned,
        exception=exception,
        stdout=stdout.getvalue(),
        stderr=stderr.getvalue(),
        tree=snapshot_tree(root),
    )
