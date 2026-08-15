"""Graceful top-level exception handling for repository scripts."""
from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Callable


def _truthy_env(name: str) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return bool(value) and value not in {"0", "false", "no", "off"}


def run_guarded(
    main_callable: Callable[[], object], *, label: str, hint: str | None = None,
) -> None:
    """Run a script entrypoint without exposing tracebacks to regular users."""
    try:
        main_callable()
    except Exception as exc:  # noqa: BLE001 - this is the script's outermost boundary
        try:
            reason = " ".join(str(exc).split()) or exc.__class__.__name__
        except Exception:  # noqa: BLE001 - a thrown __str__ must not defeat the guard itself
            reason = exc.__class__.__name__
        print(f"penrose {label}: {reason}", file=sys.stderr)
        if hint:
            print(hint, file=sys.stderr)
        if _truthy_env("PENROSE_DEBUG") or _truthy_env("PENROSE_TRACEBACK"):
            traceback.print_exc(file=sys.stderr)
        sys.exit(1)
