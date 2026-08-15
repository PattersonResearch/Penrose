"""Small, behavior-preserving semantic primitives.

This module is additive groundwork for the W4.3 helper migration.  Existing callers
intentionally keep their local implementations until a later wave proves parity at
the replacement boundary.

Only exact shared primitives belong here.  In particular, benchmark handling is
not centralized: event-study market-model estimation, factor-spanning
residualization, and forecast-skill implied benchmarks have different contracts.
Likewise, the URI-aware catalog resolver in :mod:`penrose.capabilities` is not the
same policy as the table-loader path resolvers below.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .failures import TransientProviderFailure


def is_transient_provider_failure(exc: BaseException) -> bool:
    """Return the existing retry classification used by the LLM spec/run seams.

    This deliberately preserves their text-based contract.  The generator seam
    has a stricter typed HTTP/status traversal and is intentionally not folded into
    this helper.
    """
    if isinstance(exc, TransientProviderFailure):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "llm http 429" in text
        or "rate limit" in text
        or "rate_limit" in text
        or "llm http 5" in text
        or "timeout" in text
        or "timed out" in text
        or "network error" in text
        or "urlerror" in text
    )


def resolve_declared_path(
    cfg: Mapping[str, Any],
    base_dir: str | Path,
    path_keys: Sequence[str],
) -> Path | None:
    """Resolve the first truthy declared table path under ``base_dir``.

    The caller supplies its own key policy because ``panel``, ``event_calendar``,
    and ``event_market`` declarations do not have identical accepted field names.
    The resolution primitive itself is identical: expand a user marker, anchor a
    relative path below the configured data directory, and leave an absolute path
    unchanged.
    """
    raw = None
    for key in path_keys:
        if cfg.get(key):
            raw = cfg.get(key)
            break
    if raw is None:
        return None
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path


def normalize_utc_indexed_series(series: pd.Series) -> pd.Series:
    """Sort a numeric series and normalize its ``DatetimeIndex`` to aware UTC.

    This is the exact behavior shared by the event-study and formulaic-signal
    helpers.  It does not discard future-dated rows; neither current call site has
    a future cutoff, and adding one here would change behavior.
    """
    out = series.sort_index(kind="mergesort")
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    return pd.Series(out.to_numpy(dtype="float64"), index=idx, name=out.name)


__all__ = [
    "is_transient_provider_failure",
    "normalize_utc_indexed_series",
    "resolve_declared_path",
]
