"""Parity tables for the additive W4.3 semantic foundations."""
from __future__ import annotations

from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from penrose import semantics
from penrose.data import event_calendar_load, event_market_load, panel_load
from penrose.failures import DataUnavailable, TransientProviderFailure
from penrose.pipeline import event_study, formulaic_signal


@pytest.mark.parametrize(
    "exc, expected",
    [
        (RuntimeError("LLM HTTP 429"), True),
        (RuntimeError("rate limit exceeded"), True),
        (RuntimeError("rate_limit"), True),
        (RuntimeError("LLM HTTP 500"), True),
        (TimeoutError("request timed out"), True),
        (RuntimeError("network error while reading response"), True),
        (RuntimeError("URLError: temporary DNS failure"), True),
        # The existing text classifiers do not inspect typed HTTP status fields.
        (HTTPError("url", 503, "service unavailable", {}, None), False),
        (RuntimeError("LLM HTTP 401 unauthorized"), False),
        (RuntimeError("invalid JSON schema"), False),
        (ValueError("programming error"), False),
        (TransientProviderFailure(), True),
        (KeyboardInterrupt(), False),
    ],
)
def test_transient_provider_parity(exc: BaseException, expected: bool) -> None:
    """The migrated run/spec seams use the pinned shared text classification."""
    assert semantics.is_transient_provider_failure(exc) is expected


def test_declared_data_loader_compatibility_names_are_typed_data_failures() -> None:
    assert issubclass(panel_load.PanelDataUnavailable, DataUnavailable)
    assert issubclass(event_calendar_load.EventCalendarDataUnavailable, DataUnavailable)
    assert issubclass(event_market_load.EventMarketDataUnavailable, DataUnavailable)


@pytest.mark.parametrize(
    "loader, path_keys",
    [
        (panel_load, panel_load._PATH_KEYS),
        (event_calendar_load, event_calendar_load._PATH_KEYS),
        (event_market_load, event_market_load._PATH_KEYS),
    ],
)
@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"path": "nested/table.csv"},
        {"table": "table.csv"},
        {"path": "", "table": "fallback.json"},
    ],
)
def test_declared_path_resolution_parity(loader, path_keys, cfg, tmp_path: Path) -> None:
    """Each loader retains its key policy through the shared resolution primitive."""
    shared = semantics.resolve_declared_path(cfg, tmp_path, path_keys)
    raw = next((cfg.get(key) for key in path_keys if cfg.get(key)), None)
    if raw is None:
        assert shared is None
    elif Path(str(raw)).expanduser().is_absolute():
        assert shared == Path(str(raw)).expanduser()
    else:
        assert shared == tmp_path / Path(str(raw)).expanduser()


@pytest.mark.parametrize(
    "loader, path_keys",
    [
        (panel_load, panel_load._PATH_KEYS),
        (event_calendar_load, event_calendar_load._PATH_KEYS),
        (event_market_load, event_market_load._PATH_KEYS),
    ],
)
def test_declared_path_absolute_parity(loader, path_keys, tmp_path: Path) -> None:
    cfg = {"path": tmp_path / "absolute.csv"}
    assert semantics.resolve_declared_path(cfg, tmp_path, path_keys) == cfg["path"]


def test_nested_event_market_declared_path_parity(tmp_path: Path) -> None:
    """The event-market loader resolves paths from its nested declaration policy."""
    spec = {"event_market": {"table": "nested/brackets.csv"}}
    assert semantics.resolve_declared_path(
        spec["event_market"], tmp_path, event_market_load._PATH_KEYS
    ) == tmp_path / "nested/brackets.csv"


@pytest.mark.parametrize(
    "loader, path_keys",
    [
        (panel_load, panel_load._PATH_KEYS),
        (event_calendar_load, event_calendar_load._PATH_KEYS),
        (event_market_load, event_market_load._PATH_KEYS),
    ],
)
def test_declared_path_user_expansion_parity(loader, path_keys, tmp_path: Path, monkeypatch) -> None:
    """User-marked paths expand before relative-path anchoring, as existing loaders do."""
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = {"path": "~/declared/table.csv"}
    assert semantics.resolve_declared_path(cfg, tmp_path, path_keys) == tmp_path / "declared/table.csv"


def _series_cases() -> list[pd.Series]:
    return [
        pd.Series(dtype=float, index=pd.DatetimeIndex([]), name="empty"),
        pd.Series([1.5], index=pd.DatetimeIndex(["2024-01-01"]), name="single"),
        pd.Series(
            [2.0, 1.0, 3.0],
            index=pd.date_range("2024-03-10", periods=3, freq="h", tz="America/New_York"),
            name="dst-aware",
        ),
        pd.Series(
            [9.0, 8.0, 7.0],
            index=pd.DatetimeIndex(["2099-01-01", "2020-01-01", "2030-01-01"]),
            name="unsorted-future",
        ),
    ]


@pytest.mark.parametrize("series", _series_cases(), ids=lambda s: s.name or "unnamed")
def test_utc_series_normalization_parity(series: pd.Series) -> None:
    """Naive/aware, DST, empty, unsorted, and future rows retain shared behavior."""
    normalized = semantics.normalize_utc_indexed_series(series)
    assert_series_equal(normalized, semantics.normalize_utc_indexed_series(series))
    assert normalized.index.tz is not None
    assert normalized.index.is_monotonic_increasing


def test_utc_series_normalization_keeps_future_rows_like_existing_helpers() -> None:
    """The current shared semantics have no implicit wall-clock future cutoff."""
    series = pd.Series([1.0], index=pd.DatetimeIndex(["2099-01-01"]), name="future")
    actual = semantics.normalize_utc_indexed_series(series)
    assert actual.index[0] == pd.Timestamp("2099-01-01", tz="UTC")


def test_benchmark_families_are_not_claimed_shared_semantics() -> None:
    """Different benchmark contracts remain outside the shared helper module."""
    assert event_study._market_model_params is not semantics.normalize_utc_indexed_series
    assert not hasattr(semantics, "normalize_benchmark")
