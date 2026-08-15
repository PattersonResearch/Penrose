"""Characterization and differential proof for the W5.5 P7 ledger migration."""
from __future__ import annotations

import multiprocessing
import os
import stat
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from penrose import config, storage
from penrose.pipeline import p7_backtest as p7


class _AbortLedger(BaseException):
    pass


def _register_in_child(path: str, start, index: int) -> None:
    """Point a real child process at the test ledger, then perform one RMW."""
    p7.LEDGER = Path(path)
    if not start.wait(10):
        raise TimeoutError("parent did not release P7 registration workers")
    p7.register_trials([
        {
            "strategy": f"child-{index}",
            "family": "fam",
            "search_cohort_id": "cohort",
            "search_denominator": 8,
        },
        {
            "strategy": "anchor",
            "family": "fam",
            "search_cohort_id": "cohort",
            "search_denominator": 5,
        },
    ])


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "backtest_ledger.tsv"
    monkeypatch.setattr(p7, "LEDGER", path)
    return path


def _legacy_pandas_bytes(df: pd.DataFrame, tmp_path: Path) -> bytes:
    path = tmp_path / "legacy-reference.tsv"
    df.reindex(columns=p7._LEDGER_COLS).to_csv(path, sep="\t", index=False)
    return path.read_bytes()


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"strategy": "zero", "search_denominator": 0, "per_trade_sharpe": 0.0, "dsr": 0.0, "n": 0}],
        [{"strategy": "missing", "family": None, "per_trade_sharpe": np.nan}],
        [{"strategy": "λ\tquoted\nname", "family": 'crypto "tab\tline"', "n": 7}],
        [{"strategy": "floats", "per_trade_sharpe": 1.23456789012345, "dsr": -0.0, "n": 1.0}],
    ],
    ids=["header-only", "zeros", "missing-nan", "unicode-quoting", "floats"],
)
def test_write_ledger_bytes_match_legacy_pandas_exactly(
    ledger: Path, tmp_path: Path, rows: list[dict]
) -> None:
    frame = pd.DataFrame(rows).reindex(columns=p7._LEDGER_COLS)
    expected = _legacy_pandas_bytes(frame, tmp_path)
    p7._write_ledger(frame)
    assert ledger.read_bytes() == expected
    assert expected.endswith(b"\n")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "strategy\tper_trade_sharpe\tdsr\tn\nlegacy\t0.25\t0.5\t10\n",
            b"strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            b"legacy\t\t\t\t\t0.25\t0.5\t10\n",
        ),
        (
            "strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            "short\tfam\tpaper\n",
            b"strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            b"short\tfam\tpaper\t\t\t\t\t\n",
        ),
        (
            "strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            "over\tfam\tpaper\tc\t3\t0.1\t0.2\t10\textra\n",
            b"strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            b"fam\tpaper\tc\t3\t0.1\t0.2\t10\textra\n",
        ),
        (
            "strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            "good\tfam\tpaper\tc\t3\t0.1\t0.2\t10\n"
            "bad\ttoo\tmany\tcolumns\there\tand\tthen\tsome\textra\n"
            "last\tfam\tpaper\tc\t3\t0.2\t0.3\t20\n",
            b"strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\tper_trade_sharpe\tdsr\tn\n"
            b"good\tfam\tpaper\tc\t3\t0.1\t0.2\t10\n"
            b"last\tfam\tpaper\tc\t3\t0.2\t0.3\t20\n",
        ),
    ],
    ids=["legacy-columns", "ragged-short", "ragged-overlong", "bad-middle-skipped"],
)
def test_canonicalize_and_rewrite_pins_legacy_ragged_behavior(
    ledger: Path, raw: str, expected: bytes
) -> None:
    ledger.write_text(raw)
    p7._write_ledger(p7._canonicalize_ledger())
    assert ledger.read_bytes() == expected


def test_empty_registration_and_nonmatching_cleanup_preserve_exact_bytes(
    ledger: Path,
) -> None:
    original = b"noncanonical\tbytes\n"
    ledger.write_bytes(original)
    p7.register_trials([])
    assert p7.cleanup_unscored_paper_cohorts(set()) == 0
    assert ledger.read_bytes() == original


def test_register_score_refusal_and_monotonic_denominator(
    ledger: Path, capsys
) -> None:
    base = {
        "strategy": "s1",
        "family": "unit::crypto",
        "generation_source": "paper",
        "search_cohort_id": "cohort",
        "search_denominator": 50,
    }
    p7.register_trials([base])
    p7.register_trials([{**base, "search_denominator": 5}])
    assert int(p7._canonicalize_ledger().iloc[0]["search_denominator"]) == 50

    p7._append_ledger(
        "s1",
        {"per_trade_sharpe": 0.25, "dsr": 0.4, "n": 100},
        "unit::crypto",
        search_cohort_id="cohort",
        search_denominator=50,
    )
    p7.register_trials([{**base, "search_denominator": 500}])
    row = p7._canonicalize_ledger().iloc[0]
    assert float(row["per_trade_sharpe"]) == 0.25
    assert int(row["search_denominator"]) == 50
    assert "registration for scored strategy 's1' ignored" in capsys.readouterr().err
    # Legacy still rewrites after refusing the scored update; do not harden that
    # incidental behavior in a storage-only migration.
    assert ledger.read_bytes() == (
        b"strategy\tfamily\tgeneration_source\tsearch_cohort_id\tsearch_denominator\t"
        b"per_trade_sharpe\tdsr\tn\n"
        b"s1\tunit::crypto\tpaper\tcohort\t50.0\t0.25\t0.4\t100.0\n"
    )


def test_cleanup_removes_only_unscored_external_run_rows(ledger: Path) -> None:
    rows = [
        {"strategy": "paper-unscored", "generation_source": "paper", "search_cohort_id": "c"},
        {"strategy": "paper-scored", "generation_source": "paper", "search_cohort_id": "c", "per_trade_sharpe": 0.1},
        {"strategy": "predictive-unscored", "generation_source": "predictive_regression", "search_cohort_id": "c"},
        {"strategy": "factor-unscored", "generation_source": "factor_spanning", "search_cohort_id": "c"},
        {"strategy": "sort-unscored", "generation_source": "cross_sectional_sort", "search_cohort_id": "c"},
        {"strategy": "event-unscored", "generation_source": "event_study", "search_cohort_id": "c"},
        {"strategy": "forecast-unscored", "generation_source": "forecast_skill", "search_cohort_id": "c"},
        {"strategy": "formula-unscored", "generation_source": "formulaic_signal", "search_cohort_id": "c"},
        {"strategy": "provided-unscored", "generation_source": "provided_series_statistic", "search_cohort_id": "c"},
        {"strategy": "xalpha-unscored", "generation_source": "cross_sectional_alpha", "search_cohort_id": "c"},
        {"strategy": "generated", "generation_source": "generated", "search_cohort_id": "c"},
        {"strategy": "confirmation", "generation_source": "confirmation", "search_cohort_id": "c"},
        {"strategy": "unknown", "generation_source": "future_source", "search_cohort_id": "c"},
        {"strategy": "other", "generation_source": "paper", "search_cohort_id": "other"},
    ]
    p7._write_ledger(pd.DataFrame(rows))
    assert p7.cleanup_unscored_paper_cohorts(
        {"c"},
        strategy_ids={
            "paper-unscored", "predictive-unscored", "factor-unscored",
            "sort-unscored", "event-unscored", "forecast-unscored",
            "formula-unscored", "provided-unscored", "xalpha-unscored",
        },
    ) == 9
    assert set(p7._canonicalize_ledger()["strategy"]) == {
        "paper-scored", "generated", "confirmation", "unknown", "other"
    }


def test_corrupt_ledger_exception_boundaries_are_preserved(ledger: Path) -> None:
    ledger.write_bytes(b'"unterminated\n')
    # Trial stats and the two logging/upsert paths fail soft exactly as before.
    assert p7._trial_stats("fam", "current") == (
        config.DEFLATION_PRIOR["external_min_trials"],
        config.DEFLATION_PRIOR["sr_var_prior"],
    )
    p7.register_trials([{"strategy": "registered", "family": "fam"}])
    assert list(p7._canonicalize_ledger()["strategy"]) == ["registered"]

    ledger.write_bytes(b'"unterminated\n')
    p7._append_ledger("scored", {"per_trade_sharpe": 0.2, "dsr": 0.3, "n": 4})
    assert list(p7._canonicalize_ledger()["strategy"]) == ["scored"]

    ledger.write_bytes(b'"unterminated\n')
    with pytest.raises(Exception):
        p7.cleanup_unscored_paper_cohorts({"c"})


def test_trial_stats_family_cohort_cap_variance_floor_and_grid(ledger: Path) -> None:
    rows = [
        {"strategy": "a", "family": "fam", "search_cohort_id": "old", "search_denominator": 5, "per_trade_sharpe": 1.0},
        {"strategy": "b", "family": "fam", "search_cohort_id": "old", "search_denominator": 7, "per_trade_sharpe": 3.0},
        {"strategy": "c", "family": "fam", "search_cohort_id": "current", "search_denominator": 4, "per_trade_sharpe": 100.0},
        {"strategy": "poison", "family": "other", "search_cohort_id": "x", "search_denominator": 10**12, "per_trade_sharpe": 5.0},
    ]
    p7._write_ledger(pd.DataFrame(rows))
    n, variance = p7._trial_stats(
        "fam",
        "new",
        registered_trials=2,
        generation_source="generated",
        search_cohort_id="current",
        declared_grid_size=9,
    )
    assert n == 11  # old max 7 + current max 4; family-local and current counted once
    assert variance == 2.0  # sample variance of prior-cohort Sharpes [1, 3]

    capped, _ = p7._trial_stats(None, "new", generation_source="generated")
    assert capped == p7._MAX_COHORT_DENOMINATOR + 11
    single_n, single_var = p7._trial_stats(
        "missing",
        "provided",
        generation_source="provided_series_statistic",
        preregistered_single_cohort=True,
    )
    assert single_n == 1
    assert single_var == config.DEFLATION_PRIOR["sr_var_prior"]


@pytest.mark.parametrize(
    ("generation_source", "preregistered", "registered", "grid", "expected"),
    [
        ("paper", False, 40, 1, 40),
        ("paper", False, None, 1, 10),
        ("paper", False, 0, 1, 10),
        ("generated", False, 3, 1, 25),
        ("paper", False, 4, 11, 11),
        ("paper", False, 20, 11, 20),
        ("provided_series_statistic", True, 7, 100, 7),
    ],
)
def test_missing_ledger_preserves_registered_floor_grid_and_singleton_semantics(
    ledger: Path,
    monkeypatch,
    generation_source: str,
    preregistered: bool,
    registered: int | None,
    grid: int,
    expected: int,
) -> None:
    monkeypatch.setattr(config, "DEFLATION_PRIOR", {
        "external_min_trials": 10,
        "generated_min_trials": 25,
        "sr_var_prior": 0.125,
        "min_scored_for_empirical_var": 3,
    })
    assert not ledger.exists()
    assert p7._trial_stats(
        "fam",
        "current",
        registered_trials=registered,
        generation_source=generation_source,
        preregistered_single_cohort=preregistered,
        declared_grid_size=grid,
    ) == (expected, 0.125)


def test_unreadable_ledger_still_applies_authoritative_registered_trials(
    ledger: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(config, "DEFLATION_PRIOR", {
        "external_min_trials": 10,
        "generated_min_trials": 25,
        "sr_var_prior": 0.25,
        "min_scored_for_empirical_var": 2,
    })
    ledger.mkdir()  # exists, but pandas cannot read a directory as a TSV ledger
    assert p7._trial_stats(
        "fam", "current", registered_trials=73, declared_grid_size=5
    ) == (73, 0.25)


def test_malformed_registered_trials_fails_consistently_with_or_without_ledger(
    ledger: Path,
) -> None:
    p7._write_ledger(pd.DataFrame([{"strategy": "existing", "family": "fam"}]))
    with pytest.raises(ValueError) as readable:
        p7._trial_stats("fam", "current", registered_trials="not-an-integer")

    ledger.unlink()
    with pytest.raises(ValueError) as missing:
        p7._trial_stats("fam", "current", registered_trials="not-an-integer")

    assert str(missing.value) == str(readable.value)


def test_concurrent_registration_has_no_lost_update(ledger: Path) -> None:
    barrier = threading.Barrier(9)
    errors: list[BaseException] = []

    def register(index: int) -> None:
        try:
            barrier.wait(5)
            p7.register_trials([{
                "strategy": f"s{index}",
                "family": "fam",
                "search_cohort_id": "cohort",
                "search_denominator": 8,
            }])
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=register, args=(i,), daemon=True) for i in range(8)]
    for thread in threads:
        thread.start()
    barrier.wait(5)
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert errors == []
    assert set(p7._canonicalize_ledger()["strategy"]) == {f"s{i}" for i in range(8)}


def test_second_process_rmw_keeps_disjoint_rows_and_monotonic_denominator(
    ledger: Path,
) -> None:
    p7.register_trials([{
        "strategy": "anchor",
        "family": "fam",
        "search_cohort_id": "cohort",
        "search_denominator": 50,
    }])
    context = multiprocessing.get_context("fork")
    start = context.Event()
    processes = [
        context.Process(target=_register_in_child, args=(str(ledger), start, index))
        for index in range(6)
    ]
    for process in processes:
        process.start()
    start.set()
    deadline = time.monotonic() + 15
    try:
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        exitcodes = [process.exitcode for process in processes]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        cleanup_deadline = time.monotonic() + 5
        for process in processes:
            process.join(max(0.0, cleanup_deadline - time.monotonic()))
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(1)
    assert exitcodes == [0] * len(processes)

    rows = p7._canonicalize_ledger().set_index("strategy")
    assert set(rows.index) == {"anchor", *(f"child-{index}" for index in range(6))}
    assert int(rows.loc["anchor", "search_denominator"]) == 50
    n_trials, _ = p7._trial_stats("fam", "current")
    assert n_trials >= 50


def test_nested_guard_and_baseexception_release(ledger: Path) -> None:
    completed = threading.Event()
    errors: list[BaseException] = []

    def nested() -> None:
        try:
            with p7._ledger_guard():
                p7.register_trials([{"strategy": "nested"}])
            try:
                with p7._ledger_guard():
                    raise _AbortLedger()
            except _AbortLedger:
                pass
            with p7._ledger_guard():
                completed.set()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=nested, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "P7 nested ledger acquisition deadlocked"
    assert errors == []
    assert completed.is_set()


def test_reader_observes_only_old_or_new_complete_ledger(
    ledger: Path, monkeypatch
) -> None:
    p7._write_ledger(pd.DataFrame([{"strategy": "old"}]))
    old = ledger.read_bytes()
    expected_new = _legacy_pandas_bytes(
        pd.DataFrame([{"strategy": "new"}]), ledger.parent
    )
    entered = threading.Event()
    release = threading.Event()
    real_replace = storage.os.replace

    def paused_replace(source, destination):
        entered.set()
        assert release.wait(5)
        return real_replace(source, destination)

    monkeypatch.setattr(storage.os, "replace", paused_replace)
    writer = threading.Thread(
        target=lambda: p7._write_ledger(pd.DataFrame([{"strategy": "new"}])),
        daemon=True,
    )
    writer.start()
    assert entered.wait(5)
    observations = {ledger.read_bytes() for _ in range(20)}
    assert observations == {old}
    release.set()
    writer.join(5)
    assert not writer.is_alive()
    assert ledger.read_bytes() == expected_new


def test_pre_replace_failure_preserves_old_bytes_and_raw_error(
    ledger: Path, monkeypatch
) -> None:
    p7._write_ledger(pd.DataFrame([{"strategy": "old"}]))
    old = ledger.read_bytes()
    failure = PermissionError("injected replace refusal")

    def fail_replace(_source, _destination):
        raise failure

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(PermissionError) as caught:
        p7._write_ledger(pd.DataFrame([{"strategy": "new"}]))
    assert caught.value is failure
    assert ledger.read_bytes() == old


def test_post_replace_failure_is_commit_uncertain_with_new_bytes_live(
    ledger: Path, monkeypatch
) -> None:
    p7._write_ledger(pd.DataFrame([{"strategy": "old"}]))
    new_frame = pd.DataFrame([{"strategy": "new"}])
    expected = _legacy_pandas_bytes(new_frame, ledger.parent)
    failure = OSError("injected directory fsync failure after commit")

    def fail_directory_fsync(_directory):
        raise failure

    monkeypatch.setattr(storage, "_directory_fsync", fail_directory_fsync)
    with pytest.raises(OSError) as caught:
        p7._write_ledger(new_frame)
    assert caught.value is failure
    # A post-rename failure is commit-uncertain: the operation raised, but the
    # new complete bytes are already live and must not be rolled back in place.
    assert ledger.read_bytes() == expected


def test_atomic_migration_intentionally_tightens_final_mode_to_owner_only(
    ledger: Path,
) -> None:
    ledger.write_text("legacy")
    ledger.chmod(0o644)
    p7._write_ledger(pd.DataFrame([{"strategy": "mode"}]))
    assert stat.S_IMODE(ledger.stat().st_mode) == 0o600


def test_holdout_lock_remains_semantic_exclusive_creation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "HOLDOUT_DIR", tmp_path / ".holdout")
    lock = p7._claim_holdout_lock("claim")
    lock.parent.mkdir(parents=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with pytest.raises(FileExistsError):
        os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
