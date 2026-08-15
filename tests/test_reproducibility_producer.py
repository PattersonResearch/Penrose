"""Producer-side canonical admission invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from penrose.data.contract import DataBundle, Series
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.reproducibility import (
    admit_bundle_series,
    build_data_manifest,
    canonical_series_payload,
    series_from_canonical,
)
from penrose.pipeline.run import _attach_reproduction_metadata
from penrose.pipeline.run_services import BacktestControl, BacktestResult


def test_canonical_admission_preserves_order_timezone_dtype_missing_and_float_bits():
    index = pd.date_range(
        "2024-03-09 23:30", periods=4, freq="h", tz="America/New_York", name="observed_at",
    )
    source = pd.Series(
        [1.25, np.nan, -0.0, np.nextafter(1.0, 2.0)],
        index=index,
        dtype="float64",
        name="runtime_value",
    )
    payload_a, document_a = canonical_series_payload("edge", source)
    payload_b, document_b = canonical_series_payload("edge", source.copy())
    assert payload_a == payload_b
    assert document_a == document_b

    rebuilt = series_from_canonical(payload_a)
    assert rebuilt.index.equals(source.index)
    assert str(rebuilt.index.tz) == "America/New_York"
    assert str(rebuilt.index.dtype) == str(source.index.dtype)
    assert rebuilt.index.name == source.index.name
    assert rebuilt.dtype == source.dtype
    assert rebuilt.name == source.name
    assert np.isnan(rebuilt.iloc[1])
    assert np.signbit(rebuilt.iloc[2])
    assert rebuilt.iloc[3].hex() == float(source.iloc[3]).hex()


def test_admitted_bundle_and_persisted_snapshot_are_the_same_canonical_document():
    source = pd.Series(
        [0.1, np.nan, 0.3],
        index=pd.date_range("2024-01-01", periods=3, tz="UTC"),
        dtype="float64",
    )
    bundle = DataBundle(series={
        "returns": Series("returns", source, "unit-catalog", "return", note="no transform"),
    })
    capture = admit_bundle_series(bundle)
    entry = capture["returns"]
    raw = Path(entry["path"]).read_bytes()
    document = json.loads(raw)

    assert hashlib.sha256(raw).hexdigest() == entry["raw_file_sha256"]
    assert document["observations"] == json.loads(
        canonical_series_payload("returns", bundle.series["returns"].data)[0]
    )["observations"]
    replayed = series_from_canonical(document)
    pd.testing.assert_series_equal(bundle.series["returns"].data, replayed)


def test_persisted_manifest_and_reproduction_include_only_consumed_capture(
    tmp_path, monkeypatch,
):
    index = pd.date_range("2024-01-01", periods=3, tz="UTC")
    bundle = DataBundle(series={
        name: Series(name, pd.Series([0.1, 0.2, 0.3], index=index), "unit", "return")
        for name in ("consumed", "admitted_only_a", "admitted_only_b")
    })
    capture = admit_bundle_series(bundle)
    assert set(capture) == {"consumed", "admitted_only_a", "admitted_only_b"}

    module_path = tmp_path / "module.py"
    module_path.write_text("def run(bundle, claim, cost_frac):\n    return {'ok': True}\n")
    decision = SimpleNamespace()
    backtest_result = BacktestResult(
        BacktestControl.READY_FOR_VERDICT,
        module_result={"ok": True},
        backtest={"parameter_fragility": {"ran": True}},
        family="unit",
        structured_family={"name": "unit"},
        reproduction_capture=capture,
        consumed_series=("consumed",),
        trusted_parent_accesses=({
            "requested_name": "consumed", "resolved_key": "consumed",
        },),
        trial_stats={"n_trials": 1},
        resolved_cost=ResolvedCost(0.0, {}, "test-schedule"),
    )

    def fake_reproduction(*, manifest, **_kwargs):
        return {
            "inputs": [
                {"name": item["name"], "path": f"inputs/{item['name']}.series.json"}
                for item in manifest["series"]
            ]
        }

    from penrose.pipeline import run as runmod
    monkeypatch.setattr(runmod.reproducibility, "build_reproduction", fake_reproduction)
    _attach_reproduction_metadata(
        decision=decision,
        claim=SimpleNamespace(statement="unit claim"),
        module=SimpleNamespace(__file__=str(module_path)),
        spec={"claim_type": "formulaic_signal"},
        source=SimpleNamespace(),
        cost_frac=0.0,
        backtest_result=backtest_result,
        verdict_result=SimpleNamespace(holdout={}, synthetic=False),
        backtest=backtest_result.backtest,
    )

    assert decision.reproducibility == {"status": "available"}
    manifest_names = [item["name"] for item in decision.data_manifest["series"]]
    reproduction_names = [item["name"] for item in decision.reproduction["inputs"]]
    assert manifest_names == reproduction_names == ["consumed"]


@pytest.mark.parametrize("partial", [False, True])
def test_missing_or_partial_runner_capture_preserves_decision_and_fails_soft(
    tmp_path, partial,
):
    index = pd.date_range("2024-01-01", periods=3, tz="UTC")
    bundle = DataBundle(series={
        name: Series(name, pd.Series([0.1, 0.2, 0.3], index=index), "unit", "return")
        for name in ("series_a", "series_b")
    })
    capture = admit_bundle_series(bundle)
    module_path = tmp_path / "module.py"
    module_path.write_text("def run(bundle, claim, cost_frac):\n    return {'ok': True}\n")
    accesses = ({
        "requested_name": "series_a", "resolved_key": "series_a",
    },) if partial else ()
    hashes = {"series_a": capture["series_a"]["raw_file_sha256"]} if partial else {}
    decision = SimpleNamespace(verdict="watch")
    backtest_result = BacktestResult(
        BacktestControl.READY_FOR_VERDICT,
        module_result={"ok": True},
        backtest={},
        family="unit",
        structured_family={"name": "unit"},
        is_auto=True,
        reproduction_capture=capture,
        consumed_series=("series_a", "series_b"),
        series_accesses=accesses,
        consumed_series_hashes=hashes,
        trial_stats={"n_trials": 1},
        resolved_cost=ResolvedCost(0.0, {}, "test-schedule"),
    )

    _attach_reproduction_metadata(
        decision=decision,
        claim=SimpleNamespace(statement="unit claim"),
        module=SimpleNamespace(__file__=str(module_path)),
        spec={"claim_type": "formulaic_signal"},
        source=SimpleNamespace(),
        cost_frac=0.0,
        backtest_result=backtest_result,
        verdict_result=SimpleNamespace(holdout={}, synthetic=False),
        backtest={},
    )

    assert decision.verdict == "watch"
    assert decision.reproducibility == {
        "status": "unavailable",
        "reason": "series_access_not_captured",
    }
    assert not hasattr(decision, "data_manifest")
    assert not hasattr(decision, "reproduction")


def test_manifest_refuses_consumed_series_missing_from_admission_capture():
    with pytest.raises(
        ValueError,
        match="consumed series were not captured at admission: \\['missing'\\]",
    ):
        build_data_manifest({"captured": {"name": "captured"}}, ["missing"])


def test_scored_small_set_overrides_stale_unavailable_and_is_publishable(
    tmp_path, monkeypatch,
):
    index = pd.date_range("2024-01-01", periods=3, tz="UTC")
    names = ("equity_spy", "us_tbill_3m", "admitted_but_unread")
    bundle = DataBundle(series={
        name: Series(name, pd.Series([0.1, 0.2, 0.3], index=index), "unit", "return")
        for name in names
    })
    capture = admit_bundle_series(bundle)
    consumed = ("equity_spy", "us_tbill_3m")
    accesses = tuple(
        {"requested_name": name, "resolved_key": name} for name in consumed
    )
    hashes = {
        name: capture[name]["raw_file_sha256"] for name in consumed
    }
    module_path = tmp_path / "module.py"
    module_path.write_text("def run(bundle, claim, cost_frac):\n    return {'ok': True}\n")
    decision = SimpleNamespace(
        verdict="watch",
        reproducibility={
            "status": "unavailable", "reason": "series_access_not_captured",
        },
        data_manifest={"stale": True},
        reproduction={"stale": True},
    )
    backtest_result = BacktestResult(
        BacktestControl.READY_FOR_VERDICT,
        module_result={"ok": True},
        backtest={},
        family="unit",
        structured_family={"name": "unit"},
        is_auto=True,
        reproduction_capture=capture,
        consumed_series=consumed,
        series_accesses=accesses,
        consumed_series_hashes=hashes,
        trial_stats={"n_trials": 1},
        resolved_cost=ResolvedCost(0.0, {}, "test-schedule"),
    )

    def fake_reproduction(*, manifest, **_kwargs):
        return {
            "inputs": [
                {"name": item["name"], "path": f"inputs/{item['name']}.series.json"}
                for item in manifest["series"]
            ]
        }

    from penrose import corpus_publish
    from penrose.pipeline import run as runmod
    monkeypatch.setattr(runmod.reproducibility, "build_reproduction", fake_reproduction)
    _attach_reproduction_metadata(
        decision=decision,
        claim=SimpleNamespace(statement="unit claim"),
        module=SimpleNamespace(__file__=str(module_path)),
        spec={"claim_type": "formulaic_signal"},
        source=SimpleNamespace(),
        cost_frac=0.0,
        backtest_result=backtest_result,
        verdict_result=SimpleNamespace(holdout={}, synthetic=False),
        backtest={},
    )

    assert decision.reproducibility == {"status": "available"}
    assert [row["name"] for row in decision.data_manifest["series"]] == list(consumed)
    assert "admitted_but_unread" not in {
        row["name"] for row in decision.data_manifest["series"]
    }
    corpus_publish._require_complete_capture(vars(decision))
