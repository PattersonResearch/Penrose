"""Real W10 consumed-series capture through signed commons verification."""
from __future__ import annotations

import json
import re
import stat
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from penrose import commons, config
from penrose.brain import Claim
from penrose.commons_verify import verify_bundle
from penrose.corpus_publish import publish_bundle
from penrose.data.contract import DataBundle, Series
from penrose.failures import EngineInvariantError
from penrose.pipeline import p7_backtest, sandbox, stages
from penrose.pipeline.execution_cost import ResolvedCost
from penrose.pipeline.reproducibility import admit_bundle_series
from penrose.pipeline.run import _attach_reproduction_metadata
from penrose.pipeline.run_services import BacktestControl, BacktestResult
from penrose.publisher_keys import generate_publisher_keypair


MODULE_NAME = "w10_access_torture"
SERIES_NAMES = ("series_a", "series_b", "series_c", "series_d")
MODULE_SOURCE = """\
__module_id__ = "w10_access_torture"
__strategy_class__ = "w10_access_torture"

def run(bundle, claim, cost_frac):
    a = bundle.get("series_a").data
    b = bundle.series["series_b"].data
    c = dict(bundle.series.items())["series_c"].data
    d = next(x.data for x in bundle.series.values()
             if getattr(x, "name", None) == "series_d")
    net = (a + (2.0 * b) - c + (0.5 * d)) / 100.0
    positions = (a * 0.0) + 1.0
    return {
        "ok": True,
        "net": net,
        "positions": positions,
        "bars_per_year": 252.0,
        "n_trades": len(net),
    }

__auto_generated__ = True
"""


def _assert_symlink_free(path: Path) -> None:
    current = path.absolute()
    for candidate in (current, *current.parents):
        if candidate.exists():
            assert not stat.S_ISLNK(candidate.lstat().st_mode), candidate


def _layout(tmp_path: Path, monkeypatch) -> tuple[Path, dict]:
    root = tmp_path / "symlink-free-root"
    module_path = root / "modules" / "_auto" / MODULE_NAME / "impl.py"
    spec_path = root / "modules" / "_specs" / f"{MODULE_NAME}.yaml"
    module_path.parent.mkdir(parents=True)
    spec_path.parent.mkdir(parents=True)
    module_path.write_text(MODULE_SOURCE, encoding="utf-8")
    spec = {
        "claim_type": MODULE_NAME,
        "strategy_class": MODULE_NAME,
        "inputs": list(SERIES_NAMES),
    }
    spec_path.write_text(json.dumps(spec, sort_keys=True) + "\n", encoding="utf-8")
    _assert_symlink_free(module_path)
    monkeypatch.setattr(config, "MODULES", root / "modules")
    monkeypatch.setattr(config, "AUTO_MODULES", root / "modules" / "_auto")
    assert spec_path.is_file()
    return module_path, spec


def _bundle() -> DataBundle:
    index = pd.date_range("2020-01-01", periods=120, freq="D", tz="UTC")
    values = np.linspace(-0.02, 0.03, len(index), dtype="float64")
    return DataBundle(series={
        name: Series(
            name,
            pd.Series(values + (offset * 0.001), index=index, dtype="float64"),
            "deterministic-w10-fixture",
            "return",
        )
        for offset, name in enumerate(SERIES_NAMES)
    })


def _claim() -> Claim:
    claim = Claim(
        "w10-roundtrip-claim",
        "The deterministic four-series fixture survives the declared checks.",
        "fixed linear combination",
        "fixture",
        "daily",
        "w10-roundtrip",
        "deterministic fixture",
        "fixed",
        applicable_strategy_class=MODULE_NAME,
        source_type="generated_hypothesis",
        search_cohort_id="w10-roundtrip-cohort",
        search_denominator=1,
    )
    claim.resolved_claim_type = MODULE_NAME
    return claim


def _bundle_files(path: Path) -> dict[str, bytes]:
    return {
        item.relative_to(path).as_posix(): item.read_bytes()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def test_tracking_mapping_torture_paths_record_all_canonical_names():
    from penrose.sandbox_image.runner import _Bundle, _Series

    bundle = _Bundle()
    for name, item in _bundle().series.items():
        bundle.series[name] = _Series(item.data, item.provenance, name=name)

    a = bundle.get("series_a").data
    b = bundle.series["series_b"].data
    c = dict(bundle.series.items())["series_c"].data
    d = next(
        x.data for x in bundle.series.values()
        if getattr(x, "name", None) == "series_d"
    )
    assert len(a + b + c + d) == 120
    assert bundle.access_document()["reads"] == [
        {"requested_name": name, "resolved_key": name}
        for name in SERIES_NAMES
    ]


def test_real_w10_capture_reproduce_publish_verify_is_byte_identical(
    tmp_path: Path, monkeypatch,
):
    pytest.importorskip("cryptography")
    if not sandbox.docker_available():
        pytest.skip("real W10 round-trip requires an available local Docker daemon")
    if not sandbox.ensure_image():
        pytest.skip("real W10 round-trip requires the local Docker sandbox image")

    module_path, spec = _layout(tmp_path, monkeypatch)
    claim = _claim()

    # Test-only diagnostic hook: preserve the exact private invariant while the
    # public call below remains redacted and fingerprinted.
    bad_bundle = _bundle()
    bad_capture = admit_bundle_series(bad_bundle)
    bad_capture["series_a"] = {
        **bad_capture["series_a"],
        "raw_file_sha256": "0" * 64,
    }
    object.__setattr__(bad_bundle, "_reproduction_capture", bad_capture)
    with monkeypatch.context() as diagnostic:
        def reraise(message, *, detail=None):
            raise EngineInvariantError(message, audit_detail=detail)

        diagnostic.setattr(sandbox, "_engine_error", reraise)
        with pytest.raises(EngineInvariantError) as caught:
            sandbox.run_in_container(str(module_path), bad_bundle, claim, 0.0)
    assert isinstance(caught.value.audit_detail, EngineInvariantError)
    assert caught.value.audit_detail.audit_detail == (
        "A canonical sandbox input changed after admission."
    )
    public_error = sandbox.run_in_container(str(module_path), bad_bundle, claim, 0.0)
    assert re.fullmatch(
        r"engine_error: sandbox output validation failed "
        r"\[EngineInvariantError:[0-9a-f]{10}\]",
        public_error["reason"],
    )
    assert "canonical sandbox input" not in public_error["reason"]

    private_key, public_key = generate_publisher_keypair()
    public_path = tmp_path / "PUBLISHER_PUBKEY"
    public_path.write_text(public_key, encoding="ascii")
    published_paths: list[Path] = []
    verdict_bytes: list[bytes] = []

    for run_number in (1, 2):
        bundle = _bundle()
        capture = admit_bundle_series(bundle)
        result = sandbox.run_in_container(str(module_path), bundle, claim, 0.0)
        assert result.get("ok") is True, result
        assert result["_series_accesses"] == [
            {"requested_name": name, "resolved_key": name}
            for name in SERIES_NAMES
        ]
        assert result["_consumed_series"] == list(SERIES_NAMES)
        assert set(result["_consumed_series_hashes"]) == set(SERIES_NAMES)

        trial_stats: dict = {}
        backtest = p7_backtest.run_backtest(
            claim.claim_id,
            result["net"],
            result["positions"],
            result["bars_per_year"],
            log=False,
            family=MODULE_NAME,
            generation_source="generated",
            search_cohort_id=claim.search_cohort_id,
            search_denominator=claim.search_denominator,
            trial_stats_capture=trial_stats,
        )
        backtest["claim_type"] = MODULE_NAME
        decision = stages.p8_verdict(claim, backtest, {}, False)
        backtest_result = BacktestResult(
            BacktestControl.READY_FOR_VERDICT,
            module_result=result,
            backtest=backtest,
            family=MODULE_NAME,
            structured_family={"name": MODULE_NAME},
            is_auto=True,
            reproduction_capture=capture,
            consumed_series=tuple(result["_consumed_series"]),
            series_accesses=tuple(result["_series_accesses"]),
            declared_series=SERIES_NAMES,
            consumed_series_hashes=result["_consumed_series_hashes"],
            trial_stats=trial_stats,
            resolved_cost=ResolvedCost(
                0.0, {}, str(config.EXECUTION_COST_SCHEDULE["version"])
            ),
        )
        _attach_reproduction_metadata(
            decision=decision,
            claim=claim,
            module=SimpleNamespace(
                __file__=str(module_path),
                __module_id__=MODULE_NAME,
                __strategy_class__=MODULE_NAME,
            ),
            spec=spec,
            source=SimpleNamespace(),
            cost_frac=0.0,
            backtest_result=backtest_result,
            verdict_result=SimpleNamespace(holdout={}, synthetic=False),
            backtest=backtest,
        )
        assert decision.reproducibility == {"status": "available"}

        row = asdict(decision)
        for name in (
            "reproducibility", "data_manifest", "reproduction",
            "claim_spec", "claim_statement",
        ):
            row[name] = getattr(decision, name)
        row["spec"] = spec
        row["claim_type"] = MODULE_NAME
        row["strategy_family"] = MODULE_NAME
        row["data_provenance"] = {
            "datasets": list(SERIES_NAMES),
            "series_count": len(SERIES_NAMES),
        }
        decisions_path = tmp_path / f"decisions-{run_number}.jsonl"
        decisions_path.write_text(
            commons.canonical_json(row) + "\n",
            encoding="utf-8",
        )
        published = publish_bundle(
            decision.decision_id,
            decisions_path=decisions_path,
            output_root=tmp_path / f"published-{run_number}",
            private_key_pem=private_key,
            trusted_public_key_path=public_path,
        )
        bundle_path = Path(published["bundle"])
        verified = verify_bundle(
            bundle_path,
            expected_public_key_path=public_path,
        )
        assert verified["status"] == "PASS", verified
        assert verified["publisher_authenticated"] is False
        assert verified["verification_scope"] == "INTEGRITY_ONLY"
        assert verified["integrity_only"] is True
        assert all(check["status"] == "PASS" for check in verified["checks"])
        replay = next(
            check for check in verified["checks"]
            if check["check"] == "sandboxed_reproduction"
        )
        assert replay["detail"] == f"verdict byte-matches: {decision.verdict}"
        published_paths.append(bundle_path)
        verdict_bytes.append(decision.verdict.encode("utf-8"))

    assert verdict_bytes[0] == verdict_bytes[1]
    assert _bundle_files(published_paths[0]) == _bundle_files(published_paths[1])
