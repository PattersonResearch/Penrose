from __future__ import annotations

import hashlib
import json
import re
import stat
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from penrose.brain import Claim
from penrose.data.contract import DataBundle


def _claim():
    return Claim("sandbox-w10", "sandbox claim", "", "", "", "unit", "span", "")


def _assert_redacted_validation_error(result: dict) -> None:
    assert result["ok"] is False
    assert re.fullmatch(
        r"engine_error: sandbox output validation failed"
        r"(?: \[EngineInvariantError:[0-9a-f]{10}\])?",
        result["reason"],
    )


def _module(tmp_path: Path, source: str = "def run(*args):\n    return {'ok': False}\n") -> Path:
    directory = tmp_path / "extension"
    directory.mkdir(exist_ok=True)
    path = directory / "impl.py"
    path.write_text(source)
    return path


def _mount_source(command: list[str], destination: str) -> Path:
    for item in command:
        if isinstance(item, str) and f"dst={destination}" in item:
            fields = dict(field.split("=", 1) for field in item.split(",") if "=" in field)
            return Path(fields["src"])
    raise AssertionError(f"mount missing: {destination}")


def _write_series(path: Path, values=(0.1, -0.2, 0.3)) -> None:
    rows = ["t,v"]
    rows.extend(f"2024-01-{index + 1:02d},{value}" for index, value in enumerate(values))
    path.write_text("\n".join(rows) + "\n")


def _write_valid_output(
    command: list[str], *, frame: bool = False, reads: list[dict[str, str]] | None = None,
) -> None:
    output = _mount_source(command, "/work/out")
    emitted = ["net", "positions"]
    _write_series(output / "net.csv")
    _write_series(output / "positions.csv", (1, 0, -1))
    if frame:
        emitted.append("wf_frame")
        (output / "wf_frame.csv").write_text(
            "signal,fut_rv,iv\n1.0,0.2,0.1\n2.0,0.3,0.2\n"
        )
    (output / "result.json").write_text(json.dumps({
        "ok": True,
        "bars_per_year": 365.0,
        "n_trades": 3,
        "outputs": emitted,
    }))
    (output / "access.json").write_text(json.dumps({
        "schema_version": 1,
        "reads": reads or [],
    }))


def _configure_fake_docker(monkeypatch, tmp_path: Path, fake_run) -> None:
    from penrose.pipeline import sandbox

    monkeypatch.setattr(sandbox, "_WORK_ROOT", tmp_path / "sandbox-work")
    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox, "ensure_image", lambda: True)
    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)


def _runner_bundle(*names: str):
    from penrose.sandbox_image.runner import _Bundle, _Series

    index = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True)
    bundle = _Bundle()
    for offset, name in enumerate(names):
        data = pd.Series([1.0 + offset, 2.0 + offset, 3.0 + offset], index=index)
        bundle.series[name] = _Series(data, "test", name=name)
    return bundle


def test_runner_output_row_cap_rejects_before_writing(tmp_path, monkeypatch):
    from penrose.sandbox_image import runner

    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    index = pd.date_range("2024-01-01", periods=10_001, freq="min", tz="UTC")
    result = {"net": pd.Series(0.0, index=index)}

    with pytest.raises(
        runner.OutputContractViolation,
        match=r"output series 'net': 10001 rows exceeds cap 10000.*runaway/Cartesian",
    ):
        runner._validated_outputs(result, max_input_len=3)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("carrier", ["target_position", "executed_position", "fill_ledger"])
def test_runner_new_carrier_row_cap_matches_existing_outputs(
    carrier, tmp_path, monkeypatch
):
    from penrose.sandbox_image import runner

    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    index = pd.date_range("2024-01-01", periods=10_001, freq="min", tz="UTC")
    value = (
        pd.DataFrame({"trade_id": [f"t-{i}" for i in range(len(index))]})
        if carrier == "fill_ledger"
        else pd.Series(0.0, index=index)
    )

    with pytest.raises(
        runner.OutputContractViolation,
        match=rf"output (?:series|frame) '{carrier}': 10001 rows exceeds cap 10000",
    ):
        runner._validated_outputs({carrier: value}, max_input_len=3)

    assert list(tmp_path.iterdir()) == []


def test_runner_normal_output_is_validated_and_written(tmp_path, monkeypatch):
    from penrose.sandbox_image import runner

    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    result = {
        "net": pd.Series([0.0, 0.1, -0.1], index=index),
        "positions": pd.Series([0.0, 1.0, -1.0], index=index),
    }

    validated = runner._validated_outputs(result, max_input_len=3)
    for name, series in validated.items():
        runner._write_series(name, series)

    assert (tmp_path / "net.csv").read_text().splitlines() == [
        "t,v",
        "2024-01-01 00:00:00+00:00,0.0",
        "2024-01-02 00:00:00+00:00,0.1",
        "2024-01-03 00:00:00+00:00,-0.1",
    ]
    assert (tmp_path / "positions.csv").is_file()


def test_runner_validates_and_writes_dark_typed_carriers(tmp_path, monkeypatch):
    from penrose.sandbox_image import runner

    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    result = {
        "target_position": pd.DataFrame(
            {"asset_b": [0.0, 1.0, -1.0], "asset_a": [1.0, 0.0, 1.0]},
            index=index,
        ),
        "executed_position": pd.Series([0.0, 0.0, 1.0], index=index),
        "fill_ledger": pd.DataFrame(
            {
                "trade_id": ["t-1"],
                "fill_time": ["2024-01-02T00:00:00+00:00"],
            }
        ),
        "execution_report": {
            "schema_version": 1,
            "strategy_shape": "bar_close_matrix",
        },
    }

    validated = runner._validated_outputs(result, max_input_len=3)
    runner._write_position_carrier("target_position", validated["target_position"])
    runner._write_position_carrier("executed_position", validated["executed_position"])
    runner._write_fill_ledger(validated["fill_ledger"])
    runner._write_execution_report(validated["execution_report"])

    assert (tmp_path / "target_position.csv").read_text().splitlines()[0] == (
        "t,asset_b,asset_a"
    )
    assert (tmp_path / "executed_position.csv").read_text().splitlines()[0] == "t,v"
    assert (tmp_path / "fill_ledger.csv").read_text().splitlines()[0] == (
        "trade_id,fill_time"
    )
    assert (tmp_path / "execution_report.json").read_bytes() == (
        b'{"schema_version":1,"strategy_shape":"bar_close_matrix"}'
    )


def test_runner_execution_report_uses_json_size_cap(monkeypatch):
    from penrose.sandbox_image import runner

    monkeypatch.setattr(runner, "MAX_JSON_BYTES", 32)

    with pytest.raises(
        runner.OutputContractViolation,
        match=r"output 'execution_report': .* bytes exceeds cap 32",
    ):
        runner._validated_outputs(
            {"execution_report": {"schema_version": 1, "padding": "x" * 100}},
            max_input_len=1,
        )


@pytest.mark.parametrize(
    ("series", "message"),
    [
        (
            pd.Series(
                [0.0, float("inf")],
                index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
            ),
            "values must all be finite numbers",
        ),
        (
            pd.Series(
                [0.0, 0.1],
                index=pd.to_datetime(["2024-01-01", "2024-01-01"], utc=True),
            ),
            "index must be unique",
        ),
        (
            pd.Series(
                [0.0, 0.1],
                index=pd.to_datetime(["2024-01-02", "2024-01-01"], utc=True),
            ),
            "index must be monotonically increasing",
        ),
    ],
)
def test_runner_rejects_nonfinite_or_malformed_series_before_writing(
    series, message, tmp_path, monkeypatch,
):
    from penrose.sandbox_image import runner

    monkeypatch.setattr(runner, "OUTPUT", tmp_path)

    with pytest.raises(runner.OutputContractViolation, match=message):
        runner._validated_outputs({"net": series}, max_input_len=2)

    assert list(tmp_path.iterdir()) == []


def _validate_runner_access(
    tmp_path: Path,
    runner_bundle,
    mounted_names: set[str],
    *,
    captured_names: set[str] | None = None,
    expected_hashes: dict[str, str] | None = None,
):
    from penrose.pipeline import sandbox

    output = tmp_path / "runner-output"
    output.mkdir()
    payload = json.dumps(
        runner_bundle.access_document(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    (output / "access.json").write_bytes(payload)
    capture = {}
    for name in sorted(mounted_names if captured_names is None else captured_names):
        source = tmp_path / f"{name}.series.json"
        source_payload = f"canonical:{name}\n".encode("utf-8")
        source.write_bytes(source_payload)
        capture[name] = {
            "format": "penrose.series.v1",
            "path": str(source),
            "raw_file_sha256": (expected_hashes or {}).get(
                name, hashlib.sha256(source_payload).hexdigest()
            ),
            "series_merkle_root": hashlib.sha256(b"merkle:" + source_payload).hexdigest(),
        }
    parent_bundle = SimpleNamespace(_reproduction_capture=capture)
    return sandbox._validate_initial_access(
        output,
        {"access.json": len(payload)},
        bundle=parent_bundle,
        mounted_names=mounted_names,
    )


def test_runner_series_getitem_records_consumption_and_passes_parent_validation(tmp_path):
    bundle = _runner_bundle("equity_spy")

    assert bundle.series["equity_spy"].available is True

    reads, hashes, unavailable_reason = _validate_runner_access(
        tmp_path, bundle, {"equity_spy"}
    )
    assert reads == [{"requested_name": "equity_spy", "resolved_key": "equity_spy"}]
    assert set(hashes) == {"equity_spy"}
    assert unavailable_reason is None


def test_runner_mounted_series_missing_from_parent_capture_is_soft(tmp_path):
    bundle = _runner_bundle("equity_spy")
    assert bundle.series["equity_spy"].available is True

    reads, hashes, unavailable_reason = _validate_runner_access(
        tmp_path,
        bundle,
        {"equity_spy"},
        captured_names=set(),
    )

    assert reads == [{"requested_name": "equity_spy", "resolved_key": "equity_spy"}]
    assert hashes == {}
    assert unavailable_reason == "series_access_not_captured"


def test_runner_unmounted_consumed_series_remains_a_hard_invariant(tmp_path):
    from penrose.failures import EngineInvariantError

    bundle = _runner_bundle("not_mounted")
    assert bundle.series["not_mounted"].available is True

    with pytest.raises(
        EngineInvariantError,
        match="Sandbox access metadata referenced an unmounted series",
    ):
        _validate_runner_access(tmp_path, bundle, {"equity_spy"})


def test_runner_consumed_capture_hash_mismatch_remains_a_hard_invariant(tmp_path):
    from penrose.failures import EngineInvariantError

    bundle = _runner_bundle("equity_spy")
    assert bundle.series["equity_spy"].available is True

    with pytest.raises(
        EngineInvariantError,
        match="A consumed admission capture hash did not match",
    ):
        _validate_runner_access(
            tmp_path,
            bundle,
            {"equity_spy"},
            expected_hashes={"equity_spy": "0" * 64},
        )


def test_runner_series_items_records_every_value_read():
    bundle = _runner_bundle("equity_spy", "rates_fed")

    assert [name for name, _series in bundle.series.items()] == ["equity_spy", "rates_fed"]

    assert bundle.access_document()["reads"] == [
        {"requested_name": "equity_spy", "resolved_key": "equity_spy"},
        {"requested_name": "rates_fed", "resolved_key": "rates_fed"},
    ]


def test_runner_series_mapping_get_and_values_record_value_reads():
    bundle = _runner_bundle("equity_spy", "rates_fed")

    assert bundle.series.get("equity_spy").available is True
    assert len(list(bundle.series.values())) == 2

    assert {row["resolved_key"] for row in bundle.access_document()["reads"]} == {
        "equity_spy",
        "rates_fed",
    }


def test_runner_key_only_introspection_records_nothing_and_is_soft(tmp_path):
    bundle = _runner_bundle("equity_spy")

    assert list(bundle.series) == ["equity_spy"]
    assert list(bundle.series.keys()) == ["equity_spy"]
    assert "equity_spy" in bundle.series
    assert bundle.access_document()["reads"] == []
    reads, hashes, unavailable_reason = _validate_runner_access(
        tmp_path, bundle, {"equity_spy"}
    )
    assert reads == []
    assert hashes == {}
    assert unavailable_reason is None


def test_runner_bundle_get_preserves_alias_access_mapping():
    from penrose.sandbox_image.runner import _Bundle, _Series

    value = _Series(pd.Series([1.0]), "test")
    bundle = _Bundle()
    bundle.series["us_equity_spy"] = value

    assert bundle.get("us-equity-SPY") is value
    assert bundle.access_document()["reads"] == [
        {"requested_name": "us-equity-SPY", "resolved_key": "us_equity_spy"}
    ]


def test_runner_getitem_reduced_bundle_replay_is_byte_identical():
    def execute(names: tuple[str, ...]) -> tuple[bytes, bytes, bytes]:
        bundle = _runner_bundle(*names)
        source = bundle.series["equity_spy"].data
        net = source.pct_change().fillna(0.0)
        positions = pd.Series(1.0, index=source.index)
        access = json.dumps(
            bundle.access_document(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return (
            access,
            net.to_csv(lineterminator="\n").encode("utf-8"),
            positions.to_csv(lineterminator="\n").encode("utf-8"),
        )

    adjudication = execute(("equity_spy", "unused_series"))
    reduced_replay_a = execute(("equity_spy",))
    reduced_replay_b = execute(("equity_spy",))

    assert adjudication == reduced_replay_a == reduced_replay_b


def test_engine_invariant_redaction_keeps_stable_class_fingerprint_only():
    from penrose.failures import EngineInvariantError
    from penrose.pipeline import sandbox

    first = sandbox._engine_error(
        "sandbox output validation failed",
        detail=EngineInvariantError("capture mismatch at /private/secret/one.json"),
    )
    repeated = sandbox._engine_error(
        "sandbox output validation failed",
        detail=EngineInvariantError("capture mismatch at /private/secret/two.json"),
    )
    other = sandbox._engine_error(
        "sandbox output validation failed",
        detail=EngineInvariantError("access metadata was malformed"),
    )

    pattern = (
        r"engine_error: sandbox output validation failed "
        r"\[EngineInvariantError:([0-9a-f]{10})\]"
    )
    first_match = re.fullmatch(pattern, first["reason"])
    repeated_match = re.fullmatch(pattern, repeated["reason"])
    other_match = re.fullmatch(pattern, other["reason"])
    assert first_match and repeated_match and other_match
    assert first_match.group(1) == repeated_match.group(1)
    assert first_match.group(1) != other_match.group(1)
    assert "/private/" not in first["reason"]


def test_static_image_is_digest_pinned_hash_locked_and_content_addressed():
    from penrose.pipeline import sandbox

    dockerfile = (sandbox._IMAGE_CONTEXT / "Dockerfile").read_text()
    lock = (sandbox._IMAGE_CONTEXT / "requirements.lock").read_text()

    assert re.search(r"^FROM python:3\.11\.15-slim-bookworm@sha256:[0-9a-f]{64}$", dockerfile, re.M)
    assert "--require-hashes" in dockerfile
    assert "USER 65532:65532" in dockerfile
    assert all("==" in line for line in lock.splitlines() if line and not line.startswith(("#", " ")))
    assert lock.count("--hash=sha256:") >= 8
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", sandbox.SANDBOX_DEFINITION_DIGEST)
    assert sandbox.SANDBOX_DEFINITION_DIGEST.split(":", 1)[1][:20] in sandbox.IMAGE
    receipt = sandbox.image_capability_receipt(image_id="sha256:" + "a" * 64)
    assert receipt["definition_digest"] == sandbox.SANDBOX_DEFINITION_DIGEST
    assert receipt["docker_image_id"] == "sha256:" + "a" * 64


def test_runtime_image_build_uses_only_static_context_and_matching_label(monkeypatch):
    from penrose.pipeline import sandbox

    image = {
        "Id": "sha256:" + "b" * 64,
        "Config": {"Labels": {sandbox._IMAGE_LABEL: sandbox.SANDBOX_DEFINITION_DIGEST}},
    }
    inspections = iter([None, image])
    commands = []
    monkeypatch.setattr(sandbox, "_inspect_image", lambda: next(inspections))
    monkeypatch.setattr(
        sandbox.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )

    assert sandbox.ensure_image() is True
    build = commands[0]
    assert build[:3] == ["docker", "build", "--pull=false"]
    assert build[-1] == str(sandbox._BUILD_CONTEXT)
    assert build[build.index("--file") + 1] == str(sandbox._IMAGE_CONTEXT / "Dockerfile")
    assert sandbox._BUILT_IMAGE_ID == image["Id"]


def test_hardened_argv_always_contains_every_confinement_control(tmp_path):
    from penrose.pipeline import sandbox

    command = sandbox.build_run_argv(tmp_path, container_name="penrose-test", timeout=30)
    required = {
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges=true",
        "--user=65532:65532",
        "--pids-limit=64",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1.0",
        "--ulimit=nofile=64:64",
        "--ulimit=fsize=33554432:33554432",
        "--ulimit=core=0:0",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
    }
    assert required.issubset(command)
    assert any(item.startswith("--ulimit=cpu=") for item in command)
    assert not any("docker.sock" in item for item in command)
    assert not any(item == "--device" or item.startswith("--device=") for item in command)
    mounts = [item for item in command if isinstance(item, str) and item.startswith("type=bind,")]
    assert len(mounts) == 3
    assert all("readonly" in item for item in mounts if "dst=/work/in" in item or "dst=/mod" in item)
    assert all("readonly" not in item for item in mounts if "dst=/work/out" in item)
    env = [item for item in command if item.startswith("--env=")]
    assert env == [
        "--env=PENROSE_SANDBOX=1",
        "--env=HOME=/nonexistent",
        "--env=PYTHONHASHSEED=0",
    ]


def test_valid_output_preserves_scientific_carrier_types_and_receipts(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        output = _mount_source(command, "/work/out")
        assert stat.S_IMODE(output.stat().st_mode) == 0o555
        assert {path.name for path in output.iterdir()} == sandbox._ALLOWED_OUTPUT_FILES
        assert all(path.stat().st_size == 0 for path in output.iterdir())
        _write_valid_output(command, frame=True)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    monkeypatch.setattr(sandbox, "_BUILT_IMAGE_ID", "sha256:" + "c" * 64)
    module = _module(tmp_path)
    result = sandbox.run_in_container(str(module), DataBundle(), _claim(), 0.0)

    assert result["ok"] is True
    assert isinstance(result["net"], pd.Series)
    assert isinstance(result["net"].index, pd.DatetimeIndex)
    assert result["net"].dtype == "float64"
    assert isinstance(result["wf_frame"], pd.DataFrame)
    assert result["_sandbox"]["docker_image_id"] == "sha256:" + "c" * 64
    assert str(module.parent) not in " ".join(commands[0])
    assert not _mount_source(commands[0], "/work/in").parent.exists()


def test_typed_carriers_cross_boundary_as_host_validated_objects(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    def fake_run(command, **kwargs):
        _write_valid_output(command)
        output = _mount_source(command, "/work/out")
        _write_series(output / "target_position.csv", (0.0, 1.0, -1.0))
        (output / "executed_position.csv").write_text(
            "t,asset_b,asset_a\n"
            "2024-01-01,0,1\n"
            "2024-01-02,1,0\n"
            "2024-01-03,-1,1\n"
        )
        (output / "fill_ledger.csv").write_text(
            "trade_id,fill_time\nt-1,2024-01-02T00:00:00+00:00\n"
        )
        (output / "execution_report.json").write_text(
            '{"schema_version":1,"strategy_shape":"bar_close_matrix"}'
        )
        metadata = json.loads((output / "result.json").read_text())
        metadata["outputs"].extend(
            [
                "target_position",
                "executed_position",
                "fill_ledger",
                "execution_report",
            ]
        )
        (output / "result.json").write_text(json.dumps(metadata))
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    result = sandbox.run_in_container(
        str(_module(tmp_path)), DataBundle(), _claim(), 0.0
    )

    assert result["ok"] is True
    assert "net" in result and "positions" in result
    assert isinstance(result["target_position"], pd.Series)
    assert isinstance(result["executed_position"], pd.DataFrame)
    assert list(result["executed_position"].columns) == ["asset_b", "asset_a"]
    assert isinstance(result["fill_ledger"], pd.DataFrame)
    assert result["execution_report"] == {
        "schema_version": 1,
        "strategy_shape": "bar_close_matrix",
    }


def test_initial_mounted_capture_gap_preserves_verdict_and_disables_reproduction(
    tmp_path, monkeypatch,
):
    from penrose.data.contract import Series
    from penrose.pipeline import sandbox
    from penrose.pipeline.reproducibility import admit_bundle_series
    from penrose.pipeline.run import _attach_reproduction_metadata
    from penrose.pipeline.run_services.backtest import BacktestControl, BacktestResult
    from penrose.pipeline.execution_cost import ResolvedCost

    index = pd.date_range("2024-01-01", periods=3, tz="UTC")
    bundle = DataBundle(series={
        "equity_spy": Series(
            "equity_spy",
            pd.Series([0.01, -0.02, 0.03], index=index),
            "unit",
            "return",
        )
    })
    capture = admit_bundle_series(bundle)
    assert set(capture) == {"equity_spy"}
    object.__setattr__(bundle, "_reproduction_capture", {})

    def fake_run(command, **kwargs):
        _write_valid_output(command, reads=[{
            "requested_name": "equity_spy",
            "resolved_key": "equity_spy",
        }])
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    module_path = _module(tmp_path)
    claim = _claim()
    result = sandbox.run_in_container(str(module_path), bundle, claim, 0.0)

    assert result["ok"] is True
    assert result["_consumed_series"] == ["equity_spy"]
    assert result["_consumed_series_hashes"] == {}
    assert result["_reproducibility_unavailable_reason"] == (
        "series_access_not_captured"
    )
    assert "engine_error" not in str(result)
    assert result.get("needs_review") is not True

    decision = SimpleNamespace(verdict="watch")
    backtest_result = BacktestResult(
        BacktestControl.READY_FOR_VERDICT,
        module_result=result,
        backtest={},
        family="unit",
        structured_family={"name": "unit"},
        is_auto=True,
        reproduction_capture={},
        consumed_series=("equity_spy",),
        series_accesses=tuple(result["_series_accesses"]),
        consumed_series_hashes=result["_consumed_series_hashes"],
        reproducibility_unavailable_reason=result[
            "_reproducibility_unavailable_reason"
        ],
        trial_stats={"n_trials": 1},
        resolved_cost=ResolvedCost(0.0, {}, "test-schedule"),
    )
    _attach_reproduction_metadata(
        decision=decision,
        claim=claim,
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


def test_each_execution_uses_a_distinct_fresh_directory(tmp_path, monkeypatch):
    works = []

    def fake_run(command, **kwargs):
        work = _mount_source(command, "/work/out").parent
        works.append(work)
        _write_valid_output(command)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    from penrose.pipeline import sandbox

    module = _module(tmp_path)
    assert sandbox.run_in_container(str(module), DataBundle(), _claim(), 0)["ok"]
    assert sandbox.run_in_container(str(module), DataBundle(), _claim(), 0)["ok"]
    assert works[0] != works[1]
    assert all(not work.exists() for work in works)


@pytest.mark.parametrize(
    "name,source,stderr",
    [
        ("network_access", "import socket\nsocket.create_connection(('example.com', 80))\n", "network denied"),
        ("secret_env_read", "import os\nprint(os.environ.get('API_KEY'))\n", "API_KEY=super-secret-value"),
        ("host_file_read", "print(open('/etc/passwd').read())\n", "path=/etc/passwd"),
        ("fork_bomb", "import os\nwhile True: os.fork()\n", "process limit"),
        ("dependency_install", "import subprocess\nsubprocess.run(['pip','install','evil'])\n", "network denied"),
    ],
)
def test_malicious_runtime_attempts_are_contained_by_argv_and_fail_closed(
    name, source, stderr, tmp_path, monkeypatch
):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1, stderr=stderr)

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    from penrose.pipeline import sandbox

    result = sandbox.run_in_container(str(_module(tmp_path, source)), DataBundle(), _claim(), 0)
    assert result["ok"] is False
    assert result["reason"].startswith("engine_error: sandbox run failed")
    assert "super-secret-value" not in result["reason"]
    assert "/etc/passwd" not in result["reason"]
    command = commands[0]
    assert "--network=none" in command
    assert "--read-only" in command
    assert "--pids-limit=64" in command
    assert "--cap-drop=ALL" in command


def test_huge_output_is_rejected_before_parsing(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    def fake_run(command, **kwargs):
        output = _mount_source(command, "/work/out")
        (output / "result.json").write_text("x" * 40)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    monkeypatch.setattr(sandbox, "MAX_OUTPUT_TOTAL_BYTES", 32)
    result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    _assert_redacted_validation_error(result)


@pytest.mark.parametrize("oversized_name", ["net", "target_position"])
def test_oversized_new_carrier_is_rejected_like_oversized_net(
    oversized_name, tmp_path, monkeypatch
):
    from penrose.pipeline import sandbox

    def fake_run(command, **kwargs):
        _write_valid_output(command)
        output = _mount_source(command, "/work/out")
        if oversized_name == "target_position":
            metadata = json.loads((output / "result.json").read_text())
            metadata["outputs"].append("target_position")
            (output / "result.json").write_text(json.dumps(metadata))
        (output / f"{oversized_name}.csv").write_bytes(b"x" * 257)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    monkeypatch.setattr(sandbox, "MAX_OUTPUT_FILE_BYTES", 256)

    result = sandbox.run_in_container(
        str(_module(tmp_path)), DataBundle(), _claim(), 0.0
    )

    _assert_redacted_validation_error(result)


def test_execution_report_uses_host_json_size_cap(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    def fake_run(command, **kwargs):
        _write_valid_output(command)
        output = _mount_source(command, "/work/out")
        (output / "execution_report.json").write_text(
            json.dumps({"schema_version": 1, "padding": "x" * 100})
        )
        metadata = json.loads((output / "result.json").read_text())
        metadata["outputs"].append("execution_report")
        (output / "result.json").write_text(json.dumps(metadata))
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    monkeypatch.setattr(sandbox, "MAX_JSON_BYTES", 32)

    result = sandbox.run_in_container(
        str(_module(tmp_path)), DataBundle(), _claim(), 0.0
    )

    _assert_redacted_validation_error(result)


def test_parser_bomb_and_attacker_parquet_are_never_parsed(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    def fake_run(command, **kwargs):
        output = _mount_source(command, "/work/out")
        output.chmod(0o755)
        (output / "net.parquet").write_bytes(b"PAR1" + b"x" * 100)
        (output / "result.json").write_text('{"ok":true')
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    _assert_redacted_validation_error(result)


def test_output_symlink_escape_is_rejected_not_followed(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    outside = tmp_path / "outside-secret"
    outside.write_text("do not read")

    def fake_run(command, **kwargs):
        output = _mount_source(command, "/work/out")
        # Simulate a compromised output inode despite the production directory's
        # non-writable mode; the host validator must still reject it.
        output.chmod(0o755)
        (output / "net.csv").unlink()
        (output / "net.csv").symlink_to(outside)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    _assert_redacted_validation_error(result)
    assert outside.read_text() == "do not read"


@pytest.mark.parametrize("unsafe_kind", ["symlink", "traversal"])
def test_module_symlink_and_traversal_paths_are_rejected_before_docker(
    unsafe_kind, tmp_path, monkeypatch
):
    from penrose.pipeline import sandbox

    real = _module(tmp_path)
    if unsafe_kind == "symlink":
        unsafe = tmp_path / "linked.py"
        unsafe.symlink_to(real)
    else:
        child = tmp_path / "child"
        child.mkdir()
        unsafe = child / ".." / "extension" / "impl.py"

    called = False

    def forbidden(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Docker must not be called for an unsafe module path")

    _configure_fake_docker(monkeypatch, tmp_path, forbidden)
    result = sandbox.run_in_container(str(unsafe), DataBundle(), _claim(), 0)
    assert result["ok"] is False
    _assert_redacted_validation_error(result)
    assert called is False


@pytest.mark.parametrize(
    "payload",
    [
        b"not json",
        b'{"ok":false,"ok":true}',
        b'{"ok":"yes"}',
        b'{"ok":false}',
        b'{"ok":true,"bars_per_year":"daily","n_trades":1,"outputs":[]}',
    ],
)
def test_malformed_result_is_rejected(payload, tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        (_mount_source(command, "/work/out") / "result.json").write_bytes(payload)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    from penrose.pipeline import sandbox

    result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    _assert_redacted_validation_error(result)


@pytest.mark.parametrize(
    "timestamp,value",
    [
        ("not-a-date", "1.0"),
        ("2024-01-01", "nan"),
        ("2024-01-01", "inf"),
        ("2500-01-01", "1.0"),
        ("2024-01-01", "not-a-number"),
    ],
)
def test_hostile_timestamp_dtype_and_finiteness_are_rejected(
    timestamp, value, tmp_path, monkeypatch
):
    def fake_run(command, **kwargs):
        output = _mount_source(command, "/work/out")
        (output / "net.csv").write_text(f"t,v\n{timestamp},{value}\n")
        (output / "positions.csv").write_text("t,v\n2024-01-01,1\n")
        (output / "result.json").write_text(json.dumps({
            "ok": True, "bars_per_year": 365, "n_trades": 1,
            "outputs": ["net", "positions"],
        }))
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    from penrose.pipeline import sandbox

    result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    _assert_redacted_validation_error(result)


def test_row_and_column_bounds_are_enforced(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox

    def fake_run(command, **kwargs):
        _write_valid_output(command, frame=True)
        return SimpleNamespace(returncode=0, stderr="")

    _configure_fake_docker(monkeypatch, tmp_path, fake_run)
    monkeypatch.setattr(sandbox, "MAX_OUTPUT_ROWS", 1)
    monkeypatch.setattr(sandbox, "MAX_OUTPUT_COLUMNS", 2)
    result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    _assert_redacted_validation_error(result)


def test_timeout_and_signal_fail_closed_without_traceback(tmp_path, monkeypatch, capsys):
    from penrose.pipeline import sandbox

    calls = 0

    def timeout(command, **kwargs):
        nonlocal calls
        calls += 1
        raise subprocess.TimeoutExpired(command, 1)

    _configure_fake_docker(monkeypatch, tmp_path, timeout)
    timed = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0, timeout=1)
    assert timed == {"ok": False, "reason": "engine_error: sandbox timeout"}
    assert calls == 2  # run plus best-effort forced container removal
    assert "Traceback" not in capsys.readouterr().err

    def signaled(command, **kwargs):
        return SimpleNamespace(returncode=-9, stderr="terminated by signal")

    _configure_fake_docker(monkeypatch, tmp_path, signaled)
    signaled_result = sandbox.run_in_container(str(_module(tmp_path)), DataBundle(), _claim(), 0)
    assert signaled_result["reason"].startswith("engine_error: sandbox run failed rc=-9")


def test_no_docker_is_graceful_and_never_touches_module_or_prints_traceback(
    tmp_path, monkeypatch, capsys
):
    from penrose.pipeline import sandbox

    monkeypatch.setattr(sandbox, "docker_available", lambda: False)
    monkeypatch.setattr(
        sandbox, "ensure_image", lambda: (_ for _ in ()).throw(AssertionError("must short-circuit"))
    )
    missing = tmp_path / "does-not-exist.py"
    result = sandbox.run_in_container(str(missing), DataBundle(), _claim(), 0)
    captured = capsys.readouterr()
    assert result == {
        "ok": False,
        "reason": "engine_error: docker sandbox unavailable (auto-impl requires Docker)",
    }
    assert "Traceback" not in captured.out + captured.err
    assert str(tmp_path) not in result["reason"]


def test_trust_levels_are_non_promotable_and_community_always_sandboxed(tmp_path, monkeypatch):
    from penrose.pipeline import sandbox
    from penrose.pipeline import run as runmod

    built_in = sandbox
    local = SimpleNamespace(__file__=str(_module(tmp_path)), __name__="operator.local")
    forged = SimpleNamespace(
        __file__=local.__file__, __name__="operator.local",
        __penrose_trust_level__="built_in_reviewed",
    )
    generated = SimpleNamespace(__auto_generated__=True)
    community = SimpleNamespace(
        __file__=local.__file__, __penrose_trust_level__="community_untrusted"
    )

    assert sandbox.classify_module_trust(built_in) is sandbox.ModuleTrustLevel.BUILTIN_REVIEWED
    assert sandbox.classify_module_trust(local) is sandbox.ModuleTrustLevel.OPERATOR_TRUSTED_LOCAL
    assert sandbox.classify_module_trust(forged) is sandbox.ModuleTrustLevel.OPERATOR_TRUSTED_LOCAL
    assert sandbox.requires_sandbox(generated)
    assert sandbox.requires_sandbox(community)

    called = []
    monkeypatch.setattr(
        sandbox,
        "run_in_container",
        lambda path, *args: called.append(path) or {"ok": False, "reason": "contained"},
    )
    result = runmod._run_module_once(community, DataBundle(), _claim(), 0, is_auto=False)
    assert result == {"ok": False, "reason": "contained"}
    assert called == [local.__file__]


def test_community_module_registration_is_static_and_never_execs_top_level(tmp_path):
    from penrose.pipeline import run as runmod
    from penrose.pipeline import sandbox
    from penrose.runtime import RuntimeContext

    module_dir = tmp_path / "community_fixture"
    module_dir.mkdir()
    (module_dir / "impl.py").write_text(
        "__module_id__ = 'community_fixture'\n"
        "__strategy_class__ = 'community_fixture'\n"
        "__penrose_trust_level__ = 'community_untrusted'\n"
        "raise RuntimeError('top-level host execution')\n"
        "def run(bundle, claim, cost_frac):\n"
        "    return {'ok': False, 'reason': 'contained'}\n"
    )
    context = RuntimeContext.from_config()
    context = replace(context, paths=replace(context.paths, modules=tmp_path))

    runmod._register_known_modules(registry=context.module_registry, context=context)
    registered = context.module_registry.modules["community_fixture"]
    assert sandbox.requires_sandbox(registered)
    assert "community_fixture" not in context.module_registry.known_classes()


def test_capability_manifest_carries_extension_trust_and_image_identity(monkeypatch):
    from penrose import dream
    from penrose.pipeline import sandbox

    monkeypatch.setattr(dream, "_load_catalog_series", lambda *a, **k: ({}, "unavailable"))
    capabilities = dream.capability_manifest()
    extension = capabilities["extension_execution"]
    assert extension["definition_digest"] == sandbox.SANDBOX_DEFINITION_DIGEST
    assert extension["image_reference"] == sandbox.IMAGE
    assert extension["trust_levels"] == [level.value for level in sandbox.ModuleTrustLevel]
