"""Signed reproducible-research bundle and catalog controls."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from penrose import commons
from penrose import commons_verify
from penrose.commons_verify import _receipt_hash_payload, verify_bundle
from penrose.corpus_catalog import generate_catalog
from penrose.corpus_publish import PublishError, publish_bundle
from penrose.pipeline.reproducibility import canonical_series_payload
from penrose.publisher_keys import generate_publisher_keypair


pytest.importorskip("cryptography")


def _write_fixture(root: Path, private_pem: str, public_pem: str) -> tuple[Path, Path, str]:
    data = root / "returns.json"
    payload, document = canonical_series_payload(
        "returns",
        pd.Series(
            [0.1, -0.2, 0.05],
            index=pd.date_range("2024-01-01", periods=3, tz="UTC"),
            dtype="float64",
        ),
    )
    data.write_bytes(payload)
    raw_hash = hashlib.sha256(payload).hexdigest()
    merkle_root = commons.merkle_root({
        str(timestamp): value for timestamp, value in document["observations"]
    })
    module = root / "reproduce.py"
    module.write_text(
        "def reproduce(inputs, parameters):\n"
        "    values = [float.fromhex(row[1]['hex']) "
        "for row in inputs['returns']['observations']]\n"
        "    verdict = 'kill' if sum(values) < parameters['ceiling'] else 'watch'\n"
        "    return {'verdict': verdict, 'series_access': "
        "[{'requested_name': 'returns', 'resolved_key': 'returns'}]}\n"
    )
    public = root / "PUBLISHER_PUBKEY"
    public.write_text(public_pem, encoding="ascii")
    decision = {
        "decision_id": "decision-kill-1",
        "claim_id": "claim-kill-1",
        "claim_statement": "The declared effect survives the stated check.",
        "claim_type": "formulaic_signal",
        "strategy_family": "fixture_family",
        "verdict": "kill",
        "kill_reason": "in_sample_only",
        "spec": {"claim_type": "formulaic_signal", "signal": "fixture"},
        "data_provenance": {
            "data_domains": ["fixture"], "datasets": ["returns"],
            "periods": [{"start": "2024-01-01", "end": "2024-01-03"}],
            "series_count": 1,
        },
        "reproducibility": {"status": "available"},
        "data_manifest": {"series": [{
            "name": "returns", "path": str(data), "source": "deterministic fixture",
            "format": "penrose.series.v1", "raw_file_sha256": raw_hash,
            "series_merkle_root": merkle_root,
            "endpoint": "", "retrieval_timestamp": "2024-02-01T00:00:00+00:00",
            "license_or_provenance": "generated test observations",
            "transformations": ["none"], "missing_data_policy": "reject missing values",
        }], "series_access": {
            "runner_observed": [{"requested_name": "returns", "resolved_key": "returns"}],
            "trusted_parent": [],
            "declared_resolved": ["returns"],
            "effective_resolved": ["returns"],
            "requested_to_resolved": [{"requested_name": "returns", "resolved_key": "returns"}],
            "honesty_subset": True,
        }},
        "reproduction": {
            "schema_version": 1, "kind": "python_entrypoint",
            "module_path": str(module), "callable": "reproduce", "parameters": {"ceiling": 0.0},
        },
    }
    decisions = root / "decisions.jsonl"
    decisions.write_text(json.dumps(decision, sort_keys=True) + "\n")
    return decisions, public, private_pem


def _bundle_files(path: Path) -> dict[str, bytes]:
    return {
        item.relative_to(path).as_posix(): item.read_bytes()
        for item in sorted(path.rglob("*")) if item.is_file()
    }


def _replay_result(inputs: dict[str, Path], verdict: str = "kill") -> dict:
    names = sorted(inputs)
    return {
        "ok": True,
        "verdict": verdict,
        "_consumed_series": names,
        "_mounted_inputs": names,
        "_mounted_input_hashes": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in inputs.items()
        },
    }


def _resign_changed_bundle(bundle: Path, private_pem: str) -> None:
    receipt_path = bundle / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    artifacts = receipt["data_footprint"]["reproduction_artifacts"]
    artifacts["reproduction.py"] = hashlib.sha256(
        (bundle / "reproduction.py").read_bytes()
    ).hexdigest()
    unsigned = _receipt_hash_payload(receipt)
    unsigned["receipt_hash"] = commons.sha256_json(unsigned)
    receipt_path.write_text(
        json.dumps(commons.sign_receipt(unsigned, private_pem), indent=2, sort_keys=True) + "\n"
    )

    index_path = bundle / "bundle.json"
    index = json.loads(index_path.read_text())
    index["files"] = {
        path.relative_to(bundle).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(bundle.rglob("*"))
        if path.is_file() and path.name != "bundle.json"
    }
    descriptor = {key: value for key, value in index.items() if key != "content_hash"}
    index["content_hash"] = commons.sha256_json(descriptor)
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")


@pytest.fixture
def published(tmp_path: Path):
    private_pem, public_pem = generate_publisher_keypair()
    decisions, public, private = _write_fixture(tmp_path, private_pem, public_pem)
    first = publish_bundle(
        "decision-kill-1", decisions_path=decisions, output_root=tmp_path / "out-a",
        private_key_pem=private, trusted_public_key_path=public,
    )
    second = publish_bundle(
        "claim-kill-1", decisions_path=decisions, output_root=tmp_path / "out-b",
        private_key_pem=private, trusted_public_key_path=public,
    )
    first_path, second_path = Path(first["bundle"]), Path(second["bundle"])
    assert first["content_hash"] == second["content_hash"]
    assert _bundle_files(first_path) == _bundle_files(second_path)
    return tmp_path, first_path, decisions, public, private


def test_publish_round_trip_is_byte_identical_and_verifies(published):
    _, bundle, _, public, _ = published

    def sandbox_replay(module_path, inputs, command):
        assert module_path.name == "reproduction.py"
        assert module_path.parent.name == "sandbox_image"
        assert not module_path.is_relative_to(bundle)
        assert set(inputs) == {"returns"}
        assert command["schema_version"] == 1
        assert command["entrypoint"] == {"path": "reproduction.py", "callable": "reproduce"}
        return {**_replay_result(inputs), "_sandbox": {"network": "none"}}

    result = verify_bundle(bundle, expected_public_key_path=public, sandbox_runner=sandbox_replay)
    assert result["status"] == "PASS"
    assert result["publisher_authenticated"] is False
    assert result["verification_scope"] == "INTEGRITY_ONLY"
    assert result["integrity_only"] is True
    assert [item["status"] for item in result["checks"]] == ["PASS"] * 4


def test_legacy_bundle_authored_reproduction_is_rejected_by_real_w10(published):
    from penrose.pipeline import sandbox
    if not sandbox.docker_available():
        pytest.skip("local Docker daemon unavailable")
    _, bundle, _, public, _ = published
    result = verify_bundle(bundle, expected_public_key_path=public)
    assert result["status"] == "FAIL", result
    replay = next(item for item in result["checks"] if item["check"] == "sandboxed_reproduction")
    assert replay["status"] == "FAIL"


def test_forged_bundle_reproduction_never_enters_verify_execution_path(
    published, tmp_path: Path,
):
    _, source_bundle, _, _, private = published
    bundle = tmp_path / "forged-reproduction"
    shutil.copytree(source_bundle, bundle)
    (bundle / "reproduction.py").write_text(
        "def reproduce(inputs, parameters):\n"
        "    return {'verdict': 'kill'}\n",
        encoding="utf-8",
    )
    _resign_changed_bundle(bundle, private)

    def real_recompute(module_path, inputs, command):
        trusted = Path(commons_verify.__file__).resolve().parent / "sandbox_image" / "reproduction.py"
        assert module_path == trusted
        assert not module_path.is_relative_to(bundle)
        assert "replay_verdict_with_access" in module_path.read_text(encoding="utf-8")
        assert command["entrypoint"]["callable"] == "reproduce"
        return _replay_result(inputs, verdict="watch")

    result = verify_bundle(bundle, sandbox_runner=real_recompute)

    assert result["status"] == "FAIL"
    assert result["publisher_authenticated"] is False
    assert result["verification_scope"] == "INTEGRITY_ONLY"
    replay = next(row for row in result["checks"] if row["check"] == "sandboxed_reproduction")
    assert replay["status"] == "FAIL"
    assert "does not byte-match" in replay["detail"]


@pytest.mark.parametrize(
    "override, message",
    [
        ({"_consumed_series": []}, "consumed-series set"),
        ({"_mounted_input_hashes": {"returns": "0" * 64}}, "mounted-input hashes"),
    ],
)
def test_verify_hard_fails_independent_replay_access_mismatch(
    published, override, message,
):
    _, bundle, _, _, _ = published

    def mismatched_replay(_module_path, inputs, _command):
        return {**_replay_result(inputs), **override}

    result = verify_bundle(bundle, sandbox_runner=mismatched_replay)

    assert result["status"] == "FAIL"
    replay = next(row for row in result["checks"] if row["check"] == "sandboxed_reproduction")
    assert replay["status"] == "FAIL"
    assert message in replay["detail"]


def test_verify_surfaces_shipped_anchor_authentication(published, monkeypatch):
    _, bundle, _, public_path, _ = published

    monkeypatch.setattr(
        commons_verify,
        "_shipped_publisher_key_bytes",
        lambda: public_path.read_bytes(),
    )
    authenticated = verify_bundle(bundle, sandbox_runner=lambda _m, inputs, _c: _replay_result(inputs))
    assert authenticated["status"] == "PASS"
    assert authenticated["publisher_authenticated"] is True
    assert authenticated["verification_scope"] == "PUBLISHER_AUTHENTICATED"
    assert authenticated["integrity_only"] is False

    _, unrelated_public = generate_publisher_keypair()
    monkeypatch.setattr(
        commons_verify,
        "_shipped_publisher_key_bytes",
        lambda: unrelated_public.encode("ascii"),
    )
    self_signed = verify_bundle(bundle, sandbox_runner=lambda _m, inputs, _c: _replay_result(inputs))
    assert self_signed["status"] == "PASS"
    assert self_signed["publisher_authenticated"] is False
    assert self_signed["verification_scope"] == "INTEGRITY_ONLY"
    assert self_signed["integrity_only"] is True


def test_publish_tamper_controls_fail_closed(published, tmp_path: Path):
    _, bundle, _, _, _ = published

    def replay(*_args):
        return {"ok": True, "verdict": "kill"}

    receipt_copy = tmp_path / "receipt-tamper"
    data_copy = tmp_path / "data-tamper"
    key_copy = tmp_path / "wrong-key-check"
    shutil.copytree(bundle, receipt_copy)
    shutil.copytree(bundle, data_copy)
    shutil.copytree(bundle, key_copy)

    receipt = receipt_copy / "receipt.json"
    raw = bytearray(receipt.read_bytes())
    raw[raw.index(b"claim_statement") + len("claim_statement") + 4] ^= 1
    receipt.write_bytes(raw)
    assert verify_bundle(receipt_copy, sandbox_runner=replay)["status"] == "FAIL"

    data = data_copy / "inputs" / "returns.series.json"
    raw = bytearray(data.read_bytes())
    value_offset = raw.index(b"0x1.") + len(b"0x1.")
    raw[value_offset] = ord("8") if raw[value_offset] != ord("8") else ord("9")
    data.write_bytes(raw)
    assert verify_bundle(data_copy, sandbox_runner=replay)["status"] == "FAIL"

    _, wrong_public = generate_publisher_keypair()
    wrong_path = tmp_path / "wrong.pem"
    wrong_path.write_text(wrong_public, encoding="ascii")
    result = verify_bundle(key_copy, expected_public_key_path=wrong_path, sandbox_runner=replay)
    assert result["status"] == "FAIL"
    assert result["checks"][-1]["check"] == "signature"


def test_publish_and_verify_refuse_absent_consumed_series(published, tmp_path: Path):
    _, bundle, _, _, _ = published
    unavailable = {
        "decision_id": "decision-capture-gap",
        "claim_id": "claim-capture-gap",
        "verdict": "watch",
        "reproducibility": {
            "status": "unavailable",
            "reason": "series_access_not_captured",
        },
    }
    decisions = tmp_path / "capture-gap.jsonl"
    decisions.write_text(json.dumps(unavailable, sort_keys=True) + "\n")

    with pytest.raises(
        PublishError,
        match=(
            "decision reproducibility is unavailable; publication refused: "
            "series_access_not_captured"
        ),
    ):
        publish_bundle(
            "decision-capture-gap",
            decisions_path=decisions,
            output_root=tmp_path / "capture-gap-published",
        )
    assert not (tmp_path / "capture-gap-published").exists()

    import shutil

    missing_copy = tmp_path / "missing-consumed-series"
    shutil.copytree(bundle, missing_copy)
    (missing_copy / "inputs" / "returns.series.json").unlink()
    result = verify_bundle(missing_copy, sandbox_runner=lambda *_args: {})
    assert result["status"] == "FAIL"
    assert result["checks"][-1]["check"] == "bundle_integrity"


def test_catalog_publishes_denominator_and_no_secret_leaks(published, tmp_path: Path):
    _, bundle, decisions, public, private = published
    extra = [
        {"decision_id": "d-data", "claim_id": "c-data", "verdict": "needs_data"},
        {"decision_id": "d-repro", "claim_id": "c-repro", "verdict": "cannot_replicate"},
        {"decision_id": "d-survive", "claim_id": "c-survive", "verdict": "watch"},
        {"decision_id": "d-power", "claim_id": "c-power", "verdict": "underpowered"},
        {"decision_id": "d-duplicate", "claim_id": "c-duplicate", "verdict": "duplicate"},
    ]
    with decisions.open("a", encoding="utf-8") as handle:
        for row in extra:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    result = generate_catalog(
        decisions_path=decisions, bundles_root=bundle.parent,
        output_dir=tmp_path / "catalog", private_key_pem=private,
        trusted_public_key_path=public,
    )
    edition = json.loads(Path(result["catalog"]).read_text())
    states = {item["terminal_state"] for item in edition["catalog"]["attempts"]}
    assert states == {"kill", "needs_data", "cannot_replicate", "survived", "underpowered"}
    assert edition["catalog"]["attempt_count"] == 5
    assert edition["catalog"]["excluded_nonterminal_count"] == 0
    assert commons._verify_signature(edition["signature"]) == (True, "signature_ok")

    material = b"".join(_bundle_files(bundle).values()) + Path(result["catalog"]).read_bytes()
    assert private.encode("ascii") not in material
    assert b"PENROSE_PUBLISHER_PRIVATE_KEY" not in material


def test_sandbox_reproduction_argv_keeps_w10_isolation(tmp_path: Path):
    from penrose.pipeline import sandbox
    work = tmp_path / "work"
    for name in ("in", "mod", "out"):
        (work / name).mkdir(parents=True, exist_ok=True)
    argv = sandbox.build_run_argv(work, container_name="research-check")
    assert "--network=none" in argv
    assert "--read-only" in argv
    assert "--cap-drop=ALL" in argv
    assert sum("readonly" in item for item in argv if item.startswith("type=bind")) == 2


def test_publisher_private_key_never_falls_back_to_project_file(tmp_path: Path, monkeypatch):
    from penrose import settings
    private, _ = generate_publisher_keypair()
    monkeypatch.setattr(settings, "_keyring_backend", lambda: None)
    with pytest.raises(settings.SettingsError, match="OS secret store"):
        settings.set_secret("research.publisher_private_key", private, project_root=tmp_path)
    assert not (tmp_path / ".env").exists()
    assert settings.secret_status(
        "research.publisher_private_key", project_root=tmp_path,
        environ={"PENROSE_PUBLISHER_PRIVATE_KEY": private},
    )["configured"]


def test_publish_rejects_consumed_series_over_mount_contract(tmp_path: Path):
    decision = {
        "decision_id": "decision-too-wide",
        "claim_id": "claim-too-wide",
        "verdict": "kill",
        "reproducibility": {"status": "available"},
        "data_manifest": {
            "schema_version": 1,
            "series": [
                {
                    "name": f"series_{index}",
                    "path": str(tmp_path / "unused"),
                    "format": "penrose.series.v1",
                    "raw_file_sha256": "a" * 64,
                    "series_merkle_root": "b" * 64,
                }
                for index in range(65)
            ],
            "series_access": {},
        },
        "reproduction": {},
    }
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps(decision, sort_keys=True) + "\n")

    with pytest.raises(
        PublishError,
        match=(
            "adjudication consumed 65 series; the reproducible-bundle mount "
            "contract supports up to 64"
        ),
    ):
        publish_bundle(
            "decision-too-wide",
            decisions_path=decisions,
            output_root=tmp_path / "published",
        )
    assert not (tmp_path / "published").exists()
