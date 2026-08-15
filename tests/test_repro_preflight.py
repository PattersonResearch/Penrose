"""Read-only reproducibility assessment for published adjudication bundles."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from penrose import cli, commons, config, mcp_server, repro_preflight
from penrose.commons_verify import _receipt_hash_payload, load_verified_bundle
from penrose.corpus_publish import publish_bundle
from penrose.publisher_keys import generate_publisher_keypair
from penrose.pipeline.reproducibility import canonical_series_payload
from penrose.repro_preflight import assess_reproducibility


pytest.importorskip("cryptography")

_ENGINE_COMMIT = "1" * 40


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(root: Path) -> list[tuple[str, str]]:
    return [
        (path.relative_to(root).as_posix(), _sha256(path))
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def _published_bundle(tmp_path: Path, monkeypatch) -> tuple[Path, str]:
    monkeypatch.setenv("PENROSE_ENGINE_COMMIT", _ENGINE_COMMIT)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "empty-data")
    private, public = generate_publisher_keypair()
    monkeypatch.setattr(
        repro_preflight,
        "_shipped_publisher_key_bytes",
        lambda: public.encode("ascii"),
    )
    public_path = tmp_path / "trusted.pem"
    public_path.write_text(public, encoding="ascii")
    data = tmp_path / "source.json"
    payload, document = canonical_series_payload(
        "DGS10",
        pd.Series(
            [0.1, -0.1],
            index=pd.date_range("2025-01-01", periods=2, tz="UTC"),
            dtype="float64",
        ),
    )
    data.write_bytes(payload)
    raw_hash = hashlib.sha256(payload).hexdigest()
    merkle_root = commons.merkle_root({
        str(timestamp): value for timestamp, value in document["observations"]
    })
    module = tmp_path / "source_reproduction.py"
    module.write_text(
        "def reproduce(inputs, parameters):\n"
        "    return {'verdict': 'kill', 'series_access': "
        "[{'requested_name': 'DGS10', 'resolved_key': 'DGS10'}]}\n"
    )
    decision = {
        "decision_id": "preflight-decision",
        "claim_id": "preflight-claim",
        "claim_statement": "The declared effect survives the stated check.",
        "claim_type": "formulaic_signal",
        "strategy_family": "preflight_fixture",
        "verdict": "kill",
        "kill_reason": "fixture_gate",
        "spec": {"claim_type": "formulaic_signal", "signal": "fixture"},
        "data_provenance": {
            "data_domains": ["macro"], "datasets": ["DGS10"], "series_count": 1,
        },
        "reproducibility": {"status": "available"},
        "data_manifest": {"series": [{
            "name": "DGS10",
            "path": str(data),
            "format": "penrose.series.v1",
            "raw_file_sha256": raw_hash,
            "series_merkle_root": merkle_root,
            "source": "fred",
            "endpoint": "series/observations",
            "retrieval_timestamp": "2025-02-01T00:00:00+00:00",
            "license": "public domain",
            "transformations": ["none"],
            "missing_data_policy": "reject missing values",
        }], "series_access": {
            "runner_observed": [{"requested_name": "DGS10", "resolved_key": "DGS10"}],
            "trusted_parent": [],
            "declared_resolved": ["DGS10"],
            "effective_resolved": ["DGS10"],
            "requested_to_resolved": [{"requested_name": "DGS10", "resolved_key": "DGS10"}],
            "honesty_subset": True,
        }},
        "reproduction": {
            "schema_version": 1,
            "kind": "python_entrypoint",
            "module_path": str(module),
            "callable": "reproduce",
            "parameters": {},
        },
    }
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps(decision, sort_keys=True) + "\n")
    result = publish_bundle(
        "preflight-decision",
        decisions_path=decisions,
        output_root=tmp_path / "published",
        private_key_pem=private,
        trusted_public_key_path=public_path,
    )
    return Path(result["bundle"]), private


def _resign_with_fresh_key(bundle: Path) -> None:
    private, public = generate_publisher_keypair()
    (bundle / "PUBLISHER_PUBKEY").write_text(public, encoding="ascii")

    receipt_path = bundle / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["public_key_pem"] = public
    unsigned = _receipt_hash_payload(receipt)
    unsigned["receipt_hash"] = commons.sha256_json(unsigned)
    receipt_path.write_bytes(_json_bytes(commons.sign_receipt(unsigned, private)))

    index_path = bundle / "bundle.json"
    index = json.loads(index_path.read_text())
    index["files"] = {
        path.relative_to(bundle).as_posix(): _sha256(path)
        for path in sorted(bundle.rglob("*"))
        if path.is_file() and path.name != "bundle.json"
    }
    descriptor = {key: value for key, value in index.items() if key != "content_hash"}
    index["content_hash"] = commons.sha256_json(descriptor)
    index_path.write_bytes(_json_bytes(index))


def _refresh_index(bundle: Path) -> None:
    index_path = bundle / "bundle.json"
    index = json.loads(index_path.read_text())
    index["files"] = {
        path.relative_to(bundle).as_posix(): _sha256(path)
        for path in sorted(bundle.rglob("*"))
        if path.is_file() and path.name != "bundle.json"
    }
    descriptor = {key: value for key, value in index.items() if key != "content_hash"}
    index["content_hash"] = commons.sha256_json(descriptor)
    index_path.write_bytes(_json_bytes(index))


def _rebind(
    bundle: Path,
    private: str,
    *,
    tier: str | None = None,
    engine_version: str | None = None,
    remove_inputs: bool = False,
) -> None:
    reproduction_path = bundle / "reproduction.json"
    reproduction = json.loads(reproduction_path.read_text())
    if tier is not None:
        reproduction["declared_tier"] = tier
    if engine_version is not None:
        reproduction["engine"]["version"] = engine_version
    reproduction_path.write_bytes(_json_bytes(reproduction))

    if remove_inputs:
        for path in (bundle / "inputs").glob("*.series.json"):
            path.unlink()

    receipt_path = bundle / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    artifacts = receipt["data_footprint"]["reproduction_artifacts"]
    artifacts["reproduction.json"] = _sha256(reproduction_path)
    unsigned = _receipt_hash_payload(receipt)
    unsigned["receipt_hash"] = commons.sha256_json(unsigned)
    receipt_path.write_bytes(_json_bytes(commons.sign_receipt(unsigned, private)))

    index_path = bundle / "bundle.json"
    index = json.loads(index_path.read_text())
    index["files"] = {
        path.relative_to(bundle).as_posix(): _sha256(path)
        for path in sorted(bundle.rglob("*"))
        if path.is_file() and path.name != "bundle.json"
    }
    descriptor = {key: value for key, value in index.items() if key != "content_hash"}
    index["content_hash"] = commons.sha256_json(descriptor)
    index_path.write_bytes(_json_bytes(index))


def test_fully_bundled_is_reproducible_now_and_accepts_publish_result_object(tmp_path, monkeypatch):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)

    report = assess_reproducibility({"bundle": str(bundle)})

    assert report["signature_ok"] is True
    assert report["publisher_authenticated"] is True
    assert report["declared_tier"] == "independently_reproducible"
    assert report["required_series"] == [{
        "id": "DGS10",
        "source": "fred",
        "obtainable": "bundled",
        "detail": "authenticated input is included in the bundle",
    }]
    assert report["missing_series"] == []
    assert report["engine"]["available"] is True
    assert report["verdict"] == "reproducible_now"


def test_fresh_self_signed_bundle_is_assessed_but_not_publisher_authenticated(
    tmp_path, monkeypatch, capsys
):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)
    _resign_with_fresh_key(bundle)

    report = assess_reproducibility(bundle)

    assert report["signature_ok"] is True
    assert report["publisher_authenticated"] is False
    assert report["verdict"] == "reproducible_now"
    assert "self-signed" in report["human_summary"]
    assert "not authenticated as coming from the known Penrose publisher" in report["human_summary"]

    assert cli.main(["commons-assess", str(bundle)]) == 0
    output = capsys.readouterr().out
    assert '"publisher_authenticated": false' in output
    assert "self-signed" in output


def test_publisher_file_swap_does_not_authenticate_attacker_signature(tmp_path, monkeypatch):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)
    _resign_with_fresh_key(bundle)
    anchor = repro_preflight._shipped_publisher_key_bytes()
    assert anchor is not None
    original_load = repro_preflight.load_verified_bundle

    def swap_publisher_file_after_verification(*args, **kwargs):
        result = original_load(*args, **kwargs)
        (bundle / "PUBLISHER_PUBKEY").write_bytes(anchor)
        return result

    monkeypatch.setattr(
        repro_preflight,
        "load_verified_bundle",
        swap_publisher_file_after_verification,
    )

    report = assess_reproducibility(bundle)

    assert (bundle / "PUBLISHER_PUBKEY").read_bytes() == anchor
    assert report["signature_ok"] is True
    assert report["publisher_authenticated"] is False
    assert report["verdict"] == "reproducible_now"
    assert "self-signed" in report["human_summary"]


def test_crlf_publisher_key_authenticates_by_signature(tmp_path, monkeypatch):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)
    publisher_path = bundle / "PUBLISHER_PUBKEY"
    crlf_public = publisher_path.read_text(encoding="ascii").replace("\n", "\r\n")
    publisher_path.write_bytes(crlf_public.encode("ascii"))
    _refresh_index(bundle)

    report = assess_reproducibility(bundle)

    assert report["signature_ok"] is True
    assert report["publisher_authenticated"] is True
    assert report["verdict"] == "reproducible_now"


def test_unsigned_receipt_is_not_publisher_authenticated(tmp_path, monkeypatch):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)
    verification, metadata = load_verified_bundle(bundle)
    assert verification["status"] == "PASS"
    assert metadata is not None
    unsigned = dict(metadata.receipt)
    unsigned.pop("signature")
    unsigned.pop("signature_alg")

    assert repro_preflight._publisher_authenticated(
        replace(metadata, receipt=unsigned)
    ) is False


def test_refetch_without_local_series_is_reproducible_after_fetch(tmp_path, monkeypatch):
    bundle, private = _published_bundle(tmp_path, monkeypatch)
    _rebind(bundle, private, tier="refetch", remove_inputs=True)

    report = assess_reproducibility(bundle)

    assert report["signature_ok"] is True
    assert report["declared_tier"] == "refetch"
    assert [item["id"] for item in report["missing_series"]] == ["DGS10"]
    assert report["missing_series"][0]["obtainable"] == "redistributable_domain"
    assert report["verdict"] == "reproducible_after_fetch"


def test_unavailable_engine_cannot_reproduce(tmp_path, monkeypatch):
    bundle, private = _published_bundle(tmp_path, monkeypatch)
    _rebind(bundle, private, engine_version="99.0")

    report = assess_reproducibility(bundle)

    assert report["signature_ok"] is True
    assert report["engine"]["pinned"] == "99.0"
    assert report["engine"]["available"] is False
    assert report["verdict"] == "cannot_reproduce"


def test_curator_only_is_reported_by_design(tmp_path, monkeypatch):
    bundle, private = _published_bundle(tmp_path, monkeypatch)
    _rebind(bundle, private, tier="curator_only")

    report = assess_reproducibility(bundle)

    assert report["signature_ok"] is True
    assert report["declared_tier"] == "curator_only"
    assert report["verdict"] == "curator_only_by_design"


def test_tampered_bundle_fails_closed_without_traceback(tmp_path, monkeypatch):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)
    receipt = bundle / "receipt.json"
    receipt.write_bytes(receipt.read_bytes().replace(b"fixture_gate", b"other_gate"))

    report = assess_reproducibility(bundle)

    assert report["signature_ok"] is False
    assert report["publisher_authenticated"] is False
    assert report["verdict"] == "cannot_reproduce"
    assert report["required_series"] == []
    assert "traceback" not in report["human_summary"].lower()


def test_preflight_never_executes_fetches_writes_or_mutates(tmp_path, monkeypatch):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)
    from penrose import storage
    from penrose.pipeline import sandbox

    before = _tree(tmp_path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("read-only preflight crossed a forbidden boundary")

    monkeypatch.setattr(sandbox, "run_reproduction", forbidden)
    monkeypatch.setattr(storage, "locked_append", forbidden)
    report = assess_reproducibility(bundle)

    assert report["verdict"] == "reproducible_now"
    assert _tree(tmp_path) == before


def test_cli_and_mcp_expose_the_same_read_only_report(tmp_path, monkeypatch, capsys):
    bundle, _ = _published_bundle(tmp_path, monkeypatch)

    assert cli.main(["commons-assess", str(bundle)]) == 0
    output = capsys.readouterr().out
    assert '"verdict": "reproducible_now"' in output
    assert '"publisher_authenticated": true' in output
    assert "inputs already available" in output
    assert mcp_server.assess_reproducibility(str(bundle))["verdict"] == "reproducible_now"
