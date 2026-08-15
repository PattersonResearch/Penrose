"""Deterministic, local-only adjudication digest controls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from penrose import cli, commons, config, digest, mcp_server
from penrose.corpus_catalog import generate_catalog
from penrose.corpus_publish import publish_bundle
from penrose.digest import DigestError, compose_digest, write_digest
from penrose.publisher_keys import generate_publisher_keypair
from penrose.pipeline.reproducibility import canonical_series_payload


pytest.importorskip("cryptography")


def _fixture(tmp_path: Path) -> dict[str, object]:
    private, public = generate_publisher_keypair()
    public_path = tmp_path / "PUBLISHER_PUBKEY"
    public_path.write_text(public, encoding="ascii")
    data = tmp_path / "returns.json"
    payload, document = canonical_series_payload(
        "returns",
        pd.Series(
            [0.1, -0.2],
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
            dtype="float64",
        ),
    )
    data.write_bytes(payload)
    raw_hash = hashlib.sha256(payload).hexdigest()
    merkle_root = commons.merkle_root({
        str(timestamp): value for timestamp, value in document["observations"]
    })
    reproduction = tmp_path / "reproduce.py"
    reproduction.write_text(
        "def reproduce(inputs, parameters):\n"
        "    return {'verdict': parameters['verdict'], 'series_access': "
        "[{'requested_name': 'returns', 'resolved_key': 'returns'}]}\n"
    )
    rows = []
    for number in (1, 2):
        rows.append({
            "decision_id": f"decision-{number}",
            "claim_id": f"claim-{number}",
            "claim_statement": (
                f"Claim {number} was processed under the declared check; "
                "api_key=fixture-secret-value"
            ),
            "rationale": "private_key=fixture-private-material",
            "claim_type": "formulaic_signal",
            "strategy_family": "digest_fixture",
            "verdict": "kill" if number == 1 else "watch",
            "kill_reason": "gate_1" if number == 1 else None,
            "spec": {"claim_type": "formulaic_signal", "fixture": number},
            "data_provenance": {
                "data_domains": ["fixture"], "datasets": ["returns"], "series_count": 1,
            },
            "reproducibility": {"status": "available"},
            "data_manifest": {"series": [{
                "name": "returns", "path": str(data), "source": "deterministic fixture",
                "format": "penrose.series.v1", "raw_file_sha256": raw_hash,
                "series_merkle_root": merkle_root,
                "retrieval_timestamp": "2024-02-01T00:00:00+00:00",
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
                "module_path": str(reproduction), "callable": "reproduce",
                "parameters": {"verdict": "kill" if number == 1 else "watch"},
            },
        })
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    bundles = tmp_path / "bundles"
    published = [
        publish_bundle(
            row["decision_id"], decisions_path=decisions, output_root=bundles,
            private_key_pem=private, trusted_public_key_path=public_path,
        )
        for row in rows
    ]
    catalog_dir = bundles / "catalog"
    catalog = generate_catalog(
        decisions_path=decisions, bundles_root=bundles, output_dir=catalog_dir,
        private_key_pem=private, trusted_public_key_path=public_path,
    )
    return {
        "private": private,
        "public": public_path,
        "decisions": decisions,
        "bundles": bundles,
        "catalog_dir": catalog_dir,
        "catalog": catalog,
        "published": published,
    }


def _point_defaults(monkeypatch, fixture: dict[str, object]) -> None:
    monkeypatch.setattr(config, "DECISIONS_LOG", fixture["decisions"])
    monkeypatch.setattr(digest, "DEFAULT_OUTPUT", fixture["bundles"])
    monkeypatch.setattr(digest, "DEFAULT_CATALOG_DIR", fixture["catalog_dir"])


def _tree_fingerprint(root: Path) -> list[tuple[str, str]]:
    return [
        (path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*")) if path.is_file()
    ]


def test_compose_digest_is_deterministic_hash_bound_and_denominated(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path)
    _point_defaults(monkeypatch, fixture)

    first = compose_digest(
        ["decision-2", "claim-1"], title="Fixture findings", audience="reviewer"
    )
    second = compose_digest(
        ["decision-2", "claim-1"], title="Fixture findings", audience="reviewer"
    )

    assert first == second
    markdown, metadata = first
    hashes = [item["content_hash"] for item in fixture["published"]]
    assert [row["bundle_content_hash"] for row in metadata["adjudications"]] == [hashes[1], hashes[0]]
    assert [row["verdict"] for row in metadata["adjudications"]] == ["watch", "kill"]
    assert "Verdict: `watch`" in markdown
    assert all(content_hash in markdown for content_hash in hashes)
    assert "CURATED SELECTION" in markdown
    assert "full adjudication catalog (the denominator)" in markdown
    assert metadata["catalog"]["content_hash"] == fixture["catalog"]["catalog_hash"]
    assert metadata["catalog"]["path"] in markdown
    assert "fixture-secret-value" not in markdown + json.dumps(metadata, sort_keys=True)
    assert "fixture-private-material" not in markdown + json.dumps(metadata, sort_keys=True)


def test_unknown_id_is_graceful_and_does_not_create_partial_output(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path)
    _point_defaults(monkeypatch, fixture)
    out = tmp_path / "unknown-digest"

    with pytest.raises(DigestError, match="no decision found"):
        compose_digest(["unknown-id"])
    with pytest.raises(DigestError, match="no decision found"):
        write_digest(
            ["decision-1", "unknown-id"], out_dir=out,
            decisions_path=fixture["decisions"], bundles_root=fixture["bundles"],
            private_key_pem=fixture["private"], trusted_public_key_path=fixture["public"],
        )
    assert not out.exists()


def test_duplicate_provenance_cannot_enter_an_adjudication_digest(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path)
    with Path(fixture["decisions"]).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "decision_id": "duplicate-1",
            "claim_id": "duplicate-claim",
            "verdict": "duplicate",
        }) + "\n")
    _point_defaults(monkeypatch, fixture)
    before = _tree_fingerprint(tmp_path)
    out = tmp_path / "duplicate-digest"

    with pytest.raises(DigestError, match="duplicate provenance, not an adjudication"):
        compose_digest(["duplicate-1"])
    with pytest.raises(DigestError, match="duplicate provenance, not an adjudication"):
        write_digest(
            ["duplicate-1"], out_dir=out,
            decisions_path=fixture["decisions"], bundles_root=fixture["bundles"],
            private_key_pem=fixture["private"], trusted_public_key_path=fixture["public"],
        )
    assert not out.exists()
    assert _tree_fingerprint(tmp_path) == before


def test_write_digest_is_pointers_only_by_default_and_bundles_are_opt_in(tmp_path):
    fixture = _fixture(tmp_path)
    kwargs = {
        "ids": ["decision-1", "decision-2"],
        "title": "Fixture findings",
        "audience": "reader",
        "decisions_path": fixture["decisions"],
        "bundles_root": fixture["bundles"],
        "private_key_pem": fixture["private"],
        "trusted_public_key_path": fixture["public"],
    }
    pointers_out = tmp_path / "digest-pointers"
    bundled_out = tmp_path / "digest-with-bundles"
    first = write_digest(out_dir=pointers_out, **kwargs)
    before = _tree_fingerprint(pointers_out)
    second = write_digest(out_dir=pointers_out, **kwargs)
    bundled = write_digest(out_dir=bundled_out, with_bundles=True, **kwargs)

    assert first == second
    assert first["manifest_hash"] == bundled["manifest_hash"]
    assert first["catalog_hash"] == bundled["catalog_hash"]
    assert first["selected_count"] == bundled["selected_count"]
    assert _tree_fingerprint(pointers_out) == before
    assert {path.name for path in pointers_out.iterdir()} == {
        "catalog", "digest-manifest.json", "digest.md",
    }
    assert not (pointers_out / "bundles").exists()
    assert not list(pointers_out.rglob("*.series.json"))

    pointers_markdown = (pointers_out / "digest.md").read_bytes()
    bundled_markdown = (bundled_out / "digest.md").read_bytes()
    assert pointers_markdown == bundled_markdown
    assert b'"observations"' not in pointers_markdown

    pointers_manifest = (pointers_out / "digest-manifest.json").read_bytes()
    bundled_manifest = (bundled_out / "digest-manifest.json").read_bytes()
    assert pointers_manifest == bundled_manifest
    edition = json.loads(pointers_manifest)
    assert edition["manifest_hash"] == commons.sha256_json(edition["manifest"])
    assert commons._verify_signature(edition["signature"]) == (True, "signature_ok")
    assert (pointers_out / edition["manifest"]["edition"]["catalog"]["path"]).is_file()
    for row in edition["manifest"]["edition"]["adjudications"]:
        content_hash = row["bundle_content_hash"]
        assert content_hash.encode("ascii") in pointers_markdown
        bundle = bundled_out / "bundles" / content_hash
        assert (bundle / "bundle.json").is_file()
        assert list((bundle / "inputs").glob("*.series.json"))


@pytest.mark.parametrize(("extra_args", "expected"), [([], False), (["--with-bundles"], True)])
def test_digest_cli_controls_bundle_packaging(monkeypatch, tmp_path, extra_args, expected):
    calls = []

    def fake_write_digest(*_args, **kwargs):
        calls.append(kwargs)
        return {
            "digest": "digest.md", "manifest": "digest-manifest.json",
            "selected_count": 1, "catalog_hash": "catalog-hash",
        }

    monkeypatch.setattr(digest, "write_digest", fake_write_digest)

    assert cli.main([
        "digest", "--ids", "decision-1", "--out", str(tmp_path / "out"), *extra_args,
    ]) == 0
    assert calls[0]["with_bundles"] is expected


def test_mcp_build_digest_returns_content_and_writes_or_mutates_nothing(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path)
    _point_defaults(monkeypatch, fixture)
    ledger_before = Path(fixture["decisions"]).read_bytes()
    tree_before = _tree_fingerprint(tmp_path)

    def forbidden_write(*_args, **_kwargs):
        raise AssertionError("read-only MCP digest attempted a file write")

    monkeypatch.setattr(Path, "write_text", forbidden_write)
    monkeypatch.setattr(Path, "write_bytes", forbidden_write)
    result = mcp_server.build_digest(["decision-1"], title="MCP digest", audience="reader")

    assert result["ok"] is True
    assert "CURATED SELECTION" in result["markdown"]
    assert result["metadata"]["selected_ids"] == ["decision-1"]
    assert Path(fixture["decisions"]).read_bytes() == ledger_before
    assert _tree_fingerprint(tmp_path) == tree_before


def test_mcp_build_digest_redacts_unexpected_structural_error(monkeypatch):
    operator_detail = "catalog path=/Users/operator/private/catalog.json api_key=raw-secret"

    def structural_failure(*_args, **_kwargs):
        raise KeyError(operator_detail)

    monkeypatch.setattr(digest, "compose_digest", structural_failure)

    result = mcp_server.build_digest(["decision-1"])
    rendered = json.dumps(result, sort_keys=True)

    assert result["ok"] is False
    assert result["routing_state"] == "engine_error"
    assert "Internal engine error; correlation ID" in result["error"]
    assert operator_detail not in rendered
    assert "raw-secret" not in rendered
    assert "/Users/operator" not in rendered
    assert "traceback" not in rendered.lower()


def test_mcp_build_digest_preserves_typed_user_facing_error(monkeypatch):
    def expected_failure(*_args, **_kwargs):
        raise DigestError("no signed catalog contains the requested adjudication")

    monkeypatch.setattr(digest, "compose_digest", expected_failure)

    assert mcp_server.build_digest(["missing"]) == {
        "ok": False,
        "error": "no signed catalog contains the requested adjudication",
    }
