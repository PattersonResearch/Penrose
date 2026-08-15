"""OHLC fix-C slice 1: immutable, revision-keyed spec-artifact lineage.

The parent spec is frozen content-addressed and NEVER overwritten; the child is
written to a distinct revision-keyed path; a hash/field mismatch fails closed.
"""
from __future__ import annotations

import pytest

from penrose.failures import EngineInvariantError
from penrose.pipeline.spec_gen import (
    _prepare_artifact_lineage,
    spec_content_sha256,
)


def _lineage(parent_path, parent_sha, **overrides):
    base = {
        "revision": 2,
        "parent_spec_sha256": parent_sha,
        "parent_spec_path": str(parent_path),
        "parent_module_sha256": "b" * 64,
        "retry_id": "abc123",
        "evidence_sha256": "c" * 64,
        "feedback_sha256": "d" * 64,
        "catalog_snapshot_sha256": "e" * 64,
    }
    base.update(overrides)
    return base


def test_spec_content_sha256_is_stable_and_bytes_or_str():
    payload = b"claim_type: formulaic_signal\n"
    digest = spec_content_sha256(payload)
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert spec_content_sha256(payload) == digest
    assert spec_content_sha256(payload.decode()) == digest


def test_lineage_freezes_parent_and_derives_distinct_child_without_overwrite(tmp_path):
    specs_dir = tmp_path / "_specs"
    claim_id = "src-c001"
    parent_path = specs_dir / f"{claim_id}.yaml"
    parent_path.parent.mkdir(parents=True)
    parent_bytes = b"claim_type: formulaic_signal\nsignal: price(sig)\n"
    parent_path.write_bytes(parent_bytes)
    parent_sha = spec_content_sha256(parent_bytes)

    artifact_lineage, child_path = _prepare_artifact_lineage(
        specs_dir, claim_id, _lineage(parent_path, parent_sha),
    )

    # The original parent file is untouched.
    assert parent_path.read_bytes() == parent_bytes
    # The parent is additionally frozen content-addressed under the claim dir.
    frozen = specs_dir / claim_id / f"parent-{parent_sha}.yaml"
    assert frozen.read_bytes() == parent_bytes
    # The child path is distinct + revision-keyed and does NOT yet exist (caller writes it).
    assert child_path == specs_dir / claim_id / "r002-p7-abc123.yaml"
    assert child_path != parent_path
    assert not child_path.exists()
    # The lineage block chains parent -> child with the verified hashes.
    assert artifact_lineage["artifact_revision"] == 2
    assert artifact_lineage["retry_ordinal"] == 1
    assert artifact_lineage["parent_spec_sha256"] == parent_sha
    assert artifact_lineage["kind"] == "p7_ohlcv_sibling_reconciliation"


def test_lineage_refuses_parent_hash_mismatch(tmp_path):
    specs_dir = tmp_path / "_specs"
    claim_id = "src-c001"
    parent_path = specs_dir / f"{claim_id}.yaml"
    parent_path.parent.mkdir(parents=True)
    parent_path.write_bytes(b"claim_type: formulaic_signal\n")

    with pytest.raises(EngineInvariantError, match="hash does not match"):
        _prepare_artifact_lineage(
            specs_dir, claim_id, _lineage(parent_path, "a" * 64),
        )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        ({"revision": 0}, "revision must be a positive integer"),
        ({"revision": True}, "revision must be a positive integer"),
        ({"retry_id": "bad id!"}, "unsafe retry_id"),
        ({"parent_spec_sha256": "nothex"}, "must be a SHA-256 digest"),
    ],
)
def test_lineage_refuses_malformed_fields(tmp_path, mutate, match):
    specs_dir = tmp_path / "_specs"
    claim_id = "src-c001"
    parent_path = specs_dir / f"{claim_id}.yaml"
    parent_path.parent.mkdir(parents=True)
    parent_bytes = b"claim_type: formulaic_signal\n"
    parent_path.write_bytes(parent_bytes)
    parent_sha = spec_content_sha256(parent_bytes)
    lineage = _lineage(parent_path, parent_sha, **mutate)
    # Keep a valid parent hash unless the mutation is specifically about it.
    if "parent_spec_sha256" not in mutate:
        lineage["parent_spec_sha256"] = parent_sha

    with pytest.raises(EngineInvariantError, match=match):
        _prepare_artifact_lineage(specs_dir, claim_id, lineage)


def test_lineage_missing_field_is_incomplete(tmp_path):
    specs_dir = tmp_path / "_specs"
    parent_path = specs_dir / "src-c001.yaml"
    parent_path.parent.mkdir(parents=True)
    parent_path.write_bytes(b"x\n")
    with pytest.raises(EngineInvariantError, match="incomplete"):
        _prepare_artifact_lineage(specs_dir, "src-c001", {"revision": 2})
