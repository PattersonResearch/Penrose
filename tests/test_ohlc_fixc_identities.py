from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import yaml

from penrose.brain import Claim
from penrose.failures import EngineInvariantError
from penrose.pipeline import impl_gen, spec_gen
from penrose.pipeline.p1_ingest import IngestedSource


def _claim(*, statement: str = "A declared retry identity is testable.") -> Claim:
    return Claim(
        claim_id="fixc-c1",
        statement=statement,
        mechanism="unit",
        scope="unit",
        horizon="1d",
        source_id="fixc",
        source_span=statement,
        claimed_metric_quote="positive DSR",
        applicable_strategy_class="fixc_identity_unit",
    )


def _source() -> IngestedSource:
    return IngestedSource(
        source_id="fixc",
        title="fixc",
        text="unit",
        n_pages=1,
        n_chars=4,
        text_sha256="abc",
        injection_flags=[],
    )


def _lineage(parent_path, *, retry_id: str = "retryabc") -> dict:
    return {
        "revision": 2,
        "parent_spec_sha256": spec_gen.spec_content_sha256(
            parent_path.read_bytes()
        ),
        "parent_spec_path": str(parent_path),
        "retry_id": retry_id,
        "parent_module_sha256": "1" * 64,
        "evidence_sha256": "2" * 64,
        "feedback_sha256": "3" * 64,
        "catalog_snapshot_sha256": "4" * 64,
    }


def test_generate_spec_without_lineage_keeps_legacy_path_and_exact_yaml(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(spec_gen, "_now", lambda: "2026-07-28T12:00:00+00:00")
    claim = _claim()

    result = spec_gen.generate_spec(
        claim, _source(), use_llm=False, specs_dir=tmp_path, lineage=None
    )

    path = tmp_path / f"{claim.claim_id}.yaml"
    body = {key: value for key, value in result.items() if not key.startswith("_")}
    expected = (
        "# auto-generated ModuleSpec (F10) — review and implement\n"
        f"# claim: {claim.claim_id} · source: fixc\n"
        "# generated: 2026-07-28T12:00:00+00:00\n\n"
        + yaml.safe_dump(body, sort_keys=False, default_flow_style=False)
    )
    assert result["_path"] == str(path)
    assert path.read_text() == expected
    assert not (tmp_path / claim.claim_id).exists()
    assert "artifact_lineage" not in result
    assert "_spec_sha256" not in result


def test_lineage_mints_revision_child_and_freezes_parent_without_mutation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(spec_gen, "_now", lambda: "2026-07-28T12:00:00+00:00")
    claim = _claim()
    parent_path = tmp_path / f"{claim.claim_id}.yaml"
    spec_gen.generate_spec(claim, _source(), use_llm=False, specs_dir=tmp_path)
    parent_before = parent_path.read_bytes()
    lineage = _lineage(parent_path)

    child = spec_gen.generate_spec(
        claim,
        _source(),
        use_llm=False,
        specs_dir=tmp_path,
        lineage=lineage,
    )

    child_path = tmp_path / claim.claim_id / "r002-p7-retryabc.yaml"
    frozen_parent = (
        tmp_path
        / claim.claim_id
        / f"parent-{lineage['parent_spec_sha256']}.yaml"
    )
    assert parent_path.read_bytes() == parent_before
    assert frozen_parent.read_bytes() == parent_before
    assert child["_path"] == str(child_path)
    assert child_path.exists()
    assert child.spec_sha256 == spec_gen.spec_content_sha256(
        child_path.read_bytes()
    )
    assert child["_spec_sha256"] == child.spec_sha256
    assert child.attempt_audit["spec_sha256"] == child.spec_sha256
    assert child["artifact_lineage"] == {
        "schema_version": 1,
        "artifact_revision": 2,
        "kind": "p7_ohlcv_sibling_reconciliation",
        "retry_ordinal": 1,
        "retry_id": "retryabc",
        "parent_spec_sha256": lineage["parent_spec_sha256"],
        "parent_module_sha256": "1" * 64,
        "evidence_sha256": "2" * 64,
        "feedback_sha256": "3" * 64,
        "catalog_snapshot_sha256": "4" * 64,
    }
    assert yaml.safe_load(child_path.read_text())["artifact_lineage"] == child[
        "artifact_lineage"
    ]


def test_lineage_child_is_idempotent_for_same_bytes_and_rejects_collision(
    tmp_path, monkeypatch
):
    generated_at = {"value": "2026-07-28T12:00:00+00:00"}
    monkeypatch.setattr(spec_gen, "_now", lambda: generated_at["value"])
    claim = _claim()
    parent_path = tmp_path / f"{claim.claim_id}.yaml"
    spec_gen.generate_spec(claim, _source(), use_llm=False, specs_dir=tmp_path)
    lineage = _lineage(parent_path)

    first = spec_gen.generate_spec(
        claim, _source(), use_llm=False, specs_dir=tmp_path, lineage=lineage
    )
    child_path = tmp_path / claim.claim_id / "r002-p7-retryabc.yaml"
    first_bytes = child_path.read_bytes()
    second = spec_gen.generate_spec(
        claim, _source(), use_llm=False, specs_dir=tmp_path, lineage=lineage
    )

    assert child_path.read_bytes() == first_bytes
    assert second.spec_sha256 == first.spec_sha256

    generated_at["value"] = "2026-07-28T12:00:01+00:00"
    with pytest.raises(
        EngineInvariantError,
        match="immutable artifact already exists with different bytes",
    ):
        spec_gen.generate_spec(
            claim, _source(), use_llm=False, specs_dir=tmp_path, lineage=lineage
        )
    assert child_path.read_bytes() == first_bytes


def test_spec_content_hash_is_stable_and_has_one_serialized_content_domain():
    payload = "module_id: unit\ninputs: []\n"
    expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    assert spec_gen.spec_content_sha256(payload) == expected
    assert spec_gen.spec_content_sha256(payload.encode("utf-8")) == expected
    assert spec_gen.spec_content_sha256(memoryview(payload.encode("utf-8"))) == expected
    with pytest.raises(TypeError, match="serialized bytes or text"):
        spec_gen.spec_content_sha256({"module_id": "unit"})


_MODULE_SOURCE = """
__strategy_class__ = "fixc_identity_unit"

def run(bundle, claim, cost_frac):
    return {"ok": False, "reason": "data_unavailable: unit fixture"}
"""


def test_build_id_mints_distinct_module_namespace_and_module_identity(
    tmp_path, monkeypatch
):
    from penrose import config
    from penrose.pipeline import sandbox

    monkeypatch.setitem(
        config.LLM_ROLES,
        "module_implementer",
        [{"provider": "openai_compat", "model": "unit", "max_attempts": 1}],
    )
    monkeypatch.setattr(config, "AUTO_MODULES", tmp_path / "_auto")
    monkeypatch.setattr(config, "FIDELITY_CHECK", False)
    monkeypatch.setattr(impl_gen, "_generate_code", lambda *args, **kwargs: _MODULE_SOURCE)
    monkeypatch.setattr(
        sandbox,
        "run_in_container",
        lambda *args, **kwargs: {"ok": False, "reason": "data_unavailable: unit"},
    )
    monkeypatch.setattr(
        sandbox, "image_capability_receipt", lambda: {"image": "unit"}
    )

    def validate(path, mid, *args, **kwargs):
        return True, SimpleNamespace(
            __file__=str(path),
            __module_id__=mid,
            __auto_generated__=True,
        )

    monkeypatch.setattr(impl_gen, "_validate_module", validate)
    spec = {
        "module_id": "fixc-module",
        "strategy_class": "fixc_identity_unit",
        "claim_type": "trading_strategy",
        "claim_translation": "Test the declared retry identity.",
        "inputs": [],
        "signal_logic": "Use the declared signal.",
        "kill_criterion": "fails",
    }
    claim = _claim()

    parent = impl_gen.try_implement(
        spec, claim, object(), 0.001, use_llm=True, build_id=None
    )
    child = impl_gen.try_implement(
        spec, claim, object(), 0.001, use_llm=True, build_id="buildabc"
    )

    expected_parent_id = impl_gen._slug(f"{spec['module_id']}-{claim.claim_id}")
    expected_child_id = impl_gen._slug(
        f"{expected_parent_id}-p7r1-buildabc"
    )
    parent_path = tmp_path / "_auto" / expected_parent_id / "impl.py"
    child_path = tmp_path / "_auto" / expected_child_id / "impl.py"
    assert parent["module_id"] == expected_parent_id
    assert child["module_id"] == expected_child_id
    assert parent_path.exists()
    assert child_path.exists()
    assert child_path != parent_path
    assert child["module"] is not parent["module"]
    assert impl_gen.ast_module_meta(child_path.read_text())["module_id"] == (
        expected_child_id
    )
    assert "buildabc" in expected_child_id

    with pytest.raises(
        EngineInvariantError, match="refusing to reuse"
    ):
        impl_gen.try_implement(
            spec, claim, object(), 0.001, use_llm=True, build_id="buildabc"
        )
    assert parent_path.exists()
    assert child_path.exists()
