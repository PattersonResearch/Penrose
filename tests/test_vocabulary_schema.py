"""W11 documentation vocabulary source-of-truth regressions."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from penrose.vocabulary import VocabularyError, load_schema, loads_schema, validate_schema
from scripts import generate_vocabulary


ROOT = Path(__file__).resolve().parents[1]


def _heading_anchors(markdown: str) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for line in markdown.splitlines():
        match = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if not match:
            continue
        slug = match.group(1).strip().lower()
        slug = re.sub(r"[`*_]", "", slug)
        slug = re.sub(r"[^\w\- ]", "", slug)
        slug = re.sub(r"\s+", "-", slug).strip("-")
        occurrence = counts.get(slug, 0)
        counts[slug] = occurrence + 1
        anchors.add(slug if occurrence == 0 else f"{slug}_{occurrence}")
    return anchors


def test_vocabulary_schema_is_well_formed_and_has_required_sections() -> None:
    schema = load_schema()

    assert schema["schema_version"] == 1
    assert set(schema) == {
        "schema_version", "audiences", "canonical_links", "verdicts",
        "routing_states", "kill_reasons", "gates", "pipeline", "dashboard_glossary",
    }
    assert {row["id"] for row in schema["audiences"]} == {
        "operator", "researcher", "contributor", "module_author", "public_reader",
    }
    assert {row["id"] for row in schema["kill_reasons"]} == {
        "in_sample_only", "no_oos_edge", "below_detection_floor", "data_unavailable",
        "overfit_cpcv", "unfaithful_spec", "unfaithful_module", "unfalsifiable",
        # Humanized sentences must cover every kill_reason the engine can emit, so
        # the report never falls back to the generic template (audit W-3).
        "cost_sensitive", "cost_contingent", "edge_ci_zero", "no_signal_alignment",
        "parameter_fragile", "portfolio_fragile",
        "regime_fragile", "regime_mismatch", "walk_forward_drift",
    }
    assert {"rejected_unfalsifiable", "rejected_infeasible", "needs_kind_review"} <= {
        row["id"] for row in schema["routing_states"]
    }


def test_vocabulary_json_rejects_duplicate_keys_and_duplicate_ids() -> None:
    with pytest.raises(VocabularyError, match="duplicate JSON key: schema_version"):
        loads_schema('{"schema_version": 1, "schema_version": 1}')

    schema = copy.deepcopy(load_schema())
    schema["verdicts"].append(copy.deepcopy(schema["verdicts"][0]))
    with pytest.raises(VocabularyError, match="duplicate verdicts id: kill"):
        validate_schema(schema)


def test_vocabulary_stage_order_matches_actual_pipeline_order() -> None:
    schema = load_schema()
    assert [row["id"] for row in schema["pipeline"]["stages"]] == [
        "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "G5", "P9",
    ]

    run_source = (ROOT / "src/penrose/pipeline/run.py").read_text(encoding="utf-8")
    assert run_source.index("# ---- P1: ingest") < run_source.index("# ---- P2: claim extraction")

    screening = (
        ROOT / "src/penrose/pipeline/run_services/claim_screening.py"
    ).read_text(encoding="utf-8")
    assert screening.index('record["stages"]["P3"]') < screening.index(
        'record["stages"]["P4"]'
    ) < screening.index('record["stages"]["P5"]')

    verdict = (ROOT / "src/penrose/pipeline/run_services/verdict.py").read_text(
        encoding="utf-8"
    )
    assert verdict.index("deps.p8_verdict") < verdict.index(
        'decision.metrics["corpus_isolation"]'
    )
    assert "P9 — human review gate" in (
        ROOT / "src/penrose/pipeline/p9_review.py"
    ).read_text(encoding="utf-8")


def test_generated_vocabulary_outputs_are_current() -> None:
    assert generate_vocabulary.generate(check=True) == []


def test_dashboard_glossary_and_pipeline_are_exact_schema_projections() -> None:
    schema = load_schema()
    block = generate_vocabulary.render_dashboard_block(schema)
    glossary_text, stages_text = re.search(
        r"const GLOSSARY = (\[.*\]);\n\nconst PIPELINE_STAGES = (\[.*\]);",
        block,
        flags=re.DOTALL,
    ).groups()

    assert json.loads(glossary_text) == [
        {"cat": row["category"], "term": row["term"], "def": row["definition"]}
        for row in schema["dashboard_glossary"]
    ]
    assert json.loads(stages_text) == [
        {
            "id": row["id"], "name": row["name"],
            "desc": row["description"], "kills": row["kills"],
        }
        for row in schema["pipeline"]["stages"]
    ]


def test_canonical_document_links_and_anchors_exist() -> None:
    schema = load_schema()
    for link in schema["canonical_links"]:
        relative, separator, fragment = link["target"].partition("#")
        path = ROOT / relative
        assert path.is_file(), f"missing canonical document: {link['target']}"
        assert separator and fragment, f"canonical link has no anchor: {link['target']}"
        anchors = _heading_anchors(path.read_text(encoding="utf-8"))
        assert fragment in anchors, f"missing canonical anchor: {link['target']}"
