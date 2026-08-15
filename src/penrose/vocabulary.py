"""Validated access to Penrose's documentation vocabulary schema.

The schema is documentation metadata only.  It does not participate in verdict,
gate, routing, or confirmation decisions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Union


SCHEMA_PATH = Path(__file__).with_name("vocabulary.json")
AUDIENCE_IDS = {
    "operator", "researcher", "contributor", "module_author", "public_reader",
}
TOP_LEVEL_KEYS = {
    "schema_version", "audiences", "canonical_links", "verdicts",
    "routing_states", "kill_reasons", "gates", "pipeline", "dashboard_glossary",
}


class VocabularyError(ValueError):
    """The vocabulary schema is malformed or internally inconsistent."""


def _unique_object(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise VocabularyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def loads_schema(payload: str) -> dict[str, Any]:
    """Decode JSON without silently accepting duplicate object keys."""
    try:
        value = json.loads(payload, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        raise VocabularyError(f"invalid vocabulary JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise VocabularyError("vocabulary root must be an object")
    return value


def _required_text(row: Mapping[str, Any], keys: Iterable[str], context: str) -> None:
    for key in keys:
        if not isinstance(row.get(key), str) or not row[key]:
            raise VocabularyError(f"{context}.{key} must be non-empty text")


def _unique_ids(rows: Any, context: str) -> set[str]:
    if not isinstance(rows, list) or not rows:
        raise VocabularyError(f"{context} must be a non-empty list")
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise VocabularyError(f"{context}[{index}] must be an object")
        ident = row.get("id")
        if not isinstance(ident, str) or not ident:
            raise VocabularyError(f"{context}[{index}].id must be non-empty text")
        if ident in seen:
            raise VocabularyError(f"duplicate {context} id: {ident}")
        seen.add(ident)
    return seen


def _validate_audiences(row: Mapping[str, Any], context: str) -> None:
    audiences = row.get("audiences")
    if not isinstance(audiences, list) or not audiences:
        raise VocabularyError(f"{context}.audiences must be a non-empty list")
    unknown = set(audiences) - AUDIENCE_IDS
    if unknown:
        raise VocabularyError(f"{context}.audiences contains unknown ids: {sorted(unknown)}")


def validate_schema(schema: Mapping[str, Any]) -> None:
    """Validate required shape, references, ordering metadata, and unique IDs."""
    missing = TOP_LEVEL_KEYS - set(schema)
    if missing:
        raise VocabularyError(f"vocabulary is missing keys: {sorted(missing)}")
    if schema.get("schema_version") != 1:
        raise VocabularyError("schema_version must be 1")

    audience_ids = _unique_ids(schema["audiences"], "audiences")
    if audience_ids != AUDIENCE_IDS:
        raise VocabularyError(
            f"audiences must be exactly {sorted(AUDIENCE_IDS)}; got {sorted(audience_ids)}"
        )
    for row in schema["audiences"]:
        _required_text(row, ("label",), f"audiences.{row['id']}")

    link_ids = _unique_ids(schema["canonical_links"], "canonical_links")
    for row in schema["canonical_links"]:
        _required_text(row, ("label", "target"), f"canonical_links.{row['id']}")
        target = Path(row["target"].split("#", 1)[0])
        if target.is_absolute() or ".." in target.parts:
            raise VocabularyError(f"canonical link must be repository-relative: {row['target']}")
        _validate_audiences(row, f"canonical_links.{row['id']}")

    for collection in ("verdicts", "routing_states", "gates"):
        _unique_ids(schema[collection], collection)
        for row in schema[collection]:
            _required_text(row, ("label", "short_explanation", "canonical_link"),
                           f"{collection}.{row['id']}")
            if row["canonical_link"] not in link_ids:
                raise VocabularyError(
                    f"{collection}.{row['id']} references unknown canonical link "
                    f"{row['canonical_link']}"
                )
            _validate_audiences(row, f"{collection}.{row['id']}")

    for collection in ("verdicts", "routing_states"):
        for row in schema[collection]:
            _required_text(row, ("display", "verb"), f"{collection}.{row['id']}")

    _unique_ids(schema["kill_reasons"], "kill_reasons")
    for row in schema["kill_reasons"]:
        _required_text(row, ("sentence",), f"kill_reasons.{row['id']}")

    pipeline = schema["pipeline"]
    if not isinstance(pipeline, dict) or set(pipeline) != {"stages"}:
        raise VocabularyError("pipeline must contain only the ordered stages list")
    _unique_ids(pipeline["stages"], "pipeline.stages")
    for row in pipeline["stages"]:
        _required_text(row, ("name", "description", "canonical_link"),
                       f"pipeline.stages.{row['id']}")
        if not isinstance(row.get("kills"), bool):
            raise VocabularyError(f"pipeline.stages.{row['id']}.kills must be boolean")
        if row["canonical_link"] not in link_ids:
            raise VocabularyError(
                f"pipeline.stages.{row['id']} references unknown canonical link "
                f"{row['canonical_link']}"
            )
        _validate_audiences(row, f"pipeline.stages.{row['id']}")

    glossary = schema["dashboard_glossary"]
    if not isinstance(glossary, list) or not glossary:
        raise VocabularyError("dashboard_glossary must be a non-empty list")
    glossary_ids: set[str] = set()
    for index, row in enumerate(glossary):
        if not isinstance(row, dict):
            raise VocabularyError(f"dashboard_glossary[{index}] must be an object")
        _required_text(row, ("id", "category", "term", "definition"),
                       f"dashboard_glossary[{index}]")
        if row["id"] in glossary_ids:
            raise VocabularyError(f"duplicate dashboard_glossary id: {row['id']}")
        glossary_ids.add(row["id"])
        if row["category"] not in {"pipeline", "architecture", "data"}:
            raise VocabularyError(
                f"dashboard_glossary.{row['id']}.category is not supported"
            )
        _validate_audiences(row, f"dashboard_glossary.{row['id']}")


def load_schema(path: Union[Path, str] = SCHEMA_PATH) -> dict[str, Any]:
    schema = loads_schema(Path(path).read_text(encoding="utf-8"))
    validate_schema(schema)
    return schema
