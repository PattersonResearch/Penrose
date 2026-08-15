#!/usr/bin/env python3
"""Flag coded values and raw-slug titles exposed by the dashboard."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


_SLUG = re.compile(r"^[A-Za-z0-9]+([_-][A-Za-z0-9]+)+$")
_PAGE_SUFFIX = re.compile(r"_p\d+$")
_ALL_CAPS_RUN = re.compile(r"^[A-Z]{12,}$")
_CHECK_NAMES = {
    1: "CHECK 1 — enum humanization coverage",
    2: "CHECK 2 — display-title slug scan",
}


def _clean_code(value: Any) -> str:
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return ""
    return str(value).strip()


def _humanized(row: Any, keys: tuple[str, ...]) -> bool:
    return isinstance(row, Mapping) and any(
        isinstance(row.get(key), str) and bool(row[key].strip()) for key in keys
    )


def enum_humanization_leaks(
    rows: Sequence[Mapping[str, Any]],
    schema: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return missing vocabulary coverage for coded values present in live decisions."""
    collections = {
        "verdict": ("verdicts", ("label", "display")),
        "routing_state": ("routing_states", ("label", "display")),
        "kill_reason": ("kill_reasons", ("sentence",)),
    }
    indexes: dict[str, dict[str, Any]] = {}
    for field, (collection, _keys) in collections.items():
        vocabulary_rows = schema.get(collection, [])
        indexes[field] = {
            _clean_code(row.get("id")): row
            for row in vocabulary_rows
            if isinstance(row, Mapping) and _clean_code(row.get("id"))
        }

    present = {field: set() for field in collections}
    verdict_ids = set(indexes["verdict"])
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        verdict = _clean_code(row.get("verdict"))
        if verdict:
            # Decision rows carry routing outcomes in the verdict slot. Anything outside
            # the closed verdict vocabulary is therefore checked as a routing state.
            field = "verdict" if verdict in verdict_ids else "routing_state"
            present[field].add(verdict)
        routing_state = _clean_code(row.get("routing_state"))
        if routing_state:
            present["routing_state"].add(routing_state)
        kill_reason = _clean_code(row.get("kill_reason"))
        if kill_reason:
            present["kill_reason"].add(kill_reason)

    leaks: list[dict[str, Any]] = []
    for field in ("verdict", "routing_state", "kill_reason"):
        _collection, human_keys = collections[field]
        for value in sorted(present[field]):
            if _humanized(indexes[field].get(value), human_keys):
                continue
            reason = (
                f"coded {field} value '{value}' is shown in the UI but has no "
                "human-readable vocabulary entry."
            )
            leaks.append({
                "check": 1,
                "field": field,
                "id": value,
                "value": value,
                "reason": reason,
            })
    return leaks


def _raw_slug_reason(value: str, source_id: str) -> str | None:
    if not value or re.search(r"\s", value):
        return None
    if value == source_id:
        return "title equals source_id"
    if _PAGE_SUFFIX.search(value):
        return "title ends with a page-number suffix"
    if _SLUG.fullmatch(value):
        return "title is a snake/kebab identifier"
    if len(value) >= 12 and _ALL_CAPS_RUN.fullmatch(value):
        return "title is an all-caps run of at least 12 characters"
    return None


def is_raw_slug(value: str, source_id: str) -> bool:
    """Return whether a whitespace-free display title matches the raw-slug heuristic."""
    return _raw_slug_reason(str(value).strip(), str(source_id).strip()) is not None


def display_title_leaks(
    titles: Mapping[str, Any],
    displayed_source_ids: Sequence[Any],
) -> list[dict[str, Any]]:
    """Return resolved dashboard titles that still look like raw identifiers."""
    displayed = {_clean_code(source_id) for source_id in displayed_source_ids}
    leaks: list[dict[str, Any]] = []
    for raw_source_id, raw_value in sorted(titles.items(), key=lambda item: str(item[0])):
        source_id = str(raw_source_id).strip()
        if source_id not in displayed:
            continue
        value = _clean_code(raw_value)
        heuristic = _raw_slug_reason(value, source_id)
        if heuristic is None:
            continue
        leaks.append({
            "check": 2,
            "field": "display_title",
            "id": source_id,
            "value": value,
            "reason": f"source '{source_id}' shows a raw-slug title: '{value}'",
            "heuristic": heuristic,
        })
    return leaks


def _read_error(check: int, field: str, reason: str) -> dict[str, Any]:
    return {
        "check": check,
        "field": field,
        "id": "",
        "value": "",
        "reason": reason,
        "error": True,
    }


def run_lint() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run both checks, returning leaks and fail-graceful data-access errors."""
    leaks: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    schema = None
    try:
        from penrose.vocabulary import load_schema

        schema = load_schema()
    except Exception as exc:  # noqa: BLE001 - lint must fail gracefully
        errors.append(_read_error(
            1, "vocabulary",
            f"could not read the vocabulary: {type(exc).__name__}: {exc}",
        ))

    decisions = None
    try:
        from penrose import config
        from penrose.decisions_io import latest_live_decisions

        decision_path = Path(config.DECISIONS_LOG)
        if not decision_path.is_file():
            # Fresh clone / empty corpus: nothing has reached the UI yet, so there is
            # nothing to lint. This is a clean PASS, not a read error.
            decisions = []
        else:
            decisions = latest_live_decisions(decision_path)
    except Exception as exc:  # noqa: BLE001 - lint must fail gracefully
        errors.append(_read_error(
            1, "decision_corpus",
            f"could not read the live decision corpus: {type(exc).__name__}: {exc}",
        ))

    if schema is not None and decisions is not None:
        try:
            leaks.extend(enum_humanization_leaks(decisions, schema))
        except Exception as exc:  # noqa: BLE001 - malformed inputs must not traceback
            errors.append(_read_error(
                1, "enum_values",
                f"could not check enum humanization: {type(exc).__name__}: {exc}",
            ))

    try:
        from penrose import views

        titles = views.source_display_titles()
        if not isinstance(titles, Mapping):
            raise TypeError("source_display_titles() did not return a mapping")
        source_rows = views.sources_view()
        if not isinstance(source_rows, list):
            raise TypeError("sources_view() did not return a list")
        # Scope the scan to titles reaching a rendered surface: lineage sources with
        # claims plus source IDs on the decision archive's canonical current rows.
        displayed_source_ids = {
            _clean_code(row.get("source_id"))
            for row in source_rows
            if isinstance(row, Mapping) and _clean_code(row.get("source_id"))
        }
        if decisions is not None:
            displayed_source_ids.update(
                _clean_code(row.get("source_id"))
                for row in decisions
                if isinstance(row, Mapping) and _clean_code(row.get("source_id"))
            )
        leaks.extend(display_title_leaks(titles, sorted(displayed_source_ids)))
    except Exception as exc:  # noqa: BLE001 - lint must fail gracefully
        errors.append(_read_error(
            2, "display_title",
            f"could not read dashboard source titles: {type(exc).__name__}: {exc}",
        ))

    return leaks, errors


def _print_report(
    leaks: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
    limit: int | None,
) -> None:
    visible_leaks = list(leaks[:limit]) if limit is not None else list(leaks)
    print("UI humanization lint")
    for check in (1, 2):
        print(f"\n{_CHECK_NAMES[check]}")
        findings = [
            finding for finding in [*visible_leaks, *errors]
            if finding.get("check") == check
        ]
        if not findings:
            hidden = any(finding.get("check") == check for finding in leaks)
            print("  leaks omitted by --limit" if hidden else "  no leaks")
            continue
        for finding in findings:
            prefix = "ERROR" if finding.get("error") else "LEAK"
            print(
                f"  {prefix} field={finding.get('field', '')} "
                f"id={finding.get('id', '')!r} value={finding.get('value', '')!r}"
            )
            print(f"    reason: {finding.get('reason', '')}")
            if finding.get("heuristic"):
                print(f"    heuristic: {finding['heuristic']}")
    omitted = len(leaks) - len(visible_leaks)
    if omitted:
        print(f"\n  ... {omitted} additional leak(s) omitted by --limit")
    if errors:
        print(f"\nui-humanization: ERROR ({len(leaks)} leak(s), {len(errors)} read error(s))")
    elif leaks:
        print(f"\nui-humanization: FAIL ({len(leaks)} raw coded field leak(s))")
    else:
        print("\nui-humanization: PASS (no raw coded fields reaching the UI)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable findings")
    parser.add_argument("--limit", type=int, help="limit the number of reported leaks")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    try:
        leaks, errors = run_lint()
        visible_leaks = leaks[:args.limit] if args.limit is not None else leaks
        if args.json:
            print(json.dumps([*visible_leaks, *errors], indent=2, sort_keys=True))
        else:
            _print_report(leaks, errors, args.limit)
        return 1 if leaks or errors else 0
    except Exception as exc:  # noqa: BLE001 - invariant #5: never expose a traceback
        message = f"ui-humanization: ERROR (lint could not complete: {type(exc).__name__}: {exc})"
        if args.json:
            print(json.dumps([{"error": True, "reason": message}], indent=2, sort_keys=True))
        else:
            print(message)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
