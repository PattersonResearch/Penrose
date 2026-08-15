#!/usr/bin/env python3
"""Generate dashboard and website metadata from the canonical vocabulary schema."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from penrose.vocabulary import load_schema  # noqa: E402


DASHBOARD_PATH = ROOT / "dashboard" / "index.html"
WEBSITE_DATA_PATH = ROOT / "documentation" / "_generated" / "vocabulary.json"
BEGIN = "/* BEGIN GENERATED VOCABULARY — run scripts/generate_vocabulary.py */"
END = "/* END GENERATED VOCABULARY */"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, separators=(",", ": "))


def render_dashboard_block(schema: Mapping[str, Any]) -> str:
    glossary = [
        {"cat": row["category"], "term": row["term"], "def": row["definition"]}
        for row in schema["dashboard_glossary"]
    ]
    stages = [
        {
            "id": row["id"],
            "name": row["name"],
            "desc": row["description"],
            "kills": row["kills"],
        }
        for row in schema["pipeline"]["stages"]
    ]
    return (
        f"{BEGIN}\n"
        f"const GLOSSARY = {_json(glossary)};\n\n"
        f"const PIPELINE_STAGES = {_json(stages)};\n"
        f"{END}"
    )


def render_website_data(schema: Mapping[str, Any]) -> str:
    return _json(schema) + "\n"


def render_dashboard(index_html: str, block: str) -> str:
    start = index_html.find(BEGIN)
    end = index_html.find(END)
    if start < 0 or end < 0 or end < start:
        raise ValueError("dashboard generated-vocabulary markers are missing or out of order")
    end += len(END)
    return index_html[:start] + block + index_html[end:]


def generated_outputs(schema: Mapping[str, Any]) -> dict[Path, str]:
    dashboard = render_dashboard(
        DASHBOARD_PATH.read_text(encoding="utf-8"),
        render_dashboard_block(schema),
    )
    return {
        DASHBOARD_PATH: dashboard,
        WEBSITE_DATA_PATH: render_website_data(schema),
    }


def generate(*, check: bool = False) -> list[Path]:
    schema = load_schema()
    outputs = generated_outputs(schema)
    stale: list[Path] = []
    for path, expected in outputs.items():
        actual = path.read_text(encoding="utf-8") if path.is_file() else None
        if actual == expected:
            continue
        stale.append(path)
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected, encoding="utf-8")
    return stale


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if generated files are stale")
    args = parser.parse_args(argv)
    stale = generate(check=args.check)
    if args.check and stale:
        for path in stale:
            print(f"stale generated vocabulary: {path.relative_to(ROOT)}", file=sys.stderr)
        return 1
    if not args.check:
        for path in stale:
            print(f"generated {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
