"""Deterministic smoke checks for the public static-site build."""

from __future__ import annotations

import json
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlsplit, unquote

import pytest

pytest.importorskip("markdown")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_site  # noqa: E402
from penrose.vocabulary import load_schema  # noqa: E402


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[Tuple[str, Optional[str]]]) -> None:
        if tag == "a":
            attributes = dict(attrs)
            href = attributes.get("href")
            if href:
                self.hrefs.append(href)


def navigation_pages() -> list[dict[str, object]]:
    navigation = json.loads((ROOT / "documentation" / "navigation.json").read_text(encoding="utf-8"))
    return [page for group in navigation["groups"] for page in group["pages"]]


def test_build_search_index_uses_canonical_entry_shape() -> None:
    navigation, pages = build_site.load_navigation()
    entries = build_site.build_search_index(
        navigation,
        pages,
        build_site.output_target_map(pages),
    )

    assert len(entries) == len(pages) + 1
    assert entries[0]["path"] == navigation["home"]
    assert [entry["path"] for entry in entries[1:]] == [page.source.as_posix() for page in pages]
    assert all(set(entry) == {"path", "title", "breadcrumb", "text"} for entry in entries)
    assert all(entry["title"] and entry["breadcrumb"] and entry["text"] for entry in entries)


def test_build_emits_pages_search_and_resolvable_internal_links(tmp_path: Path) -> None:
    output = tmp_path / "site"
    docs_count, search_count = build_site.build_site(output)

    pages = navigation_pages()
    assert docs_count == len(pages) + 1
    assert search_count >= 42
    assert (output / "index.html").is_file()
    assert "./docs/" in (output / "index.html").read_text(encoding="utf-8")
    assert "https://github.com/PattersonResearch/Penrose" in (output / "index.html").read_text(
        encoding="utf-8"
    )
    assert "YOUR_ORG" not in (output / "index.html").read_text(encoding="utf-8")

    generated_pages = [output / "docs" / str(page["path"]).replace(".md", ".html") for page in pages]
    assert all(path.is_file() for path in generated_pages)
    assert (output / "docs" / "index.html").is_file()
    assert len(list((output / "docs").rglob("*.html"))) == len(pages) + 1

    search_index = json.loads((output / "docs" / "search-index.json").read_text(encoding="utf-8"))
    assert len(search_index) >= 42
    assert all(entry["title"] and entry["url"] and entry["body"] for entry in search_index)
    assert json.loads((output / "docs" / "vocabulary.json").read_text(encoding="utf-8")) == load_schema()

    for html_path in (output / "docs").rglob("*.html"):
        parser = LinkParser()
        parser.feed(html_path.read_text(encoding="utf-8"))
        for href in parser.hrefs:
            parts = urlsplit(href)
            if not parts.path or parts.scheme or parts.netloc or href.startswith("//"):
                continue
            target = (html_path.parent / unquote(parts.path)).resolve()
            assert target.is_file() or target.is_dir(), f"Broken internal link {href} in {html_path}"


def test_missing_markdown_page_is_fail_soft() -> None:
    rendered, toc, text = build_site.render_markdown(
        Path("missing/page.md"),
        Path("docs/missing/page.html"),
        {},
    )
    assert "Page unavailable" in rendered
    assert toc == []
    assert "missing/page.md" in text
