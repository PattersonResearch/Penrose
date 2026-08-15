#!/usr/bin/env python3
"""Build the public Penrose landing page and documentation site.

The builder intentionally has no network or engine imports.  It reads only the
public landing mockup, the public documentation tree, and the declared
navigation, then writes a Cloudflare Pages-friendly static directory.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import posixpath
import re
import shutil
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit


ROOT = Path(__file__).resolve().parents[1]
LANDING_SOURCE = ROOT / "docs" / "penrose_landing.html"
DOCUMENTATION_ROOT = ROOT / "documentation"
NAVIGATION_SOURCE = DOCUMENTATION_ROOT / "navigation.json"
VOCABULARY_SOURCE = DOCUMENTATION_ROOT / "_generated" / "vocabulary.json"
REPOSITORY_URL = "https://github.com/PattersonResearch/Penrose"
ASSET_FILES = ("blackhole.jpg", "penrose-wordmark.png", "system-diagram.svg")


DOCS_CSS = r""":root {
  color-scheme: dark;
  --bg: #04050a;
  --panel: #080b14;
  --panel-raised: #0c1120;
  --text: #eaf0f8;
  --muted: #9fb0c4;
  --quiet: #6f8096;
  --line: rgba(124, 140, 255, .14);
  --line-strong: rgba(124, 140, 255, .28);
  --cyan: #2ee6ff;
  --purple: #8b6bff;
  --pink: #c98bd6;
  --green: #34e0a1;
  --sans: "IBM Plex Sans", sans-serif;
  --mono: "IBM Plex Mono", monospace;
}

* { box-sizing: border-box; }
html { min-width: 320px; background: var(--bg); scroll-behavior: smooth; }
body {
  margin: 0;
  color: var(--text);
  background:
    radial-gradient(70% 38% at 70% 0%, rgba(88, 75, 191, .12), transparent 72%),
    var(--bg);
  font-family: var(--sans);
  overflow-x: hidden;
}
a { color: inherit; text-decoration: none; }
button, input { font: inherit; }
button { color: inherit; }
::selection { color: #04101b; background: var(--cyan); }
::-webkit-scrollbar { width: 11px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: #1a2236; border-radius: 6px; }
::-webkit-scrollbar-thumb:hover { background: #2b3a5e; }

.mono { font-family: var(--mono); }
.docs-shell { min-height: 100vh; }
.docs-frame {
  display: grid;
  grid-template-columns: 278px minmax(0, 1fr);
  min-height: 100vh;
}

/* Sidebar */
.docs-sidebar {
  position: sticky;
  top: 0;
  z-index: 30;
  height: 100vh;
  overflow-y: auto;
  padding: 26px 18px 30px;
  border-right: 1px solid var(--line);
  background: rgba(5, 7, 14, .9);
  scrollbar-width: thin;
}
.sidebar-brand {
  display: flex;
  align-items: center;
  min-height: 34px;
  padding: 0 12px 25px;
}
.sidebar-brand img {
  display: block;
  width: 138px;
  height: auto;
  opacity: .96;
}
.sidebar-brand-mark {
  display: none;
  width: 29px;
  height: 29px;
  align-items: center;
  justify-content: center;
  border-radius: 9px;
  color: #eef3ff;
  background: radial-gradient(circle at 30% 30%, #7c5cff, #3b1d9e);
  font: 600 14px var(--mono);
}
.sidebar-home {
  display: block;
  margin: 0 0 14px;
  padding: 11px 12px;
  border: 1px solid transparent;
  border-radius: 9px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.25;
  transition: color .2s, background .2s, border-color .2s;
}
.sidebar-home:hover, .sidebar-home.is-current {
  color: var(--text);
  border-color: rgba(46, 230, 255, .18);
  background: rgba(46, 230, 255, .06);
}
.sidebar-home .home-kicker {
  display: block;
  margin-bottom: 5px;
  color: var(--cyan);
  font: 10px var(--mono);
  letter-spacing: 1.5px;
  text-transform: uppercase;
}
.sidebar-group {
  margin: 0;
  padding: 17px 0 8px;
  border-top: 1px solid rgba(124, 140, 255, .11);
}
.sidebar-group-title {
  padding: 0 12px 8px;
  color: #6f8096;
  font: 10px var(--mono);
  letter-spacing: 1.7px;
  text-transform: uppercase;
}
.sidebar-link {
  display: block;
  margin: 2px 0;
  padding: 8px 12px;
  border: 1px solid transparent;
  border-radius: 8px;
  color: #9aaac0;
  font-size: 13px;
  line-height: 1.35;
  transition: color .2s, background .2s, border-color .2s, transform .2s;
}
.sidebar-link:hover {
  color: var(--text);
  background: rgba(124, 140, 255, .06);
  transform: translateX(2px);
}
.sidebar-link.is-current {
  color: #e8fbff;
  border-color: rgba(46, 230, 255, .2);
  background: linear-gradient(90deg, rgba(46, 230, 255, .1), rgba(139, 107, 255, .07));
  box-shadow: inset 2px 0 var(--cyan);
}

/* Main shell and top bar */
.docs-main-shell { min-width: 0; }
.docs-topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  align-items: center;
  gap: 20px;
  min-height: 70px;
  padding: 13px 42px;
  border-bottom: 1px solid var(--line);
  background: rgba(4, 5, 10, .78);
  backdrop-filter: blur(16px);
}
.docs-topbar-title {
  flex: 0 1 auto;
  color: #dbe5f1;
  font-size: 14px;
  font-weight: 600;
  white-space: nowrap;
}
.docs-topbar-title .slash { margin: 0 7px; color: #50617d; }
.docs-topbar-title .subtle { color: var(--quiet); font-weight: 400; }
.docs-search {
  position: relative;
  flex: 1 1 360px;
  max-width: 440px;
  margin-left: auto;
}
.docs-search input {
  width: 100%;
  height: 38px;
  padding: 0 40px 0 39px;
  outline: 0;
  border: 1px solid rgba(124, 140, 255, .2);
  border-radius: 9px;
  color: var(--text);
  background: rgba(8, 11, 20, .86);
  font-size: 13px;
  transition: border-color .2s, box-shadow .2s;
}
.docs-search input::placeholder { color: #70819a; }
.docs-search input:focus {
  border-color: rgba(46, 230, 255, .55);
  box-shadow: 0 0 0 3px rgba(46, 230, 255, .08);
}
.docs-search .search-icon {
  position: absolute;
  top: 11px;
  left: 13px;
  width: 15px;
  height: 15px;
  color: #7e90a7;
  pointer-events: none;
}
.docs-search .shortcut {
  position: absolute;
  top: 8px;
  right: 9px;
  padding: 3px 6px;
  border: 1px solid rgba(124, 140, 255, .16);
  border-radius: 5px;
  color: #647690;
  font: 10px var(--mono);
  pointer-events: none;
}
.search-results {
  position: absolute;
  top: calc(100% + 9px);
  right: 0;
  left: 0;
  display: none;
  overflow: hidden;
  border: 1px solid rgba(124, 140, 255, .24);
  border-radius: 11px;
  background: #0a0e19;
  box-shadow: 0 18px 45px rgba(0, 0, 0, .45);
}
.search-results.is-visible { display: block; }
.search-result {
  display: block;
  padding: 11px 14px;
  border-bottom: 1px solid rgba(124, 140, 255, .1);
  transition: background .15s;
}
.search-result:last-child { border-bottom: 0; }
.search-result:hover, .search-result:focus { outline: 0; background: rgba(124, 140, 255, .1); }
.search-result-title { color: #eaf5ff; font-size: 13px; font-weight: 600; }
.search-result-crumb { margin-top: 4px; color: #788aa3; font: 10px var(--mono); }
.search-empty { padding: 14px; color: #8091a8; font-size: 12px; line-height: 1.5; }
.site-link {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  flex: none;
  color: #9fb0c4;
  font-size: 12px;
  transition: color .2s;
  white-space: nowrap;
}
.site-link:hover { color: var(--cyan); }
.site-link svg { width: 14px; height: 14px; }

/* Reading area */
.docs-content-layout {
  display: grid;
  grid-template-columns: minmax(0, 760px) 188px;
  align-items: start;
  gap: 64px;
  max-width: 1130px;
  margin: 0 auto;
  padding: 53px 42px 78px;
}
.docs-article { min-width: 0; }
.breadcrumbs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 22px;
  color: #70819a;
  font: 10.5px var(--mono);
  letter-spacing: .3px;
}
.breadcrumbs .current { color: #aab9cd; }
.breadcrumbs .separator { color: #3d4b66; }
.markdown-body {
  color: #c8d3e0;
  font-size: 15.5px;
  line-height: 1.78;
}
.markdown-body h1, .markdown-body h2, .markdown-body h3,
.markdown-body h4, .markdown-body h5, .markdown-body h6 {
  position: relative;
  scroll-margin-top: 95px;
  color: #f0f5fb;
  line-height: 1.25;
  font-weight: 600;
  letter-spacing: -.45px;
}
.markdown-body h1 {
  margin: 0 0 24px;
  font-size: clamp(34px, 5vw, 47px);
  letter-spacing: -1.6px;
  background: linear-gradient(120deg, #eaf6ff 0%, #b9c7ff 54%, #e5b9e4 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.markdown-body h2 {
  margin: 55px 0 16px;
  padding-top: 4px;
  font-size: 27px;
  border-top: 1px solid rgba(124, 140, 255, .12);
}
.markdown-body h3 { margin: 36px 0 12px; font-size: 20px; color: #dfe9f5; }
.markdown-body h4 { margin: 28px 0 10px; font-size: 17px; color: #d6e2ee; }
.markdown-body p { margin: 0 0 18px; }
.markdown-body a {
  color: #76e9ff;
  text-decoration: underline;
  text-decoration-color: rgba(118, 233, 255, .35);
  text-underline-offset: 3px;
  transition: color .2s, text-decoration-color .2s;
}
.markdown-body a:hover { color: #c9bdff; text-decoration-color: currentColor; }
.markdown-body strong { color: #eef4fb; font-weight: 600; }
.markdown-body em { color: #d6c9e9; }
.markdown-body ul, .markdown-body ol { margin: 0 0 21px; padding-left: 27px; }
.markdown-body li { margin: 5px 0; padding-left: 4px; }
.markdown-body li::marker { color: #7888ff; }
.markdown-body blockquote {
  margin: 27px 0;
  padding: 17px 22px;
  border-left: 3px solid var(--cyan);
  border-radius: 0 10px 10px 0;
  color: #b9c9dc;
  background: linear-gradient(90deg, rgba(46, 230, 255, .08), rgba(139, 107, 255, .04));
}
.markdown-body blockquote p:last-child { margin-bottom: 0; }
.markdown-body :not(pre) > code {
  padding: 2px 6px;
  border: 1px solid rgba(124, 140, 255, .17);
  border-radius: 5px;
  color: #d7f3fb;
  background: rgba(124, 140, 255, .09);
  font: .88em var(--mono);
}
.markdown-body pre {
  overflow-x: auto;
  margin: 23px 0 27px;
  padding: 18px 19px;
  border: 1px solid rgba(124, 140, 255, .18);
  border-radius: 11px;
  color: #d9e8f3;
  background: #070912;
  box-shadow: inset 0 1px rgba(255, 255, 255, .025);
  font: 13px/1.7 var(--mono);
}
.markdown-body pre code { font: inherit; }
.markdown-body .codehilite { margin: 23px 0 27px; }
.markdown-body .codehilite pre { margin: 0; }
.markdown-body .codehilite .hll { background-color: rgba(139, 107, 255, .13); }
.markdown-body .codehilite .c, .markdown-body .codehilite .cm,
.markdown-body .codehilite .c1, .markdown-body .codehilite .cs { color: #687b96; }
.markdown-body .codehilite .k, .markdown-body .codehilite .kd,
.markdown-body .codehilite .kn { color: #c8a5ff; }
.markdown-body .codehilite .s, .markdown-body .codehilite .s1,
.markdown-body .codehilite .s2 { color: #a9e6ba; }
.markdown-body .codehilite .nb, .markdown-body .codehilite .nf,
.markdown-body .codehilite .nc { color: #78e6ff; }
.markdown-body .codehilite .mi, .markdown-body .codehilite .mf { color: #e9b8da; }
.markdown-body table {
  width: 100%;
  margin: 25px 0 29px;
  border-collapse: separate;
  border-spacing: 0;
  overflow: hidden;
  border: 1px solid rgba(124, 140, 255, .18);
  border-radius: 10px;
  font-size: 14px;
}
.markdown-body th, .markdown-body td {
  padding: 11px 13px;
  border-right: 1px solid rgba(124, 140, 255, .11);
  border-bottom: 1px solid rgba(124, 140, 255, .11);
  text-align: left;
  vertical-align: top;
}
.markdown-body th:last-child, .markdown-body td:last-child { border-right: 0; }
.markdown-body tr:last-child td { border-bottom: 0; }
.markdown-body th { color: #e6effa; background: rgba(124, 140, 255, .09); font-weight: 600; }
.markdown-body td { color: #b8c7d8; background: rgba(8, 11, 20, .68); }
.markdown-body hr { margin: 38px 0; border: 0; border-top: 1px solid rgba(124, 140, 255, .14); }
.markdown-body img { max-width: 100%; height: auto; border-radius: 9px; }
.markdown-body dl { margin: 0 0 22px; }
.markdown-body dt { color: #e6effa; font-weight: 600; }
.markdown-body dd { margin: 4px 0 17px 20px; }
.page-unavailable {
  padding: 17px 20px;
  border: 1px solid rgba(233, 168, 212, .25);
  border-radius: 10px;
  color: #cbbdd0;
  background: rgba(233, 168, 212, .06);
}
.page-unavailable strong { display: block; margin-bottom: 5px; color: #f0cde6; }
.page-unavailable p { margin: 0; font-size: 14px; }

/* On this page and page navigation */
.docs-toc-wrap { position: sticky; top: 97px; min-width: 0; }
.docs-toc-title {
  margin: 0 0 12px;
  color: #8293ab;
  font: 10px var(--mono);
  letter-spacing: 1.7px;
  text-transform: uppercase;
}
.docs-toc { border-left: 1px solid rgba(124, 140, 255, .16); }
.docs-toc a {
  display: block;
  padding: 5px 0 5px 14px;
  color: #74869f;
  font-size: 11.5px;
  line-height: 1.4;
  transition: color .2s, border-color .2s;
}
.docs-toc a.level-3 { padding-left: 25px; color: #5e718b; }
.docs-toc a:hover { color: var(--cyan); }
.page-nav {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
  margin-top: 76px;
  padding-top: 20px;
  border-top: 1px solid rgba(124, 140, 255, .14);
}
.page-nav-link {
  display: flex;
  flex-direction: column;
  min-height: 72px;
  padding: 13px 15px;
  border: 1px solid rgba(124, 140, 255, .15);
  border-radius: 10px;
  background: rgba(8, 11, 20, .66);
  transition: border-color .2s, background .2s, transform .2s;
}
.page-nav-link.next { text-align: right; align-items: flex-end; }
.page-nav-link:hover { border-color: rgba(46, 230, 255, .35); background: rgba(46, 230, 255, .05); transform: translateY(-2px); }
.page-nav-link .direction { color: #71849e; font: 10px var(--mono); letter-spacing: 1px; text-transform: uppercase; }
.page-nav-link .page-name { margin-top: 7px; color: #dce8f5; font-size: 13px; font-weight: 600; }
.docs-footer { margin-top: 34px; color: #5f718a; font: 10.5px var(--mono); line-height: 1.7; }

.docs-mobilebar {
  display: none;
  position: sticky;
  top: 0;
  z-index: 45;
  align-items: center;
  justify-content: space-between;
  min-height: 52px;
  padding: 9px 15px;
  border-bottom: 1px solid var(--line);
  background: rgba(4, 5, 10, .92);
  backdrop-filter: blur(16px);
}
.mobile-brand { display: inline-flex; align-items: center; gap: 9px; }
.mobile-brand-mark {
  display: inline-flex;
  width: 27px;
  height: 27px;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
  color: #eef3ff;
  background: radial-gradient(circle at 30% 30%, #7c5cff, #3b1d9e);
  font: 600 13px var(--mono);
}
.mobile-brand-name { color: #eaf0f8; font: 600 12px var(--mono); letter-spacing: 2px; }
.menu-button {
  display: inline-flex;
  width: 34px;
  height: 34px;
  align-items: center;
  justify-content: center;
  border: 1px solid rgba(124, 140, 255, .2);
  border-radius: 8px;
  background: rgba(124, 140, 255, .07);
  cursor: pointer;
}
.menu-button svg { width: 18px; height: 18px; }
.sidebar-backdrop { display: none; }

@media (max-width: 1180px) {
  .docs-content-layout { grid-template-columns: minmax(0, 760px); max-width: 900px; }
  .docs-toc-wrap { display: none; }
}
@media (max-width: 900px) {
  .docs-mobilebar { display: flex; }
  .docs-frame { display: block; min-height: 0; }
  .docs-sidebar {
    position: fixed;
    top: 0;
    bottom: 0;
    left: 0;
    width: min(300px, calc(100vw - 35px));
    height: 100vh;
    transform: translateX(-105%);
    transition: transform .25s ease;
    box-shadow: 18px 0 50px rgba(0, 0, 0, .42);
  }
  .docs-sidebar.is-open { transform: translateX(0); }
  .sidebar-backdrop.is-open {
    display: block;
    position: fixed;
    inset: 0;
    z-index: 29;
    background: rgba(0, 0, 0, .55);
  }
  .docs-topbar { top: 52px; min-height: 65px; padding: 11px 18px; gap: 11px; }
  .docs-topbar-title { display: none; }
  .docs-search { flex-basis: auto; max-width: none; }
  .site-link { font-size: 11px; }
  .site-link span { display: none; }
  .docs-content-layout { display: block; padding: 34px 20px 58px; }
  .markdown-body { font-size: 15px; line-height: 1.72; }
  .markdown-body h2 { margin-top: 43px; font-size: 24px; }
  .page-nav { margin-top: 57px; }
}
@media (max-width: 520px) {
  .docs-search .shortcut { display: none; }
  .docs-search input { padding-right: 14px; }
  .site-link { display: none; }
  .markdown-body h1 { font-size: 34px; }
  .markdown-body table { display: block; overflow-x: auto; white-space: nowrap; }
  .page-nav { grid-template-columns: 1fr; }
  .page-nav-link.next { text-align: left; align-items: flex-start; }
}
"""


DOCS_JS = r"""
(() => {
  "use strict";

  const page = document.querySelector("[data-docs-page]");
  if (!page) return;

  const sidebar = document.querySelector(".docs-sidebar");
  const menuButton = document.querySelector(".menu-button");
  const backdrop = document.querySelector(".sidebar-backdrop");

  const setSidebarOpen = (open) => {
    if (!sidebar || !menuButton || !backdrop) return;
    sidebar.classList.toggle("is-open", open);
    backdrop.classList.toggle("is-open", open);
    menuButton.setAttribute("aria-expanded", String(open));
  };

  if (menuButton) menuButton.addEventListener("click", () => {
    setSidebarOpen(!sidebar.classList.contains("is-open"));
  });
  if (backdrop) backdrop.addEventListener("click", () => setSidebarOpen(false));
  document.querySelectorAll(".sidebar-link, .sidebar-home").forEach((link) => {
    link.addEventListener("click", () => setSidebarOpen(false));
  });

  const input = document.querySelector("#docs-search");
  const results = document.querySelector("#search-results");
  let searchIndex = [];
  let searchLoaded = false;
  let searchError = false;

  const clearResults = () => {
    if (!results) return;
    results.replaceChildren();
    results.classList.remove("is-visible");
  };

  const showMessage = (message) => {
    if (!results) return;
    results.replaceChildren();
    const empty = document.createElement("div");
    empty.className = "search-empty";
    empty.textContent = message;
    results.appendChild(empty);
    results.classList.add("is-visible");
  };

  const showResults = (query) => {
    if (!results || !input) return;
    const normalized = query.trim().toLowerCase();
    if (!normalized) {
      clearResults();
      return;
    }
    if (searchError) {
      showMessage("Search is unavailable in this file view. Try the site over a static server.");
      return;
    }
    if (!searchLoaded) {
      showMessage("Loading documentation search…");
      return;
    }

    const matches = searchIndex
      .map((item, order) => {
        const title = String(item.title || "");
        const breadcrumb = String(item.breadcrumb || "");
        const body = String(item.body || "");
        let score = order;
        if (title.toLowerCase().includes(normalized)) score -= 10000;
        else if (breadcrumb.toLowerCase().includes(normalized)) score -= 5000;
        else if (body.toLowerCase().includes(normalized)) score -= 1000;
        else return null;
        return { item, score };
      })
      .filter(Boolean)
      .sort((a, b) => a.score - b.score)
      .slice(0, 8);

    results.replaceChildren();
    if (!matches.length) {
      showMessage("No documentation pages matched that search.");
      return;
    }

    const indexUrl = new URL(page.dataset.searchIndex, document.baseURI);
    matches.forEach(({ item }) => {
      const link = document.createElement("a");
      link.className = "search-result";
      link.href = new URL(item.url, indexUrl).href;
      const title = document.createElement("div");
      title.className = "search-result-title";
      title.textContent = item.title || "Untitled page";
      const crumb = document.createElement("div");
      crumb.className = "search-result-crumb";
      crumb.textContent = item.breadcrumb || "Penrose documentation";
      link.append(title, crumb);
      link.addEventListener("click", () => setSidebarOpen(false));
      results.appendChild(link);
    });
    results.classList.add("is-visible");
  };

  if (input && results) {
    input.addEventListener("input", () => showResults(input.value));
    input.addEventListener("focus", () => {
      if (input.value.trim()) showResults(input.value);
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        input.value = "";
        clearResults();
        input.blur();
      }
    });
    document.addEventListener("click", (event) => {
      if (!input.closest(".docs-search").contains(event.target)) clearResults();
    });
    fetch(page.dataset.searchIndex)
      .then((response) => {
        if (!response.ok) throw new Error("search index request failed");
        return response.json();
      })
      .then((data) => {
        searchIndex = Array.isArray(data) ? data : [];
        searchLoaded = true;
        if (input.value.trim()) showResults(input.value);
      })
      .catch(() => {
        searchError = true;
        if (input.value.trim()) showResults(input.value);
      });
  }

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (input) input.focus();
    }
  });
})();
"""


@dataclass(frozen=True)
class NavigationPage:
    title: str
    source: Path
    group: str
    dashboard_key: Optional[str] = None

    @property
    def output(self) -> Path:
        return self.source.with_suffix(".html")


class TextExtractor(HTMLParser):
    """Extract searchable text from rendered Markdown without a dependency."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        return " ".join(self.parts)


class TocExtractor(HTMLParser):
    """Collect the h2/h3 anchors created by Markdown's toc extension."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.current: Optional[Dict[str, object]] = None
        self.items: List[Dict[str, object]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag not in {"h2", "h3"}:
            return
        attributes = dict(attrs)
        self.current = {
            "level": int(tag[1]),
            "id": attributes.get("id") or "",
            "parts": [],
        }

    def handle_data(self, data: str) -> None:
        if self.current is not None and data.strip():
            parts = self.current["parts"]
            assert isinstance(parts, list)
            parts.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if self.current is None or tag not in {"h2", "h3"}:
            return
        parts = self.current["parts"]
        assert isinstance(parts, list)
        label = " ".join(str(part) for part in parts)
        anchor = str(self.current["id"])
        if anchor and label:
            self.items.append({"level": self.current["level"], "id": anchor, "label": label})
        self.current = None


def require_markdown():
    try:
        import markdown  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised in a bare clone
        raise SystemExit(
            "The static-site build needs Python-Markdown. Install it in the build environment "
            "with '.venv/bin/pip install markdown'."
        ) from exc
    return markdown


def html_attr(value: object) -> str:
    return html_lib.escape(str(value), quote=True)


def relative_href(from_dir: Path, target: Path) -> str:
    """Return a POSIX relative URL from one output directory to one output file."""

    value = os.path.relpath(target.as_posix(), start=from_dir.as_posix())
    return Path(value).as_posix()


def relative_directory_href(from_dir: Path, target_dir: Path) -> str:
    value = os.path.relpath(target_dir.as_posix(), start=from_dir.as_posix())
    if value == ".":
        return "./"
    return Path(value).as_posix().rstrip("/") + "/"


def load_navigation() -> Tuple[dict, List[NavigationPage]]:
    try:
        navigation = json.loads(NAVIGATION_SOURCE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Unable to read {NAVIGATION_SOURCE}: {exc}") from exc

    pages: List[NavigationPage] = []
    seen: set[str] = set()
    for group in navigation.get("groups", []):
        group_title = str(group.get("title", "Documentation"))
        for page in group.get("pages", []):
            raw_path = str(page.get("path", ""))
            source = Path(raw_path)
            if not raw_path or source.is_absolute() or ".." in source.parts:
                raise SystemExit(f"Invalid documentation path in navigation.json: {raw_path!r}")
            if source.suffix.lower() != ".md":
                raise SystemExit(f"Navigation page is not Markdown: {raw_path!r}")
            source_key = source.as_posix()
            if source_key in seen:
                raise SystemExit(f"Duplicate documentation path in navigation.json: {raw_path!r}")
            seen.add(source_key)
            pages.append(
                NavigationPage(
                    title=str(page.get("title", source.stem.replace("-", " ").title())),
                    source=source,
                    group=group_title,
                    dashboard_key=str(page["dashboard_key"]) if page.get("dashboard_key") else None,
                )
            )
    if not pages:
        raise SystemExit("navigation.json does not declare any documentation pages")
    return navigation, pages


def load_website_vocabulary() -> dict:
    """Load generated documentation metadata without importing the engine."""
    try:
        vocabulary = json.loads(VOCABULARY_SOURCE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Unable to read {VOCABULARY_SOURCE}: {exc}") from exc
    required = {
        "schema_version", "audiences", "canonical_links", "verdicts",
        "routing_states", "gates", "pipeline", "dashboard_glossary",
    }
    if not isinstance(vocabulary, dict) or required - set(vocabulary):
        raise SystemExit(f"Invalid generated website vocabulary: {VOCABULARY_SOURCE}")
    return vocabulary


def read_source(source: Path) -> Optional[str]:
    path = DOCUMENTATION_ROOT / source
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SystemExit(f"Unable to read documentation page {path}: {exc}") from exc


def output_target_map(pages: Sequence[NavigationPage]) -> Dict[str, Path]:
    targets = {page.source.as_posix(): page.output for page in pages}
    targets["README.md"] = Path("README.html")
    targets["SUMMARY.md"] = Path("index.html")
    targets["navigation.json"] = Path("navigation.json")
    return targets


def rewrite_internal_link(
    url: str,
    source: Path,
    current_output: Path,
    target_map: Dict[str, Path],
) -> str:
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or parts.path.startswith("/") or url.startswith("//"):
        return url
    if not parts.path:
        return url

    source_path = posixpath.normpath(posixpath.join(source.parent.as_posix(), parts.path))
    target = target_map.get(source_path)
    if target is None:
        return url

    target_output = Path("docs") / target
    new_path = relative_href(current_output.parent, target_output)
    return urlunsplit(("", "", new_path, parts.query, parts.fragment))


_HREF_RE = re.compile(r"(<a\b[^>]*?\bhref\s*=\s*)([\"'])(.*?)(\2)", re.IGNORECASE | re.DOTALL)


def rewrite_internal_links(
    rendered: str,
    source: Path,
    current_output: Path,
    target_map: Dict[str, Path],
) -> str:
    def replace(match: re.Match[str]) -> str:
        original = html_lib.unescape(match.group(3))
        rewritten = rewrite_internal_link(original, source, current_output, target_map)
        return f"{match.group(1)}{match.group(2)}{html_lib.escape(rewritten, quote=True)}{match.group(4)}"

    return _HREF_RE.sub(replace, rendered)


def render_markdown(
    source: Path,
    current_output: Path,
    target_map: Dict[str, Path],
) -> Tuple[str, List[Dict[str, object]], str]:
    markdown_source = read_source(source)
    if markdown_source is None:
        unavailable = (
            '<div class="page-unavailable">'
            "<strong>Page unavailable</strong>"
            f"<p>The source page <code>{html_attr(source.as_posix())}</code> is not present in this build.</p>"
            "</div>"
        )
        return unavailable, [], "Page unavailable " + source.as_posix()

    markdown = require_markdown()
    converter = markdown.Markdown(
        extensions=["fenced_code", "tables", "toc", "sane_lists", "attr_list", "codehilite"],
        extension_configs={
            "toc": {"permalink": False},
            "codehilite": {"guess_lang": False},
        },
        output_format="html",
    )
    rendered = converter.convert(markdown_source)
    rendered = rewrite_internal_links(rendered, source, current_output, target_map)

    toc_parser = TocExtractor()
    toc_parser.feed(rendered)
    text_parser = TextExtractor()
    text_parser.feed(rendered)
    return rendered, toc_parser.items, text_parser.text()


def build_search_index(
    navigation: dict,
    pages: Sequence[NavigationPage],
    target_map: Dict[str, Path],
) -> List[Dict[str, str]]:
    """Build the canonical documentation search corpus in navigation order."""
    home_source = Path(str(navigation.get("home", "README.md")))
    home_title = str(navigation.get("title", "Penrose documentation"))
    _rendered, _toc, home_text = render_markdown(
        home_source,
        Path("docs/index.html"),
        target_map,
    )
    entries = [
        {
            "path": home_source.as_posix(),
            "title": home_title,
            "breadcrumb": f"Introduction / {home_title}",
            "text": home_text,
        }
    ]
    for page in pages:
        _rendered, _toc, text = render_markdown(
            page.source,
            Path("docs") / page.output,
            target_map,
        )
        entries.append(
            {
                "path": page.source.as_posix(),
                "title": page.title,
                "breadcrumb": f"{page.group} / {page.title}",
                "text": text,
            }
        )
    return entries


def render_breadcrumbs(group: str, title: str) -> str:
    return (
        '<div class="breadcrumbs" aria-label="Breadcrumb">'
        f'<span>{html_attr(group)}</span><span class="separator">/</span>'
        f'<span class="current">{html_attr(title)}</span></div>'
    )


def render_sidebar(
    navigation: dict,
    pages: Sequence[NavigationPage],
    current_output: Path,
    site_root: Path,
) -> str:
    home_target = Path("docs/index.html")
    home_href = relative_href(current_output.parent, home_target)
    landing_href = relative_directory_href(current_output.parent, site_root)
    wordmark_href = relative_href(current_output.parent, Path("assets/penrose-wordmark.png"))
    current_is_home = current_output == home_target

    groups: List[str] = []
    groups.append(
        f'<a class="sidebar-brand" href="{html_attr(landing_href)}" aria-label="Penrose home">'
        f'<img src="{html_attr(wordmark_href)}" alt="Penrose" />'
        '<span class="sidebar-brand-mark" aria-hidden="true">P</span></a>'
    )
    home_class = " is-current" if current_is_home else ""
    home_aria = ' aria-current="page"' if current_is_home else ""
    groups.append(
        f'<a class="sidebar-home{home_class}" href="{html_attr(home_href)}"{home_aria}>'
        '<span class="home-kicker">Docs home</span>Penrose documentation</a>'
    )

    page_index = {page.source: page for page in pages}
    for group in navigation.get("groups", []):
        group_title = str(group.get("title", "Documentation"))
        group_html = [
            '<section class="sidebar-group">',
            f'<div class="sidebar-group-title">{html_attr(group_title)}</div>',
        ]
        for raw_page in group.get("pages", []):
            source = Path(str(raw_page.get("path", "")))
            page = page_index.get(source)
            if page is None:
                continue
            target = Path("docs") / page.output
            href = relative_href(current_output.parent, target)
            is_current = current_output == target
            dashboard_attr = (
                f' data-dashboard-key="{html_attr(page.dashboard_key)}"' if page.dashboard_key else ""
            )
            current_class = " is-current" if is_current else ""
            current_aria = ' aria-current="page"' if is_current else ""
            group_html.append(
                f'<a class="sidebar-link{current_class}" '
                f'href="{html_attr(href)}"{dashboard_attr}'
                f'{current_aria}>'
                f"{html_attr(page.title)}</a>"
            )
        group_html.append("</section>")
        groups.append("".join(group_html))
    return "".join(groups)


def render_toc(toc: Sequence[Dict[str, object]]) -> str:
    if not toc:
        return ""
    links = [
        f'<a class="level-{html_attr(item["level"])}" href="#{html_attr(item["id"])}">'
        f'{html_attr(item["label"])}</a>'
        for item in toc
    ]
    return '<aside class="docs-toc-wrap"><p class="docs-toc-title">On this page</p><nav class="docs-toc">' + "".join(links) + "</nav></aside>"


def render_page_nav(
    pages: Sequence[NavigationPage],
    current: Optional[NavigationPage],
    current_output: Path,
) -> str:
    if current is None:
        return ""
    index = pages.index(current)
    neighbors: List[Tuple[str, Optional[NavigationPage]]] = [
        ("Previous", pages[index - 1] if index > 0 else None),
        ("Next", pages[index + 1] if index + 1 < len(pages) else None),
    ]
    links: List[str] = []
    for direction, neighbor in neighbors:
        if neighbor is None:
            links.append('<span class="page-nav-link" aria-hidden="true"></span>')
            continue
        target = Path("docs") / neighbor.output
        href = relative_href(current_output.parent, target)
        class_name = "page-nav-link next" if direction == "Next" else "page-nav-link"
        links.append(
            f'<a class="{class_name}" href="{html_attr(href)}">'
            f'<span class="direction">{direction}</span>'
            f'<span class="page-name">{html_attr(neighbor.title)}</span></a>'
        )
    return '<nav class="page-nav" aria-label="Documentation navigation">' + "".join(links) + "</nav>"


def render_document(
    navigation: dict,
    pages: Sequence[NavigationPage],
    title: str,
    group: str,
    source: Path,
    current_output: Path,
    rendered_markdown: str,
    toc: Sequence[Dict[str, object]],
    current_page: Optional[NavigationPage],
    target_map: Dict[str, Path],
    site_root: Path,
) -> str:
    css_href = relative_href(current_output.parent, Path("docs/assets/docs.css"))
    js_href = relative_href(current_output.parent, Path("docs/assets/docs.js"))
    search_href = relative_href(current_output.parent, Path("docs/search-index.json"))
    landing_href = relative_directory_href(current_output.parent, site_root)
    home_href = relative_href(current_output.parent, Path("docs/index.html"))

    current_label = title if current_page is not None else "Documentation home"
    topbar = (
        '<div class="docs-topbar-title"><span>Penrose</span>'
        '<span class="slash">/</span><span class="subtle">Documentation</span></div>'
    )
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{html_attr(title)} - Penrose documentation">
<title>{html_attr(title)} · Penrose documentation</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="{html_attr(css_href)}">
</head>
<body data-docs-page data-search-index="{html_attr(search_href)}">
<div class="docs-shell">
  <header class="docs-mobilebar">
    <a class="mobile-brand" href="{html_attr(landing_href)}" aria-label="Penrose home">
      <span class="mobile-brand-mark" aria-hidden="true">P</span><span class="mobile-brand-name">PENROSE</span>
    </a>
    <button class="menu-button" type="button" aria-label="Open documentation menu" aria-expanded="false">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg>
    </button>
  </header>
  <div class="sidebar-backdrop"></div>
  <div class="docs-frame">
    <aside class="docs-sidebar" aria-label="Documentation navigation">
      {render_sidebar(navigation, pages, current_output, site_root)}
    </aside>
    <div class="docs-main-shell">
      <header class="docs-topbar">
        {topbar}
        <div class="docs-search">
          <svg class="search-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.6"/><path d="m16 16 5 5"/></svg>
          <input id="docs-search" type="search" autocomplete="off" placeholder="Search documentation…" aria-label="Search documentation">
          <span class="shortcut" aria-hidden="true">⌘ K</span>
          <div class="search-results" id="search-results" role="listbox" aria-label="Search results"></div>
        </div>
        <a class="site-link" href="{html_attr(landing_href)}" aria-label="Back to the Penrose site">
          <span>Back to site</span>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M5 12h13M13 6l6 6-6 6"/></svg>
        </a>
      </header>
      <div class="docs-content-layout">
        <main class="docs-article">
          {render_breadcrumbs(group, current_label)}
          <div class="markdown-body">{rendered_markdown}</div>
          {render_page_nav(pages, current_page, current_output)}
          <footer class="docs-footer">Penrose is a falsification referee for quantitative trading claims. A verdict is evidence about survival under the referee, never a trading instruction.</footer>
        </main>
        {render_toc(toc)}
      </div>
    </div>
  </div>
</div>
<script src="{html_attr(js_href)}"></script>
</body>
</html>
'''


def build_site(output_dir: Path) -> Tuple[int, int]:
    """Build the site and return (documentation HTML count, search entry count)."""

    navigation, pages = load_navigation()
    website_vocabulary = load_website_vocabulary()
    home_source = Path(str(navigation.get("home", "README.md")))
    if home_source.is_absolute() or ".." in home_source.parts:
        raise SystemExit(f"Invalid documentation home in navigation.json: {home_source}")
    target_map = output_target_map(pages)

    if output_dir.exists() and output_dir.is_file():
        raise SystemExit(f"Site output path is a file: {output_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "docs" / "assets").mkdir(parents=True)
    (output_dir / "assets").mkdir(parents=True)

    for asset_name in ASSET_FILES:
        source_asset = ROOT / "docs" / "assets" / asset_name
        if not source_asset.is_file():
            raise SystemExit(f"Missing public site asset: {source_asset}")
        shutil.copyfile(source_asset, output_dir / "assets" / asset_name)

    landing = LANDING_SOURCE.read_text(encoding="utf-8")
    landing = landing.replace("YOUR_ORG", "PattersonResearch")
    landing = landing.replace("https://github.com/YOUR_ORG/penrose", REPOSITORY_URL)
    if "YOUR_ORG" in landing:
        raise SystemExit("Landing page still contains the YOUR_ORG placeholder")
    (output_dir / "index.html").write_text(landing, encoding="utf-8")

    (output_dir / "docs" / "assets" / "docs.css").write_text(DOCS_CSS.lstrip(), encoding="utf-8")
    (output_dir / "docs" / "assets" / "docs.js").write_text(DOCS_JS.lstrip(), encoding="utf-8")
    (output_dir / "docs" / "navigation.json").write_text(
        NAVIGATION_SOURCE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (output_dir / "docs" / "vocabulary.json").write_text(
        json.dumps(website_vocabulary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    search_index = build_search_index(navigation, pages, target_map)
    home_output = Path("docs/index.html")
    home_rendered, home_toc, _home_text = render_markdown(home_source, home_output, target_map)
    home_html = render_document(
        navigation=navigation,
        pages=pages,
        title=str(navigation.get("title", "Penrose documentation")),
        group="Introduction",
        source=home_source,
        current_output=home_output,
        rendered_markdown=home_rendered,
        toc=home_toc,
        current_page=None,
        target_map=target_map,
        site_root=Path("."),
    )
    (output_dir / home_output).parent.mkdir(parents=True, exist_ok=True)
    (output_dir / home_output).write_text(home_html, encoding="utf-8")
    for page in pages:
        current_output = Path("docs") / page.output
        rendered, toc, _text = render_markdown(page.source, current_output, target_map)
        page_html = render_document(
            navigation=navigation,
            pages=pages,
            title=page.title,
            group=page.group,
            source=page.source,
            current_output=current_output,
            rendered_markdown=rendered,
            toc=toc,
            current_page=page,
            target_map=target_map,
            site_root=Path("."),
        )
        target_path = output_dir / current_output
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(page_html, encoding="utf-8")
    public_search_entries = []
    for entry in search_index:
        source = Path(entry["path"])
        public_search_entries.append(
            {
                "title": entry["title"],
                "url": "index.html" if source == home_source else target_map[entry["path"]].as_posix(),
                "breadcrumb": entry["breadcrumb"],
                "body": entry["text"],
            }
        )
    (output_dir / "docs" / "search-index.json").write_text(
        json.dumps(public_search_entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(pages) + 1, len(search_index)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "site",
        help="Output directory (default: site/)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    docs_count, search_count = build_site(args.output)
    print(f"Built {docs_count} documentation pages and {search_count} search entries in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
