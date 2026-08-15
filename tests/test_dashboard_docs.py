"""Focused checks for the dashboard's offline documentation routes."""

from __future__ import annotations

import json


def _get(path):
    from dashboard import live_server

    handler = object.__new__(live_server.Handler)
    handler.path = path
    handler.command = "GET"
    handler._authorize_origin = lambda: True
    served = []
    handler._serve = lambda body, ctype="text/html; charset=utf-8", status=200: served.append(
        (status, ctype, body)
    )
    handler._serve_json_error = lambda label, exc, status=500: served.append(
        (status, "application/json; charset=utf-8", json.dumps({"error": label}).encode())
    )
    handler.send_error = lambda status, message: served.append(
        (status, "text/plain; charset=utf-8", message.encode())
    )

    handler.do_GET()

    assert len(served) == 1
    status, ctype, body = served[0]
    return status, ctype, json.loads(body)


def test_docs_navigation_returns_groups():
    status, ctype, payload = _get("/docs/nav")

    assert status == 200
    assert ctype.startswith("application/json")
    assert payload["home"].endswith(".md")
    assert payload["groups"]
    assert any(group["pages"] for group in payload["groups"])


def test_docs_index_returns_content_entries():
    status, ctype, payload = _get("/docs/index")

    assert status == 200
    assert ctype.startswith("application/json")
    assert payload["version"] == 1
    assert payload["stale"] is False
    assert payload["entries"]
    assert all(set(entry) == {"path", "title", "breadcrumb", "text"} for entry in payload["entries"])


def test_docs_index_fails_open_when_freshness_is_unreadable(monkeypatch):
    from dashboard import live_server

    monkeypatch.setattr(live_server, "_DOCS_INDEX", None)
    monkeypatch.setattr(live_server, "_DOCS_INDEX_MTIME", None)
    monkeypatch.setattr(
        live_server,
        "_docs_sources_mtime",
        lambda: (_ for _ in ()).throw(OSError("simulated unreadable documentation")),
    )

    status, ctype, payload = _get("/docs/index")

    assert status == 200
    assert ctype.startswith("application/json")
    assert payload == {"version": 1, "entries": [], "stale": True}


def test_docs_home_returns_rendered_html():
    status, ctype, payload = _get("/docs/page")

    assert status == 200
    assert ctype.startswith("application/json")
    assert payload["title"]
    assert payload["html"].strip()
    assert "<h1" in payload["html"]
    assert isinstance(payload["toc"], list)


def test_docs_page_rejects_traversal():
    status, ctype, payload = _get("/docs/page?path=../../pyproject.toml")

    assert status == 404
    assert ctype.startswith("application/json")
    assert payload == {"ok": False, "error": "documentation page not found"}


def _raise_systemexit(_requested):
    # build_site.read_source / require_markdown raise SystemExit (a BaseException) on a
    # non-FileNotFound OSError or a missing dep; simulate that at the render boundary.
    raise SystemExit("simulated build_site SystemExit")


def test_docs_page_systemexit_fails_soft(monkeypatch):
    """SystemExit from the renderer must be caught by the route and served as a graceful
    503 — never propagate past the handler and kill the worker thread (AD-1 regression)."""
    from dashboard import live_server

    monkeypatch.setattr(live_server, "_render_docs_page", _raise_systemexit)
    status, ctype, payload = _get("/docs/page?path=README.md")  # must not raise SystemExit

    assert status == 503
    assert ctype.startswith("application/json")
    assert payload == {"error": "offline documentation"}
