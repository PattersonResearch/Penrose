"""Adversarial tests for the dashboard's loopback origin/Host boundary."""
from __future__ import annotations

from http.client import HTTPConnection
import json
import threading
from types import SimpleNamespace

import pytest


BOUND_PORT = 8123
VALID_HOST = f"127.0.0.1:{BOUND_PORT}"


def _decision(origin, host=VALID_HOST, *, sec_fetch_site=None):
    from dashboard import origin_policy

    return origin_policy.classify_request(
        origin, host, "127.0.0.1", BOUND_PORT, sec_fetch_site,
    )


def test_valid_loopback_origins_are_allowed_only_at_the_bound_port():
    from dashboard import origin_policy

    same_origin = _decision(f"http://127.0.0.1:{BOUND_PORT}")
    assert same_origin.classification == origin_policy.SAME_ORIGIN_LOOPBACK
    assert same_origin.allowed is True
    assert same_origin.cors_origin is None

    alias_origin = _decision(
        f"http://localhost:{BOUND_PORT}",
        host=VALID_HOST,
    )
    assert alias_origin.allowed is True
    assert alias_origin.cors_origin == f"http://localhost:{BOUND_PORT}"


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        f"http://localhost:{BOUND_PORT + 1}",
        f"http://localhost.evil:{BOUND_PORT}",
        f"http://127.0.0.1.evil:{BOUND_PORT}",
        "null",
        f"http://localhost:{BOUND_PORT}/path",
        "not-an-origin",
    ],
)
def test_hostile_malformed_and_wrong_port_origins_are_denied(origin):
    decision = _decision(origin)
    assert decision.allowed is False
    assert decision.classification == "cross/hostile"
    assert decision.cors_origin is None


@pytest.mark.parametrize(
    "host",
    [
        "evil.example:8123",
        f"localhost.evil:{BOUND_PORT}",
        "127.0.0.1",
        "127.0.0.1:0",
        f"127.0.0.1:{BOUND_PORT}/path",
        None,
    ],
)
def test_hostile_and_malformed_hosts_are_denied(host):
    decision = _decision(f"http://127.0.0.1:{BOUND_PORT}", host=host)
    assert decision.allowed is False
    assert decision.classification == "cross/hostile"


def test_regression_sentinel_hostile_origin_is_denied():
    """A policy rollback must fail this direct, minimal security sentinel."""
    assert _decision("https://evil.example").allowed is False


class _FakeWriteAPI:
    def __init__(self):
        self.calls = []
        self.token = "known-test-token"

    def _ensure_token(self):
        return self.token

    def handle_post(self, handler, path):
        self.calls.append(path)
        if path != "/submit-claim":
            return False
        handler._serve(b'{"ok": true}', "application/json; charset=utf-8")
        return True


@pytest.fixture
def dashboard_server(tmp_path, monkeypatch):
    from dashboard import live_server

    dashboard_dir = tmp_path / "dashboard"
    reports_dir = tmp_path / "reports"
    source_dir = tmp_path / "archives" / "sources" / "source" / "run"
    dashboard_dir.mkdir()
    reports_dir.mkdir()
    source_dir.mkdir(parents=True)
    (dashboard_dir / "live.json").write_text(json.dumps({"pipeline_status": "test"}))
    (reports_dir / "current.md").write_text("test report\n")
    (source_dir / "original.txt").write_text("test source\n")

    monkeypatch.setattr(live_server, "ROOT", str(tmp_path))
    monkeypatch.setattr(live_server, "HERE", str(dashboard_dir))
    monkeypatch.setattr(live_server, "LIVE_JSON", str(dashboard_dir / "live.json"))
    monkeypatch.setattr(live_server, "REPORTS_DIR", str(reports_dir))
    monkeypatch.setattr(live_server, "REPLAY_PROGRESS_JSON", str(reports_dir / "replay.json"))
    monkeypatch.setattr(live_server, "CAPTURE_FRESHNESS_JSON", str(reports_dir / "freshness.json"))
    monkeypatch.setattr(live_server, "DECISIONS_LOG", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setattr(live_server, "REVIEW_QUEUE", str(tmp_path / "review_queue.jsonl"))
    monkeypatch.setattr(live_server, "DREAM_RUNS", str(tmp_path / "dream_runs.jsonl"))
    monkeypatch.setattr(live_server, "SYNTHESIS_RUNS", str(tmp_path / "synthesis_runs.jsonl"))
    monkeypatch.setattr(live_server, "CORPUS_JSON", str(dashboard_dir / "corpus.json"))
    monkeypatch.setattr(live_server, "_active_corpus_epoch_id", lambda: None)
    monkeypatch.setattr(
        live_server,
        "_views",
        SimpleNamespace(
            active_review_queue=lambda: [],
            active_review_count=lambda: 0,
            active_data_requests=lambda: [],
        ),
    )
    fake_write_api = _FakeWriteAPI()
    monkeypatch.setattr(live_server, "write_api", fake_write_api)

    server = live_server.ThreadingHTTPServer(("127.0.0.1", 0), live_server.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, fake_write_api
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


_MISSING = object()


def _request(server, path, *, method="GET", origin=_MISSING, host=None, headers=None, body=None):
    port = server.server_address[1]
    request_headers = {"Host": host or f"127.0.0.1:{port}"}
    if origin is not _MISSING:
        request_headers["Origin"] = origin
    if headers:
        request_headers.update(headers)
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def _assert_no_permissive_acao(headers, hostile_origin):
    acao = headers.get("Access-Control-Allow-Origin")
    assert acao is None
    assert acao != hostile_origin
    assert acao != "*"


def test_hostile_origin_cannot_read_dash_token(dashboard_server):
    server, _fake_write_api = dashboard_server
    status, headers, body = _request(
        server,
        "/dash-token",
        origin="https://evil.example",
    )

    assert status == 403
    assert b"known-test-token" not in body
    _assert_no_permissive_acao(headers, "https://evil.example")


@pytest.mark.parametrize(
    "path",
    [
        "/live.json",
        "/api/archive",
        "/api/settings",
        "/archive/source/run/original.txt",
        "/report/current",
    ],
)
def test_hostile_origin_gets_no_cors_on_dashboard_reads(dashboard_server, path):
    server, _fake_write_api = dashboard_server
    status, headers, _body = _request(
        server,
        path,
        origin="https://evil.example",
    )

    assert status == 403
    _assert_no_permissive_acao(headers, "https://evil.example")


def test_hostile_origin_cannot_post_even_with_a_known_token(dashboard_server):
    server, fake_write_api = dashboard_server
    status, headers, _body = _request(
        server,
        "/submit-claim",
        method="POST",
        origin="https://evil.example",
        headers={
            "X-Penrose-Token": fake_write_api.token,
            "Content-Type": "application/json",
        },
        body=b'{"text":"hostile request should not write"}',
    )

    assert status == 403
    assert fake_write_api.calls == []
    _assert_no_permissive_acao(headers, "https://evil.example")


def test_localhost_and_127_loopback_origins_support_token_and_post(dashboard_server):
    server, fake_write_api = dashboard_server
    port = server.server_address[1]

    for alias in ("127.0.0.1", "localhost"):
        origin = f"http://{alias}:{port}"
        host = f"{alias}:{port}"
        status, headers, live_body = _request(
            server,
            "/live.json",
            origin=origin,
            host=host,
        )
        assert status == 200
        assert json.loads(live_body)["pipeline_status"] == "test"
        assert headers.get("Access-Control-Allow-Origin") is None

        status, _headers, token_body = _request(
            server,
            "/dash-token",
            origin=origin,
            host=host,
        )
        assert status == 200
        assert json.loads(token_body)["token"] == fake_write_api.token

        status, _headers, post_body = _request(
            server,
            "/submit-claim",
            method="POST",
            origin=origin,
            host=host,
            headers={
                "X-Penrose-Token": fake_write_api.token,
                "Content-Type": "application/json",
            },
            body=b'{"text":"a normal local post"}',
        )
        assert status == 200
        assert json.loads(post_body) == {"ok": True}

    assert fake_write_api.calls == ["/submit-claim", "/submit-claim"]


def test_hostile_options_preflight_does_not_advertise_origin(dashboard_server):
    server, _fake_write_api = dashboard_server
    hostile = "https://evil.example"
    status, headers, _body = _request(
        server,
        "/submit-claim",
        method="OPTIONS",
        origin=hostile,
        headers={
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-Penrose-Token",
        },
    )

    assert status == 403
    _assert_no_permissive_acao(headers, hostile)


def test_no_origin_local_cli_get_still_works(dashboard_server):
    server, _fake_write_api = dashboard_server
    status, headers, body = _request(server, "/live.json")

    assert status == 200
    assert json.loads(body)["pipeline_status"] == "test"
    assert headers.get("Access-Control-Allow-Origin") is None
