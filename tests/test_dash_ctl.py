"""Deterministic safety tests for the dashboard lifecycle controller."""

from __future__ import annotations

import sys

from scripts import dash_ctl


def _identity(repo_root, pid=4242, port=8077, sha="start-sha"):
    return {
        "pid": pid,
        "repo_root": str(repo_root),
        "port": port,
        "engine_sha_at_start": sha,
        "started_at": "2026-01-01T00:00:00Z",
        "python_executable": sys.executable,
    }


def _mock_own_process(monkeypatch, alive=True):
    monkeypatch.setattr(dash_ctl, "_pid_alive", lambda _pid: alive)
    monkeypatch.setattr(dash_ctl, "_process_looks_like_dashboard", lambda _pid, _identity: True)


def test_identity_round_trip_and_repo_root_validation(tmp_path, monkeypatch):
    path = tmp_path / "reports" / "dashboard.pid.json"
    identity = _identity(dash_ctl.ROOT)

    dash_ctl.write_identity(path, identity)

    assert dash_ctl.read_identity(path) == identity
    _mock_own_process(monkeypatch)
    assert dash_ctl.validate_identity(identity, expected_port=8077) == (True, None)

    foreign = dict(identity, repo_root=str(tmp_path / "another-checkout"))
    ours, reason = dash_ctl.validate_identity(foreign, expected_port=8077)
    assert ours is False
    assert "repo_root" in reason


def test_stop_missing_identity_never_signals(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(tmp_path / "missing.json"))
    calls = []
    monkeypatch.setattr(dash_ctl.os, "kill", lambda *args: calls.append(args))

    assert dash_ctl.stop() != 0
    assert calls == []
    assert "identity file missing" in capsys.readouterr().out


def test_stop_dead_pid_never_signals(tmp_path, monkeypatch, capsys):
    path = tmp_path / "dashboard.pid.json"
    identity = _identity(dash_ctl.ROOT, pid=9898)
    dash_ctl.write_identity(path, identity)
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(path))
    monkeypatch.setattr(dash_ctl, "_pid_alive", lambda _pid: False)
    calls = []
    monkeypatch.setattr(dash_ctl.os, "kill", lambda *args: calls.append(args))

    assert dash_ctl.stop() != 0
    assert calls == []
    assert "not running" in capsys.readouterr().out


def test_stop_repo_mismatch_never_signals(tmp_path, monkeypatch, capsys):
    path = tmp_path / "dashboard.pid.json"
    identity = _identity(tmp_path / "foreign-checkout", pid=9899)
    dash_ctl.write_identity(path, identity)
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(path))
    monkeypatch.setattr(dash_ctl, "_pid_alive", lambda _pid: (_ for _ in ()).throw(AssertionError()))
    calls = []
    monkeypatch.setattr(dash_ctl.os, "kill", lambda *args: calls.append(args))

    assert dash_ctl.stop() != 0
    assert calls == []
    assert "repo_root" in capsys.readouterr().out


def test_start_reports_verified_existing_dashboard_without_double_start(tmp_path, monkeypatch, capsys):
    path = tmp_path / "dashboard.pid.json"
    dash_ctl.write_identity(path, _identity(dash_ctl.ROOT, pid=4242))
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(path))
    _mock_own_process(monkeypatch)
    monkeypatch.setattr(dash_ctl, "_port_is_bound", lambda _port: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(dash_ctl, "_launch_dashboard", lambda: (_ for _ in ()).throw(AssertionError()))

    assert dash_ctl.start() == 0
    output = capsys.readouterr().out
    assert "PID 4242" in output
    assert "http://127.0.0.1:8077/" in output


def test_start_refuses_unverified_port_owner_without_signalling(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(tmp_path / "missing.json"))
    monkeypatch.setattr(dash_ctl, "_port_is_bound", lambda _port: (True, 7777))
    monkeypatch.setattr(dash_ctl, "_launch_dashboard", lambda: (_ for _ in ()).throw(AssertionError()))
    calls = []
    monkeypatch.setattr(dash_ctl.os, "kill", lambda *args: calls.append(args))

    assert dash_ctl.start() != 0
    assert calls == []
    assert "port 8077 is owned by an unverified process (pid 7777 or unknown)" in capsys.readouterr().err


def test_status_missing_identity_is_clean(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(tmp_path / "missing.json"))

    assert dash_ctl.status() == 0
    assert capsys.readouterr().out.strip() == "not running"


def test_status_reports_stale_engine_sha(tmp_path, monkeypatch, capsys):
    path = tmp_path / "dashboard.pid.json"
    dash_ctl.write_identity(path, _identity(dash_ctl.ROOT, sha="old-sha"))
    monkeypatch.setattr(dash_ctl, "IDENTITY_FILE", str(path))
    _mock_own_process(monkeypatch)
    monkeypatch.setattr(dash_ctl, "_git_head_sha", lambda: "current-sha")

    assert dash_ctl.status() == 0
    output = capsys.readouterr().out
    assert "engine_sha_at_start=old-sha" in output
    assert "stale=True" in output
