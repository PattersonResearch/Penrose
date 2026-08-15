"""The Claude CLI provider is opt-in, isolated, and subscription-only."""
from __future__ import annotations

import json
import os
import signal
import subprocess

import pytest

from penrose import llm


def test_provider_for_selects_claude_only_when_named():
    assert isinstance(llm.provider_for("openai_compat"), llm.OpenAICompatProvider)
    assert isinstance(llm.provider_for(""), llm.OpenAICompatProvider)
    assert isinstance(llm.provider_for("codex"), llm.CodexCLIProvider)
    assert isinstance(llm.provider_for("claude_cli"), llm.ClaudeCLIProvider)


def test_claude_provider_returns_success_envelope_usage(monkeypatch):
    class SuccessfulProcess:
        pid = 5101
        returncode = 0

        def communicate(self, input=None, timeout=None):
            return json.dumps({
                "is_error": False,
                "subtype": "success",
                "result": "{\"k\":1}",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }), ""

    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "Popen", lambda *args, **kwargs: SuccessfulProcess())

    result = llm.ClaudeCLIProvider().complete(
        "claude-opus-4-1", [{"role": "user", "content": "Return JSON"}])

    assert result == {
        "text": "{\"k\":1}",
        "model": "claude-opus-4-1",
        "in_tokens": 5,
        "out_tokens": 3,
        "finish_reason": "stop",
    }


def test_claude_provider_json_mode_appends_instruction_and_strips_fences(monkeypatch):
    captured = {}

    class SuccessfulProcess:
        pid = 5102
        returncode = 0

        def communicate(self, input=None, timeout=None):
            captured["prompt"] = input
            return json.dumps({
                "is_error": False,
                "subtype": "success",
                "result": "```json\n{\"k\":1}\n```",
                "usage": {},
            }), ""

    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "Popen", lambda *args, **kwargs: SuccessfulProcess())

    result = llm.ClaudeCLIProvider().complete(
        "claude-opus-4-1", [{"role": "user", "content": "Return JSON"}],
        response_format={"type": "json_object"})

    assert captured["prompt"].endswith(
        "Output ONLY a single valid JSON object. No prose, no markdown code fences.")
    assert result["text"] == "{\"k\":1}"


def test_claude_provider_never_returns_auth_error_result(monkeypatch):
    class AuthErrorProcess:
        pid = 5103
        returncode = 0

        def communicate(self, input=None, timeout=None):
            return json.dumps({
                "is_error": True,
                "subtype": "error",
                "result": "Authentication expired; please login. bogus completion",
            }), ""

    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "Popen", lambda *args, **kwargs: AuthErrorProcess())

    with pytest.raises(llm.TransientProviderFailure, match="re-authentication") as excinfo:
        llm.ClaudeCLIProvider().complete(
            "claude-opus-4-1", [{"role": "user", "content": "Return JSON"}])

    assert "bogus completion" not in str(excinfo.value)


def test_claude_provider_timeout_kills_and_reaps_process_group(monkeypatch):
    class TimedOutProcess:
        pid = 5104
        returncode = -signal.SIGKILL
        calls = 0

        def communicate(self, input=None, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("claude", timeout)
            return "", ""

    proc = TimedOutProcess()
    popen_kwargs = {}
    killed = []

    def fake_popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        return proc

    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(llm.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))

    with pytest.raises(llm.TransientProviderFailure, match="timed out after 3s"):
        llm.ClaudeCLIProvider().complete(
            "claude-opus-4-1", [{"role": "user", "content": "hello"}], timeout=3)

    assert popen_kwargs["start_new_session"] is True
    assert killed == [(proc.pid, signal.SIGKILL)]
    assert proc.calls == 2


def test_claude_provider_scrubs_env_and_uses_empty_temp_cwd(monkeypatch):
    captured = {}

    class SuccessfulProcess:
        pid = 5105
        returncode = 0

        def communicate(self, input=None, timeout=None):
            captured["prompt"] = input
            return json.dumps({
                "is_error": False,
                "subtype": "success",
                "result": "done",
                "usage": {},
            }), ""

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        assert os.path.isdir(kwargs["cwd"])
        assert os.listdir(kwargs["cwd"]) == []
        return SuccessfulProcess()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "metered-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "metered-token")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDECODE_SESSION", "nested")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "nested")
    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/claude")
    monkeypatch.setattr(llm.subprocess, "Popen", fake_popen)

    llm.ClaudeCLIProvider().complete(
        "claude-opus-4-1",
        [{"role": "system", "content": "Be precise."},
         {"role": "user", "content": "hello"}])

    assert "ANTHROPIC_API_KEY" not in captured["env"]
    assert "ANTHROPIC_AUTH_TOKEN" not in captured["env"]
    assert "CLAUDE_CODE_ENTRYPOINT" not in captured["env"]
    assert not any(key.startswith("CLAUDECODE") for key in captured["env"])
    assert captured["cwd"]
    assert not os.path.exists(captured["cwd"])
    assert captured["args"] == [
        "claude", "-p", "--model", "claude-opus-4-1",
        "--system-prompt", "Be precise.", "--output-format", "json", "--tools", "",
    ]
    assert captured["prompt"] == "[user]\nhello"
    assert os.environ.get("ANTHROPIC_API_KEY") == "metered-key"
