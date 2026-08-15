"""The pluggable implementer provider: codex is code-only and its default-chain rung is lazy.
A cloner without codex is unaffected: an unavailable CLI raises at call time so the guarded
implementer chain can advance and eventually route to needs_implementer."""
from __future__ import annotations

import signal
import subprocess

import pytest

from penrose import config, llm


def test_default_implementer_uses_lazy_escalation_never_requires_codex_at_import():
    r = config.LLM_ROLES["module_implementer"]
    assert r == config.MODULE_IMPLEMENTER_BACKENDS
    assert [backend["provider"] for backend in r] == [
        "openai_compat", "codex", "claude_cli",
    ]
    assert config.MODULE_IMPLEMENTER_PROVIDER == "openai_compat"
    assert config.MODULE_IMPLEMENTER_MODEL == config.DEFAULT_LLM_MODEL


def test_provider_for_selects_codex_only_when_named():
    assert isinstance(llm.provider_for("openai_compat"), llm.OpenAICompatProvider)
    assert isinstance(llm.provider_for(""), llm.OpenAICompatProvider)
    assert isinstance(llm.provider_for("codex"), llm.CodexCLIProvider)


def test_codex_provider_refuses_json_mode():
    # codex handles code generation only; JSON roles must go to the HTTP provider.
    with pytest.raises(RuntimeError):
        llm.CodexCLIProvider().complete("gpt-5.6-terra", [{"role": "user", "content": "x"}],
                                        response_format={"type": "json_object"})


def test_codex_provider_surfaces_truncated_stderr_on_nonzero_exit(monkeypatch):
    class FailedProcess:
        pid = 4101
        returncode = 7

        def communicate(self, input=None, timeout=None):
            return "", "fatal: authentication expired\n" + ("x" * 600) + "hidden tail"

    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/codex")
    monkeypatch.setattr(llm.subprocess, "Popen", lambda *args, **kwargs: FailedProcess())

    with pytest.raises(RuntimeError) as excinfo:
        llm.CodexCLIProvider().complete(
            "gpt-5.6-terra", [{"role": "user", "content": "write code"}])

    message = str(excinfo.value)
    assert "exit code 7" in message
    assert "authentication expired" in message
    assert "hidden tail" not in message


def test_codex_provider_timeout_kills_and_reaps_process_group(monkeypatch):
    class TimedOutProcess:
        pid = 4102
        returncode = -signal.SIGKILL
        calls = 0

        def communicate(self, input=None, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("codex", timeout)
            return "", ""

    proc = TimedOutProcess()
    popen_kwargs = {}
    killed = []

    def fake_popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        return proc

    monkeypatch.setattr(llm.shutil, "which", lambda _bin: "/usr/bin/codex")
    monkeypatch.setattr(llm.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(llm.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))

    with pytest.raises(llm.TransientProviderFailure, match="timed out after 3s"):
        llm.CodexCLIProvider().complete(
            "gpt-5.6-terra", [{"role": "user", "content": "write code"}], timeout=3)

    assert popen_kwargs["start_new_session"] is True
    assert killed == [(proc.pid, signal.SIGKILL)]
    assert proc.calls == 2
