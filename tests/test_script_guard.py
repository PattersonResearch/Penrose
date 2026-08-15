import sys

import pytest

from penrose.script_guard import run_guarded


def _raise_runtime_error() -> None:
    raise RuntimeError("market data is unavailable")


def test_normal_exception_exits_cleanly_without_traceback(monkeypatch, capsys):
    monkeypatch.delenv("PENROSE_DEBUG", raising=False)
    monkeypatch.delenv("PENROSE_TRACEBACK", raising=False)

    with pytest.raises(SystemExit) as caught:
        run_guarded(
            _raise_runtime_error,
            label="calibrate placebo",
            hint="Check data setup.",
        )

    assert caught.value.code == 1
    stderr = capsys.readouterr().err
    assert "penrose calibrate placebo: market data is unavailable" in stderr
    assert "Check data setup." in stderr
    assert "Traceback" not in stderr


def test_system_exit_propagates_unchanged():
    def exit_two() -> None:
        sys.exit(2)

    with pytest.raises(SystemExit) as caught:
        run_guarded(exit_two, label="eval")

    assert caught.value.code == 2


def test_exception_with_throwing_str_stays_graceful(monkeypatch, capsys):
    # AF-1: a caught exception whose __str__ itself raises must NOT defeat the guard's own
    # "never a raw traceback" invariant — it must fall back to the class name, not escape.
    monkeypatch.delenv("PENROSE_DEBUG", raising=False)
    monkeypatch.delenv("PENROSE_TRACEBACK", raising=False)

    class HostileError(Exception):
        def __str__(self) -> str:
            raise ValueError("str() blew up")

    def raise_hostile() -> None:
        raise HostileError()

    with pytest.raises(SystemExit) as caught:
        run_guarded(raise_hostile, label="eval")

    assert caught.value.code == 1
    stderr = capsys.readouterr().err
    assert "penrose eval: HostileError" in stderr
    assert "Traceback" not in stderr


def test_debug_mode_includes_traceback(monkeypatch, capsys):
    monkeypatch.setenv("PENROSE_DEBUG", "1")

    with pytest.raises(SystemExit) as caught:
        run_guarded(_raise_runtime_error, label="eval")

    assert caught.value.code == 1
    stderr = capsys.readouterr().err
    assert "penrose eval: market data is unavailable" in stderr
    assert "Traceback (most recent call last)" in stderr
    assert "RuntimeError: market data is unavailable" in stderr
