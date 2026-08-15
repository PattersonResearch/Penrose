#!/usr/bin/env python3
"""Safe lifecycle controls for the local Penrose dashboard.

The dashboard identity file is evidence, not authority: every operation checks the
recorded checkout, port, live PID, and dashboard command line before treating a
process as ours.  In particular, a port collision is never resolved by guessing
which process is safe to kill.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time


ROOT = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DASHBOARD_SCRIPT = os.path.join(ROOT, "dashboard", "live_server.py")
IDENTITY_FILE = os.path.join(ROOT, "reports", "dashboard.pid.json")
DEFAULT_PORT = 8077
STOP_WAIT_SECONDS = 2.0
STOP_POLL_SECONDS = 0.05


def _configured_port():
    raw = os.environ.get("PENROSE_PORT", str(DEFAULT_PORT))
    try:
        port = int(raw)
    except (TypeError, ValueError):
        return None, "invalid PENROSE_PORT=%r" % raw
    if not 1 <= port <= 65535:
        return None, "PENROSE_PORT must be between 1 and 65535"
    return port, None


def _git_head_sha():
    """Return the current checkout SHA without making status fail if git is absent."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8").strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def write_identity(path, identity):
    """Write *identity* atomically beside *path*."""
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    temporary = None
    try:
        os.makedirs(directory, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=".%s." % os.path.basename(path), suffix=".tmp", dir=directory
        )
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(identity, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _read_identity(path=None):
    path = os.fspath(path or IDENTITY_FILE)
    try:
        with open(path, "r", encoding="utf-8") as stream:
            identity = json.load(stream)
    except FileNotFoundError:
        return None, "identity file missing"
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return None, "identity file unreadable: %s" % exc
    if not isinstance(identity, dict):
        return None, "identity file does not contain an object"
    return identity, None


def read_identity(path=None):
    """Read an identity object, returning ``None`` for a missing/bad file."""
    identity, _reason = _read_identity(path)
    return identity


def _pid_value(value):
    try:
        pid = int(value)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _port_value(value):
    try:
        port = int(value)
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def _pid_alive(pid):
    """Check process existence without sending even signal 0 to the PID."""
    if _pid_value(pid) is None:
        return False

    proc_path = "/proc/%d" % int(pid)
    if os.path.isdir("/proc"):
        return os.path.exists(proc_path)

    try:
        result = subprocess.run(
            ["ps", "-p", str(int(pid)), "-o", "pid="],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and any(
        line.strip() == str(int(pid)) for line in result.stdout.splitlines()
    )


def _process_cmdline(pid):
    proc_cmdline = "/proc/%d/cmdline" % int(pid)
    if os.path.exists(proc_cmdline):
        try:
            with open(proc_cmdline, "rb") as stream:
                raw = stream.read()
            return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
        except OSError:
            return []

    try:
        result = subprocess.run(
            ["ps", "-p", str(int(pid)), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    raw = result.stdout.strip()
    if not raw:
        return []
    try:
        return shlex.split(raw)
    except ValueError:
        return [raw]


def _process_cwd(pid):
    proc_cwd = "/proc/%d/cwd" % int(pid)
    if os.path.exists(proc_cwd):
        try:
            return os.path.realpath(os.readlink(proc_cwd))
        except OSError:
            return None

    try:
        result = subprocess.run(
            ["lsof", "-a", "-p", str(int(pid)), "-d", "cwd", "-Fn"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in result.stdout.splitlines():
        if line.startswith("n"):
            return os.path.realpath(line[1:])
    return None


def _same_path(left, right):
    try:
        return os.path.realpath(left) == os.path.realpath(right)
    except (OSError, TypeError):
        return False


def _process_looks_like_dashboard(pid, identity):
    """Require the live process command to name this checkout's dashboard script."""
    cmdline = _process_cmdline(pid)
    if not cmdline:
        return False

    script = os.path.realpath(DASHBOARD_SCRIPT)
    python = identity.get("python_executable")
    if not isinstance(python, str) or not python:
        return False

    python_match = _same_path(cmdline[0], python) or (
        os.path.dirname(cmdline[0]) == ""
        and os.path.basename(cmdline[0]) == os.path.basename(python)
    )
    if not python_match:
        return False

    absolute_script = any(_same_path(token, script) for token in cmdline)
    if absolute_script:
        return True

    # A manually started dashboard may have the historical relative argv.  The
    # recorded interpreter plus the exact relative script is enough when the
    # process cwd can also be confirmed.
    relative_script = any(
        token in ("dashboard/live_server.py", "./dashboard/live_server.py", "live_server.py")
        for token in cmdline
    )
    if not relative_script:
        return False
    cwd = _process_cwd(pid)
    return cwd == ROOT


def validate_identity(identity, expected_port=None):
    """Return ``(is_ours, reason)`` after all non-signalling checks."""
    if not isinstance(identity, dict):
        return False, "identity is not an object"

    recorded_root = identity.get("repo_root")
    if not isinstance(recorded_root, str) or not recorded_root:
        return False, "identity has no repo_root"
    if os.path.realpath(recorded_root) != ROOT:
        return False, "identity repo_root does not match this checkout"

    port = _port_value(identity.get("port"))
    if port is None:
        return False, "identity has an invalid port"
    if expected_port is not None and port != expected_port:
        return False, "identity port does not match PENROSE_PORT"

    pid = _pid_value(identity.get("pid"))
    if pid is None:
        return False, "identity has an invalid pid"
    if not _pid_alive(pid):
        return False, "pid %d is not running" % pid
    if not _process_looks_like_dashboard(pid, identity):
        return False, "pid %d is not positively identified as this dashboard" % pid
    return True, None


def _port_owner(port):
    """Best-effort LISTEN owner lookup; failure deliberately returns unknown."""
    try:
        result = subprocess.run(
            ["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN", "-Fp"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in result.stdout.splitlines():
        if line.startswith("p"):
            pid = _pid_value(line[1:].strip())
            if pid is not None:
                return pid
    return None


def _port_is_bound(port):
    """Return ``(bound, owner_pid_or_none)`` without inspecting or signalling the owner."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                return True, _port_owner(port)
            return True, None
        return False, None
    finally:
        sock.close()


def _occupied_port_message(port, owner):
    shown_owner = str(owner) if owner is not None else "unknown"
    return (
        "port %d is owned by an unverified process (pid %s or unknown); "
        "refusing to start/kill it" % (port, shown_owner)
    )


def _launch_dashboard():
    """Replace the controller with the foreground dashboard process."""
    try:
        os.execv(sys.executable, [sys.executable, DASHBOARD_SCRIPT])
    except OSError as exc:
        print("dash_ctl: unable to start dashboard: %s" % exc, file=sys.stderr)
        return 1
    return 0


def start():
    port, error = _configured_port()
    if port is None:
        print("dash_ctl: %s" % error, file=sys.stderr)
        return 1

    identity, _read_error = _read_identity()
    if identity is not None:
        verified, _reason = validate_identity(identity, expected_port=port)
        if verified:
            pid = _pid_value(identity["pid"])
            print(
                "dashboard already running: PID %d URL http://127.0.0.1:%d/"
                % (pid, port)
            )
            return 0

    bound, owner = _port_is_bound(port)
    if bound:
        print(_occupied_port_message(port, owner), file=sys.stderr)
        return 1
    return _launch_dashboard()


def _remove_identity_if_matches(identity):
    current, _reason = _read_identity()
    if current is None:
        return
    identity_keys = (
        "pid", "repo_root", "port", "engine_sha_at_start", "started_at", "python_executable"
    )
    if any(current.get(key) != identity.get(key) for key in identity_keys):
        return
    try:
        os.unlink(IDENTITY_FILE)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _wait_for_exit(pid):
    deadline = time.monotonic() + STOP_WAIT_SECONDS
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(STOP_POLL_SECONDS)
    return not _pid_alive(pid)


def stop():
    port, error = _configured_port()
    if port is None:
        print("dash_ctl: %s" % error, file=sys.stderr)
        return 1

    identity, read_error = _read_identity()
    if identity is None:
        print("refusing to stop dashboard: %s" % read_error)
        return 1

    verified, reason = validate_identity(identity, expected_port=port)
    if not verified:
        print("refusing to stop dashboard: %s" % reason)
        return 1

    pid = _pid_value(identity["pid"])
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        _remove_identity_if_matches(identity)
        print("dashboard is not running (pid %d exited)" % pid)
        return 0
    except OSError as exc:
        print("unable to stop verified dashboard pid %d: %s" % (pid, exc), file=sys.stderr)
        return 1

    if _wait_for_exit(pid):
        _remove_identity_if_matches(identity)
        print("stopped dashboard pid %d" % pid)
        return 0

    # Re-validate immediately before the hard signal: a reused PID must never
    # receive SIGKILL merely because it occupied the old identity record.
    still_ours, reason = validate_identity(identity, expected_port=port)
    if not still_ours:
        print("dashboard did not stop; refusing SIGKILL: %s" % reason, file=sys.stderr)
        return 1
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as exc:
        print("unable to kill verified dashboard pid %d: %s" % (pid, exc), file=sys.stderr)
        return 1
    _remove_identity_if_matches(identity)
    print("stopped dashboard pid %d (SIGKILL)" % pid)
    return 0


def status():
    port, error = _configured_port()
    if port is None:
        print("not running (%s)" % error)
        return 0

    identity, read_error = _read_identity()
    if identity is None:
        print("not running" if read_error == "identity file missing" else "not running (%s)" % read_error)
        return 0

    verified, reason = validate_identity(identity, expected_port=port)
    if not verified:
        print("not running (%s)" % reason)
        return 0

    current_sha = _git_head_sha()
    stale = identity.get("engine_sha_at_start") != current_sha
    print("pid=%s" % identity.get("pid"))
    print("port=%s" % identity.get("port"))
    print("engine_sha_at_start=%s" % identity.get("engine_sha_at_start"))
    print("started_at=%s" % identity.get("started_at"))
    print("stale=%s" % stale)
    print("url=http://127.0.0.1:%s/" % identity.get("port"))
    return 0


def restart():
    # start() performs the final port check, so a refused/missing stop cannot
    # turn into a signal to an unverified process or a double-start.
    stop()
    return start()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "stop", "restart"))
    args = parser.parse_args(argv)
    try:
        return {"start": start, "status": status, "stop": stop, "restart": restart}[args.command]()
    except KeyboardInterrupt:
        print("dash_ctl: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print("dash_ctl: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
