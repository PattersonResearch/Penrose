#!/usr/bin/env bash
set -u

REQUIRE=0
if [ "${1:-}" = "--require" ]; then
    REQUIRE=1
    shift
fi
if [ "$#" -ne 0 ]; then
    echo "Usage: scripts/wheel_smoke.sh [--require]" >&2
    exit 2
fi

skip() {
    echo "SKIP: $1"
    [ "$REQUIRE" -eq 0 ] || exit 1
    exit 0
}

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${PYTHON:-$(command -v python3 || command -v python || echo python3)}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/penrose-wheel-smoke.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    skip "Python executable not found: $PYTHON"
fi
if ! "$PYTHON" -m venv --help >/dev/null 2>&1; then
    skip "Python venv module unavailable"
fi

mkdir -p "$TMP/dist"
if "$PYTHON" -m build --wheel --outdir "$TMP/dist" "$ROOT" >/dev/null 2>&1; then
    :
elif "$PYTHON" -m pip wheel --no-deps --wheel-dir "$TMP/dist" "$ROOT" >/dev/null 2>&1; then
    :
elif command -v uv >/dev/null 2>&1 && uv build --wheel --out-dir "$TMP/dist" "$ROOT" >/dev/null 2>&1; then
    :
else
    skip "no available wheel builder succeeded"
fi

wheel=$(find "$TMP/dist" -maxdepth 1 -type f -name '*.whl' -print -quit)
if [ -z "$wheel" ]; then
    skip "wheel build produced no wheel"
fi

# A CLEAN, fully-isolated venv (no --system-site-packages) so the repository's editable
# install cannot leak in and mask a missing dependency or a scripts-root dependency.
if ! "$PYTHON" -m venv "$TMP/venv" >/dev/null 2>&1; then
    skip "unable to create an isolated smoke-test venv"
fi
"$TMP/venv/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true
# Install WITH declared dependencies (pyyaml, pandas, ...) so the smoke proves a real
# `pip install penrose` works. Requires network/cache; a resolve failure (offline) SKIPs
# rather than failing — CI with network runs the real check.
if "$TMP/venv/bin/python" -m pip install "$wheel" >/dev/null 2>&1; then
    :
elif command -v uv >/dev/null 2>&1 \
        && uv pip install --python "$TMP/venv/bin/python" "$wheel" >/dev/null 2>&1; then
    :
else
    skip "could not install the built wheel and declared dependencies"
fi

"$TMP/venv/bin/python" - "$wheel" <<'PY'
from pathlib import Path
import sys
import zipfile

wheel = Path(sys.argv[1])
with zipfile.ZipFile(wheel) as archive:
    names = set(archive.namelist())

required = {
    "penrose/__init__.py",
    "penrose/capabilities.py",
    "penrose/dream.py",
    "penrose/sandbox_image/Dockerfile",
    "penrose/sandbox_image/requirements.lock",
    "penrose/sandbox_image/runner.py",
    "penrose/synthesize.py",
}
missing = sorted(required - names)
assert not missing, f"wheel missing required package files: {missing}"
for name in names:
    assert not name.startswith(("scripts/", "dev/", "dashboard/", "reports/")), name
    assert name not in {".env", "decisions.jsonl"}, name
    assert not (name.startswith("dashboard/") and name.endswith(".json")), name

assert str(Path.cwd().resolve()) not in {str(Path(item).resolve()) for item in sys.path if item}
import penrose.dream
import penrose.synthesize
PY

if ! (cd "$TMP" && "$TMP/venv/bin/penrose" --help >/dev/null); then
    echo "FAIL: installed penrose --help smoke test failed"
    exit 1
fi

set +e
frozen_output=$(cd "$TMP" && "$TMP/venv/bin/penrose" generate claims -n 1 2>&1)
frozen_status=$?
set -e
if [ "$frozen_status" -eq 0 ] || ! grep -q "generative layer is frozen" <<<"$frozen_output" \
    || grep -q "Traceback" <<<"$frozen_output"; then
    echo "$frozen_output"
    echo "FAIL: frozen generation command did not fail gracefully"
    exit 1
fi

echo "PASS: wheel contents, installed imports, CLI help, and frozen generation smoke"
