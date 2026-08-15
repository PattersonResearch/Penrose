#!/usr/bin/env python3
"""
penrose v1 dashboard - READ-ONLY live server.

Serves dashboard/index.html with `window.__LIVE__` injected from three on-disk
data sources at request time. It does not write research state; only its lifecycle
identity metadata is maintained under reports/.

Architecture:
  - index.html ships with realistic placeholder data and renders standalone.
  - This server overlays real values one key at a time (per-key fallback): a
    failing/missing source is simply omitted, so its placeholder survives and
    the page never blanks.
  - stdlib only (http.server). No framework, no build step, no node_modules.
  - Caches built HTML and refreshes every 60s on a daemon thread.
  - Python code changes require a process restart: a dashboard started BEFORE an edit
    keeps running the old bytecode. The server captures its engine SHA at startup and
    surfaces drift in window.__LIVE__.server_meta (stale_code).

Sources (all read-only):
  1. dashboard/live.json        -> latest-run state and provenance
  2. decisions.jsonl            -> append-only verdict archive (current + superseded)
  3. dream/synthesis summaries  -> generated-search funnel and failure state
  4. dashboard/corpus.json      -> leveled corpus readiness
  5. review_queue.jsonl         -> Action Required queue (one JSON obj per line)
  6. reports/*.md/jsonl         -> source reports and recent analysis

Run:  python3 live_server.py        (default port 8077)
"""

import datetime
import errno
import hashlib
import importlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import CancelledError as FutureCancelledError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

try:
    from . import origin_policy
except ImportError:  # running live_server.py directly from the dashboard directory
    import origin_policy  # type: ignore[no-redef]

# F15 endpoints (preflight + submit + token) - writes are scoped to inbox/ only
sys_imported = False
try:
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import write_api  # noqa: E402
    sys_imported = True
except Exception as e:  # noqa: BLE001
    write_api = None
    print("[penrose] write_api unavailable (F15 disabled):", e)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # penrose/

# Canonical live/dead decision semantics: the engine owns "which decision rows are live"
# in penrose.decisions_io; the dashboard must project that, never re-derive it, so the two
# cannot drift. Loud fallback to the local
# projection only if the engine package is unimportable (never expected in-repo).
try:
    import sys as _sys2
    _sys2.path.insert(0, os.path.join(ROOT, "src"))
    from penrose import views as _views
    from penrose import storage as _storage
    from penrose.views import decision_epoch_summaries as _decision_epoch_summaries
    from penrose.corpus_epoch_meta import (  # noqa: E402
        LEGACY_EPOCH_ID as _LEGACY_EPOCH_ID,
        active_corpus_epoch_id as _active_corpus_epoch_id,
    )
    from penrose.decisions_io import latest_live_decisions as _latest_live_decisions
    from penrose.decisions_io import _decision_identity as _canonical_identity
    from penrose.failures import (
        engine_invariant_failure as _engine_invariant_failure,
        redact_operator_detail as _redact_operator_detail,
    )
except Exception as _e:  # noqa: BLE001
    _views = None
    _storage = None
    _decision_epoch_summaries = None
    _LEGACY_EPOCH_ID = "legacy-epoch-0"
    _active_corpus_epoch_id = None
    _latest_live_decisions = None
    _canonical_identity = None
    _engine_invariant_failure = None
    _redact_operator_detail = None
    print("[penrose] decisions_io unavailable -- dashboard falls back to its LOCAL "
          "live-decision projection (drift risk):", _e)

try:
    from penrose.corpus import reserve_epoch_status as _reserve_epoch_status
except Exception:  # noqa: BLE001 - optional read-only projection must fail open
    _reserve_epoch_status = None

try:
    from penrose import settings as _settings_backend
except Exception:  # noqa: BLE001 - optional read-only projection must fail soft
    _settings_backend = None
    print("[penrose] settings backend unavailable -- dashboard settings view disabled")
INDEX = os.path.join(HERE, "index.html")
LIVE_JSON = os.path.join(HERE, "live.json")
REVIEW_QUEUE = os.path.join(ROOT, "review_queue.jsonl")
REPORTS_DIR = os.path.join(ROOT, "reports")
REPLAY_PROGRESS_JSON = os.path.join(REPORTS_DIR, "replay_progress.json")
CAPTURE_FRESHNESS_JSON = os.path.join(REPORTS_DIR, "capture_freshness.json")
DECISIONS_LOG = os.path.join(ROOT, "decisions.jsonl")
DREAM_RUNS = os.path.join(ROOT, "dream_runs.jsonl")
INBOX_PREVIEW_MAX_BYTES = 1_000_000
PROGRESS_STALE_SECONDS = 180


def _effective_progress(payload):
    """Fail open to idle when a running progress heartbeat is stale or invalid."""
    if not isinstance(payload, dict):
        return {"running": False}
    if payload.get("running") is not True:
        return payload
    try:
        raw_updated = payload.get("updated_at")
        if not isinstance(raw_updated, str) or not raw_updated.strip():
            raise ValueError("missing progress timestamp")
        updated = datetime.datetime.fromisoformat(raw_updated.replace("Z", "+00:00"))
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)
        stale = (now - updated.astimezone(datetime.timezone.utc)).total_seconds() > PROGRESS_STALE_SECONDS
    except Exception:  # noqa: BLE001 -- malformed heartbeats must never break the dashboard
        stale = True
    if not stale:
        return payload
    return {**payload, "running": False, "stale": True}


def _read_progress(path):
    try:
        if not os.path.exists(path):
            return {"running": False}
        with open(path, "r", encoding="utf-8") as f:
            return _effective_progress(json.load(f))
    except Exception:  # noqa: BLE001 -- both dashboard progress surfaces fail open to idle
        return {"running": False}


def _finite_json(value):
    """Recursively replace non-finite floats (NaN, Infinity, -Infinity) with None.

    Python's json.dumps emits bare `NaN`/`Infinity` literals by default. Those are
    valid JavaScript (so an embedded window.__LIVE__ literal still parses), but they
    are INVALID JSON - the browser's fetch().json() / JSON.parse() throws on them.
    That silently broke the /live.json poll: every 8s fetch threw, was swallowed by
    the poll's catch{}, and the activity panel + status dot never updated live (only
    a full page reload, which uses the JS-literal blob, refreshed them). Sanitize to
    null so both the embedded blob and the /live.json endpoint are strict-JSON valid.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return value


def _json_for_script(value):
    """Serialize JSON safe to embed inside an HTML <script> element.

    json.dumps does not escape <, >, & or the JS line separators, so a tainted
    string (e.g. a claim statement carrying '</script>...') would break out of
    the script element at HTML-parse time before any client-side escaping runs.
    Escaping these to \\uXXXX is inert in JSON yet cannot terminate the element.
    """
    return (json.dumps(_finite_json(value), default=float)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
            .replace("\u2028", "\u2028")
            .replace("\u2029", "\u2029"))
SYNTHESIS_RUNS = os.path.join(ROOT, "synthesis_runs.jsonl")
CORPUS_JSON = os.path.join(HERE, "corpus.json")
VOCABULARY_JSON = os.path.join(ROOT, "src", "penrose", "vocabulary.json")
CORPUS_EPOCH_STATE_LIMIT = 200

PORT = int(os.environ.get("PENROSE_PORT", "8077"))
REFRESH_SECS = 60

_cache_lock = threading.Lock()
_cache_html = b""
_LIVE_IDLE_LOGGED = False
_LAST_DASHBOARD_PENNIE_CHAT = None
_PENNIE_CHAT_PATHS = frozenset({
    "/chat",
    "/prepare-hypothesis",
    "/preflight",
    "/attach-paper",
})
_PENNIE_DISABLED_MESSAGE = (
    "Pennie chat is disabled in settings; enable via penrose configure"
)
_DOCS_CONTEXT = None
_DOCS_CONTEXT_ERROR = None
_DOCS_CONTEXT_LOCK = threading.Lock()
_DOCS_INDEX = None
_DOCS_INDEX_MTIME = None
_DOCS_INDEX_LOCK = threading.Lock()


def _load_docs_context(force_reload=False):
    """Load the public-site renderer and build its immutable navigation map once."""
    global _DOCS_CONTEXT, _DOCS_CONTEXT_ERROR
    with _DOCS_CONTEXT_LOCK:
        if _DOCS_CONTEXT is not None and not force_reload:
            return _DOCS_CONTEXT
        if _DOCS_CONTEXT_ERROR is not None and not force_reload:
            raise RuntimeError(_DOCS_CONTEXT_ERROR)
        try:
            scripts_dir = os.path.join(ROOT, "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            build_site = importlib.import_module("build_site")
            # render_markdown raises SystemExit when this dependency is absent;
            # preflight it here so the HTTP boundary can return a JSON error.
            build_site.require_markdown()
            navigation, pages = build_site.load_navigation()
            target_map = build_site.output_target_map(pages)
            _DOCS_CONTEXT = (build_site, navigation, pages, target_map)
            _DOCS_CONTEXT_ERROR = None
            return _DOCS_CONTEXT
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - HTTP boundary fails soft
            _DOCS_CONTEXT = None
            _DOCS_CONTEXT_ERROR = "Offline documentation renderer unavailable: %s" % exc
            raise RuntimeError(_DOCS_CONTEXT_ERROR) from exc


def _read_docs_navigation():
    """Return the small, validated navigation projection used by the dashboard."""
    _build_site, navigation, pages, _target_map = _load_docs_context()
    declared = {page.source.as_posix(): page for page in pages}
    groups = []
    for group in navigation.get("groups", []):
        nav_pages = []
        for raw_page in group.get("pages", []):
            raw_path = str(raw_page.get("path", ""))
            page = declared.get(Path(raw_path).as_posix())
            if page is not None:
                nav_pages.append({"title": page.title, "path": page.source.as_posix()})
        groups.append({"title": str(group.get("title", "Documentation")), "pages": nav_pages})
    return {
        "title": str(navigation.get("title", "Penrose documentation")),
        "home": str(navigation.get("home", "README.md")),
        "groups": groups,
    }


def _docs_sources_mtime():
    """Return the newest Markdown/navigation mtime used by the search corpus."""
    docs_root = Path(ROOT) / "documentation"
    sources = list(docs_root.rglob("*.md"))
    sources.append(docs_root / "navigation.json")
    return max(source.stat().st_mtime_ns for source in sources)


def _read_docs_search_index():
    """Return the cached shared search index, rebuilding after documentation edits."""
    global _DOCS_INDEX, _DOCS_INDEX_MTIME
    try:
        freshness = _docs_sources_mtime()
    except (Exception, SystemExit):  # noqa: BLE001 - a cached result may still be useful
        with _DOCS_INDEX_LOCK:
            entries = _DOCS_INDEX if _DOCS_INDEX is not None else []
        return {"version": 1, "entries": entries, "stale": True}

    with _DOCS_INDEX_LOCK:
        if _DOCS_INDEX is not None and freshness <= _DOCS_INDEX_MTIME:
            return {"version": 1, "entries": _DOCS_INDEX, "stale": False}
        try:
            build_site, navigation, pages, target_map = _load_docs_context(force_reload=True)
            entries = build_site.build_search_index(navigation, pages, target_map)
        except (Exception, SystemExit):  # noqa: BLE001 - optional renderer fails open
            entries = _DOCS_INDEX if _DOCS_INDEX is not None else []
            return {"version": 1, "entries": entries, "stale": True}
        _DOCS_INDEX = entries
        _DOCS_INDEX_MTIME = freshness
        return {"version": 1, "entries": _DOCS_INDEX, "stale": False}


def _render_docs_page(requested_path):
    """Render one contained Markdown source with the public site's exact renderer."""
    build_site, navigation, pages, target_map = _load_docs_context()
    raw_path = str(requested_path or navigation.get("home", "README.md")).replace("\\", "/")
    docs_root = os.path.realpath(os.fspath(build_site.DOCUMENTATION_ROOT))
    try:
        candidate = os.path.realpath(os.path.join(docs_root, raw_path))
        contained = os.path.commonpath((docs_root, candidate)) == docs_root
    except (OSError, ValueError):
        return None
    if not contained or not candidate.lower().endswith(".md") or not os.path.isfile(candidate):
        return None

    source = Path(os.path.relpath(candidate, docs_root))
    home = Path(str(navigation.get("home", "README.md")))
    if source == home:
        current_output = Path("docs/index.html")
        title = str(navigation.get("title", "Penrose documentation"))
    else:
        current_output = Path("docs") / target_map.get(source.as_posix(), source.with_suffix(".html"))
        title = next((page.title for page in pages if page.source == source), source.stem.replace("-", " ").title())
    rendered, toc, _text = build_site.render_markdown(source, current_output, target_map)
    return {"title": title, "html": rendered, "toc": toc}


def _safe_error_payload(label, exc):
    """Build a cross-origin-safe error and log the full diagnostic privately."""
    if isinstance(exc, FutureCancelledError):
        raise exc
    if _engine_invariant_failure is not None:
        failure = _engine_invariant_failure(exc, boundary="dashboard.%s" % label)
        correlation_id = failure.audit_detail["correlation_id"]
    else:
        seed = "%s\0%s" % (label, type(exc).__name__)
        correlation_id = "eng-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    logging.getLogger("penrose.dashboard").error(
        "dashboard boundary failed label=%s correlation_id=%s",
        label,
        correlation_id,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return {
        "ok": False,
        "error": "%s unavailable" % label,
        "correlation_id": correlation_id,
    }


def _safe_settings_value(value):
    """Apply the W4 redactor recursively to an already-public setting value."""
    if _redact_operator_detail is None:
        raise RuntimeError("settings redactor unavailable")
    if isinstance(value, dict):
        return {str(key): _safe_settings_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_settings_value(item) for item in value]
    if isinstance(value, str):
        return _redact_operator_detail(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _redact_operator_detail(value)


def _read_settings_view():
    """Return the read-only dashboard projection of W13a settings metadata."""
    if _settings_backend is None:
        raise RuntimeError("settings backend unavailable")

    schema = _settings_backend.export_schema()
    effective = _settings_backend.effective_configuration(project_root=ROOT)
    grouped = {}
    for spec in schema["fields"]:
        setting_id = spec["id"]
        row = effective.get(setting_id, {})
        if spec["secret"]:
            status = row.get("value", {})
            secret_source = status.get("source", "missing")
            if secret_source not in {"environment", "keyring", "project_env", "missing"}:
                secret_source = "unknown"
            validation = status.get("validation", "missing")
            if validation not in {"not_checked", "missing", "valid", "invalid", "warning"}:
                validation = "unknown"
            current = {
                "configured": bool(status.get("configured")),
                "missing": bool(status.get("missing", not status.get("configured"))),
                "source": secret_source,
                "validation": validation,
            }
            source = current["source"]
        else:
            current = _safe_settings_value(row.get("value"))
            source = _safe_settings_value(row.get("source", "derived"))

        category = spec["category"]
        group = grouped.setdefault(category, {
            "category": category,
            "title": category.replace("-", " ").title(),
            "settings": [],
        })
        group["settings"].append({
            "id": setting_id,
            "env_var": spec.get("env_var"),
            "title": _safe_settings_value(spec["title"]),
            "description": _safe_settings_value(spec["description"]),
            "type": spec["value_type"],
            "classification": spec["classification"],
            "editability": spec["editability"],
            "dashboard_editability": "read_only",
            "restart_scope": spec["restart_scope"],
            "current": current,
            "source": source,
            "doc_link": spec["doc_link"],
        })

    return {
        "ok": True,
        "read_only": True,
        "schema_version": schema["schema_version"],
        "schema_hash": _settings_backend.schema_hash(),
        "configuration_commands": ["penrose configure", "penrose config doctor"],
        "groups": list(grouped.values()),
    }


def _fallback_dashboard_pennie_chat():
    """Resolve just Pennie's persisted flag when the full settings read fails.

    Project settings outrank user settings.  A present-but-unreadable source is
    not evidence that the setting is unset, so it reuses the last valid value or
    disables chat until the operator settings can be read again.
    """
    global _LAST_DASHBOARD_PENNIE_CHAT
    if _settings_backend is None:
        return (_LAST_DASHBOARD_PENNIE_CHAT
                if isinstance(_LAST_DASHBOARD_PENNIE_CHAT, bool) else False)

    setting_id = "features.dashboard_pennie_chat"
    paths = (
        _settings_backend.project_settings_path(ROOT),
        _settings_backend.user_settings_path(),
    )
    for path in paths:
        try:
            values, _revision = _settings_backend.read_settings_file(path)
        except Exception as e:  # noqa: BLE001 - an unreadable explicit value must fail closed
            print("[penrose] Pennie setting source unavailable:", e)
            return (_LAST_DASHBOARD_PENNIE_CHAT
                    if isinstance(_LAST_DASHBOARD_PENNIE_CHAT, bool) else False)
        if setting_id in values:
            enabled = values[setting_id]
            if not isinstance(enabled, bool):
                return (_LAST_DASHBOARD_PENNIE_CHAT
                        if isinstance(_LAST_DASHBOARD_PENNIE_CHAT, bool) else False)
            _LAST_DASHBOARD_PENNIE_CHAT = enabled
            return enabled

    # Both authoritative files were readable and neither configured the flag.
    # Default-on is valid only for this fully-readable, genuinely-unset case;
    # do not cache it as though it were an explicit operator choice.
    return True


def _read_dashboard_features():
    """Return dashboard-only flags without ever turning Pennie on after a read error."""
    global _LAST_DASHBOARD_PENNIE_CHAT
    if _settings_backend is not None:
        try:
            effective = _settings_backend.effective_configuration(project_root=ROOT)
            row = effective["features.dashboard_pennie_chat"]
            enabled = row["value"]
            if not isinstance(enabled, bool):
                raise RuntimeError("Pennie dashboard setting is not boolean")
            if row.get("source") != "default":
                _LAST_DASHBOARD_PENNIE_CHAT = enabled
            return {"dashboard_pennie_chat": enabled}
        except Exception as e:  # noqa: BLE001 - recover the one safety-relevant flag directly
            print("[penrose] dashboard feature settings unavailable:", e)
    return {"dashboard_pennie_chat": _fallback_dashboard_pennie_chat()}


def _zeroed_live_stats():
    """Return the complete zeroed stats shape used by a post-reset idle dashboard."""
    return {
        "sources": 0, "claims": 0, "kills": 0, "watch": 0, "supported": 0,
        "underpowered": 0, "pending_module": 0, "needs_data": 0, "needs_review": 0,
        "cannot_replicate": 0, "insufficient_data": 0, "engine_errors": 0, "principles": 0,
        "modules": 0, "specs_pending": 0,
    }


def _log_live_idle_once(reason):
    global _LIVE_IDLE_LOGGED
    if _LIVE_IDLE_LOGGED:
        return
    _LIVE_IDLE_LOGGED = True
    print("[penrose] dashboard live state is idle: %s" % reason, file=sys.stderr)


# ------------------------------------------------------------------- server freshness
# A long-running dashboard process started BEFORE a code edit keeps executing the old
# bytecode, so its assembled window.__LIVE__ can drift from the canonical readers. We
# capture the engine git SHA once at process startup and re-read HEAD at build time to
# surface "this server is running stale code" so operators know a restart is needed.
def _git_head_sha():
    """Return the engine git SHA (HEAD) at ROOT, or 'unknown' if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5,
        ).decode("utf-8").strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _utc_now_iso():
    """Current UTC time as an ISO-8601 'Z' stamp."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Captured ONCE at process startup (import time) - never per request.
_START_PID = os.getpid()
_START_SHA = _git_head_sha()
_STARTED_AT = _utc_now_iso()


def _dashboard_pid_path():
    """Return the regenerable lifecycle identity path for this checkout."""
    return os.path.join(REPORTS_DIR, "dashboard.pid.json")


def _write_dashboard_identity(port):
    """Best-effort atomic lifecycle record; identity IO must never stop the server."""
    path = _dashboard_pid_path()
    temporary = None
    try:
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        identity = {
            "pid": _START_PID,
            "repo_root": os.path.realpath(ROOT),
            "port": int(port),
            "engine_sha_at_start": _START_SHA,
            "started_at": _STARTED_AT,
            "python_executable": sys.executable,
        }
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
    except Exception as exc:  # noqa: BLE001
        print("[penrose] dashboard identity unavailable:", exc)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _remove_dashboard_identity(port):
    """Remove only this process's record, and fail soft on all lifecycle IO."""
    path = _dashboard_pid_path()
    try:
        with open(path, "r", encoding="utf-8") as stream:
            identity = json.load(stream)
        if not isinstance(identity, dict):
            return
        if (
            identity.get("pid") != _START_PID
            or os.path.realpath(identity.get("repo_root", "")) != os.path.realpath(ROOT)
            or identity.get("port") != int(port)
            or identity.get("engine_sha_at_start") != _START_SHA
            or identity.get("started_at") != _STARTED_AT
            or identity.get("python_executable") != sys.executable
        ):
            return
        os.unlink(path)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- source readers
def _read_jsonl(path):
    """Read valid object rows from a JSONL file; malformed rows are isolated."""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def _is_engine_self_test_claim_id(value):
    """Whether an advisory-provenance id belongs to an engine self-test."""
    return bool(re.search(r"(^|[-_])(dogfood|test)(?=[-_]|$)", str(value or ""), re.I))


def _dashboard_connections_view(payload):
    """Remove engine-self-test claim ids from the public advisory projection."""
    view = dict(payload)
    principles = []
    for raw in payload.get("principles") or []:
        if not isinstance(raw, dict):
            continue
        row = dict(raw)
        for key in ("supporting", "provenance", "example_claim_ids"):
            if isinstance(row.get(key), list):
                row[key] = [item for item in row[key]
                            if not _is_engine_self_test_claim_id(item)]
        principles.append(row)
    view["principles"] = principles

    clusters = []
    for raw in payload.get("failure_clusters") or []:
        if not isinstance(raw, dict):
            continue
        row = dict(raw)
        if isinstance(row.get("members"), list):
            row["members"] = [item for item in row["members"]
                              if not _is_engine_self_test_claim_id(item)]
            row["n"] = len(row["members"])
        if row.get("n", 0):
            clusters.append(row)
    view["failure_clusters"] = clusters
    view["similarity_links"] = [
        row for row in payload.get("similarity_links") or []
        if isinstance(row, dict)
        and not _is_engine_self_test_claim_id(row.get("a"))
        and not _is_engine_self_test_claim_id(row.get("b"))
    ]
    return view


def _repo_relative_display_path(value):
    """Hide a local checkout prefix from a path intended for dashboard display."""
    if not isinstance(value, str) or not os.path.isabs(value):
        return value
    root = os.path.realpath(ROOT)
    resolved = os.path.realpath(value)
    try:
        if os.path.commonpath((root, resolved)) == root:
            return os.path.relpath(resolved, root).replace(os.sep, "/")
    except ValueError:
        pass
    return value


def _idle_live_state():
    """Return an explicit, non-placeholder state for an absent/broken live file."""
    epoch = _read_corpus_epoch()
    epoch_text = str(epoch) if epoch not in (None, "") else "unknown"
    return {
        "updated_at": None,
        "status": "idle",
        "idle": True,
        "status_badge": "idle",
        "synthetic_warning": False,
        "data_provenance": {},
        "stats": _zeroed_live_stats(),
        "decisions": [],
        "pipeline_status": "idle",
        "source_id": None,
        "source_title": "No source loaded",
        "source_archive": None,
        "data_requests": [],
        "notice": "No live run since the corpus-epoch reset (active epoch %s). Idle." % epoch_text,
        "corpus_epoch_id": epoch,
        "active_corpus_epoch_id": epoch,
    }


def _read_live_json():
    """live.json -> the bulk of window.__LIVE__ (per-key), fail-open to real idle."""
    try:
        with open(LIVE_JSON, "r", encoding="utf-8") as f:
            d = json.load(f)
    except FileNotFoundError:
        _log_live_idle_once("live.json is absent")
        return _idle_live_state()
    except (OSError, ValueError, TypeError) as exc:
        _log_live_idle_once("live.json is unreadable (%s)" % type(exc).__name__)
        return _idle_live_state()
    if not isinstance(d, dict) or not d:
        _log_live_idle_once("live.json is empty or not an object")
        return _idle_live_state()
    out = {}
    for k in ("updated_at", "status", "idle", "status_badge", "synthetic_warning",
              "data_provenance", "stats", "decisions",
              "pipeline_status", "source_id", "source_title", "source_archive",
              "data_requests", "notice", "corpus_epoch_id", "active_corpus_epoch_id"):
        if k in d:
            out[k] = d[k]
    return out


_RECENT_RUN_CLAIM_LIMIT = 12
_RECENT_RUN_STATEMENT_LIMIT = 280


def _short_recent_claim(*values):
    """Return one bounded, single-line human claim string for the dashboard."""
    for value in values:
        if value is None:
            continue
        text = " ".join(str(value).split()).strip()
        if not text:
            continue
        if len(text) > _RECENT_RUN_STATEMENT_LIMIT:
            text = text[:_RECENT_RUN_STATEMENT_LIMIT - 1].rstrip() + "…"
        return text
    return ""


def _recent_run_claims(run, ctx_index=None):
    """Join compact decisions to extracted claim text without mutating run state.

    runs.jsonl stores only {claim_id, verdict, kill_reason} per decision, so the
    human claim statement is resolved from the decisions-log context index keyed
    by claim_id (best-effort; falls back to any statement on the run row itself).
    """
    ctx_index = ctx_index if isinstance(ctx_index, dict) else {}
    decisions = run.get("decisions") if isinstance(run.get("decisions"), list) else []
    claims = run.get("claims") if isinstance(run.get("claims"), list) else []
    claim_rows = {
        str(row.get("claim_id")): row for row in claims
        if isinstance(row, dict) and row.get("claim_id") is not None
    }
    rows = []
    seen = set()

    def add(decision, claim):
        decision = decision if isinstance(decision, dict) else {}
        claim = claim if isinstance(claim, dict) else {}
        claim_id = decision.get("claim_id") or claim.get("claim_id")
        claim_key = str(claim_id or "")
        if not claim_key or claim_key in seen or len(rows) >= _RECENT_RUN_CLAIM_LIMIT:
            return
        stages = claim.get("stages") if isinstance(claim.get("stages"), dict) else {}
        p8 = stages.get("P8") if isinstance(stages.get("P8"), dict) else {}
        rows.append({
            "claim_id": claim_key,
            "decision_id": decision.get("decision_id") or claim.get("decision_id"),
            "verdict": decision.get("verdict") or claim.get("verdict")
                       or p8.get("verdict") or "unknown",
            "statement": _short_recent_claim(
                (ctx_index.get(claim_key) or {}).get("statement"),
                decision.get("statement"), decision.get("claim_statement"),
                claim.get("statement"), claim.get("claim_statement"),
                decision.get("rationale"), claim.get("rationale"),
            ),
        })
        seen.add(claim_key)

    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        add(decision, claim_rows.get(str(decision.get("claim_id") or ""), {}))
    for claim in claims:
        if isinstance(claim, dict):
            add({}, claim)
    return rows


_INBOX_KINDS = {".pdf": "paper", ".md": "note", ".txt": "note",
                ".tex": "paper", ".html": "paper"}


def _processed_source_ids():
    """source_ids that already have a run or a report - used to hide inbox items
    that have already been adjudicated from the 'awaiting kickoff' list."""
    done = set()
    runs_path = os.path.join(ROOT, "runs.jsonl")
    try:
        with open(runs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    sid = json.loads(line).get("source_id")
                except (json.JSONDecodeError, TypeError, AttributeError):
                    continue
                if sid:
                    done.add(str(sid))
    except OSError:
        pass
    try:
        for name in os.listdir(REPORTS_DIR):
            if name.endswith(".md"):
                done.add(name[:-3])
    except OSError:
        pass
    return done


def _read_inbox_pending(limit: int = 12):
    """List files dropped in inbox/ that have NOT yet been adjudicated (newest
    first). Read-only: names come straight from os.listdir (basenames only, no
    recursion, no traversal), so nothing here can escape inbox/."""
    inbox_dir = os.path.join(ROOT, "inbox")
    done = _processed_source_ids()
    out = []
    try:
        names = os.listdir(inbox_dir)
    except OSError:
        return []
    rows = []
    for name in names:
        if name.startswith("."):
            continue
        path = os.path.join(inbox_dir, name)
        if not os.path.isfile(path):
            continue
        stem, ext = os.path.splitext(name)
        if stem in done:
            continue
        try:
            st = os.stat(path)
        except OSError:
            continue
        rows.append({
            "name": name,
            "kind": _INBOX_KINDS.get(ext.lower(), "file"),
            "size_bytes": int(st.st_size),
            "mtime": st.st_mtime,
        })
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    for r in rows[:limit]:
        r.pop("mtime", None)
        out.append(r)
    return out


def _inbox_file_path(name):
    """Resolve an inbox-preview request to a real file path, or None if unsafe or
    missing. Basename-only + realpath containment blocks any path traversal."""
    name = os.path.basename(name or "")
    if not name or name.startswith("."):
        return None
    inbox_root = os.path.realpath(os.path.join(ROOT, "inbox"))
    fp = os.path.realpath(os.path.join(inbox_root, name))
    if os.path.dirname(fp) == inbox_root and os.path.isfile(fp):
        return fp
    return None


def _read_recent_runs(limit: int = 8):
    """runs.jsonl -> bounded summaries of the last N papers (newest first)."""
    runs_path = os.path.join(ROOT, "runs.jsonl")
    if not os.path.exists(runs_path):
        return []
    try:
        ctx_index = _claim_context_index()
    except OSError:
        ctx_index = {}
    out = []
    try:
        with open(runs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(r, dict):
                    continue
                decisions = r.get("decisions") if isinstance(r.get("decisions"), list) else []
                counts = {}
                provenance_counts = {}
                for d in decisions:
                    if not isinstance(d, dict):
                        continue
                    v = d.get("verdict", "?")
                    if v == "duplicate":
                        provenance_counts[v] = provenance_counts.get(v, 0) + 1
                        continue
                    counts[v] = counts.get(v, 0) + 1
                relevance = r.get("relevance") if isinstance(r.get("relevance"), dict) else {}
                item = {
                    "source_id": r.get("source_id", "?"),
                    "title": r.get("source_title") or r.get("source_id", "?"),
                    "run_at": r.get("run_at", ""),
                    "off_domain": bool(r.get("off_domain")),
                    "relevance_reason": relevance.get("reason", ""),
                    "claims": r.get("claims_extracted", len(decisions)),
                    "counts": counts,
                    "claims_list": _recent_run_claims(r, ctx_index),
                }
                if provenance_counts:
                    item["provenance_counts"] = provenance_counts
                out.append(item)
    except OSError:
        return []
    return list(reversed(out))[:limit]


# --- claim-kind classification (slice 1: display-only heuristic; slice 2 makes it a
# persisted `claim_kind` on decision/frozen-spec records so run.py routing and the dashboard
# share one source of truth). A relationship/structural claim (a correlation, regime break, predictive
# regression) must never be shown as if it were a P&L strategy verdict. ---
_STRATEGY_CLAIM_TYPES = {
    "trading_strategy", "event_market_strategy", "formulaic_signal",
    "cross_sectional_sort", "relative_sharpe", "cross_sectional_alpha",
}
_RELATIONSHIP_CLAIM_TYPES = {
    "predictive_regression", "structural_proposition", "event_study",
    "forecast_skill", "factor_spanning", "provided_series_statistic",
    "correlation_regime_break", "descriptive_statistical",
}


def _classify_claim_kind(claim_type, strategy_class, kill_criterion):
    """Best-effort STRATEGY vs RELATIONSHIP from existing fields. NOTE: extraction frequently
    stamps claim_type='trading_strategy' even on descriptive claims (the arxiv correlation case),
    so strong relationship signals OVERRIDE claim_type; only then do we trust the declared type.
    Conservative: defaults to 'strategy' (the common case) absent any relationship signal."""
    ct = str(claim_type or "").strip().lower()
    sc = str(strategy_class or "").lower()
    kc = str(kill_criterion or "").strip().lower()
    if ("correlation" in sc or "correlation" in ct or "regime" in ct
            or kc.startswith("n/a") or "structural" in kc or "descriptive" in kc
            or "not a trading strategy" in kc):
        return "relationship"
    if ct in _RELATIONSHIP_CLAIM_TYPES:
        return "relationship"
    if ct in _STRATEGY_CLAIM_TYPES:
        return "strategy"
    return "strategy"


def _concise_statement(text):
    """First sentence of a claim_translation, trimmed to a headline length; '' if unusable."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = s.replace("This claim is a ", "").replace("This claim ", "")
    first = s.split(". ")[0].strip().rstrip(".")
    if len(first) > 200:
        first = first[:197].rstrip() + "…"
    return first


def _read_analysis_reports(limit: int = 30):
    """analysis_index.jsonl -> recent backtested outcomes (newest first) for the
    Analysis Reports page: title, verdict, metrics, chart filename."""
    p = os.path.join(ROOT, "reports", "analysis_index.jsonl")
    if not os.path.exists(p):
        return []
    if _storage is None:
        out = _read_jsonl(p)
    else:
        try:
            out, _reports = _storage.read_jsonl(
                p, policy=_storage.DERIVED_FAIL_OPEN
            )
        except Exception:  # noqa: BLE001 - dashboard reporting fails open
            return []
    rows = list(reversed(out))
    seen = set()
    deduped = []
    for row in rows:
        claim_id = row.get("claim_id")
        if claim_id and claim_id in seen:
            continue
        if claim_id:
            seen.add(claim_id)
        deduped.append(row)
    return _enrich_claim_rows(deduped[:limit])


def _claim_context_index():
    """Best-effort human context for operator surfaces keyed by claim id.

    Older append-only rows often stored only an internal identifier.  Later replay
    rows carry the frozen claim statement; use that display metadata without
    changing the canonical ledger or pretending it belongs to a different verdict.
    """
    context = {}
    if not os.path.exists(DECISIONS_LOG):
        return context
    with open(DECISIONS_LOG, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(row, dict):
                continue
            claim_id = str(row.get("claim_id") or "").strip()
            if not claim_id:
                continue
            spec = row.get("executable_frozen_spec")
            if not isinstance(spec, dict):
                spec = row.get("frozen_spec") if isinstance(row.get("frozen_spec"), dict) else {}
            statement = (row.get("statement") or row.get("claim_statement")
                         or spec.get("claim_statement")
                         or _concise_statement(spec.get("claim_translation")))
            source_id = row.get("source_id") or spec.get("source")
            item = context.setdefault(claim_id, {})
            if statement and str(statement).strip() != claim_id:
                item["statement"] = str(statement).strip()
            if source_id:
                item["source_id"] = str(source_id)
            for _k in ("claim_kind", "claim_type", "kill_criterion", "strategy_class"):
                _v = row.get(_k) or spec.get(_k)
                if _v and not item.get(_k):
                    item[_k] = _v
            if row.get("source_title") and str(row["source_title"]).strip() != claim_id:
                item["source_title"] = str(row["source_title"]).strip()
    return context


def _enrich_claim_rows(rows):
    """Add display-only claim context while preserving every row's evidence fields."""
    context = _claim_context_index()
    out = []
    for source in rows:
        row = dict(source) if isinstance(source, dict) else source
        if not isinstance(row, dict):
            out.append(row)
            continue
        claim_id = str(row.get("claim_id") or "")
        extra = context.get(claim_id, {})
        if not row.get("statement") or str(row.get("statement")).strip() == claim_id:
            if extra.get("statement"):
                row["statement"] = extra["statement"]
        if not row.get("source_id") and extra.get("source_id"):
            row["source_id"] = extra["source_id"]
        if (not row.get("source_title") or str(row.get("source_title")).strip() == claim_id):
            if extra.get("source_title"):
                row["source_title"] = extra["source_title"]
        # Kind is a REPORT concept: only stamp analysis-report rows (which carry a verdict/metrics),
        # never data-request rows (which carry missing_series) - keeps _enrich_claim_rows single-arg
        # so tests that monkeypatch it as `lambda rows: rows` and isolate the raw read still hold.
        is_report = ("missing_series" not in row) and (row.get("verdict") is not None or "metrics" in row)
        if is_report and not row.get("claim_kind"):
            if extra.get("claim_kind"):
                row["claim_kind"] = extra["claim_kind"]
            else:
                row["claim_kind"] = _classify_claim_kind(
                    row.get("claim_type") or extra.get("claim_type"),
                    row.get("strategy_class") or extra.get("strategy_class"),
                    row.get("kill_criterion") or extra.get("kill_criterion"),
                )
        out.append(row)
    return out


def _read_review_queue():
    """review_queue.jsonl -> canonical active proposal objects for Action Required."""
    if _views is not None:
        return _views.active_review_queue()

    # Local fallback must mirror penrose.views.active_review_queue(), which is the
    # source of truth for canonical active review state.
    latest = {}
    with open(REVIEW_QUEUE, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # skip a bad line; never blank the whole queue
            if not isinstance(row, dict):
                continue
            ident = _local_review_identity(row, line)
            latest[ident] = (line_no, row)
    active = []
    for ident, (line_no, row) in latest.items():
        if row.get("status", "pending") == "pending":
            item = dict(row)
            item["identity"] = ident
            active.append((line_no, item))
    return [row for _line_no, row in sorted(active, key=lambda item: item[0])]


def _read_dashboard_vocabulary():
    """Return only public verdict/routing copy needed by the browser UI."""
    with open(VOCABULARY_JSON, "r", encoding="utf-8") as stream:
        vocabulary = json.load(stream)
    compact = {}
    for section in ("verdicts", "routing_states"):
        for entry in vocabulary.get(section, []):
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            compact[str(entry["id"])] = {
                "display": str(entry.get("display") or entry.get("label") or entry["id"]),
                "short_explanation": str(entry.get("short_explanation") or ""),
            }
    return compact


def _local_review_identity(row, raw_line):
    ident = row.get("proposal_id") or row.get("decision_id")
    if ident not in ("", None):
        return str(ident)
    claim_id = row.get("claim_id")
    if claim_id not in ("", None):
        digest = hashlib.sha256(str(raw_line).encode("utf-8")).hexdigest()[:16]
        return "%s:%s:%s" % (claim_id, row.get("type", "unknown"), digest)
    return str(raw_line)


def _decision_key(row, row_no):
    return str(row.get("decision_id") or row.get("claim_id") or "row-%d" % row_no)


def _epoch_bucket(corpus_epoch_id, active_epoch):
    if corpus_epoch_id in (None, "", _LEGACY_EPOCH_ID):
        return _LEGACY_EPOCH_ID
    if active_epoch not in (None, "") and corpus_epoch_id == active_epoch:
        return "active"
    return "other"


def _epoch_label(bucket, corpus_epoch_id):
    if bucket == _LEGACY_EPOCH_ID:
        return "Legacy Epoch 0"
    if bucket == "active":
        return "Active Epoch %s" % str(corpus_epoch_id)
    return "Epoch %s" % str(corpus_epoch_id or "unknown")


def _compact_decision(row, *, current, row_no, active_epoch=None, title_map=None):
    """Keep the archive useful without injecting every nested robustness sample."""
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    keep_metrics = {
        k: metrics[k] for k in (
            "psr", "dsr", "edge_t", "oos_sharpe", "capacity_usd", "n_trials",
            "n_oos", "n_trades", "three_fold", "power_sufficient", "mde_ic",
            "mde_sharpe_ann", "resolution", "holdout", "synthetic_signal",
            "bootstrap", "permutation", "walk_forward", "capacity", "capacity_ci",
        ) if k in metrics
    }
    if isinstance(metrics.get("P7_spec_reconciliation"), dict):
        keep_metrics["P7_spec_reconciliation"] = metrics[
            "P7_spec_reconciliation"
        ]
    has_reconstruction_receipt = (
        metrics.get("oos_sharpe") is not None
        or any(row.get(key) is not None for key in (
            "reconstruction", "spec", "pipeline_spec", "claim_spec",
            "executable_frozen_spec", "replay_artifact",
        ))
        or metrics.get("spec_path") is not None
    )
    family = row.get("strategy_family")
    if isinstance(family, dict):
        family = "+".join(str(x) for x in family.get("components") or [])
    corpus_epoch_id = row.get("corpus_epoch_id")
    bucket = _epoch_bucket(corpus_epoch_id, active_epoch)
    reproduction = row.get("reproduction")
    parameters = reproduction.get("parameters") if isinstance(reproduction, dict) else {}
    claim = parameters.get("claim") if isinstance(parameters, dict) else {}
    statement = str(claim.get("statement") or "").strip() if isinstance(claim, dict) else ""
    source_id = str(row.get("source_id") or "")
    source_titles = title_map if isinstance(title_map, dict) else {}
    return {
        "decision_id": row.get("decision_id"), "claim_id": row.get("claim_id"),
        "source_id": row.get("source_id"), "run_id": row.get("run_id"),
        "statement": statement, "source_title": str(source_titles.get(source_id) or ""),
        "verdict": row.get("verdict") or "unknown", "kill_reason": row.get("kill_reason"),
        "rationale": row.get("rationale") or "", "strategy_class": row.get("strategy_class") or "",
        "strategy_family": family or "", "logged_at": row.get("logged_at") or "",
        "verified_by_human": bool(row.get("verified_by_human")), "metrics": keep_metrics,
        "has_reconstruction_receipt": has_reconstruction_receipt,
        "current": bool(current), "row_no": row_no,
        "corpus_epoch_id": corpus_epoch_id, "epoch_bucket": bucket,
        "epoch_label": _epoch_label(bucket, corpus_epoch_id),
    }


def _empty_archive_summary(*, offset=0, limit=2000):
    zero = {"verdicts": {}, "kills": 0, "kill_count": 0,
            "live_decisions": 0, "live_sources": 0}
    return {
        "physical_rows": 0, "decision_versions": 0, "unique_decisions": 0,
        "live_decisions": 0, "live_sources": 0, "historical_versions": 0,
        "supersession_markers": 0, "verdicts": {}, "kill_reasons": {},
        "strategy_classes": {}, "kill_timeline": [], "total_items": 0,
        "offset": offset, "limit": limit, "returned": 0, "truncated": False,
        "summary_scope": "all_latest_live",
        "epoch_summaries": {"active": dict(zero), "legacy": dict(zero), "all": dict(zero)},
        "active": dict(zero), "legacy": dict(zero), "all": dict(zero),
        "active_corpus_epoch_id": _read_corpus_epoch(),
    }


def _read_epoch_summaries(active_epoch=None):
    """Shared latest-live epoch summaries with a local zeroed fallback."""
    if _decision_epoch_summaries is not None:
        try:
            return _decision_epoch_summaries(DECISIONS_LOG, active_epoch=active_epoch)
        except Exception:  # noqa: BLE001 - dashboard reporting must fail open
            pass
    zero = {"verdicts": {}, "kills": 0, "kill_count": 0,
            "live_decisions": 0, "live_sources": 0}
    return {"active": dict(zero), "legacy": dict(zero), "all": dict(zero),
            "active_corpus_epoch_id": active_epoch}


def _read_decision_archive(limit=2000, offset=0):
    """Project authoritative current state while retaining every prior verdict version."""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 2000
    try:
        offset = int(offset)
    except (TypeError, ValueError):
        offset = 0
    limit = 2000 if limit <= 0 else min(limit, 5000)
    offset = max(0, offset)
    active_epoch = _read_corpus_epoch()
    if not os.path.exists(DECISIONS_LOG):
        return {"summary": _empty_archive_summary(offset=offset, limit=limit), "items": []}
    title_map = {}
    try:
        title_map = _views.source_display_titles() if _views is not None else {}
        if not isinstance(title_map, dict):
            title_map = {}
    except Exception:  # noqa: BLE001 - display enrichment must not break the archive
        title_map = {}
    rows = _read_jsonl(DECISIONS_LOG)
    observations, latest_index = [], {}
    marker_count, versions = 0, defaultdict(int)
    for row_no, row in enumerate(rows, start=1):
        key = _decision_key(row, row_no)
        if row.get("type") == "supersession_marker" or row.get("verdict") == "superseded":
            marker_count += 1
            latest_index.pop(key, None)
            continue
        versions[key] += 1
        observations.append((row_no, key, row))
        latest_index[key] = len(observations) - 1
    if _latest_live_decisions is not None:
        # Live set owned by penrose.decisions_io (same identity precedence as _decision_key);
        # rows with NO identity at all keep the local per-row fallback ("row-N" keys).
        canonical_live = {_canonical_identity(r) for r in _latest_live_decisions(DECISIONS_LOG)}
        canonical_live.discard("")
        current_indices = {idx for key, idx in latest_index.items()
                           if key in canonical_live or key.startswith("row-")}
    else:
        current_indices = set(latest_index.values())
    items = [_compact_decision(row, current=i in current_indices, row_no=row_no,
                               active_epoch=active_epoch, title_map=title_map)
             for i, (row_no, _key, row) in enumerate(observations)]
    current = [items[i] for i in sorted(current_indices)]
    provenance = [x for x in current if x.get("verdict") == "duplicate"]
    adjudications = [x for x in current if x.get("verdict") != "duplicate"]
    verdicts = Counter(str(x.get("verdict") or "unknown") for x in adjudications)
    kill_reasons = Counter(str(x.get("kill_reason") or "unspecified") for x in current
                           if x.get("verdict") == "kill")
    strategies = Counter(str(x.get("strategy_class") or "unclassified") for x in adjudications)
    sources = {str(x.get("source_id")) for x in adjudications if x.get("source_id")}
    kill_timeline = Counter()
    for item in items:
        if item.get("verdict") == "kill":
            stamp = str(item.get("logged_at") or "")
            kill_timeline[stamp[:7] if len(stamp) >= 7 else "unknown"] += 1
    newest_first = list(reversed(items))
    page_items = newest_first[offset:offset + limit]
    total_items = len(newest_first)
    epoch_summaries = _read_epoch_summaries(active_epoch)
    summary = {
        "physical_rows": len(rows), "decision_versions": len(observations),
        "unique_decisions": len(versions), "live_decisions": len(adjudications),
        "live_sources": len(sources), "historical_versions": len(observations) - len(current),
        "supersession_markers": marker_count, "verdicts": dict(sorted(verdicts.items())),
        "kill_reasons": dict(kill_reasons.most_common()),
        "strategy_classes": dict(strategies.most_common()),
        "kill_timeline": [{"month": month, "count": count}
                          for month, count in sorted(kill_timeline.items())],
        "total_items": total_items, "offset": offset, "limit": limit,
        "returned": len(page_items), "truncated": total_items > offset + len(page_items),
        "summary_scope": "all_latest_live",
        "epoch_summaries": epoch_summaries,
        "active": epoch_summaries.get("active", {}),
        "legacy": epoch_summaries.get("legacy", {}),
        "all": epoch_summaries.get("all", {}),
        "active_corpus_epoch_id": active_epoch,
    }
    if provenance:
        summary["provenance_states"] = {"duplicate": len(provenance)}
    return {"summary": summary, "items": page_items}


def _read_corpus_status():
    if not os.path.exists(CORPUS_JSON):
        return {"status": "missing", "source_file": "dashboard/corpus.json",
                "corpus_epoch_id": None, "levels": {}, "nodes": 0, "edges": 0}
    with open(CORPUS_JSON, "r", encoding="utf-8") as f:
        graph = json.load(f)
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), list) else []
    levels = Counter(str(node.get("level") or "unknown") for node in nodes if isinstance(node, dict))
    synthesis_nodes = levels.get("family_principle", 0) + levels.get("cross_family_mechanism", 0)
    generated_at = graph.get("generated_at")
    try:
        parsed = datetime.datetime.fromisoformat(str(generated_at).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        parsed = None
    if parsed is None or parsed.year < 2000:
        generated_at = datetime.datetime.fromtimestamp(
            os.path.getmtime(CORPUS_JSON), tz=datetime.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"status": "ready" if synthesis_nodes else "insufficient_abstraction",
            "source_file": "dashboard/corpus.json",
            "corpus_epoch_id": graph.get("corpus_epoch_id"),
            "generated_at": generated_at, "nodes": len(nodes),
            "edges": len(graph.get("edges") or []), "levels": dict(sorted(levels.items())),
            "synthesis_nodes": synthesis_nodes}


def _read_generation_status(limit=12):
    latest = {}
    legacy_without_id = []
    for kind, path in (("dream", DREAM_RUNS), ("synthesis", SYNTHESIS_RUNS)):
        if not os.path.exists(path):
            continue
        for row in _read_jsonl(path):
            run_id = row.get("synthesis_run_id") or row.get("dream_run_id")
            run = {
                "kind": kind, "run_id": run_id,
                "status": row.get("status") or "unknown", "registered_at": row.get("registered_at") or "",
                "completed_at": row.get("completed_at") or "",
                "generation_budget": int(row.get("generation_budget") or 0),
                "candidates_generated": int(row.get("candidates_generated") or 0),
                "candidates_admitted": int(row.get("candidates_admitted") or 0),
                "effective_search_denominator": int(row.get("effective_search_denominator") or 0),
                "error": str(row.get("error") or "")[:240],
            }
            # Funnel reports are advisory and may contain many per-slot drops. Keep the live
            # payload bounded and let the rest of Candidate Lab render when one report is bad.
            try:
                funnel = row.get("generation_funnel")
                run["funnel"] = (_bounded_json(funnel, limit=200, depth=6)
                                 if isinstance(funnel, dict) else None)
            except Exception:  # noqa: BLE001
                run["funnel"] = None
            if run_id:
                latest[(kind, str(run_id))] = run
            else:
                # Retain malformed/legacy one-row summaries without inventing a
                # shared identity that would collapse unrelated physical rows.
                legacy_without_id.append(run)
    runs = [*latest.values(), *legacy_without_id]
    runs.sort(key=lambda r: r.get("completed_at") or r.get("registered_at") or "", reverse=True)
    statuses = Counter(r["status"] for r in runs)
    return {"enabled": os.environ.get("PENROSE_GENERATIVE_LAYER", "0").lower()
            in {"1", "true", "yes", "on"}, "runs": runs[:limit], "total_runs": len(runs),
            "budget": sum(r["generation_budget"] for r in runs),
            "generated": sum(r["candidates_generated"] for r in runs),
            "admitted": sum(r["candidates_admitted"] for r in runs),
            "statuses": dict(sorted(statuses.items()))}


def _read_report_md(source_id):
    source_id = str(source_id or "").strip()
    if not source_id:
        return None
    safe_name = os.path.basename(source_id)
    if not safe_name:
        return None
    path = os.path.join(REPORTS_DIR, safe_name + ".md")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _read_optional_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_active_data_requests():
    if _views is None:
        return []
    return _enrich_claim_rows(list(_views.active_data_requests() or []))


def _read_active_review_count():
    if _views is not None:
        return int(_views.active_review_count() or 0)
    try:
        return len(_read_review_queue())
    except Exception:  # noqa: BLE001
        return 0


def _read_corpus_epoch():
    if _active_corpus_epoch_id is None:
        return None
    try:
        return _active_corpus_epoch_id()
    except Exception:  # noqa: BLE001 - epoch metadata is advisory dashboard state
        return None


def _bounded_json(value, limit=CORPUS_EPOCH_STATE_LIMIT, depth=4):
    """Keep optional migration-report structures useful without echoing large blobs."""
    if depth <= 0:
        return None if isinstance(value, (dict, list)) else value
    if isinstance(value, dict):
        return {str(k): _bounded_json(v, limit=limit, depth=depth - 1)
                for k, v in list(value.items())[:limit]}
    if isinstance(value, list):
        return [_bounded_json(v, limit=limit, depth=depth - 1) for v in value[:limit]]
    return value


def _epoch_run_file(active_epoch, filename):
    """Return an epoch report path only when it stays under the configured reports tree."""
    if active_epoch in (None, ""):
        return None
    epoch = str(active_epoch)
    if epoch in {".", ".."} or os.path.basename(epoch) != epoch:
        return None
    reports_root = os.path.realpath(REPORTS_DIR)
    candidate = os.path.join(REPORTS_DIR, "corpus_epoch_rebuild", epoch, filename)
    resolved = os.path.realpath(candidate)
    try:
        if os.path.commonpath((reports_root, resolved)) != reports_root:
            return None
    except ValueError:
        return None
    return candidate


def _epoch_identity_rows(value):
    """Normalize the report's identity map/list into a bounded display list."""
    if isinstance(value, dict):
        raw = []
        for identity, status in value.items():
            if isinstance(status, dict):
                row = dict(status)
                row.setdefault("identity", identity)
            else:
                row = {"identity": identity, "status": status}
            raw.append(row)
    elif isinstance(value, list):
        raw = [row for row in value if isinstance(row, dict)]
    else:
        raw = []
    total = len(raw)
    return ([_bounded_json(row) for row in raw[:CORPUS_EPOCH_STATE_LIMIT]],
            total, total > CORPUS_EPOCH_STATE_LIMIT)


def _no_epoch_rebuild_state(active_epoch, note="no epoch rebuild has been run"):
    return {"active_epoch": active_epoch, "rebuilt": False, "note": note}


def _read_confirmation_reserve():
    """Project blind reserve capacity without exposing or consuming reserve data."""
    fallback = {
        "status": "unconfigured",
        "epochs": [],
        "counts": {"held": 0, "consumed": 0, "available": 0},
    }
    try:
        if _reserve_epoch_status is None:
            return fallback
        reserve = _reserve_epoch_status()
        if not isinstance(reserve, dict):
            return fallback
        raw_epochs = reserve.get("epochs")
        raw_epochs = raw_epochs if isinstance(raw_epochs, list) else []
        adequate_epochs = reserve.get("adequate_epochs")
        adequate_epochs = adequate_epochs if isinstance(adequate_epochs, list) else []
        adequate_ids = {
            str(epoch.get("epoch_id")) for epoch in adequate_epochs
            if isinstance(epoch, dict) and epoch.get("epoch_id") not in (None, "")
        }
        epochs = []
        for epoch in raw_epochs:
            if not isinstance(epoch, dict):
                continue
            epoch_id = str(epoch.get("epoch_id") or "")
            if not epoch_id:
                continue
            adequate = epoch_id in adequate_ids
            consumed = os.path.isfile(os.path.join(
                ROOT, "confirmation_results", epoch_id + ".json",
            ))
            epochs.append({
                "epoch_id": epoch_id,
                "start": epoch.get("start"),
                "end": epoch.get("end"),
                "min_effective_obs": epoch.get("min_effective_obs"),
                "adequate": adequate,
                "consumed": consumed,
            })
        consumed_count = sum(1 for epoch in epochs if epoch["consumed"])
        available_count = sum(
            1 for epoch in epochs if epoch["adequate"] and not epoch["consumed"]
        )
        return {
            "status": str(reserve.get("status") or "unconfigured"),
            "epochs": epochs,
            "counts": {
                "held": len(epochs),
                "consumed": consumed_count,
                "available": available_count,
            },
        }
    except Exception:  # noqa: BLE001 - reserve capacity must never break the dashboard
        return fallback


def _read_corpus_epoch_state():
    """Read the active epoch's migration summary without allowing it to break the dashboard."""
    try:
        active_epoch = _read_corpus_epoch()
    except Exception:  # noqa: BLE001
        active_epoch = None
    report_path = _epoch_run_file(active_epoch, "migration_report.json")
    if report_path is None or not os.path.isfile(report_path):
        return _no_epoch_rebuild_state(active_epoch)
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception:  # noqa: BLE001
        return _no_epoch_rebuild_state(active_epoch, "epoch migration report unavailable")
    if not isinstance(report, dict):
        return _no_epoch_rebuild_state(active_epoch, "epoch migration report unavailable")

    replay = report.get("replay") if isinstance(report.get("replay"), dict) else {}
    rebuild = report.get("rebuild") if isinstance(report.get("rebuild"), dict) else {}
    eligibility = (report.get("eligibility")
                   if isinstance(report.get("eligibility"), dict) else {})
    verification = (report.get("verification")
                    if isinstance(report.get("verification"), dict) else {})
    fingerprints = {
        key: report.get(key) for key in (
            "engine_sha", "catalog_fingerprint", "capability_snapshot_hash", "inventory_hash",
        )
    }
    if fingerprints["engine_sha"] is None:
        fingerprints["engine_sha"] = report.get("engine_fingerprint")
    identities, identity_total, identity_truncated = _epoch_identity_rows(
        replay.get("per_identity", report.get("per_identity"))
    )

    stage_status = {}
    manifest_path = _epoch_run_file(active_epoch, "manifest.json")
    manifest = None
    if manifest_path is not None and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                candidate = json.load(f)
            manifest = candidate if isinstance(candidate, dict) else None
        except Exception:  # noqa: BLE001
            manifest = None
    report_stages = report.get("stage_status")
    if isinstance(report_stages, dict):
        stage_status.update({str(k): v for k, v in report_stages.items()})
    manifest_stages = manifest.get("stages") if isinstance(manifest, dict) else None
    if isinstance(manifest_stages, dict):
        for stage, stage_doc in manifest_stages.items():
            stage_status[str(stage)] = (stage_doc.get("status")
                                        if isinstance(stage_doc, dict) else stage_doc)

    prior_epoch = report.get("prior_epoch")
    if prior_epoch is None and "prior_epoch" in report:
        prior_epoch = _LEGACY_EPOCH_ID
    target_epoch = report.get("target_epoch") or active_epoch
    projected_coverage = report.get("projected_replay_coverage")
    if not isinstance(projected_coverage, dict) and isinstance(manifest, dict):
        projected_coverage = manifest.get("projected_replay_coverage")
    actual_coverage = report.get("actual_replay_coverage")
    if not isinstance(actual_coverage, dict):
        actual_coverage = replay.get("actual_coverage")
    legacy_epoch = report.get("legacy_epoch_0")
    replay_explanation = report.get("replay_explanation")
    if not isinstance(replay_explanation, str) or not replay_explanation.strip():
        if prior_epoch == _LEGACY_EPOCH_ID:
            replay_explanation = (
                "legacy corpus preserved but not re-scored - lacks cohort/denominator metadata"
            )
        else:
            replay_explanation = None

    snapshot_path = None
    if isinstance(manifest, dict):
        snapshot_path = manifest.get("snapshot_manifest_path")
    if not snapshot_path:
        snapshot_path = os.path.join(
            ROOT, "reset_archive", "corpus-epoch-%s" % str(active_epoch),
            "snapshot_manifest.json",
        )
    snapshot_resolved = os.path.realpath(snapshot_path) if isinstance(snapshot_path, str) else ""
    root_resolved = os.path.realpath(ROOT)
    snapshot_present = False
    try:
        snapshot_present = bool(snapshot_resolved and
                               os.path.commonpath((root_resolved, snapshot_resolved)) == root_resolved and
                               os.path.isfile(snapshot_resolved))
    except (OSError, ValueError):
        snapshot_present = False

    carry_forward = report.get("carry_forward_data_requests")
    recovered = report.get("recovered_claims")
    demoted = report.get("demoted_claims")
    return {
        "active_epoch": active_epoch,
        "target_epoch": target_epoch,
        "created_at": report.get("created_at") or (
            manifest.get("created_at") if isinstance(manifest, dict) else None
        ),
        "rebuilt": True,
        "prior_epoch": prior_epoch,
        "lineage": {
            "prior_epoch": prior_epoch,
            "active_epoch": target_epoch,
            "display": (
                f"{prior_epoch} -> {target_epoch}"
                if prior_epoch not in (None, "") and target_epoch not in (None, "")
                else None
            ),
        },
        "fresh_start_accepted": report.get("fresh_start_accepted"),
        "legacy_epoch_0": _bounded_json(legacy_epoch or {}),
        "replay_explanation": replay_explanation,
        "projected_replay_coverage": _bounded_json(projected_coverage or {}),
        "actual_replay_coverage": _bounded_json(actual_coverage or {}),
        "fingerprints": fingerprints,
        "replay": {
            "coverage": _bounded_json(replay.get("coverage") or {}),
            "projected_coverage": _bounded_json(
                replay.get("projected_coverage") or projected_coverage or {}
            ),
            "actual_coverage": _bounded_json(
                replay.get("actual_coverage") or actual_coverage or {}
            ),
            "counts": _bounded_json(replay.get("counts") or
                                     report.get("replay_manifest_counts") or {}),
            "reconcile": _bounded_json(replay.get("reconcile") or
                                        report.get("replay_reconcile_summary") or {}),
            "per_identity": identities,
            "per_identity_total": identity_total,
            "per_identity_truncated": identity_truncated,
        },
        "eligibility": {
            "eligible_total": eligibility.get("eligible_total"),
            "excluded_total": eligibility.get("excluded_total"),
            "excluded_by_reason": _bounded_json(eligibility.get("excluded_by_reason") or {}),
        },
        "dependence_vectors": _bounded_json(
            report.get("dependence_vectors") or rebuild.get("dependence_vectors")
        ),
        "wq_dependence": _bounded_json(
            report.get("wq_dependence") or rebuild.get("wq_dependence")
        ),
        "old_vs_new_counts": _bounded_json(report.get("old_vs_new_counts") or {}),
        "carry_forward_count": (len(carry_forward) if isinstance(carry_forward, list)
                                 else carry_forward if isinstance(carry_forward, int) else 0),
        "recovered_count": (len(recovered) if isinstance(recovered, list)
                             else recovered if isinstance(recovered, int) else 0),
        "demoted_count": (len(demoted) if isinstance(demoted, list)
                           else demoted if isinstance(demoted, int) else 0),
        "verification": {
            "reconciled": verification.get("reconciled"),
            "checks": _bounded_json(verification.get("checks") or {}),
        },
        "stage_status": _bounded_json(stage_status),
        "snapshot": {"status": stage_status.get("activate"), "present": snapshot_present},
    }


def _stats_for_active_epoch(base_stats, active_summary):
    """Overlay latest-live active-epoch tallies onto the live-run stats shape."""
    stats = dict(base_stats) if isinstance(base_stats, dict) else _zeroed_live_stats()
    verdicts = active_summary.get("verdicts") if isinstance(active_summary, dict) else {}
    verdicts = verdicts if isinstance(verdicts, dict) else {}
    stats.update({
        "sources": int(active_summary.get("live_sources", 0) or 0),
        "claims": int(active_summary.get("live_decisions", 0) or 0),
        "kills": int(verdicts.get("kill", 0) or 0),
        "watch": int(verdicts.get("watch", 0) or 0),
        "supported": int(verdicts.get("research-supported", 0) or 0),
        "underpowered": int(verdicts.get("underpowered", 0) or 0),
        "pending_module": int(verdicts.get("pending_module", 0) or 0),
        "needs_data": int(verdicts.get("needs_data", 0) or 0),
        "needs_implementer": int(verdicts.get("needs_implementer", 0) or 0),
        "needs_review": int(verdicts.get("needs_review", 0) or 0),
        "cannot_replicate": int(verdicts.get("cannot_replicate", 0) or 0),
        "insufficient_data": int(verdicts.get("insufficient_data", 0) or 0),
        "engine_errors": int(verdicts.get("engine_error", 0) or 0),
    })
    provenance = active_summary.get("provenance_states") if isinstance(active_summary, dict) else {}
    if isinstance(provenance, dict) and provenance.get("duplicate"):
        stats["duplicates"] = int(provenance.get("duplicate") or 0)
    return stats


def build_live():
    """Assemble window.__LIVE__. Each source is guarded independently so one
    broken source never blanks the page or turns sample data into live evidence."""
    live = {}

    try:
        live["vocab"] = _read_dashboard_vocabulary()
    except Exception as e:  # noqa: BLE001
        print("[penrose] vocabulary.json unavailable:", e)

    try:
        live.update(_read_live_json())
    except Exception as e:  # noqa: BLE001
        _log_live_idle_once("live.json reader failed (%s)" % type(e).__name__)
        live.update(_idle_live_state())

    try:
        review_queue = []
        for raw_row in _read_review_queue():
            row = dict(raw_row)
            claim_id = str(row.get("claim_id") or "")
            spec_path = _repo_relative_display_path(row.get("spec_path"))
            if spec_path:
                row["spec_path"] = spec_path
            metrics = row.get("metrics")
            if isinstance(metrics, dict) and metrics.get("spec_path"):
                metrics = dict(metrics)
                metrics["spec_path"] = _repo_relative_display_path(metrics["spec_path"])
                row["metrics"] = metrics
            if not spec_path and claim_id:
                candidate = os.path.join(ROOT, "modules", "_specs", claim_id + ".yaml")
                if os.path.isfile(candidate):
                    spec_path = os.path.relpath(candidate, ROOT).replace(os.sep, "/")
                    row["spec_path"] = spec_path
            if spec_path:
                row["spec_href"] = "/module-spec/" + quote(os.path.basename(str(spec_path)))
            review_queue.append(row)
        live["review_queue"] = review_queue
    except Exception as e:  # noqa: BLE001
        print("[penrose] review_queue.jsonl unavailable:", e)

    try:
        live["recent_runs"] = _read_recent_runs()
    except Exception as e:  # noqa: BLE001
        print("[penrose] runs.jsonl unavailable:", e)

    try:
        live["analysis_reports"] = _read_analysis_reports()
    except Exception as e:  # noqa: BLE001
        print("[penrose] analysis_index.jsonl unavailable:", e)

    for key, reader, label in (
        ("decision_archive", _read_decision_archive, "decisions.jsonl"),
        ("corpus_status", _read_corpus_status, "corpus.json"),
        ("generation", _read_generation_status, "generation summaries"),
        ("active_review_count", _read_active_review_count, "active review count"),
        ("active_data_requests", _read_active_data_requests, "active data requests"),
        ("inbox_pending", _read_inbox_pending, "inbox"),
        ("corpus_epoch", _read_corpus_epoch, "corpus epoch"),
        ("corpus_epoch_state", _read_corpus_epoch_state, "corpus epoch state"),
        ("reserve", _read_confirmation_reserve, "confirmation reserve"),
    ):
        try:
            live[key] = reader()
        except Exception as e:  # noqa: BLE001
            print("[penrose] %s unavailable:" % label, e)

    # Epoch truth belongs to the canonical latest-live ledger projection, not to the
    # most recently written run payload.  Publish the split once and make the headline
    # stats an active-epoch view; the archive still carries all physical versions.
    try:
        archive = live.get("decision_archive") if isinstance(live.get("decision_archive"), dict) else {}
        archive_summary = archive.get("summary") if isinstance(archive.get("summary"), dict) else {}
        epoch_summaries = archive_summary.get("epoch_summaries")
        if not isinstance(epoch_summaries, dict):
            epoch_summaries = _read_epoch_summaries(_read_corpus_epoch())
        active_summary = epoch_summaries.get("active")
        if not isinstance(active_summary, dict):
            active_summary = {"verdicts": {}, "kills": 0, "kill_count": 0,
                              "live_decisions": 0, "live_sources": 0}
        live["decision_summaries"] = epoch_summaries
        live["active_decision_summary"] = active_summary
        live["stats"] = _stats_for_active_epoch(live.get("stats"), active_summary)
    except Exception as e:  # noqa: BLE001
        print("[penrose] epoch decision summaries unavailable:", e)
        live["decision_summaries"] = _read_epoch_summaries(_read_corpus_epoch())
        live["active_decision_summary"] = live["decision_summaries"].get("active", {})
        live["stats"] = _stats_for_active_epoch(
            live.get("stats"), live["active_decision_summary"]
        )

    try:
        if not live.get("source_title"):
            live["source_title"] = "No source loaded"
        md = _read_report_md(live.get("source_id"))
        if md is not None:
            live["report_md"] = md
        elif live.get("source_id"):
            live["report_md"] = "Report markdown unavailable for current source."
    except Exception as e:  # noqa: BLE001
        print("[penrose] report markdown unavailable:", e)
        if not live.get("source_title"):
            live["source_title"] = "No source loaded"
        if live.get("source_id"):
            live["report_md"] = "Report markdown unavailable for current source."

    for key, path, label in (
        ("replay_progress", REPLAY_PROGRESS_JSON, "replay progress"),
        ("capture_freshness", CAPTURE_FRESHNESS_JSON, "capture freshness"),
    ):
        try:
            live[key] = _read_optional_json(path)
        except Exception as e:  # noqa: BLE001
            print("[penrose] %s unavailable:" % label, e)
            live[key] = None

    # live per-stage progress (separate file, written frequently DURING a run)
    try:
        pjson = os.path.join(HERE, "progress.json")
        live["progress"] = _read_progress(pjson)
    except Exception as e:  # noqa: BLE001
        print("[penrose] progress.json unavailable:", e)

    # brain connection-discovery (advisory; written by scripts/brain_connections.py)
    try:
        cjson = os.path.join(HERE, "connections.json")
        if os.path.exists(cjson):
            with open(cjson, "r", encoding="utf-8") as f:
                connections = json.load(f)
            if isinstance(connections, dict):
                connections = _dashboard_connections_view(connections)
                connections.setdefault("source_file", "dashboard/connections.json")
                connections.setdefault("corpus_epoch_id", None)
            live["connections"] = connections
    except Exception as e:  # noqa: BLE001
        print("[penrose] connections.json unavailable:", e)

    # self-calibration controls (refreshed from the calib-* battery; see scripts/calibration_*.py)
    try:
        kjson = os.path.join(HERE, "calibration.json")
        if os.path.exists(kjson):
            with open(kjson, "r", encoding="utf-8") as f:
                live["calibration"] = json.load(f)
    except Exception as e:  # noqa: BLE001
        print("[penrose] calibration.json unavailable:", e)

    # server freshness: surface whether this long-running process is behind the repo HEAD
    try:
        now_sha = _git_head_sha()
        stale = now_sha != _START_SHA
        meta = {
            "pid": _START_PID,
            "engine_sha_at_start": _START_SHA,
            "started_at": _STARTED_AT,
            "engine_sha_now": now_sha,
            "stale_code": bool(stale),
            # Keep local filesystem details out of the served page. Repo-relative
            # commands remain runnable from the repository root.
            "repo_root": ".",
        }
        if stale:
            meta["stale_warning"] = (
                "Server is running code from %s; repo HEAD is now %s. "
                "Restart the dashboard to load new Python." % (_START_SHA, now_sha)
            )
        live["server_meta"] = meta
    except Exception as e:  # noqa: BLE001
        print("[penrose] server_meta unavailable:", e)
        live["server_meta"] = {
            "pid": _START_PID,
            "engine_sha_at_start": _START_SHA,
            "started_at": _STARTED_AT,
            "engine_sha_now": "unknown",
            "stale_code": False,
        }

    # Typed operator settings are authoritative even if live.json contains a
    # same-named field from an older producer.
    try:
        live["features"] = _read_dashboard_features()
    except Exception as e:  # noqa: BLE001 - server execution must never fail open
        print("[penrose] dashboard feature settings unavailable:", e)
        live["features"] = {"dashboard_pennie_chat": False}

    return live


def build_html():
    """Read index.html and inject the live blob just before the boot <script>."""
    with open(INDEX, "r", encoding="utf-8") as f:
        raw = f.read()

    live = build_live()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    inject = ("<script>window.__LIVE__ = "
              + _json_for_script(live)
              + "; window.__LIVE_STAMP__ = " + _json_for_script(stamp) + ";</script>\n")

    # Inject before the first inline boot script. The placeholder data + per-key
    # overlay live in that same script, and it reads window.__LIVE__ at parse
    # time, so __LIVE__ must be defined first.
    marker = "<script>\n/* ============================ placeholder data"
    if marker in raw:
        html = raw.replace(marker, inject + marker, 1)
    else:
        html = raw.replace("</head>", inject + "</head>", 1)
    return html.encode("utf-8")


def refresh_loop():
    global _cache_html
    while True:
        try:
            html = build_html()
            with _cache_lock:
                _cache_html = html
        except Exception as e:  # noqa: BLE001
            print("[penrose] refresh failed (keeping last good):", e)
        time.sleep(REFRESH_SECS)


# ---------------------------------------------------------------- http handler
class Handler(BaseHTTPRequestHandler):
    def _origin_decision(self):
        """Evaluate the one shared origin/Host policy for this request."""
        bound = self.server.server_address
        bound_host = bound[0] if bound else None
        bound_port = bound[1] if bound and len(bound) > 1 else None
        decision = origin_policy.classify_request(
            self.headers.get("Origin"),
            self.headers.get("Host"),
            bound_host,
            bound_port,
            self.headers.get("Sec-Fetch-Site"),
        )
        self._request_origin_decision = decision
        return decision

    def _authorize_origin(self):
        """Reject before any dashboard reader, token lookup, or write auth."""
        decision = self._origin_decision()
        if not decision.allowed:
            self.send_error(403, "origin not allowed")
            return None
        return decision

    def _send_allowed_cors(self):
        """Send CORS only for a validated loopback alias that needs it."""
        decision = getattr(self, "_request_origin_decision", None)
        cors_origin = getattr(decision, "cors_origin", None)
        if cors_origin:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Vary", "Origin")

    def _serve(self, body, ctype="text/html; charset=utf-8", status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_allowed_cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _serve_json_error(self, label, exc, status=500):
        body = json.dumps(_safe_error_payload(label, exc)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_allowed_cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _serve_docs_error(self, message, status):
        body = json.dumps({"ok": False, "error": message}).encode("utf-8")
        self._serve(body, "application/json; charset=utf-8", status=status)

    def do_GET(self):
        if self._authorize_origin() is None:
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            with _cache_lock:
                body = _cache_html
            if not body:  # cold start before first cache build
                try:
                    body = build_html()
                except Exception as e:  # noqa: BLE001
                    self._serve_json_error("dashboard", e)
                    return
            self._serve(body)
        elif path == "/live.json":
            # convenience: expose the assembled live blob (read-only)
            try:
                body = json.dumps(_finite_json(build_live()), default=float, indent=2).encode("utf-8")
            except Exception as e:  # noqa: BLE001
                self._serve_json_error("live.json", e)
                return
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/sources.json":
            try:
                body = json.dumps(
                    _finite_json(_views.sources_view()), default=float
                ).encode("utf-8")
            except Exception as e:  # noqa: BLE001
                self._serve_json_error("sources.json", e)
                return
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/progress.json":
            # Tiny, cheap live-stage read for the activity box's fast (2s) poll. Reads only
            # the small progress file the running pipeline writes - NOT the full build_live()
            # assembly - so a snappy cadence stays near-free. Fail-open to idle.
            try:
                pjson = os.path.join(HERE, "progress.json")
                prog = _read_progress(pjson)
                body = json.dumps(_finite_json(prog), default=float).encode("utf-8")
            except Exception:  # noqa: BLE001 - never let the fast poll error
                body = b'{"running": false}'
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/docs/nav":
            try:
                body = json.dumps(_read_docs_navigation(), ensure_ascii=False).encode("utf-8")
            except (Exception, SystemExit) as e:  # noqa: BLE001 - optional reader fails soft
                self._serve_json_error("offline documentation", e, status=503)
                return
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/docs/index":
            try:
                payload = _read_docs_search_index()
            except (Exception, SystemExit):  # noqa: BLE001 - search is optional and fails open
                payload = {"version": 1, "entries": [], "stale": True}
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/docs/page":
            try:
                query = parse_qs(parsed.query, keep_blank_values=True)
                requested = (query.get("path") or [""])[0]
                page = _render_docs_page(requested)
                if page is None:
                    self._serve_docs_error("documentation page not found", 404)
                    return
                body = json.dumps(page, ensure_ascii=False).encode("utf-8")
            # SystemExit (BaseException) too: build_site.read_source/require_markdown raise it on a
            # non-FileNotFound OSError or a missing dep - must fail soft, not kill the worker thread.
            except (Exception, SystemExit) as e:  # noqa: BLE001 - renderer dependency/source fails soft
                self._serve_json_error("offline documentation", e, status=503)
                return
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/api/archive":
            try:
                q = parse_qs(parsed.query)

                def _param_int(name, default):
                    try:
                        return int((q.get(name) or [default])[0])
                    except (TypeError, ValueError):
                        return default

                limit = _param_int("limit", 2000)
                offset = _param_int("offset", 0)
                limit = 2000 if limit <= 0 else min(limit, 5000)
                offset = max(0, offset)
                body = json.dumps(
                    _read_decision_archive(limit=limit, offset=offset),
                    default=float,
                    indent=2,
                ).encode("utf-8")
            except Exception as e:  # noqa: BLE001
                self._serve_json_error("decision archive", e)
                return
            self._serve(body, "application/json; charset=utf-8")
        elif path == "/api/settings":
            try:
                body = json.dumps(
                    _read_settings_view(), sort_keys=True, indent=2,
                ).encode("utf-8")
            except Exception as e:  # noqa: BLE001 - optional read-only projection fails soft
                self._serve_json_error("settings", e, status=503)
                return
            self._serve(body, "application/json; charset=utf-8")
        elif path.startswith("/module-spec/"):
            # Read-only ModuleSpec retrieval, restricted to one YAML basename.
            name = os.path.basename(unquote(path[len("/module-spec/"):]))
            fp = os.path.realpath(os.path.join(ROOT, "modules", "_specs", name))
            spec_root = os.path.realpath(os.path.join(ROOT, "modules", "_specs"))
            if (
                name.endswith((".yaml", ".yml"))
                and os.path.dirname(fp) == spec_root
                and os.path.isfile(fp)
            ):
                try:
                    with open(fp, "rb") as stream:
                        data = stream.read()
                except OSError:
                    self.send_error(404, "module spec not found")
                else:
                    self._serve(data, "text/yaml; charset=utf-8")
            else:
                self.send_error(404, "module spec not found")
        elif path.startswith("/inbox-file/"):
            # Read-only preview of one inbox file so the operator can see WHAT a
            # cryptically-named paper is before adjudicating it. Basename only +
            # realpath containment == no traversal; user text/HTML is served as
            # text/plain so it renders inert, never as active markup.
            name = os.path.basename(unquote(path[len("/inbox-file/"):]))
            fp = _inbox_file_path(name)
            ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
            if fp is None:
                self.send_error(404, "inbox file not found")
            elif ext == ".pdf":
                try:
                    with open(fp, "rb") as stream:
                        data = stream.read(INBOX_PREVIEW_MAX_BYTES + 1)
                except OSError:
                    self.send_error(404, "inbox file not found")
                    return
                if len(data) > INBOX_PREVIEW_MAX_BYTES:
                    self.send_error(413, "inbox file exceeds preview size limit")
                else:
                    self._serve(data, "application/pdf")
            elif ext in (".md", ".txt", ".tex", ".html", ".htm", ".csv", ".json", ".yaml", ".yml", ""):
                try:
                    with open(fp, "rb") as stream:
                        data = stream.read(INBOX_PREVIEW_MAX_BYTES)  # cap the preview payload
                except OSError:
                    self.send_error(404, "inbox file not found")
                    return
                self._serve(data, "text/plain; charset=utf-8")
            else:
                self.send_error(415, "unsupported inbox file type")
        elif path.startswith("/charts/"):
            # serve a backtest chart (read-only, sandboxed to reports/charts)
            name = os.path.basename(path[len("/charts/"):])
            fp = os.path.join(ROOT, "reports", "charts", name)
            if name.endswith((".png", ".svg")) and os.path.exists(fp):
                try:
                    with open(fp, "rb") as f:
                        data = f.read()
                except OSError:
                    self.send_error(404, "chart not found")
                else:
                    content_type = ("image/svg+xml; charset=utf-8"
                                    if name.endswith(".svg") else "image/png")
                    self._serve(data, content_type)
            else:
                self.send_error(404, "chart not found")
        elif path.startswith("/assets/"):
            # serve a static dashboard asset (read-only, sandboxed to dashboard/assets)
            name = os.path.basename(path[len("/assets/"):])
            fp = os.path.join(HERE, "assets", name)
            ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            ctype = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                     "webp": "image/webp", "svg": "image/svg+xml"}.get(ext)
            if ctype and os.path.exists(fp):
                try:
                    with open(fp, "rb") as f:
                        data = f.read()
                except OSError:
                    self.send_error(404, "asset not found")
                else:
                    self._serve(data, ctype)
            else:
                self.send_error(404, "asset not found")
        elif path.startswith("/archive/"):
            # Read-only source retrieval.  Only the immutable original file is
            # exposed; path traversal and arbitrary archive reads are refused.
            relative = unquote(path[len("/archive/"):]).replace("\\", "/")
            parts = [part for part in relative.split("/") if part]
            if len(parts) != 3 or not (
                parts[2] == "submission.json" or parts[2].startswith("original.")
            ):
                self.send_error(404, "source archive file not found")
                return
            archive_root = os.path.realpath(os.path.join(ROOT, "archives", "sources"))
            candidate = os.path.realpath(os.path.join(archive_root, *parts))
            try:
                inside = os.path.commonpath((archive_root, candidate)) == archive_root
            except ValueError:
                inside = False
            if not inside or not os.path.isfile(candidate):
                self.send_error(404, "source archive file not found")
                return
            content_type = {
                ".pdf": "application/pdf",
                ".md": "text/markdown; charset=utf-8",
                ".txt": "text/plain; charset=utf-8",
                ".json": "application/json; charset=utf-8",
            }.get(os.path.splitext(candidate)[1].lower(), "application/octet-stream")
            try:
                with open(candidate, "rb") as stream:
                    self._serve(stream.read(), content_type)
            except OSError:
                self.send_error(404, "source archive file not found")
        elif path.startswith("/report/"):
            # serve a run's report markdown (read-only, sandboxed to reports/)
            name = os.path.basename(path[len("/report/"):])
            fp = os.path.join(ROOT, "reports", name if name.endswith(".md") else name + ".md")
            if name and os.path.exists(fp):
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        data = f.read().encode("utf-8")
                except (OSError, UnicodeDecodeError):
                    self.send_error(404, "report not found")
                else:
                    self._serve(data, "text/markdown; charset=utf-8")
            else:
                self.send_error(404, "report not found")
        elif path == "/healthz":
            self._serve(b"ok", "text/plain")
        elif path == "/dash-token" and write_api is not None:
            # client requests the per-launch token (same-origin only via Origin check)
            body = json.dumps({"token": write_api._ensure_token()}).encode()
            self._serve(body, "application/json; charset=utf-8")
        else:
            self.send_error(404, "not found")

    do_HEAD = do_GET

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if self._authorize_origin() is None:
            return
        if path == "/api/settings":
            self.send_error(405, "settings are read-only; use penrose configure")
            return
        if write_api is None:
            self.send_error(503, "write_api unavailable (F15 disabled)")
            return
        # token check (skip for /dash-token itself)
        if path != "/dash-token":
            token = self.headers.get("X-Penrose-Token", "")
            if not (token and token == write_api._ensure_token()):
                self.send_error(401, "missing or invalid X-Penrose-Token")
                return
        # The persisted operator flag is authoritative at request time.  Keep
        # this after the origin/token boundary, but before body parsing or any
        # Pennie/LLM work in write_api.
        if path in _PENNIE_CHAT_PATHS:
            try:
                pennie_enabled = bool(
                    _read_dashboard_features().get("dashboard_pennie_chat", False)
                )
            except Exception as e:  # noqa: BLE001 - a safety flag must fail closed
                print("[penrose] Pennie server-side setting unavailable:", e)
                pennie_enabled = False
            if not pennie_enabled:
                body = json.dumps({
                    "ok": False,
                    "error": _PENNIE_DISABLED_MESSAGE,
                }).encode("utf-8")
                self._serve(
                    body,
                    "application/json; charset=utf-8",
                    status=403,
                )
                return
        # dispatch to write_api (it responds via self._serve, which carries CORS)
        handled = write_api.handle_post(self, path)
        if not handled:
            self.send_error(404, "not found")

    def do_OPTIONS(self):
        if self._authorize_origin() is None:
            return
        # Status line first, then headers.  ACAO is emitted only for an allowed
        # loopback alias; a normal same-origin preflight needs no ACAO.
        self.send_response(204)
        self._send_allowed_cors()
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Penrose-Token")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()

    def log_message(self, fmt, *args):
        pass  # quiet


def main():
    global _cache_html
    # warm the cache once at boot so the first request is instant
    try:
        _cache_html = build_html()
    except Exception as e:  # noqa: BLE001
        print("[penrose] initial build failed:", e)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        print("[penrose] dashboard port %d is already in use." % PORT)
        print("[penrose] Stop the existing listener, or choose another port:")
        print("          PENROSE_PORT=%d make dash" % (PORT + 1))
        return 2

    server_port = int(server.server_port)
    _write_dashboard_identity(server_port)

    t = threading.Thread(target=refresh_loop, daemon=True)
    t.start()
    url = "http://127.0.0.1:%d/" % server_port
    print("=" * 60)
    print("  penrose v1 dashboard - READ-ONLY research engine + F15 inbox writes")
    print("  serving:  " + url)
    print("  sources:  live/progress · decisions · corpus · generation · reports")
    print("  refresh:  every %ds · writes go to inbox/ only (never brain/state)" % REFRESH_SECS)
    print("=" * 60)

    shutdown_requested = threading.Event()

    def _request_shutdown(signum, _frame):
        if shutdown_requested.is_set():
            return
        shutdown_requested.set()
        print("\n[penrose] shutting down")
        # serve_forever() must be asked to stop from another thread.
        threading.Thread(target=server.shutdown, daemon=True).start()

    for shutdown_signal in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(shutdown_signal, _request_shutdown)
        except (ValueError, OSError):
            pass

    try:
        server.serve_forever()
    finally:
        _remove_dashboard_identity(server_port)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
