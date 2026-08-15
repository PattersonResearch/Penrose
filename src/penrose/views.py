"""Read-only data accessors shared by the CLI and the read-only MCP server.

These RETURN structured data (lists/dicts) and never print, mutate, run, or approve
anything. The CLI read commands (`penrose verdicts/data-requests/status`) and the
MCP tools both call these, so there is ONE read path and no drift. Fail-open: a
missing/corrupt file yields `[]`/a minimal dict, never a raise.
"""
from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter, defaultdict

from . import storage
from .runtime import RuntimeContext
from .audit import verify_events
from .corpus_epoch_meta import LEGACY_EPOCH_ID, active_corpus_epoch_id
from .decisions_io import latest_live_decisions


def _read_jsonl(path: Path) -> list:
    if not Path(path).exists():
        return []
    out: list[dict] = []
    try:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    pass
                else:
                    out.append(value)
    except OSError:
        return []
    return out


def _read_derived_jsonl(path: Path) -> list:
    """Read a derived projection through storage's fail-open policy."""
    try:
        rows, _reports = storage.read_jsonl(path, policy=storage.DERIVED_FAIL_OPEN)
    except Exception:  # noqa: BLE001 - read-only dashboard surfaces fail open
        return []
    return rows


def _read_jsonl_with_raw(path: Path) -> list[tuple[dict, str, int]]:
    """Fail-open JSONL reader that preserves the physical line for identity fallback."""
    if not Path(path).exists():
        return []
    rows: list[tuple[dict, str, int]] = []
    try:
        for line_no, raw in enumerate(Path(path).read_text().splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append((value, line, line_no))
    except OSError:
        return []
    return rows


def review_identity(row: dict, raw_line: str | None = None) -> str:
    """Stable review-queue identity.

    Preference order is proposal_id, decision_id, then a hardened claim-only fallback.
    This is shared by read-only views and the P9 mutator.
    """
    ident = row.get("proposal_id") or row.get("decision_id")
    if ident not in ("", None):
        return str(ident)
    claim_id = row.get("claim_id")
    if claim_id not in ("", None):
        raw = raw_line or json.dumps(row, sort_keys=True, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{claim_id}:{row.get('type', 'unknown')}:{digest}"
    return str(raw_line or json.dumps(row, sort_keys=True, default=str))


def active_review_queue(*, context: RuntimeContext | None = None) -> list[dict]:
    """Latest pending review item per stable identity, preserving append-only history.

    `review_queue.jsonl` can contain repeated physical rows for the same proposal/decision.
    This reader keeps the latest physical row per identity and returns it only when that
    latest state is still pending. Missing/corrupt input fails open to `[]`.
    """
    latest: dict[str, tuple[int, dict]] = {}
    for row, raw, line_no in _read_jsonl_with_raw(_paths(context).review_queue):
        ident = review_identity(row, raw)
        latest[ident] = (line_no, row)
    active: list[tuple[int, dict]] = []
    for ident, (line_no, row) in latest.items():
        if row.get("status", "pending") == "pending":
            item = dict(row)
            item["identity"] = ident
            active.append((line_no, item))
    return [row for _line_no, row in sorted(active, key=lambda item: item[0])]


def active_review_count(*, context: RuntimeContext | None = None) -> int:
    return len(active_review_queue(context=context))


_MAX_VERDICTS = 1000
_ROUTING_VERDICTS = frozenset({
    "needs_data", "needs_review", "needs_kind_review", "needs_implementer",
    "proxy_provisional",
    "pending_module", "engine_error",
    "cannot_replicate",
    "rejected_unfalsifiable", "rejected_infeasible",
    "reproduces_as_stated", "portfolio_underdetermined_as_stated",
})
_PROVENANCE_STATES = frozenset({"duplicate"})
_LEDGER_VERDICTS = frozenset({
    "kill", "underpowered", "watch", "research-supported",
})

_EPOCH_DEFAULT = object()


def _paths(context: RuntimeContext | None = None):
    return (context or RuntimeContext.from_config()).paths


def _decision_epoch_bucket(row: dict, active_epoch: str | None) -> str:
    """Return the reporting bucket for one latest-live decision.

    Missing/blank epoch metadata is deliberately the preserved pre-reset bucket.  A missing
    active epoch is not treated as an active bucket: without an active epoch there is no
    truthful current-epoch tally to report.
    """
    epoch = row.get("corpus_epoch_id")
    if epoch in (None, "", LEGACY_EPOCH_ID):
        return LEGACY_EPOCH_ID
    if active_epoch not in (None, "") and epoch == active_epoch:
        return "active"
    return "other"


def _decision_epoch_summary(rows: list[dict]) -> dict:
    provenance = [row for row in rows if row.get("verdict") in _PROVENANCE_STATES]
    adjudications = [row for row in rows if row.get("verdict") not in _PROVENANCE_STATES]
    verdicts = Counter(str(row.get("verdict") or "unknown") for row in adjudications)
    sources = {
        str(row.get("source_id")) for row in adjudications if row.get("source_id")
    }
    kills = int(verdicts.get("kill", 0))
    summary = {
        "verdicts": dict(sorted(verdicts.items())),
        "kills": kills,
        "kill_count": kills,
        "live_decisions": len(adjudications),
        "live_sources": len(sources),
    }
    if provenance:
        summary["provenance_states"] = dict(sorted(Counter(
            str(row.get("verdict")) for row in provenance
        ).items()))
    return summary


def decision_epoch_summaries(
    decision_path: Path | str | None = None,
    *,
    active_epoch: str | None | object = _EPOCH_DEFAULT,
    context: RuntimeContext | None = None,
) -> dict:
    """Partition ``latest_live_decisions`` into active, Legacy Epoch 0, and all.

    This is a read-only reporting helper.  ``all`` means all latest-live identities (not
    superseded physical history); the archive remains responsible for exposing the physical
    versions.  Corrupt or missing input fails open to zeroed summaries.
    """
    if active_epoch is _EPOCH_DEFAULT:
        active_epoch = active_corpus_epoch_id(context=context)
    rows: list[dict]
    try:
        rows = [row for row in latest_live_decisions(decision_path) if isinstance(row, dict)]
    except Exception:  # noqa: BLE001 - dashboard/CLI reporting must never raise
        rows = []

    buckets = {"active": [], "legacy": [], "all": []}
    for row in rows:
        buckets["all"].append(row)
        bucket = _decision_epoch_bucket(row, active_epoch if isinstance(active_epoch, str) else None)
        if bucket == "active":
            buckets["active"].append(row)
        elif bucket == LEGACY_EPOCH_ID:
            buckets["legacy"].append(row)
    return {
        "active": _decision_epoch_summary(buckets["active"]),
        "legacy": _decision_epoch_summary(buckets["legacy"]),
        "all": _decision_epoch_summary(buckets["all"]),
        "active_corpus_epoch_id": active_epoch if isinstance(active_epoch, str) else None,
    }


def verdicts(limit: int = 20, *, context: RuntimeContext | None = None) -> list[dict]:
    """Recent backtested verdicts plus latest-live ledger-only outcomes, read-only.

    `limit` is clamped to [1, 1000]; a non-positive limit falls back to the default 20
    (an agent cannot request an unbounded result). Backtested rows come from the analysis
    index; routing and terminal ledger-only rows come from the latest state in the decisions
    ledger. A claim that already has an analysis-index row stays on the backtested surface.
    """
    try:
        n = int(limit)
    except (TypeError, ValueError):
        n = 20
    n = 20 if n <= 0 else min(n, _MAX_VERDICTS)
    paths = _paths(context)
    backtested = [r for r in _read_derived_jsonl(paths.analysis_index)
                  if isinstance(r, dict)][-n:]
    rows = []
    for r in backtested:
        metrics = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
        rows.append({
            "claim_id": r.get("claim_id"),
            "verdict": r.get("verdict"),
            "execution_evidence": r.get("execution_evidence", "modeled"),
            "kill_reason": r.get("kill_reason"),
            "statement": r.get("statement"),
            "synthetic": bool(r.get("synthetic")),
            "dsr": r.get("dsr", metrics.get("dsr")),
            "psr": r.get("psr", metrics.get("psr")),
            "resolution": r.get("resolution", metrics.get("resolution")),
            "surface": "backtested",
        })
    backtested_claim_ids = {
        str(r.get("claim_id")) for r in backtested if r.get("claim_id") not in (None, "")
    }
    live_by_claim: dict[str, dict] = {}
    live_without_claim: list[dict] = []
    try:
        live = latest_live_decisions(paths.decisions_log)
        for r in live:
            verdict = r.get("verdict")
            if verdict not in (_ROUTING_VERDICTS | _LEDGER_VERDICTS | _PROVENANCE_STATES):
                continue
            claim_id = r.get("claim_id")
            if claim_id not in (None, ""):
                claim_key = str(claim_id)
                if claim_key in backtested_claim_ids:
                    continue
                # A ledger can contain multiple decision identities for a legacy claim; the
                # read-only surface still exposes one latest-live row per claim identity.
                live_by_claim[claim_key] = r
            else:
                live_without_claim.append(r)
    except Exception:  # noqa: BLE001 - operator surface must fail open
        live_by_claim = {}
        live_without_claim = []
    for r in [*live_by_claim.values(), *live_without_claim]:
        metrics = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
        rows.append({
            "claim_id": r.get("claim_id"),
            "verdict": r.get("verdict"),
            "execution_evidence": r.get("execution_evidence", "modeled"),
            "kill_reason": r.get("kill_reason"),
            "statement": r.get("statement") or r.get("claim_statement"),
            "synthetic": bool(r.get("synthetic")),
            "dsr": r.get("dsr", metrics.get("dsr")),
            "psr": r.get("psr", metrics.get("psr")),
            "resolution": r.get("resolution", metrics.get("resolution")),
            "rationale": r.get("rationale"),
            "surface": "routing",
        })
    return rows[-n:]


def active_data_requests(
    data_requests_path: Path | None = None,
    decisions_path: Path | None = None,
    *,
    context: RuntimeContext | None = None,
) -> list[dict]:
    """Active `needs_data` blockers: latest open request per claim still needing data.

    The data-request log remains append-only; this reader closes stale blockers by
    exclusion when the claim's latest-live verdict is no longer `needs_data`.
    """
    paths = _paths(context)
    request_path = Path(data_requests_path) if data_requests_path is not None else paths.data_requests
    decision_path = Path(decisions_path) if decisions_path is not None else paths.decisions_log
    try:
        live_by_claim: dict[str, dict] = {}
        for row in latest_live_decisions(decision_path):
            claim_id = str(row.get("claim_id") or "")
            if claim_id:
                live_by_claim[claim_id] = row
    except Exception:  # noqa: BLE001
        return []

    # Sanitize legacy prose-parsed series tokens ("the", "saw", "unit", ...): a token only
    # survives if it passes the strict series-identifier grammar (exact catalog name or a
    # multi-part identifier), never a bare English word or status marker. A request whose
    # series were all junk stays listed (the claim IS still needs_data) but carries an honest
    # empty list + parse_warning rather than fabricated series names.
    try:
        from .pipeline.run import _valid_missing_series_identifier as _valid_series
    except Exception:  # noqa: BLE001 - reader must never crash on an import edge
        _valid_series = None

    def _clean_missing(values) -> tuple[list[str], bool]:
        raw = [str(s) for s in (values or []) if str(s).strip()]
        if _valid_series is None:
            return raw, False
        try:
            kept = [s for s in raw if _valid_series(s)]
        except Exception:  # noqa: BLE001 - fail open to the raw list on a validator edge
            return raw, False
        return kept, bool(raw) and not kept

    latest: dict[str, dict] = {}
    for r in _read_jsonl(request_path):
        if not isinstance(r, dict):
            continue
        claim_id = str(r.get("claim_id") or "")
        if claim_id:
            latest[claim_id] = r
    out: list[dict] = []
    for claim_id, r in latest.items():
        if r.get("status", "open") != "open":
            continue
        if (live_by_claim.get(claim_id) or {}).get("verdict") != "needs_data":
            continue
        cleaned, all_junk = _clean_missing(r.get("missing_series"))
        entry = {
            "claim_id": r.get("claim_id"),
            "missing_series": cleaned,
            "auto_fetch_attempted": r.get("auto_fetch_attempted"),
        }
        if all_junk:
            entry["parse_warning"] = "missing_series unparsed (legacy prose tokens dropped)"
        out.append(entry)
    return out


def data_requests(*, context: RuntimeContext | None = None) -> list[dict]:
    """Alias for the canonical active data-request reader."""
    return active_data_requests(context=context)


def proposals(*, context: RuntimeContext | None = None) -> list[dict]:
    """Propose-only principle proposals (status: proposed), read-only.

    Promotion to the approved brain stays human (P9); this only reads the propose store.
    Fail-open to `[]`."""
    try:
        from .proposals import read_proposals
        return list(read_proposals(_paths(context).principles_proposed) or [])
    except Exception:  # noqa: BLE001
        return []


def principles(limit: int = 50, *, context: RuntimeContext | None = None) -> list[dict]:
    """Distilled principle candidates and contrastive observations, read-only.

    This is the agent-discussable corpus-learning surface. It returns proposed recurrence
    principles followed by human-facing observations; it never writes the approved brain.
    `limit` is clamped to [1, 500]; fail-open to `[]`."""
    try:
        from .learning import distill_contrastive_observations, distill_principles
        paths = _paths(context)
        rows = list(distill_principles(
            decisions_path=paths.decisions_log,
            analysis_path=paths.analysis_index,
        ) or []) + list(distill_contrastive_observations(
            decisions_path=paths.decisions_log,
            analysis_path=paths.analysis_index,
        ) or [])
    except Exception:  # noqa: BLE001
        return []
    try:
        n = int(limit)
    except (TypeError, ValueError):
        n = 50
    n = 50 if n <= 0 else min(n, 500)
    return rows[:n]


def status(*, context: RuntimeContext | None = None) -> dict:
    """Pipeline status from the dashboard live.json, read-only."""
    paths = _paths(context)
    live = Path(paths.live_json)
    if not live.exists():
        review_count = active_review_count(context=context)
        data_count = len(active_data_requests(context=context))
        return {
            "pipeline_status": "action_required" if (review_count or data_count) else "idle",
            "note": "no dashboard/live.json",
            "active_review_count": review_count,
            "active_data_requests_count": data_count,
        }
    try:
        d = json.loads(live.read_text())
    except (json.JSONDecodeError, OSError):
        return {"pipeline_status": "unknown"}
    review_count = active_review_count(context=context)
    data_count = len(active_data_requests(context=context))
    live_status = d.get("pipeline_status", "unknown")
    if live_status in {"idle", "action_required", "unknown"}:
        live_status = "action_required" if (review_count or data_count) else live_status
    return {
        "pipeline_status": live_status,
        "status_badge": d.get("status_badge", ""),
        "updated_at": d.get("updated_at"),
        "stats": d.get("stats") or {},
        "active_review_count": review_count,
        "active_data_requests_count": data_count,
    }


def triage(top: int = 15, source: str | None = None,
           *, context: RuntimeContext | None = None) -> dict:
    """Read-only failure-cluster analysis of the trace corpus: verdict distribution, per-stage
    drop-off, and top recurring failure signatures. Reads reports/traces.jsonl (decisions fallback).
    READ-ONLY; never writes anything."""
    from pathlib import Path
    from .trace import load_trace_rows, triage_report
    paths = _paths(context)
    rows, loaded_from = load_trace_rows(Path(paths.traces), Path(paths.decisions_log))
    if not rows:
        return {"status": "empty",
                "message": "No traces or decisions found yet (reports/traces.jsonl and decisions.jsonl empty)."}
    report = triage_report(rows, top=int(top), source=source)
    report["input"] = loaded_from
    return report


def _latest_audit_path(context: RuntimeContext | None = None) -> Path | None:
    audit_dir = Path(_paths(context).audit)
    try:
        files = [p for p in audit_dir.glob("*.jsonl") if p.is_file()]
    except OSError:
        return None
    if not files:
        return None
    # deterministic under an mtime tie: break ties by filename so `penrose audit`
    # never picks an arbitrary run when two logs share a wall-clock second.
    return max(files, key=lambda p: (p.stat().st_mtime, p.name))


def audit_summary(run_id=None, *, verify: bool = True,
                  context: RuntimeContext | None = None) -> dict:
    """Read-only summary of a per-run audit log.

    Returns chain verification status, reproduction envelope, stage timings,
    gate outcome counts, and a simple stage drop-off count. Missing/corrupt
    files fail gracefully into a structured empty/error object.
    """
    if run_id is None:
        path = _latest_audit_path(context)
        if path is None:
            return {"status": "empty", "message": "No audit logs found yet."}
        run_id = path.stem
    else:
        path = Path(_paths(context).audit) / f"{run_id}.jsonl"
    rows = _read_jsonl(path)
    if not rows:
        return {"status": "empty", "run_id": str(run_id), "message": f"No audit events found at {path}."}

    if verify:
        chain_ok, broken_seq = verify_events(rows)
    else:
        chain_ok, broken_seq = None, None

    # A non-dict row (tampered/truncated/foreign line) must never crash the summary — it is
    # already reflected as a broken chain above. Aggregate only over well-formed dict rows.
    malformed = sum(1 for row in rows if not isinstance(row, dict))
    dict_rows = [row for row in rows if isinstance(row, dict)]

    timings = defaultdict(float)
    legacy_timings = defaultdict(float)
    timing_stages = set()
    pending_enters = defaultdict(list)
    unpaired_stages = set()
    paired_stages = set()
    gate_counts = Counter()
    routing_verdicts = Counter()
    explicit_gate_seen = False
    drop_off = Counter()

    def _timestamp(row: dict):
        volatile = row.get("_volatile")
        value = volatile.get("ts") if isinstance(volatile, dict) else None
        if not value:
            return None
        try:
            timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return (timestamp if timestamp.tzinfo is not None
                    else timestamp.replace(tzinfo=timezone.utc))
        except (TypeError, ValueError, OverflowError):
            return None

    for row in dict_rows:
        stage = str(row.get("stage") or "unknown")
        event = str(row.get("event") or "")
        if event in {"enter", "exit"}:
            timing_stages.add(stage)
            timestamp = _timestamp(row)
            if event == "enter":
                if timestamp is None:
                    unpaired_stages.add(stage)
                else:
                    pending_enters[stage].append(timestamp)
            elif timestamp is None or not pending_enters[stage]:
                unpaired_stages.add(stage)
            else:
                started = pending_enters[stage].pop(0)
                elapsed = (timestamp - started).total_seconds() * 1000
                if elapsed < 0:
                    unpaired_stages.add(stage)
                else:
                    timings[stage] += elapsed
                    paired_stages.add(stage)
        if row.get("duration_ms") is not None:
            try:
                legacy_timings[stage] += float(row.get("duration_ms") or 0)
            except (TypeError, ValueError):
                pass
        detail = row.get("detail") if isinstance(row.get("detail"), dict) else {}
        if event in {"gate", "gate_outcome"}:
            explicit_gate_seen = True
            gate_counts[str(detail.get("gate") or stage)] += 1
        if event == "exit":
            payload = detail.get("payload") if isinstance(detail.get("payload"), dict) else {}
            verdict = detail.get("verdict") or payload.get("verdict")
            if verdict and str(verdict) not in {"None", ""}:
                routing_verdicts[str(verdict)] += 1
        if event == "exit":
            drop_off[stage] += 1

    for stage in pending_enters:
        if pending_enters[stage]:
            unpaired_stages.add(stage)
    stage_timings = {}
    for stage in sorted(set(timing_stages) | set(legacy_timings)):
        if stage in legacy_timings:
            # Explicit duration_ms is the real wall-clock measurement for newer runs. It
            # takes precedence over the post-hoc enter/exit timestamp pair, whose timestamps
            # may be nearly identical because audit events are emitted during finalization.
            stage_timings[stage] = legacy_timings[stage]
        elif stage in paired_stages and stage not in unpaired_stages and not pending_enters[stage]:
            stage_timings[stage] = timings[stage]
        else:
            stage_timings[stage] = "n/a"
    if not explicit_gate_seen:
        gate_counts.update({f"verdict:{verdict}": count
                            for verdict, count in routing_verdicts.items()})

    envelope = dict_rows[0].get("detail") if dict_rows and dict_rows[0].get("event") == "reproduction_envelope" else {}
    return {
        "status": "ok",
        "run_id": str(run_id),
        "path": str(path),
        "n_events": len(rows),
        "malformed_rows": malformed,
        "chain_ok": chain_ok,
        "chain_broken_seq": broken_seq,
        "envelope": envelope if isinstance(envelope, dict) else {},
        "stage_timings": stage_timings,
        "gate_outcomes": dict(sorted(gate_counts.items())),
        "drop_off": dict(sorted(drop_off.items())),
    }


def reproduce(receipt_id: str, *, replay: bool = True) -> dict:
    """Reproduce/verify one reconstruction receipt, read-only and graceful."""
    try:
        from .receipt import reproduce_receipt

        return reproduce_receipt(receipt_id, replay=replay)
    except Exception as exc:  # noqa: BLE001
        return {"status": "CANNOT REPRODUCE", "reason": f"{type(exc).__name__}: {exc}"}


def _source_archive_metadata() -> dict[str, dict]:
    """Read frozen source metadata keyed by source_id, deterministically and fail-soft."""
    from . import config

    metadata: dict[str, dict] = {}
    try:
        metadata_paths = sorted(
            Path(config.ARCHIVES).glob("*/*/metadata.json"),
            key=lambda path: str(path),
        )
        for md in metadata_paths:
            try:
                meta = json.loads(md.read_text())
                if not isinstance(meta, dict):
                    continue
                sid = str(meta.get("source_id") or md.parent.name).strip()
                if sid and sid not in metadata:
                    metadata[sid] = meta
            except (OSError, ValueError, TypeError, AttributeError):
                continue
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        return {}
    return metadata


def _source_title_overlay() -> dict[str, dict[str, str]]:
    """Read the presentation-only title sidecar; any malformed content fails soft."""
    from . import config

    try:
        parsed = json.loads(Path(config.SOURCE_TITLE_OVERLAY).read_text())
        if not isinstance(parsed, dict):
            return {}
        overlay: dict[str, dict[str, str]] = {}
        for raw_sid, raw_fields in parsed.items():
            if not isinstance(raw_sid, str) or not isinstance(raw_fields, dict):
                return {}
            sid = raw_sid.strip()
            if not sid:
                return {}
            fields: dict[str, str] = {}
            for key in ("display_title", "display_summary"):
                value = raw_fields.get(key)
                if not isinstance(value, str):
                    return {}
                fields[key] = value.strip()
            overlay[sid] = fields
        return overlay
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        return {}


def _source_display_values(
    *in_metadata_keys: str,
    context: RuntimeContext | None = None,
    overlay_key: str | None = None,
    fallback_to_source: bool = False,
) -> dict[str, str]:
    """Resolve one display-only field from archive metadata plus the runtime sidecar.

    The first archive key remains authoritative. The requested sidecar field is consulted
    next, then any remaining archive keys, so titles resolve as captured display title >
    backfilled overlay > raw archive title > source_id.
    """
    del context  # Archives and the presentation sidecar are process-wide, read-only inputs.
    metadata = _source_archive_metadata()
    overlay = _source_title_overlay()
    source_ids = sorted(set(metadata) | set(overlay))
    values: dict[str, str] = {}

    def _text(value) -> str:
        if value is None or isinstance(value, (dict, list, tuple, set)):
            return ""
        return str(value).strip()

    for sid in source_ids:
        meta = metadata.get(sid, {})
        value = _text(meta.get(in_metadata_keys[0])) if in_metadata_keys else ""
        if not value and overlay_key:
            value = _text(overlay.get(sid, {}).get(overlay_key))
        if not value:
            value = next(
                (_text(meta.get(key)) for key in in_metadata_keys[1:] if _text(meta.get(key))),
                "",
            )
        if not value and fallback_to_source:
            value = sid
        values[sid] = value
    return values


def source_display_titles(*, context: RuntimeContext | None = None) -> dict[str, str]:
    """Return presentation titles keyed by source_id, or {} on total read failure."""
    return _source_display_values(
        "display_title", "title", context=context, overlay_key="display_title",
        fallback_to_source=True,
    )


def sources_view(*, context: RuntimeContext | None = None) -> list[dict]:
    """Read-only: sources grouped with the claims derived from each one.

    Answers "what claims came from this text, and how did they fare" — the claim->source
    lineage. Each claim carries its verbatim ``source_span`` (the P2 anti-hallucination quote it
    was extracted from). The clean ``display_title`` is joined from the per-source archive
    metadata or the presentation-only backfill sidecar; it falls back to raw title/source_id.
    Neither display field participates in scientific identity or routing. Sources are ordered by
    claim count (most-studied first).
    """
    paths = _paths(context)
    # 1) clean display titles from the per-source ingest archives (display-only)
    titles = source_display_titles(context=context)
    summaries = _source_display_values(
        "display_summary", context=context, overlay_key="display_summary",
    )

    # 2) group claims by source_id from the raw decision ledger
    by_source: dict[str, list[dict]] = {}
    seen_claims: set[str] = set()
    for row in _read_jsonl(paths.decisions_log):
        if not isinstance(row, dict):
            continue
        sid = str(row.get("source_id") or "").strip()
        cid = str(row.get("claim_id") or "").strip()
        if not sid or not cid or cid in seen_claims:
            continue
        seen_claims.add(cid)
        claim = {}
        rep = row.get("reproduction")
        if isinstance(rep, dict):
            params = rep.get("parameters")
            if isinstance(params, dict) and isinstance(params.get("claim"), dict):
                claim = params["claim"]
        by_source.setdefault(sid, []).append({
            "claim_id": cid,
            "verdict": row.get("verdict"),
            "kill_reason": row.get("kill_reason"),
            "statement": str(claim.get("statement") or "").strip(),
            "source_span": str(claim.get("source_span") or "").strip(),
            "claimed_value_quote": str(claim.get("claimed_value_quote") or "").strip(),
        })

    out = []
    for sid, claims in by_source.items():
        out.append({
            "source_id": sid,
            "display_title": titles.get(sid) or sid,
            "display_summary": summaries.get(sid, ""),
            "n_claims": len(claims),
            "claims": claims,
        })
    out.sort(key=lambda s: s["n_claims"], reverse=True)
    return out
