"""Canonical latest-live decision reader.

`decisions.jsonl` is append-only: a
later physical row can reuse an earlier row's `decision_id` (falling back to `claim_id`
for legacy rows lacking one -- the same identity key `pipeline/run.py::_supersede_decision_rows`
and `corpus_record.py::has_live_decision` use) either to record a fresh verdict for that
identity, or to append a supersession marker (`verdict == "superseded"`, see
`pipeline/run.py::_supersede_decision_rows`'s docstring for the append-then-supersede
mechanics). Every physical row is kept forever; nothing is ever rewritten or deleted.

Any consumer that AGGREGATES/LEARNS across the decisions corpus (distillation, contrastive
principles, connection discovery, dashboard verdict summaries, corpus recording readers) must
see each identity's LATEST state only, and must drop an identity whose latest state is
`superseded` -- otherwise dead/superseded evidence is double- or over-counted. The invariant is
covered by fixtures where naive physical-row iteration materially overstates live evidence.

Consumers that are ARCHIVAL/AUDIT (line-count checks, append-only verification, the
brainstore atom mirror -- which already self-corrects via upsert-by-slug keyed on
decision_id, so the last physical row naturally wins there too -- and the supersession
machinery itself) intentionally read the RAW physical rows and must NOT call
`latest_live_decisions`.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config


def _read_jsonl_rows(path: Path) -> list[dict]:
    """Fail-open JSONL reader: missing file -> [], unreadable file -> [], one corrupt
    line -> skip that line only (never discard the rest of the corpus)."""
    if not path.exists():
        return []
    try:
        text = path.read_text()
    except Exception:  # noqa: BLE001 - file-level read failure (permissions/encoding) fails open
        return []
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _decision_identity(row: dict) -> str:
    return str(row.get("decision_id") or row.get("claim_id") or "")


def latest_live_decisions(path: str | Path | None = None) -> list[dict]:
    """Return the LATEST physical row per decision identity, dropping any identity whose
    latest row is a supersession marker (``verdict == "superseded"``).

    Rows without a resolvable identity (no `decision_id` and no `claim_id`) are skipped --
    they can never be deduplicated safely. Missing/corrupt input fails open to `[]` /
    skips-the-bad-line respectively (an aggregation consumer must never raise on a corrupt
    ledger).
    """
    dpath = Path(path) if path is not None else config.DECISIONS_LOG
    rows = _read_jsonl_rows(dpath)
    latest: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        ident = _decision_identity(row)
        if not ident:
            continue
        if ident not in latest:
            order.append(ident)
        latest[ident] = row  # append-only log -> last occurrence per identity is newest
    return [latest[ident] for ident in order if latest[ident].get("verdict") != "superseded"]
