"""P9 — human review gate (the COMMIT half of the firewall).

This is the ONLY place a read-write PromotionClient is constructed, and only when
a human passes --approver. `list` and `show` are read-only; `approve` promotes a
proposal to the brain as a committed atom with typed-edge provenance; `reject`
returns it with a reason.
"""
from __future__ import annotations

import argparse
import json

from .. import config
from ..brain import PromotionClient, slug
from ..views import review_identity


class _ReviewQueueRows(list):
    def __init__(self, rows: list[dict], entries: list[tuple[str, str | dict]]) -> None:
        super().__init__(rows)
        self.entries = entries


def _load_queue() -> list[dict]:
    if not config.REVIEW_QUEUE.exists():
        return _ReviewQueueRows([], [])
    rows: list[dict] = []
    entries: list[tuple[str, str | dict]] = []
    try:
        lines = config.REVIEW_QUEUE.read_text().splitlines()
    except OSError:
        return _ReviewQueueRows([], [])
    for raw in lines:
        line = raw.strip()
        if not line:
            entries.append(("raw", raw))
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            entries.append(("raw", raw))
            continue
        if isinstance(value, dict):
            value["_review_identity"] = review_identity(value, line)
            rows.append(value)
            entries.append(("row", value))
        else:
            entries.append(("raw", raw))
    return _ReviewQueueRows(rows, entries)


def _clean_row(row: dict) -> dict:
    item = dict(row)
    item.pop("_review_identity", None)
    item.pop("_raw_idx", None)
    item.pop("identity", None)
    return item


def _save_queue(rows) -> None:
    entries = getattr(rows, "entries", None)
    if entries is None:
        lines = [json.dumps(_clean_row(row), default=str) for row in rows]
    else:
        lines = []
        for kind, value in entries:
            if kind == "row" and isinstance(value, dict):
                lines.append(json.dumps(_clean_row(value), default=str))
            else:
                lines.append(str(value))
    config.REVIEW_QUEUE.write_text("\n".join(lines) + ("\n" if lines else ""))


def _append_principle(row: dict) -> None:
    config.PRINCIPLES_LOG.parent.mkdir(parents=True, exist_ok=True)
    with config.PRINCIPLES_LOG.open("a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def _identity(row: dict) -> str:
    return str(row.get("_review_identity") or review_identity(row))


def _active_rows(rows: list[dict]) -> list[dict]:
    latest: dict[str, tuple[int, dict]] = {}
    for i, row in enumerate(rows):
        latest[_identity(row)] = (i, row)
    active = []
    for ident, (i, row) in latest.items():
        if row.get("status", "pending") == "pending":
            item = dict(row)
            item["identity"] = ident
            item["_raw_idx"] = i
            active.append(item)
    return sorted(active, key=lambda row: int(row.get("_raw_idx") or 0))


def _resolve_identity(rows: list[dict], args) -> tuple[str, dict]:
    target_id = getattr(args, "id", None)
    if target_id:
        ident = str(target_id)
        matches = [row for row in rows if _identity(row) == ident]
        if not matches:
            raise SystemExit(f"no review item with id={ident}")
        row = matches[-1]
        if row.get("status", "pending") != "pending":
            raise SystemExit(f"review item id={ident} is not pending")
        return ident, row

    idx = getattr(args, "idx", None)
    if idx is None:
        raise SystemExit("refuse: pass --id <proposal_id/decision_id> (or legacy display idx)")
    active = _active_rows(rows)
    try:
        row = active[int(idx)]
    except (IndexError, TypeError, ValueError):
        raise SystemExit(f"no active review item at display index {idx}") from None
    return str(row["identity"]), row


def _mark_identity(rows: list[dict], ident: str, status: str, **fields) -> int:
    n = 0
    for row in rows:
        if _identity(row) == ident:
            row["status"] = status
            row.update(fields)
            n += 1
    return n


def cmd_list(_args) -> None:
    rows = _load_queue()
    pending = _active_rows(rows)
    print(f"Action Required — {len(pending)} pending proposal(s):\n")
    for i, r in enumerate(pending):
        ident = r.get("identity")
        suffix = f" [id={ident}]"
        rtype = r.get("type")
        if rtype == "decision":
            print(f"  [{i}] decision  {r['verdict'].upper():18s} {r['claim_id']}  "
                  f"(kill_reason={r.get('kill_reason')}){suffix}")
        elif rtype == "engine_error":
            print(f"  [{i}] ENGINE ERROR {r.get('claim_id')}  "
                  f"{str(r.get('rationale', ''))[:60]}{suffix}")
        else:
            print(f"  [{i}] principle {r.get('principle_id')}  N={r.get('n_observations')}{suffix}")


def cmd_show(args) -> None:
    rows = _load_queue()
    _ident, row = _resolve_identity(rows, args)
    item = dict(row)
    item.pop("_review_identity", None)
    item.pop("_raw_idx", None)
    print(json.dumps(item, indent=2, default=str))


def cmd_approve(args) -> None:
    if not args.approver:
        raise SystemExit("refuse: --approver required (this is the human commit gate)")
    rows = _load_queue()
    ident, r = _resolve_identity(rows, args)
    rtype = r.get("type")
    if rtype == "engine_error":
        raise SystemExit("refuse: engine errors are fixed in code, not approved")
    verified_graduation = None
    if rtype == "decision" and r.get("proposal_kind") == "confirmation_graduation":
        from ..confirmation import verify_confirmation_graduation

        verified_graduation, refusal = verify_confirmation_graduation(r)
        if refusal is not None or verified_graduation is None:
            raise SystemExit(
                f"refuse: confirmation graduation verification failed: "
                f"{refusal or 'unknown verification failure'}"
            )
    # Fail closed + gracefully on a malformed/tampered queue row before constructing the
    # promotion client: a row that dodges the confirmation_graduation verify (e.g. `type`
    # flipped to principle, or `proposal_kind` dropped from a decision) must refuse here,
    # never raise a raw KeyError deeper in the branch. (Graduation rows are handled above
    # and carry their authority in re-verified immutable artifacts, not these fields.)
    if rtype == "decision" and verified_graduation is None:
        missing = [k for k in ("decision_id", "claim_id", "verdict") if not r.get(k)]
        if missing:
            raise SystemExit(
                f"refuse: malformed decision proposal (missing {', '.join(missing)})")
    elif rtype not in ("decision", "engine_error"):
        missing = [k for k in ("principle_id", "statement") if not r.get(k)]
        if missing:
            raise SystemExit(
                f"refuse: malformed {rtype!r} proposal (missing {', '.join(missing)})")

    pc = PromotionClient(approved_by=args.approver)

    if rtype == "decision":
        if verified_graduation is not None:
            authoritative = verified_graduation
            decision_id = authoritative["proposal_id"]
            claim_id = authoritative["claim_id"]
            verdict = "research-supported"
            kill_reason = None
            metrics = {
                "dsr": authoritative.get("dsr"),
                "psr": authoritative.get("psr"),
                "oos_sharpe": authoritative.get("oos_sharpe"),
                "confirmation_test_id": authoritative["confirmation_test_id"],
                "epoch_id": authoritative["epoch_id"],
                "pre_registration_sha256": authoritative["pre_registration_sha256"],
                "confirmation_sha256": authoritative["confirmation_sha256"],
                "frozen_spec_sha256": authoritative["frozen_spec_sha256"],
            }
            body = (
                "Verdict: **research-supported** (kill_reason=None)\n\n"
                "Human-approved graduation after blind-reserve confirmation.\n\n"
                f"Claim: {claim_id}\n\n"
                f"Metrics: {json.dumps(metrics, default=str)}"
            )
        else:
            decision_id = r["decision_id"]
            claim_id = r["claim_id"]
            verdict = r["verdict"]
            kill_reason = r.get("kill_reason")
            body = (f"Verdict: **{verdict}** (kill_reason={kill_reason})\n\n"
                    f"{r.get('rationale','')}\n\nClaim: {r.get('claim_statement','')}\n\n"
                    f"Metrics: {json.dumps(r.get('metrics', {}), default=str)}")
        res = pc.put_atom("decision", decision_id, body,
                          verdict=verdict, kill_reason=kill_reason,
                          claim_id=claim_id, trust=0.7, verified_by_human=True)
        # typed-edge provenance: decision killed_by/derived_from its claim & source
        claim_slug = slug("claim", claim_id)
        pc.link(res["slug"], claim_slug, "evaluated_in")
        print(f"committed decision {res['slug']} (ok={res['ok']}) + edge -> {claim_slug}")
    else:
        body = (f"{r['statement']}\n\nSupporting kills: {r.get('supporting_kills')}\n"
                f"N={r.get('n_observations')} confidence={r.get('confidence')}")
        res = pc.put_atom("principle", r["principle_id"], body,
                          n_observations=r.get("n_observations"),
                          confidence=r.get("confidence"),
                          applicable_strategy_classes=r.get("applicable_strategy_classes"),
                          trust=0.6)
        for k in r.get("supporting_kills", []):
            pc.link(res["slug"], slug("decision", k), "supports_principle")
        _append_principle({
            "principle_id": r["principle_id"],
            "statement": r["statement"],
            "supporting_kills": r.get("supporting_kills", []),
            "applicable_strategy_classes": r.get("applicable_strategy_classes", []),
            "n_observations": r.get("n_observations"),
            "confidence": r.get("confidence"),
            "status": "approved",
            "approved_by": args.approver,
        })
        print(f"committed principle {res['slug']} (ok={res['ok']})")

    _mark_identity(rows, ident, "approved", approved_by=args.approver)
    _save_queue(rows)


def cmd_reject(args) -> None:
    rows = _load_queue()
    ident, _row = _resolve_identity(rows, args)
    n = _mark_identity(rows, ident, "rejected", reject_reason=args.reason or "")
    _save_queue(rows)
    print(f"rejected [id={ident}] ({n} row(s)) — returned to P8 (not committed)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="penrose-review")
    sub = ap.add_subparsers(required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    s = sub.add_parser("show"); s.add_argument("idx", nargs="?", type=int)
    s.add_argument("--id", dest="id"); s.set_defaults(func=cmd_show)
    s = sub.add_parser("approve"); s.add_argument("idx", nargs="?", type=int)
    s.add_argument("--id", dest="id")
    s.add_argument("--approver", required=True); s.set_defaults(func=cmd_approve)
    s = sub.add_parser("reject"); s.add_argument("idx", nargs="?", type=int)
    s.add_argument("--id", dest="id")
    s.add_argument("--reason", default=""); s.set_defaults(func=cmd_reject)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
