"""penrose command-line interface — the single operations layer.

`pyproject.toml` wires this to the `penrose` command via [project.scripts]. Read-only commands
(verdicts / data-requests / status) only read JSON state and import nothing heavy, so they stay
fast and work even when the backtest stack can't import. `run` pulls in the full pipeline.

  penrose run --paper <path> [--all] [--no-llm] ingest + evaluate a paper (default: next inbox paper)
  penrose verdicts [-n N]                       backtested verdicts + routing outcomes
  penrose triage [--json]                       ranked read-only no-verdict unblock roadmap
  penrose triage --top N [--source ID]          legacy trace drop-offs and failure clusters
  penrose reproduce <receipt_id>                verify a reconstruction receipt
  penrose data-requests                         open data blockers (what a claim needs)
  penrose status                                pipeline status badge
  penrose eval                                  run the planted-strategy eval suite (ground truth)
  penrose calibrate {placebo,injection,synth}   run a calibration control
  penrose generate                               candidate-generation modes + live readiness
  penrose generate {claims,specs} [-n N]         registered candidate generation
  penrose pool {list,admit,rebuild,harvest}       cross-run discovery-survivor index
  penrose confirm-best [--epoch ID]               dry-run pooled-candidate recommendation
  penrose confirm-harvest <harvest_id>            spend one authorized pooled candidate
  penrose loop                                    discovery loop; confirmation is explicit opt-in
  penrose sourcing-priorities                    advisory near-triad corpus families
  penrose confirm <run_id>                       test frozen candidates on blind reserve
  penrose digest --ids ID,... --out DIR          compose a local adjudication digest
  penrose configure                              interactive typed operator setup
  penrose config {show,validate,doctor}           redacted configuration diagnostics
  penrose brain-rebuild                          rebuild native BrainStore from flat files
  penrose connections-diff [--json]              current vs prior advisory principle snapshot
"""
from __future__ import annotations

import argparse
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import MISSING, fields
from datetime import date
import json
import logging
import shlex
import sys
from pathlib import Path

from .failures import (
    PenroseFailure,
    engine_invariant_failure,
    redact_operator_detail,
    route_for_failure,
)


GENERATE_HELP = """Generate candidates for the referee. Two modes:
   claims  broad prose hypotheses the referee routes and tests (P3-P9). Gate: PENROSE_GENERATIVE_LAYER=1
   specs   executable, corpus-grounded formulaic_signal specs. Gate: that + a configured confirmation reserve
 Claims writes questions for the referee to answer; specs writes answers for the referee to check."""


def _cmd_fp_freeze(args) -> int:
    """Register a hash-bound tier-1 frozen portfolio before any reserve access."""
    from .confirmation import register_frozen_portfolio_freeze
    try:
        raw = Path(args.spec).read_text(encoding="utf-8")
        spec = json.loads(raw)
        if not isinstance(spec, dict):
            raise ValueError("spec JSON must contain an object")
        out = register_frozen_portfolio_freeze(spec)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"status": "needs_review", "reason": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _cmd_verdicts(args) -> int:
    from . import views
    rows = views.verdicts(args.n)
    if not rows:
        print("No verdicts or routing outcomes yet (analysis_index.jsonl and decisions.jsonl are empty).")
        return 0
    print(f"{'surface':<12} {'statistical':<18} {'execution':<12} "
          f"{'syn':<4} {'claim_id':<26} statement")
    print("-" * 129)
    for r in rows:
        syn = "yes" if r.get("synthetic") else "no"
        print(f"{str(r.get('surface') or 'backtested'):<12} {str(r.get('verdict')):<18} "
              f"{str(r.get('execution_evidence') or 'modeled'):<12} "
              f"{syn:<4} {str(r.get('claim_id'))[:26]:<26} "
              f"{str(r.get('statement') or '')[:50]}")
    return 0


def _cmd_data_requests(args) -> int:
    from . import views
    rows = views.data_requests()
    if not rows:
        print("No open data requests."); return 0
    print(f"Open F7b data blockers ({len(rows)}):")
    for r in rows:
        miss = ", ".join(r.get("missing_series", []) or [])[:70]
        print(f"  {str(r.get('claim_id'))[:30]:<30} needs: {miss}")
    return 0


def _cmd_triage(args) -> int:
    # ``--top`` / ``--source`` retain the pre-v1 trace report for existing operator
    # scripts. The unqualified command is the v1 decision-log roadmap below.
    if args.top is not None or args.source:
        return _cmd_trace_triage(args)

    from .triage import (
        cluster_by_cause,
        diagnose_no_verdict_queue,
        unblock_roadmap,
        untested_ledger,
    )

    items = diagnose_no_verdict_queue()
    if not items:
        msg = ("No no-verdict decisions found yet (No traces or decisions found yet to triage).")
        if args.json:
            print(json.dumps({"status": "empty", "message": msg}, sort_keys=True))
        else:
            print(msg)
        return 0

    clusters = cluster_by_cause(items)
    roadmap = unblock_roadmap(clusters)
    ledger = untested_ledger(items)
    if args.json:
        print(json.dumps({
            "status": "ok",
            "roadmap": roadmap,
            "untested_ledger": ledger,
        }, sort_keys=True))
        return 0

    print(f"Read-only no-verdict triage ({ledger['total']} blockers)")
    print("")
    print("Ranked unblock roadmap:")
    for cluster in roadmap:
        print(f"  {cluster['count']:>5}  {cluster['cause_code']}")
        print("         claims: " + ", ".join(cluster["claim_ids"]))
        print("         copy CLI: " + cluster["remediation_cli"])
        print("         human: " + cluster["remediation_human"])
    print("")
    print("What we could not test and why:")
    for cause_code, count in ledger["totals_by_cause_code"].items():
        print(f"  {count:>5}  {cause_code}")
    print(f"  itemized entries: {len(ledger['items'])}; dropped for display: {ledger['dropped_for_display']}")
    return 0


def _cmd_trace_triage(args) -> int:
    from . import config
    from .trace import load_trace_rows, triage_report

    rows, loaded_from = load_trace_rows(Path(config.TRACES), Path(config.DECISIONS_LOG))
    if not rows:
        msg = "No traces or decisions found yet (reports/traces.jsonl and decisions.jsonl are empty)."
        if args.json:
            print(json.dumps({"status": "empty", "message": msg}, sort_keys=True))
        else:
            print(msg)
        return 0
    report = triage_report(rows, top=args.top, source=args.source)
    report["input"] = loaded_from
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return 0

    source_note = f" source={args.source}" if args.source else ""
    print(f"Trace triage ({report['total']} claims{source_note}; input={loaded_from})")
    print("")
    print("Verdict distribution:")
    for verdict, count in report["verdict_distribution"].items():
        print(f"  {verdict:<20} {count}")
    print("")
    print("Per-stage drop-off:")
    for stage, count in report["stage_dropoff"].items():
        print(f"  {stage:<24} {count}")
    print("")
    print("Top recurring failure clusters:")
    if not report["failure_clusters"]:
        print("  none")
        return 0
    print(f"  {'count':>5} {'signature':<16} {'verdict':<18} {'exit_stage':<22} example")
    for cluster in report["failure_clusters"]:
        reason = cluster.get("kill_reason") or cluster.get("gate_outcome") or ""
        print(f"  {cluster['count']:>5} {str(cluster['failure_signature'])[:16]:<16} "
              f"{str(cluster.get('verdict') or '')[:18]:<18} "
              f"{str(cluster.get('exit_stage') or '')[:22]:<22} "
              f"{str(cluster.get('example_claim_id') or '')}  {str(reason)[:48]}")
    return 0


def _cmd_audit(args) -> int:
    from . import views
    report = views.audit_summary(args.run_id, verify=args.verify)
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return 0
    if report.get("status") != "ok":
        print(report.get("message") or "No audit events found.")
        return 0

    env = report.get("envelope") or {}
    platform = env.get("platform") if isinstance(env.get("platform"), dict) else {}
    fp = str(env.get("config_fingerprint") or "")
    print(f"Audit log ({report.get('run_id')}; events={report.get('n_events')}; input={report.get('path')})")
    print("")
    print("Envelope:")
    print(f"  version: {env.get('version') or '?'}")
    print(f"  class:   {env.get('reproducibility_class') or '?'}")
    print(f"  config:  {fp[:16] if fp else '?'}")
    print(f"  platform:{' ' if platform else ' ?'}{json.dumps(platform, sort_keys=True) if platform else ''}")
    print("")
    print("Stage timings (ms):")
    timings = report.get("stage_timings") or {}
    if timings:
        for stage, duration in timings.items():
            if isinstance(duration, (int, float)):
                rendered = f"{duration:g}"
            else:
                rendered = str(duration)
            print(f"  {stage:<24} {rendered}")
    else:
        print("  none")
    print("")
    print("Gate outcomes:")
    gates = report.get("gate_outcomes") or {}
    if gates:
        for gate, count in gates.items():
            print(f"  {gate:<24} {count}")
    else:
        print("  none")
    print("")
    if args.verify:
        if report.get("chain_ok"):
            print("\033[1mCHAIN OK\033[0m")
        else:
            print(f"\033[1mCHAIN BROKEN at seq {report.get('chain_broken_seq')}\033[0m")
    else:
        print("CHAIN NOT VERIFIED")
    return 0


def _cmd_reproduce(args) -> int:
    from . import views

    report = views.reproduce(args.receipt_id, replay=not args.no_replay)
    if args.json:
        print(json.dumps(report, sort_keys=True, default=str))
        return 0 if report.get("status") == "REPRODUCED" else 2
    status = report.get("status")
    if status == "REPRODUCED":
        stats = report.get("stats") or {}
        print(f"REPRODUCED \u2713  verdict={report.get('verdict')}")
        if stats:
            print("stats: " + json.dumps(stats, sort_keys=True, default=str))
        return 0
    if status == "MISMATCH":
        print("MISMATCH")
        if report.get("reason"):
            print(report.get("reason"))
        diffs = report.get("diffs") or {}
        if diffs:
            print(f"{'field':<18} {'expected':<24} actual")
            print("-" * 70)
            for field, diff in diffs.items():
                print(f"{field:<18} {str(diff.get('expected')):<24} {diff.get('actual')}")
        elif report.get("reason") is None:
            print(json.dumps(report, sort_keys=True, default=str))
        return 2
    if status == "DATA_DRIFT":
        print("DATA_DRIFT")
        print(f"stored: {report.get('stored_data_fingerprint')}")
        print(f"fresh:  {report.get('fresh_data_fingerprint')}")
        return 2
    print("CANNOT REPRODUCE: " + str(report.get("reason") or "unknown reason"))
    if report.get("series"):
        print("series: " + ", ".join(str(s) for s in report.get("series") or []))
    return 2


def _cmd_status(args) -> int:
    from . import views
    d = views.status()
    if d.get("pipeline_status") == "idle" and d.get("note"):
        print("idle (no dashboard/live.json)"); return 0
    if d.get("pipeline_status") == "unknown" and "status_badge" not in d:
        print("unknown"); return 1
    print(f"pipeline: {d.get('pipeline_status', 'unknown')}  ({d.get('status_badge', '')})")
    print(f"updated:  {d.get('updated_at') or '?'}")
    st = d.get("stats") or {}
    if st:
        print(f"stats:    {json.dumps(st)}")
    if "active_review_count" in d or "active_data_requests_count" in d:
        print("active:   "
              f"review={int(d.get('active_review_count') or 0)} "
              f"data_requests={int(d.get('active_data_requests_count') or 0)}")
    return 0


def _cmd_run(args) -> int:
    # Heavy: pulls the full pipeline + backtest stack. Lazy-imported so the read-only commands
    # above don't pay for it (and still work if the stats stack can't import).
    from .pipeline import run as runmod
    if args.all and (args.json or args.claims):
        raise ValueError("--all cannot be combined with --json or --claims")
    if args.json or args.claims:
        paper = _resolve_run_paper(args.paper, args.claims, runmod)
        if paper is None:
            print(json.dumps({
                "source_id": None,
                "verdicts": [],
                "principle": None,
                "status": "all_processed",
                "inbox": len(runmod._inbox_pdfs()),
                "note": "every inbox paper already run; `make reset` to reprocess",
            }, sort_keys=True))
            return 0
        claims_override = _load_claims_file(args.claims, _source_id_for(paper)) if args.claims else None
        out = runmod.run_source(
            paper,
            use_llm=not args.no_llm,
            claims_override=claims_override,
            original_submission=(
                {"path": Path(args.claims), "submission_kind": "claims_json"}
                if args.claims else
                {"path": paper, "submission_kind": "paper"}
            ),
            force=args.force,
            max_claims=args.max_claims,
            max_claim_workers=args.workers,
        )
        if args.json:
            print(json.dumps(_run_json_object(out), sort_keys=True, default=str))
        else:
            summary = {
                "run_at": out["run_at"], "source_id": out.get("source_id"),
                "claims_extracted": len(out.get("claims", [])),
                "specs_generated": out.get("specs_generated", 0),
                "report": out.get("report"),
                "p2_mode": out.get("p2", {}).get("mode"),
            }
            data_help = _needs_data_help(out)
            if data_help:
                summary["data_help"] = data_help
            print(json.dumps(summary, indent=2))
        return 0
    argv = []
    if args.paper:
        argv += ["--paper", args.paper]
    if args.all:
        argv += ["--all"]
    if args.no_llm:
        argv += ["--no-llm"]
    if args.force:
        argv += ["--force"]
    if args.max_claims is not None:
        argv += ["--max-claims", str(args.max_claims)]
    if args.workers is not None:
        argv += ["--workers", str(args.workers)]
    sys.argv = ["penrose-run"] + argv
    runmod.main()
    return 0


def _source_id_for(path: Path) -> str:
    return path.stem or "claims-file"


def _resolve_run_paper(paper_arg: str | None, claims_arg: str | None, runmod) -> Path | None:
    if paper_arg:
        paper = Path(paper_arg)
        if not paper.exists():
            raise FileNotFoundError(f"paper not found: {paper}")
        return paper
    if claims_arg:
        claims_path = Path(claims_arg)
        if not claims_path.exists():
            raise FileNotFoundError(f"claims file invalid: not found: {claims_path}")
        return claims_path
    paper = runmod._find_paper(None)
    return paper


def _load_claims_file(path_arg: str, fallback_source_id: str):
    from .brain import Claim, ENGINE_MANAGED_FIELDS
    from .pipeline.extract import verified_declared_series
    path = Path(path_arg)
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"claims file invalid: not found: {path}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"claims file invalid: malformed JSON at line {e.lineno} column {e.colno}") from None
    except OSError as e:
        raise ValueError(f"claims file invalid: cannot read {path}: {e}") from None
    if not isinstance(raw, list):
        raise ValueError("claims file invalid: top-level JSON value must be a list")
    claim_fields = {f.name: f for f in fields(Claim)}
    required = [
        f.name for f in fields(Claim)
        if f.default is MISSING and f.default_factory is MISSING and f.name != "source_id"
    ]
    claims = []
    for i, item in enumerate(raw, 1):
        prefix = f"claims file invalid: claim {i}"
        if not isinstance(item, dict):
            raise ValueError(f"{prefix} must be an object")
        unknown = sorted(set(item) - set(claim_fields))
        if unknown:
            raise ValueError(f"{prefix} has unknown field(s): {', '.join(unknown)}")
        engine_managed = sorted(set(item) & ENGINE_MANAGED_FIELDS)
        if engine_managed:
            raise ValueError(
                f"{prefix} sets engine-managed field(s): {', '.join(engine_managed)} "
                "(these are set internally by the engine and cannot be submitted; "
                "remove them from the claims file)")
        missing = [name for name in required if name not in item]
        if missing:
            raise ValueError(f"{prefix} missing required field(s): {', '.join(missing)}")
        payload = dict(item)
        payload.setdefault("source_id", fallback_source_id)
        try:
            claim = Claim(**payload)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{prefix} invalid: {e}") from None
        provenance = claim.data_provenance if isinstance(claim.data_provenance, dict) else {}
        declared_series, rejections = verified_declared_series(
            provenance.get("declared_series"), claim.source_span
        )
        if declared_series:
            provenance["declared_series"] = declared_series
        else:
            provenance.pop("declared_series", None)
        if rejections:
            provenance["declared_series_rejections"] = rejections
        claim.data_provenance = provenance
        claims.append(claim)
    return claims


def _run_json_object(out: dict) -> dict:
    skipped = bool((out.get("idempotency") or {}).get("skipped"))
    metrics_by_claim = out.get("decision_metrics") or {}
    verdicts = []
    for row in list(out.get("decisions") or []):
        item = dict(row)
        if item.get("claim_id") in metrics_by_claim:
            item["resolution"] = (metrics_by_claim.get(item.get("claim_id")) or {}).get("resolution")
        verdicts.append(item)
    result = {
        "source_id": out.get("source_id"),
        "verdicts": verdicts,
        "principle": out.get("principle_proposed"),
        "status": "skipped" if skipped else "complete",
    }
    data_help = _needs_data_help(out)
    if data_help:
        result["data_help"] = data_help
    return result


def _needs_data_help(out: dict) -> str | None:
    if not any(row.get("verdict") == "needs_data" for row in (out.get("decisions") or [])):
        return None
    from . import config

    return config.data_unavailable_help()


def _json_error_object(message: str) -> dict:
    return {"source_id": None, "verdicts": [], "principle": None,
            "status": "error", "error": message}


def _run_repo_script(script_rel: str) -> int:
    """Run a script that ships with the cloned repo. Fails gracefully (no raw Errno 2)
    when penrose was installed non-editably and the repo scripts aren't on disk."""
    import subprocess
    from . import config
    path = config.ROOT / "scripts" / script_rel
    if not path.exists():
        print(f"penrose: cannot find {script_rel} on disk (looked in {path.parent}).")
        print("  This command runs scripts that ship with the cloned repository, so it needs")
        print("  an editable install from a clone:")
        print("    git clone <repo> && cd Penrose && pip install -e .")
        return 1
    return subprocess.run([sys.executable, str(path)]).returncode


def _cmd_eval(args) -> int:
    return _run_repo_script("eval_suite.py")


def _cmd_calibrate(args) -> int:
    script = {
        "placebo": "calibration_placebo.py",
        "injection": "calibration_injection.py",
        "synth": "calibration_synthesizer.py",
    }[args.control]
    return _run_repo_script(script)


def _cmd_generate_status(args) -> int:
    from .config import GENERATIVE_LAYER_ENABLED
    from .corpus import reserve_epoch_status

    reserve_status = reserve_epoch_status()["status"]
    layer_value = int(GENERATIVE_LAYER_ENABLED)
    claims_status = (
        "READY" if GENERATIVE_LAYER_ENABLED else "needs PENROSE_GENERATIVE_LAYER=1"
    )
    specs_blockers = []
    if not GENERATIVE_LAYER_ENABLED:
        specs_blockers.append("needs PENROSE_GENERATIVE_LAYER=1")
    if reserve_status != "adequate":
        specs_blockers.append(f"confirmation reserve {reserve_status}")
    specs_status = "READY" if not specs_blockers else f"BLOCKED: {'; '.join(specs_blockers)}"

    print(f"Candidate generation  (PENROSE_GENERATIVE_LAYER={layer_value})")
    print(f"  {'claims':<8} broad hypotheses -> referee routes & tests        {claims_status}")
    print(f"  {'specs':<8} executable corpus-grounded signal specs           {specs_status}")
    if reserve_status != "adequate":
        print(f"For specs, BLOCKED means: confirmation reserve {reserve_status}. Configure distinct "
              "blind epochs (PENROSE_CONFIRMATION_RESERVE) so corpus-derived specs can be "
              "confirmed on data generation never saw.")
    return 0


def _reserve_attempt_summaries(reserve: dict) -> tuple[dict[str, dict], bool]:
    """Read the authoritative reusable-reserve ledger for CLI readiness output."""
    from .runtime import RuntimeContext
    from .confirmation import confirmation_attempt_summary
    from .corpus import _structurally_valid_reserve_epochs

    try:
        archives = RuntimeContext.from_config().paths.synthesis_archives
        epochs = _structurally_valid_reserve_epochs(reserve)
        if not archives.exists():
            return {epoch["epoch_id"]: {"attempts_used": 0,
                                          "distinct_families_charged": 0,
                                          "remaining_slots": epoch["max_tests"],
                                          "open": True, "max_tests": epoch["max_tests"]}
                    for epoch in epochs}, True
        return {epoch["epoch_id"]: confirmation_attempt_summary(archives, epoch)
                for epoch in epochs}, True
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return {}, False


def _reserve_json(reserve: dict) -> str:
    return json.dumps(reserve, separators=(",", ":"), ensure_ascii=True)


def _print_reserve_export(reserve: dict) -> None:
    payload = _reserve_json(reserve)
    print(payload)
    print(f"export PENROSE_CONFIRMATION_RESERVE={shlex.quote(payload)}")


def _configured_reserve_rows(reserve: object) -> list[dict]:
    if not isinstance(reserve, dict) or not isinstance(reserve.get("epochs"), list):
        return []
    return [epoch for epoch in reserve["epochs"] if isinstance(epoch, dict)]


def _cmd_reserve_status() -> int:
    from . import config
    from .corpus import reserve_epoch_status

    reserve = config.CONFIRMATION_RESERVE
    status = reserve_epoch_status(reserve)
    print(f"confirmation reserve: {status['status']}")
    rows = _configured_reserve_rows(reserve)
    if not rows:
        print("No confirmation reserve epochs are configured. Run `penrose reserve configure`.")
        print("0 adequate, 0 consumed, 0 available for confirmation.")
        return 0

    summaries, checkpoints_available = _reserve_attempt_summaries(reserve)
    adequate_ids = {
        str(epoch.get("epoch_id")) for epoch in status.get("adequate_epochs", [])
    }
    configured_ids = {str(epoch.get("epoch_id")) for epoch in rows}
    for epoch in rows:
        epoch_id = str(epoch.get("epoch_id", ""))
        summary = summaries.get(epoch_id, {})
        print(
            f"  {epoch_id}: {epoch.get('start', '?')}..{epoch.get('end', '?')}  "
            f"min_effective_obs={epoch.get('min_effective_obs', '?')}  "
            f"adequate? {epoch_id in adequate_ids}  "
            f"attempts={summary.get('attempts_used', 0)} "
            f"families={summary.get('distinct_families_charged', 0)}/"
            f"{summary.get('max_tests', epoch.get('max_tests', 20))} "
            f"remaining={summary.get('remaining_slots', '?')} "
            f"{'OPEN' if summary.get('open', True) else 'CLOSED'}"
        )
    closed_ids = {epoch_id for epoch_id, summary in summaries.items()
                  if not summary.get("open", True)}
    consumed_count = len(configured_ids & closed_ids)
    available_count = len(adequate_ids - closed_ids)
    print(
        f"{len(adequate_ids)} adequate, {consumed_count} consumed, "
        f"{available_count} available for confirmation."
    )
    if not checkpoints_available:
        print("Checkpoint status unavailable; reserve inspection otherwise completed.")
    return 0


def _parse_reserve_epoch(raw: str, *, floor: int) -> dict:
    fields = {}
    for item in raw.split(","):
        if "=" not in item:
            raise ValueError(f"epoch {raw!r}: expected key=value fields")
        key, value = item.split("=", 1)
        if key in fields:
            raise ValueError(f"epoch {raw!r}: duplicate field {key!r}")
        fields[key] = value
    expected = {"epoch_id", "start", "end", "min-obs"}
    optional = {"max-tests"}
    missing = sorted(expected - set(fields))
    unknown = sorted(set(fields) - expected - optional)
    label = fields.get("epoch_id") or raw
    if missing:
        raise ValueError(f"epoch {label!r}: missing {', '.join(missing)}")
    if unknown:
        raise ValueError(f"epoch {label!r}: unknown field(s) {', '.join(unknown)}")

    from .corpus import validate_reserve_epoch_id

    try:
        epoch_id = validate_reserve_epoch_id(fields["epoch_id"])
    except ValueError as exc:
        raise ValueError(f"epoch {label!r}: {exc}") from None
    parsed_dates = {}
    for key in ("start", "end"):
        try:
            parsed = date.fromisoformat(fields[key])
        except ValueError:
            raise ValueError(f"epoch {epoch_id!r}: {key} must be YYYY-MM-DD") from None
        if parsed.isoformat() != fields[key]:
            raise ValueError(f"epoch {epoch_id!r}: {key} must be YYYY-MM-DD")
        parsed_dates[key] = parsed
    if parsed_dates["start"] > parsed_dates["end"]:
        raise ValueError(f"epoch {epoch_id!r}: start must be on or before end")
    try:
        min_obs = int(fields["min-obs"])
    except ValueError:
        raise ValueError(f"epoch {epoch_id!r}: min-obs must be an integer") from None
    if min_obs < floor:
        raise ValueError(
            f"epoch {epoch_id!r}: min-obs must be >= the power floor ({floor})"
        )
    parsed = {
        "epoch_id": epoch_id,
        "start": fields["start"],
        "end": fields["end"],
        "min_effective_obs": min_obs,
    }
    if "max-tests" in fields:
        try:
            max_tests = int(fields["max-tests"])
        except ValueError:
            raise ValueError(f"epoch {epoch_id!r}: max-tests must be an integer") from None
        if max_tests <= 0:
            raise ValueError(f"epoch {epoch_id!r}: max-tests must be positive")
        parsed["max_tests"] = max_tests
    return parsed


def _cmd_reserve_configure(args) -> int:
    from . import config
    from .corpus import _structurally_valid_reserve_epochs, reserve_epoch_status

    floor = int(config.DSR_DECISION["min_oos_bars"])
    if not args.epoch:
        raise ValueError("reserve configure requires at least one --epoch")
    epochs = [_parse_reserve_epoch(raw, floor=floor) for raw in args.epoch]
    seen = {}
    for epoch in epochs:
        folded = epoch["epoch_id"].casefold()
        if folded in seen:
            raise ValueError(
                f"epoch {epoch['epoch_id']!r}: epoch_id duplicates {seen[folded]!r}"
            )
        seen[folded] = epoch["epoch_id"]
    ordered = sorted(epochs, key=lambda epoch: (
        epoch["start"], epoch["end"], epoch["epoch_id"]
    ))
    for left, right in zip(ordered, ordered[1:]):
        if right["start"] <= left["end"]:
            raise ValueError(
                f"epoch {right['epoch_id']!r}: window overlaps epoch {left['epoch_id']!r}"
            )
    reserve = {"reserve_id": args.reserve_id, "epochs": epochs}
    if len(_structurally_valid_reserve_epochs(reserve)) != len(epochs):
        raise ValueError("reserve does not satisfy the engine's structural validation rules")
    status = reserve_epoch_status(reserve)
    if status["status"] != "adequate" or len(status["adequate_epochs"]) != len(epochs):
        raise ValueError("reserve does not satisfy the engine's confirmation power rules")
    _print_reserve_export(reserve)
    print("Reminder: the generator is never shown this blind confirmation data.")
    return 0


def _cmd_reserve_rotate() -> int:
    from . import config

    reserve = config.CONFIRMATION_RESERVE
    rows = _configured_reserve_rows(reserve)
    summaries, checkpoints_available = _reserve_attempt_summaries(reserve)
    print("Configured confirmation epochs:")
    if rows:
        for epoch in rows:
            epoch_id = str(epoch.get("epoch_id", ""))
            state = "CLOSED" if not summaries.get(epoch_id, {}).get("open", True) else "available"
            print(f"  {epoch_id}: {state}")
    else:
        print("  none")
    if not checkpoints_available:
        print("Checkpoint status unavailable; no epochs were treated as consumed.")
    template = {
        "reserve_id": (
            reserve.get("reserve_id", "reserve") if isinstance(reserve, dict) else "reserve"
        ),
        "epochs": [epoch for epoch in rows if summaries.get(
            str(epoch.get("epoch_id", "")), {}).get("open", True)],
    }
    print("Configure-style template with consumed epochs removed:")
    _print_reserve_export(template)
    print(
        "Closed blind epochs need a fresh reserve vintage; open epochs retain their declared budget."
    )
    return 0


def _cmd_reserve(args) -> int:
    if args.reserve_mode == "configure":
        return _cmd_reserve_configure(args)
    if args.reserve_mode == "rotate":
        return _cmd_reserve_rotate()
    return _cmd_reserve_status()


def _cmd_generate_claims(args) -> int:
    from .dream import run_dream
    out = run_dream(n=args.n, generate_only=args.generate_only, run_id=args.run_id)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out.get("status") != "failed" else 1


def _cmd_generate_specs(args) -> int:
    from .synthesize import run_synthesis
    out = run_synthesis(n=args.n, generate_only=args.generate_only, run_id=args.run_id)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out.get("status") != "failed" else 1


def _cmd_confirm(args) -> int:
    from .confirmation import confirm_run, project_graduation
    try:
        out = confirm_run(args.run_id)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        out = {
            "status": "needs_review",
            "reason": f"confirmation unavailable: {type(exc).__name__}: {exc}",
            "holdout_consumed": False,
        }
    shown = dict(out)
    if out.get("status") == "complete":
        shown["graduation_projection"] = project_graduation(args.run_id)
    print(json.dumps(shown, indent=2, default=str))
    return 0 if out.get("status") == "complete" else 2


def _cmd_confirm_harvest(args) -> int:
    from .confirmation import confirm_harvest

    out = confirm_harvest(args.harvest_id)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out.get("status") == "complete" else 2


CONFIRM_BEST_BANNER = (
    "ADVISORY ONLY — not a spend authorization. confirm-best cannot spend a reserve slot; "
    "pooled harvest and the cross-run search denominator arrive in slice 4."
)


def _cmd_confirm_best(args) -> int:
    from . import config
    from .pool_scorer import PoolScorerError, epoch_open_status, score_pool

    print(CONFIRM_BEST_BANNER)
    rows = _configured_reserve_rows(config.CONFIRMATION_RESERVE)
    if not rows:
        print("penrose confirm-best: no confirmation epochs are configured")
        return 2
    try:
        statuses = [epoch_open_status(epoch) for epoch in rows]
    except PoolScorerError as exc:
        print(f"penrose confirm-best: {exc}")
        return 2

    if args.epoch is not None:
        matches = [
            item for item in statuses
            if item["epoch"]["epoch_id"] == args.epoch
        ]
        if len(matches) != 1:
            print(f"penrose confirm-best: configured epoch {args.epoch!r} was not found")
            return 2
        selected = matches[0]
        if not selected["open"]:
            print(f"penrose confirm-best: epoch {args.epoch!r} is not open")
            return 2
    else:
        open_epochs = [item for item in statuses if item["open"]]
        if not open_epochs:
            print("penrose confirm-best: no configured epoch is open")
            return 2
        if len(open_epochs) != 1:
            ids = ", ".join(item["epoch"]["epoch_id"] for item in open_epochs)
            print(
                "penrose confirm-best: multiple epochs are open; choose one with "
                f"--epoch ({ids})"
            )
            return 2
        selected = open_epochs[0]

    try:
        report = score_pool(selected["epoch"])
    except PoolScorerError as exc:
        print(f"penrose confirm-best: {exc}")
        return 2

    print(f"epoch={report['epoch_id']}")
    print("ranked passers:")
    if not report["ranked"]:
        print("  none")
    for index, item in enumerate(report["ranked"], 1):
        print(
            f"  {index}. claim_id={item['claim_id']} run_id={item['run_id']} "
            f"score={item['rank_key']:.6f}"
        )
    print("gate outcomes:")
    if not report["scored"]:
        print("  no fresh pooled candidates")
    for item in report["scored"]:
        print(f"  claim_id={item['claim_id']} run_id={item['run_id']}")
        for name, outcome in item["gates"].items():
            label = "PASS" if outcome["passed"] else "FAIL"
            print(f"    {name}: {label} — {outcome['reason']}")
    if report["abstained"]:
        print(
            "ABSTAIN — nobody clears the precommitted bar; spend zero. "
            "recommendation=None"
        )
    else:
        recommendation = report["recommendation"]
        print(
            f"RECOMMENDATION — claim_id={recommendation['claim_id']} "
            f"run_id={recommendation['run_id']} "
            f"score={recommendation['rank_key']:.6f}"
        )
    return 0


def _print_pool_view(view: dict) -> None:
    runs = view["runs"]
    if not runs:
        print("No candidate-pool admissions.")
    else:
        print(f"{'run_id':<32} {'candidates':>10} {'whole_search':>12}  state")
        for run_id, row in runs.items():
            print(
                f"{run_id:<32} {len(row['candidates']):>10} "
                f"{row['whole_search']:>12}  {row['state']}"
            )
    print(f"cross_run_search_floor={view['cross_run_search_floor']}")


def _cmd_pool(args) -> int:
    from . import config
    from .candidate_pool import (
        CandidatePoolError,
        admit_run,
        pool_view,
        rebuild,
        write_harvest_receipt,
    )
    from .pool_scorer import PoolScorerError, epoch_open_status

    try:
        if args.pool_mode == "harvest":
            rows = _configured_reserve_rows(config.CONFIRMATION_RESERVE)
            if not rows:
                print("penrose pool harvest: no confirmation epochs are configured")
                return 2
            try:
                statuses = [epoch_open_status(epoch) for epoch in rows]
            except PoolScorerError as exc:
                print(f"penrose pool harvest: {exc}")
                return 2
            if args.epoch is not None:
                matches = [
                    item
                    for item in statuses
                    if item["epoch"]["epoch_id"] == args.epoch
                ]
                if len(matches) != 1:
                    print(
                        f"penrose pool harvest: configured epoch "
                        f"{args.epoch!r} was not found"
                    )
                    return 2
                selected_epoch = matches[0]
                if not selected_epoch["open"]:
                    print(
                        f"penrose pool harvest: epoch {args.epoch!r} is not open"
                    )
                    return 2
            else:
                open_epochs = [item for item in statuses if item["open"]]
                if not open_epochs:
                    print("penrose pool harvest: no configured epoch is open")
                    return 2
                if len(open_epochs) != 1:
                    ids = ", ".join(
                        item["epoch"]["epoch_id"] for item in open_epochs
                    )
                    print(
                        "penrose pool harvest: multiple epochs are open; choose one "
                        f"with --epoch ({ids})"
                    )
                    return 2
                selected_epoch = open_epochs[0]
            frozen = write_harvest_receipt(
                selected_epoch["epoch"],
                approver=args.approver,
                slot_budget=args.slots,
            )
            if frozen["abstained"]:
                print("ABSTAIN — no candidate confirm-worthy; spend zero.")
                return 0
            recommendation = frozen["recommendation"]
            print(
                f"harvest_id={frozen['harvest_id']} "
                f"claim_id={recommendation['claim_id']} "
                f"run_id={recommendation['run_id']} "
                f"lineage_id={recommendation['lineage_id']}"
            )
            return 0
        if args.pool_mode == "admit":
            admission = admit_run(args.run_id)
            print(
                f"admitted run_id={admission['run_id']} "
                f"candidates={len(admission['candidates'])} "
                f"whole_search={admission['whole_search']} "
                f"admitted_seq={admission['admitted_seq']}"
            )
            return 0
        if args.pool_mode == "rebuild":
            result = rebuild()
            _print_pool_view(result["view"])
            if result["drift"]:
                print("artifact_drift:")
                for item in result["drift"]:
                    print(json.dumps(item, sort_keys=True))
                return 2
            print("artifact_drift=none")
            return 0
        _print_pool_view(pool_view())
        return 0
    except CandidatePoolError as exc:
        print(f"penrose pool: {exc}")
        return 2


def _cmd_loop(args) -> int:
    from .confirmation_loop import run_confirmation_loop

    out = run_confirmation_loop(
        n=args.n,
        iterations=args.iterations,
        max_confirm_slots=args.max_confirm_slots,
        confirm=args.confirm,
        loop_id=args.resume or args.loop_id,
        resume=args.resume is not None,
    )
    print(json.dumps(out, indent=2, default=str))
    return 0 if out.get("status") == "complete" else 2


def _cmd_brain_rebuild(args) -> int:
    from . import brainstore
    counts = brainstore.rebuild_from_flat_files()
    print(json.dumps(counts, sort_keys=True))
    return 0


def _cmd_proposals(args) -> int:
    from .brain import read_proposals
    rows = read_proposals()
    if args.json:
        print(json.dumps(rows, sort_keys=True))
        return 0
    if not rows:
        print("No proposed principles.")
        return 0
    print(f"{'status':<10} {'n':<4} {'domain':<24} {'kill_reason':<22} statement")
    print("-" * 100)
    for r in rows:
        print(f"{str(r.get('status', 'proposed')):<10} {str(r.get('n_observations', '')):<4} "
              f"{str(r.get('domain', ''))[:24]:<24} {str(r.get('kill_reason', ''))[:22]:<22} "
              f"{str(r.get('statement', ''))[:48]}")
    return 0


def _cmd_principles(args) -> int:
    from .learning import persist_distilled_proposals
    out = persist_distilled_proposals()  # guarded distill+persist (CR-2/CR2-1); shared with the MCP tool
    if args.json:
        print(json.dumps(out, sort_keys=True))
    else:
        print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_connections_diff(args) -> int:
    from . import config, connections_snapshot

    out = connections_snapshot.current_diff(
        config.CONNECTIONS_SNAPSHOTS.parent / "connections.json",
        config.CONNECTIONS_SNAPSHOTS,
    )
    if args.json:
        print(json.dumps(out, sort_keys=True))
        return 0
    if out["status"] == "no_connections":
        print("No connections snapshot exists yet.")
        return 0
    print(
        f"appeared={len(out['appeared'])} disappeared={len(out['disappeared'])} "
        f"confidence_moved={len(out['confidence_moved'])}"
    )
    for principle_id in out["appeared"]:
        print(f"  appeared: {principle_id}")
    for principle_id in out["disappeared"]:
        print(f"  disappeared: {principle_id}")
    for movement in out["confidence_moved"]:
        print(
            f"  confidence: {movement['principle_id']} "
            f"{movement['old']} -> {movement['new']}"
        )
    return 0


def _cmd_learning_calibration(args) -> int:
    from .learning_telemetry import learning_calibration_from_context

    out = learning_calibration_from_context()
    if args.json:
        print(json.dumps(out, sort_keys=True))
        return 0
    if out["status"] == "empty":
        print("No grounding-exposure calibration population exists yet.")
        return 0
    print(
        "Advisory learning calibration "
        f"(minimum group n={out['minimum_group_n']}; survival is a safety diagnostic only)"
    )
    for row in out["principles"]:
        cited = row["cited"]
        control = row["not_cited"]
        print(
            f"{row['principle_id']} version={row['principle_version_id']} "
            f"status={row['status']} result={row['result']} "
            f"cited={cited['kill_reason_recurrences']}/{cited['denominator']} "
            f"not_cited={control['kill_reason_recurrences']}/{control['denominator']}"
        )
    return 0


def _cmd_sourcing_priorities(args) -> int:
    from .corpus import near_triad_families

    print(json.dumps(near_triad_families(), indent=2, sort_keys=True))
    return 0


def _cmd_share(args) -> int:
    from . import commons
    out = commons.export_kill_records(args.out, anonymize=args.anonymize)
    print(
        f"exported={out['exported']} skipped_non_kill={out['skipped_non_kill']} "
        f"invalid={out['invalid']} out={out['out']}"
    )
    return 0


def _cmd_commons_pull(args) -> int:
    from . import commons
    out = commons.commons_pull_dir(args.dir)
    print(
        f"ingested={out['ingested']} duplicate={out['duplicate']} "
        f"invalid={out['invalid']} merkle_mismatch={out['merkle_mismatch']}"
    )
    if out.get("invalid_files"):
        print("invalid_files=" + ",".join(out["invalid_files"]))
    if out.get("mismatch_files"):
        print("merkle_mismatch_files=" + ",".join(out["mismatch_files"]))
    return 0


def _cmd_publish(args) -> int:
    from .corpus_publish import publish_bundle
    out = publish_bundle(
        args.identifier,
        decisions_path=args.decisions,
        output_root=args.out,
        writeup_path=args.writeup,
        trusted_public_key_path=args.public_key,
    )
    print(f"published={out['bundle']} content_hash={out['content_hash']} verdict={out['verdict']}")
    return 0


def _cmd_commons_verify(args) -> int:
    from .commons_verify import verify_bundle
    out = verify_bundle(args.bundle, expected_public_key_path=args.public_key)
    for check in out["checks"]:
        print(f"{check['status']} {check['check']}: {check['detail']}")
    print(
        f"publisher_authenticated={str(out['publisher_authenticated']).lower()} "
        f"verification_scope={out['verification_scope']}"
    )
    print(out["status"])
    return 0 if out["status"] == "PASS" else 1


def _cmd_commons_assess(args) -> int:
    from .repro_preflight import assess_reproducibility
    out = assess_reproducibility(args.bundle)
    print(json.dumps(out, indent=2, sort_keys=True))
    print(out["human_summary"])
    return 0 if out["verdict"] in {"reproducible_now", "reproducible_after_fetch"} else 1


def _cmd_catalog_publish(args) -> int:
    from .corpus_catalog import generate_catalog
    out = generate_catalog(
        decisions_path=args.decisions,
        bundles_root=args.bundles,
        output_dir=args.out,
        trusted_public_key_path=args.public_key,
    )
    print(
        f"catalog={out['catalog']} catalog_hash={out['catalog_hash']} "
        f"attempt_count={out['attempt_count']}"
    )
    return 0


def _cmd_digest(args) -> int:
    from .digest import write_digest
    out = write_digest(
        args.ids,
        title=args.title,
        audience=args.audience,
        writeup_dir=args.writeup_dir,
        out_dir=args.out,
        decisions_path=args.decisions,
        bundles_root=args.bundles,
        trusted_public_key_path=args.public_key,
        with_bundles=args.with_bundles,
    )
    print(
        f"digest={out['digest']} manifest={out['manifest']} "
        f"selected={out['selected_count']} catalog_hash={out['catalog_hash']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    from . import config, settings, settings_cli

    ap = argparse.ArgumentParser(prog="penrose",
                                 description="Falsification-first research pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="ingest + evaluate a paper")
    p.add_argument("--paper", metavar="<path>",
                   help="path to a PDF/MD; default = next unprocessed inbox paper")
    p.add_argument("--all", action="store_true", help="process every unprocessed inbox paper")
    p.add_argument("--no-llm", action="store_true", help="force the no-LLM fallback path")
    p.add_argument("--force", action="store_true",
                   help="re-run sources and supersede prior decision rows for that source_id")
    p.add_argument("--max-claims", type=int,
                   help=("process at most N extracted claims; setting "
                         "PENROSE_CLAIM_TIME_BUDGET_SECONDS makes budget skips wall-clock-dependent"))
    p.add_argument("--workers",
                   help="per-claim worker threads; default min(4, auto) (auto-reduced on small hardware); accepts int or 'auto'")
    p.add_argument("--json", action="store_true",
                   help="print one parseable JSON result object to stdout")
    p.add_argument("--claims", help="path to a JSON list of structured Claim objects")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("verdicts", help="recent backtested verdicts and routing outcomes")
    p.add_argument("-n", type=int, default=20, help="how many to show (default 20)")
    p.set_defaults(fn=_cmd_verdicts)

    p = sub.add_parser("triage", help="read-only no-verdict roadmap (or legacy trace clusters with --top)")
    p.add_argument("--json", action="store_true", help="print a stable machine-readable report")
    p.add_argument("--top", type=int,
                   help="use legacy trace mode and show at most N recurring failure clusters")
    p.add_argument("--source", help="use legacy trace mode and filter to one source_id")
    p.set_defaults(fn=_cmd_triage)

    p = sub.add_parser("audit", help="summarize and verify a per-run audit log")
    p.add_argument("run_id", nargs="?", help="run id; default = most recent audit log")
    p.add_argument("--json", action="store_true", help="print a stable machine-readable report")
    p.add_argument("--verify", dest="verify", action="store_true", default=True,
                   help="verify the hash chain (default)")
    p.add_argument("--no-verify", dest="verify", action="store_false",
                   help="skip hash-chain verification")
    p.set_defaults(fn=_cmd_audit)

    p = sub.add_parser("reproduce", help="verify a reconstruction receipt")
    p.add_argument("receipt_id")
    p.add_argument("--no-replay", action="store_true",
                   help="skip pipeline replay and run the fast integrity-only check")
    p.add_argument("--json", action="store_true", help="print a stable machine-readable report")
    p.set_defaults(fn=_cmd_reproduce)

    sub.add_parser("data-requests", help="open F7b data blockers").set_defaults(fn=_cmd_data_requests)
    sub.add_parser("status", help="pipeline status").set_defaults(fn=_cmd_status)
    sub.add_parser("eval", help="run the planted-strategy eval suite").set_defaults(fn=_cmd_eval)

    p = sub.add_parser("calibrate", help="run a calibration control")
    p.add_argument("control", choices=["placebo", "injection", "synth"])
    p.set_defaults(fn=_cmd_calibrate)

    p = sub.add_parser(
        "generate",
        help="generate candidates for the referee; run without a mode for readiness",
        description=GENERATE_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.set_defaults(fn=_cmd_generate_status)
    generate_modes = p.add_subparsers(dest="generate_mode", metavar="{claims,specs}")

    mode = generate_modes.add_parser(
        "claims", help="broad prose hypotheses the referee routes and tests (P3-P9)"
    )
    mode.add_argument("-n", type=int, default=10,
                      help="pre-registered generation budget (default 10)")
    mode.add_argument("--generate-only", action="store_true",
                      help="persist + register candidates, but do not run P3-P9")
    mode.add_argument("--run-id",
                      help="stable id for replay/testing; existing ids are idempotent")
    mode.set_defaults(fn=_cmd_generate_claims)

    mode = generate_modes.add_parser(
        "specs", help="executable, corpus-grounded formulaic_signal specs"
    )
    mode.add_argument("-n", type=int, default=10,
                      help="pre-registered generation budget (default 10)")
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--run-id", help="stable id for replay/testing")
    mode.set_defaults(fn=_cmd_generate_specs)

    p = sub.add_parser(
        "reserve", help="inspect or construct the blind confirmation reserve"
    )
    p.set_defaults(fn=_cmd_reserve, reserve_mode="status")
    reserve_modes = p.add_subparsers(dest="reserve_mode", metavar="{status,configure,rotate}")
    reserve_modes.add_parser(
        "status", help="show reserve adequacy, consumption, and availability"
    ).set_defaults(fn=_cmd_reserve)
    mode = reserve_modes.add_parser(
        "configure", help="validate epochs and print ready-to-export reserve JSON"
    )
    mode.add_argument(
        "--epoch", action="append", default=[], metavar="SPEC",
        help="epoch_id=<id>,start=<YYYY-MM-DD>,end=<YYYY-MM-DD>,min-obs=<int>",
    )
    mode.add_argument("--reserve-id", default="reserve", help="reserve identifier")
    mode.set_defaults(fn=_cmd_reserve)
    reserve_modes.add_parser(
        "rotate", help="show burns and print a template without consumed epochs"
    ).set_defaults(fn=_cmd_reserve)

    p = sub.add_parser("confirm", help="confirm frozen generated specs on the blind reserve")
    p.add_argument("run_id")
    p.set_defaults(fn=_cmd_confirm)

    p = sub.add_parser(
        "confirm-harvest",
        help="confirm exactly one candidate from an authorized pool harvest",
    )
    p.add_argument("harvest_id")
    p.set_defaults(fn=_cmd_confirm_harvest)

    p = sub.add_parser(
        "confirm-best",
        help="dry-run gate/rank/abstain over fresh cross-run confirmation candidates",
    )
    p.add_argument("--epoch", help="configured open epoch id; required when several are open")
    p.set_defaults(fn=_cmd_confirm_best)

    p = sub.add_parser(
        "pool", help="inspect or update the cross-run discovery-survivor index"
    )
    p.set_defaults(fn=_cmd_pool, pool_mode="list")
    pool_modes = p.add_subparsers(
        dest="pool_mode",
        metavar="{list,admit,rebuild,harvest}",
    )
    pool_modes.add_parser(
        "list", help="show admitted runs and the cumulative search floor"
    ).set_defaults(fn=_cmd_pool)
    mode = pool_modes.add_parser(
        "admit", help="append one synthesis run's discovery survivors"
    )
    mode.add_argument("run_id")
    mode.set_defaults(fn=_cmd_pool)
    pool_modes.add_parser(
        "rebuild", help="fold raw history and re-verify referenced artifacts"
    ).set_defaults(fn=_cmd_pool)
    mode = pool_modes.add_parser(
        "harvest",
        help="freeze one human-authorized pooled candidate receipt without spending",
    )
    mode.add_argument(
        "--epoch",
        help="configured open epoch id; required when several are open",
    )
    mode.add_argument("--approver", required=True, help="human approver identity")
    mode.add_argument(
        "--slots",
        type=int,
        default=1,
        help="authorized slot budget recorded in the receipt (default 1)",
    )
    mode.set_defaults(fn=_cmd_pool)

    p = sub.add_parser(
        "loop",
        help="run or resume discovery, with explicit opt-in confirmation",
    )
    p.add_argument(
        "-n",
        type=int,
        default=None,
        help="generation budget per iteration (default 1; must match on resume)",
    )
    p.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="explicit unattended iteration count (default 1; must match on resume)",
    )
    p.add_argument(
        "--max-confirm-slots",
        type=int,
        default=0,
        help="maximum confirmation slots for this invocation (default 0)",
    )
    p.add_argument(
        "--confirm",
        action="store_true",
        help="opt into confirmation and graduation (requires --max-confirm-slots >= 1)",
    )
    loop_identity = p.add_mutually_exclusive_group()
    loop_identity.add_argument("--loop-id", help="stable loop id; existing ids resume")
    loop_identity.add_argument(
        "--resume",
        metavar="LOOP_ID",
        help="resume the recorded run id at its unfinished phase",
    )
    p.set_defaults(fn=_cmd_loop)

    sub.add_parser("brain-rebuild", help="rebuild native BrainStore from flat files").set_defaults(
        fn=_cmd_brain_rebuild)
    p = sub.add_parser("proposals", help="read propose-only principle proposals")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_proposals)
    p = sub.add_parser("principles", help="distill cross-run proposed principles")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_principles)
    p = sub.add_parser("distill", help="alias for principles")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_principles)
    p = sub.add_parser(
        "connections-diff",
        help="read current vs prior advisory principle snapshot diff",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_connections_diff)
    p = sub.add_parser(
        "learning-calibration",
        help="read-only cited-vs-not-cited principle effectiveness diagnostic",
    )
    p.add_argument("--json", action="store_true", help="print a stable machine-readable report")
    p.set_defaults(fn=_cmd_learning_calibration)
    sub.add_parser(
        "sourcing-priorities",
        help="list advisory corpus families closest to eligible-kill triads",
    ).set_defaults(fn=_cmd_sourcing_priorities)

    p = sub.add_parser("share", help="export local kill decisions as commons kill-records")
    p.add_argument("--out", default="commons_out", help="directory for *.killrecord.json files")
    p.add_argument("--min-verdict", default="kill", choices=["kill"],
                   help="minimum verdict to export; only kill is allowed")
    p.add_argument("--anonymize", action="store_true", help="omit contributor_id from exported records")
    p.set_defaults(fn=_cmd_share)

    p = sub.add_parser("commons-pull", help="ingest commons kill-records as advisory concepts")
    p.add_argument("dir", help="directory containing *.killrecord.json files")
    p.set_defaults(fn=_cmd_commons_pull)

    p = sub.add_parser(
        "publish", help="export a signed, independently reproducible local research record"
    )
    p.add_argument("identifier", help="decision_id or claim_id of an adjudication")
    p.add_argument("--decisions", default=str(config.DECISIONS_LOG), help="decision JSONL ledger")
    p.add_argument("--out", default="corpus_publish", help="local content-addressed output directory")
    p.add_argument("--writeup", help="optional Markdown research writeup")
    p.add_argument(
        "--public-key", default=str(config.ROOT / "PUBLISHER_PUBKEY"),
        help="out-of-band publisher public-key file that must match the signing key",
    )
    p.set_defaults(fn=_cmd_publish)

    p = sub.add_parser(
        "commons-verify", help="verify another researcher's shared reproducible record"
    )
    p.add_argument("bundle", help="path to a published bundle directory")
    p.add_argument(
        "--public-key", help="publisher public key obtained out-of-band; strongly recommended"
    )
    p.set_defaults(fn=_cmd_commons_verify)

    p = sub.add_parser(
        "commons-assess", help="assess local reproducibility of a shared record without running it"
    )
    p.add_argument("bundle", help="path to a published bundle directory")
    p.set_defaults(fn=_cmd_commons_assess)

    p = sub.add_parser(
        "catalog-publish", help="generate a signed immutable research-attempt catalog edition"
    )
    p.add_argument("--decisions", default=str(config.DECISIONS_LOG), help="decision JSONL ledger")
    p.add_argument("--bundles", default="corpus_publish", help="published bundle directory")
    p.add_argument("--out", default="corpus_publish/catalog", help="catalog edition directory")
    p.add_argument(
        "--public-key", default=str(config.ROOT / "PUBLISHER_PUBKEY"),
        help="out-of-band publisher public-key file that must match the signing key",
    )
    p.set_defaults(fn=_cmd_catalog_publish)

    p = sub.add_parser(
        "fp-freeze",
        help="append a tier-1 frozen-portfolio freeze receipt without accessing a reserve",
    )
    p.add_argument("spec", help="path to a schema-v2 frozen portfolio JSON declaration")
    p.set_defaults(fn=_cmd_fp_freeze)

    p = sub.add_parser(
        "digest", help="compose a local digest from selected signed adjudications"
    )
    p.add_argument("--ids", required=True, help="comma-separated decision_id or claim_id values")
    p.add_argument("--title", help="digest title")
    p.add_argument("--audience", help="intended reader description")
    p.add_argument(
        "--writeup-dir",
        help="optional directory containing ID.md writeups for bundles not yet published",
    )
    p.add_argument("--out", required=True, help="local digest output directory")
    p.add_argument("--decisions", default=str(config.DECISIONS_LOG), help="decision JSONL ledger")
    p.add_argument("--bundles", default="corpus_publish", help="local signed bundle directory")
    p.add_argument(
        "--with-bundles", action="store_true",
        help="also copy signed bundles and their input data for offline use",
    )
    p.add_argument(
        "--public-key", default=str(config.ROOT / "PUBLISHER_PUBKEY"),
        help="out-of-band publisher public-key file that must match the signing key",
    )
    p.set_defaults(fn=_cmd_digest)

    settings_cli.add_settings_parsers(sub)

    args = ap.parse_args(argv)
    # CLI error boundary: expected failures remain clean operator stops; unknown
    # defects are distinguishable engine_error responses with private tracebacks.
    try:
        if args.cmd not in {"configure", "config"}:
            settings.activate_operator_environment()
        return args.fn(args)
    except settings.SettingsError as e:
        return settings_cli.safe_failure_exit(e)
    except PenroseFailure as e:
        route = route_for_failure(e)
        payload = _json_error_object(e.operator_message) | {
            "routing_state": route["routing_state"]
        }
        if getattr(args, "json", False):
            print(json.dumps(payload, sort_keys=True))
        else:
            print(f"penrose: {e.operator_message}")
        return 1
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        safe_error = redact_operator_detail(e)
        if getattr(args, "json", False):
            print(json.dumps(_json_error_object(safe_error), sort_keys=True))
        else:
            print(f"penrose: {safe_error}")
        return 1
    except KeyboardInterrupt:
        print("penrose: interrupted")
        return 130
    except FutureCancelledError:
        raise
    except Exception as e:  # noqa: BLE001 - top-level engine safety boundary
        failure = engine_invariant_failure(e, boundary=f"cli.{args.cmd}")
        correlation_id = failure.audit_detail["correlation_id"]
        logging.getLogger("penrose.audit").error(
            "CLI engine error command=%s correlation_id=%s",
            args.cmd,
            correlation_id,
            exc_info=(type(e), e, e.__traceback__),
        )
        payload = _json_error_object(failure.operator_message) | {
            "routing_state": "engine_error",
            "correlation_id": correlation_id,
        }
        if getattr(args, "json", False):
            print(json.dumps(payload, sort_keys=True))
        else:
            print(f"penrose: {failure.operator_message}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
