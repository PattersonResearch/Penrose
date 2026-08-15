"""Source identity and run-lifecycle initialization for the pipeline facade."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class SourceSessionDeps:
    """Call-time dependencies retained by the stable ``run_source`` facade.

    These are deliberately injected rather than imported from ``pipeline.run``:
    many integrations replace the facade's clock, archive, audit, or worker
    seams, and W7 must not make those replacements stop intercepting calls.
    """

    ensure_output_dirs: Callable[[], None]
    validate_source_type: Callable[[str], str]
    reader_factory: Callable[[], Any]
    resolve_workers: Callable[[int | str | None], Any]
    log_worker_resolution: Callable[[Any], None]
    configure_governor: Callable[[int], Any]
    set_pipeline_status: Callable[[str], None]
    progress: Callable[..., None]
    sanitize: Callable[[Path], Any]
    now: Callable[[], str]
    new_run_suffix: Callable[[], str]
    audit_factory: Callable[[str, str, Path], Any]
    stamp_epoch: Callable[[dict], None]
    archive_submission: Callable[..., dict | None]
    emit_audit_envelope: Callable[[Any, dict, str], None]
    audit_root: Callable[[], Path]


@dataclass
class SourceSession:
    """Typed state produced before any idempotency or scientific gate runs."""

    paper_path: Path
    source_type: str
    reader: Any
    source: Any
    source_id: str
    title: str
    run_id: str
    audit_path: Path
    audit_log: Any
    run_log: dict
    source_archive_info: dict | None
    claim_workers: int
    claim_governor: Any

    @classmethod
    def start(
        cls,
        paper_path: Path,
        *,
        source_type: str,
        claims_override: list[Any] | None,
        force: bool,
        max_claim_workers: int | str | None,
        principal: str,
        original_submission: dict | None,
        deps: SourceSessionDeps,
    ) -> "SourceSession":
        paper_path = Path(paper_path)
        deps.ensure_output_dirs()
        source_type = deps.validate_source_type(source_type)
        if claims_override is not None:
            for claim in claims_override:
                claim.source_type = source_type

        reader = deps.reader_factory()
        run_log: dict = {
            "run_at": deps.now(),
            "paper_path": str(paper_path),
            "claims": [],
            "source_type": source_type,
        }
        worker_resolution = deps.resolve_workers(max_claim_workers)
        claim_workers = worker_resolution.count
        deps.log_worker_resolution(worker_resolution)
        claim_governor = deps.configure_governor(claim_workers)
        run_log["claim_workers"] = claim_workers
        deps.set_pipeline_status("running")
        deps.progress("ingest", paper=paper_path.name)

        source = deps.sanitize(paper_path)
        source_id = source.source_id
        title = source.title or source_id
        run_id = f"{source_id}-{deps.new_run_suffix()}"
        audit_path = deps.audit_root() / f"{run_id}.jsonl"
        audit_log = deps.audit_factory(run_id, principal, audit_path)
        run_log["source_id"] = source_id
        run_log["source_title"] = source.title
        run_log["p1"] = {
            "n_pages": source.n_pages,
            "n_chars": source.n_chars,
            "sha": source.text_sha256,
            "injection_flags": source.injection_flags,
        }
        run_log["idempotency"] = {
            "source_id": source_id,
            "run_id": run_id,
            "content_sha256": source.text_sha256,
            "force": bool(force),
            "superseded_decisions": 0,
        }
        deps.stamp_epoch(run_log)
        source_archive_info = deps.archive_submission(
            source_id=source_id,
            source_type=source_type,
            run_id=run_id,
            paper_path=paper_path,
            claims_override=claims_override,
            original_submission=original_submission,
            ingested=source,
            run_log=run_log,
        )
        deps.emit_audit_envelope(audit_log, run_log, source_type)
        return cls(
            paper_path=paper_path,
            source_type=source_type,
            reader=reader,
            source=source,
            source_id=source_id,
            title=title,
            run_id=run_id,
            audit_path=audit_path,
            audit_log=audit_log,
            run_log=run_log,
            source_archive_info=source_archive_info,
            claim_workers=claim_workers,
            claim_governor=claim_governor,
        )
