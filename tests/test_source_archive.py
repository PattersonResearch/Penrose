from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import conftest


def _ingested():
    return SimpleNamespace(
        text_sha256="extracted-text-sha",
        n_pages=2,
        injection_flags=["flagged phrase"],
    )


def test_paper_archive_is_byte_exact_idempotent_and_preserves_history(tmp_path, monkeypatch):
    from penrose import config, source_archive

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "ARCHIVES", tmp_path / "archives")
    path = tmp_path / "submitted.md"
    first = b"# exact source\r\nbinary-preserved:\xff\r\n"
    path.write_bytes(first)

    result = source_archive.archive_submission(
        "same-source",
        source_type="external_source",
        run_id="run-1",
        original_path=path,
        submission_kind="paper",
        ingested=_ingested(),
        ingested_at="2026-07-11T00:00:00+00:00",
        corpus_epoch_id="epoch-a",
    )
    assert result is not None
    sha1 = hashlib.sha256(first).hexdigest()
    assert result["content_sha256"] == sha1
    archive = tmp_path / result["archive_dir"]
    assert archive.joinpath("original.md").read_bytes() == first
    assert json.loads(archive.joinpath("metadata.json").read_text()) == {
        "content_sha256": sha1,
        "corpus_epoch_id": "epoch-a",
        "ingested_at": "2026-07-11T00:00:00+00:00",
        "injection_flags": ["flagged phrase"],
        "n_bytes": len(first),
        "n_pages": 2,
        "original_available": True,
        "original_ext": ".md",
        "original_filename": "submitted.md",
        "run_id": "run-1",
        "source_id": "same-source",
        "source_type": "external_source",
        "submission_kind": "paper",
        "text_sha256": "extracted-text-sha",
    }

    source_archive.archive_normalized_claims(
        result["archive_dir"], [{"statement": "normalized", "claim_id": "c1"}]
    )
    normalized_before = archive.joinpath("normalized_claims.json").read_bytes()
    repeated = source_archive.archive_submission(
        "same-source",
        source_type="external_source",
        run_id="run-2",
        original_bytes=first,
        original_ext=".md",
        submission_kind="paper",
        ingested=_ingested(),
        ingested_at="2026-07-11T00:00:01+00:00",
        corpus_epoch_id="epoch-b",
    )
    assert repeated is not None
    assert repeated["archive_dir"] == result["archive_dir"]
    assert archive.joinpath("original.md").read_bytes() == first
    assert archive.joinpath("normalized_claims.json").read_bytes() == normalized_before
    refreshed = json.loads(archive.joinpath("metadata.json").read_text())
    assert refreshed["run_id"] == "run-2"
    assert refreshed["corpus_epoch_id"] == "epoch-b"

    second = b"# changed source\n"
    path.write_bytes(second)
    changed = source_archive.archive_submission(
        "same-source",
        source_type="external_source",
        run_id="run-3",
        original_path=path,
        submission_kind="paper",
        ingested=_ingested(),
    )
    assert changed is not None
    assert changed["content_sha256"] == hashlib.sha256(second).hexdigest()
    assert changed["archive_dir"] != result["archive_dir"]
    assert (tmp_path / result["archive_dir"] / "original.md").read_bytes() == first
    assert (tmp_path / changed["archive_dir"] / "original.md").read_bytes() == second


def test_structured_claims_archive_uses_submission_json_and_exact_bytes(tmp_path, monkeypatch):
    from penrose import config, source_archive

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "ARCHIVES", tmp_path / "archives")
    claims_path = tmp_path / "claims.json"
    raw = b'[\n  {\"claim_id\": \"c1\", \"statement\": \"exact\"}\n]\n'
    claims_path.write_bytes(raw)

    cli_result = source_archive.archive_submission(
        "claims-source",
        source_type="external_source",
        run_id="cli-run",
        original_path=claims_path,
        submission_kind="claims_json",
        ingested=_ingested(),
    )
    assert cli_result is not None
    cli_archive = tmp_path / cli_result["archive_dir"]
    assert cli_archive.joinpath("submission.json").read_bytes() == raw
    assert json.loads(cli_archive.joinpath("metadata.json").read_text())["submission_kind"] == "claims_json"

    payload = {"claim": {"claim_id": "mcp-c1", "statement": "inline"}}
    payload_bytes = source_archive.serialize_submission_payload(payload)
    mcp_result = source_archive.archive_submission(
        "mcp-source",
        source_type="external_source",
        run_id="mcp-run",
        original_bytes=payload_bytes,
        original_ext=".json",
        submission_kind="mcp_inline",
        ingested=_ingested(),
    )
    assert mcp_result is not None
    mcp_archive = tmp_path / mcp_result["archive_dir"]
    assert mcp_archive.joinpath("submission.json").read_bytes() == payload_bytes
    assert json.loads(mcp_archive.joinpath("metadata.json").read_text())["submission_kind"] == "mcp_inline"


def test_cli_claims_and_mcp_inline_thread_original_submission(tmp_path, monkeypatch, capsys):
    from penrose import cli
    from penrose.mcp_server import _run_claim
    from penrose.pipeline import run as runmod
    import penrose.mcp_server as mcp_server

    claims_path = tmp_path / "claims.json"
    claims_path.write_text(json.dumps([{
        "claim_id": "cli-c1",
        "statement": "daily BTC carry predicts next day returns",
        "mechanism": "carry",
        "scope": "BTC",
        "horizon": "1d",
        "source_span": "daily BTC carry predicts next day returns",
        "claimed_metric_quote": "Sharpe 1.0",
        "applicable_strategy_class": "unknown-test-class",
    }]))
    cli_called = {}

    def fake_cli_run(path, **kwargs):
        cli_called["path"] = path
        cli_called["kwargs"] = kwargs
        return {"source_id": "claims", "decisions": [], "principle_proposed": None}

    monkeypatch.setattr(runmod, "run_source", fake_cli_run)
    assert cli.main(["run", "--claims", str(claims_path), "--json"]) == 0
    capsys.readouterr()
    assert cli_called["kwargs"]["original_submission"] == {
        "path": claims_path,
        "submission_kind": "claims_json",
    }

    payload = {"claim_id": "mcp-c1", "statement": "inline claim"}
    mcp_called = {}

    def fake_mcp_run(path, **kwargs):
        mcp_called["path"] = path
        mcp_called["kwargs"] = kwargs
        return {"claims": [], "decisions": []}

    monkeypatch.setattr(mcp_server, "views", object())
    monkeypatch.setattr(mcp_server, "run_source", fake_mcp_run)
    result = _run_claim(claim=payload, max_claims=1)
    assert result["ok"] is True
    assert mcp_called["kwargs"]["original_submission"] == {
        "payload": payload,
        "submission_kind": "mcp_inline",
    }


class _Bundle:
    series = {}
    requested_window = None

    def provenance_summary(self):
        return {}

    def any_synthetic(self):
        return False

    def reset_access(self):
        pass

    def accessed_synthetic(self):
        return False


def test_run_records_archive_in_receipt_audit_and_runs(tmp_path, monkeypatch):
    from penrose import config
    from penrose.audit import verify_events
    from penrose.brain import Claim
    from penrose.pipeline import run as runmod

    conftest.apply_isolated_outputs(monkeypatch, tmp_path)
    monkeypatch.setattr(runmod, "_register_known_modules", lambda: None)
    monkeypatch.setattr(
        runmod.extract,
        "classify_claim_stub",
        lambda claim: {
            "stage": "P3",
            "route": "unfalsifiable",
            "killed": True,
            "reason": "unfalsifiable",
            "note": "fixture terminal route",
        },
    )
    monkeypatch.setattr(runmod.stages, "propose_principle", lambda decisions: None)
    monkeypatch.setattr(runmod, "write_report", lambda *args, **kwargs: tmp_path / "report.md")

    paper = tmp_path / "fixture.md"
    raw = b"Fixture bytes stay exact.\r\n"
    paper.write_bytes(raw)
    claim = Claim(
        claim_id="fixture-c1",
        statement="A fixture claim is not testable.",
        mechanism="fixture",
        scope="fixture",
        horizon="daily",
        source_id="fixture",
        source_span="A fixture claim is not testable.",
        claimed_metric_quote="",
    )
    out = runmod.run_source(
        paper,
        use_llm=False,
        claims_override=[claim],
        bundle_override=_Bundle(),
        force=True,
        max_claim_workers=1,
        original_submission={"path": paper, "submission_kind": "paper"},
    )

    archive_info = out["source_archive"]
    assert archive_info["content_sha256"] == hashlib.sha256(raw).hexdigest()
    archive = tmp_path / archive_info["archive_dir"]
    assert archive.joinpath("original.md").read_bytes() == raw
    assert json.loads(archive.joinpath("normalized_claims.json").read_text())[0]["claim_id"] == "fixture-c1"

    run_rows = [json.loads(line) for line in config.RUNS_LOG.read_text().splitlines() if line.strip()]
    assert run_rows[-1]["source_archive"]["content_sha256"] == archive_info["content_sha256"]
    assert run_rows[-1]["source_archive"]["archive_dir"] == archive_info["archive_dir"]

    audit_path = Path(out["audit_path"])
    audit_rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]
    assert verify_events(audit_rows) == (True, None)
    data_sources = audit_rows[0]["detail"]["data_sources"]
    assert data_sources["content_sha256"] == archive_info["content_sha256"]
    assert data_sources["archive_dir"] == archive_info["archive_dir"]

    receipt_path = config.RECEIPTS / f"{out['receipts'][0]}.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["SOURCE_ARCHIVE"]["content_sha256"] == archive_info["content_sha256"]
    assert receipt["SOURCE_ARCHIVE"]["archive_dir"] == archive_info["archive_dir"]
    assert receipt["REPRODUCTION"]["source_archive"]["archive_dir"] == archive_info["archive_dir"]


def test_archive_failure_is_fail_soft_and_logged(tmp_path, monkeypatch, capsys):
    from penrose import config, source_archive
    from penrose.pipeline import run as runmod

    conftest.apply_isolated_outputs(monkeypatch, tmp_path)
    blocked = tmp_path / "blocked-archives"
    blocked.write_bytes(b"not a directory")
    monkeypatch.setattr(source_archive, "_archive_root", lambda: blocked)
    monkeypatch.setattr(runmod, "_register_known_modules", lambda: None)

    paper = tmp_path / "no-archive.md"
    paper.write_text("A small source.")
    out = runmod.run_source(
        paper,
        use_llm=False,
        claims_override=[],
        bundle_override=_Bundle(),
        force=True,
        max_claim_workers=1,
    )
    assert isinstance(out, dict)
    assert out["source_archive"]["status"] == "unavailable"
    assert "source archive unavailable; continuing" in capsys.readouterr().err
