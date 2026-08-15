"""Source display-title enrichment + claim->source lineage view.

The display title/summary are PURE PRESENTATION: generated once at capture, frozen, and never
read by any gate. These tests pin the graceful-fallback contract (never break ingest, no live LLM)
and the read-only sources_view grouping.
"""
import json
import penrose.config as config
from penrose.pipeline import p1_ingest


def test_titler_disabled_falls_back_and_never_calls_llm(monkeypatch):
    monkeypatch.setattr(config, "SOURCE_TITLER_ENABLED", False, raising=False)
    called = {"n": 0}
    def _boom(*a, **k):
        called["n"] += 1
        raise AssertionError("LLM must not be called when titler disabled")
    monkeypatch.setattr("penrose.llm.call_json", _boom, raising=False)
    dt, ds = p1_ingest._clean_title_summary("Some paper opening text about momentum.", "fallback-title")
    assert dt == "fallback-title" and ds == ""
    assert called["n"] == 0


def test_titler_graceful_on_llm_error(monkeypatch):
    monkeypatch.setattr(config, "SOURCE_TITLER_ENABLED", True, raising=False)
    def _raise(*a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr("penrose.llm.call_json", _raise, raising=False)
    dt, ds = p1_ingest._clean_title_summary("text", "fallback-title")
    assert dt == "fallback-title" and ds == ""


def test_titler_enabled_returns_clean_title(monkeypatch):
    monkeypatch.setattr(config, "SOURCE_TITLER_ENABLED", True, raising=False)
    def _ok(*a, **k):
        return ({"title": "Robert Carver — Advanced Futures, Strategy Six", "summary": "Slow trend."}, None)
    monkeypatch.setattr("penrose.llm.call_json", _ok, raising=False)
    dt, ds = p1_ingest._clean_title_summary("carver text", "15_strategy-six-slug")
    assert dt == "Robert Carver — Advanced Futures, Strategy Six"
    assert ds == "Slow trend."


def test_titler_empty_text_short_circuits(monkeypatch):
    monkeypatch.setattr(config, "SOURCE_TITLER_ENABLED", True, raising=False)
    monkeypatch.setattr("penrose.llm.call_json",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no LLM on empty text")),
                        raising=False)
    assert p1_ingest._clean_title_summary("   ", "fb") == ("fb", "")


def test_sources_view_groups_claims_by_source(tmp_path, monkeypatch):
    from penrose import views
    dec = tmp_path / "decisions.jsonl"
    rows = [
        {"claim_id": "p1-c1", "source_id": "paperA", "verdict": "kill",
         "reproduction": {"parameters": {"claim": {"statement": "A works", "source_span": "quote A"}}}},
        {"claim_id": "p1-c2", "source_id": "paperA", "verdict": "watch",
         "reproduction": {"parameters": {"claim": {"statement": "A2", "source_span": "quote A2"}}}},
        {"claim_id": "p2-c1", "source_id": "paperB", "verdict": "needs_data"},
    ]
    dec.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    class _P:
        decisions_log = dec
    monkeypatch.setattr(views, "_paths", lambda *a, **k: _P())
    monkeypatch.setattr(config, "ARCHIVES", tmp_path / "noarchives", raising=False)

    out = views.sources_view()
    by = {s["source_id"]: s for s in out}
    assert by["paperA"]["n_claims"] == 2
    assert by["paperB"]["n_claims"] == 1
    assert out[0]["source_id"] == "paperA"   # most claims first
    spans = {c["claim_id"]: c["source_span"] for c in by["paperA"]["claims"]}
    assert spans["p1-c1"] == "quote A"
    assert by["paperA"]["display_title"] == "paperA"   # no archive -> slug fallback


def test_source_display_titles_reads_clean_titles_and_skips_bad_metadata(tmp_path, monkeypatch):
    from penrose import views

    clean = tmp_path / "batch-a" / "paperA"
    fallback = tmp_path / "batch-b" / "paperB"
    broken = tmp_path / "batch-c" / "paperC"
    for path in (clean, fallback, broken):
        path.mkdir(parents=True)
    (clean / "metadata.json").write_text(json.dumps({
        "source_id": "paperA",
        "display_title": "Strategy six: Slow trend following, long and short",
        "display_summary": "A clean summary.",
    }))
    (fallback / "metadata.json").write_text(json.dumps({
        "source_id": "paperB", "title": "Fallback metadata title",
    }))
    (broken / "metadata.json").write_text("{not-json")
    monkeypatch.setattr(config, "ARCHIVES", tmp_path, raising=False)
    monkeypatch.setattr(
        config, "SOURCE_TITLE_OVERLAY", tmp_path / "missing-overlay.json", raising=False,
    )

    assert views.source_display_titles() == {
        "paperA": "Strategy six: Slow trend following, long and short",
        "paperB": "Fallback metadata title",
    }


def test_source_title_overlay_precedence_and_sources_view_summary_join(tmp_path, monkeypatch):
    from penrose import views

    metadata_rows = {
        "captured": {
            "source_id": "captured",
            "display_title": "Captured clean title",
            "display_summary": "Captured summary.",
            "title": "Raw captured title",
        },
        "backfilled": {"source_id": "backfilled", "title": "Raw backfilled title"},
        "raw": {"source_id": "raw", "title": "Raw archive title"},
        "identity": {"source_id": "identity"},
    }
    for batch, (source_id, metadata) in enumerate(metadata_rows.items()):
        archive = tmp_path / f"batch-{batch}" / source_id
        archive.mkdir(parents=True)
        (archive / "metadata.json").write_text(json.dumps(metadata))

    overlay_path = tmp_path / "source_titles.json"
    overlay_path.write_text(json.dumps({
        "captured": {
            "display_title": "Overlay must not replace capture",
            "display_summary": "Overlay must not replace capture summary.",
        },
        "backfilled": {
            "display_title": "Backfilled clean title",
            "display_summary": "Backfilled summary.",
        },
        "overlay-only": {
            "display_title": "Overlay-only clean title",
            "display_summary": "Overlay-only summary.",
        },
    }))
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text("\n".join(json.dumps({
        "claim_id": f"{source_id}-c1",
        "source_id": source_id,
        "verdict": "kill",
    }) for source_id in ("captured", "backfilled")) + "\n")

    class _P:
        decisions_log = decisions

    monkeypatch.setattr(views, "_paths", lambda *a, **k: _P())
    monkeypatch.setattr(config, "ARCHIVES", tmp_path, raising=False)
    monkeypatch.setattr(config, "SOURCE_TITLE_OVERLAY", overlay_path, raising=False)

    assert views.source_display_titles() == {
        "backfilled": "Backfilled clean title",
        "captured": "Captured clean title",
        "identity": "identity",
        "overlay-only": "Overlay-only clean title",
        "raw": "Raw archive title",
    }
    source_rows = {row["source_id"]: row for row in views.sources_view()}
    assert source_rows["captured"]["display_title"] == "Captured clean title"
    assert source_rows["captured"]["display_summary"] == "Captured summary."
    assert source_rows["backfilled"]["display_title"] == "Backfilled clean title"
    assert source_rows["backfilled"]["display_summary"] == "Backfilled summary."


def test_source_title_overlay_missing_or_malformed_fails_soft(tmp_path, monkeypatch):
    from penrose import views

    archive = tmp_path / "batch" / "paperA"
    archive.mkdir(parents=True)
    (archive / "metadata.json").write_text(json.dumps({
        "source_id": "paperA",
        "title": "Raw archive title",
    }))
    overlay_path = tmp_path / "missing.json"
    monkeypatch.setattr(config, "ARCHIVES", tmp_path, raising=False)
    monkeypatch.setattr(config, "SOURCE_TITLE_OVERLAY", overlay_path, raising=False)

    assert views.source_display_titles() == {"paperA": "Raw archive title"}
    overlay_path.write_text("{not-json")
    assert views.source_display_titles() == {"paperA": "Raw archive title"}
    overlay_path.write_text(json.dumps({
        "paperA": {"display_title": 42, "display_summary": "Malformed typed entry"},
    }))
    assert views.source_display_titles() == {"paperA": "Raw archive title"}


def test_sources_view_uses_reusable_display_title_map(tmp_path, monkeypatch):
    from penrose import views

    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text(json.dumps({
        "claim_id": "paperA-c1", "source_id": "paperA", "verdict": "kill",
    }) + "\n")

    class _P:
        decisions_log = decisions

    monkeypatch.setattr(views, "_paths", lambda *a, **k: _P())
    monkeypatch.setattr(views, "source_display_titles",
                        lambda **kwargs: {"paperA": "Clean source title"})
    monkeypatch.setattr(config, "ARCHIVES", tmp_path / "noarchives", raising=False)

    assert views.sources_view()[0]["display_title"] == "Clean source title"
